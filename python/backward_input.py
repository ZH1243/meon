"""Hopper up-projection input gradient and its column-group return to the source GPUs."""

from dataclasses import replace

from down_wave_schedule import input_gradient_inputs


def interleaved_input_weights(w1):
    """Convert [expert, input, gate | up] to [expert, gate0/up0/..., input]."""
    experts, hidden, channels = w1.shape
    return (w1.mT.unflatten(1, (2, channels // 2)).transpose(1, 2)
            .reshape(experts, channels, hidden).contiguous())


def bind_input_gradient(down, dh, weights):
    """Bind this route's forward W1 when no backward weight buffer was allocated."""
    if not down.routes:
        # Empty producers still publish all groups and consume other GPUs' returns.
        return down.launch_gemm
    from run import hopper_pregather_gemm as pregather

    args = down.kernel_options.for_routes(down.routes)
    args.hidden = dh.shape[1]
    # The forward and backward have identical packed M rows and output N columns.
    # dH already contains the router weight from the fused activation backward.
    inputs = replace(input_gradient_inputs(down), X=dh, A=dh, W_up=down.up.weights.mT if weights is None else weights,
                     route_weights=None)
    if weights is None:
        # make_launch transposes [E, 2I, D] back to N-major B[E, D, 2I].
        # Its SM90 TMA descriptor then interleaves the gate/up halves along K.
        return pregather.make_launch(args, inputs, interleave_b_k=True)
    return pregather.make_launch(args, inputs)


class InputGradient:
    def __init__(self, torch, w1, source, output=None, *, use_forward_w1=False, allocate_output=True,
                 collect_statistics=True):
        self.torch = torch
        if use_forward_w1:
            # Only the packed path owns weights between launches.
            self.weights = None
        elif output is None and allocate_output:
            self.weights = interleaved_input_weights(w1)
        else:
            experts, hidden, channels = w1.shape
            self.weights = w1.new_empty((experts, channels, hidden))
            self.refresh_weights(w1)
        self.output = torch.empty_like(source) if output is None and allocate_output else output
        self.start = torch.cuda.Event(enable_timing=True) if collect_statistics else None
        self.gemm_done = torch.cuda.Event(enable_timing=collect_statistics)

    def refresh_weights(self, w1):
        """Refresh the fixed-address backward layout, including in-place optimizer updates."""
        if self.weights is None:
            return
        experts, hidden, channels = w1.shape
        pairs = self.weights.view(experts, channels // 2, 2, hidden)
        with self.torch.cuda.nvtx.range("meon/backward/repack_w1"):
            pairs.copy_(w1.mT.unflatten(1, (2, channels // 2)).transpose(1, 2))

    def run(self, iteration, stream, down, dh, native_call, *, scores=None, reset_stream=None, defer_completion=None):
        combine = down.intra_node_combine
        inter = combine.inter_node_combine
        exchange = down.return_exchange

        def finish_returns():
            native_call("finish_backward_returns", iteration)
            if inter.per_group:
                inter.finish()
            else:
                with self.torch.cuda.nvtx.range("meon/backward/inter_node_combine"):
                    inter.run(local_finished=combine.finished, output=self.output, scores=scores)
            if exchange.needs_return_counts:
                exchange.finish_iteration(f"backward-{iteration}")
            combine.finish()
            # The last group can be visible before every producer CTA exits.
            self.gemm_done.synchronize()

        launch = bind_input_gradient(down, dh, self.weights)
        combine.prepare_iteration(stream=stream)
        native_call("start_backward_returns", iteration)
        try:
            # The map restore is ordered on the combine stream. This event
            # orders the compute stream's slot resets before the consumer.
            combine.mapping_ready.record(stream)
            if self.start is not None:
                self.start.record(stream)
            with self.torch.cuda.nvtx.range("meon/backward/up_act_grad"):
                launch()
            self.gemm_done.record(stream)
            with self.torch.cuda.nvtx.range("meon/backward/intra_node_combine"):
                combine.launch(backward=True)
            if inter.per_group:
                with self.torch.cuda.nvtx.range("meon/backward/inter_node_combine"):
                    inter.enqueue(local_finished=combine.finished, output=self.output, scores=scores)
                if reset_stream is not None:
                    down.enqueue_reset_after_combine(reset_stream, self.gemm_done, inter.end)
            if defer_completion is None:
                finish_returns()
        except BaseException:
            combine.abort()
            raise
        if defer_completion is not None:
            # Keep the bound GEMM and replay alive through the local clear.
            # The coordinator owns cancellation once this job is submitted.
            # Per-group enqueue already bound dScores. The shared closure
            # must not pin it while finish_backward_returns waits for sends.
            scores = None
            defer_completion(iteration, down, finish_returns)
            return
        if self.start is not None:
            return self.start.elapsed_time(self.gemm_done), self.start.elapsed_time(inter.end)


def check_input_gradient(torch, metadata, up, dh, output, batches, source_orders, *, column_chunk=128):
    """Check every dense dX entry against FP32 expert contributions in original token order."""
    from projection_validation import _assert_values

    orders = [order.to(dh.device) for order in source_orders]
    source_ranks = [node * 8 + gpu for node, gpu in up.source_pairs]
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for col in range(0, output.shape[1], column_chunk):
            end = min(col + column_chunk, output.shape[1])
            partials = dh.new_zeros((len(orders), len(output), end - col), dtype=torch.float32)
            for expert, expert_batches in enumerate(batches):
                gate, other = up.weights[expert, col:end].float().chunk(2, dim=1)
                for source, rows, tokens in expert_batches:
                    grad = dh[rows].float()
                    dx = grad[:, ::2] @ gate.T
                    dx.addmm_(grad[:, 1::2], other.T)
                    partials[source_ranks[source]].index_add_(0, orders[source][tokens], dx)
            # Gloo sums by original source rank and token, independently of the
            # scatter addresses, reverse RDMA row lists and final combine's row map.
            with torch.inference_mode(False):
                totals = partials.to(device="cpu", copy=True)
                metadata.dist.all_reduce(totals, group=metadata.group)
            _assert_values(torch, output[:, col:end].cpu(), totals[metadata.rank],
                           f"combined dX columns {col}:{end}", reduction=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
