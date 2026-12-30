"""Hopper MoE backward dispatch, expert projections and gradient combine."""

import ctypes
from contextlib import nullcontext
from functools import partial
import math
import time

from backward_weights import WeightGradients, check_packed_x, check_weight_gradients, reference_batches
from backward_input import InputGradient, bind_input_gradient, check_input_gradient


def pingpong_tile_n(tile_m, tile_n):
    """Select a QuACK SM90 ping-pong tile that fits the forward descriptor allocation."""
    max_n = {64: 256, 128: 208, 192: 128}.get(tile_m)
    if max_n is None:
        raise ValueError("--backward-down-act-pingpong requires --grouped-gemm-m-tile=64, 128 or 192")
    # SwiGLU halves the backward GEMM width. Halving N as well keeps exactly
    # the forward number of descriptors, including a possible partial tile.
    if tile_n > max_n and tile_n % 32 == 0:
        tile_n //= 2
    if not 0 < tile_n <= max_n or tile_n % 16:
        raise ValueError(f"--backward-down-act-pingpong requires an N tile divisible by 16 and <= {max_n} "
                         f"for M={tile_m} using the forward tile or half of it. Try --grouped-gemm-n-tile=128")
    return tile_n


def source_token_order(torch, experts, source_gpu, node, gpu, per_gpu):
    """Reconstruct this receiver's x3/x4 row order from the original top-k."""
    owners = experts // per_gpu
    masks = torch.zeros(len(experts), dtype=torch.int32)
    for dest in range(8):
        selected = (owners == node * 8 + dest).any(dim=1)
        masks |= selected.int() << ((source_gpu - dest) % 8)
    rows = torch.argsort(masks, descending=True, stable=True)
    bit = 1 << ((source_gpu - gpu) % 8)
    keep = masks[rows] != 0 if source_gpu == gpu else (masks[rows] & bit) != 0
    return rows[keep]


def check_gradient_payload(torch, metadata, up, send, expert_ids=None):
    # Transport a few original columns through the independent Gloo control
    # group. Check every routed token on both nodes, including remote x4 slices.
    cols = tuple(sorted({0, send.shape[1] // 3, send.shape[1] // 2, send.shape[1] - 1}))
    # Gloo deserializes these CPU tensors outside the compute thread.
    with torch.inference_mode(False):
        ids = metadata.r if expert_ids is None else expert_ids
        originals = metadata._all((ids.cpu(), send[:, cols].float().cpu()))
    orders = []
    for (node, gpu), buf in zip(up.source_pairs, up.x_buffers):
        experts, values = originals[node * 8 + gpu]
        order = source_token_order(torch, experts, gpu, metadata.node, metadata.local, len(up.weights))
        torch.testing.assert_close(buf[:len(order), cols].float().cpu(), values[order], rtol=0, atol=0)
        orders.append(order)
    return orders


def check_activation_gradient(torch, up, down, dh, weighted_a, *, batches=None):
    from projection_validation import _assert_values, route_weight_reference

    weights = torch.tensor(route_weight_reference(up, down, down.routes), dtype=torch.float32, device=dh.device)
    if batches is None:
        batches = reference_batches(torch, up, down)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for expert, expert_batches in enumerate(batches):
            for source, rows, tokens in expert_batches:
                p = weights[rows, None]
                grad = up.x_buffers[source][tokens].float()
                for col in range(0, down.weights.shape[1], 256):
                    end = min(col + 256, down.weights.shape[1])
                    da = (grad @ down.weights[expert, col:end].float().T) * p
                    gates = slice(2 * col, 2 * end, 2)
                    ups = slice(2 * col + 1, 2 * end, 2)
                    gate = up.saved_h[rows, gates].float()
                    other = up.saved_h[rows, ups].float()
                    sig = gate.sigmoid()
                    silu = gate * sig
                    dgate = da * other * sig * (1 + gate * (1 - sig))
                    _assert_values(torch, dh[rows, gates], dgate, "dH gate")
                    _assert_values(torch, dh[rows, ups], da * silu, "dH up")
                    _assert_values(torch, weighted_a[rows, col:end], p * silu * other, "weighted A")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _dispatch_activation(iteration, stream, rows, launch, coordinator, native_call, *, restore_maps=None,
                         prepared_rows=None, collect_statistics=True, scope=nullcontext):
    if prepared_rows is None:
        native_rows = ctypes.c_uint64()
        native_call("prepare_backward", iteration, ctypes.byref(native_rows))
        prepared_rows = native_rows.value
    if rows != prepared_rows:
        raise RuntimeError(f"backward descriptor count mismatch: QuACK={rows}, proxy={prepared_rows}")
    if collect_statistics:
        start = time.perf_counter_ns()
    with scope("meon/backward/submit_payload"):
        transport = coordinator.submit(native_call, "run_backward_payload", iteration)
    try:
        try:
            if launch is not None:
                with scope("meon/backward/launch_activation"):
                    launch()
            if restore_maps is not None:
                restore_maps()
        finally:
            # Cancellation can release polling CTAs with empty descriptors.
            # Always check dispatch before submitting any gradient consumers.
            transport.result()
    except BaseException:
        # Drain even a partially submitted activation before releasing its operands.
        stream.synchronize()
        raise
    # Scores and both weight gradients follow activation on this stream.
    # Only the wall-clock statistic needs the host to wait at this boundary.
    if collect_statistics:
        stream.synchronize()
        return (time.perf_counter_ns() - start) / 1e6


class BackwardActivation:
    collect_statistics = True
    scope = nullcontext
    packed_x_storage = None
    saved_forward_pool = None
    _forward_slot = None

    def __init__(self, torch, metadata, up, outputs=None, *, dx_use_forward_w1=False, pingpong=False):
        from quack.epilogue.library import dgated_mod

        self.torch = torch
        self.metadata = metadata
        self.collect_statistics = getattr(metadata, "collect_statistics", True)
        self.up = up
        self.pingpong = pingpong
        self.tile_n = pingpong_tile_n(up.tile_m, up.tile_n) if pingpong else up.tile_n
        self.send = metadata.staging.source
        self.mod = dgated_mod("swiglu", has_scale=up.weight_storage is not None, has_reduce=outputs is not None)
        self.score_partials = None
        self.score_launch = None
        if outputs is not None:
            # One FP32 partial per packed route and activation-gradient N tile, before score scaling.
            n_tiles = math.ceil(up.output.shape[1] / self.tile_n)
            self.score_partials = self.send.new_empty((0, n_tiles), dtype=torch.float32)
            if self.send.is_cuda:
                from meon.score_gradients import bind_score_gradients
                self.score_launch = bind_score_gradients(getattr(metadata, "library", None))
        self.original = self.send.clone() if outputs is None else None
        self.generator = torch.Generator(device=self.send.device) if outputs is None else None
        self._initial_outputs = outputs
        self.dh_storage = None
        self.weight_grads = None
        self.input_grad = None
        self.dx_use_forward_w1 = dx_use_forward_w1
        self._plan_key = self._plan = None

    def _prepare_gradients(self, down):
        outputs = getattr(self, "_initial_outputs", None)
        if self.weight_grads is None:
            self.weight_grads = WeightGradients(self.torch, self.up.weights, down.weights,
                                                outputs[1:3] if outputs is not None else None,
                                                collect_statistics=self.collect_statistics)
        if self.input_grad is None:
            self.input_grad = InputGradient(self.torch, self.up.weights, self.send,
                                            outputs[0] if outputs is not None else None,
                                            use_forward_w1=self.dx_use_forward_w1,
                                            collect_statistics=self.collect_statistics,
                                            allocate_output=outputs is None)
        self._initial_outputs = None

    def _workspace(self, rows):
        dh = self.up.saved_h.new_empty((rows, self.up.gemm_dimension))
        packed_x = self.send.new_empty((rows, self.send.shape[1])) if self.original is not None else None
        self._reserve_score_partials(rows)
        return dh, packed_x

    def _reserve_score_partials(self, rows):
        partials = self.score_partials
        if partials is not None and len(partials) < rows:
            self.score_partials = partials.new_empty((rows, partials.shape[1]))

    def _pack_input(self, rows):
        pool, indices = self.up.x_pool, self.up.pooled_a_idx[:rows]
        if self.packed_x_storage is None:
            return pool.index_select(0, indices)
        if len(self.packed_x_storage) < rows:
            self.packed_x_storage = pool.new_empty((rows, pool.shape[1]))
        packed = self.packed_x_storage[:rows]
        self.torch.index_select(pool, 0, indices, out=packed)
        return packed

    def warmup(self, down):
        """Warm the backward projections and score kernels before the first route."""
        with self.torch.inference_mode():
            self._prepare_gradients(down)
            try:
                self.dh_storage, self.packed_x_storage = self._workspace(len(self.up.output_storage))
            except self.torch.cuda.OutOfMemoryError:
                pass
            if self.dh_storage is None:
                self.dh_storage, self.packed_x_storage = self._workspace(down.routes)
            _, launch = self.bind(down)
            launch()
            codes = getattr(down, "packed_score_codes", None)
            if self.score_launch is not None:
                from meon.score_gradients import launch_score_gradients
                with self.torch.cuda.nvtx.range("meon/setup/score_grad_warmup"):
                    launch_score_gradients(self.score_launch, self.metadata,
                                           self.torch.cuda.current_stream(self.send.device),
                                           down, self.score_partials, warmup=True)
            elif codes is not None:
                from meon.score_gradients import decode_packed_score_codes
                with self.torch.cuda.nvtx.range("meon/setup/score_decode_warmup"):
                    # Use a nonempty scratch vector so the shift launches before any route exists.
                    decode_packed_score_codes(codes.new_zeros((1024,)), getattr(self.metadata, "top_k", 8))
            self.weight_grads.launch(self.up, down, self._pack_input(down.routes), self.dh, self.weighted_a)
            bind_input_gradient(down, self.dh, self.input_grad.weights)()
            down.reset_outputs(down._written_output_rows)
            self.torch.cuda.current_stream(self.send.device).synchronize()
            if self.original is None:
                # Embedded calls rebind all destinations. Only the default
                # session keeps a first gradient set, owned by the proxy.
                self.input_grad.output = self.weight_grads.dw1 = self.weight_grads.dw2 = None

    def bind(self, down, up=None):
        up = self.up if up is None else up
        if len(up.saved_h) < down.routes:
            raise ValueError("preactivation storage does not cover the live routes")
        return self._bind_activation(up, down.weights, down.route_weights, up.saved_h[:down.routes],
                                     up.output, up.pooled_a_idx, len(up.work_table))

    def bind_saved(self, stream, saved):
        """Bind the live operands without reading the pool, descriptors or ready count."""
        up = self.up
        torch = self.torch
        with self.scope("meon/backward/bind_activation"), torch.cuda.device(self.send.device), \
                torch.inference_mode(), torch.cuda.stream(stream):
            return self._bind_activation(up, saved.w2, saved.weights, saved.h, up.output_storage,
                                         up.pooled_index_storage, saved.table_rows)

    def _bind_activation(self, up, weights, route_weights, h, output, indices, table_rows):
        from quack.gemm_runtime.host import run_gemm_epi_plan

        routes = len(h)
        if self.dh_storage is None or len(self.dh_storage) < routes:
            self.dh_storage = h.new_empty(h.shape)
        self.dh = self.dh_storage[:routes]
        # Forward consumers have joined. pA can overwrite A's packed rows.
        self.weighted_a = output[:routes]
        if not routes:
            return 0, None
        args = {"mAuxOut": self.weighted_a}
        if self.score_partials is not None:
            self._reserve_score_partials(routes)
            args["mColVecReduce"] = self.score_partials[:routes]
        if route_weights is not None:
            args["mColVecBroadcast"] = route_weights[:routes]

        def n_groups(width, tile_n):
            tiles = math.ceil(width / tile_n)
            swizzle = min(tiles, up.max_swizzle_size)
            if tiles % swizzle:
                raise ValueError("backward N tiles must be divisible by the effective swizzle")
            return tiles // swizzle

        tiles, remainder = divmod(table_rows, n_groups(up.gemm_dimension, up.tile_n))
        rows = tiles * n_groups(weights.shape[1], self.tile_n)
        if remainder or not rows or rows > len(up.pooled_table_storage):
            raise ValueError("invalid backward gather table extent")
        table = up.pooled_table_storage[:rows]
        idx = indices[:routes]
        if len(idx) != routes or any(len(value) != routes for value in args.values()):
            raise ValueError("backward operands do not cover the saved routes")

        # The pooled SM90 kernel takes M and the descriptor count at launch.
        # Cache only its plan. Every binding must supply fresh tensor pointers.
        def layout(tensor, dynamic=False):
            shape = tensor.shape[1:] if dynamic else tensor.shape
            return tensor.device, tensor.dtype, shape, tensor.stride()

        key = (up.tile_m, self.tile_n, up.tile_k, up.cluster_m, up.max_swizzle_size, up.sm_count, self.pingpong,
               layout(up.x_pool), layout(weights), layout(up.ready_rows), layout(table, True),
               layout(idx, True), layout(self.dh, True), layout(h, True),
               tuple((name, layout(value, True)) for name, value in args.items()))
        if key != self._plan_key:
            self._plan = self.mod.gemm(
                up.x_pool, weights, self.dh, h, epi_args=args, A_idx=idx, gather_work_table=table,
                gather_work_table_ready=up.ready_rows, tile_M=up.tile_m, tile_N=self.tile_n, tile_K=up.tile_k,
                pingpong=self.pingpong,
                cluster_M=up.cluster_m, max_swizzle_size=up.max_swizzle_size, sm_count=up.sm_count, _launch=False)
            self._plan_key = key
        return rows, partial(run_gemm_epi_plan, self._plan, up.x_pool, weights, self.dh, h, args,
                             A_idx=idx, gather_table=table, gather_table_ready=up.ready_rows)

    def reserve_saved_h(self, padded_rows):
        """Choose this forward's H destination before the up GEMM can start polling."""
        if self._forward_slot is not None:
            raise RuntimeError("previous saved forward is still being captured")
        pool = self.saved_forward_pool
        rows = padded_rows
        if pool is None or padded_rows > pool.initial_rows:
            # Only the packed rows are written. Avoid growing all the slot's
            # buffers to the longest source list times the number of sources.
            meta, count = self.metadata, ctypes.c_uint64()
            meta._check(meta.library.rdma_proxy_get_computation_num_tokens(meta.handle, ctypes.byref(count)),
                        "querying packed rows for saved H")
            rows = count.value
            if rows > padded_rows:
                raise RuntimeError("packed rows exceed the pooled up-GEMM extent")
        if pool is None:
            with self.torch.cuda.nvtx.range("meon/forward/allocate_saved_h"):
                return self.send.new_empty((rows, self.up.gemm_dimension))
        self._forward_slot = pool.acquire(rows)
        return self._forward_slot.h

    def discard_forward(self):
        """Release a checkout abandoned before capture, after joining its GPU users."""
        if self._forward_slot is not None:
            self._forward_slot.in_use = False
            self._forward_slot = None

    def save_forward(self, stream, down, *, validate, enqueue_iteration=None):
        """Capture now, or enqueue on the down stream for a later event join."""
        from meon.saved_forward import SavedForward
        with self.torch.cuda.stream(stream), self.torch.cuda.nvtx.range("meon/forward/save_for_backward"):
            try:
                if self.saved_forward_pool is not None and self._forward_slot is None:
                    raise RuntimeError("saved forward has no reserved H destination")
                local_x3_bounds = None
                gather = None
                if enqueue_iteration is not None:
                    if self.saved_forward_pool is not None:
                        gather = self.saved_forward_pool.gather
                    # The combine streams already waited on this upload. The
                    # compute stream is now an independent reader of the slab.
                    maps = down.return_exchange.return_maps
                    maps.wait(enqueue_iteration, stream)
                    # Return domains are in node order. Their host counts are
                    # consecutive differences of this route's x3 offsets.
                    node = self.metadata.node
                    start = sum(maps.outgoing_counts[:node])
                    local_x3_bounds = (start, start + maps.outgoing_counts[node])
                saved = SavedForward(self.metadata, down, validate=validate, slot=self._forward_slot,
                                     local_x3_bounds=local_x3_bounds, gather=gather)
            except BaseException:
                # Even a partial capture may have enqueued reads of the receive
                # pool. Join them before the collective save vote or teardown.
                stream.synchronize()
                self.discard_forward()
                raise
            if enqueue_iteration is None:
                stream.synchronize()
            self._forward_slot = None  # The context now owns the slot through backward retirement.
            return saved

    def run(self, iteration, stream, down, coordinator, native_call, *, validate, grad_output=None, outputs=None,
            saved=None, reset_stream=None, defer_completion=None, prepared_rows=None, activation=None):
        from benchmark_metadata_backend import _generation_seed

        torch = self.torch
        # Admission already joined the caller event on the combined path.
        if prepared_rows is None:
            stream.wait_stream(torch.cuda.current_stream(self.send.device))
        route = saved.replay(down) if saved is not None else nullcontext(down)
        with torch.inference_mode(), torch.cuda.stream(stream), route as down:
            if saved is not None and down.output_reset_policy == "before-down":
                down.reset_outputs(down._written_output_rows)
            up = self.up if saved is None else down.up
            if activation is None:
                activation = self.bind(down) if saved is None else self.bind(down, up)
            rows, launch = activation
            self._prepare_gradients(down)
            # Local staging overwrites part of the forward pool even before backward_start.
            if saved is None:
                with torch.cuda.nvtx.range("meon/backward/pack_input"):
                    packed_x = self._pack_input(down.routes)
            else:
                packed_x = saved.packed_x
            batches = None
            if validate:
                batches = reference_batches(torch, up, down)
                if saved is None:
                    check_packed_x(torch, up, packed_x, batches)
            if grad_output is None:
                seed = _generation_seed(self.metadata.config.router_seed, self.metadata.rank, iteration)
                self.generator.manual_seed(seed)
                self.send.normal_(generator=self.generator)
            else:
                self.input_grad.refresh_weights(up.weights)
            if prepared_rows is None:
                if grad_output is not None:
                    self.send.copy_(grad_output)
                if saved is None:
                    self.metadata.staging.launch(stream)
                else:
                    torch.index_select(self.send, 0, saved.local_x3,
                                       out=self.metadata.staging.destination[:len(saved.local_x3)])
                stream.synchronize()
            # The first map reader is dX combine, even on a rank without a local GEMM.
            restore_maps = None
            if saved is not None and saved.return_maps is not None:
                restore_maps = partial(down.intra_node_combine.restore_return_maps, saved.return_maps)
            # Only a completed dispatch releases the registered send buffer for restoration.
            elapsed_ms = _dispatch_activation(iteration, stream, rows, launch, coordinator, native_call,
                                              restore_maps=restore_maps, prepared_rows=prepared_rows,
                                              collect_statistics=self.collect_statistics, scope=self.scope)
            try:
                if grad_output is not None:
                    self.input_grad.output, self.weight_grads.dw1, self.weight_grads.dw2, ds = outputs
                    with torch.cuda.nvtx.range("meon/backward/score_grad"):
                        if self.score_launch is not None and down.packed_score_codes is not None:
                            from meon.score_gradients import launch_score_gradients
                            launch_score_gradients(self.score_launch, self.metadata, stream, down, self.score_partials)
                        else:
                            from meon.score_gradients import packed_score_slots, scatter_score_gradients
                            score_positions = packed_score_slots(self.metadata, up, down)
                            scatter_score_gradients(down, *score_positions, self.score_partials[:down.routes])
                self.weight_grads.launch(up, down, packed_x, self.dh, self.weighted_a)
                with torch.cuda.nvtx.range("meon/backward/up_act_grad_combine"):
                    dx_times = self.input_grad.run(iteration, stream, down, self.dh, native_call,
                                                   scores=ds if grad_output is not None else None,
                                                   reset_stream=reset_stream, defer_completion=defer_completion)
                if validate:
                    source_orders = check_gradient_payload(torch, self.metadata, up, self.send,
                                                           saved.validation[3] if saved is not None else None)
                    if down.routes:
                        check_activation_gradient(torch, up, down, self.dh, self.weighted_a,
                                                  batches=batches)
                    check_weight_gradients(torch, up, packed_x, self.dh, self.weighted_a,
                                           self.weight_grads, batches)
                    check_input_gradient(torch, self.metadata, up, self.dh, self.input_grad.output,
                                         batches, source_orders)
                    print(f"Backward dX reference check passed: iteration={iteration}", flush=True)
            finally:
                if grad_output is None:
                    self.send.copy_(self.original)
                else:
                    self.input_grad.output = self.weight_grads.dw1 = self.weight_grads.dw2 = None
                if defer_completion is None:
                    stream.synchronize()
            if defer_completion is not None:
                # reset_end already covered the compute stream through dX,
                # including dW1/dW2, and the final dX/dScores consumer.
                return
            native_call("complete_iteration", iteration)
            if reset_stream is not None:
                down.reset_end.synchronize()
            else:
                # iteration_done retired peer reads, including compact-buffer checks.
                down.finish_iteration()
            if self.collect_statistics:
                return (elapsed_ms, *self.weight_grads.elapsed_ms(), *dx_times)
