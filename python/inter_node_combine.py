"""Post-RDMA node reduction, writing directly in original source-token order."""
import ctypes
from typing import NamedTuple


class _PreparedOutput(NamedTuple):
    tensor: object
    arguments: tuple


def inverse_token_rows(token_lists, num_tokens):
    """Validate x3 domains and invert them independently; absent rows stay -1."""
    if num_tokens < 0:
        raise ValueError("num_tokens must be nonnegative")
    result = []
    for tokens in token_lists:
        inverse = [-1] * num_tokens
        for row, token in enumerate(tokens):
            if token < 0 or token >= num_tokens or inverse[token] != -1:
                raise ValueError("x3 contains an out-of-range or duplicate token")
            inverse[token] = row
        result.append(inverse)
    return result


class TokenOrderCombine:
    """Reduce complete inputs or consume an incoming RDMA prefix on the combine stream.

    Inputs are in ascending node order. Fixed routes omit empty domains from the
    compiled tuple. Dynamic routes retain all domains so they can grow later.
    """

    score_columns = 8
    _pending = None
    _active = False

    def __init__(self, inputs, token_lists, num_tokens, check=False, ctas=None, capacity_buffers=None,
                 *, prepared_rows=None, score_buffers=None, receive_prefix=None, cancel=None, group_tiles=1,
                 collect_statistics=True):
        import torch
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from intra_node_combine_kernel import RegisterInterNodeKernel

        if not inputs or (prepared_rows is None and (token_lists is None or len(inputs) != len(token_lists))):
            raise ValueError("inter-node combine requires one x3 list per input")
        if num_tokens < 0:
            raise ValueError("num_tokens must be nonnegative")
        if ctas is not None and ctas <= 0:
            raise ValueError("inter-node combine CTA count must be positive")
        first = inputs[0]
        if first.ndim != 3 or first.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("inter-node combine requires tiled BF16/FP16 inputs")
        if prepared_rows is not None and (
                capacity_buffers is None or len(capacity_buffers) != len(inputs)
                or prepared_rows.shape != (len(inputs), num_tokens + 2)
                or prepared_rows.dtype != torch.int32 or prepared_rows.device != first.device
                or not prepared_rows.is_contiguous()):
            raise ValueError("invalid dynamic inter-node combine row table or capacity buffers")
        tiles, _, tile = first.shape
        self.per_group = receive_prefix is not None
        self.cancel = cancel
        if self.per_group:
            if receive_prefix <= 0 or receive_prefix % 4 or not 0 < group_tiles <= tiles:
                raise ValueError("per-group inter-node combine requires an aligned receive prefix and a valid group size")
            if (cancel is None or cancel.numel() != 1 or cancel.dtype != torch.int32
                    or cancel.device != first.device):
                raise ValueError("the combine cancellation flag must be one int32 on the consuming device")
        width = tiles * tile
        if not width or tile % 8 or num_tokens * width > 2**31 - 1:
            raise ValueError("invalid inter-node width/alignment or int32 index overflow")
        # The native builder has already checked its live counts against the input views.
        counts = ([tensor.shape[1] for tensor in inputs] if prepared_rows is not None
                  else [len(tokens) for tokens in token_lists])
        for tensor, count in zip(inputs, counts):
            if (tensor.shape != (tiles, count, tile) or not tensor.is_contiguous()
                    or tensor.dtype != first.dtype or tensor.device != first.device
                    or tensor.numel() > 2**31 - 1):
                raise ValueError("inter-node input layout/rows/dtype/device mismatch")
        self.torch, self.cuda = torch, cuda
        self.inputs, self.token_lists = tuple(inputs), token_lists
        self.num_tokens, self.width = num_tokens, width
        self.check_enabled = check
        self.output = torch.empty((num_tokens, width), dtype=first.dtype, device=first.device)
        self.stream = torch.cuda.Stream(device=first.device)
        self.start = torch.cuda.Event(enable_timing=True) if collect_statistics else None
        self.end = torch.cuda.Event(enable_timing=collect_statistics)
        self.compiled = None
        self.num_ctas = (ctas if ctas is not None else
                         torch.cuda.get_device_properties(first.device).multi_processor_count)
        active = (list(range(len(inputs))) if capacity_buffers is not None else
                  [i for i, count in enumerate(counts) if count])
        if prepared_rows is not None:
            self.rows = prepared_rows
        else:
            inverse = inverse_token_rows(token_lists, num_tokens)
            if capacity_buffers is not None:
                # The kernel reads each live packed tile stride after the inverse row list.
                inverse = [row + [count, 0] for row, count in zip(inverse, counts)]
            self.rows = torch.tensor([inverse[i] for i in active], dtype=torch.int32,
                                     device=first.device) if active and num_tokens else torch.full(
                                         (max(1, len(active)), max(1, num_tokens)), -1,
                                         dtype=torch.int32, device=first.device)
        self.buffers = tuple(inputs[i].view(-1) for i in active) if capacity_buffers is None else tuple(capacity_buffers)
        if num_tokens:
            self.launch_stream = cuda.CUstream(self.stream.cuda_stream)
            self.ready_addresses = (torch.tensor([receive_prefix, cancel.data_ptr()],
                                                 dtype=torch.int64, device=first.device)
                                    if self.per_group else None)
            self.arguments = (
                tuple(from_dlpack(b, assumed_align=16) for b in self.buffers) if active else None,
                from_dlpack(self.rows), from_dlpack(self.output, assumed_align=16),
                from_dlpack(self.ready_addresses) if self.per_group else None,
            )
            vec = 32
            while tile % vec:
                vec //= 2
            lanes = 32
            while (tile // vec) % lanes:
                lanes //= 2
            kernel = RegisterInterNodeKernel(
                tuple(num_tokens if capacity_buffers is not None else counts[i] for i in active), width, tile,
                self.num_ctas,
                vec, 256, self.per_group, 0)
            kernel.stream_input_groups = self.per_group
            kernel.group_tiles = group_tiles
            kernel.source_tokens = num_tokens
            kernel.dynamic_strides = capacity_buffers is not None
            kernel.lanes_per_group = lanes
            kernel.prefetch_peers = min(4, max(1, len(active)))
            if score_buffers is not None:
                self.score_columns = score_buffers[0].shape[1]
                if self.score_columns not in (4, 8, 16) or any(b.shape[1] != self.score_columns for b in score_buffers):
                    raise ValueError("score inputs must agree on top_k (4, 8 or 16)")
                self.score_buffers = tuple(from_dlpack(score_buffers[i]) for i in active)
                prototype = torch.empty((num_tokens, self.score_columns), device=first.device, dtype=torch.float32)
                self.score_compiled = cute.compile(kernel, *self.arguments, self.launch_stream,
                                                   self.score_buffers, (from_dlpack(prototype),))
            self.compiled = cute.compile(kernel, *self.arguments, self.launch_stream)
        # Setup uploads must precede the first launch on the private stream.
        torch.cuda.synchronize(first.device)
        if self.per_group and self.compiled is not None:
            # Exercise first-use CUDA module loading before the host drives live returns.
            # Cancellation suppresses reads of the uninitialized receive buffers and maps.
            with torch.cuda.stream(self.stream):
                cancel.fill_(1)
                try:
                    self.compiled(*self.arguments, self.launch_stream)
                    if score_buffers is not None:
                        self.score_compiled(*self.arguments, self.launch_stream,
                                            self.score_buffers, (from_dlpack(prototype),))
                finally:
                    cancel.zero_()
                    self.stream.synchronize()

    def release_default_output(self):
        """After warmup, embedded callers can supply every dense destination."""
        self.output = None
        if self.compiled is not None:
            # The DLPack argument also owns the prototype's storage.
            buffers, rows, _, addresses = self.arguments
            self.arguments = buffers, rows, None, addresses

    def _output_arguments(self, output):
        if output is None:
            if self.output is None:
                raise ValueError("token-order combine requires an output")
            return self.arguments
        from cutlass.cute.runtime import from_dlpack
        first = self.inputs[0]
        if (output.shape != (self.num_tokens, self.width) or output.dtype != first.dtype
                or output.device != first.device or not output.is_contiguous()
                or output.data_ptr() % 16):
            raise ValueError("token-order combine output must match its compiled row-major layout")
        buffers, rows, _, addresses = self.arguments
        return buffers, rows, from_dlpack(output, assumed_align=16), addresses

    def prepare_output(self, output):
        """Prepare this call's destination on the host before waiting for the incoming data."""
        if self.compiled is None:
            return output
        arguments = self._output_arguments(output)
        # CuTe constructs and caches the host launch descriptor on the first JIT argument request.
        arguments[2].__c_pointers__()
        return _PreparedOutput(output, arguments)

    def enqueue(self, *, local_finished=None, output=None, scores=None):
        """Submit after the current local producer event. The caller joins transport and GPU work."""
        if self._active:
            raise RuntimeError("previous inter-node combine is still active")
        if local_finished is not None:
            self.stream.wait_event(local_finished)
        if self.start is not None:
            self.start.record(self.stream)
        arguments = None
        if self.compiled is not None:
            if isinstance(output, _PreparedOutput):
                output, arguments = output
                stream = self.launch_stream
            else:
                arguments = self._output_arguments(output)
                stream = self.cuda.CUstream(self.stream.cuda_stream)
        # Keep caller-owned tensors and their descriptors alive even if the end record fails.
        self._active = True
        self._pending = (output, arguments, scores)
        if self.compiled is not None:
            if scores is None:
                self.compiled(*arguments, stream)
            else:
                from cutlass.cute.runtime import from_dlpack
                if (scores.shape != (self.num_tokens, self.score_columns) or scores.dtype != self.torch.float32
                        or scores.device != self.inputs[0].device or not scores.is_contiguous()):
                    raise ValueError(f"dScores requires a contiguous FP32 [tokens, {self.score_columns}] output on the combine device")
                score_args = (from_dlpack(scores),)
                self._pending = (output, arguments, scores, score_args)
                self.score_compiled(*arguments, stream, self.score_buffers, score_args)
        self.end.record(self.stream)

    def join(self):
        # A failed submission may have launched without recording this call's end.
        self.stream.synchronize()
        self._pending = None
        self._active = False

    def release_after_reset(self):
        # The foreground has joined reset_end, which depends on this launch's
        # end event. The coordinator may still be waiting for outgoing sends.
        # Both paths only clear the references. Only finish/join retire the
        # launch, and the next enqueue is serialized behind the coordinator.
        if not self.check_enabled:
            self._pending = None

    def finish(self):
        if not self._active:
            raise RuntimeError("no inter-node combine is pending")
        if self.check_enabled:
            output = self._pending[0]
        # enqueue recorded the current launch. Do not wait on any later work
        # when a deferred pass finishes after control returned to the caller.
        self.end.synchronize()
        self._pending = None
        self._active = False
        if self.start is not None:
            self.elapsed_ms = self.start.elapsed_time(self.end)
        if self.check_enabled:
            self.check(output=output)

    def run(self, *, local_finished=None, output=None, scores=None):
        """Synchronous entry point for callers that have already joined RDMA returns."""
        try:
            self.enqueue(local_finished=local_finished, output=output, scores=scores)
        except BaseException:
            self.join()
            raise
        self.finish()

    def bind_routes(self, inputs, token_lists):
        """Replace live domains while retaining the registered storage and compiled launch."""
        inverse = inverse_token_rows(token_lists, self.num_tokens)
        self.inputs, self.token_lists = tuple(inputs), token_lists
        self.rows.copy_(self.torch.tensor([row + [len(tokens), 0] for row, tokens in zip(inverse, token_lists)],
                                          dtype=self.rows.dtype, device=self.rows.device))

    def check(self, *, output=None):
        """Independent scatter/add reference, bounded to 4096 output rows."""
        torch = self.torch
        output = self.output if output is None else output
        for start in range(0, self.num_tokens, 4096):
            end = min(start + 4096, self.num_tokens)
            expected = torch.zeros((end - start, self.width), dtype=torch.float32,
                                   device=output.device)
            for tensor, tokens in zip(self.inputs, self.token_lists):
                selected = [(row, token - start) for row, token in enumerate(tokens)
                            if start <= token < end]
                if selected:
                    rows, destinations = zip(*selected)
                    rows = torch.tensor(rows, dtype=torch.int64, device=tensor.device)
                    destinations = torch.tensor(destinations, dtype=torch.int64, device=tensor.device)
                    values = tensor[:, rows, :].permute(1, 0, 2).reshape(len(selected), self.width)
                    expected.index_add_(0, destinations, values.float())
            torch.testing.assert_close(output[start:end], expected.to(output.dtype),
                                       rtol=0, atol=0)
        print("Inter-node combine reference check: PASSED", flush=True)


class InterNodeCombine(TokenOrderCombine):
    def __init__(self, combine, options, *, defer_routes=False):
        inputs, token_lists, num_tokens, rows = self._init_route_data(combine, defer_routes=defer_routes)
        capacity_buffers = None
        if combine.dynamic_capacity is not None:
            capacity_buffers = tuple(
                combine.storage_for_node(node) if node == combine.exchange.node
                else combine.rdma_return.receive_storage[node] for node in combine.nodes)
        per_group = getattr(options, "inter_node_combine_per_group", False)
        # With one domain the local producer publishes the same inclusive
        # group count. Keep the finished-event dependency and reset ordering.
        prefix = None
        if per_group:
            prefix = (combine.ready_groups.data_ptr() if len(combine.nodes) == 1
                      else combine.rdma_return.receive_device_prefix)
        super().__init__(inputs, token_lists, num_tokens, options.check_inter_node_combine,
                         collect_statistics=getattr(options, "collect_statistics", True),
                         ctas=options.inter_node_combine_ctas, capacity_buffers=capacity_buffers,
                         prepared_rows=rows,
                         receive_prefix=prefix,
                         cancel=combine.cancel if per_group else None,
                         group_tiles=combine.group_tiles if per_group else 1,
                         score_buffers=(tuple(combine.score_storage.scores[i] if node == combine.exchange.node
                                              else combine.rdma_return.receive_scores[node]
                                              for i, node in enumerate(combine.nodes))
                                        if getattr(combine, "score_storage", None) is not None else None))
        row_builder = "native" if self._build_rows is not None else "python"
        schedule = "per input group" if per_group else "after local combine and any RDMA returns"
        print(f"Inter-node combine: CTAs={self.num_ctas}, output={tuple(self.output.shape)} row-major, "
              f"original token order; runs {schedule}, "
              f"row_builder={row_builder}", flush=True)

    @staticmethod
    def _live_inputs(combine):
        return tuple(combine.outputs[node] if node == combine.exchange.node else combine.rdma_return.received[node]
                     for node in combine.nodes)

    def _init_route_data(self, combine, *, defer_routes=False):
        self._exchange = combine.exchange
        self._nodes = (ctypes.c_int32 * len(combine.nodes))(*combine.nodes)
        inputs = self._live_inputs(combine)
        num_tokens = combine.dynamic_capacity
        self._build_rows = (getattr(self._exchange.library, "rdma_proxy_build_inter_node_combine_rows", None)
                            if num_tokens is not None else None)
        if self._build_rows is None:
            token_lists, num_tokens = self._read_token_lists()
            return inputs, token_lists, num_tokens, None

        torch = self._exchange.torch
        device = inputs[0].device
        self._build_rows.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64,
                                     ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64]
        self._build_rows.restype = ctypes.c_int
        maps = getattr(self._exchange, "return_maps", None)
        shape = (len(self._nodes), num_tokens + 2)
        self.rows_host = None
        if maps is None or not defer_routes:
            self.rows_host = torch.empty(shape, dtype=torch.int32, device="cpu",
                                         pin_memory=maps is None and device.type == "cuda")
        rows = maps.inter_rows if maps is not None else torch.empty(shape, dtype=torch.int32, device=device)
        if not defer_routes:
            self._upload_native_rows(inputs, rows, num_tokens)
            if maps is not None:
                self.rows_host = None
        return inputs, None, num_tokens, rows

    def _upload_native_rows(self, inputs, rows, num_tokens):
        if self.rows_host is None:
            self.rows_host = self._exchange.torch.empty_like(rows, device="cpu", pin_memory=rows.is_cuda)
        host = self.rows_host
        self._exchange.require(self._build_rows(
            self._exchange.handle, self._nodes, len(self._nodes), num_tokens,
            ctypes.cast(host.data_ptr(), ctypes.POINTER(ctypes.c_int32)), host.numel()))
        if host[:, -2].tolist() != [tensor.shape[1] for tensor in inputs]:
            raise ValueError("outgoing x3 lengths disagree with inter-node input views")
        # Complete the DMA read before a subsequent generation can reuse host storage.
        rows.copy_(host)

    def _read_token_lists(self):
        exchange = self._exchange
        query = exchange.library.rdma_proxy_get_outgoing_token_indices
        query.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64),
                          ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                          ctypes.POINTER(ctypes.c_uint64)]
        query.restype = ctypes.c_int
        token_lists = []
        num_tokens = None
        for node in self._nodes:
            count, total = ctypes.c_uint64(), ctypes.c_uint64()
            exchange.require(query(exchange.handle, node, None, 0,
                                   ctypes.byref(count), ctypes.byref(total)))
            indices = (ctypes.c_uint64 * count.value)()
            exchange.require(query(exchange.handle, node, indices, count.value,
                                   ctypes.byref(count), ctypes.byref(total)))
            if num_tokens is not None and num_tokens != total.value:
                raise ValueError("inconsistent original token count")
            num_tokens = total.value
            token_lists.append(list(indices))
        return token_lists, num_tokens

    def refresh_routes(self, combine):
        inputs = self._live_inputs(combine)
        if self._build_rows is not None:
            self._upload_native_rows(inputs, self.rows, self.num_tokens)
            self.inputs, self.token_lists = inputs, None
            return
        token_lists, num_tokens = self._read_token_lists()
        if num_tokens != self.num_tokens:
            raise ValueError("original token capacity changed during dynamic routing")
        self.bind_routes(inputs, token_lists)

    def bind_return_views(self, combine, outgoing_counts):
        inputs = self._live_inputs(combine)
        if [t.shape[1] for t in inputs] != list(outgoing_counts):
            raise ValueError("outgoing x3 lengths disagree with inter-node input views")
        self.inputs, self.token_lists = inputs, None

    def check(self, *, output=None):
        # Fetch original x3 independently for the numerical reference after the kernel finishes.
        if self.token_lists is None:
            token_lists, num_tokens = self._read_token_lists()
            if num_tokens != self.num_tokens:
                raise ValueError("original token capacity changed during inter-node check")
            if [len(tokens) for tokens in token_lists] != [tensor.shape[1] for tensor in self.inputs]:
                raise ValueError("outgoing x3 lengths disagree with inter-node input views")
            self.token_lists = token_lists
        super().check(output=output)
