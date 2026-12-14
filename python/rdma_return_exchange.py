"""Same-node return storage and IPC control plane for the embedded proxy."""

from contextlib import ExitStack
import ctypes
import os
import selectors
import tempfile
import time


class ReturnCopy(ctypes.Structure):
    _fields_ = [
        ("source", ctypes.c_size_t), ("destination", ctypes.c_size_t),
        ("capacity_bytes", ctypes.c_uint64), ("row_index", ctypes.c_uint64),
        ("peer", ctypes.c_int32),
    ]


class _CompletionWakeups:
    """Rank-local FIFO notifications. The shared exchange owns the stage values and errors."""

    def __init__(self, control):
        self.control = control
        self.writers = []
        with ExitStack() as setup:
            self.directory = tempfile.TemporaryDirectory(dir=control.path.parent)
            directory = setup.enter_context(self.directory)
            self.path = os.path.join(directory, "ready")
            os.mkfifo(self.path, 0o600)
            self.reader = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
            setup.callback(os.close, self.reader)
            self.selector = setup.enter_context(selectors.DefaultSelector())
            self.selector.register(self.reader, selectors.EVENT_READ)
            self.resources = setup.pop_all()

    def connect(self, paths):
        for rank, path in enumerate(paths):
            if rank != self.control.rank:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                self.writers.append(fd)
                self.resources.callback(os.close, fd)

    def notify(self):
        for fd in self.writers:
            try:
                os.write(fd, b"\x01")
            except BlockingIOError:
                pass  # A full pipe already contains a wakeup.
            except BrokenPipeError:
                pass  # A peer can already have left during abort.

    def gather(self, stage, value):
        deadline = time.monotonic() + self.control.timeout
        # state(stage, value) publishes and returns a snapshot under one file lock.
        state = self.control.state(stage, value)
        if len(state[stage]) == self.control.world:
            self.notify()
        while True:
            if state.get("error"):
                raise RuntimeError(f"Token exchange worker failed: {state['error']}")
            values = state[stage]
            if len(values) == self.control.world:
                return [values[str(rank)] for rank in range(self.control.world)]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Token exchange timed out at {stage}; arrived: {list(values)}")
            # epoll accepts a signed 32-bit millisecond timeout.
            if self.selector.select(min(remaining, 86400)):
                if not os.read(self.reader, 4096):
                    raise RuntimeError(f"Local completion peers disconnected at {stage}")
            # Notifications can coalesce or belong to an earlier stage. Only
            # this stage's complete shared record releases its readers.
            state = self.control.state()

    def close(self):
        self.resources.close()


def _readers_done_at_iteration_done(options, post_combine_local_done):
    # The split worker joins the inter-node stream, which waits on the local
    # combine event, before publishing iteration_done. Checked runs keep the
    # explicit reader barrier through return and combine validation.
    return (post_combine_local_done
            and not options.check_return_token_results
            and not options.check_intra_node_combine
            and not options.check_rdma_return_token_results
            and not options.check_inter_node_combine
            and not options.check_projections)


def _completion_barriers(options, settings):
    # The return-only result exposes peer row counts. With combine, only
    # validation consumes them. Older local workers always enter this collective.
    needs_counts = (not options.intra_node_combine or options.check_return_token_results
                    or options.check_intra_node_combine
                    or not all(peer.get("optional_return_counts", False) for peer in settings))
    # A worker missing the advertisement will enter the original local gather.
    needs_combine_done = (options.intra_node_combine and
                          not all(peer.get("readers_done_at_iteration_done", False) for peer in settings))
    return needs_counts, needs_combine_done


class ReturnExchange:
    """One receive slot per (computing peer, original source node).

    C++ owns the return stream. All exported tensors, pinned counts, and the down
    event stay alive until native shutdown and the imports-closed barrier.
    """

    def __init__(self, torch, library, handle, down, options, node, rank, device, iterations, *,
                 post_combine_local_done=False):
        startup_begin = time.monotonic()

        def trace_startup(message):
            if getattr(options, "trace_down_ready", False):
                elapsed = time.monotonic() - startup_begin
                print(f"[node={node} gpu={device}] return startup +{elapsed:.3f}s: {message}",
                      flush=True)

        trace_startup("loading CUDA IPC helpers")
        from run.token_exchange import CudaCopies, SharedExchange
        from run.hopper_stream_gather_table_gemm import export_cuda_ipc_allocation

        self.torch, self.library, self.handle, self.down = torch, library, handle, down
        self.rank, self.device = rank, device
        self.node = node
        self.world = int(os.environ["LOCAL_WORLD_SIZE"])
        trace_startup("opening local shared control")
        self.control = SharedExchange(rank, self.world, options.return_token_timeout,
                                      namespace=f"rdma-return-node{node}")
        self.exports = []
        trace_startup("binding CUDA runtime and allocating pinned counts")
        self.cuda = CudaCopies()
        self.outputs = down.inputs.output_buffers()
        self.check_enabled = options.check_return_token_results
        self.return_maps = None
        self.score_enabled = getattr(options, "score_returns", False)
        self.score_columns = down.score_storage.scores.shape[-1] if self.score_enabled else 0
        self.score_bytes = down.score_storage.scores[0].numel() * 4 if self.score_enabled else 0
        self.received_scores = {}
        self.received = {}
        self.received_valid_rows = {}
        self.rows_host = torch.empty(len(self.outputs), dtype=torch.int64, pin_memory=True)
        if getattr(down, "cpu_scatter_counts", None) is not None:
            self.rows_host.copy_(down.cpu_scatter_counts)
        self.down_done = torch.cuda.Event()
        self.down_done.record()
        trace_startup("initial CUDA synchronization")
        torch.cuda.synchronize(device)
        self.closed = False
        self.wakeups = None
        self.completion_wait_ns = {} if getattr(options, "collect_statistics", True) else None
        try:
            if self.world < 2:
                raise ValueError("return-token-results requires at least two local GPUs")
            sources = list(down.up.source_pairs)
            nodes = sorted({source_node for source_node, _ in sources})
            if set(sources) != {(n, g) for n in nodes for g in range(self.world)}:
                raise ValueError("return-token-results requires all global source buffers")
            signature = [nodes, str(self.outputs[0].dtype), down.combine_rows,
                         int(down.up.x_buffers[0].shape[1]), options.down_n_tile_major_output,
                         options.down_tile_n, options.down_max_swizzle_size,
                         options.return_token_results_per_group, self.check_enabled, iterations,
                         options.intra_node_combine, options.check_intra_node_combine,
                         options.intra_node_combine_n_tile_major_output,
                         options.intra_node_combine_publish_ready,
                         options.rdma_return_token_results, options.check_rdma_return_token_results,
                         options.rdma_return_chunk_bytes,
                         options.inter_node_combine, options.check_inter_node_combine,
                         os.environ.get("CUDA_VISIBLE_DEVICES")]
            if self.score_enabled:
                signature.append("fp32_score_returns_v1")
                if self.score_columns != 8:
                    signature.append(self.score_columns)
            trace_startup(f"configuration exchange: waiting for {self.world} local ranks")
            self.wakeups = _CompletionWakeups(self.control)
            settings = self.control.gather("configuration", {
                "signature": signature, "device": device, "sources": sources, "completion_fifo": self.wakeups.path,
                "optional_return_counts": True,
                "readers_done_at_iteration_done": _readers_done_at_iteration_done(options, post_combine_local_done),
            })
            if any(item["signature"] != signature for item in settings):
                raise ValueError("return layouts/options must match across local ranks")
            self.needs_return_counts, self.needs_combine_done = _completion_barriers(options, settings)
            paths = [item.get("completion_fifo") for item in settings]
            if all(paths):
                self.wakeups.connect(paths)
            else:
                # Older local workers still publish through the same shared record.
                self.wakeups.close()
                self.wakeups = None
            self.settings = settings
            trace_startup(f"allocating {(self.world - 1) * len(nodes)} receive buffers")
            if self.score_enabled:
                from meon.score_gradients import ScoreReturnStorage
                enable = library.rdma_proxy_enable_score_returns
                enable.argtypes, enable.restype = [ctypes.c_void_p], ctypes.c_int
                self.require(enable(handle))
            for peer in range(self.world):
                if peer != rank:
                    for source_node in nodes:
                        if self.score_enabled:
                            buf = ScoreReturnStorage(torch, self.outputs[0], 1, down.combine_rows,
                                                     down.up.x_buffers[0].shape[1], self.score_columns)
                            self.received[peer, source_node] = buf.payload.view_as(self.outputs[0])
                            self.received_scores[peer, source_node] = buf.scores[0]
                        else:
                            self.received[peer, source_node] = torch.empty_like(self.outputs[0])
            allocations = {}
            trace_startup(f"exporting CUDA IPC allocations: receives={len(self.received)} "
                          f"validation_outputs={len(self.outputs) if self.check_enabled else 0}")
            for (peer, source_node), tensor in self.received.items():
                exported = export_cuda_ipc_allocation(tensor)
                self.exports.append(exported)
                allocations[f"{peer}:{source_node}"] = [
                    exported.handle_hex, exported.allocation_offset_bytes,
                    tensor.numel() * tensor.element_size() + self.score_bytes,
                ]
            # Optional validation imports producing outputs to compare exact bytes.
            output_allocations = {}
            if self.check_enabled:
                for index, tensor in enumerate(self.outputs):
                    exported = export_cuda_ipc_allocation(tensor)
                    self.exports.append(exported)
                    output_allocations[str(index)] = [
                        exported.handle_hex, exported.allocation_offset_bytes,
                    ]
            trace_startup("CUDA IPC exports complete; synchronizing device")
            torch.cuda.synchronize(device)
            trace_startup("allocation metadata exchange: waiting for local ranks")
            self.metadata = self.control.gather(
                "allocations", {"received": allocations, "outputs": output_allocations})
            copies = []
            for index, (source_node, peer) in enumerate(sources):
                if peer == rank:
                    continue
                entry = self.metadata[peer]["received"][f"{rank}:{source_node}"]
                trace_startup(f"opening CUDA IPC destination: peer={peer} source_node={source_node}")
                destination = self.cuda.peer_pointer(entry[:2], device, settings[peer]["device"])
                tensor = self.outputs[index]
                capacity = tensor.numel() * tensor.element_size() + self.score_bytes
                if self.score_enabled and entry[2] != capacity:
                    raise ValueError("peer return allocation size mismatch")
                copies.append(ReturnCopy(tensor.data_ptr(), destination, min(entry[2], capacity), index, peer))
            configure = library.rdma_proxy_configure_return_copies
            configure.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ReturnCopy), ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
                ctypes.c_size_t,
            ]
            configure.restype = ctypes.c_int
            self.arm_fn = library.rdma_proxy_arm_return_copies
            self.arm_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            self.arm_fn.restype = ctypes.c_int
            width = int(down.up.x_buffers[0].shape[1])
            tile = options.down_tile_n if options.down_n_tile_major_output else 0
            group_tiles = min(options.down_max_swizzle_size,
                              (width + options.down_tile_n - 1) // options.down_tile_n)
            descriptors = (ReturnCopy * len(copies))(*copies)
            trace_startup(f"configuring native return stream: copies={len(copies)}")
            self.require(configure(
                handle, descriptors, len(copies),
                ctypes.cast(self.rows_host.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
                len(self.outputs), width, tile, group_tiles, self.outputs[0].element_size(),
                int(options.return_token_results_per_group), self.down_done.cuda_event))
            down.return_exchange = self
            trace_startup("native return stream configured; waiting for local ranks")
            self.control.gather("configured")
            trace_startup("return exchange ready")
            if self.wakeups is not None:
                # All peers have opened their writers. Descriptors suffice from
                # here, even if a worker is killed during the measured run.
                self.wakeups.directory.cleanup()
            completion_mode = "fifo" if self.wakeups is not None else "poll"
            if not self.needs_return_counts and not self.needs_combine_done:
                completion_mode = "iteration_done"
            print(f"Return copies configured: receive_slots={len(self.received)} "
                  f"mode={'per-group' if options.return_token_results_per_group else 'whole-buffer'} "
                  f"stream=dedicated-nonblocking local_completion={completion_mode}; "
                  "return completion/barrier excluded from GEMM timing",
                  flush=True)
        except BaseException as error:
            trace_startup(f"return setup failed: {error}")
            # Retain allocations/imports even if notifying a peer also fails.
            _failed_exchanges.append(self)
            self._abort_completion(str(error))
            raise

    def require(self, status):
        if status:
            message = self.library.rdma_proxy_last_error()
            raise RuntimeError(message.decode() if message else "return-copy operation failed")

    def bind_down(self, down):
        """Keep IPC bases and the pinned count pointer while replacing epoch metadata."""
        if tuple(t.data_ptr() for t in down.output_buffers()) != tuple(t.data_ptr() for t in self.outputs):
            raise ValueError("routing refresh changed a registered return-copy source")
        down.return_exchange = self
        down.intra_node_combine = self.down.intra_node_combine
        self.down = down
        if down.cpu_scatter_counts is not None and down.cpu_scatter_counts is not self.rows_host:
            self.rows_host.copy_(down.cpu_scatter_counts)
        if down.intra_node_combine is not None and getattr(self, "return_maps", None) is None:
            down.intra_node_combine.refresh_routes()

    def publish_counts(self):
        # Called on the compute stream after mapping, before down GEMM. Seeing a
        # positive system-release ready prefix establishes that this D2H is done.
        if getattr(self.down, "cpu_scatter_counts", None) is None:
            self.rows_host.copy_(self.down.combine_valid_rows, non_blocking=True)

    def arm(self, iteration):
        # The event must be recorded before C++ may query this generation.
        self.down_done.record()
        self.require(self.arm_fn(self.handle, iteration))

    def arm_and_bind_maps(self, iteration):
        # The down launch is on this stream, and scatter's host counts are ready.
        # Return copies can progress while the independent map upload is joined.
        self.arm(iteration)
        self.down.intra_node_combine.bind_return_maps(iteration)

    def gather_completion(self, phase, iteration, value=True):
        stage = f"{phase}-{iteration}"
        gather = self.wakeups.gather if self.wakeups is not None else self.control.gather
        if self.completion_wait_ns is None:
            return gather(stage, value)
        start = time.perf_counter_ns()
        result = gather(stage, value)
        self.completion_wait_ns[phase] = time.perf_counter_ns() - start
        return result

    def _abort_completion(self, message):
        try:
            self.control.state("error", message)
            if self.wakeups is not None:
                self.wakeups.notify()
        finally:
            if self.wakeups is not None:
                self.wakeups.close()
                self.wakeups = None

    def finish_iteration(self, iteration):
        # Caller already waited for native outgoing-return completion. The
        # all-rank barrier establishes incoming completion before reuse.
        counts = self.rows_host.tolist()
        all_counts = self.gather_completion("done", iteration, counts)
        for peer, source_node in self.received:
            index = self.settings[peer]["sources"].index([source_node, self.rank])
            self.received_valid_rows[peer, source_node] = all_counts[peer][index]
        if self.check_enabled:
            self.check()
            self.control.gather(f"checked-{iteration}")

    def check(self):
        """Exact physical-prefix comparison; GEMM arithmetic has separate tests."""
        stream = self.torch.cuda.current_stream(self.device).cuda_stream
        width = int(self.down.up.x_buffers[0].shape[1])
        tile = self.down.combine_tile_n
        physical_width = ((width + tile - 1) // tile) * tile if tile else width
        for (peer, source_node), actual in self.received.items():
            count = self.received_valid_rows[peer, source_node]
            elements = count * physical_width
            if not elements:
                continue
            index = self.settings[peer]["sources"].index([source_node, self.rank])
            pointer = self.cuda.peer_pointer(
                self.metadata[peer]["outputs"][str(index)], self.device,
                self.settings[peer]["device"])
            expected = self.torch.empty(elements, dtype=actual.dtype, device=actual.device)
            self.cuda.call("cudaMemcpyPeerAsync", expected.data_ptr(), self.device, pointer,
                           self.settings[peer]["device"],
                           elements * actual.element_size(), stream)
            self.cuda.call("cudaStreamSynchronize", stream)
            self.torch.testing.assert_close(
                actual.view(-1)[:elements].view(self.torch.uint8),
                expected.view(self.torch.uint8), rtol=0, atol=0)
        print("Return-copy reference check: PASSED", flush=True)

    def close(self, success):
        """Called only after native shutdown has stopped and drained submissions."""
        if self.closed:
            return
        self.closed = True
        if not success:
            _failed_exchanges.append(self)
            self._abort_completion("return exchange aborted")
            return
        try:
            self.control.gather("workers_stopped")
            self.cuda.close()
            self.control.gather("imports_closed")
            for exported in self.exports:
                exported.release()
            if self.wakeups is not None:
                self.wakeups.close()
                self.wakeups = None
            self.control.close()
            # Counter release alone does not destroy the exported storages.
            # Break down -> exchange -> down so they are reclaimed before
            # PyTorch's CUDA IPC globals are destroyed at interpreter shutdown.
            self.network_return = None
            self.return_maps = None
            self.down.intra_node_combine = None
            self.down.return_exchange = None
            self.down = None
            self.exports.clear()
            self.outputs = ()
            self.received.clear()
            if getattr(self, "score_enabled", False):
                self.received_scores.clear()
            self.received_valid_rows.clear()
        except BaseException:
            _failed_exchanges.append(self)
            raise


# Exceptional teardown must not free storage that another process may still use.
_failed_exchanges = []
