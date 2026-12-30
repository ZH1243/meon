"""Worker handoff from the benchmark's per-epoch metadata to the production proxy."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import io
import itertools
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import rdma_proxy_worker as worker
import rdma_return_exchange as returns


class BenchmarkRoutingWorkerTests(unittest.TestCase):
    def test_local_iteration_done_query_and_older_native_libraries(self):
        old = SimpleNamespace()
        self.assertTrue(worker.local_iteration_done_enabled(old, 11, dynamic=True))
        self.assertFalse(worker.local_iteration_done_enabled(old, 11, dynamic=False))

        def query(handle, result):
            self.assertEqual(handle, 11)
            result._obj.value = 1
            return 0

        library = SimpleNamespace(rdma_proxy_local_iteration_done_enabled=query)
        self.assertTrue(worker.local_iteration_done_enabled(library, 11, dynamic=False))
        library.rdma_proxy_local_iteration_done_enabled = Mock(return_value=0)
        self.assertFalse(worker.local_iteration_done_enabled(library, 11, dynamic=False))
        library.rdma_proxy_local_iteration_done_enabled = Mock(return_value=-1)
        library.rdma_proxy_last_error = lambda: b"injected query failure"
        with self.assertRaisesRegex(RuntimeError, "injected query failure"):
            worker.local_iteration_done_enabled(library, 11, dynamic=True)

    def test_index_allocator_returns_the_exchange_slot_for_each_global_source(self):
        capacity = 80
        arrays = [SimpleNamespace(address=2**40 + rank * 4096, capacity=capacity) for rank in range(16)]
        weights = [SimpleNamespace(address=2**40 + (16 + rank) * 4096, capacity=capacity) for rank in range(16)]
        for slots, dtype in ((arrays, "int32"), (weights, "fp32")):
            for array in slots:
                array.tensor = SimpleNamespace(
                    data_ptr=lambda array=array: array.address, dtype=dtype, device="cuda:3",
                    shape=(capacity,), stride=lambda: (1,), numel=lambda: capacity, element_size=lambda: 4)
        torch = SimpleNamespace(as_tensor=lambda array: array.tensor, device=lambda typ, idx: f"{typ}:{idx}",
                                bfloat16="bf16", float16="fp16", float32="fp32", int32="int32")
        buffers = worker.TorchDeviceBuffers(torch, 3, node_rank=1, local_gpu_index=3, num_gpus_per_node=8)
        arrays[-1].tensor.device = "cuda:0"
        with self.assertRaisesRegex(RuntimeError, "source 15"):
            buffers.bind_benchmark_index_arrays(arrays, 8, capacity)
        self.assertFalse(buffers.benchmark_index_views)
        arrays[-1].tensor.device = "cuda:3"
        weights[8].tensor.dtype = "int32"
        with self.assertRaisesRegex(RuntimeError, "source 8"):
            buffers.bind_benchmark_index_arrays(arrays, 8, capacity, weights)
        self.assertFalse(buffers.benchmark_index_views)
        weights[8].tensor.dtype = "fp32"
        buffers.bind_benchmark_index_arrays(arrays, 8, capacity, weights)
        for kind, element_type, slots in ((worker.DEVICE_BUFFER_ROUTER_A_IDX, worker.DEVICE_BUFFER_INT32, arrays),
                                          (worker.DEVICE_BUFFER_ROUTER_ROUTE_WEIGHTS, worker.DEVICE_BUFFER_FP32, weights)):
            for rank in reversed(range(16)):
                node, gpu = divmod(rank, 8)
                key = kind, -1, node, gpu
                request = worker.DeviceBufferRequest(
                    C.sizeof(worker.DeviceBufferRequest), 1, kind,
                    element_type, -1, node, gpu, 1, capacity * 4, (C.c_uint64 * 2)(capacity, 0))
                self.assertEqual(buffers.callback(None, C.pointer(request)), slots[rank].address)
                self.assertIs(buffers.tensors[key], slots[rank].tensor)
        with self.assertRaisesRegex(RuntimeError, "before the first"):
            buffers.bind_benchmark_index_arrays(arrays, 8, capacity)

    def test_exchange_capacity_exceeds_local_expert_fanout(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")

        # 64 experts, top-16. The native pooled gather binds just four
        # entries per token while the registered exchange slots hold 16.
        source = torch.empty(5 * 16, dtype=torch.int32)
        weights = torch.empty_like(source, dtype=torch.float32)
        buffers = worker.TorchDeviceBuffers(torch, 0, node_rank=0, local_gpu_index=0, num_gpus_per_node=8)
        for kind, dtype, slot in ((worker.DEVICE_BUFFER_ROUTER_A_IDX, worker.DEVICE_BUFFER_INT32, source),
                                  (worker.DEVICE_BUFFER_ROUTER_ROUTE_WEIGHTS, worker.DEVICE_BUFFER_FP32, weights)):
            buffers.benchmark_index_views[kind] = {(-1, 1, 7): (slot, None)}
            request = worker.DeviceBufferRequest(C.sizeof(worker.DeviceBufferRequest), 1, kind,
                dtype, -1, 1, 7, 1, 20 * 4, (C.c_uint64 * 2)(20, 0))
            self.assertEqual(buffers.callback(None, C.pointer(request)), slot.data_ptr())
            self.assertEqual(buffers.tensors[kind, -1, 1, 7].shape, (20,))

    def test_shorthand_and_native_cli(self):
        environment = dict(LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", RANK="0", WORLD_SIZE="1", GROUP_RANK="0")
        base = ["worker", "--dry-run", "--library=unused", "--cuda-device-map=0", "--rdma-device-map=unused"]
        for flags, expected in (
            (["--benchmark-metadata-exchange"], ["--router_dynamic_routing_enabled=true",
                                                 "--router_benchmark_metadata_enabled=true"]),
            (["--benchmark-metadata-exchange", "--no-benchmark-peer-reuse"],
             ["--router_dynamic_routing_enabled=true", "--router_benchmark_metadata_enabled=true"]),
            (["--no-benchmark-metadata-exchange", "--dynamic-routing"],
             ["--router_dynamic_routing_enabled=true", "--router_benchmark_metadata_enabled=false"]),
            (["--communication-only", "--router_benchmark_metadata_enabled=true", "--dynamic-routing"],
             ["--router_benchmark_metadata_enabled=true", "--router_dynamic_routing_enabled=true"]),
            (["--benchmark-metadata-exchange", "--no-benchmark-metadata-validation"],
             ["--router_dynamic_routing_enabled=true", "--router_benchmark_metadata_enabled=true",
              "--router_benchmark_metadata_validation_enabled=false"]),
            (["--no-benchmark-metadata-validation", "--benchmark-metadata-validation"],
             ["--router_benchmark_metadata_validation_enabled=true"]),
            (["--router_benchmark_metadata_validation_enabled=false"],
             ["--router_benchmark_metadata_validation_enabled=false"]),
            (["--no-benchmark-metadata-validation", "--router_benchmark_metadata_validation_enabled=true"],
             ["--router_benchmark_metadata_validation_enabled=true",
              "--router_benchmark_metadata_validation_enabled=false"]),
            ([], []),
        ):
            output = io.StringIO()
            with self.subTest(flags=flags), patch.dict(os.environ, environment), patch.object(sys, "argv", base + flags):
                with contextlib.redirect_stdout(output):
                    self.assertEqual(worker.main(), 0)
                derived = output.getvalue().splitlines()[-1].split()
                self.assertNotIn("--no-benchmark-peer-reuse", derived)
                observed = [arg for arg in derived if arg.startswith(("--router_dynamic_routing_enabled=",
                                                                       "--router_benchmark_metadata_enabled=",
                                                                       "--router_benchmark_metadata_validation_enabled="))]
                self.assertEqual(observed, expected)

    def test_legacy_library_rejects_enabled_config_and_respects_override(self):
        lib = SimpleNamespace()
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "test.json"
            config.write_text('{"router_benchmark_metadata_enabled": true}')
            argv = ["worker", "--config", str(config)]
            with self.assertRaisesRegex(RuntimeError, "benchmark metadata exchange requires rebuilding"):
                worker.open_benchmark_metadata(lib, 1, argv, None, None)
            self.assertIsNone(worker.open_benchmark_metadata(
                lib, 1, [*argv, "--router_benchmark_metadata_enabled=false"], None, None))

    def test_staging_uses_the_local_source_including_nonzero_rank(self):
        buffers = worker.TorchDeviceBuffers.__new__(worker.TorchDeviceBuffers)
        buffers.node_rank, buffers.local_gpu_index = 1, 5
        source, destination = object(), object()
        buffers.tensors = {(worker.DEVICE_BUFFER_RDMA_SEND, -1, -1, -1): source,
                           (worker.DEVICE_BUFFER_NVLINK_RECEIVE, -1, 1, 5): destination,
                           (worker.DEVICE_BUFFER_NVLINK_RECEIVE, -1, 0, 5): object(),
                           (worker.DEVICE_BUFFER_NVLINK_RECEIVE, -1, 1, 0): object()}
        self.assertEqual(buffers.benchmark_staging_buffers(), (source, destination))

    def run_worker(self, *, compute=False, fail_epoch=None, scatter_publication=None,
                   tile_major=True, has_reservation_api=True, rows_per_epoch=(1, 0), down_factory=None,
                   native_returns=False, early=False, concurrent_publication=False, native_publication=False,
                   fail_prepare=False, fail_up=False, fail_local=False, fail_bind=False, inactive_epoch=None,
                   inter_combine=False, need_counts=False, fail_inter_epoch=None, split_api=True, trace_up_launch=False,
                   metadata_before_staging=False, fail_staging=False, up_gemm_bind_thread="coordinator",
                   fail_stats=False, fail_stream_entry=False, weighted_routes=False, benchmark_native_forwarding=True,
                   benchmark_peer_reuse=True, down_output_reset="before-down", fail_done_epoch=None, backward=False,
                   first_reserved=False, ready_replay=False, fail_scatter_reservation=False, training_driver=None,
                   native_training_control=False, up_gemm_workspace_capacity_factor=1.5, trace_return_tail=False,
                   prebind_combine_output=False, fail_prebind_epoch=None, combine_per_group=False, fail_receive_epoch=None,
                   worker_check=None, defer_completion=None, iteration_done=None, proxy=None, abort_event=None,
                   hold_payload_until_save=(), on_phase=None, receiver_support="all", world_size=16, score_launch=None,
                   overlap_save=False, save_gather_ctas=None, reserve_save=True, trace_save=False,
                   overlap_forward_input_copy=False, forward_down_sm_count=None, forward_combine_ctas=None):
        events, output = [], io.StringIO()
        saving = {epoch: threading.Event() for epoch in hold_payload_until_save}

        def status(name):
            def status_call(*args):
                if native_publication and name == "prepare":
                    test.assertIs(current_stream(0), setup_stream)
                events.append((name, *args[1:]))
                if on_phase and name in ("iteration-done", "gradient-returns-done", "forward-done", "release-forward"):
                    on_phase(name, args[1])
                if name == "iteration-done" and iteration_done:
                    iteration_done(args[1])
                if name == "iteration-done" and args[1] == fail_done_epoch:
                    return -1
                if name == "reserve_scatter" and fail_scatter_reservation:
                    return -1
                return 0
            return status_call

        def write(value):
            def write_pointer(*args):
                args[-1]._obj.value = value
                return 0
            return write_pointer

        def create(argc, argv):
            args = argv[:argc]
            self.assertEqual(b"--router_call_agreement_enabled=true" in args, bool(training_driver and not backward))
            self.assertEqual(b"--router_delayed_backward_enabled=true" in args, bool(training_driver and backward))
            return 99

        library = SimpleNamespace(
            rdma_proxy_create=create, rdma_proxy_initialize=status("init"),
            rdma_proxy_enable_epoch_receivers=status("enable-epoch-receivers"),
            rdma_proxy_benchmark_metadata_enabled=write(True),
            rdma_proxy_get_num_iterations=write(len(rows_per_epoch)),
            rdma_proxy_get_computation_num_tokens=write(rows_per_epoch[0]),
            rdma_proxy_prepare_iteration=status("prepare"), rdma_proxy_run_iteration=status("payload"),
            rdma_proxy_record_computation_end=status("up_end"), rdma_proxy_get_computation_elapsed_ms=write(1.0),
            rdma_proxy_finish=status("finish"), rdma_proxy_shutdown=status("shutdown"), rdma_proxy_destroy=status("destroy"),
        )
        if split_api:
            library.rdma_proxy_run_iteration_payload = status("payload-ready")
            library.rdma_proxy_complete_iteration = status("iteration-done")
        if combine_per_group:
            enqueued = [threading.Event() for _ in rows_per_epoch]
            def wait_for_consumer(handle, epoch):
                self.assertTrue(enqueued[epoch].wait(3), "worker waited for transport before submitting combine")
                if epoch in saving:
                    self.assertTrue(saving[epoch].wait(3), "worker waited for transport before saving")
                events.append(("payload-ready", epoch))
                if on_phase:
                    on_phase("payload-ready", epoch)
                if epoch == fail_receive_epoch:
                    raise RuntimeError("injected RDMA receive failure")
                return 0
            library.rdma_proxy_run_iteration_payload = wait_for_consumer
            if world_size > 8:
                library.rdma_proxy_enable_rdma_return_receive_publication = Mock()
        if backward:
            library.rdma_proxy_complete_forward = status("forward-done")
            library.rdma_proxy_begin_training_forward = status("begin-forward")
            library.rdma_proxy_activate_saved_forward = status("activate-context")
            library.rdma_proxy_release_forward = status("release-forward")
            library.rdma_proxy_prepare_backward = status("backward-start")
            if proxy is not None and receiver_support != "missing":
                def prepare_receivers(handle, epoch, operation, rows):
                    events.append(("prepare-receivers", epoch, operation))
                    rows._obj.value = rows_per_epoch[epoch]
                    return 0
                library.rdma_proxy_prepare_backward_receivers = prepare_receivers
                library.rdma_proxy_resolve_backward_receivers = status("resolve-receivers")
            library.rdma_proxy_run_backward_payload = status("gradient-dispatch")
            library.rdma_proxy_start_backward_returns = status("gradient-returns-start")
            library.rdma_proxy_finish_backward_returns = status("gradient-returns-done")
        if native_training_control:
            from meon.control import CLOSE, CLOSE_ALL, DIAGNOSE, FINISH_SAVED, PROCEED

            def vote(handle, call, operation, epoch, failed, result):
                if call == FINISH_SAVED:
                    self.assertTrue(backward)
                    events.append(("saved-forward-done", epoch))
                    if on_phase:
                        on_phase("saved-forward-done", epoch)
                    else:
                        self.assertFalse(failed)
                else:
                    events.append(("call-vote", call, operation, epoch, failed))
                result._obj.value = CLOSE_ALL if call == CLOSE else DIAGNOSE if failed else PROCEED
                return 0
            library.rdma_proxy_training_vote_available = write(1)
            library.rdma_proxy_training_vote = vote
        if fail_done_epoch is not None:
            library.rdma_proxy_last_error = lambda: b"injected iteration_done failure"
        if fail_scatter_reservation:
            library.rdma_proxy_last_error = lambda: b"scatter upload warmup failed"
        if early:
            def arm(handle, epoch, stream, armed):
                events.append(("early-reset", epoch, stream))
                armed._obj.value = 1
                return 0
            library.rdma_proxy_prepare_early_up = arm
            library.rdma_proxy_cancel_early_up = status("cancel")
        if concurrent_publication:
            submitted = threading.Event()
            launch_released = threading.Event()

            def publish(handle, epoch):
                test.assertIsNot(threading.current_thread(), main_thread)
                test.assertTrue(submitted.wait(3), "coordinator did not overlap launch")
                if fail_local:
                    raise RuntimeError("injected local publication failure")
                events.append(("request-local", epoch))
                launch_released.set()
                return 0
            def cancel(handle, epoch):
                events.append(("cancel", epoch))
                launch_released.set()
                return 0

            library.rdma_proxy_prepare_local_publication = publish
            library.rdma_proxy_cancel_early_up = cancel
        bound_bytes = epoch_installed = 0
        native_state = worker.LOCAL_UNBOUND
        if native_publication:
            def bind(handle, stream, scatter, size):
                nonlocal bound_bytes, native_state
                test.assertEqual(stream, 42)
                if scatter is not None:
                    test.assertEqual(scatter._obj.scatter_addresses, 4096)
                events.append(("bind-publication", size))
                bound_bytes = size
                if native_state == worker.LOCAL_NEEDS_STORAGE:
                    test.assertGreaterEqual(size, rows_per_epoch[epoch_installed] * 16)
                    events.append(("native-request", epoch_installed))
                    native_state = worker.LOCAL_REQUESTED
                return 0

            def query(handle, epoch, state):
                test.assertEqual(epoch_installed, epoch)
                events.append(("query-state", epoch))
                state._obj.value = native_state
                return 0

            def unexpected_request(*args):
                test.fail("coordinator issued a duplicate publication request")

            library.rdma_proxy_bind_native_local_publication = bind
            library.rdma_proxy_get_native_local_publication = query
            library.rdma_proxy_prepare_local_publication = unexpected_request
        if fail_prepare or (native_publication and concurrent_publication):
            def prepare(handle, epoch):
                events.append(("prepare", epoch))
                overlap = epoch and rows_per_epoch[epoch] and native_publication and concurrent_publication
                if overlap:
                    test.assertTrue(submitted.wait(3), "coordinator and native up launch did not overlap")
                    if fail_up:
                        test.assertTrue(launch_released.wait(3), "setup waited for launch cancellation")
                        events.append(("setup-cancelled", epoch))
                        raise RuntimeError("setup observed a cancelled up launch")
                if epoch and fail_prepare:
                    raise RuntimeError("injected preparation failure")
                if overlap:
                    launch_released.set()
                return 0
            library.rdma_proxy_prepare_iteration = prepare
        if has_reservation_api:
            library.rdma_proxy_reserve_threaded_cpu_scatter = status("reserve_scatter")
            library.rdma_proxy_reserve_threaded_cpu_scatter_with_score_codes = status("reserve_score_scatter")
        buffers = SimpleNamespace(finish_initialization=lambda: events.append(("buffers",)),
                                  tensors_of_kind=lambda _: [object()] if first_reserved else [])
        test = self
        main_thread = threading.current_thread()
        bind_started, staging_released = threading.Event(), threading.Event()

        class Provider:
            has_score_slot_views = bool(training_driver and weighted_routes and has_reservation_api)
            supports_metadata_before_staging = metadata_before_staging
            reuse_after_agreement = proxy is not None and benchmark_peer_reuse
            fixed_order = False
            agreed_forward = None
            pending_submission = None
            uniform_iterations = False
            config = SimpleNamespace(num_tokens=8192)
            _all = staticmethod(lambda value: [value] * world_size)

            @staticmethod
            def _setup_step(description, work, *, gather_status=False):
                result = work()
                if description == "finishing compute reservation" and receiver_support == "mixed":
                    return [result] * 15 + [True]  # An older worker with native publication only.
                return [result] * world_size if gather_status else result

            def reserve_first_compute(self, enabled):
                if first_reserved:
                    test.assertTrue(enabled)
                    events.append(("reserve-first",))
                return first_reserved

            def begin_prepared_iterations(self, finish_setup):
                finish_setup()
                events.append(("startup-done",))
                self.uniform_iterations = True
                return True

            def retire_completed(self, epoch):
                if self.fixed_order and backward:
                    if on_phase:
                        on_phase("retire-training", epoch)
                    events.append(("retire-training", epoch))
                elif self.fixed_order:
                    if iteration_done:
                        iteration_done(epoch)
                    events.append(("retire-and-complete", epoch))
                events.append(("retire", epoch))

            def check_forward_ready(self, epoch):
                test.assertIsNone(self.agreed_forward)
                if epoch:
                    test.assertIn(("retire", epoch - 1), events)
                events.append(("check-reuse", epoch))

            def __init__(self, lib, handle, torch, device_buffers, *, concurrent_compute, weighted):
                self.library, self.handle = lib, handle
                self._check = lambda status, msg: test.assertEqual(status, 0, msg)
                self.device_indices = object() if native_publication else None
                test.assertIs(device_buffers, buffers)
                test.assertEqual(concurrent_compute, compute)
                test.assertEqual(weighted, weighted_routes)

            def agree_backward_mode(self, enabled, *, persistent=False, fixed_order=False, epoch_receivers=False):
                test.assertNotIn(("init",), events)
                test.assertIs(enabled, backward)
                test.assertEqual(persistent, bool(proxy and proxy.persistent))
                test.assertIs(fixed_order, bool(proxy and proxy.fixed_order))
                test.assertIs(epoch_receivers, bool(proxy and proxy.epoch_receivers))
                self.epoch_receivers = epoch_receivers
                self.fixed_order = fixed_order
                events.append(("mode", enabled))

            def connect(self, peer_reuse):
                test.assertEqual(peer_reuse, benchmark_peer_reuse)
                self.exposed = True
                events.append(("provider",))

            def enable_handoff_trace(self):
                test.assertTrue(trace_up_launch)
                events.append(("enable-handoff-trace",))

            def enable_native_forwarding(self):
                events.append(("enable-native-forwarding",))

            def submit_admitted_forward(self, epoch):
                test.assertTrue(self.uniform_iterations and self.reuse_after_agreement)
                test.assertFalse(overlap_forward_input_copy)
                test.assertIsNone(self.pending_submission)
                test.assertEqual(self.agreed_forward, epoch)
                self.agreed_forward = None
                started = time.perf_counter_ns() if self.collect_statistics else 0
                self.pending_submission = SimpleNamespace(iteration=epoch, started=started)
                events.append(("exchange-submitted", epoch))
                if on_phase:
                    on_phase("exchange-submitted", epoch)

            def prepare(self, epoch, *, compute_extents=True, trace_route_views=False, on_exchange_submitted=None,
                        split_staging_wait=False, on_metadata_installed=None, caller_input=None):
                nonlocal epoch_installed, native_state
                test.assertEqual(caller_input is not None, overlap_forward_input_copy)
                if caller_input is not None:
                    test.assertTrue(self.overlap_forward_input_copy)
                    self.staging.source.copy_(caller_input)
                    events.append(("copy-input", epoch))
                if self.pending_submission is not None:
                    test.assertEqual(self.pending_submission.iteration, epoch)
                    test.assertTrue(split_staging_wait)
                    test.assertIsNone(self.agreed_forward)
                elif self.reuse_after_agreement:
                    test.assertEqual(self.agreed_forward, epoch)
                    self.agreed_forward = None
                test.assertIs(current_stream(0), setup_stream)
                epoch_installed = epoch
                test.assertEqual(compute_extents, compute)
                test.assertEqual(trace_route_views, trace_up_launch)
                test.assertEqual(split_staging_wait, bool(metadata_before_staging and (epoch or first_reserved)))
                test.assertEqual(on_metadata_installed is not None,
                                 split_staging_wait and up_gemm_bind_thread == "coordinator")
                if on_exchange_submitted is not None:
                    if self.pending_submission is None:
                        events.append(("exchange-submitted", epoch))
                    on_exchange_submitted()
                    events.append(("exchange-wait", epoch))
                    expected = stream if split_staging_wait and up_gemm_bind_thread == "submission" else setup_stream
                    test.assertIs(current_stream(0), expected)
                events.append(("install", epoch))
                if epoch == fail_epoch:
                    raise RuntimeError("injected exchange failure")
                if split_staging_wait:
                    bind_started.clear()
                    staging_released.clear()
                    if on_metadata_installed is not None:
                        on_metadata_installed((1, rows_per_epoch[epoch]))
                        test.assertTrue(bind_started.wait(3), "binding waited for staging")
                    events.append(("staged", epoch))
                    if fail_staging:
                        staging_released.set()
                        raise RuntimeError("injected staging failure")
                if native_publication and (epoch or first_reserved):
                    if not rows_per_epoch[epoch] or epoch == inactive_epoch:
                        native_state = 0  # RDMA_PROXY_LOCAL_INACTIVE
                    elif native_returns and bound_bytes < rows_per_epoch[epoch] * 16:
                        native_state = worker.LOCAL_NEEDS_STORAGE
                    else:
                        native_state = worker.LOCAL_REQUESTED
                        events.append(("native-request", epoch))
                if split_staging_wait:
                    events.append(("release", epoch))
                staging_released.set()
                self.pending_submission = None
                self.stats = dict(r_ready_ns=time.perf_counter_ns(), generation_elapsed_ns=1000,
                                  exchange_staging_elapsed_ns=2000, install_elapsed_ns=3000,
                                  view_collection_elapsed_ns=375, route_view_mode="batched",
                                  r_ready_to_install_elapsed_ns=5000, retire_elapsed_ns=100,
                                  reuse_barrier_ns=0,
                                  reuse_barrier="peer_tcp" if benchmark_peer_reuse and (self.uniform_iterations or epoch) else "gloo",
                                  rme2_stats={"metadata_launch_barrier_ms": 0.025},
                                  release_barrier_ns=0, source_route="receiver",
                                  source_route_storage="borrowed", a_idx_storage="exchange_device")
                if metadata_before_staging and (epoch or first_reserved):
                    self.stats.update(metadata_before_staging=True, exchange_metadata_elapsed_ns=1000)
                return ((1, rows_per_epoch[epoch]) if compute_extents else None), 6000

            @property
            def last_stats(self):
                if metadata_before_staging and epoch_installed:
                    if not defer_completion:
                        test.assertIs(threading.current_thread(), main_thread)
                    events.append(("read-stats", epoch_installed))
                    if fail_stats:
                        raise RuntimeError("injected stats conversion failure")
                return self.stats

            def close(self, *, clean):
                test.assertIs(current_stream(0), setup_stream)
                events.append(("close", clean))

        class Up:
            x_buffers = (SimpleNamespace(shape=(1, 8)),)
            gemm_dimension = 4
            saved_h = ("h0", "h1")

            def release_preact(self):
                events.append(("release-H",))

            def set_save_preact(self, enabled):
                self.save_preact = enabled
                events.append(("write-H", enabled))

            def bind_weights(self, weight):
                events.append(("weights", weight))
                self.weights = weight

            def __init__(self, *args, routing_extents, **kwargs):
                self.cached_extents = set()
                if training_driver:
                    test.assertEqual(kwargs.get("save_preact", False), backward)
                    test.assertEqual(kwargs["weights"], "warm-w1")
                if first_reserved:
                    test.assertIsNone(routing_extents)
                    test.assertEqual(kwargs["initial_assignment_rows"], 65536)
                    test.assertEqual(kwargs["up_gemm_workspace_capacity_factor"], up_gemm_workspace_capacity_factor)
                    self.epoch = -1
                    self.output_storage = SimpleNamespace(shape=(int(65536 * up_gemm_workspace_capacity_factor), 4))
                    self.weights = [object()]
                    self.ready_rows = Mock()
                else:
                    self.bind_routing(*routing_extents)

            def warmup_pooled(self):
                events.append(("up-warmup",))
                return 1

            def bind_routing(self, source_rows, rows, *, timed=None, reserve_saved_h=None):
                self.epoch = getattr(self, "epoch", -1) + 1
                if reserve_saved_h is not None and self.save_preact:
                    reserve_saved_h(source_rows * world_size)
                    events.append(("reserve-H", self.epoch))
                test.assertEqual(timed is not None, trace_up_launch and (self.epoch > 0 or first_reserved))
                self.empty_epoch = not rows
                self.extents = (source_rows, rows)
                events.append(("bind", rows))
                if metadata_before_staging and (self.epoch or first_reserved):
                    test.assertIs(current_stream(0), stream)
                    if up_gemm_bind_thread == "coordinator":
                        test.assertIsNot(threading.current_thread(), main_thread)
                        bind_started.set()
                        test.assertTrue(staging_released.wait(3), "staging release waited for binding to finish")
                    else:
                        test.assertIs(threading.current_thread(), main_thread)
                        test.assertTrue(staging_released.is_set(), "submission thread bound before staging release")
                    events.append(("bound", self.epoch))
                if self.epoch and fail_bind:
                    raise RuntimeError("injected routing bind failure")

            def quack_gemm(self, *, plan_observer=None):
                if plan_observer is not None:
                    plan_observer("key_start")
                    if self.extents in self.cached_extents:
                        plan_observer("cache_hit")
                    else:
                        plan_observer("cache_miss")
                        plan_observer("plan_built")
                self.cached_extents.add(self.extents)

            quack_gemm_act = quack_gemm

            def launch(self, *, plan_observer=None):
                if metadata_before_staging and (self.epoch or first_reserved):
                    test.assertIs(threading.current_thread(), main_thread)
                    test.assertIs(current_stream(0), stream)
                if not self.empty_epoch:
                    self.quack_gemm(plan_observer=plan_observer)
                    events.append(("up",))
                    if concurrent_publication and self.epoch:
                        test.assertIs(threading.current_thread(), main_thread)
                        submitted.set()
                    if native_publication and (self.epoch or first_reserved) and fail_up:
                        raise RuntimeError("injected up launch failure")
                    if concurrent_publication and self.epoch:
                        test.assertTrue(launch_released.wait(3), "local publication waited for QuACK to return")
                        events.append(("submit-released", self.epoch))
                        launch_released.clear()
                        submitted.clear()
                        if fail_up:
                            raise RuntimeError("injected up launch failure")

        @contextlib.contextmanager
        def nvtx_range(name):
            if (defer_completion and not worker_check
                    and name in ("meon/control/save_status", "meon/control/forward_done", "meon/control/iteration_done",
                                 "meon/control/deferred_forward", "meon/control/deferred_backward",
                                 "meon/forward/retire_routing", "meon/forward/release_forward")):
                test.assertIsNot(threading.current_thread(), main_thread)
            elif name == "meon/backward/bind_activation":
                test.assertIsNot(threading.current_thread(), main_thread)
            elif name == "meon/up/format_metadata_stats" and defer_completion and not rows_per_epoch[epoch_installed]:
                test.assertIsNot(threading.current_thread(), main_thread)
            elif name == "meon/up/bind_routing" and metadata_before_staging and up_gemm_bind_thread == "coordinator":
                test.assertIsNot(threading.current_thread(), main_thread)
            else:
                test.assertIs(threading.current_thread(), main_thread)
            events.append(("range-start", name))
            try:
                yield
            finally:
                events.append(("range-end", name))

        setup_stream = SimpleNamespace(cuda_stream=17, synchronize=lambda: None)
        stream = SimpleNamespace(cuda_stream=42, synchronize=lambda: events.append(("join-stream",)),
                                 wait_stream=lambda other: events.append(("wait-setup",)))
        reset_stream = SimpleNamespace(cuda_stream=43, synchronize=lambda: events.append(("drain-reset",)))
        streams = iter((stream, reset_stream))
        local = threading.local()

        def current_stream(_):
            return getattr(local, "stream", setup_stream)

        @contextlib.contextmanager
        def use_stream(selected):
            previous = current_stream(0)
            main = threading.current_thread() is main_thread
            if fail_stream_entry and epoch_installed == 1 and main and selected is stream:
                events.append(("stream-entry-failed", epoch_installed))
                raise RuntimeError("injected compute stream entry failure")
            local.stream = selected
            if native_publication:
                events.append(("enter-stream", main, selected.cuda_stream))
            try:
                yield
            finally:
                local.stream = previous
                if native_publication:
                    events.append(("exit-stream", main, selected.cuda_stream))

        def record_compute(selected):
            self.assertIs(selected, stream)
            if current_stream(0) is stream:
                compute_done.epoch = epoch_installed
                events.append(("compute-record", epoch_installed))

        compute_done = SimpleNamespace(record=record_compute, synchronize=lambda: None)
        torch = SimpleNamespace(inference_mode=contextlib.nullcontext, cuda=SimpleNamespace(
            get_device_capability=lambda _: (9, 0), Stream=lambda **_: next(streams),
            get_device_properties=lambda _: SimpleNamespace(multi_processor_count=132),
            Event=lambda **_: compute_done,
            device=lambda _: contextlib.nullcontext(), stream=use_stream, current_stream=current_stream,
            synchronize=lambda _: events.append(("device-sync",)),
            nvtx=SimpleNamespace(range=nvtx_range, mark=lambda name: events.append(("mark", name)))))
        options = SimpleNamespace(pooled_up_gemm=first_reserved, local_gpu_combine=native_returns,
                                  weighted_contributions=weighted_routes, benchmark_backward=backward,
                                  benchmark_native_forwarding=benchmark_native_forwarding,
                                  benchmark_peer_reuse=benchmark_peer_reuse,
                                  down_projection2=scatter_publication is not None,
                                  cpu_scatter_preparation=scatter_publication is not None,
                                  cpu_scatter_publication=scatter_publication, down_n_tile_major_output=tile_major,
                                  down_pingpong=None, down_tile_m=192, down_tile_n=128, down_max_swizzle_size=4,
                                  down_gather_table_wave_barrier=True,
                                  down_gather_table=True, down_gather_table_expert_waves=True,
                                  down_gather_table_publish_ready=True, return_token_results=native_returns,
                                  intra_node_combine=native_returns, inter_node_combine=inter_combine,
                                  inter_node_combine_per_group=combine_per_group,
                                  overlap_save_for_backward=overlap_save, save_gather_ctas=save_gather_ctas,
                                  overlap_forward_input_copy=overlap_forward_input_copy,
                                  trace_save_for_backward=trace_save,
                                  down_sm_count=124, intra_node_combine_ctas=8,
                                  forward_down_sm_count=forward_down_sm_count,
                                  forward_intra_node_combine_ctas=forward_combine_ctas,
                                  rdma_return_token_results=inter_combine and world_size > 8,
                                  trace_return_tail=trace_return_tail, prebind_combine_output=prebind_combine_output,
                                  return_token_timeout=2, down_output_reset=down_output_reset,
                                  check_return_token_results=need_counts, check_intra_node_combine=False,
                                  check_rdma_return_token_results=False, check_inter_node_combine=False,
                                  benchmark_ready_up_gemm=ready_replay, check_projections=False, trace_down_ready=False)
        if worker_check:
            setattr(options, worker_check, True)
        if defer_completion is not None:
            options.defer_iteration_completion = defer_completion
        with contextlib.ExitStack() as stack:
            if options.check_projections:
                stack.enter_context(patch("projection_validation.check_projections",
                                          side_effect=lambda *args: events.append(("check-projections", epoch_installed))))
            stack.enter_context(patch.dict(sys.modules, benchmark_metadata_backend=SimpleNamespace(
                BenchmarkMetadataBackend=Provider, _generation_seed=Mock())))
            if ready_replay:
                stack.enter_context(patch("benchmark_ready_up_gemm.benchmark_ready_up_gemm",
                                          side_effect=lambda up, rows: events.append(("ready-replay", up.epoch, rows))))
            if backward:
                def run(epoch, stream, down, coordinator, call, *, validate, grad_output=None, outputs=None, saved=None,
                        reset_stream=None, defer_completion=None, prepared_rows=None, activation=None):
                    test.assertIsNone(defer_completion)
                    test.assertIsNone(prepared_rows)
                    test.assertIsNone(activation)
                    if training_driver:
                        test.assertEqual(saved, ("saved", epoch))
                        events.append(("grad-input", grad_output, outputs))
                    events.append(("gradient-ready", epoch))
                    call("prepare_backward", epoch)
                    coordinator.submit(call, "run_backward_payload", epoch).result()
                    call("start_backward_returns", epoch)
                    call("finish_backward_returns", epoch)
                    call("complete_iteration", epoch)
                    down.finish_iteration()
                    return 1., 2., 3., 4., 5.
                controller = Mock()
                controller.discard_forward.side_effect = lambda: events.append(("discard-forward",))
                controller.run.side_effect = run
                if proxy is not None:
                    # Exercise the actual backward dispatch, dX submission and
                    # completion code. Substitute CPU writes for the GPU kernels.
                    from backward_activation import BackwardActivation
                    from backward_input import InputGradient
                    # Plain callables keep test doubles from owning caller tensors
                    # in their mock argument histories.
                    controller.run = lambda *a, **kw: BackwardActivation.run(controller, *a, **kw)
                    controller.torch = torch
                    controller.collect_statistics = proxy.statistics_mode != "disabled"
                    torch.index_select = proxy._torch.index_select
                    controller.score_partials = proxy._torch.empty(2, 1)
                    controller.score_launch = score_launch
                    controller.bind.return_value = (0, None)

                    def bind_saved(stream, saved):
                        test.assertIsNot(threading.current_thread(), main_thread)

                        def launch():
                            test.assertIs(current_stream(0), stream)
                            events.append(("launch-activation", saved.return_maps))

                        with controller.scope("meon/backward/bind_activation"):
                            events.append(("bind-activation", saved.return_maps))
                            if on_phase:
                                on_phase("bind-activation", saved.return_maps)
                            rows = rows_per_epoch[saved.return_maps]
                            return rows, launch if rows else None
                    controller.bind_saved = bind_saved
                    stage = InputGradient.__new__(InputGradient)
                    stage.torch, stage.weights = torch, None
                    stage.start = Mock() if controller.collect_statistics else None
                    stage.gemm_done = Mock()
                    controller.input_grad = stage
                    def launch_scores(launch, metadata, compute, down, partials):
                        test.assertIs(compute, stream)
                        test.assertIs(current_stream(0), stream)
                        test.assertIs(partials, controller.score_partials)
                        events.append(("score-launch", down.packed_score_codes))
                        launch()
                    def weights(*args):
                        test.assertIs(current_stream(0), stream)
                        events.append(("weight-gradients",))
                        controller.weight_grads.dw1.fill_(11)
                        controller.weight_grads.dw2.fill_(22)
                    controller.weight_grads.launch.side_effect = weights
                    controller.weight_grads.elapsed_ms.return_value = (1., 2.)
                    stack.enter_context(patch("backward_input.bind_input_gradient"))
                    stack.enter_context(patch.dict(sys.modules, {"meon.score_gradients": SimpleNamespace(
                        packed_score_slots=Mock(return_value=(0, 0)), scatter_score_gradients=Mock(),
                        launch_score_gradients=launch_scores)}))
                def save_forward(stream, down, *, validate, enqueue_iteration=None):
                    test.assertIs(threading.current_thread(), main_thread)
                    if enqueue_iteration is not None:
                        test.assertIs(current_stream(0), stream)
                        test.assertEqual(enqueue_iteration, epoch_installed)
                        test.assertFalse(validate)
                        events.append(("enqueue-save", enqueue_iteration))
                    events.append(("save", epoch_installed))
                    if epoch_installed in saving:
                        saving[epoch_installed].set()
                    if on_phase:
                        on_phase("save", epoch_installed)
                    if proxy is not None:
                        controller.send, controller.metadata = proxy._send, proxy._metadata
                        saved = SimpleNamespace(h=proxy._send.clone(), slot=SimpleNamespace(in_use=True),
                                                return_maps=epoch_installed,
                                                local_x3=proxy._torch.arange(2), packed_x=proxy._send.clone())
                        down.up = SimpleNamespace(weights=object())
                        down.packed_score_codes = epoch_installed
                        down.return_exchange = exchange
                        def replay(current, epoch=epoch_installed):
                            if receiver_support == "all":
                                controller.bind.side_effect = AssertionError("binding the same activation twice")
                            down.dx_done = stage.gemm_done
                            return contextlib.nullcontext(down)
                        saved.replay = replay
                        return saved
                    return "saved", epoch_installed
                controller.save_forward.side_effect = save_forward
                stack.enter_context(patch("backward_activation.BackwardActivation", return_value=controller))
            elif training_driver:
                stack.enter_context(patch("backward_activation.BackwardActivation",
                                          side_effect=AssertionError("backward allocation on forward-only proxy")))
            install_buffers = stack.enter_context(patch.object(worker, "install_python_device_buffers", return_value=buffers))
            stack.enter_context(patch.object(worker, "import_torch_for_proxy", return_value=torch))
            stack.enter_context(patch.object(worker, "GroupedGemmRunner", Up))
            stack.enter_context(patch.object(worker, "get_expert_counts",
                                             side_effect=([rows] for rows in rows_per_epoch)))
            if down_factory is not None:
                stack.enter_context(patch.object(worker, "DownProjectionRunner", down_factory(events)))
            if native_returns:
                maps, exchange, intra = Mock(), Mock(), Mock(inter_node_combine=None)

                def setup_exchange(*args, post_combine_local_done):
                    self.assertEqual(post_combine_local_done, inter_combine)
                    if training_driver:
                        self.assertIs(options.score_returns, backward)
                        self.assertIs(options.pack_score_codes, backward)
                    done = returns._readers_done_at_iteration_done(options, post_combine_local_done)
                    settings = [{"optional_return_counts": True, "readers_done_at_iteration_done": done}] * 8
                    exchange.needs_return_counts, exchange.needs_combine_done = returns._completion_barriers(
                        options, settings)
                    return exchange

                exchange.completion_wait_ns = {}
                def counts(epoch):
                    events.append(("return-counts", epoch))
                    if isinstance(epoch, int):
                        exchange.completion_wait_ns["done"] = (epoch + 1) * 1000
                def readers(phase, epoch):
                    events.append((phase, epoch))
                    exchange.completion_wait_ns[phase] = (epoch + 1) * 2000
                exchange.finish_iteration.side_effect = counts
                exchange.gather_completion.side_effect = readers
                exchange.control.gather.side_effect = lambda phase: events.append((phase,))
                intra.finish.side_effect = lambda: events.append(("local-finish",))
                intra.restore_return_maps.side_effect = lambda epoch: events.append(("restore-maps", epoch))
                if inter_combine:
                    inter = Mock()
                    def prepare_output(output):
                        events.append(("prepare-output", epoch_installed, output if proxy is None else None))
                        if epoch_installed == fail_prebind_epoch:
                            raise ValueError("injected output preparation failure")
                        return ("prepared-output", output)
                    inter.prepare_output = prepare_output
                    def run_inter(*, local_finished, output=None):
                        self.assertIs(local_finished, intra.finished)
                        if prebind_combine_output:
                            tag, output = output
                            self.assertEqual(tag, "prepared-output")
                        if training_driver:
                            events.append(("forward-output", output))
                        events.append(("inter-run",))
                        if events.count(("inter-run",)) - 1 == fail_inter_epoch:
                            raise RuntimeError("injected inter-node combine stream failure")
                        events.append(("inter-gpu-finished",))
                    inter.run.side_effect = run_inter
                    if combine_per_group:
                        def wait_save(done):
                            self.assertIs(done, compute_done)
                            self.assertEqual(done.epoch, epoch_installed)
                            events.append(("inter-wait-save", done.epoch))
                        inter.stream.wait_event.side_effect = wait_save

                        def enqueue(*, local_finished, output, scores=None):
                            self.assertIs(local_finished, intra.finished)
                            if scores is not None:
                                output.copy_(proxy._send)
                                scores.fill_(33)
                                events.append(("gradient-enqueue",))
                                return
                            if prebind_combine_output:
                                self.assertEqual(output[0], "prepared-output")
                                output = output[1]
                            if proxy is not None:
                                # A rank with no local experts can still receive a dense result.
                                output.copy_(proxy._send)
                            events.append(("inter-enqueue", epoch_installed))
                            enqueued[epoch_installed].set()
                        inter.enqueue = enqueue
                        inter.release_after_reset.side_effect = lambda: events.append(("release-output",))
                        inter.finish.side_effect = lambda: events.append(("inter-finish", epoch_installed))
                        def abort():
                            events.append(("abort-combines",))
                            if abort_event is not None:
                                abort_event.set()
                        intra.abort.side_effect = abort
                    stack.enter_context(patch("inter_node_combine.InterNodeCombine", return_value=inter))
                maps.start.side_effect = lambda epoch: events.append(("start-maps", epoch))
                exchange.arm_and_bind_maps.side_effect = lambda epoch: events.append(("arm-maps", epoch))
                exchange.arm.side_effect = lambda epoch: events.append(("arm", epoch))
                exchange.bind_down.side_effect = lambda down: setattr(down, "intra_node_combine", intra)
                stack.enter_context(patch.object(worker, "DownReadyTrace"))
                lookup = Mock()
                if native_publication:
                    lookup.config = worker.CpuScatterConfig(tile_n=4)
                    lookup.address_storage.data_ptr.return_value = 4096

                    def reserve(up, columns):
                        lookup.address_storage.numel.return_value = rows_per_epoch[up.epoch] * columns * 8
                    lookup.reserve_addresses.side_effect = reserve

                    def views(up, rows):
                        test.assertEqual(up.epoch, epoch_installed)
                        test.assertIs(current_stream(0), setup_stream)
                        test.assertIsNot(threading.current_thread(), main_thread)
                        events.append(("views", rows))
                        return ("registered", rows)
                    lookup.reserved_views.side_effect = views
                def register_reserved(library, handle, up, rows):
                    events.append(("scatter", rows))
                    return ("registered", rows)
                lookup.register_reserved.side_effect = register_reserved
                stack.enter_context(patch.object(worker.AsyncScatterLookup, "reserve_if_supported", return_value=lookup))
                stack.enter_context(patch("return_maps.ReturnMaps.reserve_if_supported", return_value=maps))
                stack.enter_context(patch("rdma_return_exchange.ReturnExchange", side_effect=setup_exchange))
                stack.enter_context(patch("intra_node_combine.IntraNodeCombine", return_value=intra))
            stack.enter_context(contextlib.redirect_stdout(output))
            if fail_prepare:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected preparation failure"))
            if fail_local:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected local publication failure"))
            if fail_up:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected up launch failure"))
            if fail_bind:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected routing bind failure"))
            if fail_epoch is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected exchange failure"))
            if fail_staging:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected staging failure"))
            if fail_stream_entry:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected compute stream entry failure"))
            if fail_stats:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected stats conversion failure"))
            if fail_inter_epoch is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected inter-node combine stream failure"))
            if fail_receive_epoch is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected RDMA receive failure"))
            if fail_prebind_epoch is not None:
                stack.enter_context(self.assertRaisesRegex(ValueError, "injected output preparation failure"))
            if fail_done_epoch is not None:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "injected iteration_done failure"))
            if fail_scatter_reservation:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "scatter upload warmup failed"))
            if inter_combine and not split_api:
                stack.enter_context(self.assertRaisesRegex(RuntimeError, "requires a rebuilt native proxy"))
            if compute:
                compute_options = dict(node_rank=0, local_gpu_index=0, world_size=world_size, num_experts=128,
                    expert_gemm_dimension=4, activation="swiglu" if first_reserved else None,
                    expert_gemm_m_tile=128, expert_gemm_n_tile=128,
                    expert_gemm_k_tile=None, expert_gemm_cluster_m=2, expert_gemm_max_swizzle_size=1,
                    quack_root=Path("."), down_options=options, trace_up_launch=trace_up_launch,
                    up_gemm_bind_thread=up_gemm_bind_thread,
                    up_gemm_workspace_capacity_factor=up_gemm_workspace_capacity_factor)
                if training_driver:
                    training = proxy or Mock(close_request=object(), enable_backward=backward, persistent=False,
                                             fixed_order=False, epoch_receivers=False,
                                             _legacy_statistics=True, statistics_mode="full",
                                             caller_allocated_outputs=False)
                    training.bind_runtime.return_value = ("warm-w1", "warm-w2")
                    if overlap_save and reserve_save:
                        def warmup_gather(up, compute, ctas, combine_ctas, *, trace):
                            test.assertIs(compute, stream)
                            test.assertEqual(trace is not None, trace_save)
                            events.append(("warmup-gather", ctas, combine_ctas))

                        pool = SimpleNamespace(warmup_gather=warmup_gather, gather_done=Mock())
                        training.reserve_saved_forwards = Mock(return_value=pool)
                    with contextlib.closing(worker.proxy_iterations(
                            library, ["worker"], 0, training=training, **compute_options)) as engine:
                        training_driver(engine, training, events)
                    self.assertTrue(install_buffers.call_args.kwargs["caller_inputs"])
                    if backward:
                        self.assertIsNone(controller.saved_forward_pool)
                    elif proxy is None:
                        training.reserve_saved_forwards.assert_not_called()
                else:
                    worker.run_proxy_with_concurrent_kernel(library, ["worker"], 0, **compute_options)
            else:
                worker.run_proxy(library, ["worker"], 0, node_rank=0, local_gpu_index=0,
                                 benchmark_peer_reuse=benchmark_peer_reuse)
        return events, output.getvalue()

    def test_training_driver_waits_for_caller_and_retires_before_next_forward(self):
        def drive(engine, training, events):
            self.assertIsNone(next(engine))
            training.reserve_saved_forwards.assert_called_once()
            warmup_done = ("range-end", "meon/setup/backward_warmup")
            self.assertIn(warmup_done, events)
            self.assertIn(("reserve_score_scatter", 2), events)
            self.assertNotIn(("reserve_scatter", 2), events)
            self.assertIn(("startup-done",), events)
            self.assertNotIn(("install", 0), events)
            first_outputs = None
            for epoch, rows in enumerate((2, 0)):
                destination = object()
                output, h = engine.send(worker.ForwardCall(f"w1-{epoch}", f"w2-{epoch}", destination, True))
                self.assertIs(output, destination)
                self.assertIn(("forward-output", output), events)
                self.assertEqual(h, ("saved", epoch))
                self.assertLess(events.index(("release-H",)), events.index(("reserve-H", epoch)))
                self.assertLess(events.index(("reserve-H", epoch)), events.index(("save", epoch)))
                if rows:
                    self.assertLess(events.index(("reserve-H", epoch)), events.index(("up",)))
                self.assertIn(("retire", epoch), events)
                self.assertIn(("forward-done", epoch), events)
                self.assertNotIn(("backward-start", epoch), events)
                self.assertLess(events.index(("weights", f"w1-{epoch}")), events.index(("install", epoch)))
                gradients = tuple(object() for _ in range(4))
                if epoch == 0:
                    first_outputs = engine.send(worker.BackwardCall(epoch, h, "dO0", gradients))
                    self.assertIs(first_outputs, gradients)
                    self.assertIn(("grad-input", "dO0", first_outputs), events)
                    self.assertIn(("retire", epoch), events)
                    self.assertNotIn(("install", 1), events)
                else:
                    with self.assertRaises(StopIteration) as end:
                        engine.send(worker.BackwardCall(epoch, h, "dO1", gradients))
                    self.assertIs(end.exception.value, gradients)
                    self.assertIn(("grad-input", "dO1", end.exception.value), events)
                    self.assertNotEqual(first_outputs, end.exception.value)
                    self.assertIn(("retire", epoch), events)
                    self.assertIn(("destroy",), events)
            self.assertEqual(events.count(warmup_done), 1)

        def close_early(engine, training, events, *, after_forward):
            next(engine)
            if after_forward:
                engine.send(worker.ForwardCall("w1", "w2", object(), True))
                self.assertIn(("forward-done", 0), events)
            with self.assertRaises(StopIteration):
                engine.send(training.close_request)
            self.assertNotIn(("backward-start", 0), events)
            self.assertNotIn(("install", 1), events)
            self.assertLess(events.index(("shutdown",)), events.index(("close", True)))
            self.assertLess(events.index(("close", True)), events.index(("destroy",)))

        def fail_reservation(engine, training, events):
            training.reserve_saved_forwards.side_effect = MemoryError("saved slot")
            with self.assertRaisesRegex(MemoryError, "saved slot"):
                next(engine)
            self.assertNotIn(("install", 0), events)
            self.assertLess(events.index(("shutdown",)), events.index(("destroy",)))

        from functools import partial
        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        for driver in (drive, partial(close_early, after_forward=False), partial(close_early, after_forward=True),
                       fail_reservation):
            with self.subTest(driver=driver), patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported",
                                                    return_value=waves):
                self.run_worker(compute=True, rows_per_epoch=(2, 0), first_reserved=True, early=True,
                                native_publication=True, metadata_before_staging=True, up_gemm_bind_thread="submission",
                                scatter_publication="threaded", native_returns=True, inter_combine=True,
                                weighted_routes=True, down_output_reset="end-of-iteration", down_factory=self.down_factory,
                                backward=True, training_driver=driver)

    def run_streamed_training(self, drive, *, native=True, wait_clear=None, **kwargs):
        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        with patch.dict(os.environ, MEON_TRAINING_CONTROL="auto"), \
                patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=waves):
            return self.run_worker(
                compute=True, rows_per_epoch=(2, 0, 1), first_reserved=True, early=True,
                native_publication=True, metadata_before_staging=True, up_gemm_bind_thread="submission",
                scatter_publication="threaded", native_returns=True, inter_combine=True,
                weighted_routes=True, down_output_reset="end-of-iteration",
                down_factory=lambda events: self.down_factory(events, wait_clear=wait_clear),
                backward=True, training_driver=drive, native_training_control=native, combine_per_group=True, **kwargs)

    def test_training_driver_selects_delayed_contexts_and_skips_unsaved_routes(self):
        for saves in ((True, True, True), (True, False, True), (False, False, False)):
            def drive(engine, training, events):
                next(engine)
                pending = []
                for epoch, save in enumerate(saves):
                    call = worker.ForwardCall(epoch, epoch + 10, object(), save)
                    if epoch == 2 and not any(saves):
                        with self.assertRaises(StopIteration) as done:
                            engine.send(call)
                        output, saved = done.exception.value
                    else:
                        output, saved = engine.send(call)
                    self.assertIs(output, call.output)
                    self.assertIn(("retire", epoch), events)
                    self.assertEqual(events.count(("reserve-H", epoch)), int(save))
                    if save:
                        self.assertLess(events.index(("save", epoch)), events.index(("saved-forward-done", epoch)))
                        self.assertNotIn(("forward-done", epoch), events)
                        pending.append((epoch, saved))
                    else:
                        self.assertIsNone(saved)
                        self.assertNotIn(("save", epoch), events)
                        self.assertIn(("forward-done", epoch), events)
                        self.assertNotIn(("saved-forward-done", epoch), events)
                    completion = ("saved-forward-done" if save else "forward-done", epoch)
                    rows = (2, 0, 1)[epoch]
                    if save:
                        order = [("enqueue-reset", rows), ("join-reset", rows), ("save", epoch),
                                 ("payload-ready", epoch), ("inter-finish", epoch), completion,
                                 ("release-forward", epoch), ("retire", epoch)]
                    else:
                        order = [("enqueue-reset", rows), ("inter-finish", epoch), completion,
                                 ("join-reset", rows), ("release-forward", epoch)]
                    self.assertEqual(sorted(order, key=events.index), order)
                    self.assertEqual(events.count(("join-reset", rows)), 1)
                self.assertEqual([event[1] for event in events if event[0] == "write-H"], list(saves))
                for epoch, saved in reversed(pending):
                    gradients = tuple(object() for _ in range(4))
                    call = worker.BackwardCall(epoch, saved, object(), gradients)
                    if epoch == 0:
                        with self.assertRaises(StopIteration) as done:
                            engine.send(call)
                        self.assertIs(done.exception.value, gradients)
                    else:
                        self.assertIs(engine.send(call), gradients)
                self.assertEqual([event[1] for event in events if event[0] == "activate-context"],
                                 [epoch for epoch, _ in reversed(pending)])
                self.assertIn(("destroy",), events)

            with self.subTest(saves=saves):
                self.run_streamed_training(drive, hold_payload_until_save=[i for i, save in enumerate(saves) if save])

    def test_training_save_joins_transport_before_gloo_and_preserves_worker_checks(self):
        def drive(engine, training, events):
            next(engine)
            _, saved = engine.send(worker.ForwardCall("w1", "w2", object(), True))
            self.assertEqual(saved, ("saved", 0))
            self.assertIn(("retire", 0), events)
            with self.assertRaises(StopIteration):
                engine.send(training.close_request)

        events, _ = self.run_streamed_training(drive, native=False, hold_payload_until_save=(0,),
                                               trace_up_launch=True, trace_return_tail=True)
        order = [("join-reset", 2), ("save", 0), ("mark", "meon/return_tail/python_wait"),
                 ("mark", "meon/return_tail/python_resumed"), ("inter-finish", 0),
                 ("range-start", "meon/control/save_status"), ("range-start", "meon/control/forward_done"),
                 ("forward-done", 0), ("release-forward", 0)]
        self.assertEqual(sorted(order, key=events.index), order)
        self.assertLess(events.index(("payload-ready", 0)), events.index(("mark", "meon/return_tail/python_resumed")))
        for check in ("check_return_token_results", "check_intra_node_combine", "check_projections",
                      "check_inter_node_combine", "check_rdma_return_token_results"):
            with self.subTest(check=check):
                events, _ = self.run_streamed_training(drive, worker_check=check)
                order = [("payload-ready", 0), ("inter-finish", 0), ("save", 0), ("saved-forward-done", 0),
                         ("intra-node-done", 0)]
                if check == "check_projections":
                    order.append(("projections-checked-0",))
                if check in ("check_return_token_results", "check_intra_node_combine", "check_projections"):
                    order.append(("tail-reset", 2))
                else:
                    order.append(("join-reset", 2))
                order.append(("release-forward", 0))
                self.assertEqual(sorted(order, key=events.index), order)

    def test_training_transport_failure_before_and_after_capture_skips_vote(self):
        def drive(engine, training, events):
            next(engine)
            engine.send(worker.ForwardCall("w1", "w2", object(), True))
            self.fail("failed transport returned a context")

        aborted = threading.Event()

        def wait_clear():
            self.assertTrue(aborted.wait(3), "failed receive must cancel polling to unblock the clear")

        for after_save in (False, True):
            with self.subTest(after_save=after_save):
                events, _ = self.run_streamed_training(
                    drive, fail_receive_epoch=0, abort_event=aborted,
                    wait_clear=None if after_save else wait_clear, hold_payload_until_save=(0,) if after_save else ())
                self.assertEqual(("save", 0) in events, after_save)
                for name in ("saved-forward-done", "forward-done", "release-forward", "retire"):
                    self.assertNotIn((name, 0), events)
                order = [("payload-ready", 0), ("abort-combines",), ("drain-reset",), ("shutdown",), ("close", False)]
                self.assertEqual(sorted(order, key=events.index), order)

    def test_embedded_forward_only_retires_after_combine_and_closes_at_a_joined_boundary(self):
        from meon.control import CLOSE, FORWARD, SAVED_FORWARD

        def drive(engine, training, events):
            next(engine)
            control = training.bind_runtime.call_args.args[-1]
            _, errors = control.call_votes(("forward", 0, True), 0, "saving is disabled")
            self.assertEqual(errors, [(("forward", 0, True), 0, "saving is disabled")] * 16)
            self.assertIn(("mode", False), events)
            self.assertIn(("reserve_scatter", 2), events)
            self.assertNotIn(("reserve_score_scatter", 2), events)
            self.assertIn(("up-warmup",), events)
            self.assertNotIn(("range-start", "meon/setup/backward_warmup"), events)
            for epoch in range(3):
                start = len(events)
                closed, votes = control.call_votes(("forward", epoch, False), epoch, None)
                self.assertFalse(closed)
                self.assertEqual(len(votes), 0 if control.native else 16)
                call = worker.ForwardCall(f"w1-{epoch}", f"w2-{epoch}", object(), False)
                if epoch == 2:
                    with self.assertRaises(StopIteration) as done:
                        engine.send(call)
                    result = done.exception.value
                else:
                    result = engine.send(call)
                self.assertEqual(result, (call.output, None))
                current = events[start:]
                ordered = [("weights", call.w1), ("install", epoch), ("arm-maps", epoch)]
                if prebind:
                    ordered.append(("prepare-output", epoch, call.output))
                else:
                    self.assertFalse(any(e[0] == "prepare-output" for e in current))
                ordered += [("mark", "meon/return_tail/python_wait"), ("mark", "meon/return_tail/python_resumed"),
                            ("forward-output", call.output), ("inter-gpu-finished",),
                            ("iteration-done", epoch), ("retire", epoch)]
                positions = [current.index(event) for event in ordered]
                self.assertEqual(positions, sorted(positions))
            self.assertIn(("close", True), events)

        def close_early(engine, training, events):
            next(engine)
            control = training.bind_runtime.call_args.args[-1]
            control.call_votes(("forward", 0, False), 0, None)
            engine.send(worker.ForwardCall("w1", "w2", object(), False))
            closed, _ = control.call_votes("close", 1, None)
            self.assertTrue(closed)
            with self.assertRaises(StopIteration):
                engine.send(training.close_request)
            self.assertNotIn(("install", 1), events)
            self.assertLess(events.index(("retire", 0)), events.index(("shutdown",)))
            self.assertLess(events.index(("close", True)), events.index(("destroy",)))

        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        for driver, capable, mode, prebind in ((drive, True, "auto", False), (drive, True, "auto", True),
                                               (close_early, True, "auto", True), (drive, True, "gloo", False),
                                               (drive, False, "auto", False)):
            with self.subTest(driver=driver, capable=capable, mode=mode, prebind=prebind), \
                    patch.dict(os.environ, MEON_TRAINING_CONTROL=mode), \
                    patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=waves):
                events, report = self.run_worker(
                    compute=True, rows_per_epoch=(2, 0, 1), first_reserved=True, early=True,
                    native_publication=True, metadata_before_staging=True, up_gemm_bind_thread="submission",
                    scatter_publication="threaded", native_returns=True, inter_combine=True,
                    weighted_routes=True, down_output_reset="end-of-iteration", down_factory=self.down_factory,
                    training_driver=driver, native_training_control=capable, trace_return_tail=True,
                    prebind_combine_output=prebind)
                ballots = [e[1:] for e in events if e[0] == "call-vote"]
                if capable and mode == "auto":
                    self.assertIn("meon training_control=native_tcp_shm", report)
                    if driver is drive:
                        self.assertEqual(ballots, [(SAVED_FORWARD, 0, 0, True)] +
                                         [(FORWARD, i, i, False) for i in range(3)])
                    else:
                        self.assertEqual(ballots, [(FORWARD, 0, 0, False), (CLOSE, 1, 0, False)])
                else:
                    self.assertIn("meon training_control=gloo", report)
                    self.assertEqual(ballots, [])

    def run_forward_session(self, scenario, *, defer=True, wait_clear=None, backward=False, native=True,
                            caller_allocated_outputs=False, persistent=False, statistics_mode=None,
                            statistics_capacity=1024, fixed_order=False, epoch_receivers=False, **kwargs):
        """Use real admission, staging and owned CPU tensors with the worker's mock transports."""
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        from meon import Proxy

        ep = Proxy(torch, 0, None, enable_backward=backward, caller_allocated_outputs=caller_allocated_outputs,
                   persistent=persistent, statistics_mode=statistics_mode, statistics_capacity=statistics_capacity,
                   fixed_order=fixed_order, epoch_receivers=epoch_receivers)
        ep.device = torch.device("cpu")
        bind = ep.bind_runtime

        def setup(metadata, *args):
            metadata.rank = 0
            metadata.staging = SimpleNamespace(source=torch.empty(2, 4), destination=torch.empty(2, 4))
            metadata.r = torch.empty(2, 8, dtype=torch.int32)
            metadata.session = SimpleNamespace(weights=[torch.empty(2, 8)])
            bind(metadata, *args)
            return "warm-w1", "warm-w2"

        ep.bind_runtime = Mock(side_effect=setup)
        local = 128 // kwargs.get("world_size", 16)
        w1, w2 = torch.randn(local, 8, 4).mT, torch.randn(local, 4, 4)

        def drive(engine, training, events):
            ep._engine = engine
            ep._resume(None)
            stage = ep._stage_forward

            def record_stage(*args):
                events.append(("stage", ep._iteration))
                return stage(*args)

            ep._stage_forward = record_stage

            def forward(epoch, **options):
                x = torch.full((2, 4), float(epoch + 1))
                ids = torch.arange(8).expand(2, 8) + epoch
                scores = torch.full((2, 8), float(epoch + 2))
                output, ctx = ep.forward_pass(x, ids, scores, w1, w2, **options)
                events.append(("returned", epoch))
                torch.testing.assert_close(output, x)
                if backward:
                    return output, ctx
                self.assertIsNone(ctx)
                return output

            scenario(ep, forward, events)

        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        with patch.object(torch.cuda, "device", contextlib.nullcontext), \
                patch.object(torch.cuda, "current_stream", return_value=Mock()), \
                patch.dict(os.environ, MEON_TRAINING_CONTROL="auto"), \
                patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=waves):
            return self.run_worker(
                compute=True, rows_per_epoch=(2, 0, 1), first_reserved=True, early=True,
                native_publication=True, metadata_before_staging=True, up_gemm_bind_thread="submission",
                scatter_publication="threaded", native_returns=True, inter_combine=True,
                weighted_routes=True, down_output_reset="end-of-iteration",
                down_factory=lambda events: self.down_factory(events, wait_clear=wait_clear),
                training_driver=drive, proxy=ep, native_training_control=native, combine_per_group=True, backward=backward,
                prebind_combine_output=True, defer_completion=defer, **kwargs)

    def test_admitted_exchange_precedes_weight_binding_and_training_setup(self):
        def scenario(ep, forward, events):
            saved = []
            for epoch in range(3):
                start = len(events)
                save = ep.enable_backward and epoch != 1
                result = forward(epoch, save_for_backward=save)
                if save:
                    saved.append(result)
                batch = events[start:]
                order = [] if ep.fixed_order else [("range-end", "meon/control/call_agreement")]
                order += [("range-end", "meon/forward/wait_input_staging"),
                         ("exchange-submitted", epoch), ("range-end", "meon/forward/submit_metadata"),
                         ("range-start", "meon/forward/compute_setup"), next(e for e in batch if e[0] == "weights")]
                if ep.enable_backward:
                    order.append(("begin-forward", epoch, int(save)))
                order.extend([("range-end", "meon/forward/compute_setup"), ("exchange-wait", epoch), ("install", epoch)])
                self.assertEqual(sorted(order, key=batch.index), order)
            for output, ctx in reversed(saved):
                ep.backward_pass(output, ctx)
            ep.close()
            self.assertEqual([e[1] for e in events if e[0] == "gradient-dispatch"], [2, 0] if saved else [])

        for backward, fixed in itertools.product((False, True), repeat=2):
            with self.subTest(backward=backward, fixed=fixed):
                events, report = self.run_forward_session(
                    scenario, persistent=True, backward=backward, fixed_order=fixed, epoch_receivers=fixed,
                    trace_up_launch=True)
                self.assertEqual([e[1] for e in events if e[0] == "exchange-submitted"], [0, 1, 2])
                self.assertIn("meon forward_metadata_submit=after_admission", report)

    def test_separate_reuse_check_keeps_inline_submission(self):
        def scenario(ep, forward, events):
            forward(0, save_for_backward=False)
            ep.close()

        events, report = self.run_forward_session(
            scenario, persistent=True, backward=True, benchmark_peer_reuse=False, trace_up_launch=True)
        self.assertNotIn("forward_metadata_submit=after_admission", report)
        self.assertEqual(events.count(("exchange-submitted", 0)), 1)
        self.assertLess(events.index(("begin-forward", 0, 0)), events.index(("exchange-submitted", 0)))

    def test_interruption_between_exchange_submit_and_wait_joins_before_payload_shutdown(self):
        for failure in ("submission", "training"):
            def interrupt(name, epoch):
                if failure == "submission" and name == "exchange-submitted":
                    raise KeyboardInterrupt("after submit")

            def scenario(ep, forward, events):
                if failure == "submission":
                    with self.assertRaisesRegex(KeyboardInterrupt, "after submit"):
                        forward(0)
                else:
                    with patch.object(ep._metadata.library, "rdma_proxy_begin_training_forward",
                                      side_effect=RuntimeError("setup failed")):
                        with self.assertRaisesRegex(RuntimeError, "setup failed"):
                            forward(0)
                self.assertIsNone(ep._engine)
                ep.close()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    forward(0)

            with self.subTest(failure=failure):
                events, _ = self.run_forward_session(scenario, backward=True, persistent=True, on_phase=interrupt)
                self.assertEqual(events.count(("exchange-submitted", 0)), 1)
                self.assertNotIn(("exchange-wait", 0), events)
                self.assertNotIn(("install", 0), events)
                self.assertEqual(events.count(("close", False)), 1)
                self.assertLess(events.index(("close", False)), events.index(("shutdown",)))
                self.assertLess(events.index(("shutdown",)), events.index(("destroy",)))

    def test_forward_copy_reaches_exchange_for_ordinary_empty_and_repeated_routes(self):
        def scenario(ep, forward, events):
            saved = []
            for epoch in range(3):
                result = forward(epoch)
                if ep.enable_backward:
                    saved.append(result)
                copy = events.index(("copy-input", epoch))
                self.assertLess(events.index(("range-end", "meon/forward/wait_input_staging"),
                                             events.index(("stage", epoch))), copy)
                self.assertLess(copy, events.index(("exchange-submitted", epoch)))
            for output, ctx in reversed(saved):
                ep.backward_pass(output, ctx)
            ep.close()
            self.assertEqual([e[1] for e in events if e[0] == "gradient-dispatch"], [2, 1, 0] if saved else [])

        for backward, fixed in itertools.product((False, True), repeat=2):
            with self.subTest(backward=backward, fixed=fixed):
                events, report = self.run_forward_session(
                    scenario, persistent=True, backward=backward, fixed_order=fixed, epoch_receivers=fixed,
                    trace_up_launch=True, overlap_forward_input_copy=True)
                self.assertEqual([e[1] for e in events if e[0] == "copy-input"], [0, 1, 2])
                self.assertIn("meon overlap_forward_input_copy=True", report)
                self.assertNotIn("forward_metadata_submit=after_admission", report)
                self.assertNotIn(("range-start", "meon/forward/submit_metadata"), events)

    def test_fixed_order_waits_for_inputs_and_previous_completion_but_votes_only_at_close(self):
        from meon.control import CLOSE

        for native, defer in itertools.product((False, True), repeat=2):
            release = threading.Event()

            def hold(epoch):
                if defer and epoch == 0:
                    self.assertTrue(release.wait(5), "dispatch did not join deferred completion")

            def scenario(ep, forward, events):
                stream = ep._torch.cuda.current_stream(ep.device)

                def record():
                    epoch = ep._iteration
                    return SimpleNamespace(synchronize=lambda: events.append(("wait-inputs", epoch)))

                stream.record_event.side_effect = record
                with patch.object(ep._metadata, "_all", wraps=ep._metadata._all) as gather:
                    out = ep._torch.empty(2, 4)
                    forward(0, out=out)
                    if defer:
                        pending = ep._pending_completion
                        wait = pending.result

                        def join():
                            self.assertNotIn(("stage", 1), events)
                            self.assertFalse(pending.done())
                            release.set()
                            return wait()

                        with patch.object(pending, "result", join):
                            forward(1, out=out)  # Empty local route.
                    else:
                        forward(1, out=out)
                    forward(2, out=out)
                    gather.assert_not_called()
                    self.assertNotIn(("range-start", "meon/control/call_agreement"), events)
                    ep.close()
                    if native:
                        gather.assert_not_called()
                    else:
                        gather.assert_called_once_with(("close", 3, None))

            with self.subTest(native=native, defer=defer):
                try:
                    events, report = self.run_forward_session(
                        scenario, native=native, defer=defer, persistent=True, fixed_order=True,
                        caller_allocated_outputs=True, iteration_done=hold, trace_up_launch=True)
                finally:
                    release.set()
                self.assertIn("meon metadata_reuse=iteration_done fixed_order=true", report)
                votes = [e[1:] for e in events if e[0] == "call-vote"]
                self.assertEqual(votes, [(CLOSE, 3, 0, False)] if native else [])
                self.assertFalse(any(e[0] == "iteration-done" for e in events))
                self.assertEqual(events.count(("range-end", "meon/control/iteration_done")), 3)
                self.assertEqual([e[1] for e in events if e[0] == "retire-and-complete"], [0, 1, 2])
                for i in range(3):
                    order = [("check-reuse", i), ("stage", i), ("wait-inputs", i), ("exchange-submitted", i),
                             ("inter-finish", i), ("retire-and-complete", i),
                             ("check-reuse", i + 1) if i < 2 else ("range-start", "meon/control/call_agreement")]
                    self.assertEqual(sorted(order, key=events.index), order)
                self.assertIn(("close", True), events)

    def test_fixed_order_finite_waits_for_projection_readers_before_retirement(self):
        def scenario(ep, forward, events):
            for i in range(3):
                forward(i)
                self.assertIsNone(ep._pending_completion)
            self.assertIsNone(ep._engine)

        events, _ = self.run_forward_session(scenario, world_size=8, fixed_order=True, worker_check="check_projections")
        self.assertFalse(any(e[0] in ("iteration-done", "call-vote") for e in events))
        for i in range(3):
            order = [("inter-finish", i), ("intra-node-done", i), ("check-projections", i),
                     (f"projections-checked-{i}",), ("retire-and-complete", i), ("returned", i)]
            self.assertEqual(sorted(order, key=events.index), order)
        self.assertEqual(events.count(("finish",)), 1)
        self.assertLess(events.index(("retire-and-complete", 2)), events.index(("finish",)))
        self.assertIn(("close", True), events)

    def test_fixed_order_failure_aborts_without_retry_or_collective_close(self):
        for failure in ("validation", "staging", "completion"):
            def complete(epoch):
                if failure == "completion":
                    raise RuntimeError("retirement failed")

            def scenario(ep, forward, events):
                stream = ep._torch.cuda.current_stream(ep.device)
                if failure == "completion":
                    forward(0)
                    with self.assertRaisesRegex(RuntimeError, "retirement failed"):
                        forward(1)
                elif failure == "staging":
                    stream.record_event.return_value.synchronize.side_effect = RuntimeError("staging failed")
                    with self.assertRaisesRegex(RuntimeError, "staging failed"):
                        forward(0)
                    stream.synchronize.assert_called_once()
                else:
                    with self.assertRaisesRegex(ValueError, "save_for_backward"):
                        forward(0, save_for_backward=True)
                self.assertIsNone(ep._engine)
                ep.close()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    forward(0)

            with self.subTest(failure=failure):
                events, _ = self.run_forward_session(scenario, persistent=True, fixed_order=True, iteration_done=complete)
                self.assertNotIn(("stage", 1), events)
                self.assertEqual([e[1] for e in events if e[0] == "exchange-submitted"],
                                 [0] if failure == "completion" else [])
                self.assertFalse(any(e[0] == "call-vote" for e in events))
                self.assertEqual(events.count(("close", False)), 1)
                self.assertLess(events.index(("close", False)), events.index(("shutdown",)))
                self.assertEqual(events.count(("destroy",)), 1)

    def test_persistent_exhaustion_preserves_reverse_backward_and_votes_close_once(self):
        from meon.control import CLOSE

        # The native test double supplies a three-call ceiling, including an
        # empty middle route. Both topologies use the production worker loop.
        for world, backward, native, deferred in itertools.product((8, 16), (False, True), (False, True), (False, True)):
            def scenario(ep, forward, events):
                self.assertEqual(ep.num_forward_calls, 3)
                output, gradients = ep._torch.empty(2, 4), ep._allocate_gradients() if backward else None
                saved = []
                with ep:
                    for i in range(3):
                        returned = forward(i, out=output)
                        if backward:
                            returned, ctx = returned
                            saved.append(ctx)
                        self.assertIs(returned, output)
                    if backward:
                        with self.assertRaisesRegex(ValueError, "budget exhausted"):
                            forward(3, out=output)
                        self.assertEqual(list(ep._contexts), [0, 1, 2])
                        for ctx in reversed(saved):
                            self.assertIs(ep.backward_pass(output, ctx, out=gradients), gradients)
                        self.assertEqual([e[1] for e in events if e[0] == "gradient-dispatch"], [2, 1, 0])
                    self.assertIsNotNone(ep._engine)
                    self.assertEqual(ep._pending_completion is not None, deferred)
                    self.assertNotIn(("shutdown",), events)
                    with self.assertRaisesRegex(RuntimeError, "budget exhausted.*closed"):
                        if world == 8:
                            forward(3, out=output)
                        else:
                            ep.backward_pass(output, saved[0] if saved else None)
                    self.assertIsNone(ep._engine)
                    self.assertTrue(all(ctx._saved is None for ctx in saved))
                ep.close()
                self.assertNotIn(("stage", 3), events)
                self.assertEqual([e[1] for e in events if e[0] == "retire"], [0, 1, 2])
                if native:
                    votes = [e for e in events if e[0] == "call-vote"]
                    self.assertEqual(len(votes), 8 if backward else 4)
                    self.assertEqual(votes[-1][1:3], (CLOSE, 6 if backward else 3))
                self.assertNotIn(("finish",), events)
                for event in (("shutdown",), ("close", True), ("destroy",)):
                    self.assertEqual(events.count(event), 1)

            with self.subTest(world=world, backward=backward, native=native, deferred=deferred):
                self.run_forward_session(scenario, backward=backward, native=native, world_size=world,
                                         persistent=True, caller_allocated_outputs=True, defer=deferred)

    def test_persistent_close_joins_final_deferred_work_and_reports_late_failure(self):
        for backward, failure in itertools.product((False, True), repeat=2):
            entered, updated = threading.Event(), threading.Event()

            def hold(phase, generation):
                if phase == "iteration-done" and generation == 2:
                    entered.set()
                    self.assertTrue(updated.wait(5), "final call blocked before caller work")
                    if failure:
                        raise RuntimeError("late retirement failure")

            def scenario(ep, forward, events):
                forward(0, save_for_backward=False)
                forward(1, save_for_backward=False)
                result = forward(2)
                if backward:
                    output, ctx = result
                    slot = ctx._saved.slot
                    grads = ep.backward_pass(output, ctx)
                    self.assertTrue(slot.in_use)
                    self.assertTrue((grads[1] == 11).all())
                    grads[1].zero_()  # The caller can use the final gradients before retirement.
                self.assertTrue(entered.wait(5))
                self.assertNotIn(("shutdown",), events)
                updated.set()
                if failure:
                    direction = "backward" if backward else "forward"
                    with self.assertRaisesRegex(RuntimeError, f"{direction} 2.*late retirement failure"):
                        ep.close()
                else:
                    ep.close()
                if backward:
                    self.assertFalse(slot.in_use)
                ep.close()
                self.assertEqual(events.count(("destroy",)), 1)
                self.assertIn(("close", not failure), events)
                self.assertNotIn(("finish",), events)

            with self.subTest(backward=backward, failure=failure):
                try:
                    self.run_forward_session(scenario, backward=backward, persistent=True, on_phase=hold)
                finally:
                    updated.set()

    def test_persistent_early_close_discards_contexts_and_releases_once(self):
        for calls in (0, 1):
            def scenario(ep, forward, events):
                with ep:
                    if calls:
                        _, ctx = forward(0)
                        slot = ctx._saved.slot
                        self.assertTrue(slot.in_use)
                if calls:
                    self.assertFalse(slot.in_use)
                ep.close()
                for event in (("shutdown",), ("close", True), ("destroy",)):
                    self.assertEqual(events.count(event), 1)
                self.assertNotIn(("finish",), events)

            self.run_forward_session(scenario, backward=True, persistent=True)

    def test_persistent_statistics_retention_and_nvtx_are_independent(self):
        for mode, ids in ((None, []), ("disabled", []), ("bounded", [1, 2]), ("full", [0, 1, 2])):
            def scenario(ep, forward, events):
                with ep:
                    for i in range(3):
                        forward(i)

            with self.subTest(mode=mode):
                events, report = self.run_forward_session(scenario, persistent=True, statistics_mode=mode,
                                                          statistics_capacity=2, trace_up_launch=True)
                self.assertEqual(events.count(("range-start", "meon/up/up_call")), 3)
                self.assertEqual(events.count(("range-end", "meon/up/format_metadata_stats")), 3)
                self.assertIn(("range-start", "meon/control/join_pending"), events)
                self.assertEqual(events.count(("range-start", "meon/control/close")), 1)
                self.assertLess(events.index(("destroy",)), events.index(("range-end", "meon/control/close")))
                self.assertEqual(bool([e for e in events if e[0] == "read-stats"]), bool(ids))
                if not ids:
                    self.assertNotIn("GroupedGEMM effective throughput", report)
                    self.assertFalse(any(e[0] == "up_end" for e in events))
                for i in range(3):
                    for label in (f"pipeline iteration {i}:", f"down iteration {i}:",
                                  f"up_launch_timing node=0 gpu=0 iteration={i} ",
                                  f"benchmark_metadata node=0 gpu=0 iteration={i} "):
                        self.assertEqual(label in report, i in ids, label)

    def test_finite_statistics_without_tracing_keep_automatic_finish(self):
        def scenario(ep, forward, events):
            for i in range(3):
                forward(i)
            self.assertIsNone(ep._engine)
            ep.close()

        for mode, ids in ((None, []), ("disabled", []), ("bounded", [2]), ("full", [0, 1, 2])):
            with self.subTest(mode=mode):
                events, report = self.run_forward_session(scenario, statistics_mode=mode, statistics_capacity=1)
                self.assertEqual(events.count(("finish",)), 1)
                self.assertEqual(events.count(("shutdown",)), 1)
                self.assertEqual([i for i in range(3) if f"pipeline iteration {i}:" in report], ids)
                self.assertNotIn("up_launch_timing node=", report)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_persistent_exhaustion_and_peer_close_across_gloo(self):
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()

        def votes(value):
            result = [None] * dist.get_world_size()
            dist.all_gather_object(result, value)
            return result

        def scenario(ep, forward, events):
            ep._metadata._all, ep._metadata.rank = votes, rank
            output, ctx = forward(0)
            forward(1, save_for_backward=False)
            forward(2, save_for_backward=False)
            with self.assertRaisesRegex(RuntimeError, "different meon calls"):
                if rank:
                    forward(3)
                else:
                    ep.backward_pass(output, ctx)
            self.assertIn(0, ep._contexts)
            self.assertNotIn(("gradient-dispatch", 0), events)
            if not rank:
                self.assertIn(("resolve-receivers", 0, 0), events)
            ep.backward_pass(output, ctx)
            if rank:
                ep.close()
            else:
                with self.assertRaisesRegex(RuntimeError, "budget exhausted.*closed"):
                    forward(3)
            ep.close()
            self.assertIsNone(ep._engine)
            self.assertEqual(events.count(("destroy",)), 1)
            self.assertNotIn(("stage", 3), events)

        self.run_forward_session(scenario, backward=True, persistent=True, native=False)

    def test_single_node_deferred_caller_stack_without_rdma_publication(self):
        for backward in (False, True):
            def scenario(ep, forward, events):
                self.assertEqual((ep.world_size, ep.local_experts), (8, 16))
                output = ep._torch.empty(2, 4)
                saved = []
                for epoch in range(3):
                    result = forward(epoch, out=output)
                    if backward:
                        result, ctx = result
                        saved.append(ctx)
                    self.assertIs(result, output)
                if backward:
                    gradients = ep._allocate_gradients()
                    self.assertEqual(gradients[1].shape, (16, 4, 8))
                    for ctx in reversed(saved):
                        self.assertIs(ep.backward_pass(output, ctx, out=gradients), gradients)
                self.assertIsNone(ep._engine)
                self.assertIn(("close", True), events)

            with self.subTest(backward=backward):
                events, report = self.run_forward_session(scenario, world_size=8, backward=backward,
                                                          caller_allocated_outputs=True)
                self.assertIn("meon training_control=native_shm", report)
                self.assertEqual([e[1] for e in events if e[0] == "retire"], [0, 1, 2])

    def test_input_staging_waits_after_agreement_before_metadata_submission(self):
        for native, backward in itertools.product((False, True), repeat=2):
            waiting, ready = threading.Event(), threading.Event()
            observed = []

            def scenario(ep, forward, events):
                stream = ep._torch.cuda.current_stream(ep.device)
                observed.append((ep._metadata, events))

                def record():
                    epoch = ep._iteration
                    events.append(("record-inputs", epoch))

                    def synchronize():
                        events.append(("wait-inputs", epoch))
                        if epoch == 0:
                            waiting.set()
                            self.assertTrue(ready.wait(5))

                    return SimpleNamespace(synchronize=synchronize)

                stream.record_event.side_effect = record
                for i in range(3):
                    forward(i)
                ep.close()
                stream.synchronize.assert_not_called()

            with self.subTest(native=native, backward=backward), ThreadPoolExecutor(max_workers=1) as caller:
                job = caller.submit(self.run_forward_session, scenario, native=native, backward=backward,
                                    defer=backward, trace_up_launch=True)
                try:
                    self.assertTrue(waiting.wait(5))
                    meta, events = observed[0]
                    self.assertIn(("range-end", "meon/control/call_agreement"), events)
                    self.assertIsNone(meta.agreed_forward)
                    self.assertNotIn(("exchange-submitted", 0), events)
                finally:
                    ready.set()
                events, _ = job.result(timeout=5)
                for i in range(3):
                    start = events.index(("stage", i))
                    end = events.index(("exchange-submitted", i))
                    actual = events[start:end]
                    order = [("record-inputs", i), ("range-start", "meon/control/call_agreement"),
                             ("range-end", "meon/control/call_agreement"), ("wait-inputs", i),
                             ("range-end", "meon/forward/wait_input_staging")]
                    self.assertEqual(sorted(order, key=actual.index), order)
                    self.assertEqual(events.count(("wait-inputs", i)), 1)

    def test_only_accepted_forward_can_reuse_metadata(self):
        def scenario(ep, forward, events):
            meta = ep._metadata
            with patch.object(meta, "check_forward_ready", side_effect=RuntimeError("live route")):
                with self.assertRaisesRegex(ValueError, "live route"):
                    forward(0)
            self.assertIsNone(meta.agreed_forward)
            self.assertNotIn(("exchange-submitted", 0), events)
            if ep._control.native is not None:
                self.assertTrue(next(e for e in events if e[0] == "call-vote")[-1])
            else:
                with patch.object(meta, "_all", side_effect=lambda v: [v, (*v[:2], "late peer")]):
                    with self.assertRaisesRegex(ValueError, "late peer"):
                        forward(0)
                self.assertIsNone(meta.agreed_forward)
                self.assertNotIn(("exchange-submitted", 0), events)
            forward(0)
            forward(1)  # Empty expert rank.
            ep.close()
            for i in (0, 1):
                self.assertEqual(events.count(("exchange-submitted", i)), 1)
                self.assertLess(events.index(("check-reuse", i)), events.index(("exchange-submitted", i)))
            self.assertIsNone(meta.agreed_forward)

        for native in (False, True):
            with self.subTest(native=native):
                self.run_forward_session(scenario, native=native)

    def test_backward_vote_overlaps_staging_and_gates_dispatch(self):
        for native in (True, False):
            binding, receiving = threading.Event(), threading.Event()

            def on_phase(name, epoch):
                if name == "bind-activation":
                    binding.set()
                    self.assertTrue(receiving.wait(3), "binding serialized before receiver setup")

            def scenario(ep, forward, events):
                output, ctx = forward(0)
                grad = output + 10
                grad[0].add_(3)
                ctx._saved.local_x3 = ep._torch.tensor([1, 0])
                stream = ep._torch.cuda.current_stream(ep.device)
                prepare = ep._control.prepare_backward
                vote = ep._control.call_votes

                def preparing(*args):
                    receiving.set()
                    self.assertTrue(binding.wait(3), "receiver setup serialized before binding")
                    stream.record_event.assert_called_once()
                    stream.record_event.return_value.synchronize.assert_not_called()
                    ep._torch.testing.assert_close(ep._send, grad)
                    ep._torch.testing.assert_close(ep._metadata.staging.destination, grad.flip(0))
                    return prepare(*args)

                def voting(*args):
                    self.assertIn(("prepare-receivers", 0, 1), events)
                    self.assertIn(("range-end", "meon/backward/bind_activation"), events)
                    stream.record_event.return_value.synchronize.assert_not_called()
                    return vote(*args)

                def waiting():
                    self.assertNotIn(("resolve-receivers", 0, 1), events)
                    self.assertNotIn(("gradient-dispatch", 0), events)
                    events.append(("staged",))

                stream.reset_mock()
                stream.record_event.return_value.synchronize.side_effect = waiting
                with patch.object(ep._control, "prepare_backward", side_effect=preparing), \
                        patch.object(ep._control, "call_votes", side_effect=voting) as votes, \
                        patch.object(ep._torch, "index_select", wraps=ep._torch.index_select) as gather:
                    ep.backward_pass(grad, ctx)
                    votes.assert_called_once_with(("backward", 0), 1, None)
                    gather.assert_called_once()
                stream.synchronize.assert_not_called()
                ep.close()
                start = events.index(("returned", 0))
                tail = events[start:]
                order = [("range-end", "meon/control/join_pending"),
                         ("range-end", "meon/backward/stage_inputs"),
                         ("range-start", "meon/backward/prepare_receivers"),
                         ("range-end", "meon/backward/prepare_receivers"),
                         ("range-end", "meon/control/call_agreement"), ("staged",),
                         ("resolve-receivers", 0, 1), ("range-start", "meon/backward/submit_payload"),
                         ("gradient-dispatch", 0), ("iteration-done", 0)]
                self.assertEqual(sorted(order, key=tail.index), order)
                self.assertFalse(any(e[0] in ("backward-start", "activate-context") for e in events))

            with self.subTest(native=native):
                _, report = self.run_forward_session(scenario, backward=True, native=native, trace_up_launch=True,
                                                     on_phase=on_phase)
                self.assertIn("meon backward_start=call_agreement", report)

    def test_fixed_training_retires_before_done_and_only_skips_forward_votes(self):
        for native, defer, epochs in itertools.product((False, True), repeat=3):
            def scenario(ep, forward, events):
                with patch.object(ep._control, "call_votes", wraps=ep._control.call_votes) as votes:
                    layers = [forward(i) for i in range(3)]
                    votes.assert_not_called()
                    for i in (2, 1, 0):
                        ep.backward_pass(*layers[i])
                    expected = [] if epochs else [(("backward", i), 5 - i, None) for i in (2, 1, 0)]
                    self.assertEqual([c.args for c in votes.call_args_list], expected)
                    ep.close()
                    votes.assert_called_with("close", 6, None)

            with self.subTest(native=native, defer=defer, epoch_receivers=epochs):
                events, report = self.run_forward_session(
                    scenario, backward=True, native=native, defer=defer, persistent=True, fixed_order=True,
                    epoch_receivers=epochs, trace_up_launch=True, overlap_save=True, statistics_mode="bounded")
                self.assertIn("meon metadata_reuse=forward_done fixed_order=true", report)
                self.assertIn("pipeline iteration 2:", report)
                self.assertFalse(any(e[0] == "retire-and-complete" for e in events))
                self.assertEqual([e[1] for e in events if e[0] == "iteration-done"], [2, 1, 0])
                for i in range(3):
                    order = [("check-reuse", i), ("stage", i), ("exchange-submitted", i),
                             ("save", i), ("retire-training", i),
                             ("saved-forward-done" if native else "forward-done", i), ("release-forward", i),
                             ("check-reuse", i + 1) if i < 2 else ("prepare-receivers", 2, 3)]
                    self.assertEqual(sorted(order, key=events.index), order)
                    self.assertLess(events.index(("inter-finish", i)), events.index(("retire-training", i)))

    def test_fixed_training_retains_readers_across_unsaved_forward_and_backward(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            self.assertIsNone(forward(1, save_for_backward=False)[1])
            ep.backward_pass(output, ctx)
            self.assertIsNone(forward(2, save_for_backward=False)[1])
            self.assertIsNone(ep._engine)

        events, _ = self.run_forward_session(scenario, backward=True, fixed_order=True, epoch_receivers=True,
                                             world_size=8, worker_check="check_intra_node_combine")
        self.assertFalse(any(e[0] == "call-vote" for e in events))
        order = [("save", 0), ("intra-node-done", 0), ("retire-training", 0), ("saved-forward-done", 0),
                 ("release-forward", 0), ("intra-node-done", 1), ("retire-training", 1), ("forward-done", 1),
                 ("release-forward", 1), ("prepare-receivers", 0, 2), ("iteration-done", 0),
                 ("check-reuse", 2), ("retire-training", 2), ("forward-done", 2), ("release-forward", 2),
                 ("finish",)]
        self.assertEqual(sorted(order, key=events.index), order)

    def test_fixed_training_waits_for_projection_readers_before_forward_done(self):
        def scenario(ep, forward, events):
            forward(0)
            ep.close()

        events, _ = self.run_forward_session(scenario, backward=True, fixed_order=True,
                                             persistent=True, worker_check="check_projections")
        order = [("save", 0), ("check-projections", 0), ("projections-checked-0",),
                 ("retire-training", 0), ("saved-forward-done", 0), ("release-forward", 0)]
        self.assertEqual(sorted(order, key=events.index), order)

    def test_fixed_training_retirement_failure_blocks_reuse(self):
        def fail(name, epoch):
            if name == "retire-training":
                raise RuntimeError("route retirement failed")

        def scenario(ep, forward, events):
            forward(0)
            with self.assertRaisesRegex(RuntimeError, "route retirement failed"):
                forward(1)
            self.assertIsNone(ep._engine)
            self.assertNotIn(("release-forward", 0), events)
            self.assertNotIn(("stage", 1), events)
            self.assertNotIn(("exchange-submitted", 1), events)
            self.assertIn(("close", False), events)

        for native in (True, False):
            with self.subTest(native=native):
                self.run_forward_session(scenario, backward=True, fixed_order=True, epoch_receivers=True,
                                         native=native, persistent=True, on_phase=fail)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_fixed_training_save_failure_across_gloo(self):
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()

        def votes(status):
            statuses = [None] * dist.get_world_size()
            dist.all_gather_object(statuses, status)
            return statuses

        def fail(name, epoch):
            if rank == 1 and name == "save" and epoch == 1:
                raise RuntimeError("injected save failure")

        def scenario(ep, forward, events):
            ep._metadata._all, ep._metadata.rank = votes, rank
            with patch.object(ep._control, "call_votes", side_effect=AssertionError("unexpected admission")):
                forward(0)
                with self.assertRaisesRegex(RuntimeError, "rank 1: RuntimeError: injected save failure"):
                    forward(1)
                    forward(2)  # The other rank sees deferred failure at the join.
            self.assertIn(("release-forward", 0), events)
            self.assertNotIn(("release-forward", 1), events)
            self.assertNotIn(("exchange-submitted", 2), events)
            self.assertIsNone(ep._engine)

        self.run_forward_session(scenario, backward=True, fixed_order=True, epoch_receivers=True,
                                 native=False, persistent=True, on_phase=fail)

    def test_epoch_receivers_skip_only_backward_votes_and_join_current_staging(self):
        def scenario(ep, forward, events):
            self.assertEqual(events.count(("enable-epoch-receivers",)), 1)
            with patch.object(ep._control, "call_votes", wraps=ep._control.call_votes) as votes:
                layers = [forward(i) for i in range(3)]
                self.assertEqual(votes.call_count, 3)
                for i in (2, 1, 0):
                    grad, ctx = layers[i]
                    ep.backward_pass(grad, ctx)
                    self.assertEqual(votes.call_count, 3)
                ep.close()
                self.assertEqual(votes.call_count, 4)
            for i in (2, 1, 0):
                tail = events[events.index(("prepare-receivers", i, 5-i)):]
                order = [("range-end", "meon/backward/wait_input_staging"),
                         ("resolve-receivers", i, 1), ("gradient-dispatch", i),
                         ("range-start", "meon/backward/score_grad"), ("gradient-returns-start", i),
                         ("gradient-returns-done", i), ("iteration-done", i)]
                self.assertEqual(order, sorted(order, key=tail.index))
                self.assertNotIn(("backward-start", i), events)

        for native in (False, True):
            with self.subTest(native=native):
                _, report = self.run_forward_session(scenario, backward=True, native=native, persistent=True,
                                                     epoch_receivers=True, trace_up_launch=True)
                self.assertIn("meon forward_start=epoch_receivers", report)
                self.assertIn("meon backward_start=epoch_receivers", report)

    def test_epoch_receivers_drain_local_forwarding_if_replay_fails_before_dispatch(self):
        def scenario(ep, forward, events):
            grad, ctx = forward(0)
            slot = ctx._saved.slot
            library = ep._metadata.library
            shutdown = library.rdma_proxy_shutdown

            def fail_replay(current):
                # Accepted receivers may already be reading the local x3 slice.
                self.assertEqual(events.count(("resolve-receivers", 0, 1)), 1)
                self.assertLess(events.index(("range-end", "meon/backward/wait_input_staging")),
                                events.index(("resolve-receivers", 0, 1)))
                raise RuntimeError("saved replay failed")

            def drain(handle):
                self.assertTrue(slot.in_use)
                return shutdown(handle)

            ctx._saved.replay = fail_replay
            with patch.object(library, "rdma_proxy_shutdown", drain), \
                    self.assertRaisesRegex(RuntimeError, "saved replay failed"):
                ep.backward_pass(grad, ctx)
            self.assertEqual(events.count(("shutdown",)), 1)
            self.assertNotIn(("gradient-dispatch", 0), events)
            self.assertNotIn(("launch-activation", 0), events)
            self.assertFalse(slot.in_use)
            self.assertIsNone(ep._engine)

        self.run_forward_session(scenario, backward=True, persistent=True, fixed_order=True,
                                 epoch_receivers=True, trace_up_launch=True)

    def test_epoch_receivers_join_failed_dispatch_before_score_grad(self):
        def scenario(ep, forward, events):
            grad, ctx = forward(0)
            with patch.object(ep._metadata.library, "rdma_proxy_run_backward_payload",
                              side_effect=RuntimeError("notification drain failed")), \
                    self.assertRaisesRegex(RuntimeError, "notification drain failed"):
                ep.backward_pass(grad, ctx)
            self.assertNotIn(("range-start", "meon/backward/score_grad"), events)
            self.assertNotIn(("weight-gradients",), events)
            self.assertNotIn(("gradient-returns-start", 0), events)
            self.assertNotIn(("iteration-done", 0), events)
            self.assertIsNone(ep._engine)

        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                self.run_forward_session(scenario, backward=True, persistent=persistent, epoch_receivers=True,
                                         trace_up_launch=True)

    def test_backward_waits_for_activation_before_scores_only_when_timing(self):
        def scenario(ep, forward, events):
            layers = [forward(i, out=ep._torch.empty_like(ep._send)) for i in range(3)]
            gradients = ep._allocate_gradients()
            for i in (2, 1, 0):
                start = len(events)
                self.assertIs(ep.backward_pass(*layers[i], out=gradients), gradients)
                step = events[start:]
                rows = (2, 0, 1)[i]
                self.assertEqual(step.count(("launch-activation", i)), int(rows > 0))
                order = [("restore-maps", i), ("score-launch", i), ("weight-gradients",),
                         ("gradient-returns-start", i), ("enqueue-reset", rows), ("join-reset", rows)]
                if rows:
                    order.insert(0, ("launch-activation", i))
                self.assertEqual(sorted(order, key=step.index), order)
                self.assertLess(step.index(("gradient-dispatch", i)), step.index(("score-launch", i)))
                before_weights = step[:step.index(("weight-gradients",))]
                self.assertNotIn(("device-sync",), before_weights)
                if ep.statistics_mode == "disabled":
                    self.assertNotIn(("join-stream",), before_weights)
                else:
                    self.assertLess(step.index(("join-stream",)), step.index(("score-launch", i)))
            ep.close()

        for mode, defer in itertools.product(("disabled", "bounded", "full"), (True, False)):
            with self.subTest(mode=mode, defer=defer):
                self.run_forward_session(scenario, backward=True, persistent=True, statistics_mode=mode, defer=defer,
                                         caller_allocated_outputs=True, fixed_order=True, epoch_receivers=True,
                                         trace_up_launch=True, score_launch=Mock())

    def test_fused_scores_use_saved_route_before_weights_and_abort_on_launch_error(self):
        launch = Mock(side_effect=[None, None, RuntimeError("score launch failed")])

        def scenario(ep, forward, events):
            layers = [forward(i) for i in range(3)]
            for i in (2, 1, 0):
                tail = len(events)
                if i:
                    ep.backward_pass(*layers[i])
                else:
                    with self.assertRaisesRegex(RuntimeError, "score launch failed"):
                        ep.backward_pass(*layers[i])
                step = events[tail:]
                order = [("gradient-dispatch", i), ("score-launch", i)]
                if i:
                    order.extend([("weight-gradients",), ("gradient-returns-start", i)])
                else:
                    self.assertNotIn(("weight-gradients",), step)
                    self.assertNotIn(("gradient-returns-start", i), step)
                    self.assertIsNone(ep._engine)
                self.assertEqual(order, sorted(order, key=step.index))

        self.run_forward_session(scenario, backward=True, score_launch=launch)

    def test_epoch_receivers_with_fixed_order_forward_only(self):
        def scenario(ep, forward, events):
            with patch.object(ep._control, "call_votes", wraps=ep._control.call_votes) as votes:
                for i in range(3):
                    forward(i)
                votes.assert_not_called()
                ep.close()
                votes.assert_called_once_with("close", 3, None)
            self.assertEqual(events.count(("enable-epoch-receivers",)), 1)
            self.assertEqual([e[1] for e in events if e[0] == "retire-and-complete"], [0, 1, 2])

        _, report = self.run_forward_session(scenario, fixed_order=True, persistent=True, epoch_receivers=True)
        self.assertIn("meon forward_start=epoch_receivers", report)

    def test_epoch_receivers_require_unanimous_support(self):
        for support in ("mixed", "missing"):
            with self.subTest(support=support), self.assertRaisesRegex(RuntimeError, "epoch receivers require"):
                self.run_forward_session(lambda *_: self.fail("admitted unsupported session"),
                                         backward=True, receiver_support=support, epoch_receivers=True)

    def test_epoch_receivers_abort_failed_binding_without_retry(self):
        def fail(name, epoch):
            if name == "bind-activation":
                raise RuntimeError("binding failed")

        def scenario(ep, forward, events):
            grad, ctx = forward(0)
            stream = ep._torch.cuda.current_stream(ep.device)
            stream.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "binding failed"):
                ep.backward_pass(grad, ctx)
            stream.record_event.return_value.synchronize.assert_called_once()
            self.assertFalse(any(e[0] in ("resolve-receivers", "gradient-dispatch") for e in events))
            self.assertIsNone(ep._engine)

        self.run_forward_session(scenario, backward=True, epoch_receivers=True, on_phase=fail)

    def test_backward_activation_failure_rolls_back_receivers_before_retry(self):
        def scenario(ep, forward, events):
            grad, ctx = forward(0)
            stream = ep._torch.cuda.current_stream(ep.device)
            stream.reset_mock()
            with self.assertRaisesRegex(ValueError, "binding failed"):
                ep.backward_pass(grad, ctx)
            stream.record_event.return_value.synchronize.assert_called_once()
            self.assertIn(("resolve-receivers", 0, 0), events)
            self.assertNotIn(("gradient-dispatch", 0), events)
            self.assertTrue(ctx._saved.slot.in_use)
            self.assertEqual(ep._operation, 1)
            ep.backward_pass(grad, ctx)
            self.assertEqual(events.count(("prepare-receivers", 0, 1)), 2)
            self.assertEqual(events.count(("gradient-dispatch", 0)), 1)
            ep.close()

        for native in (True, False):
            attempts = itertools.count()

            def fail_once(name, epoch):
                if name == "bind-activation" and next(attempts) == 0:
                    raise RuntimeError("binding failed")

            with self.subTest(native=native):
                self.run_forward_session(scenario, backward=True, native=native, on_phase=fail_once)

    def test_backward_rejection_releases_receivers_and_preserves_context(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            slot = ctx._saved.slot
            stream = ep._torch.cuda.current_stream(ep.device)
            with self.assertRaisesRegex(ValueError, "grad_output"):
                ep.backward_pass(output[:1], ctx)
            self.assertNotIn(("prepare-receivers", 0, 1), events)
            for phase in (("forward", 1, False), ("backward", 1), ("backward", 0)):
                error = "invalid peer gradient" if phase == ("backward", 0) else None
                with patch.object(ep._metadata, "_all", side_effect=lambda v: [v, (phase, 1, error)]), \
                        self.assertRaisesRegex((RuntimeError, ValueError), error or "different meon calls"):
                    ep.backward_pass(output, ctx)
            with patch.object(stream, "record_event", side_effect=RuntimeError("partial submission")), \
                    self.assertRaisesRegex(ValueError, "partial submission"):
                ep.backward_pass(output, ctx)
            stream.synchronize.assert_called_once()
            # Only the three rejected votes reached receiver preparation.
            self.assertEqual(events.count(("prepare-receivers", 0, 1)), 3)
            self.assertEqual(events.count(("resolve-receivers", 0, 0)), 3)
            self.assertNotIn(("gradient-dispatch", 0), events)
            self.assertTrue(slot.in_use)
            self.assertEqual(ep._operation, 1)
            forward(1, save_for_backward=False)
            ep.backward_pass(output, ctx)
            self.assertIn(("prepare-receivers", 0, 2), events)
            self.assertEqual(events.count(("gradient-dispatch", 0)), 1)
            ep.close()

        self.run_forward_session(scenario, backward=True, defer=False, native=False)

    def test_backward_receiver_failure_drains_already_staged_gradient(self):
        def scenario(ep, forward, events):
            grad, ctx = forward(0)
            stream = ep._torch.cuda.current_stream(ep.device)
            stream.reset_mock()
            with patch.object(ep._metadata.library, "rdma_proxy_prepare_backward_receivers",
                              side_effect=RuntimeError("receiver setup failed")), \
                    self.assertRaisesRegex(ValueError, "receiver setup failed"):
                ep.backward_pass(grad, ctx)
            stream.record_event.assert_called_once()
            stream.record_event.return_value.synchronize.assert_called_once()
            self.assertIn(("range-end", "meon/backward/wait_input_staging"), events)
            self.assertFalse(any(e[0] in ("resolve-receivers", "gradient-dispatch") for e in events))
            self.assertEqual(ep._operation, 1)
            ep.close()

        self.run_forward_session(scenario, backward=True, trace_up_launch=True)

    def test_backward_peer_close_or_broken_vote_drains_staging(self):
        for broken in (True, False):
            def scenario(ep, forward, events):
                output, ctx = forward(0)
                stream = ep._torch.cuda.current_stream(ep.device)
                stream.record_event.return_value.synchronize.side_effect = lambda: events.append(("drained",))

                def vote(*args):
                    if broken:
                        raise RuntimeError("lost peer")
                    return True, ()

                with patch.object(ep._control, "call_votes", side_effect=vote), \
                        self.assertRaisesRegex(RuntimeError, "lost peer" if broken else "peer closed"):
                    ep.backward_pass(output, ctx)
                self.assertIsNone(ep._engine)
                self.assertNotIn(("gradient-dispatch", 0), events)
                self.assertLess(events.index(("drained",)), events.index(("shutdown",)))
                if not broken:
                    self.assertLess(events.index(("resolve-receivers", 0, 0)), events.index(("shutdown",)))
                self.assertIn(("close", not broken), events)

            with self.subTest(broken=broken):
                self.run_forward_session(scenario, backward=True)

    def test_backward_start_fallback_is_collective(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            ep.backward_pass(output, ctx)
            ep.close()
            self.assertEqual(events.count(("activate-context", 0)), 1)
            self.assertEqual(sum(e[0] == "backward-start" for e in events), 1)
            self.assertFalse(any(e[0] == "prepare-receivers" for e in events))

        for support in ("missing", "mixed"):
            with self.subTest(support=support):
                _, report = self.run_forward_session(scenario, backward=True, receiver_support=support)
                self.assertNotIn("backward_start=call_agreement", report)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_backward_gloo_disagreement_retry_and_peer_close(self):
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()

        def votes(value):
            result = [None, None]
            dist.all_gather_object(result, value)
            return result

        def scenario(ep, forward, events):
            ep._metadata._all = votes
            output, first = forward(0)
            _, second = forward(1)
            with self.assertRaisesRegex(RuntimeError, "different meon calls"):
                ep.backward_pass(output, first if rank else second)
            with self.assertRaisesRegex(ValueError, "grad_output"):
                ep.backward_pass(output if rank else output[:1], second)
            self.assertFalse(any(e[0] == "gradient-dispatch" for e in events))
            ep.backward_pass(output, second)
            self.assertEqual(events.count(("gradient-dispatch", 1)), 1)
            if rank:
                ep.close()
            else:
                with self.assertRaisesRegex(RuntimeError, "peer closed"):
                    ep.backward_pass(output, first)
                self.assertIn(("resolve-receivers", 0, 0), events)
            self.assertNotIn(("gradient-dispatch", 0), events)
            self.assertIsNone(ep._engine)

        self.run_forward_session(scenario, backward=True, defer=False, native=False)

    def test_caller_forward_only_reuse_and_automatic_shutdown(self):
        def scenario(ep, forward, events):
            out = ep._torch.empty(2, 4)
            self.assertIn(("release-warmup",), events)
            with self.assertRaisesRegex(ValueError, "out="):
                forward(0)
            for i in range(3):
                out.fill_(float("nan"))
                self.assertIs(forward(i, out=out), out)
            self.assertIsNone(ep._engine)
            self.assertEqual(events.count(("release-output",)), 3 if defer else 0)
            self.assertLess(events.index(("retire", 2)), events.index(("shutdown",)))
            self.assertIn(("close", True), events)

        for defer in (False, True):
            with self.subTest(defer=defer):
                self.run_forward_session(scenario, caller_allocated_outputs=True, defer=defer)

    def test_deferred_caller_outputs_released_while_sends_are_pending(self):
        gates = {name: (threading.Event(), threading.Event())
                 for name in ("payload-ready", "gradient-returns-done")}

        def hold(phase, epoch):
            if not epoch and phase in gates:
                entered, release = gates[phase]
                entered.set()
                self.assertTrue(release.wait(5))

        def scenario(ep, forward, events):
            torch = ep._torch
            self.assertIsNone(ep.first_gradients)
            self.assertIsNone(ep._warmup_dw)
            self.assertIn(("release-warmup",), events)
            buf = torch.empty(2, 4)
            output, ctx = forward(0, out=buf)
            self.assertIs(output, buf)
            slot = ctx._saved.slot
            self.assertTrue(gates["payload-ready"][0].wait(5))
            self.assertFalse(ep._pending_completion.done())
            ref = weakref.ref(output)
            del buf, output
            self.assertIsNone(ref())
            gates["payload-ready"][1].set()

            grad = torch.full((2, 4), 7.)
            supplied = ep._allocate_gradients()
            with self.assertRaisesRegex(ValueError, "overlaps grad_output"):
                ep.backward_pass(grad, ctx, out=(grad, *supplied[1:]))
            self.assertNotIn(("prepare-receivers", 0, 1), events)
            result = ep.backward_pass(grad, ctx, out=supplied)
            self.assertTrue(gates["gradient-returns-done"][0].wait(5))
            self.assertFalse(ep._pending_completion.done())
            self.assertTrue(slot.in_use)
            self.assertEqual(events.count(("release-output",)), 2)
            self.assertIs(result, supplied)
            for value, expected in zip(result, (7, 11, 22, 33)):
                self.assertTrue((value == expected).all())
                value.zero_()
            refs = [weakref.ref(t) for t in result]
            del supplied, result, value
            self.assertEqual([ref() for ref in refs], [None] * 4)
            gates["gradient-returns-done"][1].set()
            ep.close()
            self.assertFalse(slot.in_use)
            self.assertIn(("close", True), events)

        try:
            self.run_forward_session(scenario, backward=True, caller_allocated_outputs=True, on_phase=hold)
        finally:
            for _, release in gates.values():
                release.set()

    def test_caller_output_final_drain_and_late_failure(self):
        for failure in (None, "early", "final"):
            def fail(phase, epoch):
                if failure and phase == "iteration-done" and epoch == 0:
                    raise RuntimeError("late transport error")

            def scenario(ep, forward, events):
                buf = ep._torch.empty(2, 4)
                _, ctx = forward(0, out=buf)
                slot = ctx._saved.slot
                if failure != "early":
                    for i in (1, 2):
                        forward(i, out=buf, save_for_backward=False)
                outputs = ep._allocate_gradients()
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "backward 0.*late transport error"):
                        ep.backward_pass(buf, ctx, out=outputs)
                        if failure == "early":
                            forward(1, out=buf)
                    if failure == "early":
                        self.assertNotIn(("stage", 1), events)
                else:
                    self.assertIs(ep.backward_pass(buf, ctx, out=outputs), outputs)
                    self.assertTrue((outputs[0] == 3).all())
                self.assertIsNone(ep._engine)
                self.assertFalse(slot.in_use)
                self.assertIn(("close", failure is None), events)

            with self.subTest(failure=failure):
                self.run_forward_session(scenario, backward=True, caller_allocated_outputs=True, on_phase=fail)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("2", "16"), "requires two or sixteen torchrun ranks")
    def test_caller_output_gloo_rejection_and_retry(self):
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()

        def votes(value):
            result = [None] * dist.get_world_size()
            dist.all_gather_object(result, value)
            return result

        def scenario(ep, forward, events):
            ep._metadata._all = votes
            ep._metadata.rank = rank
            buf = ep._torch.empty(2, 4)
            with self.assertRaisesRegex(ValueError, "rank 1.*out"):
                forward(0, out=buf[:1] if rank == 1 else buf)
            self.assertNotIn(("exchange-submitted", 0), events)
            self.assertNotIn(("install", 0), events)
            output, ctx = forward(0, out=buf)
            self.assertEqual(events.count(("exchange-submitted", 0)), 1)
            grads = ep._allocate_gradients()
            with self.assertRaisesRegex(ValueError, "rank 0.*dw1.*strides"):
                ep.backward_pass(output, ctx, out=grads if rank else
                                 (grads[0], grads[1].contiguous(), *grads[2:]))
            if rank:
                self.assertIn(("resolve-receivers", 0, 0), events)
            self.assertNotIn(("gradient-dispatch", 0), events)
            self.assertIs(ep.backward_pass(output, ctx, out=grads), grads)
            self.assertEqual(events.count(("gradient-dispatch", 0)), 1)
            ep.close()

        self.run_forward_session(scenario, backward=True, caller_allocated_outputs=True, native=False)

    def test_save_after_down_orders_final_combine_on_each_saved_generation(self):
        def scenario(ep, forward, events):
            if enabled and not check:
                self.assertIn(("warmup-gather", 124, 8), events)
            else:
                self.assertFalse(any(event[0] == "warmup-gather" for event in events))
            contexts = []
            for epoch, rows in enumerate((2, 0, 1)):
                save = epoch != skip
                output, ctx = forward(epoch, save_for_backward=save)
                if save:
                    contexts.append(ctx)
                early = save and not check and enabled
                self.assertEqual(events.count(("save", epoch)), int(save))
                self.assertEqual(events.count(("inter-wait-save", epoch)), int(early))
                self.assertEqual(events.count(("enqueue-save", epoch)), int(early))
                if early:
                    order = [("down", rows), ("arm-maps", epoch), ("combine", rows),
                             ("enqueue-save", epoch), ("compute-record", epoch),
                             ("inter-wait-save", epoch), ("inter-enqueue", epoch),
                             ("enqueue-reset", rows), ("join-reset", rows), ("returned", epoch)]
                    self.assertEqual(sorted(order, key=events.index), order)
                elif save:
                    self.assertLess(events.index(("inter-enqueue", epoch)), events.index(("save", epoch)))
            for ctx in reversed(contexts):
                ep.backward_pass(output, ctx)
            ep.close()

        for defer, skip, enabled, check in (
                (True, None, True, None), (False, 1, True, None), (True, 0, True, None),
                (True, None, False, None), (True, None, True, "check_inter_node_combine")):
            with self.subTest(defer=defer, skip=skip, enabled=enabled, check=check):
                _, log = self.run_forward_session(scenario, backward=True, defer=defer, overlap_save=enabled,
                                                  worker_check=check)
                mode = "after_join" if check else "after_down" if enabled else "after_reset"
                self.assertIn(f"meon forward_save={mode}", log)

    def test_save_gather_budget_and_unreserved_fallback(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            self.assertEqual(("enqueue-save", 0) in events, reserved)
            if reserved:
                self.assertLess(events.index(("warmup-gather", ctas, 8)), events.index(("install", 0)))
            else:
                self.assertLess(events.index(("join-reset", 2)), events.index(("save", 0)))
            ep.backward_pass(output, ctx)
            ep.close()

        for ctas, reserved in ((0, True), (72, True), (124, False)):
            with self.subTest(ctas=ctas, reserved=reserved):
                _, log = self.run_forward_session(scenario, backward=True, overlap_save=True,
                                                  save_gather_ctas=ctas, reserve_save=reserved, trace_save=True)
                detail = f"save_gather_ctas={ctas}" if ctas else "save_gather=torch"
                self.assertIn(detail if reserved else "forward_save=after_reset", log)
                self.assertEqual("forward=0] reset complete" in log, reserved)

    def test_auto_save_gather_uses_base_budget_with_space_for_forward_combine(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            self.assertIn(("warmup-gather", expected, combine), events)
            ep.backward_pass(output, ctx)
            ep.close()

        for combine, explicit, expected in ((8, None, 124), (12, None, 120), (12, 96, 96)):
            with self.subTest(combine=combine, explicit=explicit):
                self.run_forward_session(scenario, backward=True, overlap_save=True,
                                         forward_down_sm_count=112, forward_combine_ctas=combine,
                                         save_gather_ctas=explicit)

    def test_slow_save_trace_queries_current_forward_events(self):
        runner, finished, log, packed = Mock(), Mock(), Mock(), Mock()
        runner.reset_end.query.side_effect = (False, False, True)
        packed.query.return_value = False
        finished.query.return_value = False
        runner.intra_node_combine.inter_node_combine.end.query.return_value = False
        with patch.object(worker.time, "monotonic", side_effect=(0, 6, 6)), patch.object(worker.time, "sleep"):
            worker.trace_save_reset(runner, finished, log, packed)
        self.assertEqual([call.args[0] for call in log.call_args_list],
                         ["waiting for reset", "pending=gather,save,final,reset", "reset complete"])
        finished.synchronize.assert_not_called()

    def test_deferred_training_returns_ready_tensors_and_joins_before_next_call(self):
        # Hold both transport and the actual native barriers across API returns.
        # The final saved forward exhausts the forward budget but still has B2/B1/B0.
        phases = [("payload-ready", 0), ("saved-forward-done", 1), ("saved-forward-done", 2),
                  ("gradient-returns-done", 2), ("iteration-done", 1)]
        gates = {phase: (threading.Event(), threading.Event()) for phase in phases}

        def hold(name, epoch):
            if (name, epoch) in gates:
                entered, release = gates[name, epoch]
                entered.set()
                self.assertTrue(release.wait(5), f"{name} {epoch} blocked the preceding return")

        def scenario(ep, forward, events):
            def after_return(index, next_call):
                entered, release = gates[phases[index]]
                self.assertTrue(entered.wait(5), phases[index])
                pending = ep._pending_completion
                self.assertFalse(pending.done())
                wait = pending.result
                before = ep._send.clone()

                def joining():
                    # The next operation cannot stage or vote before this join.
                    self.assertEqual(sum(e[0] == "call-vote" for e in events), index + 1)
                    self.assertEqual(sum(e[0] == "stage" for e in events), min(index + 1, 3))
                    self.assertTrue((ep._send == before).all())
                    release.set()
                    return wait()

                with patch.object(pending, "result", joining):
                    return next_call()

            outputs, contexts = [], []
            for i in range(3):
                output, ctx = forward(i) if i == 0 else after_return(i - 1, lambda: forward(i))
                self.assertEqual(events.count(("save", i)), 1)
                self.assertNotIn(("release-forward", i), events)
                self.assertTrue((ctx.saved_h == i + 1).all())
                self.assertLess(events.index(("enqueue-save", i)), events.index(("join-reset", (2, 0, 1)[i])))
                outputs.append(output)
                contexts.append(ctx)

            slots = [ctx._saved.slot for ctx in contexts]
            for i in (2, 1, 0):
                grad = outputs[i] + 10
                dx, dw1, dw2, scores = after_return(4 - i, lambda: ep.backward_pass(grad, contexts[i]))
                self.assertEqual(events.count(("restore-maps", i)), 1)
                self.assertLess(events.index(("restore-maps", i)), events.index(("gradient-returns-start", i)))
                for tensor, expected in zip((dx, dw1, dw2, scores), (i + 11, 11, 22, 33)):
                    self.assertTrue((tensor == expected).all())
                    tensor.zero_()  # Caller-owned gradients can be modified immediately.
                self.assertEqual(events.count(("join-reset", (2, 0, 1)[i])), 2)
                with self.assertRaisesRegex(RuntimeError, "retired"):
                    _ = contexts[i].saved_h
                if i:
                    self.assertTrue(slots[i].in_use)
                if i < 2:
                    self.assertFalse(slots[i + 1].in_use)
            self.assertFalse(any(slot.in_use for slot in slots))
            self.assertIsNone(ep._engine)
            self.assertIn(("destroy",), events)
            self.assertEqual([e[1] for e in events if e[0] == "iteration-done"], [2, 1, 0])
            self.assertEqual([e[1] for e in events if e[0] == "release-forward"], [0, 1, 2])
            self.assertEqual([e[1] for e in events if e[0] == "restore-maps"], [2, 1, 0])
            self.assertEqual(events.count(("range-end", "meon/control/join_pending")), 5)
            self.assertEqual(events.count(("range-end", "meon/control/iteration_done")), 3)
            ep.close()

        try:
            self.run_forward_session(scenario, backward=True, on_phase=hold, trace_up_launch=True, overlap_save=True)
        finally:
            for _, release in gates.values():
                release.set()

    def test_deferred_training_joins_at_close_and_keeps_unsaved_forward_completion(self):
        for phase in ("forward-done", "iteration-done"):
            entered, release = threading.Event(), threading.Event()

            def hold(name, epoch):
                if name == phase:
                    entered.set()
                    self.assertTrue(release.wait(5))

            def scenario(ep, forward, events):
                output, ctx = forward(0, save_for_backward=phase == "iteration-done")
                if ctx is None:
                    self.assertNotIn(("save", 0), events)
                else:
                    ep.backward_pass(output, ctx)
                    self.assertIn(("range-end", "meon/control/save_status"), events)
                self.assertTrue(entered.wait(5))
                pending = ep._pending_completion
                wait = pending.result

                def joining():
                    self.assertNotIn(("shutdown",), events)
                    release.set()
                    return wait()

                with patch.object(pending, "result", joining):
                    ep.close()
                self.assertIn(("close", True), events)
                self.assertIsNone(ep._engine)

            with self.subTest(phase=phase):
                self.run_forward_session(scenario, backward=True, native=False, on_phase=hold, trace_up_launch=True)

    def test_deferred_training_failures_identify_the_pass_and_prevent_reuse(self):
        for failure, report in (("save", "forward"), ("saved-forward-done", "backward"),
                                ("release-forward", "close"), ("iteration-done", "forward"),
                                ("iteration-done", "close"), ("iteration-done", "final")):
            def fail(name, epoch):
                if name == failure and epoch == 0:
                    raise RuntimeError("injected training failure")

            def scenario(ep, forward, events):
                operation = "backward" if failure == "iteration-done" else "forward"
                message = f"{operation} 0.*injected training failure"
                if failure == "save":
                    with self.assertRaisesRegex(RuntimeError, message):
                        forward(0)
                    self.assertIn(("saved-forward-done", 0), events)
                    self.assertNotIn(("returned", 0), events)
                else:
                    output, ctx = forward(0)
                    slot = ctx._saved.slot
                    if report == "final":
                        forward(1, save_for_backward=False)
                        forward(2, save_for_backward=False)
                    elif operation == "backward":
                        ep.backward_pass(output, ctx)
                    votes = sum(e[0] == "call-vote" for e in events)
                    with self.assertRaisesRegex(RuntimeError, message):
                        if report in ("backward", "final"):
                            ep.backward_pass(output, ctx)
                        elif report == "forward":
                            forward(1)
                        else:
                            ep.close()
                    self.assertEqual(sum(e[0] == "call-vote" for e in events), votes + int(report == "final"))
                    self.assertFalse(slot.in_use)
                if report != "final":
                    self.assertNotIn(("stage", 1), events)
                self.assertIsNone(ep._engine)
                self.assertIn(("close", False), events)

            for overlap in (False, True):
                with self.subTest(failure=failure, report=report, overlap=overlap):
                    self.run_forward_session(scenario, backward=True, on_phase=fail, overlap_save=overlap)

    def test_deferred_training_failed_receive_unblocks_clear_and_skips_completion(self):
        for direction, caller, overlap in itertools.product(("forward", "backward"), (False, True), (False, True)):
            aborted = threading.Event()
            waiting_backward = False

            def wait_clear():
                if direction == "forward" or waiting_backward:
                    self.assertTrue(aborted.wait(5), "polling combine was not cancelled")

            def fail(name, epoch):
                if name == ("payload-ready" if direction == "forward" else "gradient-returns-done"):
                    raise RuntimeError("broken receive")

            def scenario(ep, forward, events):
                nonlocal waiting_backward
                buf = ep._torch.empty(2, 4) if caller else None
                if direction == "backward":
                    output, ctx = forward(0, out=buf)
                    waiting_backward = True
                with self.assertRaisesRegex(RuntimeError, f"{direction} 0.*broken receive"):
                    if direction == "forward":
                        forward(0, out=buf)
                    else:
                        ep.backward_pass(output, ctx, out=ep._allocate_gradients() if caller else None)
                if direction == "forward":
                    self.assertEqual(("save", 0) in events, overlap)
                    self.assertNotIn(("returned", 0), events)
                    self.assertNotIn(("saved-forward-done", 0), events)
                self.assertNotIn(("iteration-done", 0), events)
                self.assertLess(events.index(("abort-combines",)), events.index(("drain-reset",)))
                self.assertIsNone(ep._engine)

            with self.subTest(direction=direction, caller=caller, overlap=overlap):
                self.run_forward_session(scenario, backward=True, on_phase=fail, wait_clear=wait_clear,
                                         abort_event=aborted, caller_allocated_outputs=caller, overlap_save=overlap)

    def test_deferred_training_interrupted_capture_releases_the_coordinator(self):
        def interrupt(name, epoch):
            if name == "save":
                raise KeyboardInterrupt("stop capture")

        def scenario(ep, forward, events):
            with self.assertRaisesRegex(KeyboardInterrupt, "stop capture"):
                forward(0)
            self.assertIsNone(ep._engine)
            self.assertNotIn(("saved-forward-done", 0), events)
            self.assertLess(events.index(("inter-finish", 0)), events.index(("shutdown",)))
            self.assertIn(("close", False), events)

        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                self.run_forward_session(scenario, backward=True, on_phase=interrupt, overlap_save=overlap)

    def test_training_default_and_worker_checks_join_both_phases_inline(self):
        def scenario(ep, forward, events):
            output, ctx = forward(0)
            self.assertIsNone(ep._pending_completion)
            self.assertIn(("retire", 0), events)
            slot = ctx._saved.slot
            ep.backward_pass(output, ctx)
            self.assertIsNone(ep._pending_completion)
            self.assertFalse(slot.in_use)
            self.assertIn(("iteration-done", 0), events)
            ep.close()

        for defer, check in ((None, None), (False, None), (True, "check_inter_node_combine"),
                             (True, "check_return_token_results")):
            with self.subTest(defer=defer, check=check):
                self.run_forward_session(scenario, backward=True, defer=defer, worker_check=check)

    def test_forward_return_and_next_staging_with_iteration_done_held(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        for defer in (None, False, True):
            entered, release = threading.Event(), threading.Event()
            returned, joining = threading.Event(), threading.Event()
            foreground = []

            def hold(epoch):
                self.assertEqual(threading.current_thread() is foreground[0], not defer)
                if epoch == 0:
                    entered.set()
                    self.assertTrue(release.wait(5), "iteration_done never released")

            def scenario(ep, forward, events):
                foreground.append(threading.current_thread())
                output = forward(0)
                returned.set()
                if defer:
                    self.assertTrue(entered.wait(5))
                    self.assertNotIn(("retire", 0), events)
                    self.assertIn(("join-reset", 2), events)
                    pending = ep._pending_completion
                    wait = pending.result

                    def observe_join():
                        # No input or vote for forward 1 may precede this wait.
                        self.assertEqual(events.count(("stage", 1)), 0)
                        self.assertEqual(sum(e[0] == "call-vote" for e in events), 1)
                        self.assertTrue((ep._send == 1).all())
                        self.assertTrue((ep._metadata.r == torch.arange(8)).all())
                        self.assertTrue((ep._metadata.session.weights[0] == 2).all())
                        joining.set()
                        return wait()

                    with patch.object(pending, "result", observe_join):
                        forward(1)
                else:
                    self.assertIn(("retire", 0), events)
                    forward(1)
                forward(2)
                self.assertTrue((output == 1).all())
                self.assertIsNone(ep._engine)
                ep.close()

            with self.subTest(defer=defer), ThreadPoolExecutor(max_workers=1) as caller:
                job = caller.submit(self.run_forward_session, scenario, defer=defer, iteration_done=hold,
                                    trace_up_launch=True)
                try:
                    self.assertTrue(entered.wait(5))
                    if defer:
                        self.assertTrue(joining.wait(5))
                    self.assertEqual(returned.is_set(), bool(defer))
                finally:
                    release.set()
                events, report = job.result(timeout=5)
                for epoch, rows in enumerate((2, 0, 1)):
                    order = [("inter-enqueue", epoch), ("payload-ready", epoch), ("inter-finish", epoch),
                             ("iteration-done", epoch), ("retire", epoch),
                             ("stage", epoch + 1) if epoch < 2 else ("finish",)]
                    self.assertEqual(sorted(order, key=events.index), order)
                    self.assertEqual(events.count(("iteration-done", epoch)), 1)
                    self.assertEqual(events.count(("retire", epoch)), 1)
                    self.assertLess(events.index(("join-reset", rows)), events.index(("returned", epoch)))
                    if defer:
                        tail = events[events.index(("enqueue-reset", rows)):events.index(("retire", epoch))]
                        self.assertNotIn(("device-sync",), tail)
                self.assertLess(events.index(("destroy",)), events.index(("returned", 2)))
                self.assertEqual(report.count("tail_retire_us="), 3)

    def test_deferred_transport_failure_releases_the_foreground_clear(self):
        aborted = threading.Event()

        def wait_clear():
            self.assertTrue(aborted.wait(5), "completion must cancel polling before the clear can finish")

        def scenario(ep, forward, events):
            try:
                forward(0)
            except RuntimeError as error:
                self.assertRegex(str(error), "forward 0.*injected RDMA receive failure")
                self.assertIsNone(ep._engine)
                raise
            self.fail("cancelled combine returned an invalid result")

        events, _ = self.run_forward_session(scenario, fail_receive_epoch=0, abort_event=aborted,
                                             wait_clear=wait_clear)
        order = [("enqueue-reset", 2), ("abort-combines",), ("drain-reset",), ("shutdown",), ("close", False)]
        self.assertEqual(sorted(order, key=events.index), order)
        self.assertNotIn(("iteration-done", 0), events)
        self.assertNotIn(("retire", 0), events)

    def test_deferred_completion_progresses_while_idle_and_drains_at_close(self):
        closing = threading.Event()

        def hold(epoch):
            if epoch == 1:
                self.assertTrue(closing.wait(5))

        def scenario(ep, forward, events):
            forward(0)
            retired = threading.Event()
            ep._pending_completion.add_done_callback(lambda _: retired.set())
            self.assertTrue(retired.wait(5))
            self.assertIn(("retire", 0), events)
            forward(1)
            pending = ep._pending_completion
            wait = pending.result

            def join_at_close():
                self.assertFalse(pending.done())
                closing.set()
                return wait()

            with patch.object(pending, "result", join_at_close):
                ep.close()
            ep.close()
            close_vote = next(e for e in events if e[0] == "call-vote" and e[2] == 2)
            order = [("iteration-done", 1), ("retire", 1), close_vote, ("shutdown",), ("close", True)]
            self.assertEqual(sorted(order, key=events.index), order)
            self.assertNotIn(("install", 2), events)
            self.assertEqual(events.count(("destroy",)), 1)

        self.run_forward_session(scenario, iteration_done=hold)

    def test_deferred_clear_interruption_joins_readers_before_teardown(self):
        entered, release = threading.Event(), threading.Event()
        caller = threading.current_thread()

        def hold(epoch):
            entered.set()
            self.assertTrue(release.wait(5))

        def wait_clear():
            if threading.current_thread() is caller:
                self.assertTrue(entered.wait(5), "the completion job was not queued before reset_end")
                release.set()
                raise KeyboardInterrupt

        def scenario(ep, forward, events):
            with self.assertRaises(KeyboardInterrupt):
                forward(0)
            self.assertIsNone(ep._engine)
            self.assertNotIn(("returned", 0), events)
            order = [("iteration-done", 0), ("retire", 0), ("abort-combines",), ("drain-reset",),
                     ("shutdown",), ("close", False)]
            self.assertEqual(sorted(order, key=events.index), order)

        self.run_forward_session(scenario, wait_clear=wait_clear, iteration_done=hold)

    def test_late_failure_stops_the_next_operation_before_staging_or_agreement(self):
        for operation in ("forward", "backward", "close", "final"):
            release = threading.Event()
            failed = 2 if operation == "final" else 0

            def fail(epoch):
                if epoch == failed:
                    self.assertTrue(release.wait(5))
                    raise RuntimeError("late barrier failure")

            def scenario(ep, forward, events):
                forward(0)
                release.set()
                if operation == "final":
                    forward(1)
                with self.assertRaisesRegex(RuntimeError, f"forward {failed}.*late barrier failure"):
                    if operation == "close":
                        ep.close()
                    elif operation == "backward":
                        ep.backward_pass(None, None)
                    else:
                        forward(2 if operation == "final" else 1)
                ep.close()
                self.assertIsNone(ep._engine)
                self.assertNotIn(("stage", failed + 1), events)
                self.assertEqual(sum(e[0] == "call-vote" for e in events), failed + 1)
                self.assertNotIn(("retire", failed), events)
                self.assertEqual(events.count(("shutdown",)), 1)
                self.assertIn(("close", False), events)

            with self.subTest(operation=operation):
                self.run_forward_session(scenario, iteration_done=fail)

    def test_worker_checks_keep_synchronous_reader_barriers_with_deferral_requested(self):
        def scenario(ep, forward, events):
            forward(0)
            self.assertIsNone(ep._pending_completion)
            ep.close()

        for check in ("check_return_token_results", "check_intra_node_combine", "check_projections",
                      "check_inter_node_combine", "check_rdma_return_token_results"):
            with self.subTest(check=check):
                events, _ = self.run_forward_session(scenario, worker_check=check)
                order = [("iteration-done", 0), ("local-finish",), ("intra-node-done", 0)]
                if check == "check_projections":
                    order.append(("projections-checked-0",))
                if check in ("check_return_token_results", "check_intra_node_combine", "check_projections"):
                    order.append(("tail-reset", 2))
                order.extend([("retire", 0), ("returned", 0)])
                self.assertEqual(sorted(order, key=events.index), order)

    def test_reserved_first_route_uses_normal_exchange_and_return_maps(self):
        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        for thread, rows in (("coordinator", (2,)), ("submission", (2, 1)), ("submission", (0, 2))):
            with self.subTest(thread=thread, rows=rows), patch(
                    "down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=waves):
                events, report = self.run_worker(
                    compute=True, rows_per_epoch=rows, first_reserved=True, early=True, up_gemm_workspace_capacity_factor=2,
                    native_publication=True, metadata_before_staging=True, up_gemm_bind_thread=thread,
                    scatter_publication="threaded", native_returns=True, inter_combine=True,
                    down_factory=self.down_factory)
                self.assertLess(events.index(("reserve-first",)), events.index(("up-warmup",)))
                self.assertLess(events.index(("up-warmup",)), events.index(("install", 0)))
                self.assertLess(events.index(("startup-done",)), events.index(("exchange-submitted", 0)))
                self.assertLess(next(i for i, event in enumerate(events) if event[0] == "bind-publication"),
                                events.index(("exchange-submitted", 0)))
                for epoch, count in enumerate(rows):
                    self.assertEqual(events.count(("install", epoch)), 1)
                    self.assertEqual(events.count(("start-maps", epoch)), 1)
                    self.assertEqual(events.count(("arm-maps", epoch)), 1)
                    self.assertEqual(events.count(("native-request", epoch)), int(bool(count)))
                    self.assertEqual(events.count(("retire", epoch)), 1)
                    self.assertLess(events.index(("iteration-done", epoch)), events.index(("retire", epoch)))
                    if epoch + 1 < len(rows):
                        self.assertLess(events.index(("retire", epoch)), events.index(("exchange-submitted", epoch + 1)))
                self.assertEqual(report.count("early_up_launch=1"), sum(bool(count) for count in rows))
                self.assertEqual(report.count("phase=steady"), len(rows))
                self.assertEqual(report.count("reuse_barrier=peer_tcp"), len(rows))
                self.assertEqual(report.count("tail_retire_us="), len(rows))

    def test_prepared_retirement_follows_backward_and_the_optional_final_forward_replay(self):
        waves = SimpleNamespace(start=lambda epoch, counts: ("table", counts[0]), wait=lambda *args: None)
        for backward in (True, False):
            with self.subTest(backward=backward), patch(
                    "down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=waves):
                events, _ = self.run_worker(
                    compute=True, rows_per_epoch=(2, 1), first_reserved=True, early=True,
                    native_publication=True, metadata_before_staging=True, up_gemm_bind_thread="submission",
                    scatter_publication="threaded", native_returns=True, inter_combine=True,
                    down_output_reset="end-of-iteration", down_factory=self.down_factory,
                    backward=backward, ready_replay=not backward)
                for i, count in enumerate((2, 1)):
                    done = events.index(("iteration-done", i))
                    retired = events.index(("retire", i))
                    if backward:
                        self.assertLess(events.index(("gradient-returns-done", i)), done)
                    self.assertLess(events.index(("tail-reset", count), done), retired)
                if not backward:
                    self.assertLess(events.index(("ready-replay", 1, 1)), events.index(("retire", 1)))

    def test_reserved_first_launch_failure_retires_the_polling_kernel(self):
        events, _ = self.run_worker(compute=True, early=True, first_reserved=True, native_publication=True,
                                    metadata_before_staging=True, up_gemm_bind_thread="submission",
                                    rows_per_epoch=(1, 2), fail_up=True)
        self.assertLess(events.index(("native-request", 0)), events.index(("cancel", 0)))
        self.assertLess(events.index(("cancel", 0)), events.index(("join-stream",)))
        self.assertIn(("close", False), events)
        self.assertNotIn(("retire", 0), events)
        self.assertNotIn(("install", 1), events)

    def test_training_launch_failure_drains_before_abandoning_saved_h(self):
        def drive(engine, training, events):
            next(engine)
            engine.send(worker.ForwardCall("w1", "w2", object(), True))

        for thread in ("submission", "coordinator"):
            with self.subTest(thread=thread), patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported"):
                events, _ = self.run_worker(
                    compute=True, first_reserved=True, early=True, native_publication=True,
                    metadata_before_staging=True, up_gemm_bind_thread=thread, scatter_publication="threaded",
                    native_returns=True, inter_combine=True, weighted_routes=True, down_output_reset="end-of-iteration",
                    down_factory=self.down_factory, backward=True, training_driver=drive, fail_up=True)
                order = [("reserve-H", 0), ("up",), ("cancel", 0), ("join-stream",), ("discard-forward",)]
                self.assertEqual(sorted(order, key=events.index), order)
                self.assertNotIn(("save", 0), events)

    def test_communication_only_prepares_every_epoch(self):
        events, result = self.run_worker()
        self.assertEqual(events, [("init",), ("buffers",), ("provider",),
                                  ("install", 0), ("prepare", 0), ("payload", 0),
                                  ("install", 1), ("prepare", 1), ("payload", 1), ("finish",),
                                  ("shutdown",), ("close", True), ("destroy",)])
        self.assertIn("phase=steady generation_us=1.000 exchange_staging_us=2.000 install_us=3.000", result)
        self.assertIn("retire_us=0.100", result)
        self.assertEqual(result.count("reuse_barrier=gloo"), 1)
        self.assertEqual(result.count("reuse_barrier=peer_tcp"), 1)
        self.assertEqual(result.count("metadata_launch_barrier_us=25.000"), 2)
        self.assertEqual(result.count("release_barrier_us=0.000"), 2)
        self.assertIn("source_route=receiver source_route_storage=borrowed", result)
        self.assertIn("a_idx_storage=exchange_device", result)
        self.assertEqual(result.count("view_collection_us=0.375 route_view_mode=batched"), 2)
        self.assertNotIn("r_ready_to_up_submit_us", result)

    def test_peer_reuse_opt_out_reaches_both_worker_modes(self):
        for compute in (False, True):
            with self.subTest(compute=compute):
                _, result = self.run_worker(compute=compute, benchmark_peer_reuse=False)
                self.assertEqual(result.count("reuse_barrier=gloo"), 2)

    def test_up_uses_current_route_and_timing_is_only_for_actual_launches(self):
        events, result = self.run_worker(compute=True)
        for epoch in (0, 1):
            install = events.index(("install", epoch))
            bind = events.index(("bind", 1 - epoch))
            prepare = events.index(("prepare", epoch))
            self.assertLess(install, bind)
            self.assertLess(bind, prepare)
            self.assertLess(prepare, events.index(("payload", epoch)))
        self.assertLess(events.index(("prepare", 0)), events.index(("up",)))
        self.assertEqual(events[-3:], [("shutdown",), ("close", True), ("destroy",)])
        records = [line for line in result.splitlines() if line.strip().startswith("benchmark_metadata ")]
        self.assertIn("r_ready_to_up_submit_us=", records[0])
        self.assertNotIn("r_ready_to_up_submit_us=", records[1])
        self.assertNotIn("up_launch_timing", result)
        self.assertFalse(any(e[0] == "range-start" for e in events))

    def test_trace_up_launch_measures_cache_and_submission_per_epoch(self):
        rows = (2, 3, 0, 2)
        schedule = Mock()
        schedule.start.side_effect = lambda epoch, counts: ("table", counts[0])
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=schedule):
            events, output = self.run_worker(compute=True, early=True, native_publication=True,
                                             scatter_publication="threaded", native_returns=True,
                                             rows_per_epoch=rows, down_factory=self.down_factory,
                                             trace_up_launch=True)
        records = [dict(field.split("=") for field in line.split()[1:])
                   for line in output.splitlines() if line.strip().startswith("up_launch_timing ")]
        self.assertEqual([r["plan_cache"] for r in records], ["miss", "miss", "empty", "hit"])
        self.assertEqual(events.count(("enable-handoff-trace",)), 1)
        self.assertLess(events.index(("enable-handoff-trace",)), events.index(("install", 0)))
        for epoch, record in enumerate(records):
            self.assertEqual((record["node"], record["gpu"], record["iteration"],
                              record["source_index_rows"], record["table_rows"]),
                             ("0", "0", str(epoch), "1", str(rows[epoch])))
            self.assertEqual("bind_routing_us" in record, epoch != 0)
            self.assertEqual("bind_to_up_call_us" in record, bool(epoch and rows[epoch]))
            if "bind_to_up_call_us" in record:
                self.assertGreaterEqual(float(record["bind_to_up_call_us"]), 0)
            self.assertGreaterEqual(float(record["coordinator_submit_us"]), 0)
            if not rows[epoch]:
                self.assertNotIn("plan_build_us", record)
                continue
            phases = [float(record[name + "_us"]) for name in ("pre_key", "plan_lookup", "plan_build", "after_plan")]
            self.assertTrue(all(span >= 0 for span in phases))
            self.assertAlmostEqual(sum(phases), float(record["up_call_us"]), delta=0.003)
        self.assertEqual(records[-1]["plan_build_us"], "0.000")
        for name, count in (("bind_routing", 3), ("coordinator_submit", 4), ("up_call", 4)):
            self.assertEqual(events.count(("range-start", f"meon/up/{name}")), count)
            self.assertEqual(events.count(("range-end", f"meon/up/{name}")), count)
        for epoch in (1, 2, 3):
            start = events.index(("exchange-submitted", epoch))
            queued = events.index(("range-end", "meon/up/coordinator_submit"), start)
            self.assertLess(queued, events.index(("exchange-wait", epoch)))
            installed = events.index(("install", epoch))
            self.assertLess(queued, installed)
            bound = events.index(("bind", rows[epoch]), installed)
            if rows[epoch]:
                launch = events.index(("up",), bound)
                self.assertNotIn(("exit-stream", True, 42), events[bound:launch])
                self.assertLess(bound, events.index(("enter-stream", False, 17), installed))
            self.assertEqual(events.count(("prepare", epoch)), 1)
            self.assertEqual(events.count(("payload", epoch)), 1)
        self.assertEqual(output.count("bound_to_handoff_us="), 2)

    def down_factory(self, events, *, wait_clear=None):
        prepared_options = SimpleNamespace(external_scatter_addresses=True)

        def create(torch, up, counts, options, *, defer_wave_schedule=False, external_wave_schedule=None,
                   previous=None, kernel_options=None, registered_scatter=None, reuse_identity_indices=False, **kwargs):
            self.assertIs(kernel_options, prepared_options if previous is not None else None)
            if reuse_identity_indices:
                self.assertIsNone(previous)
                events.append(("reserve-down-indices",))
            rows, = counts
            events.append(("construct", rows))
            def configure_scatter(*args, already_registered=False):
                if already_registered:
                    self.assertEqual(registered_scatter, ("registered", rows))
                else:
                    self.assertIsNone(registered_scatter)
                    events.append(("scatter", rows))
            clock = Mock()
            clock.elapsed_time.return_value = 1.0
            reset_end = Mock()
            reset_end.synchronize.side_effect = lambda: events.append(("join-reset", rows))
            if wait_clear and previous is not None:
                reset_end.synchronize.side_effect = wait_clear
            reset_event = "tail-reset" if options.down_output_reset == "end-of-iteration" else "snapshot-down-rows"
            down = SimpleNamespace(
                routes=rows, cpu_scatter=bool(rows), cpu_scatter_publication="threaded", combine=True, combine_rows=4,
                route_weights=None, kernel_options=prepared_options,
                output_reset_policy=options.down_output_reset, intra_node_combine=None, flops=2 * rows,
                reset_start=clock, reset_end=reset_end, mapping_start=clock, gemm_start=clock, end=clock,
                warmup=lambda: None, release_warmup_weights=lambda: events.append(("release-warmup",)),
                finish_iteration=lambda: events.append((reset_event, rows)),
                configure_cpu_scatter=configure_scatter,
                wait_cpu_scatter_ready=lambda epoch: events.append(("wait-scatter", epoch)),
            )
            if not defer_wave_schedule:
                events.append(("schedule", rows))

            def launch(wait_for_metadata, wait_for_wave_schedule, before_combine):
                if wait_for_metadata:
                    wait_for_metadata()
                if defer_wave_schedule and rows and external_wave_schedule is None:
                    events.append(("schedule", rows))
                if wait_for_wave_schedule:
                    self.assertEqual(external_wave_schedule, ("table", rows))
                    wait_for_wave_schedule()
                events.append(("down", rows))
                if before_combine is not None:
                    before_combine()
                    events.append(("combine", rows))

            down.launch = launch
            def enqueue_reset(stream, producer_done, combine_done):
                self.assertEqual(stream.cuda_stream, 43)
                self.assertIs(producer_done, getattr(down, "dx_done", down.end))
                self.assertIs(combine_done, down.intra_node_combine.inter_node_combine.end)
                events.append(("enqueue-reset", rows))
            down.enqueue_reset_after_combine = enqueue_reset
            return down
        return create

    def test_steady_down_schedule_orders_construction_publication_and_consumption(self):
        rows_per_epoch = (1, 3, 0, 2)
        for native, native_returns, early, concurrent in (
                (False, False, False, False), (True, False, False, False), (True, True, False, False),
                (True, True, True, False), (True, True, True, True)):
            with self.subTest(native=native, native_returns=native_returns, early=early, concurrent=concurrent):
                def factory(events):
                    def submit(epoch, counts):
                        events.append(("schedule", counts[0]))
                        return ("table", counts[0])

                    fake.start = submit
                    fake.wait = lambda epoch, stream: events.append(("wait-schedule", epoch, stream.cuda_stream))
                    return self.down_factory(events)

                fake = SimpleNamespace()
                with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported",
                           return_value=fake if native else None) as reserve:
                    events, output = self.run_worker(compute=True, scatter_publication="threaded",
                                                rows_per_epoch=rows_per_epoch, down_factory=factory,
                                                native_returns=native_returns, early=early,
                                                concurrent_publication=concurrent, weighted_routes=concurrent)
                self.assertEqual(output.count("concurrent_local_publication=1"), 2 if concurrent else 0)
                self.assertEqual(events.count(("reserve-down-indices",)), 1)
                self.assertLess(events.index(("reserve-down-indices",)), events.index(("up",)))
                records = [dict(field.split("=") for field in line.split()[1:])
                           for line in output.splitlines() if line.strip().startswith("local_publication_timing ")]
                self.assertEqual([int(record["iteration"]) for record in records], [1, 3] if concurrent else [])
                for record in records:
                    phases = [float(record[name + "_us"]) for name in (
                        "handoff", "setup_context", "expert_counts", "scatter_register")]
                    self.assertGreaterEqual(float(record["down_wave_start_us"]), 0)
                    self.assertGreaterEqual(float(record["down_runner_us"]), 0)
                    self.assertTrue(all(value >= 0 for value in phases))
                    # The individually rounded intervals cover submission through scatter registration.
                    self.assertLessEqual(sum(phases), float(record["submit_to_request_us"]) + 0.004)
                    self.assertGreaterEqual(float(record["request_call_us"]), 0)
                    self.assertGreaterEqual(float(record["r_ready_to_submit_us"]), 0)
                reserve.assert_called_once()
                for epoch, rows in enumerate(rows_per_epoch):
                    start = events.index(("install", epoch))
                    if epoch + 1 < len(rows_per_epoch):
                        snapshot = events.index(("snapshot-down-rows", rows))
                        self.assertLess(events.index(("down", rows)), snapshot)
                        if native_returns:
                            self.assertLess(events.index(("intra-node-done", epoch)), snapshot)
                        self.assertLess(snapshot, events.index(("install", epoch + 1)))
                    if native_returns and epoch:
                        map_start = events.index(("start-maps", epoch))
                        down = events.index(("down", rows))
                        map_wait = events.index(("arm-maps", epoch))
                        self.assertLess(start, map_start)
                        self.assertLess(map_start, events.index(("prepare", epoch)))
                        self.assertLess(down, map_wait)
                        self.assertLess(map_wait, events.index(("combine", rows)))
                        self.assertNotIn(("arm", epoch), events)
                    elif native_returns:
                        self.assertNotIn(("start-maps", epoch), events)
                        self.assertIn(("arm", epoch), events)
                    if not rows:
                        self.assertNotIn(("schedule", 0), events)
                        self.assertNotIn(("wait-schedule", epoch, 42), events)
                        continue
                    up = events.index(("up",), start)
                    schedule = events.index(("schedule", rows))
                    prepared = events.index(("prepare", epoch))
                    self.assertLess(events.index(("scatter", rows)), prepared)
                    if early and epoch:
                        reset = events.index(("early-reset", epoch, 42))
                        self.assertLess(reset, up)
                        self.assertLess(up, map_start)
                        if concurrent:
                            requested = events.index(("request-local", epoch))
                            self.assertLess(events.index(("scatter", rows)), requested)
                            self.assertLess(requested, schedule)
                            self.assertLess(schedule, events.index(("construct", rows)))
                            self.assertEqual(events.count(("scatter", rows)), 1)
                            self.assertLess(requested, map_start)
                        else:
                            self.assertLess(up, events.index(("scatter", rows)))
                        self.assertLess(up, prepared)
                        self.assertNotIn(("device-sync",), events[up:prepared])
                    else:
                        self.assertLess(prepared, up)
                    wait = events.index(("wait-scatter", epoch))
                    self.assertEqual(events.count(("wait-scatter", epoch)), 1)
                    self.assertLess(up, wait)
                    consumed = events.index(("down", rows))
                    if native and epoch:
                        self.assertLess(start, schedule)
                        if early and not concurrent:
                            self.assertLess(up, schedule)
                        elif not early:
                            self.assertLess(schedule, events.index(("bind", rows)))
                        if not concurrent:
                            self.assertLess(schedule, events.index(("scatter", rows)))
                        join = events.index(("wait-schedule", epoch, 42))
                        self.assertLess(wait, join)
                        self.assertLess(join, consumed)
                    elif epoch:
                        self.assertLess(wait, schedule)
                    else:
                        self.assertLess(schedule, up)
                    self.assertLess(schedule, consumed)

    def test_inter_combine_and_required_reader_barriers_precede_tail_reset(self):
        rows = (1, 0, 2)
        for need_counts in (False, True):
            with self.subTest(need_counts=need_counts), patch(
                    "down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
                events, output = self.run_worker(compute=True, scatter_publication="threaded",
                                                 native_returns=True, inter_combine=True, need_counts=need_counts,
                                                 rows_per_epoch=rows, down_factory=self.down_factory,
                                                 down_output_reset="end-of-iteration")
                self.assertEqual(output.count("return_done_us="), 3 if need_counts else 0)
                self.assertEqual(output.count("combine_done_us="), 3 if need_counts else 0)
                for epoch, count in enumerate(rows):
                    self.assertNotIn(("payload", epoch), events)
                    inter = events.index(("inter-run",), events.index(("payload-ready", epoch)))
                    done = events.index(("iteration-done", epoch))
                    self.assertLess(events.index(("inter-gpu-finished",), inter), done)
                    finish = events.index(("local-finish",), done)
                    reset = events.index(("tail-reset", count))
                    self.assertLess(finish, reset)
                    if epoch + 1 < len(rows):
                        self.assertLess(reset, events.index(("install", epoch + 1)))
                    if need_counts:
                        self.assertLess(done, events.index(("return-counts", epoch)))
                        self.assertLess(events.index(("return-counts", epoch)), finish)
                        barrier = events.index(("intra-node-done", epoch))
                        self.assertLess(finish, barrier)
                        self.assertLess(barrier, reset)
                    else:
                        self.assertNotIn(("return-counts", epoch), events)
                        self.assertNotIn(("intra-node-done", epoch), events)

    def test_backward_runs_after_reset_before_route_retirement_including_empty_epochs(self):
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
            events, output = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                             inter_combine=True, rows_per_epoch=(2, 0, 1), down_factory=self.down_factory,
                                             down_output_reset="end-of-iteration", backward=True)
        for epoch, rows in enumerate((2, 0, 1)):
            begin = events.index(("install", epoch))
            ordered = [("payload-ready", epoch), ("inter-gpu-finished",), ("forward-done", epoch),
                       ("tail-reset", rows), ("gradient-ready", epoch), ("backward-start", epoch),
                       ("gradient-dispatch", epoch), ("gradient-returns-start", epoch),
                       ("gradient-returns-done", epoch), ("iteration-done", epoch), ("tail-reset", rows)]
            for event in ordered:
                begin = events.index(event, begin) + 1
            if epoch < 2:
                self.assertGreaterEqual(events.index(("install", epoch + 1)), begin)
        self.assertEqual(output.count("Backward dispatch + Down-proj act grad"), 3)
        self.assertEqual(output.count("down_weight_ms=2.000 up_weight_ms=3.000"), 3)
        self.assertEqual(output.count("gemm_ms=4.000 gemm_through_combine_ms=5.000"), 3)

    def test_failed_iteration_done_prevents_reset_and_next_iteration(self):
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
            events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                        inter_combine=True, rows_per_epoch=(1, 0, 2), down_factory=self.down_factory,
                                        down_output_reset="end-of-iteration", fail_done_epoch=1)
        self.assertIn(("iteration-done", 1), events)
        self.assertEqual([event for event in events if event[0] == "tail-reset"], [("tail-reset", 1)])
        self.assertNotIn(("install", 2), events)
        self.assertIn(("close", False), events)

    def test_return_tail_handoff_marks_precede_combine_for_each_forward(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch(
                    "down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
                events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                            inter_combine=True, rows_per_epoch=(2, 0, 1), down_factory=self.down_factory,
                                            trace_return_tail=enabled)
            for epoch in range(3):
                start = events.index(("iteration-done", epoch - 1)) + 1 if epoch else 0
                end = events.index(("iteration-done", epoch))
                step = events[start:end]
                marks = [e[1] for e in step if e[0] == "mark"]
                if enabled:
                    def at(label):
                        return step.index(("mark", "meon/return_tail/" + label))
                    self.assertEqual(len(marks), 3)
                    self.assertLess(step.index(("payload-ready", epoch)), at("coordinator_returned"))
                    self.assertLess(max(at("coordinator_returned"), at("python_wait")), at("python_resumed"))
                    self.assertLess(at("python_resumed"), step.index(("inter-run",)))
                else:
                    self.assertFalse(marks)

    def test_streamed_combine_joins_receive_and_gpu_before_retirement(self):
        for failure in (None, 1):
            with self.subTest(failure=failure), patch(
                    "down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
                events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                            inter_combine=True, rows_per_epoch=(2, 0, 1), down_factory=self.down_factory,
                                            combine_per_group=True, prebind_combine_output=True, fail_receive_epoch=failure)
            for epoch in range(3 if failure is None else failure):
                order = [("prepare-output", epoch, None), ("inter-enqueue", epoch), ("payload-ready", epoch),
                         ("inter-finish", epoch), ("iteration-done", epoch)]
                self.assertEqual(sorted(order, key=events.index), order)
            if failure is not None:
                self.assertLess(events.index(("inter-enqueue", failure)), events.index(("abort-combines",)))
                self.assertLess(events.index(("abort-combines",)), events.index(("close", False)))
                self.assertNotIn(("iteration-done", failure), events)
                self.assertNotIn(("inter-finish", failure), events)
            self.assertNotIn(("inter-run",), events)

    def test_streamed_reset_brackets_transport_and_completion_for_each_writer(self):
        rows = (2, 0, 1)
        for check in (None, "check_rdma_return_token_results", "check_inter_node_combine",
                      "check_return_token_results", "check_intra_node_combine", "check_projections"):
            with self.subTest(check=check), patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported",
                                                  return_value=None):
                events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                            inter_combine=True, rows_per_epoch=rows, down_factory=self.down_factory,
                                            combine_per_group=True, down_output_reset="end-of-iteration",
                                            trace_return_tail=True, worker_check=check)
                for epoch, count in enumerate(rows):
                    begin = events.index(("down", count))
                    end = events.index(("install", epoch + 1)) if epoch + 1 < len(rows) else events.index(("finish",))
                    step = events[begin:end]
                    order = [("inter-enqueue", epoch)]
                    checked_compact = check in ("check_return_token_results", "check_intra_node_combine",
                                                "check_projections")
                    if not checked_compact:
                        order.append(("enqueue-reset", count))
                    order += [("mark", "meon/return_tail/python_wait"), ("mark", "meon/return_tail/python_resumed"),
                              ("inter-finish", epoch), ("iteration-done", epoch)]
                    if checked_compact:
                        order.append(("intra-node-done", epoch))
                        if check == "check_projections":
                            order += [("check-projections", epoch), (f"projections-checked-{epoch}",)]
                        order.append(("tail-reset", count))
                    else:
                        order.append(("join-reset", count))
                    self.assertEqual(sorted(order, key=step.index), order)
                    self.assertEqual(step.count(("enqueue-reset", count)), int(not checked_compact))
                    self.assertEqual(step.count(("tail-reset", count)), int(checked_compact))
                    self.assertEqual(step.count(("iteration-done", epoch)), 1)
                    if check is None:
                        self.assertNotIn(("intra-node-done", epoch), step)

    def test_failure_after_reset_submission_drains_the_stream_before_shutdown(self):
        for failure in ({"fail_receive_epoch": 1}, {"fail_done_epoch": 1}):
            with self.subTest(failure=failure), patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported",
                                                      return_value=None):
                events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                            inter_combine=True, rows_per_epoch=(2, 1, 0), down_factory=self.down_factory,
                                            combine_per_group=True, down_output_reset="end-of-iteration", **failure)
                order = [("enqueue-reset", 1), ("abort-combines",), ("drain-reset",), ("shutdown",), ("close", False)]
                self.assertEqual(sorted(order, key=events.index), order)
                self.assertNotIn(("join-reset", 1), events)
                self.assertNotIn(("install", 2), events)

    def test_inter_combine_failure_keeps_iteration_open_until_shutdown(self):
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
            events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                        inter_combine=True, rows_per_epoch=(1, 0, 2), down_factory=self.down_factory,
                                        fail_inter_epoch=1)
        self.assertIn(("iteration-done", 0), events)
        self.assertIn(("payload-ready", 1), events)
        self.assertNotIn(("iteration-done", 1), events)
        self.assertNotIn(("intra-node-done", 1), events)
        self.assertNotIn(("prepare", 2), events)
        self.assertIn(("close", False), events)

    def test_output_preparation_failure_joins_the_payload_before_cleanup(self):
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=None):
            events, _ = self.run_worker(compute=True, scatter_publication="threaded", native_returns=True,
                                        inter_combine=True, rows_per_epoch=(1, 0, 2), down_factory=self.down_factory,
                                        trace_return_tail=True, prebind_combine_output=True, fail_prebind_epoch=1)
        step = events[events.index(("iteration-done", 0)) + 1:]
        waited = step.index(("mark", "meon/return_tail/python_wait"))
        resumed = step.index(("mark", "meon/return_tail/python_resumed"))
        self.assertLess(step.index(("prepare-output", 1, None)), waited)
        self.assertLess(max(waited, step.index(("payload-ready", 1))), resumed)
        self.assertLess(resumed, step.index(("close", False)))
        self.assertNotIn(("inter-run",), step)
        self.assertNotIn(("iteration-done", 1), step)
        self.assertNotIn(("prepare", 2), step)

    def test_inter_combine_requires_split_api_before_initialization(self):
        events, _ = self.run_worker(compute=True, native_returns=True, inter_combine=True, split_api=False)
        self.assertNotIn(("init",), events)

    def test_native_install_publication_grows_once_and_reuses_the_slab(self):
        schedule = Mock()
        schedule.start.side_effect = lambda epoch, counts: ("table", counts[0])
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=schedule):
            events, output = self.run_worker(compute=True, early=True, native_publication=True,
                                             scatter_publication="threaded", native_returns=True,
                                             rows_per_epoch=(1, 3, 0, 2), down_factory=self.down_factory)
        self.assertEqual([e for e in events if e[0] == "bind-publication"],
                         [("bind-publication", 16), ("bind-publication", 48)])
        self.assertEqual(output.count("native_local_publication=1"), 2)
        self.assertEqual(output.count("native_local_publication_growth=1"), 1)
        for epoch in range(4):
            self.assertIn(f"local_completion node=0 gpu=0 iteration={epoch} "
                          f"combine_done_us={2 * (epoch + 1):.3f}", output)
        self.assertNotIn("return_done_us=", output)
        self.assertNotIn("submit_to_request_us=", output)
        self.assertEqual(output.count("scatter_views_us="), 2)
        self.assertEqual([e for e in events if e[0] == "scatter"], [("scatter", 1)])
        self.assertFalse(any(e[0] == "early-reset" for e in events))
        # An empty destination still arms its staging receiver during native preparation.
        self.assertNotIn(("native-request", 2), events)
        self.assertLess(events.index(("install", 2)), events.index(("prepare", 2)))
        self.assertLess(events.index(("prepare", 2)), events.index(("payload", 2)))
        for epoch, rows in ((1, 3), (3, 2)):
            request = events.index(("native-request", epoch))
            self.assertLess(request, events.index(("prepare", epoch)))
            self.assertLess(request, events.index(("up",), events.index(("install", epoch))))
            self.assertLess(request, events.index(("views", rows)))
            self.assertLess(request, events.index(("start-maps", epoch)))
            self.assertLess(events.index(("wait-scatter", epoch)), events.index(("down", rows)))

    def test_prequeued_inactive_route_uses_ordinary_preparation_once(self):
        events, output = self.run_worker(compute=True, early=True, native_publication=True,
                                         rows_per_epoch=(1, 2, 3), inactive_epoch=1)
        bound = events.index(("bind", 2))
        self.assertLess(bound, events.index(("prepare", 1)))
        self.assertLess(events.index(("prepare", 1)), events.index(("up",), bound))
        self.assertEqual(events.count(("prepare", 1)), 1)
        self.assertEqual(events.count(("payload", 1)), 1)
        self.assertNotIn(("native-request", 1), events)
        self.assertIn(("native-request", 2), events)
        self.assertEqual(output.count("bound_to_handoff_us="), 1)

    def test_exchange_and_bind_failures_abandon_the_queued_job(self):
        for failure in (dict(fail_epoch=1), dict(fail_bind=True)):
            with self.subTest(failure=failure):
                start, prepared = worker.Future(), worker.Future()
                wait = start.result
                with patch.object(worker, "Future", side_effect=(start, prepared)), \
                        patch.object(start, "result", side_effect=lambda: wait(timeout=3)):
                    events, _ = self.run_worker(compute=True, early=True, native_publication=True,
                                                rows_per_epoch=(1, 2), **failure)
                self.assertTrue(start.cancelled())
                self.assertIn(("exchange-wait", 1), events)
                self.assertNotIn(("enter-stream", False, 17), events)
                self.assertNotIn(("prepare", 1), events)
                self.assertNotIn(("payload", 1), events)
                if "fail_bind" in failure:
                    self.assertLess(events.index(("native-request", 1)), events.index(("cancel", 1)))
                    self.assertLess(events.index(("cancel", 1)), events.index(("join-stream",)))
                else:
                    self.assertNotIn(("cancel", 1), events)
                self.assertIn(("close", False), events)

    def test_native_forwarding_opt_out_keeps_the_split_compute_path(self):
        events, _ = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                    benchmark_native_forwarding=False, rows_per_epoch=(1, 2))
        self.assertNotIn(("enable-native-forwarding",), events)
        self.assertIn(("release", 1), events)

    def test_split_staging_release_and_bind_order_on_both_threads(self):
        for thread in ("coordinator", "submission"):
            with self.subTest(thread=thread):
                events, output = self.run_worker(compute=True, early=True, native_publication=True,
                                                 metadata_before_staging=True, rows_per_epoch=(1, 3, 0, 2, 4),
                                                 inactive_epoch=3, trace_up_launch=True, up_gemm_bind_thread=thread)
                self.assertEqual(output.count(f"metadata_before_staging=1 exchange_metadata_us=1.000 "
                                              f"up_gemm_bind_thread={thread}"), 4)
                self.assertEqual(output.count("metadata_before_staging=0"), 1)
                self.assertEqual(events.count(("enable-native-forwarding",)), 1)
                self.assertLess(events.index(("install", 0)), events.index(("enable-native-forwarding",)))
                self.assertLess(events.index(("enable-native-forwarding",)), events.index(("install", 1)))
                self.assertEqual(events.count(("enter-stream", False, 42)), 4 if thread == "coordinator" else 0)
                self.assertEqual(output.count("publication_state_us="), 3)  # Nonempty native routes.
                self.assertEqual(output.count("compute_stream_entry_us="), 4 if thread == "submission" else 2)
                self.assertEqual(output.count("format_metadata_stats_us="), 4)  # All refreshed split routes.
                for epoch, rows in enumerate((3, 0, 2, 4), 1):
                    bind, staged, release, bound = (events.index(event) for event in (
                        ("bind", rows), ("staged", epoch), ("release", epoch), ("bound", epoch)))
                    self.assertEqual(events.count(("bind", rows)), 1)
                    self.assertLess(staged, release)
                    if thread == "coordinator":
                        self.assertLess(bind, staged)
                    else:
                        self.assertLess(release, bind)
                        exchanged = events.index(("exchange-submitted", epoch))
                        self.assertEqual(events[exchanged:bound].count(("enter-stream", True, 42)), 1)
                        self.assertNotIn(("exit-stream", True, 42), events[exchanged:bound])
                    self.assertLess(release, bound)
                    if epoch in (1, 4):
                        request = events.index(("native-request", epoch))
                        self.assertLess(staged, request)
                        self.assertLess(request, bound)
                    else:
                        self.assertNotIn(("native-request", epoch), events)
                        self.assertLess(bound, events.index(("prepare", epoch)))
                    if rows:
                        self.assertLess(bound, events.index(("up",), events.index(("install", epoch))))
                    submitted = events.index(("range-end", "meon/up/up_call"), release)
                    formatted = events.index(("read-stats", epoch))
                    self.assertEqual(events.count(("read-stats", epoch)), 1)
                    self.assertLess(submitted, formatted)
                    if epoch in (1, 4):
                        self.assertLess(formatted, events.index(("up_end", epoch, 42)))
                    else:
                        self.assertLess(events.index(("up_end", epoch, 42)), formatted)
                        self.assertLess(events.index(("payload", epoch)), formatted)
                        if thread == "submission":
                            self.assertLess(events.index(("exit-stream", True, 42), bound),
                                            events.index(("prepare", epoch)))

    def test_trace_separates_publication_query_stream_entry_and_stats(self):
        events, _ = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                    rows_per_epoch=(1, 2), trace_up_launch=True, up_gemm_bind_thread="submission")
        expected = [
            ("exchange-submitted", 1), ("range-end", "meon/up/coordinator_submit"),
            ("range-start", "meon/up/compute_stream_entry"), ("enter-stream", True, 42),
            ("range-end", "meon/up/compute_stream_entry"), ("exchange-wait", 1), ("install", 1), ("release", 1),
            ("range-start", "meon/up/publication_state"), ("query-state", 1), ("range-end", "meon/up/publication_state"),
            ("bind", 2),
            ("range-end", "meon/up/up_call"), ("range-start", "meon/up/format_metadata_stats"),
            ("read-stats", 1), ("range-end", "meon/up/format_metadata_stats"), ("exit-stream", True, 42),
        ]
        cursor = 0
        for event in expected:
            cursor = events.index(event, cursor) + 1
        warm = events[events.index(("exchange-submitted", 1)):cursor]
        self.assertEqual(warm.count(("enter-stream", True, 42)), 1)
        self.assertEqual(warm.count(("exit-stream", True, 42)), 1)

    def test_exchange_stream_entry_failure_retires_queued_coordinator(self):
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                events, _ = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                            rows_per_epoch=(1, 2, 3), up_gemm_bind_thread="submission",
                                            fail_stream_entry=True, trace_up_launch=tracing)
                failed = events.index(("stream-entry-failed", 1))
                self.assertLess(events.index(("exchange-submitted", 1)), failed)
                if tracing:
                    self.assertLess(events.index(("range-end", "meon/up/coordinator_submit"),
                                                 events.index(("exchange-submitted", 1))), failed)
                    self.assertLess(failed, events.index(("range-end", "meon/up/compute_stream_entry"), failed))
                self.assertNotIn(("exchange-wait", 1), events)
                self.assertNotIn(("prepare", 1), events)
                self.assertNotIn(("payload", 1), events)
                self.assertNotIn(("install", 2), events)
                self.assertLess(failed, events.index(("join-stream",)))
                self.assertIn(("close", False), events)

    def test_deferred_formatting_counts_toward_pipeline_but_ends_after_up_timestamp(self):
        from up_launch_timing import UpLaunchTiming
        timed = UpLaunchTiming.timed
        now = 0

        def charge_formatting(trace, name, call):
            if name == "format_metadata_stats":
                def format_stats():
                    nonlocal now
                    now += 5_000_000
                    return call()
                return timed(trace, name, format_stats)
            return timed(trace, name, call)

        with patch.object(UpLaunchTiming, "timed", charge_formatting), \
                patch.object(time, "perf_counter_ns", side_effect=lambda: now):
            _, output = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                        rows_per_epoch=(1, 2), trace_up_launch=True, up_gemm_bind_thread="submission")
        record = next(line for line in output.splitlines() if "benchmark_metadata node=0 gpu=0 iteration=1 " in line)
        self.assertIn("r_ready_to_up_submit_us=0.000 ", record)
        self.assertIn("pipeline iteration 1: elapsed_ms=5.0000", output)

    def test_post_launch_stats_failure_drains_the_current_generation(self):
        events, _ = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                    rows_per_epoch=(1, 2, 3), up_gemm_bind_thread="submission", fail_stats=True)
        launched = events.index(("up",), events.index(("native-request", 1)))
        self.assertLess(launched, events.index(("read-stats", 1)))
        self.assertLess(events.index(("read-stats", 1)), events.index(("cancel", 1)))
        self.assertLess(events.index(("cancel", 1)), events.index(("join-stream",)))
        self.assertNotIn(("install", 2), events)
        self.assertIn(("close", False), events)
        self.assertFalse(any(e[0] == "range-start" for e in events))

    def test_fallback_payload_completes_before_a_stats_failure(self):
        for rows in (0, 2):
            with self.subTest(rows=rows):
                events, _ = self.run_worker(compute=True, early=True, native_publication=True, metadata_before_staging=True,
                                            rows_per_epoch=(1, rows, 3), inactive_epoch=1,
                                            up_gemm_bind_thread="submission", fail_stats=True)
                formatted = events.index(("read-stats", 1))
                self.assertLess(events.index(("payload", 1)), formatted)
                self.assertLess(events.index(("up_end", 1, 42)), formatted)
                self.assertNotIn(("install", 2), events)
                self.assertIn(("close", False), events)

    def test_submission_binding_grows_scatter_before_early_launch(self):
        schedule = Mock()
        schedule.start.side_effect = lambda epoch, counts: ("table", counts[0])
        with patch("down_wave_schedule.DownWaveSchedule.reserve_if_supported", return_value=schedule):
            events, output = self.run_worker(compute=True, early=True, native_publication=True, native_returns=True,
                                             metadata_before_staging=True, scatter_publication="threaded",
                                             rows_per_epoch=(1, 3, 2), down_factory=self.down_factory,
                                             up_gemm_bind_thread="submission", trace_up_launch=True)
        self.assertEqual([e for e in events if e[0] == "bind-publication"],
                         [("bind-publication", 16), ("bind-publication", 48)])
        self.assertEqual(output.count("native_local_publication_growth=1"), 1)
        self.assertEqual(events.count(("query-state", 1)), 2)
        self.assertEqual(output.count("publication_state_us="), 2)  # One initial query per refreshed epoch.
        self.assertLess(events.index(("bound", 1)), events.index(("bind-publication", 48)))
        self.assertLess(events.index(("bind-publication", 48)), events.index(("native-request", 1)))
        self.assertLess(events.index(("native-request", 1)), events.index(("up",), events.index(("bind", 3))))
        self.assertLess(events.index(("native-request", 2)), events.index(("bind", 2)))

    def test_split_wait_failure_cancels_queued_jobs_and_joins_binding(self):
        failures = (dict(fail_epoch=1), dict(fail_staging=True), dict(fail_bind=True))
        for thread, failure in itertools.product(("coordinator", "submission"), failures):
            with self.subTest(thread=thread, failure=failure):
                events, _ = self.run_worker(compute=True, early=True, native_publication=True,
                                            metadata_before_staging=True, rows_per_epoch=(1, 2),
                                            up_gemm_bind_thread=thread, **failure)
                self.assertNotIn(("prepare", 1), events)
                self.assertNotIn(("payload", 1), events)
                self.assertEqual(events.count(("up",)), 1)
                self.assertNotIn(("read-stats", 1), events)
                self.assertIn(("close", False), events)
                if thread == "submission":
                    active = events[events.index(("exchange-submitted", 1)):events.index(("join-stream",))]
                    self.assertEqual(active.count(("enter-stream", True, 42)), 1)
                    self.assertEqual(active.count(("exit-stream", True, 42)), 1)
                if "fail_staging" in failure:
                    self.assertNotIn(("native-request", 1), events)
                    if thread == "coordinator":
                        self.assertLess(events.index(("bound", 1)), events.index(("join-stream",)))
                    else:
                        self.assertNotIn(("bind", 2), events)
                if "fail_bind" in failure:
                    self.assertLess(events.index(("native-request", 1)), events.index(("cancel", 1)))
                    self.assertLess(events.index(("cancel", 1)), events.index(("join-stream",)))

    def test_prequeued_setup_overlaps_submission_and_releases_a_failed_launch(self):
        failures = ({}, dict(fail_prepare=True), dict(fail_up=True))
        for thread, failure in itertools.product((None, "coordinator", "submission"), failures):
            with self.subTest(thread=thread, failure=failure):
                events, _ = self.run_worker(compute=True, early=True, native_publication=True,
                                            concurrent_publication=True, rows_per_epoch=(1, 2),
                                            metadata_before_staging=thread is not None,
                                            up_gemm_bind_thread=thread or "coordinator", **failure)
                self.assertEqual(events.count(("prepare", 1)), 1)
                if not failure:
                    self.assertLess(events.index(("prepare", 1)), events.index(("submit-released", 1)))
                    self.assertEqual(events.count(("payload", 1)), 1)
                else:
                    released = "setup-cancelled" if "fail_up" in failure else "submit-released"
                    self.assertLess(events.index(("cancel", 1)), events.index((released, 1)))
                    self.assertLess(events.index((released, 1)), events.index(("join-stream",)))
                    self.assertNotIn(("payload", 1), events)

    def test_native_up_only_failure_cancels_before_join(self):
        for tracing in (False, True):
            with self.subTest(tracing=tracing):
                events, _ = self.run_worker(compute=True, early=True, native_publication=True,
                                            rows_per_epoch=(1, 2), fail_up=True, trace_up_launch=tracing,
                                            up_gemm_bind_thread="submission")
                self.assertIn(("bind-publication", 0), events)
                requested = events.index(("native-request", 1))
                cancelled = events.index(("cancel", 1))
                self.assertLess(requested, cancelled)
                self.assertLess(cancelled, events.index(("join-stream",)))
                if tracing:
                    # A backend with a single exchange wait enters only after arming.
                    self.assertLess(events.index(("query-state", 1)),
                                    events.index(("range-start", "meon/up/compute_stream_entry")))
                    self.assertLess(events.index(("range-end", "meon/up/up_call"), requested), cancelled)

    def test_blocking_cuda_launch_releases_the_coordinator_first(self):
        with patch.dict(os.environ, CUDA_LAUNCH_BLOCKING="1"):
            events, _ = self.run_worker(compute=True, early=True, rows_per_epoch=(1, 2))
        self.assertNotIn(("early-reset", 1, 42), events)
        second = events.index(("bind", 2))
        self.assertLess(events.index(("prepare", 1)), events.index(("up",), second))

    def test_preparation_failure_drains_early_up_before_join(self):
        events, _ = self.run_worker(compute=True, early=True, rows_per_epoch=(1, 2), fail_prepare=True)
        cancel = events.index(("cancel", 1))
        self.assertLess(events.index(("up",), events.index(("early-reset", 1, 42))), cancel)
        self.assertLess(cancel, events.index(("join-stream",)))
        self.assertNotIn(("payload", 1), events)

    def test_concurrent_setup_and_launch_failures_drain_before_stream_join(self):
        for failure in ("fail_prepare", "fail_up"):
            with self.subTest(failure=failure):
                events, _ = self.run_worker(compute=True, early=True, rows_per_epoch=(1, 2),
                                            concurrent_publication=True, **{failure: True})
                self.assertLess(events.index(("request-local", 1)), events.index(("cancel", 1)))
                self.assertLess(events.index(("cancel", 1)), events.index(("join-stream",)))
                if failure == "fail_prepare":
                    self.assertNotIn(("payload", 1), events)
                self.assertIn(("close", False), events)

    def test_up_only_publication_reports_only_executed_phases(self):
        _, output = self.run_worker(compute=True, early=True, concurrent_publication=True, rows_per_epoch=(1, 2))
        record, = [line for line in output.splitlines() if "local_publication_timing " in line]
        self.assertIn("iteration=1 ", record)
        self.assertIn("expert_counts_us=", record)
        for name in ("down_wave_start_us", "down_runner_us", "scatter_register_us"):
            self.assertNotIn(name, record)

    def test_publication_failure_releases_in_flight_submit(self):
        events, _ = self.run_worker(compute=True, early=True, rows_per_epoch=(1, 2),
                                    concurrent_publication=True, fail_local=True)
        self.assertLess(events.index(("cancel", 1)), events.index(("submit-released", 1)))
        self.assertLess(events.index(("submit-released", 1)), events.index(("join-stream",)))
        self.assertNotIn(("prepare", 1), events)
        self.assertNotIn(("payload", 1), events)

    def test_partial_exchange_failure_stops_before_payload_and_closes_provider(self):
        events, _ = self.run_worker(fail_epoch=1)
        self.assertEqual(events[-4:], [("install", 1), ("shutdown",), ("close", False), ("destroy",)])
        self.assertNotIn(("prepare", 1), events)

    def test_interrupted_payload_shutdown_keeps_borrowed_storage_alive(self):
        library, provider = Mock(), Mock()
        library.rdma_proxy_shutdown.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            worker.shutdown_embedded_proxy(library, 1, None, True, True, benchmark_metadata=provider)
        provider.close.assert_called_once_with(clean=False)
        library.rdma_proxy_destroy.assert_called_once_with(1)

    def test_threaded_scatter_reserves_before_first_route_counts_are_available(self):
        for mode, tiled, has_api, expected in (
                ("threaded", True, True, [("reserve_scatter", 2)]),
                ("threaded", False, True, [("reserve_scatter", 1)]),
                ("threaded", True, False, []),
                ("deferred", True, True, []),
                ("per-batch", True, True, [])):
            with self.subTest(mode=mode, tiled=tiled, has_api=has_api):
                events, _ = self.run_worker(compute=True, fail_epoch=0, scatter_publication=mode,
                                            tile_major=tiled, has_reservation_api=has_api)
                before_route = events[:events.index(("install", 0))]
                self.assertEqual(before_route, [("init",), ("buffers",), ("provider",), *expected])

    def test_scatter_warmup_failure_stops_before_route_zero(self):
        events, _ = self.run_worker(compute=True, first_reserved=True, native_returns=True,
                                    scatter_publication="threaded", fail_scatter_reservation=True)
        self.assertEqual(events[events.index(("reserve_scatter", 2)):],
                         [("reserve_scatter", 2), ("shutdown",), ("close", False), ("destroy",)])


if __name__ == "__main__":
    unittest.main()
