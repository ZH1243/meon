"""CPU regressions for the benchmark session's rank, epoch, ABI and owner handoff."""
import ctypes as C
import itertools
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import benchmark_metadata_backend as backend


class ProviderTests(unittest.TestCase):
    def provider(self):
        p = backend.BenchmarkMetadataBackend.__new__(backend.BenchmarkMetadataBackend)
        p.handle = 3
        p.closed = p.failed = p.owns_group = p.exposed = p.connected = False
        p.aborted = False
        p.native_forwarding_submit = None
        p.next_iteration = 0
        p.agreed_forward = None
        p.pending_submission = None
        p._pending_retirement = None
        p.weighted = False
        p.direct_weights = False
        p.generator_weights = ()
        p.retire_routing = None
        p.exchange_metadata_reuse = None
        p.install_host_routing = p.source_snapshot_view = None
        p.batched_route_view = None
        p.wait_metadata = p.install_before_staging = p.complete_staging = None
        p.wait_local_staging = p.start_local_forwarding = None
        p.local_staging = backend.BenchmarkLocalStaging(C.sizeof(backend.BenchmarkLocalStaging))
        p.install_device_indices = p.device_indices = None
        p.borrow_source_route = False
        p._last_stats = {}
        p.group = None
        p.session = None
        p.config = backend.BenchmarkConfig(struct_size=C.sizeof(backend.BenchmarkConfig),
                                           num_tokens=20, num_nodes=2, num_gpus_per_node=8,
                                           completion_timeout_ms=20_000)
        return p

    def test_persistent_and_finite_ranks_reject_each_other_at_setup(self):
        for persistent in (False, True):
            p = self.provider()
            p.torch, p._open_group = MagicMock(), MagicMock()
            p._all = MagicMock(side_effect=lambda mode: [mode, True if persistent else ("persistent", True)])
            with self.assertRaisesRegex(ValueError, "persistent"):
                p.agree_backward_mode(True, persistent=persistent)
            p._all.assert_called_once()

    def test_fixed_order_is_unanimous_and_opt_in(self):
        for persistent, fixed, training in itertools.product((False, True), repeat=3):
            p = self.provider()
            p.torch, p._open_group = MagicMock(), MagicMock()
            common = ("persistent", training) if persistent else training
            tag = "fixed_order_training" if training else "fixed_order"
            other = common if fixed else (tag, common)
            p._all = lambda mode: [mode] * 15 + [other]
            with self.assertRaisesRegex(ValueError, "agree.*fixed_order"):
                p.agree_backward_mode(training, persistent=persistent, fixed_order=fixed)
            if training and fixed:
                p._all = lambda mode: [mode] * 15 + [("fixed_order", common)]
                with self.assertRaisesRegex(ValueError, "agree.*fixed_order"):
                    p.agree_backward_mode(training, persistent=persistent, fixed_order=fixed)
            p._all = lambda mode: [mode] * 8
            with self.assertRaisesRegex(ValueError, "bool"):
                p.agree_backward_mode(False, fixed_order=1)
            p.agree_backward_mode(training, persistent=persistent, fixed_order=fixed)
            self.assertIs(p.fixed_order, fixed)
            self.assertIs(p.fixed_order_training, fixed and training)
            self.assertIs(p.score_slots, training)

    def test_epoch_receivers_require_matching_modes_before_setup(self):
        for enabled in (False, True):
            p = self.provider()
            p.torch, p._open_group = MagicMock(), MagicMock()
            p._all = lambda mode: [mode] * 15 + [enabled]
            with self.assertRaisesRegex(ValueError, "agree.*epoch_receivers"):
                p.agree_backward_mode(enabled, epoch_receivers=True)
            p._all = lambda mode: [mode] * 16
            with self.assertRaisesRegex(ValueError, "bool"):
                p.agree_backward_mode(enabled, epoch_receivers=1)
            p.agree_backward_mode(enabled, epoch_receivers=True)
            self.assertTrue(p.epoch_receivers)

    def test_input_copy_mode_uses_existing_setup_vote(self):
        p = self.provider()
        p.torch, p._open_group = MagicMock(), MagicMock()
        p.overlap_forward_input_copy = True
        p._all = MagicMock(side_effect=lambda mode: [mode, True])
        with self.assertRaisesRegex(ValueError, "overlap_forward_input_copy"):
            p.agree_backward_mode(True)
        p._all.assert_called_once_with(("overlap_forward_input_copy", True))

    def test_fixed_order_requires_matching_retirement_on_every_rank_before_capture(self):
        cases = itertools.product((False, True), (False, True), (False, True), (5, 6))
        for training, peer_reuse, symbol, peer_level in cases:
            with self.subTest(training=training, peer_reuse=peer_reuse, symbol=symbol, peer_level=peer_level):
                p = self.provider()
                p.fixed_order = p.caller_inputs = True
                p.fixed_order_training = training
                p.library, p.session = MagicMock(), MagicMock()
                p.install_device_indices = p.install_before_staging = MagicMock()
                name = ("rdma_proxy_retire_training_forward_routing" if training
                        else "rdma_proxy_complete_iteration_with_retirement")
                if not symbol:
                    delattr(p.library, name)
                p._all = lambda value: [value] * 7 + [peer_level if value else value]
                if not (peer_reuse and symbol and peer_level == 6):
                    with self.assertRaisesRegex(RuntimeError, "fixed_order requires"):
                        p._enable_device_indices(peer_reuse)
                    p.session.enable_device_indices.assert_not_called()
                    continue
                self.assertTrue(p._enable_device_indices(peer_reuse))
                self.assertTrue(p.reuse_after_agreement)
                fn = getattr(p.library, name)
                self.assertEqual(fn.argtypes, [C.c_void_p, C.c_uint64])
                self.assertIs(fn.restype, C.c_int)
                p._pending_retirement = 0
                fn.return_value = -1
                p.library.rdma_proxy_last_error.return_value = b"completion failed"
                with self.assertRaisesRegex(RuntimeError, "completion failed"):
                    p.retire_completed(0)
                fn.assert_called_once_with(p.handle, 0)
                self.assertEqual(p._pending_retirement, 0)
                self.assertTrue(p.failed)
                with self.assertRaisesRegex(RuntimeError, "active session"):
                    p.check_forward_ready(1)

    def test_shape_agreement_and_capture_before_exchange(self):
        for experts, k in ((64, 4), (64, 16), (256, 16)):
            p = self.provider()
            p.torch, p._open_group = MagicMock(), MagicMock()
            p.num_experts, p.top_k = experts, k
            p._all = lambda mode: [mode, (True, experts, 8)]
            with self.assertRaisesRegex(ValueError, "num_experts and top_k"):
                p.agree_backward_mode(True)
            p._all = lambda mode: [mode] * 16
            p.agree_backward_mode(True)
            self.assertTrue(p.score_slots)
            self.check_capture(True, True, True, True, True, num_experts=experts, top_k=k)
            self.check_capture(True, num_experts=experts, top_k=k)

    def test_uint64_generation_seed_and_epoch(self):
        self.assertEqual(backend._generation_seed(21, 0, 0), 21)
        self.assertEqual(backend._generation_seed(21, 15, 0), (21 + 15 * 0x9e3779b97f4a7c15) % 2**64)
        self.assertEqual(backend._generation_seed(2**64-1, 0, 1), (16 * 0x9e3779b97f4a7c15 - 1) % 2**64)

    def test_capture_uses_registered_remote_slice_and_real_local_payload(self):
        for weighted in (False, True):
            with self.subTest(weighted=weighted):
                self.check_capture(weighted)

    def test_caller_routes_capture_graphs_without_a_synthetic_generator(self):
        for payload, exchange in ((True, True), (False, True), (True, False)):
            with self.subTest(payload=payload, exchange=exchange):
                self.check_capture(weighted=True, caller_inputs=True, score_slots=True,
                                   score_payload=payload, score_exchange=exchange)
        self.check_capture(weighted=True, caller_inputs=True, score_slots=False, score_payload=True, score_exchange=True)
        for backward in (False, True):
            self.check_capture(weighted=True, caller_inputs=True, score_slots=backward,
                               score_payload=True, score_exchange=True, reuse_after_agreement=True)

    def test_single_node_capture(self):
        for scores in (False, True):
            self.check_capture(True, True, scores, scores, scores, True, 256, 16, nodes=1)

    def test_input_copy_capture(self):
        for nodes in (1, 2):
            self.check_capture(True, caller_inputs=True, nodes=nodes, overlap=True)
        self.check_capture(True, caller_inputs=True, overlap=True, external_events=False)

    def check_capture(self, weighted, caller_inputs=False, score_slots=False, score_payload=False, score_exchange=False,
                      reuse_after_agreement=False, num_experts=128, top_k=8, nodes=2, overlap=False, external_events=True):
        p = self.provider()
        p.overlap_forward_input_copy = overlap
        p.config.num_nodes = nodes
        p.num_experts, p.top_k = num_experts, top_k
        p.weighted = weighted
        p.caller_inputs = caller_inputs
        p.reuse_after_agreement = reuse_after_agreement
        p.score_slots = score_slots
        p.node, p.local, p.rank = nodes - 1, 3, (nodes - 1) * 8 + 3
        p.torch, p.session, p.device_buffers = MagicMock(), MagicMock(), MagicMock()
        p.library = SimpleNamespace()
        if score_payload:
            p.library.rdma_proxy_reserve_threaded_cpu_scatter_with_score_codes = MagicMock()
        if not score_exchange:
            del p.session.lib.rme2_benchmark_score_route_views
        p.session.expert_slots = MagicMock() if score_slots else None
        p.session.weights = (MagicMock(), MagicMock()) if weighted else None
        p.install_host_routing = MagicMock()
        p.session.lib.rme2_enable_source_snapshot.return_value = 0
        source, destination = object(), object()
        p.device_buffers.benchmark_staging_buffers.return_value = source, destination
        p.session.enable_direct_x3_x4.return_value = 2**40
        cute_metadata, cuda, cutlass = MagicMock(), MagicMock(), MagicMock()
        imports = {"cuda": cuda, "cuda.bindings": cuda.bindings, "cuda.bindings.driver": cuda.bindings.driver,
                   "cutlass": cutlass, "cutlass.cute": cutlass.cute, "cutlass.cute.runtime": cutlass.cute.runtime}
        cutlass.Uint64.side_effect = int
        with patch.dict(sys.modules, imports), patch.object(backend, "_load_module", return_value=cute_metadata):
            if not external_events:
                p.torch.cuda.Event.side_effect = TypeError("unexpected keyword argument 'external'")
                with self.assertRaisesRegex(RuntimeError, "--overlap-forward-input-copy requires PyTorch"):
                    p._capture()
                p.session.capture_staging.assert_not_called()
                return
            p._capture()
        cute_metadata.MetadataPlan.assert_called_once_with(
            p.r, 3, num_experts=p.num_experts, num_nodes=nodes, rdma_x3_x4_payload=2**40 if nodes == 2 else 0,
            remote_output_node=0 if nodes == 2 else -1, weights=p.session.weights, expert_slots=p.session.expert_slots)
        self.assertEqual(len(p.route_view_buffers[0]), nodes * 8)
        if nodes == 1:
            p.session.enable_direct_x3_x4.assert_not_called()
        score_views = score_slots and score_payload and score_exchange
        record_type = backend.BenchmarkScoreRouting if score_views else (
            backend.BenchmarkWeightedRouting if weighted else backend.BenchmarkRouting)
        self.assertIs(type(p.route_view_buffers[1]), record_type)
        self.assertEqual(p.route_view_buffers[1].struct_size, C.sizeof(record_type))
        self.assertEqual(p.has_score_slot_views, score_views)
        self.assertIs(p.batched_route_view, p.session.lib.rme2_benchmark_score_route_views if score_views
                      else p.session.lib.rme2_benchmark_route_views)
        cute_metadata.LocalStagingPlan.assert_called_once_with(
            p.plan, source, destination, node_rank=p.node)
        p.session.capture_metadata.assert_called_once_with(p.plan, p.stream, launch_barrier=not reuse_after_agreement)
        p.session.lib.rme2_enable_source_snapshot.assert_called_once_with(p.session.handle, p.r.data_ptr())
        if overlap:
            p.torch.cuda.Event.assert_called_once_with(external=True)
            p.send_ready.record.assert_called_once_with(p.stream)
            p.session.capture_staging.assert_called_once_with(p.staging, p.stream, source_ready=p.send_ready)
        else:
            p.torch.cuda.Event.assert_not_called()
            p.session.capture_staging.assert_called_once_with(p.staging, p.stream)
        if caller_inputs:
            cute_metadata.RouteGenerator.assert_not_called()
            p.session.weights[0].fill_.assert_called_once_with(1 / top_k)
        else:
            cute_metadata.RouteGenerator.assert_called_once_with(1, 3, p.num_experts, p.top_k)
            extra = (cutlass.cute.runtime.from_dlpack.return_value,) if weighted else ()
            p.generator.assert_called_once_with(p.r_argument, backend._generation_seed(0, 11, 0), p.cu_stream, *extra)

    def test_handoff_trace_requires_split_wait_and_optional_exchange_symbol(self):
        p = self.provider()
        enable, check = MagicMock(return_value=0), MagicMock()
        p.session = SimpleNamespace(handle=123, lib=SimpleNamespace(), check=check)
        p.wait_metadata = p.install_before_staging = p.device_indices = object()
        p.enable_handoff_trace()  # An older exchange still serves the normal wait.
        check.assert_not_called()
        p.session.lib.rme2_enable_metadata_handoff_trace = enable
        p.enable_handoff_trace()
        enable.assert_called_once_with(123)
        self.assertEqual((enable.argtypes, enable.restype), ([C.c_void_p], C.c_int))
        check.assert_called_once_with(0)
        for missing in ("wait_metadata", "device_indices"):
            with self.subTest(missing=missing), patch.object(p, missing, None):
                p.enable_handoff_trace()
        enable.assert_called_once()

    def test_metadata_reuse_requires_a_channel_and_opt_in_on_every_rank(self):
        for enabled, channel, missing, remote_vote in (
                (True, 1, None, 0), (True, 1, None, None), (False, 1, None, 0),
                (True, 0, None, 0), (True, 1, "query", 0), (True, 1, "exchange", 0)):
            with self.subTest(enabled=enabled, channel=channel, missing=missing, remote_vote=remote_vote):
                p = self.provider()
                p._capture = MagicMock()
                def query_channel(handle, out):
                    p._capture.assert_called_once_with()
                    self.assertEqual(handle, p.handle)
                    out._obj.value = channel
                    return 0
                query, exchange = MagicMock(side_effect=query_channel), MagicMock()
                p.library = SimpleNamespace()
                if missing != "query":
                    p.library.rdma_proxy_benchmark_metadata_reuse_available = query
                if missing != "exchange":
                    p.library.rdma_proxy_exchange_benchmark_metadata_reuse = exchange
                p._all = MagicMock(side_effect=lambda local: [local] + [0] * 14 + [remote_vote])
                p._capture_and_negotiate_reuse(enabled)
                supported = enabled and channel and missing is None
                p._all.assert_called_once_with(0 if supported else None)
                p._capture.assert_called_once_with()
                self.assertIs(p.exchange_metadata_reuse, exchange if supported and remote_vote == 0 else None)
                self.assertEqual(query.call_count, int(enabled and missing is None))
                exchange.assert_not_called()

    def test_capture_error_still_reaches_every_rank_in_the_reuse_vote(self):
        for local_failure in (False, True):
            with self.subTest(local_failure=local_failure):
                p = self.provider()
                p.rank, p.library = 2, SimpleNamespace()
                p._capture = MagicMock(side_effect=RuntimeError("capture failed") if local_failure else None)
                p._all = MagicMock(side_effect=lambda status: [status] + [0] * 14 +
                                   [None if local_failure else "rank 15: capture failed"])
                with self.assertRaisesRegex(RuntimeError, "capture failed"):
                    p._capture_and_negotiate_reuse(True)
                p._all.assert_called_once_with("rank 2: RuntimeError: capture failed" if local_failure else None)
                self.assertIsNone(p.exchange_metadata_reuse)

    def test_reuse_by_call_agreement_is_unanimous_before_graph_capture(self):
        for caller, enabled, symbol, peer_level in itertools.product((False, True), (False, True),
                                                                     (False, True), (4, 5)):
            with self.subTest(caller=caller, enabled=enabled, symbol=symbol, peer=peer_level):
                p = self.provider()
                p.caller_inputs = caller
                p.session, p.library = MagicMock(), MagicMock()
                p.install_device_indices = p.install_before_staging = MagicMock()
                if not symbol:
                    del p.library.rdma_proxy_check_benchmark_metadata_ready
                local_level = 5 if caller and enabled and symbol else 4
                expected = min(local_level, peer_level) == 5
                p._all = MagicMock(side_effect=lambda value: [value] * 15 + [peer_level if value else value])
                self.assertTrue(p._enable_device_indices(enabled))
                p._all.assert_any_call(local_level)
                self.assertEqual(p.reuse_after_agreement, expected)
                self.assertTrue(p.uniform_iterations_supported)
                p._capture = MagicMock()
                def query(handle, available):
                    available._obj.value = 1
                    return 0
                p.library.rdma_proxy_benchmark_metadata_reuse_available.side_effect = query
                p._capture_and_negotiate_reuse(enabled)
                self.assertEqual(p.exchange_metadata_reuse is not None, enabled and not expected)
                self.assertEqual(p._all.call_count, 3)  # Level, slot setup and capture.

    def test_agreement_admits_exactly_one_matching_graph_and_requires_retirement(self):
        for fixed_order, training in itertools.product((False, True), repeat=2):
            with self.subTest(fixed_order=fixed_order, training=training):
                self.check_graph_admission(fixed_order, training)

    def input_copy_provider(self, events):
        p = self.provider()
        p.caller_inputs = p.first_compute_reserved = p.uniform_iterations = p.reuse_after_agreement = True
        p.overlap_forward_input_copy = True
        p.plan, p.stream, p.session = object(), MagicMock(), MagicMock()
        p.torch, p.staging, p.send_ready = MagicMock(), MagicMock(), MagicMock()
        p.local = 3
        producer = p.torch.cuda.current_stream.return_value
        producer.synchronize.side_effect = lambda: events.append("drain")
        p.staging.source.copy_.side_effect = lambda x: events.append(("copy", x))
        p.send_ready.record.side_effect = lambda stream: events.append(("record", stream))
        p.send_ready.synchronize.side_effect = lambda: events.append("send-ready")
        p.session.submit.side_effect = lambda *a: events.append("submit")
        p.session.wait_stats.side_effect = lambda: events.append("gather-done")
        p.device_indices = backend.BenchmarkDeviceIndices()
        p.wait_metadata = lambda *a: events.append("metadata-ready") or 0
        p._collect_route_views = lambda i: (backend.BenchmarkRouting(), backend.BenchmarkHostRoute())
        p.install_before_staging = lambda *a: events.append("install-early") or 0
        p.complete_staging = lambda *a: events.append("release") or 0
        p._install = lambda *a: events.append("install")
        p.library = SimpleNamespace(rdma_proxy_get_routing_extents=MagicMock(return_value=0))
        p.collect_statistics = False
        p.retire_routing = MagicMock(return_value=0)
        p.agreed_forward = 0
        return p

    def test_input_copy_records_each_generation_before_submit_and_joins_before_install(self):
        events = []
        p = self.input_copy_provider(events)
        with self.assertRaisesRegex(RuntimeError, "fully staged"):
            p.submit_admitted_forward(0)
        with self.assertRaisesRegex(RuntimeError, "caller input"):
            p.prepare(0)
        self.assertEqual(events, [])
        for i in range(3):
            p.agreed_forward = i
            x, stream = object(), MagicMock()
            p.torch.cuda.current_stream.return_value = stream
            p.native_forwarding_submit = p.session.submit if i == 0 else None
            p.prepare(i, caller_input=x, split_staging_wait=i != 1,
                      on_exchange_submitted=lambda: events.append("submitted"))
            expected = [("copy", x), ("record", stream), "submit", "submitted"]
            expected += (["gather-done", "send-ready", "install"] if i == 1 else
                         ["metadata-ready", "send-ready", "install-early", "gather-done", "release"])
            self.assertEqual(events, expected)
            stream.synchronize.assert_not_called()
            p.retire_completed(i)
            events.clear()

    def test_input_copy_failure_drains_producer_and_aborts_native_handoff(self):
        for failure in ("copy", "record", "submit", "wait", "sync"):
            with self.subTest(failure=failure):
                events = []
                p = self.input_copy_provider(events)
                p.native_forwarding_submit = p.session.submit
                p._abort_and_retain = lambda: events.append("abort")
                p.wait_metadata = MagicMock(return_value=0)
                target = {"copy": p.staging.source.copy_, "record": p.send_ready.record,
                          "submit": p.session.submit, "wait": p.wait_metadata,
                          "sync": p.send_ready.synchronize}[failure]
                target.side_effect = RuntimeError("injected failure")
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    p.prepare(0, caller_input=object(), split_staging_wait=True)
                self.assertTrue(p.failed)
                self.assertEqual(events[-2:], ["drain", "abort"])
                self.assertNotIn("install-early", events)
                if failure in ("copy", "record"):
                    p.session.submit.assert_not_called()
                    p.send_ready.synchronize.assert_not_called()

    def test_admitted_exchange_waits_for_matching_preparation_before_installing(self):
        events = []
        p = self.input_copy_provider(events)
        p.overlap_forward_input_copy = False
        p.native_forwarding_submit = p.session.submit
        p.submit_admitted_forward(0)
        p.stream.synchronize.assert_called_once_with()
        self.assertIsNone(p.agreed_forward)
        self.assertEqual(p.next_iteration, 0)
        with self.assertRaisesRegex(RuntimeError, "already submitted"):
            p.submit_admitted_forward(0)
        with self.assertRaisesRegex(RuntimeError, "already submitted"):
            p.check_forward_ready(0)
        with self.assertRaisesRegex(RuntimeError, "consecutive"):
            p.prepare(1, split_staging_wait=True)
        with self.assertRaisesRegex(RuntimeError, "matching split"):
            p.prepare(0)
        self.assertEqual(events, ["submit"])
        p.prepare(0, split_staging_wait=True, on_exchange_submitted=lambda: events.append("setup"))
        self.assertEqual(events, ["submit", "setup", "metadata-ready", "install-early", "gather-done", "release"])
        p.session.submit.assert_called_once_with(1, p.plan, p.stream)
        self.assertIsNone(p.pending_submission)
        self.assertEqual(p.next_iteration, 1)
        p.retire_completed(0)

    def test_close_aborts_admitted_exchange_before_prepare(self):
        p = self.input_copy_provider([])
        p.overlap_forward_input_copy = False
        p.connected = p.exposed = True
        p.native_forwarding_submit = p.session.submit
        p.session.lib.rme2_abort.return_value = 0
        with patch.object(backend, "_RETAINED", []):
            p.submit_admitted_forward(0)
            p.close()
            p.close()
            p.session.lib.rme2_abort.assert_called_once_with(p.session.handle)
            self.assertIn(p, backend._RETAINED)
            p.session.disconnect.assert_not_called()
            p.session.close.assert_not_called()

    def check_graph_admission(self, fixed_order, training):
        p = self.provider()
        p.fixed_order = fixed_order
        p.fixed_order_training = fixed_order and training
        p.caller_inputs = p.first_compute_reserved = p.uniform_iterations = p.reuse_after_agreement = True
        p.plan, p.stream, p.session = object(), MagicMock(), MagicMock()
        p.library = SimpleNamespace(rdma_proxy_get_routing_extents=MagicMock(return_value=0))
        p.device_indices = backend.BenchmarkDeviceIndices()
        p.wait_metadata = p.install_before_staging = p.complete_staging = MagicMock(return_value=0)
        p._collect_route_views = lambda i: (backend.BenchmarkRouting(), backend.BenchmarkHostRoute())
        p._install = MagicMock()
        p._check_metadata_ready = MagicMock(return_value=0)
        p.retire_routing = MagicMock(return_value=0)
        p._retire_fixed_order = MagicMock(return_value=0)
        retire = p._retire_fixed_order if fixed_order else p.retire_routing
        p._barrier = p.exchange_metadata_reuse = MagicMock(side_effect=AssertionError("extra reuse barrier"))
        for i in range(3):
            p.check_forward_ready(i)
            p._check_metadata_ready.assert_called_with(p.handle, i)
            for wrong in (None, i - 1):
                p.agreed_forward = wrong
                with self.assertRaisesRegex(RuntimeError, "fixed-order forward" if fixed_order else "requires call agreement"):
                    if i == 1:
                        p.prepare(i)
                    else:
                        p.submit_admitted_forward(i)
            self.assertEqual(p.session.submit.call_count, i)
            p.agreed_forward = i
            if i != 1:
                p.submit_admitted_forward(i)
            p.prepare(i, split_staging_wait=i != 1)
            self.assertIsNone(p.agreed_forward)
            p.session.submit.assert_called_with(i + 1, p.plan, p.stream)
            done = "forward_done" if training else "iteration_done"
            expected = ("setup" if i == 0 else done) if fixed_order else "call_agreement"
            self.assertEqual(p.last_stats["reuse_barrier"], expected)
            self.assertEqual(p.last_stats["reuse_barrier_ns"], 0)
            self.assertEqual(p.last_stats["metadata_before_staging"], i != 1)
            with self.assertRaisesRegex(RuntimeError, "retire the completed"):
                p.check_forward_ready(i + 1)
            p.retire_completed(i)
        self.assertEqual(p.session.submit.call_count, 3)
        self.assertEqual(retire.call_count, 3)
        self.assertEqual(p.session.wait_stats.call_count, 2)
        p.collect_statistics = False
        p._last_stats = {}
        with patch.object(backend.time, "perf_counter_ns", side_effect=AssertionError("timed metadata")), \
                patch.object(backend, "_PreparationStats", side_effect=AssertionError("retained metadata")):
            for i in (3, 4):
                p.agreed_forward = i
                if i == 4:
                    p.submit_admitted_forward(i)
                self.assertEqual(p.prepare(i, split_staging_wait=i == 4)[1], 0)
                self.assertFalse(p._last_stats)
                p.retire_completed(i)
        self.assertFalse(p.last_stats)
        self.assertEqual(p.session.wait_stats.call_count, 4)
        self.assertEqual([call.args for call in retire.call_args_list], [(p.handle, i) for i in range(5)])
        (p.retire_routing if fixed_order else p._retire_fixed_order).assert_not_called()

    def test_compute_reservation_accepts_publication_votes_and_propagates_oom(self):
        p = self.provider()
        p.rank = 2
        p._all = lambda status: [status, False]
        self.assertEqual(p._setup_step("reserving slots", lambda: True, gather_status=True), [True, False])
        with self.assertRaisesRegex(RuntimeError, "rank 2: MemoryError: slot 3"):
            p._setup_step("reserving slots", MagicMock(side_effect=MemoryError("slot 3")), gather_status=True)
        p._all = lambda status: [status, "rank 15: MemoryError: slot 2"]
        with self.assertRaisesRegex(RuntimeError, "rank 15: MemoryError: slot 2"):
            p._setup_step("reserving slots", lambda: True, gather_status=True)

    def test_source_snapshot_requires_support_in_both_libraries(self):
        enable, view = MagicMock(return_value=0), MagicMock()
        for use_payload, use_enable, use_view in ((True, True, True), (True, True, False),
                                                  (True, False, True), (False, True, True)):
            with self.subTest(payload=use_payload, enable=use_enable, view=use_view):
                enable.reset_mock()
                p = self.provider()
                p.install_host_routing = MagicMock() if use_payload else None
                p.r = SimpleNamespace(data_ptr=lambda: 2**40)
                lib = SimpleNamespace()
                p.session = SimpleNamespace(handle=9, lib=lib, check=lambda s: self.assertEqual(s, 0))
                if use_enable:
                    lib.rme2_enable_source_snapshot = enable
                if use_view:
                    lib.rme2_source_snapshot_view = view
                p._enable_source_snapshot()
                if use_payload and use_enable and use_view:
                    enable.assert_called_once_with(9, 2**40)
                    self.assertIs(p.source_snapshot_view, view)
                else:
                    enable.assert_not_called()
                    self.assertIsNone(p.source_snapshot_view)

    def test_borrowed_views_keep_all_source_identities_without_python_row_lists(self):
        p = self.provider()
        offsets = [(C.c_int32 * 9)(*([0] * 8), rank % 3) for rank in range(16)]
        values = [(C.c_int32 * 2)(rank, rank + 1) for rank in range(16)]
        remote_x3 = (C.c_int32 * 2)(2, 7)
        remote_x4 = (C.c_uint8 * 2)(0x80, 0x03)
        def view(h, rank, o, v, n):
            C.cast(o, C.POINTER(backend._I32P))[0] = C.cast(offsets[rank], backend._I32P)
            C.cast(v, C.POINTER(backend._I32P))[0] = C.cast(values[rank], backend._I32P)
            C.cast(n, C.POINTER(C.c_int))[0] = rank % 3
            return 0
        def x3_view(h, x, m, n):
            C.cast(x, C.POINTER(backend._I32P))[0] = C.cast(remote_x3, backend._I32P)
            C.cast(m, C.POINTER(backend._U8P))[0] = C.cast(remote_x4, backend._U8P)
            C.cast(n, C.POINTER(C.c_int))[0] = 2
            return 0
        def install(h, epoch, ptr):
            record = C.cast(ptr, C.POINTER(backend.BenchmarkRouting)).contents
            self.assertEqual((h, epoch), (3, 7))
            self.assertEqual((record.struct_size, record.num_sources),
                             (C.sizeof(backend.BenchmarkRouting), 16))
            for rank in range(16):
                source = record.sources[rank]
                self.assertEqual(source.count, rank % 3)
                self.assertEqual(C.addressof(source.offsets.contents), C.addressof(offsets[rank]))
                self.assertEqual(C.addressof(source.indices.contents), C.addressof(values[rank]))
            self.assertEqual(record.remote_x3[:record.remote_count], [2, 7])
            self.assertEqual(record.remote_x4[:record.remote_count], [0x80, 3])
            self.assertEqual([record.device_r, record.device_node_offsets, record.device_x3, record.device_x4],
                             [2**40 + i for i in range(4)])
            return 0
        p.session = SimpleNamespace(handle=4, check=lambda s: self.assertEqual(s, 0),
                                    lib=SimpleNamespace(rme2_view=view, rme2_x3_x4_view=x3_view))
        p.install_routing = install
        def device(i):
            return SimpleNamespace(data_ptr=lambda: 2**40 + i)
        p.r = device(0)
        p.plan = SimpleNamespace(node_offsets=device(1), x3=device(2), x4=device(3))
        p._install(7, *p._collect_route_views(7))

        local_offsets = (C.c_int32 * 3)(0, 3, 4)
        local_x3 = (C.c_int32 * 4)(1, 3, 7, 12)
        local_x4 = (C.c_uint8 * 4)(1, 2, 4, 8)
        local_r = (C.c_int32 * (8 * p.config.num_tokens))()
        def source_view(handle, sequence, o, x, m, r):
            self.assertEqual((handle, sequence), (p.session.handle, 8))
            for output, value, typ in ((o, local_offsets, backend._I32P), (x, local_x3, backend._I32P),
                                       (m, local_x4, backend._U8P), (r, local_r, backend._I32P)):
                C.cast(output, C.POINTER(typ))[0] = C.cast(value, typ)
            return 0
        def install_host(handle, epoch, ptr, local):
            record = C.cast(ptr, C.POINTER(backend.BenchmarkRouting)).contents
            self.assertEqual((handle, epoch, record.num_sources), (3, 7, 16))
            self.assertEqual((record.device_r, record.device_node_offsets, record.device_x3, record.device_x4),
                             (0, 0, 0, 0))
            host = C.cast(local, C.POINTER(backend.BenchmarkHostRoute)).contents
            self.assertEqual((host.struct_size, host.node_offset_count, host.packed_count, host.assignment_count),
                             (C.sizeof(backend.BenchmarkHostRoute), 3, 4, 8 * p.config.num_tokens))
            for pointer, storage in ((host.node_offsets, local_offsets), (host.x3, local_x3),
                                     (host.x4, local_x4), (host.r, local_r), (record.remote_x3, remote_x3),
                                     (record.remote_x4, remote_x4)):
                self.assertEqual(C.addressof(pointer.contents), C.addressof(storage))
            return 0
        p.install_routing = MagicMock(side_effect=AssertionError("unexpected device readback"))
        p.source_snapshot_view, p.install_host_routing = source_view, MagicMock(side_effect=install_host)
        p.r, p.plan = None, None  # A host install gets every pointer from the receiver.
        p._install(7, *p._collect_route_views(7))
        p.install_host_routing.assert_called_once()
        arrays = [SimpleNamespace(address=2**40 + source * 4096, capacity=160) for source in range(16)]
        p.device_buffers = MagicMock()
        p.session.device_index_array = arrays.__getitem__
        p._bind_device_indices()
        p.device_buffers.bind_benchmark_index_arrays.assert_called_once_with(arrays, 8, 160)
        def install_direct(handle, epoch, ptr, local, device):
            install_host(handle, epoch, ptr, local)
            slots = C.cast(device, C.POINTER(backend.BenchmarkDeviceIndices)).contents
            self.assertEqual(slots.struct_size, C.sizeof(backend.BenchmarkDeviceIndices))
            self.assertEqual((slots.num_sources, slots.capacity_per_source), (16, 160))
            self.assertEqual(slots.indices[:16], [array.address for array in arrays])
            return 0
        p.install_device_indices = MagicMock(side_effect=install_direct)
        p._install(7, *p._collect_route_views(7))
        p.install_device_indices.assert_called_once()
        p.install_host_routing.assert_called_once()
        p.source_snapshot_view = MagicMock(return_value=-1)
        def check(status):
            if status:
                raise RuntimeError("failed receiver view")
        p.session.check = check
        with self.assertRaisesRegex(RuntimeError, "failed receiver view"):
            p._collect_route_views(8)
        p.install_host_routing.assert_called_once()
        p.install_device_indices.assert_called_once()

    def test_batched_handoff_reuses_descriptors_and_stops_on_rejected_epoch(self):
        p = self.provider()
        p.r = SimpleNamespace(data_ptr=lambda: 2**40)
        p.plan, p.stream = object(), MagicMock()
        p._generate, p._barrier = MagicMock(), MagicMock()
        p.session = MagicMock()
        p.session.lib.rme2_enable_source_snapshot.return_value = 0
        def check(status):
            if status:
                raise RuntimeError("rejected exchange epoch")
        p.session.check = check
        buffers = []
        def collect(handle, epoch, sources, capacity, routing, host):
            self.assertEqual((handle, capacity), (p.session.handle, 16))
            self.assertEqual(routing._obj.struct_size, C.sizeof(backend.BenchmarkRouting))
            self.assertEqual(host._obj.struct_size, C.sizeof(backend.BenchmarkHostRoute))
            buffers.append((C.addressof(sources), C.addressof(routing._obj), C.addressof(host._obj)))
            if epoch == 3:
                return -1
            live = 2 - epoch  # Second iteration has an empty source.
            sources[15].count = live
            routing._obj.sources = sources
            host._obj.packed_count = live
            return 0
        p.session.lib.rme2_benchmark_route_views.side_effect = collect
        def install(handle, iteration, routing, host, *device):
            self.assertEqual(handle, p.handle)
            self.assertEqual(routing._obj.sources[15].count, 1 - iteration)
            self.assertEqual(host._obj.packed_count, 1 - iteration)
            if device:
                self.assertIs(device[0]._obj, p.device_indices)
            return 0
        p.install_host_routing = MagicMock(side_effect=install)
        p.install_device_indices = MagicMock(side_effect=install)
        p._enable_source_snapshot()
        self.assertEqual(p.batched_route_view.argtypes,
                         [C.c_void_p, C.c_uint64, C.POINTER(backend.BenchmarkSource), C.c_int,
                          C.POINTER(backend.BenchmarkRouting), C.POINTER(backend.BenchmarkHostRoute)])
        p.prepare(0, compute_extents=False)
        self.assertEqual(p.last_stats["route_view_mode"], "batched")
        p.device_indices = backend.BenchmarkDeviceIndices()
        p.prepare(1, compute_extents=False)
        with self.assertRaisesRegex(RuntimeError, "rejected exchange epoch"):
            p.prepare(2, compute_extents=False)
        self.assertTrue(p.failed)
        self.assertEqual(p.next_iteration, 2)
        self.assertEqual([call.args[1] for call in p.batched_route_view.call_args_list], [1, 2, 3])
        self.assertEqual(len(set(buffers)), 1)
        p.session.lib.rme2_view.assert_not_called()
        p.session.lib.rme2_x3_x4_view.assert_not_called()
        p.session.lib.rme2_source_snapshot_view.assert_not_called()
        p.install_host_routing.assert_called_once()
        p.install_device_indices.assert_called_once()

    def test_index_destination_agrees_before_enabling_the_exchange(self):
        for local_payload, local_exchange, peer, expected in (
                (False, True, True, False), (True, False, True, False),
                (True, True, False, False), (True, True, True, True)):
            with self.subTest(local_payload=local_payload, local_exchange=local_exchange, peer=peer):
                p = self.provider()
                p.install_device_indices = MagicMock() if local_payload else None
                p.session = MagicMock()
                p.session.supports_device_indices.return_value = local_exchange
                p._all = lambda capable: [capable] + [peer] * 15
                p._setup_step = lambda operation, work: work()
                self.assertIs(p._enable_device_indices(), expected)
                self.assertEqual(p.session.enable_device_indices.call_count, int(expected))

    def test_weight_slots_require_support_across_both_libraries_and_every_rank(self):
        size = C.sizeof(backend.BenchmarkDeviceWeights)
        for reported_size, exchange, peer, expected in (
                (None, True, 2, 1), (size - 1, True, 2, 1), (size, False, 2, 1),
                (size, True, True, 1), (size, True, 0, 0), (size, True, 2, 2)):
            with self.subTest(size=reported_size, exchange=exchange, peer=peer):
                p = self.provider()
                p.weighted = True
                p.session, p.install_device_indices, p.library = MagicMock(), MagicMock(), SimpleNamespace()
                p.session.supports_device_weights.return_value = exchange
                if reported_size is not None:
                    p.library.rdma_proxy_benchmark_device_weights_descriptor_size = MagicMock(return_value=reported_size)
                p._all = MagicMock(side_effect=lambda level: [level] * 15 + [peer])
                p._setup_step = lambda operation, work: work()
                self.assertEqual(p._enable_device_indices(), expected > 0)
                p._all.assert_called_once()
                self.assertEqual(p.direct_weights, expected == 2)
                self.assertEqual(p.session.enable_device_indices_and_weights.call_count, int(expected == 2))
                self.assertEqual(p.session.enable_device_indices.call_count, int(expected == 1))

    def test_direct_weight_handoff_preserves_global_source_order(self):
        p = self.provider()
        p.weighted = p.direct_weights = True
        p.session, p.device_buffers = MagicMock(), MagicMock()
        indices = [SimpleNamespace(address=0x10000 + s * 4096) for s in range(16)]
        weights = [SimpleNamespace(address=0x30000 + s * 4096) for s in range(16)]
        p.session.device_index_array.side_effect = indices.__getitem__
        p.session.device_weight_array.side_effect = weights.__getitem__
        p._bind_device_indices()
        p.device_buffers.bind_benchmark_index_arrays.assert_called_once_with(indices, 8, 160, weights)
        slots = p.device_indices
        self.assertEqual((slots.struct_size, slots.num_sources, slots.capacity_per_source),
                         (C.sizeof(backend.BenchmarkDeviceWeights), 16, 160))
        self.assertEqual(slots.indices[:16], [slot.address for slot in indices])
        self.assertEqual(slots.weights[:16], [slot.address for slot in weights])

    def test_borrowed_install_requires_both_native_entry_points(self):
        for has_install in (False, True):
            for has_retire in (False, True):
                with self.subTest(has_install=has_install, has_retire=has_retire):
                    p = self.provider()
                    lib = p.library = SimpleNamespace(rdma_proxy_get_benchmark_routing_config=MagicMock(),
                                                      rdma_proxy_get_routing_extents=MagicMock(),
                                                      rdma_proxy_install_borrowed_benchmark_host_routing=MagicMock(),
                                                      rdma_proxy_install_benchmark_routing=MagicMock())
                    if has_install:
                        lib.rdma_proxy_install_borrowed_benchmark_routing = MagicMock()
                    if has_retire:
                        lib.rdma_proxy_retire_borrowed_benchmark_routing = MagicMock()
                    p._bind()
                    if has_install and has_retire:
                        self.assertIs(p.install_routing, lib.rdma_proxy_install_borrowed_benchmark_routing)
                        self.assertIs(p.retire_routing, lib.rdma_proxy_retire_borrowed_benchmark_routing)
                        self.assertIs(p.install_host_routing, lib.rdma_proxy_install_borrowed_benchmark_host_routing)
                    else:
                        self.assertIs(p.install_routing, lib.rdma_proxy_install_benchmark_routing)
                        self.assertIsNone(p.retire_routing)
                        self.assertIsNone(p.install_host_routing)

    def test_outgoing_route_views_require_retirement_and_take_precedence_over_host_copy(self):
        p = self.provider()
        lib = p.library = SimpleNamespace(
            rdma_proxy_get_benchmark_routing_config=MagicMock(), rdma_proxy_get_routing_extents=MagicMock(),
            rdma_proxy_install_benchmark_routing=MagicMock(), rdma_proxy_install_borrowed_benchmark_routing=MagicMock(),
            rdma_proxy_install_borrowed_benchmark_route_views=MagicMock(),
            rdma_proxy_install_borrowed_benchmark_host_routing=MagicMock())
        p._bind()
        self.assertIsNone(p.install_host_routing)
        self.assertFalse(p.borrow_source_route)
        lib.rdma_proxy_retire_borrowed_benchmark_routing = MagicMock()
        p._bind()
        self.assertIs(p.install_host_routing, lib.rdma_proxy_install_borrowed_benchmark_route_views)
        self.assertTrue(p.borrow_source_route)
        self.assertEqual(p.install_host_routing.argtypes, [
            C.c_void_p, C.c_uint64, C.POINTER(backend.BenchmarkRouting), C.POINTER(backend.BenchmarkHostRoute)])
        lib.rdma_proxy_install_borrowed_benchmark_device_indices = MagicMock()
        p._bind(concurrent_compute=True)
        self.assertIs(p.install_device_indices, lib.rdma_proxy_install_borrowed_benchmark_device_indices)
        lib.rdma_proxy_install_benchmark_device_indices_for_compute = MagicMock()
        p._bind()
        self.assertIs(p.install_device_indices, lib.rdma_proxy_install_borrowed_benchmark_device_indices)
        p._bind(concurrent_compute=True)
        self.assertIs(p.install_device_indices, lib.rdma_proxy_install_benchmark_device_indices_for_compute)
        self.assertEqual(p.install_device_indices.argtypes, [
            C.c_void_p, C.c_uint64, C.POINTER(backend.BenchmarkRouting), C.POINTER(backend.BenchmarkHostRoute),
            C.POINTER(backend.BenchmarkDeviceIndices)])
        p.wait_metadata = MagicMock()
        p.device_indices = backend.BenchmarkDeviceIndices()
        lib.rdma_proxy_install_benchmark_before_staging = MagicMock()
        p._bind(concurrent_compute=True)
        self.assertFalse(p.supports_metadata_before_staging)
        lib.rdma_proxy_complete_benchmark_staging = MagicMock()
        p._bind(concurrent_compute=True)
        self.assertTrue(p.supports_metadata_before_staging)
        self.assertEqual(p.install_before_staging.argtypes, p.install_device_indices.argtypes)
        self.assertEqual(p.complete_staging.argtypes, [C.c_void_p, C.c_uint64])
        self.assertIsNone(p.start_local_forwarding)
        lib.rdma_proxy_start_benchmark_local_forwarding = MagicMock()
        p._bind(concurrent_compute=True)
        self.assertEqual(p.start_local_forwarding.argtypes, [C.c_void_p, C.c_uint64, C.POINTER(backend.BenchmarkLocalStaging)])
        p.wait_metadata = None
        self.assertFalse(p.supports_metadata_before_staging)
        del lib.rdma_proxy_install_borrowed_benchmark_route_views
        p._bind()
        self.assertIs(p.install_host_routing, lib.rdma_proxy_install_borrowed_benchmark_host_routing)
        self.assertFalse(p.borrow_source_route)

    def test_epoch_waits_for_reuse_then_returns_local_installed_extents(self):
        p = self.provider()
        events = []
        p.plan = object()
        p._generate = lambda i: events.append(("R", i))
        p._barrier = lambda: events.append("world")
        def collect(i):
            events.append(("views", i))
            return "routing", "host"
        p._collect_route_views = collect
        p._install = lambda i, record, host: events.append(("install", i, record, host))
        p.stream = SimpleNamespace(synchronize=lambda: events.append("R complete"))
        def wait():
            events.append("rme2 complete")
            return {"metadata_gpu_ms": 0.125}
        p.session = SimpleNamespace(submit=lambda i, plan, stream: events.append(("rme2", i)), wait=wait)
        def extents(handle, n, r):
            events.append("query extents")
            C.cast(n, C.POINTER(C.c_uint64))[0] = 18
            C.cast(r, C.POINTER(C.c_uint64))[0] = 4
            return 0
        p.library = SimpleNamespace(rdma_proxy_get_routing_extents=extents)
        def retire(handle, iteration):
            events.append(("retire", handle, iteration))
            return 0
        p.retire_routing = retire
        p.exchange_metadata_reuse = lambda h, i: events.append(("peer", h, i)) or 0
        with patch.object(backend.time, "perf_counter_ns", side_effect=[100, 130, 145, 190, 197, 215]):
            self.assertEqual(p.prepare(0), ((18, 4), 115))
        self.assertEqual(events, [("R", 0), "R complete", "world", ("rme2", 1),
                                  "rme2 complete", ("views", 0), ("install", 0, "routing", "host"), "query extents"])
        self.assertEqual(p.last_stats["r_ready_ns"], 130)
        self.assertEqual(p.last_stats["exchange_staging_elapsed_ns"], 45)
        self.assertNotIn("exchange_metadata_elapsed_ns", p.last_stats)
        self.assertEqual(p.last_stats["install_elapsed_ns"], 25)
        self.assertEqual(p.last_stats["view_collection_elapsed_ns"], 7)
        self.assertEqual(p.last_stats["route_view_mode"], "per_source")
        self.assertEqual(p.last_stats["r_ready_to_install_elapsed_ns"], 85)
        self.assertEqual(p.last_stats["reuse_barrier_ns"], 15)
        self.assertEqual(p.last_stats["reuse_barrier"], "gloo")
        self.assertEqual(p.last_stats["retire_elapsed_ns"], 0)
        self.assertEqual(p.last_stats["release_barrier_ns"], 0)
        self.assertEqual(p.last_stats["rme2_stats"]["metadata_gpu_ms"], 0.125)
        self.assertEqual(p.last_stats["source_route_storage"], "copied")
        self.assertEqual(p.last_stats["a_idx_storage"], "host_upload")
        self.assertEqual(p.last_stats["route_weight_storage"], "unweighted")
        with self.assertRaisesRegex(RuntimeError, "consecutive"):
            p.prepare(0)
        events.clear()
        p.borrow_source_route = True
        p.source_snapshot_view = MagicMock()
        p.device_indices = backend.BenchmarkDeviceIndices()
        p.torch = MagicMock()
        scope = p.torch.cuda.nvtx.range.return_value
        scope.__enter__.side_effect = lambda: events.append("range begin")
        scope.__exit__.side_effect = lambda *args: events.append("range end")
        with patch.object(backend.time, "perf_counter_ns", side_effect=[220, 235, 240, 250, 272, 275, 292]):
            self.assertEqual(p.prepare(1, trace_route_views=True, on_exchange_submitted=lambda: events.append("queue")),
                             ((18, 4), 72))
        self.assertEqual(events, [("R", 1), "R complete", ("retire", 3, 0), ("peer", 3, 1), ("rme2", 2),
                                  "queue", "rme2 complete", "range begin", ("views", 1), "range end",
                                  ("install", 1, "routing", "host"), "query extents"])
        p.torch.cuda.nvtx.range.assert_called_once_with("meon/metadata/collect_route_views")
        self.assertEqual(p.last_stats["view_collection_elapsed_ns"], 3)
        self.assertEqual(p.last_stats["retire_elapsed_ns"], 5)
        self.assertEqual(p.last_stats["reuse_barrier_ns"], 10)
        self.assertEqual(p.last_stats["reuse_barrier"], "peer_tcp")
        self.assertEqual(p.last_stats["release_barrier_ns"], 0)
        self.assertEqual(p.last_stats["source_route_storage"], "borrowed")
        self.assertEqual(p.last_stats["a_idx_storage"], "exchange_device")

    def test_first_split_requires_agreement_and_uses_epoch_one_without_retirement(self):
        p = self.provider()
        p.rank, p.plan, p.stream, p.session = 0, object(), MagicMock(), MagicMock()
        p.wait_metadata = p.install_before_staging = p.complete_staging = MagicMock(return_value=0)
        p.device_indices = backend.BenchmarkDeviceIndices()
        def reserve(handle, flag):
            flag._obj.value = 1
            return 0
        p.library = SimpleNamespace(rdma_proxy_reserve_benchmark_compute=MagicMock(side_effect=reserve),
                                    rdma_proxy_get_routing_extents=MagicMock(return_value=0))
        p.session.lib.rme2_supports_initial_local_forwarding.return_value = 1
        p.install_device_indices = p.install_before_staging
        p._all = MagicMock(side_effect=lambda level: [level, 1 if level is not None else None])
        self.assertTrue(p._enable_device_indices())
        self.assertFalse(p.reserve_first_compute(True))
        p._all.assert_any_call(3)
        self.assertEqual(p._all.call_count, 2)  # Capability and slot setup only.
        p._all = lambda value: [value] * 16
        self.assertTrue(p._enable_device_indices())
        self.assertTrue(p.first_compute_supported)
        p._all = lambda vote: [vote, False]
        self.assertFalse(p.reserve_first_compute(True))
        p.library.rdma_proxy_reserve_benchmark_compute.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "early metadata"):
            p.prepare(0, split_staging_wait=True)
        p._all = lambda vote: [vote, vote]
        self.assertTrue(p.reserve_first_compute(True))
        p._generate, p._barrier = MagicMock(), MagicMock()
        p.retire_routing = p.exchange_metadata_reuse = MagicMock()
        p._collect_route_views = lambda epoch: (backend.BenchmarkRouting(), backend.BenchmarkHostRoute())
        p.native_forwarding_submit = MagicMock()
        p.prepare(0, split_staging_wait=True)
        p._generate.assert_called_once_with(0)
        p.native_forwarding_submit.assert_called_once_with(1, p.plan, p.stream)
        p._barrier.assert_called_once_with()
        p.retire_routing.assert_not_called()
        self.assertEqual(p.next_iteration, 1)
        self.assertEqual(p.last_stats["local_forwarding_handoff"], "exchange_worker")

    def test_remote_submitter_warmup_failure_stops_first_iteration_setup(self):
        p = self.provider()
        p.first_compute_supported = True
        p.device_indices = p.wait_metadata = p.install_before_staging = object()

        def reserve(handle, flag):
            flag._obj.value = 1
            return 0

        p.library = SimpleNamespace(rdma_proxy_reserve_benchmark_compute=MagicMock(side_effect=reserve))
        p._all = MagicMock(side_effect=[[True] * 16, [0] * 15 + ["rank 15: NVLink setup query failed"]])
        with self.assertRaisesRegex(RuntimeError, "rank 15: NVLink setup query failed"):
            p.reserve_first_compute(True)
        self.assertFalse(p.first_compute_reserved)
        self.assertEqual(p.next_iteration, 0)

    def test_prepared_iterations_negotiate_readiness_and_retire_each_own_route(self):
        for peer_level, peer_tcp, weighted in itertools.product((3, 4), (False, True), (False, True)):
            with self.subTest(level=peer_level, peer_tcp=peer_tcp, weighted=weighted):
                p = self.provider()
                events = []
                p.weighted = weighted
                p.rank, p.plan, p.stream, p.session = 0, object(), MagicMock(), MagicMock()
                p.device_indices = backend.BenchmarkDeviceIndices()
                p.wait_metadata = p.install_before_staging = p.complete_staging = MagicMock(return_value=0)
                p.install_device_indices = p.install_before_staging
                record = backend.BenchmarkWeightedRouting() if weighted else backend.BenchmarkRouting()
                p._collect_route_views = lambda i: (record, backend.BenchmarkHostRoute())
                def reserve(handle, flag):
                    flag._obj.value = 1
                    return 0
                p.library = SimpleNamespace(
                    rdma_proxy_reserve_benchmark_compute=MagicMock(side_effect=reserve),
                    rdma_proxy_benchmark_device_weights_descriptor_size=MagicMock(
                        return_value=C.sizeof(backend.BenchmarkDeviceWeights)),
                    rdma_proxy_exchange_benchmark_metadata_ready=MagicMock(
                        side_effect=lambda h, i: events.append(("ready", i)) or 0),
                    rdma_proxy_get_routing_extents=MagicMock(return_value=0))
                p._all = MagicMock(side_effect=lambda value: [value] * 15 + [peer_level if value == 4 else value])
                self.assertTrue(p._enable_device_indices())
                p._all.assert_any_call(4)
                self.assertTrue(p.reserve_first_compute(True))
                p._all.reset_mock()
                p._generate = lambda i: events.append(("generate", i))
                p._barrier = lambda: events.append("gloo")
                p.native_forwarding_submit = lambda seq, plan, stream: events.append(("submit", seq))
                p.retire_routing = lambda h, i: events.append(("retire", i)) or 0
                if peer_tcp:
                    p.exchange_metadata_reuse = lambda h, i: events.append(("legacy", i)) or 0
                uniform = p.begin_prepared_iterations(lambda: events.append("startup"))
                self.assertEqual(uniform, peer_level == 4)
                self.assertEqual(p._all.call_count, int(uniform))
                expected = ["startup"] if uniform else []
                for i in range(5):
                    p.prepare(i, split_staging_wait=True)
                    expected.append(("generate", i))
                    if i and not uniform:
                        expected.append(("retire", i - 1))
                    if peer_tcp and (uniform or i):
                        expected.append(("ready" if uniform else "legacy", i))
                    else:
                        expected.append("gloo")
                    expected.append(("submit", i + 1))
                    self.assertEqual(p.last_stats["reuse_barrier"], "peer_tcp" if peer_tcp and (uniform or i) else "gloo")
                    if uniform:
                        with self.assertRaisesRegex(RuntimeError, "retire the completed"):
                            p.prepare(i + 1, split_staging_wait=True)
                        p.retire_completed(i)
                        expected.append(("retire", i))
                        with self.assertRaisesRegex(RuntimeError, "live route"):
                            p.retire_completed(i)
                self.assertEqual(events, expected)

    def test_failed_tail_retirement_prevents_next_generation(self):
        p = self.provider()
        p.uniform_iterations = True
        p._pending_retirement, p.next_iteration = 0, 1
        p.library = SimpleNamespace(rdma_proxy_last_error=lambda: b"reader failed")
        p.retire_routing = MagicMock(return_value=-1)
        p._generate = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "reader failed"):
            p.retire_completed(0)
        with self.assertRaisesRegex(RuntimeError, "active session"):
            p.prepare(1)
        self.assertEqual(p._pending_retirement, 0)
        p._generate.assert_not_called()

    def test_early_metadata_releases_staging_with_or_without_an_extents_callback(self):
        failures = (None, "metadata", "forward", "views", "install", "staging", "release")
        modes = ("none", "caller", "exchange_worker")
        for callback, handoff, failure in itertools.product((False, True), modes, failures):
            if failure == "forward" and handoff != "caller":
                continue
            with self.subTest(callback=callback, handoff=handoff, failure=failure), patch.object(backend, "_RETAINED", []):
                p = self.provider()
                events = []
                def step(name):
                    events.append(name)
                    if name == failure:
                        raise RuntimeError(name)
                    return 0

                p.next_iteration, p.plan = 1, object()
                p._generate = p._barrier = MagicMock()
                p.stream = MagicMock()
                p.device_indices = backend.BenchmarkDeviceIndices()
                counters = SimpleNamespace(as_dict=lambda: step("stats") or {"native_ms": 1.0})
                p.session = SimpleNamespace(handle=123, submit=MagicMock(), check=lambda status: self.assertEqual(status, 0),
                                            wait_stats=lambda: step("staging") or counters)
                record, host = backend.BenchmarkRouting(), backend.BenchmarkHostRoute()
                p._collect_route_views = lambda epoch: step("views") or (record, host)
                p._install = MagicMock(side_effect=AssertionError("used post-staging installer"))
                def wait_metadata(handle, sequence):
                    self.assertEqual((handle, sequence), (123, 2))
                    return step("metadata")
                def install(handle, epoch, r, h, slots):
                    self.assertEqual((handle, epoch, r._obj, h._obj, slots._obj), (p.handle, 1, record, host, p.device_indices))
                    return step("install")
                def extents(handle, indices, table):
                    indices._obj.value, table._obj.value = 42, 7
                    return step("extents")
                def release(handle, epoch):
                    self.assertEqual((handle, epoch), (p.handle, 1))
                    return step("release")
                def bind(live):
                    self.assertEqual(live, (42, 7))
                    step("bind")
                p.wait_metadata, p.install_before_staging, p.complete_staging = wait_metadata, install, release
                if handoff == "caller":
                    def wait_local(handle, sequence, output):
                        output._obj.epoch = sequence
                        output._obj.staging_event = 0xCAFE
                        return wait_metadata(handle, sequence)
                    def start_local(handle, epoch, staging):
                        self.assertEqual((handle, epoch, staging._obj.epoch, staging._obj.staging_event),
                                         (p.handle, 1, 2, 0xCAFE))
                        return step("forward")
                    p.wait_local_staging, p.start_local_forwarding = wait_local, start_local
                    p.wait_metadata = MagicMock(side_effect=AssertionError("legacy wait"))
                p.library = SimpleNamespace(rdma_proxy_get_routing_extents=extents, rdma_proxy_last_error=MagicMock())
                if handoff == "exchange_worker":
                    if callback:
                        p.wait_local_staging = MagicMock(side_effect=AssertionError("duplicate staging wait"))
                    p.start_local_forwarding = MagicMock(side_effect=AssertionError("duplicate forwarding request"))
                    p.session.lib = MagicMock()
                    p.session.lib.rme2_abort.return_value = 0
                    p.enable_native_forwarding()
                options = {"on_metadata_installed": bind} if callback else {"split_staging_wait": True}
                expected = ["metadata", "views", "install", "extents"]
                if handoff == "caller":
                    expected.insert(1, "forward")
                if callback:
                    p.torch = MagicMock()
                    p.torch.cuda.nvtx.mark.side_effect = step
                    options["trace_route_views"] = True
                    expected.insert(1, "meon/metadata/ready")
                    expected.append("bind")
                expected.extend(("staging", "release"))
                if failure:
                    with self.assertRaisesRegex(RuntimeError, failure):
                        p.prepare(1, **options)
                    self.assertTrue(p.failed)
                    self.assertEqual(p.next_iteration, 1)
                    self.assertEqual(events, expected[:expected.index(failure) + 1])
                    self.assertEqual(p.last_stats, {})
                else:
                    with patch.object(backend.time, "perf_counter_ns", side_effect=(10, 20, 30, 40, 45, 60, 80, 90)):
                        self.assertEqual(p.prepare(1, **options), ((42, 7), 80))
                    self.assertEqual(events, expected)
                    stats = p.last_stats
                    self.assertTrue(stats["metadata_before_staging"])
                    self.assertEqual(stats["exchange_metadata_elapsed_ns"], 10)
                    self.assertEqual(stats["exchange_staging_elapsed_ns"], 50)
                    self.assertEqual(stats["install_elapsed_ns"], 20)
                    self.assertEqual(stats["rme2_stats"], {"native_ms": 1.0})
                    self.assertEqual(stats["local_forwarding_handoff"], handoff)
                    self.assertIs(p.last_stats, stats)
                    self.assertEqual(events, [*expected, "stats"])
                    self.assertEqual(p.next_iteration, 2)
                if handoff == "exchange_worker":
                    p.session.submit.assert_called_once_with(2, p.plan, p.stream, local_forwarding=(
                        p.handle, p.start_local_forwarding, p.library.rdma_proxy_last_error))
                    if failure:
                        p.session.lib.rme2_abort.assert_called_once_with(p.session.handle)
                        self.assertIn(p, backend._RETAINED)
                    else:
                        p.session.lib.rme2_abort.assert_not_called()
                else:
                    p.session.submit.assert_called_once_with(2, p.plan, p.stream)

    def test_native_forwarding_requires_the_optional_submit_and_abort_symbols(self):
        for missing in ("rme2_submit_with_local_forwarding", "rme2_abort"):
            with self.subTest(missing=missing):
                p = self.provider()
                p.wait_metadata = p.start_local_forwarding = p.install_before_staging = MagicMock()
                p.device_indices = backend.BenchmarkDeviceIndices()
                p.session = MagicMock()
                delattr(p.session.lib, missing)
                p.enable_native_forwarding()
                self.assertIsNone(p.native_forwarding_submit)

    def test_interrupted_submission_joins_native_forwarding_before_unwinding(self):
        p = self.provider()
        p.next_iteration, p.plan = 1, object()
        p._generate = p._barrier = MagicMock()
        p.stream, p.session = MagicMock(), MagicMock()
        p.exposed = p.connected = True
        p.wait_metadata = p.install_before_staging = MagicMock()
        p.device_indices = backend.BenchmarkDeviceIndices()
        p.native_forwarding_submit = MagicMock()
        with patch.object(backend, "_RETAINED", []):
            with self.assertRaises(KeyboardInterrupt):
                p.prepare(1, split_staging_wait=True, on_exchange_submitted=MagicMock(side_effect=KeyboardInterrupt))
            p.native_forwarding_submit.assert_called_once_with(2, p.plan, p.stream)
            p.session.lib.rme2_abort.assert_called_once_with(p.session.handle)
            self.assertIn(p, backend._RETAINED)
            p.close(clean=False)
            p.session.lib.rme2_abort.assert_called_once()
            p.wait_metadata.assert_not_called()

    def test_split_statistics_belong_to_the_last_successful_epoch(self):
        p = self.provider()
        p.weighted = True
        p.next_iteration, p.plan = 1, object()
        p._generate, p._barrier, p.stream = MagicMock(), MagicMock(), MagicMock()
        p.device_indices = backend.BenchmarkDeviceIndices()
        p._collect_route_views = lambda epoch: (backend.BenchmarkRouting(), backend.BenchmarkHostRoute())
        p.library = SimpleNamespace(rdma_proxy_get_routing_extents=lambda *args: 0)
        p.wait_metadata = p.install_before_staging = lambda *args: 0
        p.complete_staging = lambda handle, epoch: 0
        counters = [MagicMock() for _ in range(3)]
        for epoch, record in enumerate(counters, 1):
            record.as_dict.return_value = {"sequence": epoch}
        p.session = SimpleNamespace(handle=123, submit=MagicMock(), check=MagicMock(),
                                    wait_stats=MagicMock(side_effect=counters))
        p.prepare(1, split_staging_wait=True)
        first = p.last_stats
        p.batched_route_view = p.source_snapshot_view = object()
        p.borrow_source_route = True
        p.direct_weights = True
        p.prepare(2, split_staging_wait=True)  # Leave epoch 2 unformatted across a failed release.
        p.batched_route_view = p.source_snapshot_view = None
        p.borrow_source_route = False
        p.complete_staging = MagicMock(side_effect=RuntimeError("release failed"))
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            p.prepare(3, split_staging_wait=True)
        counters[1].as_dict.assert_not_called()
        second = p.last_stats
        self.assertEqual((first["rme2_stats"], second["rme2_stats"]), ({"sequence": 1}, {"sequence": 2}))
        self.assertEqual((first["route_view_mode"], second["route_view_mode"]), ("per_source", "batched"))
        self.assertEqual((first["source_route_storage"], second["source_route_storage"]), ("copied", "borrowed"))
        self.assertEqual((first["route_weight_storage"], second["route_weight_storage"]), ("host_upload", "exchange_device"))
        self.assertIs(p.last_stats, second)
        counters[0].as_dict.assert_called_once_with()
        counters[1].as_dict.assert_called_once_with()
        counters[2].as_dict.assert_not_called()

    def test_failed_retirement_prevents_reuse(self):
        p = self.provider()
        p.next_iteration = 1
        p._generate, p.stream, p._barrier, p.session = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        p.retire_routing = MagicMock(return_value=-1)
        p.exchange_metadata_reuse = MagicMock()
        p.library = SimpleNamespace(rdma_proxy_last_error=lambda: b"payload still active")
        with self.assertRaisesRegex(RuntimeError, "payload still active"):
            p.prepare(1)
        p.retire_routing.assert_called_once_with(p.handle, 0)
        p.exchange_metadata_reuse.assert_not_called()
        p._barrier.assert_not_called()
        p.session.submit.assert_not_called()
        self.assertTrue(p.failed)

    def test_failed_metadata_reuse_stops_before_graph_submission(self):
        for epoch in (0, 1):
            with self.subTest(epoch=epoch):
                p = self.provider()
                p.next_iteration, p.uniform_iterations = epoch, epoch == 0
                p._generate, p.stream, p._barrier, p.session = MagicMock(), MagicMock(), MagicMock(), MagicMock()
                p.retire_routing = MagicMock(return_value=0)
                p.exchange_metadata_reuse = MagicMock(return_value=-1)
                p.library = SimpleNamespace(rdma_proxy_last_error=lambda: b"unexpected peer marker")
                with self.assertRaisesRegex(RuntimeError, "unexpected peer marker"):
                    p.prepare(epoch)
                if epoch:
                    p.retire_routing.assert_called_once_with(p.handle, 0)
                else:
                    p.retire_routing.assert_not_called()
                p.exchange_metadata_reuse.assert_called_once_with(p.handle, epoch)
                p._barrier.assert_not_called()
                p.session.submit.assert_not_called()
                self.assertEqual(p.next_iteration, epoch)
                with self.assertRaisesRegex(RuntimeError, "active session"):
                    p.prepare(epoch)

    def test_failed_install_does_not_query_extents_or_advance_epoch(self):
        p = self.provider()
        p.plan, p.stream, p.session, p.library = object(), MagicMock(), MagicMock(), MagicMock()
        p._generate, p._barrier = MagicMock(), MagicMock()
        p._collect_route_views = MagicMock(return_value=(object(), None))
        p._install = MagicMock(side_effect=RuntimeError("bad route"))
        with self.assertRaisesRegex(RuntimeError, "bad route"):
            p.prepare(0)
        p._barrier.assert_called_once_with()
        p.session.wait.assert_called_once_with()
        p.library.rdma_proxy_get_routing_extents.assert_not_called()
        self.assertTrue(p.failed)
        self.assertEqual(p.next_iteration, 0)
        with self.assertRaisesRegex(RuntimeError, "active session"):
            p.prepare(0)

    def test_borrowed_default_group_survives_clean_disconnect(self):
        p = self.provider()
        dist = MagicMock()
        dist.is_initialized.return_value = True
        dist.get_world_size.return_value = 16
        dist.get_rank.return_value = 9
        p._open_group(dist)
        self.assertEqual((p.node, p.local), (1, 1))
        dist.init_process_group.assert_not_called()
        self.assertIs(p.group, dist.new_group.return_value)
        events = []
        p._barrier = lambda: events.append("world")
        p.session = SimpleNamespace(disconnect=lambda: events.append("disconnect"), close=lambda: events.append("free"))
        p.connected = p.exposed = True
        p.close()
        p.close()
        self.assertEqual(events, ["world", "disconnect", "world", "free"])
        dist.destroy_process_group.assert_called_once_with(dist.new_group.return_value)

    def test_embedded_mode_vote_includes_every_rank_and_cleans_up_partial_setup(self):
        for local, peer, error in ((True, True, None), (False, False, None),
                                   (True, False, "agree"), (False, None, "bool"), (1, True, "bool")):
            with self.subTest(local=local, peer=peer):
                p = self.provider()
                dist = MagicMock()
                p.torch = SimpleNamespace(distributed=dist)
                dist.is_initialized.return_value = True
                dist.get_world_size.return_value = 16
                dist.get_rank.return_value = 3
                def gather(out, value, group):
                    out[:] = [value] * 15 + [peer]
                dist.all_gather_object.side_effect = gather
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        p.agree_backward_mode(local)
                else:
                    p.agree_backward_mode(local)
                    self.assertIs(p.score_slots, local)
                p.close(clean=False)
                dist.destroy_process_group.assert_called_once_with(dist.new_group.return_value)

    def test_forward_only_metadata_connect_allocates_weights_without_score_slots(self):
        for nodes in (1, 2):
            self.check_connect(nodes)

    def check_connect(self, nodes):
        p = self.provider()
        p.config.num_nodes = nodes
        p.node = p.local = p.rank = 0
        p.config.rdma_device_name = b"test-nic" if nodes == 2 else b""
        p.library = SimpleNamespace(_name="libproxy.so")
        p.torch, p.dist, p.group, p.device_buffers = MagicMock(), MagicMock(), object(), MagicMock()
        p.torch.cuda.device_count.return_value = 8
        p.torch.cuda.get_device_capability.return_value = (9, 0)
        payload = SimpleNamespace(shape=(20, 16), dtype="bf16")
        p.device_buffers.benchmark_staging_buffers.return_value = (payload, payload)
        p.dist.get_world_size.return_value = nodes * 8
        p._all = lambda value: [value] * (nodes * 8)
        p._enable_device_indices = MagicMock(return_value=False)
        p._capture_and_negotiate_reuse = MagicMock()
        p.caller_inputs = p.weighted = True
        module = MagicMock()
        with patch.object(backend, "_load_module", return_value=module):
            p.connect(True)
        p.dist.new_group.assert_not_called()
        self.assertEqual(module.Proxy.call_args.kwargs["nodes"], nodes)
        self.assertEqual(len(p.session.connect.call_args.args[0]), 8)
        self.assertEqual(p.session.rdma_init.call_count, nodes - 1)
        self.assertEqual(p.session.rdma_connect.call_count, nodes - 1)
        self.assertNotIn("expert_slots", module.Proxy.call_args.kwargs)
        self.assertEqual(len(module.Proxy.call_args.kwargs["weights"]), 2)
        self.assertEqual([call.args[0] for call in p.torch.empty.call_args_list], [(20, 8), 160])

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("8", "16"), "requires eight or sixteen torchrun ranks")
    def test_mode_disagreement_across_same_index_pairs_on_gloo(self):
        import torch
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        # Every same-index inter-node pair agrees. The full set of ranks differs.
        even = dist.get_rank() % 2 == 0
        for enabled, fixed, epochs in ((even, False, False), (False, even, False),
                                       (True, False, even), (True, even, True)):
            p = self.provider()
            p.torch = torch
            try:
                with self.assertRaisesRegex(ValueError, "all ranks must agree on enable_backward.*fixed_order"):
                    p.agree_backward_mode(enabled, fixed_order=fixed, epoch_receivers=epochs)
            finally:
                p.close(clean=False)
            dist.barrier()  # The application's default group survives the rejected setup.

    def test_communication_only_installs_epoch_without_querying_compute_extents(self):
        p = self.provider()
        p.native_forwarding_submit = MagicMock(side_effect=AssertionError("unsplit exchange armed forwarding"))
        p.plan, p.stream, p.session, p.library = object(), MagicMock(), MagicMock(), MagicMock()
        p._generate, p._barrier, p._install = MagicMock(), MagicMock(), MagicMock()
        record = object()
        p._collect_route_views = MagicMock(return_value=(record, None))
        extents, elapsed = p.prepare(0, compute_extents=False)
        self.assertIsNone(extents)
        self.assertGreaterEqual(elapsed, 0)
        p._barrier.assert_called_once_with()
        self.assertEqual(p.last_stats["release_barrier_ns"], 0)
        p._install.assert_called_once_with(0, record, None)
        p.session.submit.assert_called_once_with(1, p.plan, p.stream)
        self.assertEqual(p.last_stats["local_forwarding_handoff"], "none")
        p.library.rdma_proxy_get_routing_extents.assert_not_called()

    def test_failed_peer_disconnect_never_frees_export(self):
        p = self.provider()
        p.exposed = p.connected = True
        p.session = MagicMock()
        p.session.lib.rme2_abort.return_value = 0
        p._barrier = MagicMock(side_effect=[None, RuntimeError("lost peer")])
        with patch.object(backend, "_RETAINED", []):
            with self.assertRaisesRegex(RuntimeError, "lost peer"):
                p.close()
            self.assertIn(p, backend._RETAINED)
        p.session.close.assert_not_called()
        p.session.lib.rme2_abort.assert_called_once_with(p.session.handle)


if __name__ == "__main__":
    unittest.main()
