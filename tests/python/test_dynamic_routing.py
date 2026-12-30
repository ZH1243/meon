"""Changing logical lengths, registered storage and row mappings across generations."""
import argparse
import ctypes
from contextlib import contextmanager, nullcontext, redirect_stdout
from functools import partial
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import rdma_proxy_worker as worker
from intra_node_combine import IntraNodeCombine
from projection_validation import route_weight_reference
from rdma_return_exchange import ReturnExchange
from up_launch_timing import UpLaunchTiming


class DynamicRoutingTests(unittest.TestCase):
    def test_up_launch_history_limit_and_clock_free_nvtx(self):
        entries = 0

        @contextmanager
        def nvtx_range(label):
            nonlocal entries
            self.assertEqual(label, "meon/up/up_call")
            entries += 1
            yield

        for capacity in (0, 3, None):
            trace = UpLaunchTiming(SimpleNamespace(range=nvtx_range), capacity=capacity)
            launch = trace.timed("up_call", lambda: 42)
            entries = 0
            count = 10_000
            with patch("up_launch_timing.perf_counter_ns", side_effect=AssertionError) if capacity == 0 else nullcontext():
                for i in range(count):
                    self.assertEqual(launch(), 42)
                    trace.finish_iteration((i, 1))
            self.assertEqual(entries, count)
            self.assertFalse(trace.marks)
            self.assertEqual(len(trace.iterations), count if capacity is None else capacity)
            if capacity is not None:
                with redirect_stdout(io.StringIO()) as output:
                    trace.report(0, 0)
                lines = output.getvalue().splitlines()
                self.assertEqual(len(lines), capacity)
                for i, line in enumerate(lines, count - capacity):
                    self.assertIn(f"iteration={i} source_index_rows={i} ", line)

    def test_prepare_then_query_active_extents(self):
        events = []

        def prepare(handle, epoch):
            events.append(epoch)
            return 0

        def extents(handle, indices, rows):
            ctypes.cast(indices, ctypes.POINTER(ctypes.c_uint64))[0] = 1 + events[-1]
            ctypes.cast(rows, ctypes.POINTER(ctypes.c_uint64))[0] = 4 * events[-1]
            return 0

        lib = SimpleNamespace(rdma_proxy_prepare_routing=prepare, rdma_proxy_get_routing_extents=extents)
        for epoch, expected in enumerate(((1, 0), (2, 4))):
            extents, elapsed_ns = worker.prepare_routing(lib, None, epoch)
            self.assertEqual(extents, expected)
            self.assertGreaterEqual(elapsed_ns, 0)
        self.assertEqual(events, [0, 1])

    def setUp(self):
        try:
            import torch
            self.torch = torch
        except ImportError:
            self.torch = None

    def test_up_live_views_and_weight_copies_follow_epoch(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        up = worker.GroupedGemmRunner.__new__(worker.GroupedGemmRunner)
        up.torch = torch
        capacity = 130
        up.index_storage = [torch.arange(capacity, dtype=torch.int32) for _ in range(2)]
        up.weight_storage = [torch.arange(capacity, dtype=torch.float32) for _ in range(2)]
        up.output_storage = torch.empty((2, 16))
        up.table_storage = torch.empty((8, 6), dtype=torch.int32)
        up.x_pool = object()
        up.pooled_index_storage = torch.empty(2 * capacity, dtype=torch.int32)
        up.pooled_table_storage = torch.empty((8, 4), dtype=torch.int32)
        epochs = ((64, 4), (65, 4), (1, 0), (129, 8), (130, 8), (2, 2), (2, 2))
        for epoch, (indices, rows) in enumerate(epochs):
            old_storage = up.output_storage
            up.weight_storage[0].fill_(epoch)
            with patch.object(torch, "stack", wraps=torch.stack) as stack:
                up.bind_routing(indices, rows)
                if not rows:
                    up.launch()
                self.assertNotIn("route_weights", vars(up))
                self.assertNotIn("route_weights_stacked", vars(up))
                self.assertEqual(up.route_weights[0].data_ptr(), up.weight_storage[0].data_ptr())
                self.assertEqual(up.route_weights[0].tolist(), [epoch] * indices)
                stack.assert_not_called()
                weights = up.route_weights_stacked
                self.assertIs(up.route_weights_stacked, weights)
                stack.assert_called_once_with(up.route_weights)
            self.assertEqual(tuple(up.output.shape), (2 * indices, 16))
            self.assertEqual(up.output.data_ptr(), up.output_storage.data_ptr())
            if epoch in (0, 3):
                self.assertIsNot(old_storage, up.output_storage)
            else:
                self.assertIs(old_storage, up.output_storage)
            self.assertLessEqual(up.output_storage.shape[0], 2 * capacity)
            self.assertEqual(up.work_table.shape[0], rows)
            self.assertEqual(up.pooled_work_table.shape[0], rows)
            self.assertEqual(up.pooled_a_idx.numel(), 2 * indices)
            self.assertEqual(up.a_idx[0].numel(), indices)
            self.assertEqual(weights.tolist(), [[epoch] * indices, list(range(indices))])
            self.assertEqual(up.empty_epoch, not rows)
        with self.assertRaises(ValueError):
            up.bind_routing(capacity + 1, 1)

    @contextmanager
    def up_runner_factory(self, pooled=False, weighted=False, **quack_modules):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        buffers = worker.TorchDeviceBuffers(torch, 0, node_rank=0, local_gpu_index=0)
        if pooled:
            pool = torch.empty(512, 8, dtype=torch.bfloat16)
            buffers.tensors[(worker.DEVICE_BUFFER_INPUT_POOL, -1, -1, -1)] = pool
            buffers.tensors[(worker.DEVICE_BUFFER_POOLED_A_IDX, -1, -1, -1)] = torch.empty(512, dtype=torch.int32)
            buffers.tensors[(worker.DEVICE_BUFFER_POOLED_GATHER_TABLE, -1, -1, -1)] = torch.empty(8, 4, dtype=torch.int32)
        for source in range(2):
            buffers.tensors[(worker.DEVICE_BUFFER_ROUTER_A_IDX, -1, 0, source)] = torch.empty(256, dtype=torch.int32)
            buffers.tensors[(worker.DEVICE_BUFFER_NVLINK_RECEIVE, -1, 0, source)] = (
                pool.narrow(0, source * 256, 256) if pooled else torch.empty(256, 8, dtype=torch.bfloat16))
            if weighted:
                buffers.tensors[(worker.DEVICE_BUFFER_ROUTER_ROUTE_WEIGHTS, -1, 0, source)] = torch.zeros(
                    256, dtype=torch.float32)
        buffers.tensors[(worker.DEVICE_BUFFER_GATHER_TABLE, -1, -1, -1)] = torch.empty(8, 6, dtype=torch.int32)
        buffers.tensors[(worker.DEVICE_BUFFER_GATHER_READY_ROWS, -1, -1, -1)] = torch.zeros(1, dtype=torch.int32)
        modules = {"quack.gemm": SimpleNamespace(gemm=None),
                   "quack.gemm_config": SimpleNamespace(cta_tile_shape_m=lambda m, cluster, arch: m,
                                                        GemmConfig=SimpleNamespace),
                   **quack_modules}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path[:]), \
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
                patch.object(torch.cuda, "synchronize"):
            root = Path(tmp)
            (root / "quack").mkdir()
            (root / "quack" / "gemm.py").touch()
            yield partial(worker.GroupedGemmRunner, torch, buffers, cuda_device_id=0, world_size=1,
                          num_experts=2, output_dimension=16, tile_m=128, tile_n=128,
                          tile_k=None, cluster_m=1, max_swizzle_size=1, quack_root=root)

    def test_initial_dynamic_reserve_and_fixed_output_shape(self):
        with self.up_runner_factory() as make_up:
            for extents, live_rows, capacity_rows in (((128, 4), 256, 320), (None, 512, 512)):
                with self.subTest(extents=extents):
                    up = make_up(activation=None, routing_extents=extents)
                    self.assertEqual(up.output.shape, (live_rows, 16))
                    self.assertEqual(up.output_storage.shape, (capacity_rows, 16))
                    self.assertIsNone(up.route_weights_stacked)
        with self.up_runner_factory(weighted=True) as make_up:
            fixed = make_up(activation=None)
            self.assertIs(fixed.route_weights, fixed.weight_storage)

    def test_saved_and_forward_only_launches_rebind_preactivation(self):
        for prepared in (True, False):
            eager, launches = Mock(), []

            def new_plan(pool, weights, *, A_idx, gather_work_table, postact_out, **options):
                def bind_launch(rows, work):
                    def launch(**kwargs):
                        launches.append(options.get("preact_out"))
                    return SimpleNamespace(indices=(A_idx[:rows],), table=gather_work_table[:work],
                                           output=postact_out[:rows], launch=launch)
                return SimpleNamespace(bind_launch=bind_launch)

            plan = SimpleNamespace(from_pooled=new_plan)
            modules = {"quack.gemm_interface": SimpleNamespace(gemm_act=eager),
                       "quack.hopper_swiglu_gather": SimpleNamespace(HopperSwiGLUGatherPlan=plan)}
            with self.up_runner_factory(pooled=True, weighted=True, **modules) as make_up:
                up = make_up(activation="swiglu", prepared_up_gemm=prepared, save_preact=True,
                             output_dimension=256, routing_extents=(2, 1))
                for save, rows in ((True, 2), (False, 7), (True, 2)):
                    up.set_save_preact(save)
                    up.bind_routing(rows, 1)
                    up.launch()
                    if prepared:
                        operand = launches[-1]
                    else:
                        self.assertEqual(eager.call_args.kwargs["store_preact"], save)
                        operand = eager.call_args.kwargs.get("preact_out")
                    if save:
                        self.assertEqual(operand.data_ptr(), up.saved_h.data_ptr())
                    else:
                        self.assertIsNone(operand)
                        self.assertIsNone(up.saved_h)

    def test_session_pooled_replay_rotates_weights_slots_and_live_extents(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        calls, marks = [], []
        trace = UpLaunchTiming(SimpleNamespace(mark=marks.append), capacity=0)
        plans = {save: object() for save in (False, True)}

        def run(x, wt, h, out, idx, table, ready):
            self.assertIs(x, up.x_pool)
            self.assertIs(ready, up.ready_rows)
            self.assertEqual(len(table), ready.item())
            self.assertEqual(len(out), len(idx))
            self.assertEqual((idx.data_ptr(), table.data_ptr(), out.data_ptr()),
                             (up.pooled_a_idx.data_ptr(), up.pooled_work_table.data_ptr(), up.output.data_ptr()))
            self.assertEqual(wt.data_ptr(), up.weights.data_ptr())
            if h is not None:
                self.assertEqual((len(h), h.data_ptr()), (len(out), up.saved_h.data_ptr()))
            for expert, start, end, _ in table.tolist():
                gate, value = (x[idx[start:end].long()].float() @ wt[expert].float().T).chunk(2, dim=1)
                out[start:end].copy_(torch.nn.functional.silu(gate) * value)
                if h is not None:
                    h[start:end, ::2].copy_(gate)
                    h[start:end, 1::2].copy_(value)

        def resolve(x, wt, h, c, *, epi_args, A_idx, gather_work_table, gather_work_table_ready,
                    plan_observer, **options):
            self.assertIsNone(c)
            self.assertEqual(options["concat_layout"], ("B",))
            self.assertFalse(options["is_dynamic_persistent"])
            self.assertEqual(options["sm_count"], up.sm_count)
            if plan_observer:
                plan_observer("key_start")
                plan_observer("cache_hit")
            calls.append(("resolve", h is not None))
            run(x, wt, h, epi_args["mAuxOut"], A_idx, gather_work_table, gather_work_table_ready)
            return plans[h is not None]

        def replay(plan, x, wt, h, c, args, *, A_idx, gather_table, gather_table_ready):
            self.assertIsNone(c)
            self.assertIs(plan, plans[h is not None])
            calls.append(("replay", h is not None))
            run(x, wt, h, args["mAuxOut"], A_idx, gather_table, gather_table_ready)

        mod = Mock(return_value=SimpleNamespace(gemm=resolve))
        modules = {"quack.gemm_interface": SimpleNamespace(gemm_act=Mock(side_effect=AssertionError)),
                   "quack.hopper_swiglu_gather": SimpleNamespace(
                       HopperSwiGLUGatherPlan=SimpleNamespace(from_pooled=Mock(side_effect=AssertionError))),
                   "quack.epilogue.library": SimpleNamespace(linear_act_mod=mod),
                   "quack.gemm_runtime.host": SimpleNamespace(run_gemm_epi_plan=replay)}
        with self.up_runner_factory(pooled=True, **modules) as make_up:
            warm = torch.ones(2, 32, 8, dtype=torch.bfloat16).mT
            up = make_up(activation="swiglu", prepared_up_gemm=True, save_preact=True, weights=warm,
                         initial_assignment_rows=4, sm_count=4)
            mod.assert_called_once_with("swiglu", gated=True, has_c=False, has_rowvec=False, has_colvec=False)
            up.warmup_pooled()
            refs = [weakref.ref(t) for t in (warm, up.preact_storage)]
            up.release_preact()
            up.bind_weights(None)
            del warm
            self.assertTrue(all(ref() is None for ref in refs))

            # Repeat a three-layer schedule with padding, independent A/H growth,
            # an empty receiver and a switch to forward-only and back.
            weights = [torch.full((2, 32, 8), i + 1, dtype=torch.bfloat16).mT for i in range(3)]
            previous = []
            for i, (extent, rows, work, save) in enumerate(
                    [(3, 5, 1, True), (3, 5, 2, True), (12, 20, 2, True), (1, 0, 0, True),
                     (6, 12, 1, False), (5, 10, 2, False), (3, 6, 1, True)]):
                w = weights[i % 3]
                w.add_(1)
                up.bind_weights(w)
                up.set_save_preact(save)
                slot = up.output_storage.new_full((rows, 32), -1)
                up.bind_routing(extent, work, reserve_saved_h=lambda _: slot)
                self.assertEqual([len(t) for t in up.a_idx], [extent, extent])
                self.assertEqual(len(up.output), rows)
                up.ready_rows.fill_(work)
                up.x_pool[:rows].fill_(0.125)
                up.pooled_a_idx.copy_(torch.arange(rows, dtype=torch.int32))
                if work:
                    up.pooled_work_table[0] = torch.tensor([0, 0, rows if work == 1 else 1, 0])
                    if work == 2:
                        up.pooled_work_table[1] = torch.tensor([1, 1, rows, 0])
                up.launch(plan_observer=trace.observe_pooled_plan)
                expected = w[0, 0, 0].float()
                self.assertTrue((up.output == (torch.nn.functional.silu(expected) * expected).bfloat16()).all())
                if save:
                    self.assertTrue((slot == expected).all())
                    previous.append((slot, slot.clone()))
                else:
                    self.assertIsNone(up.saved_h)
                    self.assertTrue((slot == -1).all())
            for slot, expected in previous:
                torch.testing.assert_close(slot, expected)
            self.assertEqual(calls, [("resolve", True)] + [("replay", True)] * 3 +
                             [("resolve", False), ("replay", False), ("replay", True)])
            self.assertEqual(marks, ["meon/up/plan_reused"] * 3 + ["meon/up/plan_lookup"] +
                             ["meon/up/plan_reused"] * 2)
            self.assertFalse(trace.marks)

    def test_session_pooled_replay_revalidates_changes_and_retries_failed_resolution(self):
        if self.torch is None:
            self.skipTest("requires PyTorch")
        from meon.pooled_up import PooledUpPlans

        torch = self.torch
        first, changed = object(), object()
        resolve = Mock(side_effect=[first, RuntimeError("failed resolution"), changed, object(), object()])
        replay = Mock()
        modules = {"quack.epilogue.library": SimpleNamespace(
                       linear_act_mod=lambda *a, **kw: SimpleNamespace(gemm=resolve)),
                   "quack.gemm_runtime.host": SimpleNamespace(run_gemm_epi_plan=replay)}
        with patch.dict(sys.modules, modules):
            plans = PooledUpPlans()
        config = SimpleNamespace(tile_m=128, tile_n=128, tile_k=None, cluster_m=2, cluster_n=1,
                                 pingpong=False, max_swizzle_size=1, use_tma_gather=False)
        x, wt = torch.empty(32, 8), torch.empty(2, 32, 8)
        idx, table, ready = (torch.zeros(shape, dtype=torch.int32) for shape in ((16,), (4, 4), (1,)))
        output = torch.empty(16, 16)

        def bind(weights=wt, sm=4, rows=16):
            return plans.bind_launch(x, weights, None, output[:rows], idx[:rows], table, ready, config, sm)

        with self.assertRaisesRegex(ValueError, "live extents"):
            bind(rows=0)
        original = bind()
        original()
        with self.assertRaisesRegex(RuntimeError, "failed resolution"):
            bind(sm=8)()
        original()
        self.assertIs(replay.call_args.args[0], first)
        bind(sm=8)()
        bind(sm=8, rows=4)()
        self.assertIs(replay.call_args.args[0], changed)
        # A distinct stride or base alignment must take the validating frontend.
        bind(torch.empty(2, 32, 16)[:, :, :8], sm=8)()
        bind(torch.empty(2 * 32 * 16 + 1)[1:].view(2, 32, 16)[:, :, :8], sm=8)()
        self.assertEqual((resolve.call_count, replay.call_count), (5, 2))

    def test_direct_saved_h_changes_with_fixed_weights_and_independent_capacities(self):
        def launch(*args, A_idx, postact_out, preact_out, **kwargs):
            self.assertEqual(len(A_idx), len(postact_out))
            self.assertEqual(len(A_idx), len(preact_out))
            preact_out.fill_(layer)

        def new_plan(pool, weights, *, A_idx, gather_work_table, postact_out, preact_out, **options):
            self.assertEqual(len(preact_out), len(postact_out))

            def bind_launch(rows, work):
                self.assertLessEqual(rows, len(preact_out))
                return SimpleNamespace(indices=(A_idx[:rows],), table=gather_work_table[:work],
                                       output=postact_out[:rows], launch=partial(
                                           launch, A_idx=A_idx[:rows], postact_out=postact_out[:rows],
                                           preact_out=preact_out[:rows]))
            return SimpleNamespace(bind_launch=bind_launch)

        modules = {"quack.gemm_interface": SimpleNamespace(gemm_act=launch),
                   "quack.hopper_swiglu_gather": SimpleNamespace(
                       HopperSwiGLUGatherPlan=SimpleNamespace(from_pooled=new_plan))}
        for prepared in (True, False):
            with self.subTest(prepared=prepared), self.up_runner_factory(pooled=True, **modules) as make_up:
                up = make_up(activation="swiglu", prepared_up_gemm=prepared, save_preact=True,
                             initial_assignment_rows=4)
                up.release_preact()
                live = []
                # Identical consecutive shapes, source padding, empty rank,
                # then A growth with an independently larger saved slot.
                for layer, (source_rows, capacity) in enumerate(((3, 6), (3, 6), (3, 4), (1, 0), (4, 12))):
                    dest = up.output_storage.new_full((capacity, up.gemm_dimension), -1)
                    reserve = Mock(return_value=dest)
                    up.bind_routing(source_rows, int(capacity > 0), reserve_saved_h=reserve)
                    reserve.assert_called_once_with(2 * source_rows)
                    up.launch()
                    rows = min(capacity, 2 * source_rows)
                    self.assertEqual(len(up.saved_h), rows)
                    self.assertEqual(up.saved_h.data_ptr(), dest.data_ptr())
                    self.assertEqual([len(idx) for idx in up.a_idx], [source_rows] * 2)
                    self.assertTrue((dest[rows:] == -1).all())
                    live.append(dest[:rows])
                for index, h in enumerate(live):
                    self.assertTrue((h == index).all())

    def test_first_reservation_keeps_exchange_slots_and_grows_paired_activations(self):
        launch = Mock()
        with self.up_runner_factory(pooled=True, weighted=True, **{
                "quack.gemm_interface": SimpleNamespace(gemm_act=launch)}) as make_up:
            up = make_up(activation="swiglu", prepared_up_gemm=False, save_preact=True,
                         output_dimension=256, max_swizzle_size=2, initial_assignment_rows=101)
            self.assertEqual(tuple(up.output_storage.shape), (152, 256))
            self.assertEqual(tuple(up.preact_storage.shape), (152, 512))
            bases = up.output_storage, up.preact_storage
            for indices, weights in zip(up.index_storage, up.weight_storage):
                indices.fill_(29)
                weights.fill_(17)
            self.assertEqual(up.warmup_pooled(), 2)
            self.assertEqual(up.pooled_work_table.tolist(), [[0, 0, 2, 0], [0, 0, 2, 2]])
            self.assertEqual(up.ready_rows.item(), 2)
            launch.assert_called_once()
            for indices, weights in zip(up.index_storage, up.weight_storage):
                self.assertTrue((indices == 29).all() and (weights == 17).all())
            for per_source, table_rows in ((1, 0), (76, 5)):
                up.bind_routing(per_source, table_rows)
                self.assertIs(up.output_storage, bases[0])
                self.assertIs(up.preact_storage, bases[1])
                self.assertEqual(len(up.saved_h), 2 * per_source)
            up.bind_routing(77, 5)
            self.assertGreaterEqual(len(up.preact_storage), 154)
            self.assertEqual(len(up.output_storage), len(up.preact_storage))
            self.assertIsNot(up.output_storage, bases[0])
            self.assertIsNot(up.preact_storage, bases[1])

    def test_forward_only_warmup_and_growth_keep_only_the_activated_output(self):
        launch = Mock()
        with self.up_runner_factory(pooled=True, weighted=True, **{
                "quack.gemm_interface": SimpleNamespace(gemm_act=launch)}) as make_up:
            up = make_up(activation="swiglu", prepared_up_gemm=False, save_preact=False,
                         output_dimension=256, initial_assignment_rows=101)
            up.warmup_pooled()
            self.assertIsNone(up.preact_storage)
            for per_source, rows in ((1, 0), (100, 2), (2, 1)):
                up.bind_routing(per_source, rows)
                up.launch()
                self.assertIsNone(up.preact_storage)
                self.assertIsNone(up.saved_h)
                self.assertEqual(up.output.shape, (2 * per_source, 256))
                self.assertEqual(up.output.data_ptr(), up.output_storage.data_ptr())
            for call in launch.call_args_list:
                self.assertFalse(call.kwargs["store_preact"])
                self.assertNotIn("preact_out", call.kwargs)

    def test_shared_workspace_factor_rounds_and_caps_both_activation_buffers(self):
        with self.up_runner_factory(pooled=True, weighted=True, **{
                "quack.gemm_interface": SimpleNamespace(gemm_act=Mock())}) as make_up:
            # Two registered source prefixes of up to 256 rows each.
            for factor, rows in ((0.001, 2), (0.5, 52), (2.0, 202), (1e308, 512)):
                with self.subTest(factor=factor):
                    up = make_up(activation="swiglu", prepared_up_gemm=False, save_preact=True,
                                 initial_assignment_rows=101, up_gemm_workspace_capacity_factor=factor)
                    self.assertEqual(up.output_storage.shape, (rows, 16))
                    self.assertEqual(up.preact_storage.shape, (rows, 32))
                    output, preact = up.output_storage, up.preact_storage
                    up.bind_routing(rows // 2, 1)
                    self.assertEqual(up.output.data_ptr(), output.data_ptr())
                    self.assertEqual(up.saved_h.data_ptr(), preact.data_ptr())
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                make_up(activation="swiglu", initial_assignment_rows=101, up_gemm_workspace_capacity_factor=-1)

    def test_only_gpu_scatter_and_projection_checks_read_live_weights(self):
        with self.up_runner_factory(weighted=True) as make_up:
            torch = self.torch
            up = make_up(activation=None, routing_extents=(2, 1))
            up.work_table.copy_(torch.tensor([[0, 0, 0, 2, 0, 2]], dtype=torch.int32))
            # Each source routes its token twice with distinct assignment weights.
            for indices, weights, values in zip(up.a_idx, up.weight_storage, ([0.25, 0.75], [0.5, 0.125])):
                indices.zero_()
                weights[:2] = torch.tensor(values)
            lookup = worker.AsyncScatterLookup()
            lookup.config = SimpleNamespace(tile_n=0)
            with patch.object(torch.cuda, "current_stream"):
                lookup.reserve_addresses(up, columns=1)
            _, _, packed = lookup.reserved_views(up, routes=4)
            down = Mock(up=up, routes=4, combine=True, cpu_scatter=True, combine_n_groups=1,
                        combine_rows=4, combine_tile_n=None, combine_addresses=torch.arange(8),
                        route_weights=packed.zero_(), output_reset_policy="before-down",
                        return_exchange=None, intra_node_combine=None, _trace_first_combine_launch=False)
            down._prepare_combine = partial(worker.DownProjectionRunner._prepare_combine, down)
            worker.DownProjectionRunner.warmup(down)
            self.assertEqual(down.route_weights.tolist(), [0.0] * 4)
            expected = torch.tensor([0.25, 0.75, 0.5, 0.125])
            packed.copy_(expected)  # Native publication supplies these before down.
            worker.DownProjectionRunner.launch(down)
            self.assertNotIn("route_weights", vars(up))
            self.assertNotIn("route_weights_stacked", vars(up))
            self.assertEqual(route_weight_reference(up, down, 4), expected.tolist())
            self.assertNotIn("route_weights_stacked", vars(up))

            down.cpu_scatter = False
            for combine in (True, False):
                up.bind_routing(2, 1)
                down.combine = combine
                down.route_weights.zero_()
                worker.DownProjectionRunner.launch(down)
                torch.testing.assert_close(down.route_weights, expected)

    def test_eager_down_identity_indices_across_packed_output_growth(self):
        torch = self.torch
        parser = argparse.ArgumentParser()
        worker.add_down_arguments(parser)
        options = parser.parse_args([])
        indices = []

        def prepare(args, a, weights, counts, *, identity_row_indices=None):
            indices.append(identity_row_indices)
            return SimpleNamespace(wave_work_ids=None, output_buffers=lambda: (a,))

        pregather = Mock(prepare_grouped_inputs=prepare)
        with self.up_runner_factory() as make_up, patch.dict(sys.modules, {"run": SimpleNamespace(
                hopper_pregather_gemm=pregather)}), patch.object(torch.cuda, "Event"):
            for reuse, oom in ((True, False), (False, False), (True, True)):
                with self.subTest(reuse=reuse, oom=oom), patch.object(torch, "arange", wraps=torch.arange) as arange:
                    up = make_up(activation=None, routing_extents=(1, 1))
                    if oom:
                        arange.side_effect = torch.cuda.OutOfMemoryError("simulated reserve limit")
                    indices.clear()
                    cold = worker.DownProjectionRunner(torch, up, [1, 1], options, reuse_identity_indices=reuse)
                    self.assertLess(up.output_storage.shape[0], 24)
                    up.bind_routing(20, 2)
                    worker.DownProjectionRunner(torch, up, [17, 7], options, previous=cold,
                                                kernel_options=cold.kernel_options)
                    if reuse:
                        arange.assert_called_once_with(512, dtype=torch.int32, device=up.output.device)
                    else:
                        arange.assert_not_called()
                    if reuse and not oom:
                        self.assertEqual([view.tolist() for view in indices], [list(range(2)), list(range(24))])
                        self.assertEqual(indices[0].data_ptr(), indices[1].data_ptr())
                    else:
                        self.assertEqual(indices, [None, None])

    def test_prepared_up_rebinds_current_views_and_replaces_grown_storage(self):
        launches = []

        def make_plan(xs, weights, *, A_idx, gather_work_table, gather_work_table_ready,
                      postact_out, config, sm_count):
            self.assertEqual(sm_count, 12)
            def bind(rows, work):
                indices = tuple(i[:rows] for i in A_idx)
                table, output = gather_work_table[:work], postact_out[:len(xs) * rows]
                def launch(*, plan_observer):
                    if plan_observer is not None:
                        plan_observer("plan_reused")
                    launches.append((indices, table, output, gather_work_table_ready))
                return indices, table, output, launch
            return SimpleNamespace(bind=bind)

        eager, factory = Mock(), Mock(side_effect=make_plan)
        module_name = "quack.hopper_swiglu_gather"
        modules = {"quack.gemm_interface": SimpleNamespace(gemm_act=eager),
                   module_name: SimpleNamespace(HopperSwiGLUGatherPlan=factory)}
        with self.up_runner_factory(**modules) as make_up:
            up = make_up(activation="swiglu", routing_extents=(63, 3), sm_count=12)
            trace = UpLaunchTiming(SimpleNamespace(range=lambda _: nullcontext()))
            bind = trace.timed("bind_routing", partial(up.bind_routing, timed=trace.timed))
            launch = trace.timed("up_call", partial(up.launch, plan_observer=trace.mark))
            for epoch, extents in enumerate(((63, 3), (79, 1), (1, 0), (60, 6), (80, 2))):
                if epoch:
                    bind(*extents)
                launch()
                trace.finish_iteration(extents)
                self.assertEqual(factory.call_count, 1 if epoch < 4 else 2)
                if extents[1]:
                    indices, table, output, ready = launches[-1]
                    self.assertIs(indices, up.a_idx)
                    self.assertIs(table, up.work_table)
                    self.assertIs(output, up.output)
                    self.assertIs(ready, up.ready_rows)
                    self.assertEqual(output.data_ptr(), up.output_storage.data_ptr())
                    self.assertEqual((indices[0].numel(), table.shape[0]), extents)
            self.assertEqual(len(launches), 4)
            self.assertNotEqual(launches[0][2].data_ptr(), launches[-1][2].data_ptr())
            with redirect_stdout(io.StringIO()) as logs:
                trace.report(0, 0)
            self.assertEqual(logs.getvalue().count("plan_cache=prepared"), 4)
            self.assertEqual(logs.getvalue().count("plan_lookup_us=0.000 plan_build_us=0.000"), 4)
            self.assertIn("iteration=2 source_index_rows=1 table_rows=0 plan_cache=empty", logs.getvalue())
            self.assertNotIn("bind_weight_views_us", logs.getvalue())
            self.assertNotIn("quack_bind_launch_us", logs.getvalue())
            eager.assert_not_called()

            make_up(activation="swiglu", routing_extents=(3, 1), prepared_up_gemm=False).launch()
            with patch.dict(sys.modules, {module_name: None}):
                make_up(activation="swiglu", routing_extents=(3, 1)).launch()
                with self.assertRaisesRegex(RuntimeError, "updated QuACK"):
                    make_up(activation="swiglu", routing_extents=(3, 1), prepared_up_gemm=True)
            with self.assertRaisesRegex(ValueError, "dynamic Hopper SwiGLU"):
                make_up(activation="swiglu", routing_extents=None, prepared_up_gemm=True)
            self.assertEqual(eager.call_count, 2)

    def test_prepared_pool_rebinds_flat_rows_and_replays_wide_descriptors(self):
        eager, launch = Mock(), Mock()

        def make_plan(pool, weights, *, A_idx, gather_work_table, gather_work_table_ready,
                      postact_out, config, sm_count):
            self.assertEqual((pool.shape[0], A_idx.numel(), gather_work_table.shape[1], sm_count),
                             (512, 512, 4, 12))
            def bind(extent, work):
                return SimpleNamespace(indices=(A_idx[:extent],), table=gather_work_table[:work],
                                       output=postact_out[:extent], launch=launch)
            return SimpleNamespace(bind_launch=bind)

        factory = Mock(side_effect=make_plan)
        module = "quack.hopper_swiglu_gather"
        with self.up_runner_factory(pooled=True, weighted=True, **{
            "quack.gemm_interface": SimpleNamespace(gemm_act=eager),
            module: SimpleNamespace(HopperSwiGLUGatherPlan=SimpleNamespace(from_pooled=factory)),
        }) as make_up:
            up = make_up(activation="swiglu", routing_extents=(3, 2), sm_count=12, prepared_up_gemm=True)
            for i, (rows, work) in enumerate(((3, 2), (4, 1), (1, 0), (7, 3))):
                if i:
                    up.bind_routing(rows, work)
                self.assertEqual(factory.call_count, 1 if rows <= 4 else 2)
                self.assertNotIn("a_idx", up.__dict__)
                self.assertEqual((up.pooled_a_idx.shape[0], up.output.shape[0]), (2 * rows, 2 * rows))
                self.assertEqual((up.pooled_work_table.shape, up.work_table.shape), ((work, 4), (work, 6)))
                self.assertEqual(up.pooled_a_idx.data_ptr(), up.pooled_index_storage.data_ptr())
                launch.reset_mock()
                eager.reset_mock()
                up.launch()
                self.assertEqual(launch.call_count, int(bool(work)))
                eager.assert_not_called()
                up.launch(pooled=False)
                if work:
                    args, kwargs = eager.call_args
                    self.assertIs(args[0], up.x_buffers)
                    self.assertIs(kwargs["gather_work_table"], up.work_table)
                    self.assertIs(kwargs["gather_work_table_ready"], up.ready_rows)
                    self.assertIs(kwargs["postact_out"], up.output)
                    self.assertEqual([x.numel() for x in kwargs["A_idx"]], [rows, rows])
                else:
                    eager.assert_not_called()
                self.assertNotIn("route_weights", vars(up))
            # A checkout with multi-buffer-only plans can still launch pooled work eagerly.
            with patch.dict(sys.modules, {module: SimpleNamespace(HopperSwiGLUGatherPlan=object)}):
                up = make_up(activation="swiglu", routing_extents=(3, 2))
                up.launch()
                self.assertIs(eager.call_args[0][0], up.x_pool)
                with self.assertRaisesRegex(RuntimeError, "updated QuACK"):
                    make_up(activation="swiglu", routing_extents=(3, 2), prepared_up_gemm=True)

    def test_bind_traces_quack_without_slicing_routing_weights(self):
        active = []
        now = 0

        @contextmanager
        def nvtx_range(name):
            nonlocal now
            active.append(name)
            now += 1000
            try:
                yield
            finally:
                now += 1000
                self.assertEqual(active.pop(), name)

        trace = UpLaunchTiming(SimpleNamespace(range=nvtx_range))
        with self.up_runner_factory(pooled=True, weighted=True) as make_up:
            up = make_up(activation=None, routing_extents=(4, 1))
            trace.finish_iteration((4, 1))  # Construction precedes the measured loop.
            weights = up.weight_storage
            getitem = self.torch.Tensor.__getitem__
            outer = "meon/up/bind_routing"

            def slice_tensor(tensor, index):
                if any(tensor is weight for weight in weights):
                    self.fail("bind_routing sliced a source weight")
                return getitem(tensor, index)

            def bind_launch(rows, work):
                nonlocal now
                self.assertEqual(active, [outer, "meon/up/quack_bind_launch"])
                now += 7000
                return SimpleNamespace(indices=(up.pooled_index_storage[:rows],), table=up.pooled_table_storage[:work],
                                       output=up.output_storage[:rows], launch=Mock())

            factory = Mock()
            up._prepared_plan = SimpleNamespace(bind_launch=bind_launch)
            bind = trace.timed("bind_routing", partial(up.bind_routing, timed=trace.timed))
            with patch.object(self.torch.Tensor, "__getitem__", slice_tensor), \
                    patch("up_launch_timing.perf_counter_ns", side_effect=lambda: now):
                for epoch_weights, plan_factory, extents in (
                        (weights, factory, (4, 2)), (None, factory, (1, 0)), (weights, None, (3, 1))):
                    up.weight_storage, up._prepared_plan_factory = epoch_weights, plan_factory
                    bind(*extents)
                    trace.finish_iteration(extents)
                up._prepared_plan_factory = factory
                up._prepared_plan.bind_launch = Mock(side_effect=RuntimeError("failed bind"))
                with self.assertRaisesRegex(RuntimeError, "failed bind"):
                    bind(2, 1)
                self.assertEqual(active, [])
                factory.assert_not_called()
            # A failed bind leaves the previous extent available to its first reader.
            self.assertEqual([w.numel() for w in up.route_weights], [3, 3])
        with redirect_stdout(io.StringIO()) as output:
            trace.report(0, 0)
        records = [dict(field.split("=") for field in line.split()[1:]) for line in output.getvalue().splitlines()]
        keys = ("bind_routing_us", "bind_weight_views_us", "quack_bind_launch_us", "bind_other_us")
        self.assertEqual([tuple(record.get(k) for k in keys) for record in records], [
            (None, None, None, None), ("9.000", None, "7.000", "2.000"),
            ("9.000", None, "7.000", "2.000"), ("0.000", None, None, "0.000")])

    def test_prepared_launch_defers_logical_indices_until_a_consumer_reads_them(self):
        reads, launches = [], []

        def make_plan(xs, weights, *, A_idx, gather_work_table, postact_out, **kwargs):
            class Binding:
                def __init__(self, rows, work):
                    self.rows = rows
                    self.table = gather_work_table[:work]
                    self.output = postact_out[:rows * len(xs)]

                @property
                def indices(self):
                    reads.append(self.rows)
                    return tuple(index[:self.rows] for index in A_idx)

                def launch(self, *, plan_observer=None):
                    launches.append((self.table, self.output))

            return SimpleNamespace(bind_launch=Binding)

        factory = Mock(side_effect=make_plan)
        modules = {"quack.gemm_interface": SimpleNamespace(gemm_act=None),
                   "quack.hopper_swiglu_gather": SimpleNamespace(HopperSwiGLUGatherPlan=factory)}
        with self.up_runner_factory(**modules) as make_up:
            up = make_up(activation="swiglu", routing_extents=(63, 3), prepared_up_gemm=True)
            first_launch, first_output = up._prepared_launch, up.output
            up.launch()
            up.bind_routing(64, 1)
            up.launch()
            self.assertEqual(reads, [])
            previous_indices = up.a_idx
            self.assertIs(up.a_idx, previous_indices)
            self.assertEqual(reads, [64])

            up.bind_routing(1, 0)
            up.launch()
            self.assertEqual(len(launches), 2)
            self.assertEqual([index.numel() for index in up.a_idx], [1, 1])
            up.bind_routing(80, 2)
            up.launch()
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(reads, [64, 1])
            self.assertIs(launches[-1][0], up.work_table)
            self.assertIs(launches[-1][1], up.output)
            self.assertEqual(up.output.shape[0], 160)
            for index, storage in zip(up.a_idx, up.index_storage):
                self.assertEqual(index.shape, (80,))
                self.assertEqual(index.data_ptr(), storage.data_ptr())
            self.assertEqual(reads, [64, 1, 80])

            first_launch()
            self.assertEqual(launches[-1][0].shape[0], 3)
            self.assertIs(launches[-1][1], first_output)
            self.assertNotEqual(first_output.data_ptr(), up.output.data_ptr())
            self.assertEqual([index.numel() for index in previous_indices], [64, 64])

    def test_up_growth_retries_exact_rows_and_keeps_previous_bindings_on_oom(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        up = worker.GroupedGemmRunner.__new__(worker.GroupedGemmRunner)
        up.torch = torch
        up.index_storage = [torch.arange(256, dtype=torch.int32) for _ in range(2)]
        up.weight_storage = [torch.arange(256, dtype=torch.float32) for _ in range(2)]
        up.table_storage = torch.empty((8, 6), dtype=torch.int32)
        up.output_storage = torch.empty((2, 16))
        up.x_pool = None
        up.bind_routing(1, 0)
        original = torch.Tensor.new_empty
        requested = []

        def limited_allocation(storage, shape):
            requested.append(shape)
            if shape[0] > 256:
                raise torch.cuda.OutOfMemoryError("simulated allocation limit")
            return original(storage, shape)

        with patch.object(torch.Tensor, "new_empty", limited_allocation):
            up.bind_routing(128, 4)
            self.assertEqual(requested, [(320, 16), (256, 16)])
            self.assertEqual(up.output.shape, (256, 16))
            bindings = ("output_storage", "output", "work_table", "a_idx", "route_weights", "route_weights_stacked")
            previous = {name: getattr(up, name) for name in bindings}
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                up.bind_routing(180, 6)
            for name, old in previous.items():
                self.assertIs(getattr(up, name), old)

    def test_bind_down_retains_ipc_and_updates_pinned_counts(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        exchange = ReturnExchange.__new__(ReturnExchange)
        exchange.rows_host = torch.zeros(2, dtype=torch.int64)
        exchange.outputs = (torch.empty(2), torch.empty(2))
        seen = []
        exchange.down = SimpleNamespace(intra_node_combine=SimpleNamespace(
            refresh_routes=lambda: seen.append(exchange.down.cpu_scatter_counts.tolist())))
        for counts in ([2, 0], [0, 1]):
            # A deferred down runner exposes its registered outputs before QuACK builds its inputs.
            down = SimpleNamespace(inputs=None, output_buffers=lambda: exchange.outputs,
                                   cpu_scatter_counts=torch.tensor(counts))
            exchange.bind_down(down)
            self.assertIs(exchange.down, down)
            self.assertEqual(exchange.rows_host.tolist(), counts)
        self.assertEqual(seen, [[2, 0], [0, 1]])

    def test_compact_tile_strides_follow_each_source_and_domain(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        combine = IntraNodeCombine.__new__(IntraNodeCombine)
        combine.dynamic_capacity = 5
        combine.nodes = [0, 1]
        combine.torch, combine.device = torch, torch.device("cpu")
        combine.rows = torch.empty((4, 12), dtype=torch.int32)
        combine.output = torch.empty(80)
        combine.width, combine.tile, combine.output_tile_n = 8, 4, 4
        for a, b in ((3, 5), (0, 2), (5, 0)):
            combine.domains = [(0, 0, a), (1, 5, b)]
            entries = [(0, 0, 0, torch.arange(a), None), (0, 1, 0, torch.arange(1, a + 1, 2) - 1, None),
                       (1, 0, 5, torch.arange(b), None), (1, 1, 5, torch.arange(b), None)]
            combine._update_views(entries)
            self.assertEqual(combine.rows[:, -1].tolist(), [a, a, b, b])
            self.assertEqual(combine.rows[:, -2].tolist(), [a, (a + 1) // 2, b, b])
            self.assertEqual(combine.rows[2, 5:10].tolist(), list(range(b)) + [-1] * (5 - b))
            self.assertEqual(combine.outputs[1].shape, (2, b, 4))
            self.assertEqual(combine.storage_for_node(1).data_ptr(), combine.output[40:].data_ptr())

    def test_direct_combine_rows_follow_dynamic_masks_with_one_upload(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires PyTorch")
        capacity, world = 4, 2
        device = torch.device("cuda" if os.environ.get("RDMA_PROXY_TEST_CUDA") == "1" else "cpu")
        generations = (([], []), ([2, 3, 1, 3], [3]), ([1], []), ([], [1, 2, 1, 3]))
        mask_queries = []
        builds = []

        def read_masks(handle, node, destination, size, count):
            mask_queries.append(node)
            ctypes.cast(count, ctypes.POINTER(ctypes.c_uint64))[0] = len(masks[node])
            if destination is not None:
                self.assertGreaterEqual(size, len(masks[node]))
                for i, mask in enumerate(masks[node]):
                    destination[i] = mask
            return 0

        def build(handle, nodes, num_nodes, limit, rows, elements, counts):
            self.assertEqual(list(nodes[:num_nodes]), [0, 1])
            self.assertEqual(limit, capacity)
            self.assertEqual(elements, expected_rows.numel())
            builds.append(ctypes.cast(rows, ctypes.c_void_p).value)
            ctypes.memmove(rows, expected_rows.data_ptr(), elements * expected_rows.element_size())
            for domain, source_masks in enumerate(masks):
                counts[domain] = len(source_masks)
            return 0

        def make_combine(has_builder, dynamic):
            combine = IntraNodeCombine.__new__(IntraNodeCombine)
            lib = SimpleNamespace(rdma_proxy_get_intra_node_source_masks=read_masks)
            if has_builder:
                lib.rdma_proxy_build_intra_node_combine_rows = build
            source_pairs = [(node, peer) for node in range(2) for peer in range(world)]
            outputs = [torch.zeros(capacity * 2, device=device) for _ in source_pairs]
            combine.exchange = SimpleNamespace(
                library=lib, require=lambda status: self.assertEqual(status, 0), handle=None,
                down=SimpleNamespace(up=SimpleNamespace(source_pairs=source_pairs)),
                outputs=outputs, received={(0, node): torch.zeros_like(outputs[0]) for node in range(2)},
                rank=1, world=world)
            combine.nodes = [0, 1]
            combine.dynamic_capacity = capacity if dynamic else None
            combine.torch, combine.device = torch, device
            combine.width = combine.tile = combine.output_tile_n = 2
            combine.rdma_return = combine.inter_node_combine = None
            return combine

        direct, legacy = make_combine(True, True), make_combine(False, True)
        uploads = []
        copy = torch.Tensor.copy_

        def track_copy(dst, src, *args, **kwargs):
            uploads.append((dst.data_ptr(), src.data_ptr(), src.numel()))
            return copy(dst, src, *args, **kwargs)

        for generation, masks in enumerate(generations):
            mask_queries.clear()
            if generation == 0:
                legacy._init_routes()
            else:
                legacy.refresh_routes()
            self.assertEqual(mask_queries, [0, 0, 1, 1])
            expected_rows = legacy.rows.cpu()
            mask_queries.clear()
            with patch.object(torch.Tensor, "copy_", track_copy):
                if generation == 0:
                    direct._init_routes()
                else:
                    direct.refresh_routes()
            self.assertEqual(mask_queries, [])
            self.assertEqual(len(uploads), generation + 1)
            self.assertEqual(uploads[-1], (direct.rows.data_ptr(), builds[-1], direct.rows.numel()))
            self.assertEqual(uploads[-1], uploads[0])
            self.assertEqual(direct.rows_host.is_pinned(), device.type == "cuda")
            self.assertEqual(direct.domains, legacy.domains)
            for node in direct.nodes:
                self.assertEqual(direct.outputs[node].shape, legacy.outputs[node].shape)
            torch.testing.assert_close(direct.rows, legacy.rows)

        # A corrupt domain length must be detected independently of the built table.
        node, offset, length = direct.domains[-1]
        direct.domains[-1] = (node, offset, length - 1)
        mask_queries.clear()
        with self.assertRaisesRegex(RuntimeError, "domain lengths disagree"):
            direct.check()
        self.assertEqual(mask_queries, [0, 0, 1, 1])

        # A library exporting both APIs must still use the fixed-routing layout.
        static = make_combine(True, False)
        mask_queries.clear()
        active = static._init_routes()
        self.assertEqual(mask_queries, [0, 0, 1, 1])
        self.assertEqual(len(builds), len(generations))
        self.assertEqual(static.rows.shape, (len(active), sum(map(len, masks))))

    @unittest.skipUnless(os.environ.get("RDMA_PROXY_TEST_CUDA") == "1", "requires CUDA opt-in")
    def test_empty_down_releases_all_groups_after_prior_stream_work(self):
        torch = self.torch
        import cuda.bindings.driver as cuda
        from empty_down import prepare_empty_down_publisher
        host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        status, device_pointer = cuda.cuMemHostGetDevicePointer(host.data_ptr(), 0)
        self.assertEqual(status, cuda.CUresult.CUDA_SUCCESS)
        address = torch.tensor([int(device_pointer)], dtype=torch.int64, device="cuda")
        stream = torch.cuda.current_stream()
        for groups in (1, 9):
            publish = prepare_empty_down_publisher(address, groups, stream)
            host.zero_()
            publish(stream)
            stream.synchronize()
            self.assertEqual(host.item(), groups)

    @unittest.skipUnless(os.environ.get("RDMA_PROXY_TEST_CUDA") == "1", "requires CUDA opt-in")
    def test_dynamic_intra_node_reduction_keeps_domain_bases_and_uses_live_tile_strides(self):
        torch = self.torch
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(
            Path(__file__).resolve().parents[3] / "quack_for_communication_overlap")))
        from intra_node_combine import contribution_indices
        from intra_node_combine_kernel import RegisterIntraNodeKernel
        width, tile, capacity = 64, 16, 4
        rows = torch.full((4, 2 * capacity + 2), -1, dtype=torch.int32, device="cuda")
        inputs = [torch.empty(capacity * width, dtype=torch.bfloat16, device="cuda") for _ in range(4)]
        output = torch.empty(2 * capacity * width, dtype=torch.bfloat16, device="cuda")
        args = (tuple(from_dlpack(x, assumed_align=16) for x in inputs), from_dlpack(rows),
                from_dlpack(output, assumed_align=16), None)
        kernel = RegisterIntraNodeKernel((capacity,) * 4, width, tile, 2, 8, 128, True, tile)
        kernel.source_tokens, kernel.dynamic_domain_capacity = 2 * capacity, capacity
        kernel.input_domains = ((0, capacity, 0, 2), (capacity, capacity, 2, 2))
        kernel.output_domains = ((0, capacity), (capacity, capacity))
        kernel.domain_peers, kernel.dynamic_strides, kernel.wait_for_inputs = 2, True, False
        kernel.lanes_per_group, kernel.prefetch_peers = 2, 2
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(kernel, *args, stream)
        for domains in (([1, 3, 1], [3]), ([], [2, 3, 1, 2]), ([2], [])):
            rows.fill_(-1)
            output.fill_(-9)
            expected = torch.full_like(output, -9)
            for node, masks in enumerate(domains):
                base = node * capacity
                valid = len(masks)
                acc = torch.zeros(valid, width, device="cuda")
                for peer, indices in enumerate(contribution_indices(masks, 2)):
                    source = 2 * node + peer
                    rows[source, -2:] = torch.tensor([len(indices), valid], device="cuda")
                    for j, idx in enumerate(indices):
                        rows[source, base + idx] = j
                        value = torch.arange(width, device="cuda") + (1 + node + peer + idx)
                        inputs[source][:len(indices) * width].view(-1, len(indices), tile)[:, j, :].copy_(
                            value.view(-1, tile))
                        acc[idx] += value
                expected[base * width:(base + valid) * width].copy_(
                    acc.view(valid, width // tile, tile).permute(1, 0, 2).reshape(-1))
            compiled(*args, stream)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get("RDMA_PROXY_TEST_CUDA") == "1", "requires CUDA opt-in")
    def test_one_compiled_original_order_combine_across_empty_and_growing_nodes(self):
        torch = self.torch
        from inter_node_combine import TokenOrderCombine
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(
            Path(__file__).resolve().parents[3] / "quack_for_communication_overlap")))
        width, tile, tokens = 64, 16, 5
        storage = [torch.empty(tokens * width, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        combine = None
        for domains in (([4, 1], []), ([], [2, 3, 4]), ([4], [4, 1])):
            views = [buf[:len(ids) * width].view(width // tile, len(ids), tile)
                     for buf, ids in zip(storage, domains)]
            expected = torch.zeros((tokens, width), device="cuda", dtype=torch.float32)
            for node, (view, ids) in enumerate(zip(views, domains)):
                for row, token in enumerate(ids):
                    value = torch.arange(width, device="cuda") + token + node
                    view[:, row, :].copy_(value.view(-1, tile))
                    expected[token] += value
            if combine is None:
                combine = TokenOrderCombine(views, domains, tokens, check=True, ctas=2, capacity_buffers=storage)
            else:
                combine.bind_routes(views, domains)
            torch.cuda.synchronize()
            combine.run()
            torch.testing.assert_close(combine.output, expected.to(combine.output.dtype), rtol=0, atol=0)
