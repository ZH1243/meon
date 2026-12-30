"""Delayed route ownership and the three-layer example's independent reference."""

from contextlib import ExitStack, nullcontext
import ctypes
from dataclasses import dataclass
from datetime import timedelta
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch
import weakref

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))


@dataclass
class DownInputs:
    A: object
    X: object
    cu_seqlens_m: object
    gather_work_table: object
    wave_ready_prefix: object
    scatter_row_addresses: object
    route_weights: object
    wave_work_ids: int = 1


def init_test_group(test):
    import torch.distributed as dist

    # A torchrun store survives group destruction. PyTorch 1.13 reuses
    # its first barrier key when another test initializes the default group.
    timeout = timedelta(seconds=30)
    store, rank, world = next(dist.rendezvous("env://", timeout=timeout))
    dist.init_process_group("gloo", store=dist.PrefixStore(test.id(), store),
                            rank=rank, world_size=world, timeout=timeout)
    test.addCleanup(dist.destroy_process_group)


def batched_experts(x, ids, w1, w2, scores):
    # Evaluate all selected experts per token in one batch. The example's
    # reference instead enumerates each owner's local experts.
    gate, other = (x[:, None, None, :] @ w1[ids]).chunk(2, dim=-1)
    value = ((torch.nn.functional.silu(gate) * other) @ w2[ids]).squeeze(2)
    return (scores[:, :, None] * value).sum(1)


@unittest.skipIf(torch is None, "requires PyTorch")
class DelayedBackwardTests(unittest.TestCase):
    def test_profile_driver_submits_identical_unsaved_forwards_in_both_modes(self):
        import run_forward

        def run(mode):
            ep = MagicMock(local_experts=8, num_experts=128, world_size=16, top_k=8, token_dimension=4, intermediate_size=3, num_tokens=7, num_forward_calls=3,
                           device=torch.device("cpu"), dtype=torch.float32)
            ep.forward_pass.return_value = (None, None)
            with patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), patch.object(torch.cuda, "set_device"), \
                    patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), \
                    patch.object(sys, "argv", ["run_forward.py", "--mode", mode, "--num_forward_calls=3"]), \
                    patch.object(run_forward, "initialize_proxy", return_value=ep) as initialize:
                run_forward.main()
            initialize.assert_called_once_with(["--num_forward_calls=3"], enable_backward=mode == "backward-enabled")
            ep.backward_pass.assert_not_called()
            self.assertEqual(ep.forward_pass.call_count, 3)
            return ep.forward_pass.call_args_list

        for forward, baseline in zip(run("forward-only"), run("backward-enabled")):
            self.assertEqual(forward.kwargs, {})
            self.assertEqual(baseline.kwargs, {"save_for_backward": False})
            for actual, expected in zip(forward.args, baseline.args):
                torch.testing.assert_close(actual, expected)

    def test_forward2_runs_three_chained_layers_per_step_on_one_forward_only_proxy(self):
        import run_forward2

        ep = MagicMock(local_experts=8, token_dimension=5, intermediate_size=3, num_tokens=9,
                       device=torch.device("cpu"), dtype=torch.float32)
        ep.__enter__.return_value = ep
        outputs, versions = [], []

        def forward(x, ids, scores, w1, w2):
            self.assertFalse(torch.is_grad_enabled())
            outputs.append(x + 1)
            versions.append((w1._version, w2._version))
            return outputs[-1], None

        ep.forward_pass.side_effect = forward
        argv = ["run_forward2.py", "--num_iterations=2", "--num_tokens=9"]
        with patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), patch.object(torch.cuda, "set_device"), \
                patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), patch.object(sys, "argv", argv), \
                patch.object(run_forward2, "initialize_proxy", return_value=ep) as initialize:
            run_forward2.main()
        initialize.assert_called_once_with(["--num_tokens=9"], enable_backward=False, num_forward_calls=6)
        ep.backward_pass.assert_not_called()
        calls = ep.forward_pass.call_args_list
        self.assertEqual(len(calls), 6)
        for i, call in enumerate(calls):
            x, ids, scores, w1, w2 = call.args
            self.assertEqual(call.kwargs, {})
            if i % 3:
                self.assertIs(x, outputs[i - 1])
                self.assertFalse(torch.equal(ids, calls[i - 1].args[1]))
                self.assertFalse(torch.equal(scores, calls[i - 1].args[2]))
            if i >= 3:
                self.assertIs(w1, calls[i - 3].args[3])
                self.assertIs(w2, calls[i - 3].args[4])
            self.assertEqual((w1._version, w2._version), versions[i])
        for index in (3, 4):
            self.assertEqual(len({call.args[index].data_ptr() for call in calls}), 3)
        self.assertIsNot(calls[3].args[0], outputs[2])
        self.assertFalse(torch.equal(calls[3].args[0], calls[0].args[0]))

    def test_forward2_checks_each_layer_against_the_composed_dense_reference(self):
        import run_forward
        import run_forward2

        torch.manual_seed(42)
        ep = Mock(local_experts=128, num_tokens=9, token_dimension=5, intermediate_size=3,
                  dtype=torch.float32, device="cpu")
        parameters = run_forward2.make_parameters(ep, check=True)
        corrupt = False

        def forward(x, ids, scores, w1, w2):
            output = batched_experts(x, ids, w1, w2, scores)
            if w1 is parameters[0][0]:
                output = output * 1.001  # A tolerated difference should stay out of the dense reference chain.
            if corrupt and w1 is parameters[1][0]:
                output = output + 1
            return output, None

        ep.forward_pass.side_effect = forward
        with patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), \
                patch.object(run_forward, "gather", lambda x: x.clone()), \
                patch.object(run_forward.dist, "get_rank", return_value=0), patch.object(run_forward.dist, "all_reduce"), \
                patch.object(run_forward2, "check_forward", wraps=run_forward.check_forward) as checks:
            run_forward2.forward_step(ep, parameters, step=0, check=True)
            first, second, third = checks.call_args_list
            self.assertFalse(torch.equal(first.args[5], second.args[0]))
            self.assertFalse(torch.equal(second.args[5], third.args[0]))
            corrupt = True
            with self.assertRaisesRegex(AssertionError, "layer 2 output"):
                run_forward2.forward_step(ep, parameters, step=1, check=True)

    def test_forward2_deferral_flags_and_elapsed_time_through_close(self):
        import run_forward2

        ep = MagicMock(local_experts=8, token_dimension=5, intermediate_size=3, num_tokens=9,
                       device=torch.device("cpu"), dtype=torch.float32)
        ep.__enter__.return_value = ep
        ep.forward_pass.side_effect = lambda x, *args: (x, None)
        flags = ["--inter-node-combine-per-group", "--down-output-reset=end-of-iteration",
                 "--defer-iteration-completion"]
        for check in (False, True):
            args = ["run_forward2.py", "--mode=forward-only", "--num_iterations=1", *flags]
            args.append("--check" if check else "--report-timings")
            ticks = iter((0, 1, 3, 4, 7, 8, 12, 18))

            def clock():
                now = next(ticks)
                if now == 18:
                    ep.__exit__.assert_called_once()
                return now * 1000000

            with self.subTest(check=check), patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), \
                    patch.object(torch.cuda, "set_device"), patch.object(torch.cuda, "current_stream"), \
                    patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), \
                    patch.object(sys, "argv", args), patch.object(run_forward2, "dist"), \
                    patch.object(run_forward2, "time", SimpleNamespace(perf_counter_ns=clock)), \
                    patch.object(run_forward2, "check_forward", side_effect=lambda *a, **kw: a[-1]) as validate, \
                    patch.object(run_forward2, "initialize_proxy", return_value=ep) as initialize, \
                    patch("builtins.print") as report:
                run_forward2.main()
                initialize.assert_called_once_with(flags, enable_backward=False, num_forward_calls=3)
                self.assertEqual(validate.call_count, 3 if check else 0)
                if not check:
                    report.assert_called_once_with("meon_forward_timing rank=1 end_to_end_ms=18.0000 "
                                                   "return_ms=2.0000,3.0000,4.0000", flush=True)

    def test_example_reservations_reach_proxy_setup_independently(self):
        from meon import session
        import run_meon2

        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8",
                   RDMA_DEVICE_MAP="nic0,nic1,nic2,nic3,nic4,nic5,nic6,nic7")
        cases = (
            ([], (3, 1.5, 1.5)),
            (["--reserve-saved-forward-slots=2", "--saved-for-backward-slot-capacity-factor=0.75",
              "--up-gemm-workspace-capacity-factor=2"], (2, 0.75, 2.0)),
            (["--num-moe-layers=0", "--saved-row-capacity-factor=1.25"], (0, 1.25, 1.5)),
        )
        with patch.dict(os.environ, env), patch.object(torch.cuda, "set_device"), patch.object(torch, "manual_seed"), \
                patch.object(run_meon2, "initialize_proxy", wraps=session.initialize_proxy) as initialize, \
                patch.object(session.worker, "import_torch_for_proxy", return_value=torch), \
                patch.object(session.worker, "load_proxy_library"), \
                patch.object(session.worker, "proxy_iterations", side_effect=RuntimeError("stop before CUDA")) as launch:
            for flags, expected in cases:
                with self.subTest(flags=flags), patch.object(sys, "argv", ["run_meon2.py", "--num_iterations=3", *flags]):
                    with self.assertRaisesRegex(RuntimeError, "stop before CUDA"):
                        run_meon2.main()
                    initialize.assert_called_with(flags, num_forward_calls=9)
                    argv, settings = launch.call_args.args[1], launch.call_args.kwargs
                    proxy = settings["training"]
                    self.assertEqual((proxy._reserve_saved_forward_slots, proxy._saved_for_backward_slot_capacity_factor,
                                      settings["up_gemm_workspace_capacity_factor"]), expected)
                    self.assertEqual([arg for arg in argv if arg.startswith("--num_iterations=")][-1],
                                     "--num_iterations=9")

    def test_reference_tolerance_covers_cancellation_and_detects_a_missing_small_token(self):
        from run_meon2 import check_values

        expected = torch.ones(128, 8)
        expected[-1] *= 1e4
        expected[:, 0] = 0
        actual = expected.clone()
        actual[-1, 0] = 80
        check_values(actual, expected, "large token cancellation")
        actual[0].zero_()
        with self.assertRaises(AssertionError):
            check_values(actual, expected, "missing small token")

    def test_weight_check_detects_a_missing_tile_and_a_write_to_an_empty_expert(self):
        from run_meon2 import check_values

        expected = torch.ones(2, 40, 65)
        expected[0, 32:, 32:64] *= 1e-4
        expected[1].zero_()
        actual = expected.to(torch.bfloat16)
        check_values(actual, expected, "rounded weights")
        actual[0, 32:, 32:64].zero_()
        with self.assertRaises(AssertionError):
            check_values(actual, expected, "missing low-magnitude tile")
        actual.copy_(expected)
        actual[1, 0, 0] = 0.001
        with self.assertRaises(AssertionError):
            check_values(actual, expected, "inactive expert")

    def test_replay_owns_live_operands_across_overwrite_and_an_empty_route(self):
        self.check_replay_with_overwritten_operands(reserve=False)

    def test_reserved_replay_owns_wave_scatter_and_return_maps_in_reverse(self):
        self.check_replay_with_overwritten_operands(reserve=True)

    def check_replay_with_overwritten_operands(self, reserve):
        from down_wave_schedule import DownWaveGeometry, DxWave, input_gradient_inputs
        from meon.saved_forward import SavedForward, SavedForwardPool
        from meon.score_gradients import packed_score_slots, scatter_score_gradients
        from rdma_proxy_worker import DownProjectionRunner

        pool = torch.empty(8, 3)
        indices = torch.empty(8, dtype=torch.int32)
        wave_table = torch.empty(4, 4, dtype=torch.int32)
        prefix = torch.empty(3, dtype=torch.int32)
        addresses = torch.empty(8, 2, dtype=torch.long)
        weights = torch.empty(8)
        codes = torch.empty(8, dtype=torch.int16)
        x3 = torch.empty(7, dtype=torch.int32)
        up = SimpleNamespace(torch=torch, x_pool=pool, gemm_dimension=4, pooled_a_idx=indices,
                             output_storage=torch.empty(8, 2), pooled_index_storage=indices,
                             table_storage=wave_table)
        down = DownProjectionRunner.__new__(DownProjectionRunner)
        down.up, down.torch = up, torch
        down.output_reset_policy, down.combine, down.combine_rows = "end-of-iteration", True, 3
        down.registered_outputs = [torch.empty(3, 4) for _ in range(2)]
        clear = Mock()
        down.reset_start, down.reset_end = clear.start, clear.done
        down._written_output_rows = None
        down.return_exchange = SimpleNamespace(rows_host=torch.empty(2, dtype=torch.long))
        down.intra_node_combine = Mock()
        down.score_bases = torch.tensor([1000, 2000], dtype=torch.long)
        down.score_storage = SimpleNamespace(scores=torch.empty(2, 3, 8))
        down.combine_tile_n = 2
        inverse = down.combine_output_to_input = torch.empty(2, 7, dtype=torch.long)
        meta = SimpleNamespace(node=1, staging=SimpleNamespace(source=pool[:7]),
                               plan=SimpleNamespace(x3=x3, node_offsets=torch.tensor([0, 2, 5])))
        down.weights = torch.empty(3, 2, 3)
        down.inputs = SimpleNamespace(scatter_row_addresses=addresses)
        down.packed_score_codes = codes
        buffer_pool = SavedForwardPool(meta, down, DownWaveGeometry(0, 2, 3, 1, 2), inverse, 3, 4) if reserve else None
        live = []
        counts = ([1, 2], [0, 0], [2, 1])
        # Duplicate destinations in two original slots, gaps in the expert
        # boundaries, and three return groups sharing an N-tile stride.
        for layer, order in enumerate(([6, 2, 6], [], [4, 4, 1, 2])):
            rows = len(order)
            pool.copy_(torch.arange(24).reshape_as(pool) + 100 * layer)
            indices[:rows] = torch.tensor(order, dtype=indices.dtype)
            slot = buffer_pool.acquire(rows) if reserve else None
            up.saved_h = slot.h[:rows] if reserve else torch.empty(rows, 4)
            up.saved_h.copy_(torch.arange(rows * 4).view(rows, 4) + 200 * layer)
            version = up.saved_h._version
            up.work_table = wave_table[:min(3, rows)]
            up.weights = torch.full((3, 4, 3), layer + 1.).mT
            down.weights = torch.full((3, 2, 3), 10. + layer)
            down.routes = rows
            down.return_exchange.rows_host.copy_(torch.tensor(counts[layer]))
            inverse.copy_(torch.arange(14).reshape_as(inverse) + 14 * layer)
            x3.copy_(torch.arange(7).roll(layer))
            weights.copy_(torch.arange(8) + layer * 0.25)
            down.route_weights = weights[:rows]
            sources = torch.tensor([1, 0, 1] if rows == 3 else [0, 0, 1, 1][:rows], dtype=torch.long)
            slots = torch.tensor([5, 1, 3] if rows == 3 else [2, 7, 0, 6][:rows], dtype=torch.long)
            codes[:rows] = (sources << 3) | slots
            down.packed_score_codes = codes[:rows]
            compact = torch.tensor([1, 0, 0] if rows == 3 else [0, 1, 0, 0][:rows], dtype=torch.long)
            addresses[:rows, 0] = down.score_bases[sources] + 8 * compact
            addresses[:rows, 1] = 8 * down.return_exchange.rows_host[sources]
            wave_table.fill_(layer)
            prefix.copy_(torch.tensor([1, 2, 3]) + layer)
            offsets = torch.tensor([0, 0, min(2, rows), rows])
            down.inputs = DownInputs(pool, pool, offsets, up.work_table, prefix, addresses[:rows], weights[:rows])
            if reserve and rows:
                # Save the dX schedule, then overwrite both native views in the next forward.
                down.dx_wave = DxWave(up.work_table, prefix, 2)
                down.inputs.gather_work_table = torch.full_like(up.work_table, -9)
                down.inputs.wave_ready_prefix = torch.full_like(prefix[:1], -9)
            else:
                down.dx_wave = None
            down.publish_empty_down = Mock()
            saved = SavedForward(meta, down, validate=False, slot=slot)
            self.assertEqual(saved.h.data_ptr(), up.saved_h.data_ptr())
            self.assertEqual(up.saved_h._version, version)
            live.append((saved, order, sources, slots, compact, addresses[:rows].clone(), up.weights, down.weights))

        up.saved_h = None
        for slab in (pool, wave_table, prefix, addresses, weights, codes, x3, indices, down.return_exchange.rows_host,
                     inverse):
            slab.fill_(-1)
        for layer in (2, 1, 0):
            saved, order, sources, slots, compact, original_addresses, w1, w2 = live[layer]
            with saved.replay(down) as replay:
                rows = len(order)
                expected_x = torch.arange(24).reshape_as(pool)[torch.tensor(order, dtype=torch.long)] + layer * 100
                torch.testing.assert_close(saved.packed_x, expected_x.float())
                torch.testing.assert_close(replay.up.saved_h, (torch.arange(32).view(8, 4)[:rows] + layer * 200).float())
                self.assertIs(replay.up.weights, w1)
                self.assertIs(replay.weights, w2)
                self.assertEqual(replay.combine_valid_rows.tolist(), counts[layer])
                expected_inverse = (torch.arange(14).reshape_as(inverse) + 14 * layer)[:, :min(2, rows)]
                torch.testing.assert_close(replay.combine_output_to_input, expected_inverse)
                self.assertEqual(saved.local_x3.tolist(), torch.arange(7).roll(layer)[2:5].tolist())
                torch.testing.assert_close(replay.route_weights, torch.arange(rows).float() + layer * 0.25)
                if rows:
                    self.assertIs(input_gradient_inputs(replay), replay.inputs)
                    self.assertEqual(replay.inputs.wave_work_ids, 2 if reserve else 1)
                    self.assertEqual(replay.inputs.cu_seqlens_m.tolist(), [0, 0, 2, rows])
                    self.assertEqual(replay.inputs.wave_ready_prefix.tolist(), [1 + layer, 2 + layer, 3 + layer])
                    self.assertTrue((replay.inputs.gather_work_table == layer).all())
                    torch.testing.assert_close(replay.inputs.scatter_row_addresses, original_addresses)
                decoded = packed_score_slots(meta, replay.up, replay)
                torch.testing.assert_close(decoded[0], sources)
                torch.testing.assert_close(decoded[1], slots)
                partials = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3) + 1
                scatter_score_gradients(replay, *decoded, partials)
                expected_scores = torch.zeros_like(down.score_storage.scores)
                for row in range(rows):
                    expected_scores[sources[row], compact[row], slots[row]] = partials[row].sum()
                torch.testing.assert_close(down.score_storage.scores, expected_scores)
                for buf in replay.registered_outputs:
                    buf.fill_(17)
                producer, combined = object(), object()
                clear.reset_mock()
                with patch.object(torch.cuda, "stream", return_value=nullcontext()) as select:
                    replay.enqueue_reset_after_combine(clear.stream, producer, combined)
                select.assert_called_once_with(clear.stream)
                self.assertEqual(clear.mock_calls, [call.stream.wait_event(producer), call.stream.wait_event(combined),
                                                   call.start.record(), call.done.record()])
                for buf, written in zip(replay.registered_outputs, counts[layer]):
                    self.assertFalse(buf[:written].any())
                    self.assertTrue((buf[written:] == 17).all())
            self.assertEqual(down._written_output_rows, counts[layer])
        self.assertEqual(down.intra_node_combine.refresh_routes.call_count, 3)
        down.intra_node_combine.refresh_routes.side_effect = RuntimeError("failed route binding")
        with self.assertRaisesRegex(RuntimeError, "failed route binding"), live[0][0].replay(down):
            self.fail("unexpected replay after a mapping error")
        self.assertIs(down.return_exchange.down, down)

    def test_example_checks_composed_gradients_and_updates_after_reverse_schedule(self):
        import run_meon2 as example

        def run(corrupt_slots=False):
            torch.manual_seed(35)
            ep = Mock(dtype=torch.float32, device="cpu", num_tokens=9, token_dimension=5)
            parameters = [(torch.randn(128, 5, 6) * 0.3, torch.randn(128, 3, 5) * 0.4) for _ in range(3)]
            events = []

            def forward(x, ids, scores, w1, w2):
                layer = next(i for i, (w, _) in enumerate(parameters) if w is w1)
                events.append(("F", layer))
                leaves = tuple(t.detach().requires_grad_() for t in (x, w1, w2, scores))
                tokens, first, second, p = leaves
                out = batched_experts(tokens, ids, first, second, p)
                return out.detach(), (out, leaves, layer, w1._version, w2._version)

            def backward(grad, ctx):
                out, leaves, layer, v1, v2 = ctx
                self.assertEqual((v1, v2), tuple(w._version for w in parameters[layer]))
                events.append(("B", layer))
                dx, dw1, dw2, ds = torch.autograd.grad(out, leaves, grad)
                return dx, dw1, dw2, ds.roll(1, dims=1) if corrupt_slots and layer == 1 else ds

            ep.forward_pass, ep.backward_pass = forward, backward
            with patch.object(example, "gather", lambda x: x.detach().clone()), \
                    patch.object(example.dist, "get_rank", return_value=0), patch.object(example.dist, "all_reduce"):
                for step in range(2):
                    versions = [tuple(w._version for w in pair) for pair in parameters]
                    example.training_step(ep, parameters, step, check=True)
                    self.assertEqual(events, [("F", 0), ("F", 1), ("F", 2), ("B", 2), ("B", 1), ("B", 0)])
                    events.clear()
                    for prev, pair in zip(versions, parameters):
                        self.assertEqual(tuple(w._version for w in pair), tuple(v + 1 for v in prev))

        run()
        with self.assertRaisesRegex(AssertionError, "layer 2 dScores"):
            run(corrupt_slots=True)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("2", "8"), "requires two or eight torchrun ranks")
    def test_sharded_reference_matches_a_single_composed_autograd_graph(self):
        import run_forward
        import run_meon2 as example
        import torch.distributed as dist

        init_test_group(self)
        rank = dist.get_rank()
        world = dist.get_world_size()
        per_gpu = 16 if world == 8 else 2
        experts = world * per_gpu
        local = slice(rank * 4, (rank + 1) * 4)
        owned = slice(rank * per_gpu, (rank + 1) * per_gpu)
        generator = torch.Generator().manual_seed(91)
        value = torch.randn(4 * world, 5, generator=generator).requires_grad_()
        layers, outputs, routes, parameters = [], [], [], []
        for layer in range(3):
            if world == 8:
                from stack_routes import layer_route
                # Build the same full graph on every rank, including the
                # checked example's empty odd GPUs and zero-weight routes.
                ep = SimpleNamespace(num_tokens=len(value), num_experts=experts, top_k=8, world_size=world, device="cpu")
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(112 + layer)
                    ids, scores = layer_route(ep, 0, layer, True)
            else:
                ids = torch.rand(8, 4, generator=generator).topk(2).indices
                if layer == 1:
                    ids = torch.tensor([1, 0]).expand_as(ids)
                scores = torch.rand(8, 2, generator=generator)
                scores[0, 1] = 0
            w1 = torch.randn(experts, 5, 6, generator=generator).mul_(0.5).requires_grad_()
            w2 = torch.randn(experts, 3, 5, generator=generator).mul_(0.6).requires_grad_()
            layers.append((value, w1, w2, scores.requires_grad_()))
            value = batched_experts(value, ids, w1, w2, scores)
            outputs.append(value.detach()[local])
            routes.append((ids[local], scores.detach()[local]))
            parameters.append((w1.detach()[owned], w2.detach()[owned]))
        dy = torch.randn(value.shape, generator=generator)
        all_grads = torch.autograd.grad(value, [t for layer in layers for t in layer], dy)
        gradients = []
        for index in range(0, len(all_grads), 4):
            dx, dw1, dw2, ds = all_grads[index:index + 4]
            gradients.append((dx[local], dw1[owned], dw2[owned], ds[local]))

        # PyTorch 1.13 Gloo implements list all_gather. Production uses NCCL's
        # contiguous all_gather_into_tensor for the same rank-major ordering.
        def gather(tensor):
            parts = [torch.empty_like(tensor.contiguous()) for _ in range(world)]
            dist.all_gather(parts, tensor.contiguous())
            return torch.cat(parts)

        with patch.object(example, "gather", gather):
            example.check_stack(layers[0][0].detach()[local], routes, parameters, dy[local], outputs, gradients)
        with patch.object(run_forward, "gather", gather):
            reference = layers[0][0].detach()[local]
            for (ids, scores), (w1, w2), output in zip(routes, parameters, outputs):
                reference = run_forward.check_forward(reference, ids, scores, w1, w2, output).to(output.dtype)
            torch.testing.assert_close(reference, outputs[-1])


@unittest.skipIf(torch is None, "requires PyTorch")
class CallerExampleTests(unittest.TestCase):
    def test_h800_profile_matches_explicit_flags_at_launch(self):
        import run_forward4
        import run_meon4
        from meon import session

        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8",
                   RDMA_DEVICE_MAP="nic0,nic1,nic2,nic3,nic4,nic5,nic6,nic7")
        for example in (run_forward4, run_meon4):
            backward = example is run_meon4
            argv = [example.__file__, "--forward-sleep-ms=2.0"]
            flags = ["--epoch-receivers", "--fixed-order"]
            if backward:
                argv.append("--trace-up-launch")
                flags.append("--backward-down-act-pingpong")
            with self.subTest(example=example.__name__), patch.dict(os.environ, env), \
                    patch.object(torch.cuda, "set_device"), patch.object(example, "dist"), \
                    patch.object(session.worker, "import_torch_for_proxy", return_value=torch), \
                    patch.object(session.worker, "load_proxy_library"), \
                    patch.object(session.worker, "proxy_iterations", side_effect=RuntimeError("stop before CUDA")) as launch:
                for extra in ([], flags):
                    with patch.object(sys, "argv", argv + extra), self.assertRaisesRegex(RuntimeError, "stop before CUDA"):
                        example.main()
                    settings = launch.call_args.kwargs
                    ep = settings["training"]
                    self.assertTrue(ep.epoch_receivers and ep.fixed_order)
                    self.assertIs(ep.enable_backward, backward)
                    self.assertIs(settings["down_options"].backward_down_act_pingpong, backward)
                    self.assertIs(settings["trace_up_launch"], backward)
                short, explicit = launch.call_args_list
                self.assertEqual(short.args[1], explicit.args[1])
                self.assertEqual(short.kwargs["down_options"], explicit.kwargs["down_options"])

    def test_persistent_example_timings_include_close_and_last_update(self):
        import run_forward4
        import run_meon4

        for example, fixed, epochs in ((run_forward4, False, False), (run_forward4, True, False),
                                       (run_forward4, True, True), (run_forward4, False, True),
                                       (run_meon4, False, False), (run_meon4, False, True),
                                       (run_meon4, True, False), (run_meon4, True, True)):
            with self.subTest(example=example.__name__, fixed=fixed, epochs=epochs), ExitStack() as stack:
                now = 0
                closed = False

                def barrier():
                    nonlocal now
                    self.assertFalse(closed)
                    now += 2

                def advance(*args, **kwargs):
                    nonlocal now
                    self.assertFalse(closed)
                    now += 1
                    return kwargs["out"], None

                def close(*args):
                    nonlocal closed, now
                    closed = True
                    now += 10

                def synchronize():
                    nonlocal now
                    if closed:
                        now += 100

                ep = MagicMock(local_experts=8, num_experts=128, world_size=16, num_tokens=9,
                               token_dimension=5, intermediate_size=3, top_k=8, dtype=torch.float32, device="cpu",
                               fixed_order=fixed, epoch_receivers=epochs)
                ep.__enter__.return_value = ep
                ep.__exit__.side_effect = close
                ep.forward_pass = advance
                ep.backward_pass = lambda *args, **kwargs: advance(*args, **kwargs)[0]
                argv = [example.__file__, "--num_iterations=1", "--report-timings", "--report-peak-memory"]
                if not fixed:
                    argv.append("--no-fixed-order")
                if not epochs:
                    argv.append("--no-epoch-receivers")
                stack.enter_context(patch.dict(os.environ, RANK="1", LOCAL_RANK="1"))
                stack.enter_context(patch.object(sys, "argv", argv))
                initialize = stack.enter_context(patch.object(example, "initialize_proxy", return_value=ep))
                stack.enter_context(patch.object(example.time, "perf_counter_ns", lambda: now * 1_000_000))
                init = stack.enter_context(patch.object(example.dist, "init_process_group"))
                destroy = stack.enter_context(patch.object(example.dist, "destroy_process_group"))
                stack.enter_context(patch.object(example.dist, "get_world_size", return_value=16))

                def gather(schedules, schedule):
                    ep.__enter__.assert_called_once()
                    self.assertEqual(now, 0)
                    self.assertEqual(schedule, (1, False, True, True) if example is run_meon4 else (1, False, True))
                    schedules[:] = [schedule] * 16

                vote = stack.enter_context(patch.object(example.dist, "all_gather_object", side_effect=gather))
                waits = stack.enter_context(patch.object(example.dist, "barrier", side_effect=barrier))
                stack.enter_context(patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()))
                stack.enter_context(patch.multiple(torch.cuda, set_device=Mock(), reset_peak_memory_stats=Mock(),
                                                   current_stream=lambda *_: SimpleNamespace(synchronize=synchronize),
                                                   max_memory_allocated=lambda: 1, max_memory_reserved=lambda: 2))
                report = stack.enter_context(patch("builtins.print"))
                example.main()
                init.assert_called_once_with("gloo")
                destroy.assert_called_once_with()
                # Training keeps its per-layer barriers even with fixed order.
                self.assertEqual(vote.call_count, int(fixed or epochs))
                self.assertEqual(initialize.call_args.args, (argv[4:],))
                passes = 3 if example is run_forward4 else 6
                self.assertEqual(waits.call_count, 1 if fixed and example is run_forward4 else 1 + passes)
                if example is run_forward4:
                    elapsed = 13 if fixed else 19
                    timing = f"meon_forward_timing rank=1 end_to_end_ms={elapsed:.4f} return_ms=1.0000,1.0000,1.0000"
                else:
                    timing = "meon_training_timing rank=1 end_to_end_ms=128.0000"
                report.assert_has_calls([call(timing, flush=True),
                                         call("rank=1 peak_allocated_bytes=1 peak_reserved_bytes=2", flush=True)])

    def test_fixed_order_schedule_mismatch_closes_before_any_forward(self):
        import run_forward4

        ep = MagicMock(fixed_order=True, epoch_receivers=True)
        ep.__enter__.return_value = ep

        def disagree(schedules, schedule):
            schedules[:] = [schedule, (schedule[0] + 1, *schedule[1:])]

        argv = [run_forward4.__file__, "--num_iterations=2"]
        with patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), patch.object(sys, "argv", argv), \
                patch.object(torch.cuda, "set_device"), patch.object(run_forward4, "dist") as dist, \
                patch("stack_routes.dist", dist), \
                patch.object(run_forward4, "initialize_proxy", return_value=ep):
            dist.get_world_size.return_value = 2
            dist.all_gather_object.side_effect = disagree
            with self.assertRaisesRegex(ValueError, "fixed-order ranks must agree"):
                run_forward4.main()
        ep.forward_pass.assert_not_called()
        ep.__exit__.assert_called_once()
        dist.barrier.assert_not_called()
        dist.destroy_process_group.assert_called_once()

    def test_routing_shapes_and_empty_odd_ranks(self):
        from stack_routes import layer_route

        for world, experts in [(w, e) for w in (8, 16) for e in (64, 128, 256)]:
            for k in (4, 8, 16):
                ep = SimpleNamespace(num_tokens=9, num_experts=experts, world_size=world,
                                     top_k=k, device="cpu")
                for layer in range(3):
                    ids, scores = layer_route(ep, 1 - layer, layer, True)
                    self.assertEqual(ids.shape, (9, k))
                    self.assertEqual(scores.shape, ids.shape)
                    self.assertTrue((ids < experts).all() and (ids >= 0).all())
                    self.assertTrue(((ids // (experts // world)) % 2 == 0).all())
                    self.assertTrue((ids.sort(dim=1).values.diff(dim=1) > 0).all())
                    self.assertTrue((scores[:2, layer] == 0).all())

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("2", "8", "16"), "requires torchrun")
    def test_v4_pass_barriers_across_gloo(self):
        import run_forward4
        import run_meon4
        import torch.distributed as dist

        init_test_group(self)
        ep = SimpleNamespace(world_size=dist.get_world_size(), num_experts=128, top_k=8, num_tokens=9,
                             token_dimension=5, intermediate_size=3, dtype=torch.float32, device="cpu")
        ep.local_experts = ep.num_experts // ep.world_size
        parameters = run_meon4.make_parameters(ep, False)
        forward_buffers = run_forward4.allocate_buffers(ep)
        training_buffers = run_meon4.allocate_buffers(ep, False)
        calls = []

        def forward(*args, out):
            calls.append(("F", waits.call_count))
            return out.zero_(), None

        def backward(*args, out):
            calls.append(("B", waits.call_count))
            return tuple(t.zero_() for t in out)

        ep.forward_pass, ep.backward_pass = forward, backward
        with patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), \
                patch.object(dist, "barrier", wraps=dist.barrier) as waits:
            for step in range(2):
                run_forward4.forward_step(ep, parameters, forward_buffers, step, False)
                run_meon4.training_step(ep, parameters, training_buffers, step, False)
            self.assertEqual(calls, [(kind, i) for i, kind in enumerate("FFFFFFBBB" * 2, 1)])
            self.assertEqual(waits.call_count, 18)
            run_meon4.training_step(ep, parameters, training_buffers, 2, False, backward_barrier=False)
            self.assertEqual(calls[-6:], [("F", 19), ("F", 20), ("F", 21)] + [("B", 21)] * 3)
            self.assertEqual(waits.call_count, 21)
        options = SimpleNamespace(num_iterations=2, check=False, report_timings=False)
        run_forward4.agree_fixed_schedule(options)
        options.report_timings = dist.get_rank() == 0
        with self.assertRaisesRegex(ValueError, "fixed-order ranks must agree"):
            run_forward4.agree_fixed_schedule(options)

    def test_v4_backward_barriers_follow_completed_updates(self):
        import run_meon4

        events = []
        tensor = Mock(is_cuda=True)
        weight = SimpleNamespace(add_=lambda grad, *, alpha: events.append(grad))
        parameters = [(weight, weight)] * 3
        gradients = [(tensor, f"dw1.{i}", f"dw2.{i}", None) for i in (1, 2, 3)]
        buffers = run_meon4.StackBuffers(tensor, (1, 2, 3), tensor, tuple(gradients))
        stream = SimpleNamespace(synchronize=lambda: events.append("sync"))
        ep = SimpleNamespace(device=torch.device("cuda:1"), forward_pass=lambda *args, out: (out, out),
                             backward_pass=lambda *args, out: out)

        def scope(name):
            if name == "meon/backward/barrier":
                events.append("enter")
            return nullcontext()

        update3, update2, update1 = [[f"dw1.{i}", f"dw2.{i}"] for i in (3, 2, 1)]
        barrier = ["enter", "barrier"]
        sync_barrier = ["sync", *barrier]
        with patch.object(run_meon4, "layer_route", return_value=(None, None)), \
                patch.object(run_meon4, "check_stack"), patch.object(torch.cuda.nvtx, "range", scope), \
                patch.object(torch.cuda, "current_stream", return_value=stream) as current, \
                patch.object(run_meon4.dist, "barrier", side_effect=lambda: events.append("barrier")):
            for check, enabled, expected in (
                (False, True, barrier + update3 + sync_barrier + update2 + sync_barrier + update1),
                (False, False, update3 + update2 + update1),
                (True, True, barrier * 3 + update3 + update2 + update1),
            ):
                with self.subTest(check=check, backward_barrier=enabled):
                    events.clear()
                    current.reset_mock()
                    run_meon4.training_step(ep, parameters, buffers, 0, check, backward_barrier=enabled)
                    self.assertEqual(events, ["barrier"] * 3 + expected)
                    self.assertEqual(current.call_args_list, [call(ep.device)] * expected.count("sync"))

    def test_forward_sleep_only_between_consecutive_forwards(self):
        import run_forward3
        import run_forward4
        import run_meon3
        import run_meon4

        # Exercise sleep ordering relative to the optional per-forward barrier.
        worker_args = ["--inter-node-combine-per-group", "--down-output-reset=end-of-iteration",
                       "--defer-iteration-completion", "--trace-up-launch", "--no-fixed-order", "--no-epoch-receivers"]
        pause = 0.00025  # time.sleep takes seconds
        forwards = ["F", pause, "F", pause, "F"]
        aligned = ["barrier", "F", pause, "barrier", "F", pause, "barrier", "F"]
        for example, schedule in ((run_forward3, forwards + [pause] + forwards),
                                  (run_forward4, aligned + [pause] + aligned),
                                  (run_meon3, (forwards + ["B"] * 3) * 2),
                                  (run_meon4, (aligned + ["barrier", "B"] * 3) * 2)):
            for ms in (None, 0, 0.25):
                args = [] if ms is None else [f"--forward-sleep-ms={ms}"]
                if example is run_meon4 and ms == 0:
                    args.append("--no-backward-barrier")
                with self.subTest(example=example.__name__, args=args):
                    events = []
                    ep = MagicMock(local_experts=8, num_experts=128, world_size=16, num_tokens=9, token_dimension=5, intermediate_size=3,
                                   top_k=8, dtype=torch.float32, device="cpu", fixed_order=False, epoch_receivers=False)
                    ep.__enter__.return_value = ep

                    def forward(*inputs, out):
                        events.append("F")
                        return out.zero_(), None

                    def backward(*inputs, out):
                        events.append("B")
                        return tuple(t.zero_() for t in out)

                    ep.forward_pass, ep.backward_pass = forward, backward
                    argv = [example.__file__, "--num_iterations=2", *args, *worker_args]
                    with patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), patch.object(torch.cuda, "set_device"), \
                            patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), \
                            patch.object(example.dist, "init_process_group"), patch.object(example.dist, "destroy_process_group"), \
                            patch.object(example.dist, "barrier", side_effect=lambda: events.append("barrier")), \
                            patch.object(sys, "argv", argv), patch.object(example.time, "sleep", events.append), \
                            patch.object(example, "initialize_proxy", return_value=ep) as initialize:
                        example.main()
                    init_args = (dict(persistent=True, statistics_mode="disabled")
                                 if example in (run_forward4, run_meon4)
                                 else dict(num_forward_calls=6))
                    if example in (run_forward3, run_forward4):
                        init_args["enable_backward"] = False
                    initialize.assert_called_once_with(worker_args, caller_allocated_outputs=True, **init_args)
                    ep.__exit__.assert_called_once_with(None, None, None)
                    expected = (aligned + ["B"] * 3) * 2 if "--no-backward-barrier" in args else schedule
                    self.assertEqual(events, expected if ms else [event for event in expected if event != pause])

    def test_forward_sleep_rejects_invalid_durations_before_setup(self):
        import run_forward3
        import run_meon3
        import run_forward4
        import run_meon4

        for example in (run_forward3, run_meon3, run_forward4, run_meon4):
            for value in ("-1", "nan", "inf"):
                argv = [example.__file__, f"--forward-sleep-ms={value}"]
                with self.subTest(example=example.__name__, value=value), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stderr"), patch.object(torch.cuda, "set_device") as setup, \
                        self.assertRaises(SystemExit) as error:
                    example.main()
                self.assertEqual(error.exception.code, 2)
                setup.assert_not_called()

    def test_configured_buffer_footprints(self):
        import run_forward3
        import run_meon3

        ep = SimpleNamespace(local_experts=8, num_tokens=8192, token_dimension=7168, intermediate_size=2048, top_k=8,
                             dtype=torch.bfloat16, device="meta")
        forward = run_forward3.allocate_buffers(ep)
        buffers = run_meon3.allocate_buffers(ep, check=False)
        by_id = {id(t): t for t in (buffers.x, *buffers.outputs, buffers.grad_output)}
        self.assertEqual(len(by_id), 2)
        for outputs in buffers.gradients:
            by_id.update((id(t), t) for t in outputs)
        self.assertEqual(len(by_id), 5)
        self.assertEqual(sum(t.numel() * t.element_size() for t in forward), 224 * 2**20)
        self.assertEqual(sum(t.numel() * t.element_size() for t in by_id.values()), 896.25 * 2**20)
        _, dw1, dw2, ds = buffers.gradients[0]
        self.assertEqual((tuple(dw1.shape), dw1.stride()), ((8, 7168, 4096), (7168 * 4096, 1, 7168)))
        self.assertTrue(dw2.is_contiguous() and ds.is_contiguous())
        self.assertEqual(ds.dtype, torch.float32)

        ep.local_experts = 16  # 128 global experts on one node
        local = run_meon3.allocate_buffers(ep, check=False)
        unique = {id(t): t for grads in local.gradients for t in grads}
        self.assertEqual(len(unique), 5)
        self.assertEqual(sum(t.numel() * t.element_size() for t in unique.values()), 1568.25 * 2**20)
        self.assertEqual(local.gradients[0][1].shape, (16, 7168, 4096))

    def test_forward3_and_4_reuse_two_addresses_and_keep_independent_reference(self):
        import run_forward3
        import run_forward4

        torch.testing.assert_close(self._run_checked_forward(run_forward3), self._run_checked_forward(run_forward4),
                                   rtol=0, atol=0)

    def _run_checked_forward(self, example):
        import run_forward

        ep = MagicMock(local_experts=128, num_experts=128, world_size=16, top_k=8, num_tokens=9, token_dimension=5, intermediate_size=3,
                       dtype=torch.float32, device="cpu", fixed_order=False, epoch_receivers=False)
        ep.__enter__.return_value = ep
        calls, references = [], []

        def forward(x, ids, scores, w1, w2, *, out):
            self.assertFalse(torch.is_grad_enabled())
            calls.append((x.data_ptr(), out.data_ptr()))
            out.copy_(batched_experts(x, ids, w1, w2, scores))
            if len(calls) % 3 == 1:
                out.mul_(1.001)
            return out, None

        def check(x, *args, **kwargs):
            if len(calls) % 3 != 1:
                torch.testing.assert_close(x, references[-1], rtol=0, atol=0)
            expected = run_forward.check_forward(x, *args, **kwargs)
            references.append(expected)
            return expected

        ep.forward_pass = forward
        argv = [example.__file__, "--num_iterations=2", "--check", "--inter-node-combine-per-group",
                "--down-output-reset=end-of-iteration", "--defer-iteration-completion", "--no-fixed-order", "--no-epoch-receivers"]
        with patch.dict(os.environ, RANK="1", LOCAL_RANK="1"), patch.object(torch.cuda, "set_device"), \
                patch.object(torch.cuda.nvtx, "range", lambda *_: nullcontext()), patch.object(sys, "argv", argv), \
                patch.object(example, "initialize_proxy", return_value=ep) as initialize, \
                patch.object(example.dist, "init_process_group") as init, patch.object(example.dist, "destroy_process_group"), \
                patch.object(example.dist, "barrier") as waits, \
                patch.object(example.dist, "get_rank", return_value=0), patch.object(example.dist, "all_reduce"), \
                patch.object(run_forward, "gather", lambda x: x.clone()), patch.object(example, "check_forward", check):
            example.main()
        init.assert_called_once_with("nccl")
        self.assertEqual(waits.call_count, 6 if example.__name__ == "run_forward4" else 0)
        self.assertEqual(initialize.call_args.args, (argv[3:],))
        a, b = calls[0]
        self.assertNotEqual(a, b)
        self.assertEqual(calls, [(a, b), (b, a), (a, b)] * 2)
        self.assertEqual(len(references), 6)
        return references

    def test_training3_and_4_immediate_and_checked_updates_match_training2(self):
        import run_meon2 as baseline
        import run_meon3
        import run_meon4

        def run(check, caller, experts=128, k=8, example=run_meon3):
            torch.manual_seed(87)
            # Simulate the whole expert bank in one CPU process.
            ep = SimpleNamespace(local_experts=experts, num_experts=experts, world_size=16, num_tokens=9,
                                 token_dimension=5, intermediate_size=3, top_k=k, dtype=torch.float32, device="cpu")
            parameters = baseline.make_parameters(ep, check)
            if caller:
                buffers = example.allocate_buffers(ep, check)
            calls, writes = [], []

            def forward(x, ids, scores, w1, w2, *, out=None):
                layer = next(i for i, (w, _) in enumerate(parameters) if w is w1)
                calls.append(("F", layer))
                leaves = tuple(t.detach().clone().requires_grad_() for t in (x, w1, w2, scores))
                y = batched_experts(leaves[0], ids, *leaves[1:])
                if caller:
                    self.assertIs(out, buffers.outputs[layer])
                    self.assertNotEqual(x.data_ptr(), out.data_ptr())
                    out.copy_(y.detach())
                return (out if caller else y.detach()), (y, leaves, layer)

            def backward(grad, ctx, *, out=None):
                y, leaves, layer = ctx
                calls.append(("B", layer))
                for i, pair in enumerate(parameters):
                    updated = int(caller and not check and i > layer)
                    self.assertEqual([w._version for w in pair], [v + updated for v in versions[i]])
                grads = torch.autograd.grad(y, leaves, grad)
                if not caller:
                    return grads
                self.assertIs(out, buffers.gradients[layer])
                self.assertNotEqual(grad.data_ptr(), out[0].data_ptr())
                writes.append(tuple(t.data_ptr() for t in out))
                for dest, src in zip(out, grads):
                    dest.copy_(src)
                return out

            ep.forward_pass, ep.backward_pass = forward, backward
            for step in range(2):
                versions = [[w._version for w in pair] for pair in parameters]
                if caller:
                    example.training_step(ep, parameters, buffers, step, check)
                else:
                    baseline.training_step(ep, parameters, step, check)
            self.assertEqual(calls, [("F", 0), ("F", 1), ("F", 2), ("B", 2), ("B", 1), ("B", 0)] * 2)
            if caller:
                self.assertEqual(writes[:3], writes[3:])
                self.assertEqual(len({w[1:] for w in writes}), 3 if check else 1)
            return [w for pair in parameters for w in pair]

        with patch.object(baseline, "gather", lambda x: x.detach().clone()), patch.object(run_meon4.dist, "barrier"), \
                patch.object(baseline.dist, "get_rank", return_value=0), patch.object(baseline.dist, "all_reduce"):
            for check in (False, True):
                with self.subTest(check=check):
                    actual = run(check, True)
                    torch.testing.assert_close(actual, run(check, False), rtol=0, atol=0)
                    torch.testing.assert_close(run(check, True, example=run_meon4), actual, rtol=0, atol=0)
            # Feed the same routes to the baseline schedule for the other
            # shapes. Its independent dense checker still uses all results.
            with patch.object(baseline, "layer_route", run_meon3.layer_route):
                for experts, k in ((64, 16), (256, 4), (256, 16)):
                    for check in (False, True):
                        with self.subTest(experts=experts, k=k, check=check):
                            actual = run(check, True, experts, k)
                            torch.testing.assert_close(actual, run(check, False, experts, k), rtol=0, atol=0)
                            torch.testing.assert_close(actual, run(check, True, experts, k, run_meon4), rtol=0, atol=0)


@unittest.skipIf(torch is None, "requires PyTorch")
class SavedBufferTests(unittest.TestCase):
    """Run the public session and its real capture/replay around a one-expert CPU projection."""

    def setUp(self):
        from backward_activation import BackwardActivation
        from rdma_proxy_worker import DownProjectionRunner

        torch.manual_seed(46)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stream = Mock()
        for target, name, replacement in (
                (torch.cuda, "device", lambda *_: nullcontext()), (torch.cuda, "stream", lambda *_: nullcontext()),
                (torch.cuda, "current_stream", lambda *_: self.stream),
                (torch.cuda.nvtx, "range", lambda *_: nullcontext())):
            stack.enter_context(patch.object(target, name, replacement))
        tokens, width, intermediate = 8, 3, 2
        source = torch.empty(tokens, width)
        self.meta = SimpleNamespace(rank=0, node=0, _all=lambda value: [value],
            r=torch.empty(tokens, 8, dtype=torch.int32), session=SimpleNamespace(weights=(torch.empty(tokens, 8),)),
            staging=SimpleNamespace(source=source),
            plan=SimpleNamespace(x3=torch.arange(tokens, dtype=torch.int32), node_offsets=torch.tensor([0, tokens, tokens])))
        indices = torch.empty(tokens, dtype=torch.int32)
        table = torch.empty(tokens, 4, dtype=torch.int32)
        self.up = SimpleNamespace(torch=torch, x_pool=torch.empty_like(source), pooled_a_idx=indices,
            gemm_dimension=2 * intermediate, pooled_index_storage=indices, table_storage=table,
            output_storage=torch.empty(tokens, intermediate))
        self.down = DownProjectionRunner.__new__(DownProjectionRunner)
        self.down.up, self.down._written_output_rows = self.up, None
        self.down.weights = torch.empty(1, intermediate, width)
        self.down.intra_node_combine = Mock()
        self.down.return_exchange = SimpleNamespace(rows_host=torch.zeros(1, dtype=torch.long))
        self.down.combine_output_to_input = None
        self.down.publish_empty_down = Mock()
        self.addresses = torch.zeros(tokens, 2, dtype=torch.long)
        self.codes = self.down.packed_score_codes = torch.empty(tokens, dtype=torch.int16)
        self.weights = torch.empty(tokens)
        self.up.x_buffers = (self.up.x_pool,)
        self.up.index_storage, self.up.weight_storage = (indices,), (self.weights,)
        self.down.inputs = SimpleNamespace(scatter_row_addresses=self.addresses)
        self.capture = BackwardActivation.__new__(BackwardActivation)
        self.capture.torch, self.capture.metadata = torch, self.meta
        self.capture.up, self.capture.send = self.up, source

        def count_rows(handle, count):
            ctypes.cast(count, ctypes.POINTER(ctypes.c_uint64))[0] = self.down.routes
            return 0

        self.meta.library = SimpleNamespace(rdma_proxy_get_computation_num_tokens=Mock(side_effect=count_rows))
        self.meta.handle, self.meta._check = None, lambda status, message: self.assertEqual(status, 0, message)

    def start_proxy(self, slots=None, factor=None, *, validate=False, **options):
        from down_wave_schedule import DownWaveGeometry
        from meon import initialize_proxy
        from meon import session

        native = (session.worker.load_proxy_library(Path(os.environ["MEON_TEST_PROXY_LIBRARY"]))
                  if options.get("persistent") else None)

        def engine(library, argv, device, *, training, down_options, **kwargs):
            training.device = torch.device("cpu")
            budget, = [int(arg.split("=")[1]) for arg in argv if arg.startswith("--num_iterations=")]
            if training.persistent:
                # Resolve the same effective H800 profile as the worker without opening devices.
                handle = library.rdma_proxy_create(len(argv), session.worker.encode_proxy_argv(argv))
                self.assertTrue(handle, session.worker.proxy_last_error(library))
                try:
                    value = ctypes.c_uint64()
                    self.assertEqual(library.rdma_proxy_get_num_iterations(handle, ctypes.byref(value)), 0)
                    budget = value.value
                finally:
                    library.rdma_proxy_destroy(handle)
            self.warmup = training.bind_runtime(self.meta, 1, 2, budget)
            self.validate = down_options.check_projections
            self.capture.saved_forward_pool = training.reserve_saved_forwards(self.down, down_options, None)
            result = None
            while True:
                call = yield result
                if call is training.close_request:
                    return
                if isinstance(call, session.worker.ForwardCall):
                    result = self.forward(call)
                else:
                    with call.saved.replay(self.down) as down:
                        result = self.backward(call, down)

        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8",
                   RDMA_DEVICE_MAP="nic0,nic1,nic2,nic3,nic4,nic5,nic6,nic7")
        with patch.dict(os.environ, env), \
                patch.object(session.worker, "import_torch_for_proxy", return_value=torch), \
                patch.object(session.worker, "load_proxy_library", return_value=native), \
                patch.object(session.worker, "proxy_iterations", engine), \
                patch.object(DownWaveGeometry, "for_options", return_value=DownWaveGeometry(0, 2, 1, 1, 2)):
            if slots is not None:
                options["reserve_saved_forward_slots"] = slots
            if factor is not None:
                options["saved_for_backward_slot_capacity_factor"] = factor
            # This CPU engine exercises admission and retry without native
            # route retirement or prepared backward receivers.
            self.ep = initialize_proxy(check_projections=validate, fixed_order=False, epoch_receivers=False, **options)
        self.addCleanup(self.ep.close)
        return self.capture.saved_forward_pool

    def forward(self, call):
        up, down = self.up, self.down
        tokens, slots = (v.flip(0) for v in torch.where(self.meta.r == 0))
        rows = len(tokens)
        # The registered receive pool and packed QuACK rows both differ from token order.
        up.x_pool.copy_(self.meta.staging.source.roll(2, 0))
        up.pooled_a_idx[:rows] = (tokens + 2) % len(up.x_pool)
        up.weights, down.weights, down.routes = call.w1, call.w2, rows
        x = self.meta.staging.source[tokens]
        gate, other = (x @ call.w1[0]).chunk(2, dim=1)
        if call.save:
            up.saved_h = self.capture.reserve_saved_h(len(up.x_pool))
            up.saved_h[:rows] = torch.stack((gate, other), dim=2).flatten(1)
        self.codes[:rows] = slots
        self.addresses[:rows, 0] = tokens
        self.weights[:rows] = self.meta.session.weights[0][tokens, slots]
        down.route_weights, down.packed_score_codes = self.weights[:rows], self.codes[:rows]
        up.work_table = up.table_storage[:(rows + 1) // 2]
        if self.validate:
            up.a_idx, up.route_weights = (up.pooled_a_idx[:rows],), (down.route_weights,)
            starts = torch.arange(0, rows, 2)
            up.work_table[:, :2].zero_()
            up.work_table[:, 2], up.work_table[:, 3] = starts, (starts + 2).clamp_max(rows)
        down.inputs = DownInputs(x, x, torch.tensor([0, rows]), up.work_table,
            torch.arange((len(up.work_table) + 1) // 2, dtype=torch.int32), self.addresses[:rows], down.route_weights)
        down.return_exchange.rows_host.fill_(rows)
        call.output.zero_().index_add_(0, tokens, ((torch.nn.functional.silu(gate) * other) @ call.w2[0])
                                      * down.route_weights[:, None])
        saved = self.capture.save_forward(self.stream, down, validate=self.validate) if call.save else None
        if rows and call.save:
            self.assertEqual(saved.h.data_ptr(), up.saved_h.data_ptr())
        return call.output, saved

    @staticmethod
    def backward(call, down):
        # Read the same saved operands as the activation, dW and dX kernels.
        if call.saved.return_maps is not None:
            down.intra_node_combine.restore_return_maps(call.saved.return_maps)
        x, h = call.saved.packed_x, down.up.saved_h
        tokens = down.inputs.scatter_row_addresses[:, 0]
        slots = down.packed_score_codes.long()
        dy, p = call.grad_output[tokens], down.route_weights[:, None]
        gate, other = h[:, ::2], h[:, 1::2]
        sig = gate.sigmoid()
        a = gate * sig * other
        da = dy @ down.weights[0].T
        dh = torch.cat((other * sig * (1 + gate * (1 - sig)), gate * sig), dim=1) * (da * p).repeat(1, 2)
        dx, dw1, dw2, ds = call.outputs
        dx.zero_().index_add_(0, tokens, dh @ down.up.weights[0].T)
        dw1[0].copy_(x.T @ dh)
        dw2[0].copy_((a * p).T @ dy)
        ds.zero_()[tokens, slots] = (da * a).sum(1)
        return call.outputs

    def checked_forward(self, rows, x=None, *, save=None, module=False, destination=None):
        from meon import forward_pass
        from run_meon2 import dense_partial

        x = (torch.randn(8, 3) if x is None else x.detach()).requires_grad_()
        w1, w2, scores = (torch.randn(1, 3, 4).requires_grad_(), torch.randn(1, 2, 3).requires_grad_(),
                          torch.rand(8, 8, requires_grad=True))
        ids = torch.arange(8, 16).repeat(8, 1)
        chosen = torch.randperm(8)[:rows]
        ids[chosen, torch.arange(rows) % 8] = 0
        inputs = (x, ids, scores, w1, w2)
        flags = {} if save is None else {"save_for_backward": save}
        if destination is not None:
            flags["out"] = destination
        out, ctx = forward_pass(self.ep, *inputs, **flags) if module else self.ep.forward_pass(*inputs, **flags)
        if destination is not None:
            self.assertIs(out, destination)
            # The independent graph must keep the original layer input through
            # backward, even after subsequent layers overwrite the arena.
            x = x.detach().clone().requires_grad_()
        ref = dense_partial(x, ids, scores, w1, w2, 0, torch.float32)
        torch.testing.assert_close(out, ref)
        if save is True or (save is None and self.ep.enable_backward):
            packed = x[chosen.sort(descending=True).values]
            gate, other = (packed @ w1[0]).chunk(2, 1)
            torch.testing.assert_close(ctx._saved.packed_x, packed)
            torch.testing.assert_close(ctx.saved_h, torch.stack((gate, other), 2).flatten(1))
        else:
            self.assertIsNone(ctx)
        return out, (ctx, ref, (x, w1, w2, scores))

    def checked_backward(self, entry, grad, *, destination=None):
        ctx, ref, leaves = entry
        expected = torch.autograd.grad(ref, leaves, grad)
        actual = self.ep.backward_pass(grad, ctx, out=destination)
        if destination is not None:
            for returned, supplied in zip(actual, destination):
                self.assertIs(returned, supplied)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference)
        return actual[0]

    @staticmethod
    def pointers(slot):
        return tuple(getattr(slot, key).data_ptr() for key in (
            "h", "packed_x", "weights", "codes", "addresses", "table", "prefix", "local_x3", "counts"))

    def test_trusted_router_enqueues_inputs_before_agreement_and_waits_afterwards(self):
        x = torch.randn(8, 3)
        ids = torch.arange(8).roll(3).repeat(8, 1)
        scores = torch.rand(8, 8)
        for backward in (False, True):
            with self.subTest(backward=backward):
                self.start_proxy(enable_backward=backward, check_router_inputs=False)
                w1, w2 = self.warmup
                with self.assertRaisesRegex(ValueError, "expert_ids requires"):
                    self.ep.forward_pass(x, ids.float(), scores, w1, w2)
                with self.assertRaisesRegex(ValueError, "scores requires"):
                    self.ep.forward_pass(x, ids, scores[:, :7], w1, w2)
                self.assertEqual(self.ep._iteration, 0)

                def vote(value):
                    self.stream.record_event.assert_called_once_with()
                    self.stream.record_event.return_value.synchronize.assert_not_called()
                    self.stream.synchronize.assert_not_called()
                    self.assertTrue(torch.equal(self.meta.staging.source, x))
                    self.assertTrue(torch.equal(self.meta.r, ids.int()))
                    self.assertTrue(torch.equal(self.meta.session.weights[0], scores))
                    return [value]

                self.stream.reset_mock()
                with patch.object(self.meta, "_all", side_effect=vote) as votes, \
                        patch.object(torch.Tensor, "sort", side_effect=AssertionError("sorted expert IDs")), \
                        patch.object(torch, "isfinite", side_effect=AssertionError("scanned scores")), \
                        patch.object(torch.Tensor, "item", side_effect=AssertionError("read a device scalar")):
                    _, ctx = self.ep.forward_pass(x, ids, scores, w1, w2, save_for_backward=False)
                self.assertIsNone(ctx)
                votes.assert_called_once()
                self.stream.record_event.return_value.synchronize.assert_called_once_with()
                self.stream.synchronize.assert_not_called()
                self.ep.close()

    def test_trusted_router_preserves_outputs_and_score_slots(self):
        self.start_proxy(check_router_inputs=False)
        _, first = self.checked_forward(7)
        _, second = self.checked_forward(3, module=True)
        grad = self.checked_backward(second, torch.randn(8, 3))
        self.checked_backward(first, grad)

    def test_legacy_reservation_keywords_and_profile_default(self):
        self.assertEqual([len(slot.h) for slot in self.start_proxy().slots], [96, 96, 96])
        pool = self.start_proxy(num_moe_layers=2, saved_row_capacity_factor=0.125)
        self.assertEqual([len(slot.h) for slot in pool.slots], [8, 8])
        _, entry = self.checked_forward(8)
        self.checked_backward(entry, torch.randn(8, 3))
        with self.assertRaisesRegex(TypeError, "reserve_saved_forward_slots"):
            self.start_proxy(0, num_moe_layers=2)
        with self.assertRaisesRegex(TypeError, "saved_for_backward_slot_capacity_factor"):
            self.start_proxy(factor=1.5, saved_row_capacity_factor=2)

    def test_forward_only_api_uses_the_profile_without_reserving_backward_storage(self):
        from meon import Proxy, forward_pass

        with patch.object(Proxy, "_allocate_gradients", side_effect=AssertionError("gradient allocation")), \
                patch("meon.saved_forward.SavedForwardPool", side_effect=AssertionError("saved slot allocation")):
            self.assertIsNone(self.start_proxy(enable_backward=False, num_forward_calls=3))
        self.assertEqual((self.ep.num_forward_calls, self.ep.num_iterations), (3, 3))
        self.assertEqual(self.ep._reserve_saved_forward_slots, 3)
        self.assertIsNone(self.ep.first_gradients)
        w1, w2 = self.warmup
        self.assertEqual((w1.shape, w1.stride(1), w2.shape), ((1, 3, 4), 1, (1, 2, 3)))
        x = torch.randn(8, 3, requires_grad=True)
        inputs = (x, self.meta.r, self.meta.session.weights[0], w1, w2)
        with patch.object(self.meta, "_all", wraps=self.meta._all) as votes:
            with self.assertRaisesRegex(ValueError, "save_for_backward=True"):
                forward_pass(self.ep, *inputs, save_for_backward=True)
            with self.assertRaisesRegex(ValueError, "backward_pass requires enable_backward=True"):
                self.ep.backward_pass(x, None)
            with self.assertRaisesRegex(ValueError, "moe.*enable_backward=True"):
                self.ep.moe(*inputs)
            with self.assertRaisesRegex(ValueError, "must be a bool"):
                self.ep.forward_pass(*inputs, save_for_backward=None)
            self.assertEqual(votes.call_count, 4)
            self.assertTrue(all(call.args[0][1] == 0 and call.args[0][2] for call in votes.call_args_list))
        outputs = []
        for rows, save, module in ((5, None, False), (0, False, False), (6, None, True)):
            out, (_, ref, _) = self.checked_forward(rows, save=save, module=module)
            self.assertFalse(out.requires_grad)
            outputs.append((out, ref.detach()))
        for out, ref in outputs:
            torch.testing.assert_close(out, ref)
        with self.assertRaisesRegex(ValueError, "all configured forwards"):
            self.ep.forward_pass(*inputs)

    def test_forward_only_warmup_uses_supplied_weights(self):
        from meon import Proxy

        w1, w2 = torch.randn(1, 4, 3).mT, torch.randn(1, 2, 3)
        with patch.object(Proxy, "_allocate_weight_pair", side_effect=AssertionError("extra weights")), \
                patch.object(Proxy, "_allocate_gradients", side_effect=AssertionError("gradient allocation")):
            self.start_proxy(enable_backward=False, warmup_weights=(w1, w2))
        self.assertEqual([w.data_ptr() for w in self.warmup], [w1.data_ptr(), w2.data_ptr()])

    def test_forward_only_native_admission_retry_and_peer_close(self):
        from meon.control import BACKWARD, CLOSE_ALL, DIAGNOSE, FORWARD, PROCEED, SAVED_FORWARD

        self.start_proxy(enable_backward=False, num_iterations=4)
        control = self.ep._control
        control.native = Mock()
        decisions = [DIAGNOSE, DIAGNOSE, PROCEED, PROCEED, CLOSE_ALL]
        with patch.object(control, "_vote", side_effect=decisions) as vote, \
                patch.object(self.meta, "_all", wraps=self.meta._all) as gloo:
            with self.assertRaisesRegex(ValueError, "save_for_backward=True"):
                self.checked_forward(5, save=True)
            with self.assertRaisesRegex(ValueError, "backward_pass requires"):
                self.ep.backward_pass(None, None)
            self.assertEqual(gloo.call_count, 2)
            gloo.reset_mock()
            self.checked_forward(5)
            self.checked_forward(0, save=False)
            with self.assertRaisesRegex(RuntimeError, "peer closed"):
                self.checked_forward(4)
            gloo.assert_not_called()
        self.assertEqual([c.args for c in vote.call_args_list], [
            (SAVED_FORWARD, 0, 0, True), (BACKWARD, 0, 0, True),
            (FORWARD, 0, 0, False), (FORWARD, 1, 1, False), (FORWARD, 2, 2, False)])
        self.assertIsNone(self.ep._engine)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("2", "8"), "requires two or eight torchrun ranks")
    def test_forward_only_gloo_admission_retry_and_peer_close(self):
        import torch.distributed as dist

        init_test_group(self)
        rank = dist.get_rank()

        def votes(value):
            result = [None] * dist.get_world_size()
            dist.all_gather_object(result, value)
            return result

        self.meta._all = votes
        self.meta.reuse_after_agreement = True
        self.meta.agreed_forward = None
        self.meta.check_forward_ready = Mock()
        self.start_proxy(enable_backward=False)
        if rank == 1:
            self.meta.check_forward_ready.side_effect = RuntimeError("previous route still borrowed")
        with self.assertRaisesRegex(ValueError, "previous route still borrowed"):
            self.checked_forward(4)
        self.meta.check_forward_ready.side_effect = None
        self.stream.reset_mock()
        if rank == 1:
            self.stream.record_event.side_effect = RuntimeError("failed to record staging event")
        with self.assertRaisesRegex(ValueError, "failed to record staging event"):
            self.checked_forward(4)
        self.stream.record_event.side_effect = None
        if rank == 1:
            self.stream.synchronize.assert_called_once_with()
        else:
            self.stream.record_event.return_value.synchronize.assert_called_once_with()
            self.stream.synchronize.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "different meon calls"):
            if rank == 0:
                self.ep.backward_pass(None, None)
            else:
                self.checked_forward(4)
        with self.assertRaisesRegex(RuntimeError, "save_for_backward=True"):
            self.checked_forward(4, save=(rank == 0))
        self.assertIsNone(self.meta.agreed_forward)
        for iteration, rows in enumerate((5, 0, 7)):
            self.checked_forward(rows)
            self.assertEqual(self.meta.agreed_forward, iteration)
            self.meta.agreed_forward = None
        if rank == 0:
            self.ep.close()
        else:
            with self.assertRaisesRegex(RuntimeError, "peer closed"):
                self.checked_forward(3)
        self.assertIsNone(self.ep._engine)
        self.assertIsNone(self.meta.agreed_forward)

    def test_three_outstanding_reuse_all_buffers_across_steps(self):
        pool = self.start_proxy(3, 0.08, num_forward_calls=6)  # ceil(0.08 * 8 * 8) = 6
        pointers = [self.pointers(slot) for slot in pool.slots]
        self.assertEqual([slot.h.shape for slot in pool.slots], [(6, 4)] * 3)
        slot = pool.slots[0]
        self.assertEqual((slot.packed_x.shape, slot.table.shape, slot.prefix.shape, slot.local_x3.shape,
                          slot.counts.shape, slot.addresses.shape), ((6, 3), (3, 4), (2,), (8,), (1,), (6, 2)))
        for step in range(2):
            value, entries = None, []
            for i, rows in enumerate((4, 6, 5)):
                with patch.object(torch, "index_select", wraps=torch.index_select) as gather:
                    value, entry = self.checked_forward(rows - step, value)
                saved = entry[0]._saved
                self.assertIs(gather.call_args.kwargs["out"], saved.packed_x)
                self.assertEqual((saved.h.data_ptr(), saved.packed_x.data_ptr()), pointers[i][:2])
                entries.append(entry)
            grad = torch.randn_like(value)
            for entry in reversed(entries):
                grad = self.checked_backward(entry, grad)
            self.assertEqual([self.pointers(slot) for slot in pool.slots], pointers)
            self.assertFalse(any(slot.in_use for slot in pool.slots))

    def test_caller_outputs_reuse_dense_and_weight_buffers_across_saved_and_empty_routes(self):
        import run_meon3

        pool = self.start_proxy(3, 0.125, caller_allocated_outputs=True, num_forward_calls=6)
        self._check_buffer_reuse(run_meon3, pool)

    @unittest.skipUnless(os.environ.get("MEON_TEST_PROXY_LIBRARY"), "set MEON_TEST_PROXY_LIBRARY to a mock build")
    def test_persistent_reuse_past_profile_budget_with_native_settings(self):
        import run_meon4

        pool = self.start_proxy(3, 0.125, caller_allocated_outputs=True, persistent=True, cpu_affinity="none")
        with self.ep:
            self.assertTrue(self.ep.persistent)
            self.assertEqual(self.ep.statistics_mode, "disabled")
            self.assertEqual(self.ep.num_forward_calls, 38347922)
            self._check_buffer_reuse(run_meon4, pool)
            self.assertEqual(self.ep._iteration, 6)
        self.assertIsNone(self.ep._engine)

    def _check_buffer_reuse(self, example, pool):
        self.assertIsNone(self.ep.first_gradients)
        buffers = example.allocate_buffers(self.ep, check=False)
        slots = [self.pointers(slot) for slot in pool.slots]
        for counts in ((5, 7, 3), (4, 0, 6)):
            value, entries = buffers.x.normal_(), []
            for rows, out in zip(counts, buffers.outputs):
                out.fill_(float("nan"))
                value, entry = self.checked_forward(rows, value, destination=out, module=True)
                entries.append(entry)
            grad = buffers.grad_output.normal_()
            for entry, out in zip(reversed(entries), reversed(buffers.gradients)):
                for tensor in out:
                    tensor.fill_(float("nan"))
                grad = self.checked_backward(entry, grad, destination=out)
            self.assertEqual(slots, [self.pointers(slot) for slot in pool.slots])
            self.assertFalse(any(slot.in_use for slot in pool.slots))

    def test_warmup_saved_gather_uses_reserved_output_and_joins_on_failure(self):
        pool = self.start_proxy(1, 1.5)
        self.up.pooled_index_storage = torch.full((128,), -1, dtype=torch.int32)
        self.up.pooled_index_storage[0] = 0
        self.up.x_pool[0].fill_(17)
        slot = pool.slots[0]
        with patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=132)), \
                patch("benchmark_metadata_backend.load_metadata_cute") as load:
            with self.assertRaisesRegex(ValueError, "124"):
                pool.warmup_gather(self.up, self.stream, 125, 8)
            trace = Mock()
            with patch.object(torch.cuda, "Event", Mock):
                pool.warmup_gather(self.up, self.stream, 0, 8, trace=trace)
            load.assert_not_called()
            self.assertTrue((slot.packed_x == 17).all())
            self.assertTrue((self.up.pooled_index_storage[1:] == -1).all())
            self.assertFalse(slot.in_use)
            pool.gather_done.record.assert_not_called()
            pool.gather(self.up.x_pool, self.up.pooled_index_storage[:1], slot.packed_x[:1])
            pool.gather_done.record.assert_called_once_with(self.stream)
            self.assertEqual(trace.call_count, 2)
            previous = pool.gather
            compile_gather = load.return_value.compile_packed_gather
            compile_gather.return_value.side_effect = RuntimeError("gather launch")
            self.stream.synchronize.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "gather launch"):
                pool.warmup_gather(self.up, self.stream, 124, 8)
            self.stream.synchronize.assert_called_once()
            self.assertIs(pool.gather, previous)
            compile_gather.return_value.side_effect = None
            pool.warmup_gather(self.up, self.stream, 124, 8)
            compile_gather.assert_called_with(self.up.x_pool, self.up.pooled_index_storage, 124, self.stream)
            self.assertIs(pool.gather, compile_gather.return_value)
            source, indices, out = pool.gather.call_args.args
            self.assertIs(source, self.up.x_pool)
            self.assertEqual(indices.tolist(), [0])
            self.assertEqual((len(out), out.data_ptr()), (1, slot.packed_x.data_ptr()))

    def test_queued_save_uses_current_map_counts_without_a_host_wait(self):
        maps = self.down.return_exchange.return_maps = SimpleNamespace(
            slab=torch.empty(12, dtype=torch.int32), wait=Mock(),
            intra_counts=(4, 3), outgoing_counts=(0, 0))
        self.meta.plan.node_offsets = None  # Any device offset read is a failure.
        capture = self.capture.save_forward
        for slots in (0, 1):
            pool = self.start_proxy(slots, 1.5, num_forward_calls=3)
            if pool is not None:
                pool.gather = Mock(side_effect=lambda source, rows, out: torch.index_select(source, 0, rows, out=out))
            entries = []
            for generation, (node, outgoing, rows) in enumerate(((1, (3, 4), 6), (0, (2, 5), 0), (1, (7, 0), 3))):
                self.meta.node = node
                maps.outgoing_counts = (ctypes.c_uint64 * 2)(*outgoing)
                maps.slab.fill_(-1)
                maps.wait.reset_mock()
                maps.wait.side_effect = lambda epoch, stream: maps.slab.fill_(epoch)
                self.meta.plan.x3.copy_(torch.arange(8).roll(generation))
                start = sum(outgoing[:node])
                expected = self.meta.plan.x3[start:start + outgoing[node]].clone()

                def enqueue(stream, down, *, validate):
                    with patch.object(stream, "synchronize", side_effect=AssertionError("early stream join")):
                        return capture(stream, down, validate=validate, enqueue_iteration=generation)

                with patch.object(self.capture, "save_forward", enqueue):
                    _, entry = self.checked_forward(rows)
                maps.wait.assert_called_once_with(generation, self.stream)
                entries.append((entry, expected, generation))
            if pool is not None:
                self.assertEqual([len(call.args[1]) for call in pool.gather.call_args_list], [6, 3])
                for launch, index in zip(pool.gather.call_args_list, (0, 2)):
                    self.assertEqual(launch.args[2].data_ptr(), entries[index][0][0]._saved.packed_x.data_ptr())
            maps.slab.fill_(-1)
            self.meta.plan.x3.fill_(-1)
            for entry, expected, generation in reversed(entries):
                saved = entry[0]._saved
                torch.testing.assert_close(saved.local_x3, expected)
                self.assertTrue((saved.return_maps.slab == generation).all())
                self.checked_backward(entry, torch.randn(8, 3))
            self.ep.close()

    def test_saved_combine_maps_survive_overwrite_empty_routes_and_slot_reuse(self):
        from inter_node_combine import InterNodeCombine
        from intra_node_combine import IntraNodeCombine
        from rdma_network_return import NetworkReturn
        from return_maps import ReturnMaps

        exchange = self.down.return_exchange
        exchange.torch, exchange.down, exchange.node, exchange.world = torch, self.down, 0, 1
        exchange.library, exchange.require, exchange.handle = Mock(), Mock(), 1
        self.up.output, self.up.source_pairs = self.up.output_storage, [(0, 0), (1, 0)]
        maps = exchange.return_maps = ReturnMaps.reserve_if_supported(exchange, 8, True, 1)
        intra = self.down.intra_node_combine = IntraNodeCombine.__new__(IntraNodeCombine)
        intra.exchange, intra.torch, intra.stream = exchange, torch, Mock()
        intra.rows, intra.nodes, intra.dynamic_capacity = maps.intra_rows, [0, 1], 8
        intra.output, intra.width, intra.tile, intra.output_tile_n = torch.empty(16 * 3), 3, 1, 1
        intra.refresh_routes = Mock(side_effect=AssertionError("rebuilt saved route"))
        net = intra.rdma_return = NetworkReturn.__new__(NetworkReturn)
        net.receive_storage, net.sources, net.received = {1: torch.empty(8 * 3)}, {}, {}
        inter = intra.inter_node_combine = InterNodeCombine.__new__(InterNodeCombine)
        inter.rows = maps.inter_rows
        bases = (intra.rows.data_ptr(), inter.rows.data_ptr())

        for slots in (0, 1):
            with self.subTest(slots=slots):
                pool = self.start_proxy(slots, 0.05, num_forward_calls=4)
                if pool:
                    first = pool.slots[0].map_slab.data_ptr()
                live = []
                # The empty expert rank still has nonempty combine domains.
                for layer, (rows, counts, outgoing) in enumerate((
                        (7, (3, 5), (3, 1)), (0, (0, 4), (0, 6)), (2, (3, 5), (3, 1)))):
                    maps.slab.copy_(torch.arange(maps.slab.numel()) + 100 * layer)
                    maps.intra_counts[:], maps.outgoing_counts[:] = counts, outgoing
                    _, entry = self.checked_forward(rows)
                    snapshot = entry[0]._saved.return_maps.slab
                    self.assertNotEqual(snapshot.data_ptr(), maps.slab.data_ptr())
                    if pool:
                        self.assertEqual(snapshot.data_ptr(), pool.slots[layer].map_slab.data_ptr())
                    live.append((entry, counts, outgoing, maps.slab.clone()))

                maps.intra_counts[:], maps.outgoing_counts[:] = (0, 0), (0, 0)
                for entry, counts, outgoing, expected in reversed(live):
                    maps.slab.fill_(-1)
                    inter.token_lists = [[7], [7]]
                    with patch.object(torch.cuda, "stream", return_value=nullcontext()) as select:
                        self.checked_backward(entry, torch.randn(8, 3))
                    select.assert_called_once_with(intra.stream)
                    self.assertEqual((intra.rows.data_ptr(), inter.rows.data_ptr()), bases)
                    self.assertEqual(maps.slab.data_ptr(), bases[0])
                    torch.testing.assert_close(maps.slab, expected)
                    self.assertEqual(tuple(t.shape[1] for t in intra.outputs.values()), counts)
                    self.assertEqual(tuple(t.shape[1] for t in inter.inputs), outgoing)
                    self.assertIs(net.sources[1], intra.outputs[1])
                    self.assertIsNone(inter.token_lists)
                intra.stream.synchronize.assert_not_called()
                if pool:
                    self.assertEqual(first, pool.slots[0].map_slab.data_ptr())
                    maps.slab.fill_(42)
                    _, entry = self.checked_forward(8)
                    self.assertEqual(entry[0]._saved.return_maps.slab.data_ptr(), first)
                    maps.slab.zero_()
                    self.checked_backward(entry, torch.randn(8, 3))
                    self.assertTrue((maps.slab == 42).all())
                self.ep.close()
        exchange.library.rdma_proxy_start_return_maps.assert_not_called()
        exchange.library.rdma_proxy_wait_return_maps.assert_not_called()

    def test_skew_overflow_empty_and_forward_only_with_live_slots(self):
        pool = self.start_proxy(2, 0.05)  # Four rows per reserved slot.
        first, second = pool.slots
        initial = [self.pointers(slot) for slot in pool.slots]
        _, small = self.checked_forward(3)
        _, large = self.checked_forward(8)
        self.assertEqual(self.pointers(first), initial[0])
        self.assertNotEqual(self.pointers(second)[:2], initial[1][:2])
        self.assertEqual(self.pointers(second)[-2:], initial[1][-2:])
        self.assertEqual(len(second.h), 8)
        with patch.object(pool, "acquire", side_effect=AssertionError("forward-only checked out a slot")):
            self.checked_forward(7, save=False)
        _, empty = self.checked_forward(0)
        self.assertEqual(len(pool.slots), 3)
        self.assertIs(empty[0]._saved.slot, pool.slots[2])
        for entry in (empty, large, small):
            self.checked_backward(entry, torch.randn(8, 3))

        pointers = [self.pointers(slot) for slot in pool.slots]
        _, large = self.checked_forward(7)
        self.assertIs(large[0]._saved.slot, second)
        self.checked_backward(large, torch.randn(8, 3))
        self.assertEqual([self.pointers(slot) for slot in pool.slots], pointers)

    def test_saved_h_reservation_uses_padding_only_as_an_upper_bound(self):
        pool = self.start_proxy(2, 0.125)
        query = self.meta.library.rdma_proxy_get_computation_num_tokens
        _, live = self.checked_forward(5)
        query.assert_not_called()
        # The padded extent exceeds the slot, but the packed rows fit.
        h = self.capture.reserve_saved_h(16)
        query.assert_called_once()
        self.assertEqual(len(h), 8)
        self.assertIs(pool.slots[1].h, h)
        with self.assertRaisesRegex(RuntimeError, "still being captured"):
            self.capture.reserve_saved_h(8)
        self.capture.discard_forward()
        self.assertTrue(pool.slots[0].in_use)
        self.assertFalse(pool.slots[1].in_use)
        self.down.routes = 17
        with self.assertRaisesRegex(RuntimeError, "exceed"):
            self.capture.reserve_saved_h(16)
        self.assertFalse(pool.slots[1].in_use)
        self.checked_backward(live, torch.randn(8, 3))

    def test_reserved_autograd_and_close_with_an_outstanding_forward(self):
        from run_meon2 import dense_partial

        pool = self.start_proxy(1, 1)
        x = torch.randn(8, 3, requires_grad=True)
        ids = torch.arange(8).repeat(8, 1)
        p = torch.rand(8, 8, requires_grad=True)
        w1, w2 = torch.randn(1, 3, 4, requires_grad=True), torch.randn(1, 2, 3, requires_grad=True)
        leaves = (x, w1, w2, p)
        actual = self.ep.moe(x, ids, p, w1, w2)
        expected = dense_partial(x, ids, p, w1, w2, 0, x.dtype)
        dy = torch.randn_like(actual)
        self.assertTrue(pool.slots[0].in_use)
        for grad, ref in zip(torch.autograd.grad(actual, leaves, dy), torch.autograd.grad(expected, leaves, dy)):
            torch.testing.assert_close(grad, ref)
        self.assertFalse(pool.slots[0].in_use)
        _, ctx = self.ep.forward_pass(x, ids, p, w1, w2)
        h = ctx.saved_h
        with torch.no_grad():
            w2.add_(1)
        with self.assertRaisesRegex(ValueError, "weights changed"):
            self.ep.backward_pass(dy, ctx)
        self.assertTrue(pool.slots[0].in_use)
        self.ep.close()
        self.assertFalse(pool.slots[0].in_use)
        with self.assertRaisesRegex(RuntimeError, "retired"):
            _ = ctx.saved_h
        gate, other = (x.flip(0) @ w1[0]).chunk(2, dim=1)
        torch.testing.assert_close(h, torch.stack((gate, other), dim=2).flatten(1))

    def test_projection_reference_retains_its_source_indices_weights_and_ids(self):
        pool = self.start_proxy(2, 0.12, validate=True)
        _, older = self.checked_forward(5)
        ids = self.meta.r.clone()
        indices, weights = self.up.a_idx[0].clone(), self.up.route_weights[0].clone()
        table = self.up.work_table.clone()
        _, newer = self.checked_forward(7)
        saved = older[0]._saved
        with saved.replay(self.down) as replay:
            for actual, expected, storage in (
                    (replay.up.work_table, table, pool.slots[0].up_table),
                    (replay.up.a_idx[0], indices, pool.slots[0].source_indices[0]),
                    (replay.up.route_weights[0], weights, pool.slots[0].source_weights[0]),
                    (saved.validation[3], ids, pool.slots[0].expert_ids)):
                self.assertEqual(actual.data_ptr(), storage.data_ptr())
                torch.testing.assert_close(actual, expected)
        for entry in (newer, older):
            self.checked_backward(entry, torch.randn(8, 3))

    def test_reservation_validation_and_partial_setup(self):
        from meon.saved_forward import _SavedForwardSlot

        for slots, factor in ((-1, 1), (1.5, 1), (True, 1), (2, 0), (2, float("inf")), (2, float("nan"))):
            with self.subTest(slots=slots, factor=factor), self.assertRaises(ValueError):
                self.start_proxy(slots, factor)
        allocated = []
        reserve = _SavedForwardSlot.reserve_rows

        def fail_second(slot, pool, rows):
            if allocated:
                raise MemoryError("second slot")
            reserve(slot, pool, rows)
            allocated.append(weakref.ref(slot.h))

        with patch.object(_SavedForwardSlot, "reserve_rows", fail_second), self.assertRaisesRegex(MemoryError, "second slot"):
            self.start_proxy(3, 1.5)
        self.assertIsNone(allocated[0]())
        self.assertIsNone(self.start_proxy(0, 1.5))
        _, entry = self.checked_forward(4)
        self.assertIsNone(entry[0]._saved.slot)
        self.checked_backward(entry, torch.randn(8, 3))

    def test_partial_growth_and_capture_failure(self):
        self.down.return_exchange.return_maps = SimpleNamespace(
            wait=Mock(), outgoing_counts=(8, 0), intra_counts=(3, 0), slab=torch.empty(4))
        pool = self.start_proxy(2, 0.05)
        _, live = self.checked_forward(3)
        initial = [self.pointers(slot) for slot in pool.slots]
        allocate = torch.Tensor.new_empty

        def fail_x(tensor, shape, **kwargs):
            if shape == (8, 3):
                raise MemoryError("packed X")
            return allocate(tensor, shape, **kwargs)

        with patch.object(torch.Tensor, "new_empty", fail_x), self.assertRaisesRegex(MemoryError, "packed X"):
            pool.acquire(8)
        self.assertEqual([self.pointers(slot) for slot in pool.slots], initial)
        self.assertFalse(pool.slots[1].in_use)
        self.stream.reset_mock()
        self.up.saved_h = self.capture.reserve_saved_h(3)
        with patch.object(torch, "index_select", side_effect=RuntimeError("gather")), self.assertRaisesRegex(RuntimeError, "gather"):
            self.capture.save_forward(self.stream, self.down, validate=False)
        self.stream.synchronize.assert_called_once()
        self.assertFalse(pool.slots[1].in_use)
        # A submission failure after the queued gather must drain the compute
        # stream before returning the failed checkout to the pool.
        self.up.saved_h = self.capture.reserve_saved_h(3)
        self.stream.reset_mock()
        self.stream.synchronize.side_effect = lambda: self.assertTrue(pool.slots[1].in_use)
        with patch("meon.saved_forward.replace", side_effect=RuntimeError("late snapshot")), \
                self.assertRaisesRegex(RuntimeError, "late snapshot"):
            self.capture.save_forward(self.stream, self.down, validate=False, enqueue_iteration=1)
        self.stream.synchronize.assert_called_once()
        self.assertFalse(pool.slots[1].in_use)
        self.stream.synchronize.side_effect = None
        self.checked_backward(live, torch.randn(8, 3))


if __name__ == "__main__":
    unittest.main()
