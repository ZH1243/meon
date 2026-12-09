"""Delayed route ownership and the three-layer example's independent reference."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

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


def batched_experts(x, ids, w1, w2, scores):
    # Evaluate all selected experts per token in one batch. The example's
    # reference instead enumerates each owner's local experts.
    gate, other = (x[:, None, None, :] @ w1[ids]).chunk(2, dim=-1)
    value = ((torch.nn.functional.silu(gate) * other) @ w2[ids]).squeeze(2)
    return (scores[:, :, None] * value).sum(1)


@unittest.skipIf(torch is None, "requires PyTorch")
class DelayedBackwardTests(unittest.TestCase):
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
        from meon.saved_forward import SavedForward
        from meon.score_gradients import packed_score_slots, scatter_score_gradients
        from rdma_proxy_worker import DownProjectionRunner

        pool = torch.empty(8, 3)
        indices = torch.empty(8, dtype=torch.int32)
        h = torch.empty(8, 4)
        wave_table = torch.empty(4, 4, dtype=torch.int32)
        prefix = torch.empty(3, dtype=torch.int32)
        addresses = torch.empty(8, 2, dtype=torch.long)
        weights = torch.empty(8)
        codes = torch.empty(8, dtype=torch.int16)
        x3 = torch.empty(7, dtype=torch.int32)
        up = SimpleNamespace(torch=torch, x_pool=pool, saved_h=h, pooled_a_idx=indices,
                             output_storage=torch.empty(8, 2), pooled_index_storage=indices,
                             table_storage=wave_table)
        down = DownProjectionRunner.__new__(DownProjectionRunner)
        down.up = up
        down._written_output_rows = None
        down.return_exchange = SimpleNamespace(rows_host=torch.empty(2, dtype=torch.long))
        down.intra_node_combine = Mock()
        down.score_bases = torch.tensor([1000, 2000], dtype=torch.long)
        down.score_storage = SimpleNamespace(scores=torch.empty(2, 3, 8))
        down.combine_tile_n = 2
        down.combine_output_to_input = None
        meta = SimpleNamespace(node=1, plan=SimpleNamespace(x3=x3, node_offsets=torch.tensor([0, 2, 5])))
        live = []
        # Duplicate destinations in two original slots, gaps in the expert
        # boundaries, and three return groups sharing an N-tile stride.
        for layer, order in enumerate(([6, 2, 6], [], [4, 4, 1, 2])):
            rows = len(order)
            pool.copy_(torch.arange(24).reshape_as(pool) + 100 * layer)
            indices[:rows] = torch.tensor(order, dtype=indices.dtype)
            h.copy_(torch.arange(32).reshape_as(h) + 200 * layer)
            up.work_table = wave_table[:min(3, rows)]
            up.weights = torch.full((3, 4, 3), layer + 1.).mT
            down.weights = torch.full((3, 2, 3), 10. + layer)
            down.routes = rows
            down.return_exchange.rows_host.copy_(torch.tensor([int(bool(rows)), min(2, rows)]))
            x3.copy_(torch.arange(7).roll(layer))
            weights.copy_(torch.arange(8) + layer * 0.25)
            down.route_weights = weights[:rows]
            sources = torch.tensor([1, 0, 1] if rows == 3 else [0, 0, 1, 1][:rows], dtype=torch.long)
            slots = torch.tensor([5, 1, 3] if rows == 3 else [2, 7, 0, 6][:rows], dtype=torch.long)
            codes[:rows] = (sources << 3) | slots
            down.packed_score_codes = codes[:rows]
            compact = torch.tensor([1, 0, 1] if rows == 3 else [0, 0, 1, 0][:rows], dtype=torch.long)
            addresses[:rows, 0] = down.score_bases[sources] + 8 * compact
            addresses[:rows, 1] = 8 * down.return_exchange.rows_host[sources]
            wave_table.fill_(layer)
            prefix.copy_(torch.tensor([1, 2, 3]) + layer)
            offsets = torch.tensor([0, 0, min(2, rows), rows])
            down.inputs = DownInputs(pool, pool, offsets, up.work_table, prefix, addresses[:rows], weights[:rows])
            down.publish_empty_down = Mock()
            saved = SavedForward(meta, down, validate=False)
            live.append((saved, order, sources, slots, compact, addresses[:rows].clone(), up.weights, down.weights))

        for slab in (pool, h, wave_table, prefix, addresses, weights, codes, x3, indices, down.return_exchange.rows_host):
            slab.fill_(-1)
        for layer in (2, 1, 0):
            saved, order, sources, slots, compact, original_addresses, w1, w2 = live[layer]
            with saved.replay(down) as replay:
                rows = len(order)
                expected_x = torch.arange(24).reshape_as(pool)[torch.tensor(order, dtype=torch.long)] + layer * 100
                torch.testing.assert_close(saved.packed_x, expected_x.float())
                torch.testing.assert_close(replay.up.saved_h, (torch.arange(32).reshape_as(h)[:rows] + layer * 200).float())
                self.assertIs(replay.up.weights, w1)
                self.assertIs(replay.weights, w2)
                self.assertEqual(replay.combine_valid_rows.tolist(), [int(bool(rows)), min(2, rows)])
                self.assertEqual(saved.local_x3.tolist(), torch.arange(7).roll(layer)[2:5].tolist())
                torch.testing.assert_close(replay.route_weights, torch.arange(rows).float() + layer * 0.25)
                if rows:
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

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_sharded_reference_matches_a_single_composed_autograd_graph(self):
        import run_meon2 as example
        import torch.distributed as dist

        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()
        local, owned = slice(rank * 4, (rank + 1) * 4), slice(rank * 2, (rank + 1) * 2)
        generator = torch.Generator().manual_seed(91)
        value = torch.randn(8, 5, generator=generator).requires_grad_()
        layers, outputs, routes, parameters = [], [], [], []
        for layer in range(3):
            ids = torch.rand(8, 4, generator=generator).topk(2).indices
            if layer == 1:
                ids = torch.tensor([1, 0]).expand_as(ids)
            scores = torch.rand(8, 2, generator=generator)
            scores[0, 1] = 0
            w1 = torch.randn(4, 5, 6, generator=generator).mul_(0.5).requires_grad_()
            w2 = torch.randn(4, 3, 5, generator=generator).mul_(0.6).requires_grad_()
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
            parts = [torch.empty_like(tensor.contiguous()) for _ in range(2)]
            dist.all_gather(parts, tensor.contiguous())
            return torch.cat(parts)

        with patch.object(example, "gather", gather):
            example.check_stack(layers[0][0].detach()[local], routes, parameters, dy[local], outputs, gradients)


if __name__ == "__main__":
    unittest.main()
