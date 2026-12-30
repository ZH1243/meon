"""Independent CPU references for the streamed Hopper backward stage."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from backward_activation import BackwardActivation, check_activation_gradient, check_gradient_payload, source_token_order
from backward_input import InputGradient, bind_input_gradient, check_input_gradient, interleaved_input_weights
from backward_weights import WeightGradients, check_packed_x, check_weight_gradients, reference_batches


@unittest.skipIf(torch is None, "requires PyTorch")
class BackwardActivationTests(unittest.TestCase):
    def test_caller_warmup_keeps_score_reduction_but_releases_all_gradient_storage(self):
        from meon import Proxy, score_gradients
        from rdma_proxy_worker import DownProjectionRunner, GroupedGemmRunner

        source = torch.empty(4, 8)
        meta = SimpleNamespace(r=torch.empty(4, 8, dtype=torch.int32), staging=SimpleNamespace(source=source))
        for supplied in (False, True):
            parameters = (torch.ones(2, 6, 8).mT, torch.ones(2, 3, 8)) if supplied else None
            ep = Proxy(torch, 0, parameters, caller_allocated_outputs=True)
            ep.device = source.device
            up = GroupedGemmRunner.__new__(GroupedGemmRunner)
            down = DownProjectionRunner.__new__(DownProjectionRunner)
            with patch.object(ep, "_allocate_gradients", side_effect=AssertionError("full gradients")):
                up.weights, down.weights = ep.bind_runtime(meta, 2, 3, 1)
            self.assertIsNone(ep.first_gradients)
            up.transposed_weights = up.weights.mT
            up._prepared_binding = up._prepared_launch = up._prepared_plan = (up.weights,)
            up.output_storage = up.output = torch.empty(4, 3)
            up.tile_n, up.weight_storage = 2, True
            down.up, down.routes, down._written_output_rows = up, 1, [1]
            down.launch_gemm = (down.weights,)
            down.inputs = SimpleNamespace(W_up=down.weights)
            down.reset_outputs = lambda rows: None
            down.packed_score_codes = torch.zeros(1, dtype=torch.int16)
            scratch = [weakref.ref(t) for t in ep._warmup_dw]
            writes = []

            def write_weights(*args):
                self.assertIs(model.weight_grads.dw1, scratch[0]())
                self.assertIs(model.weight_grads.dw2, scratch[1]())
                model.weight_grads.dw1.zero_()
                model.weight_grads.dw2.zero_()
                writes.append("dw")

            def sync():
                self.assertTrue(all(ref() is not None for ref in scratch))
                writes.append("join")

            dgated = Mock()
            with patch.dict(sys.modules, {"quack.epilogue.library": SimpleNamespace(dgated_mod=dgated),
                                         "quack.gemm_interface": SimpleNamespace(gemm=Mock())}), \
                    patch.object(score_gradients, "decode_packed_score_codes",
                                 wraps=score_gradients.decode_packed_score_codes) as decode, \
                    patch.object(torch.cuda, "Event", Mock), patch.object(torch.cuda.nvtx, "range", contextlib.nullcontext), \
                    patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(synchronize=sync)), \
                    patch.object(torch, "empty_like", side_effect=AssertionError("dense gradient")), \
                    patch.object(WeightGradients, "launch", write_weights), \
                    patch("backward_activation.bind_input_gradient", new=lambda *a: lambda: writes.append("dx")):
                model = BackwardActivation(torch, meta, up, ep.take_backward_warmup_outputs(),
                                           dx_use_forward_w1=True)
                dgated.assert_called_once_with("swiglu", has_scale=True, has_reduce=True)
                model._workspace = lambda rows: (torch.empty(rows, 6), None)
                model._pack_input = lambda rows: source[:rows]
                model.dh, model.weighted_a = torch.empty(1, 6), up.output[:1]
                model.bind = lambda down: (1, lambda: writes.append("dh"))
                model.warmup(down)
                decode.assert_called_once()
            self.assertEqual(writes, ["dh", "dw", "dx", "join"])
            self.assertIsNone(model.input_grad.output)
            self.assertIsNone(model._initial_outputs)
            self.assertIsNone(ep._warmup_dw)
            self.assertEqual(model.score_partials.shape, (0, 2))
            down.release_warmup_weights()
            self.assertTrue(all(ref() is None for ref in scratch))
            if supplied:
                self.assertTrue(all((param == 1).all() for param in parameters))
            up.bind_weights(torch.empty(2, 6, 8).mT)
            self.assertEqual(up.weights.data_ptr(), up.transposed_weights.data_ptr())

    def test_warmup_decodes_only_packed_scores_before_stream_sync(self):
        from meon import score_gradients

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.full((16,), 511, dtype=torch.int16, device=device)
        codes = raw.view(getattr(torch, "uint16", torch.int16))
        down = Mock(routes=len(codes), packed_score_codes=codes)
        model = Mock(send=raw, up=SimpleNamespace(output_storage=raw), metadata=SimpleNamespace(top_k=16),
                     score_launch=None)
        model._workspace.return_value = (raw, raw)
        model.bind.return_value = (1, Mock())
        stream = Mock(wraps=torch.cuda.current_stream(device)) if device.type == "cuda" else Mock()
        nvtx = Mock()
        nvtx.range.return_value = contextlib.nullcontext()
        cuda = SimpleNamespace(current_stream=lambda device: stream, nvtx=nvtx)
        model.torch = SimpleNamespace(inference_mode=torch.inference_mode, cuda=cuda)
        with patch("backward_activation.bind_input_gradient"), patch.object(
                score_gradients, "decode_packed_score_codes", wraps=score_gradients.decode_packed_score_codes) as decode:
            order = Mock()
            order.attach_mock(decode, "decode")
            order.attach_mock(stream.synchronize, "sync")
            BackwardActivation.warmup(model, down)
            self.assertEqual([call[0] for call in order.mock_calls], ["decode", "sync"])
            nvtx.range.assert_called_once_with("meon/setup/score_decode_warmup")
            scratch, k = decode.call_args.args
            self.assertEqual(k, 16)
            self.assertEqual((scratch.dtype, scratch.device), (codes.dtype, codes.device))
            self.assertGreater(scratch.numel(), 1)
            self.assertNotEqual(scratch.data_ptr(), codes.data_ptr())
            self.assertFalse(scratch.view(torch.int16).any().item())
            self.assertTrue((raw == 511).all().item())

            down.packed_score_codes = None
            order.reset_mock()
            BackwardActivation.warmup(model, down)
            self.assertEqual([call[0] for call in order.mock_calls], ["sync"])

    def test_packed_input_reuses_storage_and_grows_for_skew(self):
        pool = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        indices = torch.tensor([3, 3, 2, 0, 5], dtype=torch.int32)
        backward = BackwardActivation.__new__(BackwardActivation)
        backward.torch = torch
        backward.up = SimpleNamespace(x_pool=pool, pooled_a_idx=indices)
        original = backward.packed_x_storage = pool.new_empty((3, 4))
        for rows in (2, 0, 3, 5, 1):
            packed = backward._pack_input(rows)
            torch.testing.assert_close(packed, pool.index_select(0, indices[:rows]))
            if rows == 5:
                grown = backward.packed_x_storage
                self.assertIsNot(grown, original)
            self.assertIs(backward.packed_x_storage, grown if rows in (5, 1) else original)

    def test_reference_matches_autograd_with_nontrivial_routes(self):
        gen = torch.Generator().manual_seed(435)
        def tensor(*shape):
            return torch.randn(shape, generator=gen)
        # Expert 1 is published first. Source 0 row 2 routes to both experts.
        h = tensor(4, 18).requires_grad_()
        w = tensor(2, 9, 7)
        grads = [tensor(4, 7), tensor(5, 7)]
        indices = [torch.tensor([2, 0, 2]), torch.tensor([4])]
        table = torch.tensor([[1, 0, 1, 3, 1, 1], [0, 0, 0, 1, 0, 1]])
        weights = [torch.tensor([.25, .125, 0.]), torch.tensor([.5])]
        p = torch.tensor([.25, .5, .125, 0.])
        sources = [(0, 2), (1, 4), (0, 0), (0, 2)]
        up = SimpleNamespace(saved_h=h.detach(), x_buffers=grads, a_idx=indices, work_table=table)
        for weighted in (False, True):
            up.route_weights = weights if weighted else None
            down = SimpleNamespace(routes=4, weights=w, route_weights=p if weighted else None)
            a = torch.nn.functional.silu(h[:, ::2]) * h[:, 1::2]
            pa = a * p[:, None] if weighted else a
            y = torch.stack([pa[r] @ w[r // 2] for r in range(4)])
            loss = (y * torch.stack([grads[s][row] for s, row in sources])).sum()
            dh, = torch.autograd.grad(loss, h)
            check_activation_gradient(torch, up, down, dh, pa.detach())
            with self.assertRaises(AssertionError):
                check_activation_gradient(torch, up, down, dh.roll(1, dims=0), pa.detach())

    def test_dispatch_checks_original_rows_across_nodes(self):
        topk = torch.tensor([[0, 8], [2, 8], [0, 2], [16, 17], [2, 3]])
        columns = (0, 2, 3, 5)
        inputs = torch.arange(30).reshape(5, 6).float()
        sources = [(0, 0), (1, 1)]
        # Two experts per GPU. Source 0 is direct x3. Source 1 forwards to GPU 0.
        orders = [[1, 2, 4, 0], [0, 2]]
        grads = [inputs, inputs + 500]
        for (_, gpu), order in zip(sources, orders):
            self.assertEqual(source_token_order(torch, topk, gpu, 0, 0, 2).tolist(), order)
        values = {node * 8 + gpu: (topk, grad[:, columns]) for (node, gpu), grad in zip(sources, grads)}
        metadata = SimpleNamespace(node=0, local=0, r=topk, _all=lambda local: values)
        buffers = [grad[order].clone() for grad, order in zip(grads, orders)]
        up = SimpleNamespace(source_pairs=sources, x_buffers=buffers, weights=[None] * 2)
        check_gradient_payload(torch, metadata, up, inputs)
        buffers[1][0, 0] += 1
        with self.assertRaises(AssertionError):
            check_gradient_payload(torch, metadata, up, inputs)

    def test_weight_gradients_match_autograd_with_shared_tokens_and_empty_expert(self):
        generator = torch.Generator().manual_seed(71)
        def rand(*sizes):
            return torch.randn(sizes, generator=generator)

        w1 = rand(3, 18, 7).mT.requires_grad_()
        w2 = rand(3, 9, 7).requires_grad_()
        x, dy = rand(2, 5, 7).requires_grad_(), rand(2, 5, 7)
        pool = x.detach().flatten(0, 1).clone()
        indices = torch.tensor([2, 9, 0, 2, -1], dtype=torch.int32)
        up = SimpleNamespace(weights=w1, source_pairs=[(0, 1), (0, 0)], x_pool=pool,
                             pooled_a_idx=indices, x_buffers=pool.view_as(x).unbind(),
                             a_idx=[torch.tensor([2, 0, 2]), torch.tensor([4])],
                             work_table=torch.tensor([[2, 0, 1, 3, 1, 1], [0, 0, 0, 1, 0, 1]]))
        down = SimpleNamespace(routes=4, weights=w2, inputs=SimpleNamespace())
        calls = []
        def grouped_gemm(a, b, *, out, cu_seqlens_k, tuned, A_idx=None, concat_layout=None):
            self.assertIs(cu_seqlens_k, offsets)
            self.assertFalse(tuned)
            calls.append((A_idx is not None, concat_layout))
            for e, (lo, hi) in enumerate(zip(offsets.tolist(), offsets[1:].tolist())):
                aa = a[:, lo:hi] if A_idx is None else a.index_select(1, A_idx[lo:hi])
                result = aa @ b[lo:hi]
                if concat_layout:
                    result = torch.cat((result[::2], result[1::2]))
                out[e].copy_(result)

        cuda = SimpleNamespace(Event=Mock(), nvtx=SimpleNamespace(range=lambda name: contextlib.nullcontext()))
        with patch.dict(sys.modules, {"quack.gemm_interface": SimpleNamespace(gemm=grouped_gemm)}):
            gradients = WeightGradients(SimpleNamespace(empty_like=torch.empty_like, cuda=cuda), w1, w2)
        for weighted in (False, True):
            # Change the expert boundaries at the same total extent, reusing both gradient buffers.
            first_expert = int(weighted)
            assignments = [(first_expert, 0, 2), (first_expert, 1, 4), (2, 0, 0), (2, 0, 2)]
            up.work_table[1, 0] = first_expert
            offsets = torch.tensor([0, 0 if weighted else 2, 2, 4], dtype=torch.int32)
            down.inputs.cu_seqlens_m = offsets
            down.routes = len(assignments)
            p = torch.tensor([.25, .5, .125, 0.]) if weighted else torch.ones(4)
            pool.copy_(x.detach().flatten(0, 1))
            packed = pool.index_select(0, indices[:down.routes])
            batches = reference_batches(torch, up, down)
            check_packed_x(torch, up, packed, batches)
            with self.assertRaises(AssertionError):
                check_packed_x(torch, up, packed.roll(1, dims=0), batches)
            # Build the actual forward in original source and W1 column order for autograd.
            h = torch.stack([x[s, t] @ w1[e] for e, s, t in assignments])
            gate, other = h.chunk(2, dim=1)
            pa = p[:, None] * torch.nn.functional.silu(gate) * other
            y = torch.stack([pa[r] @ w2[e] for r, (e, _, _) in enumerate(assignments)])
            loss = (y * torch.stack([dy[s, t] for _, s, t in assignments])).sum()
            dh, dw1, dw2, dx = torch.autograd.grad(loss, (h, w1, w2, x))
            packed_dh = torch.stack(dh.chunk(2, dim=1), dim=-1).flatten(1)
            pool.copy_(dy.flatten(0, 1))
            with torch.no_grad():
                weights = interleaved_input_weights(w1)
                computed = torch.zeros_like(dx)
                for row, (expert, src, token) in enumerate(assignments):
                    computed[src, token] += packed_dh[row] @ weights[expert]
                torch.testing.assert_close(computed, dx)
                # The two source GPU ranks are reversed in the packed buffer list.
                orders = [torch.arange(5), torch.arange(5)]
                control = SimpleNamespace(dist=Mock(), group=None, rank=1)
                check_input_gradient(torch, control, up, packed_dh, dx[0], batches, orders, column_chunk=2)
                control.rank = 0
                check_input_gradient(torch, control, up, packed_dh, dx[1], batches, orders, column_chunk=2)
                with self.assertRaises(AssertionError):
                    check_input_gradient(torch, control, up, packed_dh, dx[1].roll(1, 0), batches, orders, column_chunk=2)
                gradients.launch(up, down, packed, packed_dh, pa)
                self.assertEqual(calls[-2:], [(True, None), (False, ("out",))])
                torch.testing.assert_close(gradients.dw1, dw1)
                torch.testing.assert_close(gradients.dw2, dw2)
                self.assertEqual(gradients.dw1.stride(), w1.stride())
                self.assertEqual(gradients.dw2.stride(), w2.stride())
                check_weight_gradients(torch, up, packed, packed_dh, pa, gradients, batches)
                gradients.dw2[1 - first_expert].fill_(1)
                with self.assertRaises(AssertionError):
                    check_weight_gradients(torch, up, packed, packed_dh, pa, gradients, batches)
                # An entirely empty next iteration clears both reused buffers.
                down.routes = 0
                n = len(calls)
                gradients.launch(up, down, packed[:0], packed_dh[:0], pa[:0])
                self.assertEqual(len(calls), n)
                self.assertEqual(gradients.dw1.count_nonzero().item(), 0)
                self.assertEqual(gradients.dw2.count_nonzero().item(), 0)

    def test_pingpong_uses_backward_tile_for_replay_and_score_partials(self):
        for pingpong, up_n, act_n in ((False, 256, 256), (True, 256, 128), (True, 128, 128)):
            with self.subTest(pingpong=pingpong, up_n=up_n):
                # Two N tiles per descriptor. Rebind a second M interval after warmup.
                fwd_groups, act_groups = 4096 // up_n // 2, 2048 // act_n // 2
                up = SimpleNamespace(
                    tile_m=128, tile_n=up_n, tile_k=64, cluster_m=2, sm_count=4, max_swizzle_size=2,
                    gemm_dimension=4096, saved_h=torch.empty(5, 4096), output=torch.empty(5, 2048),
                    x_pool=torch.empty(5, 64), ready_rows=torch.zeros(1, dtype=torch.int32),
                    pooled_a_idx=torch.arange(5, dtype=torch.int32), weight_storage=torch.ones(5),
                    pooled_table_storage=torch.empty(2 * fwd_groups, 4, dtype=torch.int32))
                up.work_table = up.pooled_table_storage[:fwd_groups]
                up.output_storage, up.pooled_index_storage = up.output, up.pooled_a_idx
                down = SimpleNamespace(routes=3, weights=torch.empty(2, 2048, 64), route_weights=up.weight_storage)
                meta = SimpleNamespace(staging=SimpleNamespace(source=up.x_pool))
                run_plan = Mock()
                with patch.dict(sys.modules, {"quack.epilogue.library": SimpleNamespace(dgated_mod=Mock()),
                                               "quack.gemm_runtime.host": SimpleNamespace(run_gemm_epi_plan=run_plan)}), \
                        patch.object(torch.cuda, "stream", contextlib.nullcontext), \
                        patch.object(torch.cuda, "device", contextlib.nullcontext):
                    model = BackwardActivation(torch, meta, up, outputs=(None,) * 4, pingpong=pingpong)
                    rows, launch = model.bind(down)
                    self.assertEqual(rows, act_groups)
                    launch()
                    for count in (0, 5, 4):
                        saved = SimpleNamespace(w2=down.weights, weights=up.weight_storage[:count],
                                                h=up.saved_h[:count], table_rows=2 * fwd_groups if count else 0)
                        rows, launch = model.bind_saved(None, saved)
                        if not count:
                            self.assertEqual((rows, launch), (0, None))
                            continue
                        self.assertEqual(rows, 2 * act_groups)
                        launch()
                        self.assertEqual(run_plan.call_args.kwargs["gather_table"].shape, (rows, 4))
                        self.assertEqual(run_plan.call_args.args[-1]["mColVecReduce"].shape, (count, 2048 // act_n))
                    model.mod.gemm.assert_called_once()
                    opts = model.mod.gemm.call_args.kwargs
                    self.assertIs(opts["pingpong"], pingpong)
                    self.assertEqual((opts["tile_M"], opts["tile_N"], opts["tile_K"]), (128, act_n, 64))
                    self.assertEqual((opts["cluster_M"], opts["max_swizzle_size"], opts["sm_count"]), (2, 2, 4))
                    self.assertEqual(up.tile_n, up_n)

    def test_backward_binding_uses_live_extents_and_overwrites_forward_a(self):
        run_plan, dgated_mod = Mock(), Mock()
        up = SimpleNamespace(
            saved_h=torch.empty(23, 64), output=torch.empty(23, 32), gemm_dimension=64,
            x_pool=torch.empty(42, 128), ready_rows=torch.zeros(1, dtype=torch.int32),
            pooled_a_idx=torch.arange(23, dtype=torch.int32), work_table=torch.zeros(8, 6, dtype=torch.int32),
            pooled_table_storage=torch.zeros(12, 4, dtype=torch.int32), tile_m=128, tile_n=16, tile_k=None,
            cluster_m=2, max_swizzle_size=1, sm_count=12, weight_storage=torch.ones(23))
        meta = SimpleNamespace(staging=SimpleNamespace(source=up.x_pool))
        down = SimpleNamespace(routes=17, weights=torch.empty(2, 32, 128), route_weights=torch.ones(17))
        with patch.dict(sys.modules, {"quack.epilogue.library": SimpleNamespace(dgated_mod=dgated_mod),
                                      "quack.gemm_runtime.host": SimpleNamespace(run_gemm_epi_plan=run_plan)}):
            model = BackwardActivation(torch, meta, up)
            dgated_mod.assert_called_once_with("swiglu", has_scale=True, has_reduce=False)
            rows, launch = model.bind(down)
            self.assertEqual(rows, 4)  # Two M clusters, two gradient N groups each.
            launch()
            plan, pool, w, dh, h, aux = run_plan.call_args.args
            self.assertIs(pool, up.x_pool)
            self.assertIs(w, down.weights)
            self.assertIs(plan, model.mod.gemm.return_value)
            self.assertEqual(h.data_ptr(), up.saved_h.data_ptr())
            self.assertEqual(dh.shape, (17, 64))
            self.assertEqual(aux["mAuxOut"].data_ptr(), up.output.data_ptr())
            self.assertEqual(aux["mColVecBroadcast"].data_ptr(), down.route_weights.data_ptr())
            self.assertNotIn("mColVecReduce", aux)
            self.assertEqual(run_plan.call_args.kwargs["A_idx"].numel(), 17)
            self.assertEqual(run_plan.call_args.kwargs["gather_table"].shape, (4, 4))
            self.assertIs(run_plan.call_args.kwargs["gather_table_ready"], up.ready_rows)
            down.routes = 0
            self.assertEqual(model.bind(down), (0, None))
            down.routes, down.route_weights = 3, None
            _, launch = model.bind(down)
            launch()
            self.assertEqual(model.dh.data_ptr(), dh.data_ptr())
            self.assertEqual(model.dh.shape, (3, 64))
            self.assertNotIn("mColVecBroadcast", run_plan.call_args.args[-1])

            # Two N tiles in one swizzle group still need two FP32 partials per route.
            up.max_swizzle_size = 2
            down.route_weights = up.weight_storage
            model = BackwardActivation(torch, meta, up, outputs=(None,) * 4)
            dgated_mod.assert_called_with("swiglu", has_scale=True, has_reduce=True)
            model.mod.gemm.reset_mock()
            model.dh_storage, model.packed_x_storage = model._workspace(17)
            reserved = model.score_partials
            for routes in (17, 3, 0, 23):
                down.routes = routes
                rows, launch = model.bind(down)
                if not routes:
                    self.assertEqual((rows, launch), (0, None))
                    self.assertEqual(model.score_partials[:0].shape, (0, 2))
                    continue
                launch()
                partials = run_plan.call_args.args[-1]["mColVecReduce"]
                self.assertEqual(partials.shape, (routes, 2))
                self.assertEqual(partials.dtype, torch.float32)
                self.assertTrue(partials.is_contiguous())
                self.assertEqual(partials.data_ptr(), model.score_partials.data_ptr())
                self.assertEqual(model.score_partials is reserved, routes <= len(reserved))
            model.mod.gemm.assert_called_once()

            # A later forward can replace the shared output and change both
            # live extents. Only the saved context owns this layer's H and W2.
            up.saved_h = up.output = up.pooled_a_idx = None
            up.output_storage = torch.empty(32, 32)
            up.pooled_index_storage = torch.arange(32, dtype=torch.int32)
            with patch.object(torch.cuda, "stream", contextlib.nullcontext), \
                    patch.object(torch.cuda, "device", contextlib.nullcontext):
                for routes, table_rows in ((0, 0), (3, 4), (31, 12)):
                    saved = SimpleNamespace(w2=torch.empty_like(down.weights), weights=torch.rand(routes),
                                            h=torch.empty(routes, 64), table_rows=table_rows)
                    rows, launch = model.bind_saved(None, saved)
                    self.assertEqual(rows, table_rows // 2)
                    model.mod.gemm.assert_called_once()
                    if not routes:
                        self.assertIsNone(launch)
                        continue
                    launch()
                    plan, pool, weights, dh, h, args = run_plan.call_args.args
                    self.assertIs(plan, model.mod.gemm.return_value)
                    self.assertIs(weights, saved.w2)
                    self.assertIs(h, saved.h)
                    self.assertIs(pool, up.x_pool)
                    self.assertEqual(dh.shape, (routes, 64))
                    self.assertEqual(args["mAuxOut"].data_ptr(), up.output_storage.data_ptr())
                    self.assertEqual(args["mColVecBroadcast"].data_ptr(), saved.weights.data_ptr())
                    self.assertEqual(args["mColVecReduce"].shape, (routes, 2))
                    self.assertEqual(args["mColVecReduce"].data_ptr(), model.score_partials.data_ptr())
                    self.assertEqual(run_plan.call_args.kwargs["gather_table"].shape, (rows, 4))
                    self.assertEqual(run_plan.call_args.kwargs["A_idx"].data_ptr(), up.pooled_index_storage.data_ptr())
                    self.assertIs(run_plan.call_args.kwargs["gather_table_ready"], up.ready_rows)
                up.sm_count = 16
                model.bind_saved(None, saved)
                self.assertEqual(model.mod.gemm.call_count, 2)
                saved.weights = None
                model.bind_saved(None, saved)
                self.assertEqual(model.mod.gemm.call_count, 3)
                saved.table_rows = 5
                with self.assertRaisesRegex(ValueError, "table extent"):
                    model.bind_saved(None, saved)

    def test_coordinator_and_gradient_poll_concurrently_and_restore_input(self):
        send = torch.arange(12).float().reshape(4, 3)
        x = send.clone()
        staged = torch.empty_like(x)
        stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
        model = BackwardActivation.__new__(BackwardActivation)
        model.torch = SimpleNamespace(inference_mode=torch.inference_mode, cuda=SimpleNamespace(
            stream=lambda s: contextlib.nullcontext(), current_stream=lambda device: stream,
            nvtx=SimpleNamespace(range=lambda name: contextlib.nullcontext())))
        model.send, model.original = send, x
        indices = torch.tensor([3, 0, 3], dtype=torch.int32)
        model.up = SimpleNamespace(x_pool=staged, pooled_a_idx=indices)
        model.weight_grads = Mock()
        model.weight_grads.elapsed_ms.return_value = (0.25, 0.5)
        model.input_grad = Mock()
        model.dh, model.weighted_a = object(), object()
        model.generator = torch.Generator()
        model.metadata = SimpleNamespace(config=SimpleNamespace(router_seed=42), rank=13,
                                         staging=SimpleNamespace(launch=lambda s: staged.copy_(send.flip([0]))))
        last = None
        for epoch, entries in enumerate([3, 0, 2]):
            started, computed = threading.Event(), threading.Event()
            staged.copy_(x + epoch)
            expected_x = staged.index_select(0, indices[:entries])
            clear_stream = object() if epoch else None
            down = SimpleNamespace(routes=entries, finish_iteration=lambda: observed.append("clear"),
                                   reset_end=SimpleNamespace(synchronize=lambda: observed.append("join clear")))
            observed = []
            def compute():
                self.assertTrue(started.wait(2))
                computed.set()
            def native(phase, iteration, *args):
                self.assertEqual(epoch, iteration)
                observed.append(phase)
                if phase == "prepare_backward":
                    self.assertTrue(torch.equal(staged, send.flip([0])))
                    self.assertFalse(torch.equal(x, send))
                    args[0]._obj.value = entries
                elif phase == "run_backward_payload":
                    started.set()
                    if entries:
                        self.assertTrue(computed.wait(2))
                    observed.append("dispatch_done")
                elif phase == "complete_iteration":
                    self.assertTrue(torch.equal(x, send))
            def weights(up, runner, packed_x, dh, pa):
                self.assertEqual(observed[-1], "dispatch_done")
                self.assertIs(runner, down)
                self.assertTrue(torch.equal(packed_x, expected_x))
                self.assertTrue(torch.equal(up.x_pool, send.flip([0])))
                observed.append("weight_gradients")
            model.weight_grads.launch.side_effect = weights
            def input_grad(iteration, stream, down, dh, call, *, scores=None, reset_stream=None, defer_completion=None):
                self.assertIsNone(scores)
                self.assertIsNone(defer_completion)
                self.assertIs(reset_stream, clear_stream)
                self.assertEqual(observed[-1], "weight_gradients")
                call("start_backward_returns", iteration)
                if reset_stream is not None:
                    observed.append("enqueue clear")
                call("finish_backward_returns", iteration)
                return 1., 2.
            model.input_grad.run.side_effect = input_grad
            model.bind = lambda down: (entries, compute if entries else None)
            with ThreadPoolExecutor(max_workers=1) as coordinator:
                _, *times = model.run(epoch, stream, down, coordinator, native, validate=False, reset_stream=clear_stream)
            self.assertEqual(times, [0.25, 0.5, 1., 2.])
            expected = ["prepare_backward", "run_backward_payload", "dispatch_done", "weight_gradients",
                        "start_backward_returns"]
            if clear_stream is not None:
                expected.append("enqueue clear")
            self.assertEqual(observed, expected + ["finish_backward_returns", "complete_iteration",
                                                   "join clear" if clear_stream is not None else "clear"])
            if last is not None:
                self.assertFalse(torch.equal(staged, last))
            last = staged.clone()

        model.bind = lambda down: (0, None)
        down.routes = 0
        for failure in ("run_backward_payload", "weight_gradients", "finish_backward_returns", "complete_iteration"):
            phases = []
            def fail_at(phase, *args):
                phases.append(phase)
                if phase == failure:
                    raise RuntimeError(phase)
            model.weight_grads.launch.side_effect = lambda *args: fail_at("weight_gradients")
            def input_stage(*args, scores=None, reset_stream=None, defer_completion=None):
                fail_at("finish_backward_returns")
                return 1., 2.
            model.input_grad.run.side_effect = input_stage
            with ThreadPoolExecutor(max_workers=1) as coordinator, self.assertRaisesRegex(RuntimeError, failure):
                model.run(3, stream, down, coordinator, fail_at, validate=False)
            self.assertEqual(phases[-1], failure)
            # An unsuccessful transport may still own the registered send tensor until teardown.
            self.assertEqual(torch.equal(send, x), failure != "run_backward_payload")

    def test_restore_maps_after_submission_and_before_transport_join(self):
        from backward_activation import _dispatch_activation

        for rows, fail in ((1, False), (0, False), (1, True)):
            with self.subTest(rows=rows, fail=fail):
                calls = Mock()
                calls.coordinator.submit.return_value = calls.transport

                def native(phase, iteration, count):
                    self.assertEqual((phase, iteration), ("prepare_backward", 3))
                    count._obj.value = rows

                if fail:
                    calls.restore.side_effect = RuntimeError("map restore failed")
                expected = self.assertRaisesRegex(RuntimeError, "map restore failed") if fail else contextlib.nullcontext()
                with expected:
                    _dispatch_activation(3, calls.stream, rows, calls.launch if rows else None,
                                         calls.coordinator, native, restore_maps=calls.restore)
                calls.coordinator.submit.assert_called_once_with(native, "run_backward_payload", 3)
                self.assertEqual([c[0] for c in calls.mock_calls],
                                 ["coordinator.submit"] + (["launch"] if rows else []) +
                                 ["restore", "transport.result", "stream.synchronize"])

    def test_untimed_dispatch_joins_transport_and_drains_partial_launches_on_error(self):
        from backward_activation import _dispatch_activation

        for failure in (None, "launch", "restore", "transport"):
            with self.subTest(failure=failure):
                calls = Mock()
                calls.coordinator.submit.return_value = calls.transport
                if failure:
                    target = calls.transport.result if failure == "transport" else getattr(calls, failure)
                    target.side_effect = RuntimeError(failure)
                expected = self.assertRaisesRegex(RuntimeError, failure) if failure else contextlib.nullcontext()
                with expected:
                    elapsed = _dispatch_activation(7, calls.stream, 1, calls.launch, calls.coordinator, calls.native,
                                                   prepared_rows=1, restore_maps=calls.restore, collect_statistics=False)
                    self.assertIsNone(elapsed)
                order = ["coordinator.submit", "launch"]
                if failure != "launch":
                    order.append("restore")
                order.append("transport.result")
                if failure:
                    order.append("stream.synchronize")
                self.assertEqual([c[0] for c in calls.mock_calls], order)

    def test_prepared_backward_still_checks_descriptor_count_before_dispatch(self):
        from backward_activation import _dispatch_activation

        calls = Mock()
        with self.assertRaisesRegex(RuntimeError, "QuACK=1, proxy=0"):
            _dispatch_activation(3, calls.stream, 1, calls.launch, calls.coordinator, calls.native, prepared_rows=0)
        self.assertEqual(calls.mock_calls, [])

    def test_input_gradient_records_before_wait_and_joins_before_reuse(self):
        calls = Mock()
        stage = InputGradient.__new__(InputGradient)
        stage.start, stage.gemm_done = calls.start, calls.gemm_done
        stage.weights, stage.output = object(), object()
        stage.torch = SimpleNamespace(cuda=SimpleNamespace(nvtx=SimpleNamespace(range=lambda name: contextlib.nullcontext())))
        stream, dh = object(), object()
        combine = calls.combine
        combine.inter_node_combine.per_group = False
        down = SimpleNamespace(intra_node_combine=combine, return_exchange=calls.exchange,
                               enqueue_reset_after_combine=calls.enqueue_clear)
        down.return_exchange.needs_return_counts = True
        def native(phase, iteration):
            getattr(calls, phase)(iteration)
        with patch("backward_input.bind_input_gradient", return_value=calls.gemm) as bind:
            scores = object()
            stage.run(7, stream, down, dh, native, scores=scores)
            bind.assert_called_once_with(down, dh, stage.weights)
            self.assertEqual([c[0] for c in calls.mock_calls], [
                "combine.prepare_iteration", "start_backward_returns", "combine.mapping_ready.record",
                "start.record", "gemm", "gemm_done.record", "combine.launch", "finish_backward_returns",
                "combine.inter_node_combine.run", "exchange.finish_iteration", "combine.finish",
                "gemm_done.synchronize", "start.elapsed_time", "start.elapsed_time"])
            combine.launch.assert_called_once_with(backward=True)
            combine.inter_node_combine.run.assert_called_once_with(local_finished=combine.finished, output=stage.output,
                                                                   scores=scores)
            calls.exchange.finish_iteration.assert_called_once_with("backward-7")
            calls.reset_mock()
            calls.finish_backward_returns.side_effect = RuntimeError("return failure")
            with self.assertRaisesRegex(RuntimeError, "return failure"):
                stage.run(8, stream, down, dh, native)
            combine.abort.assert_called_once()
            combine.inter_node_combine.run.assert_not_called()
            calls.reset_mock()
            calls.finish_backward_returns.side_effect = None
            combine.inter_node_combine.per_group = True
            clear_stream = object()
            stage.run(9, stream, down, dh, native, scores=scores, reset_stream=clear_stream)
            names = [c[0] for c in calls.mock_calls]
            order = ["gemm_done.record", "combine.launch", "combine.inter_node_combine.enqueue",
                     "enqueue_clear", "finish_backward_returns",
                     "combine.inter_node_combine.finish", "combine.finish"]
            self.assertEqual(sorted(order, key=names.index), order)
            calls.enqueue_clear.assert_called_once_with(clear_stream, stage.gemm_done, combine.inter_node_combine.end)
            combine.inter_node_combine.enqueue.assert_called_once_with(
                local_finished=combine.finished, output=stage.output, scores=scores)
            calls.reset_mock()
            calls.finish_backward_returns.side_effect = RuntimeError("RDMA send failure")
            with self.assertRaisesRegex(RuntimeError, "RDMA send failure"):
                stage.run(10, stream, down, dh, native, reset_stream=clear_stream)
            names = [c[0] for c in calls.mock_calls]
            self.assertLess(names.index("enqueue_clear"), names.index("combine.abort"))
            combine.inter_node_combine.finish.assert_not_called()

    def test_input_gradient_binds_current_wave_and_scatter_storage(self):
        from down_wave_schedule import DxWave
        from rdma_proxy_worker import DownProjectionRunner

        @dataclass
        class Inputs:
            X: object
            A: object
            W_up: object
            route_weights: object
            gather_work_table: object
            scatter_row_addresses: object
            wave_store_workspace: object
            wave_ready_host_address: object
            wave_work_ids: int = 120
            wave_ready_prefix: object = None

        kernel = Mock()
        opts = SimpleNamespace(for_routes=lambda routes: SimpleNamespace(routes=routes, hidden=16, sm_count=124))
        up = SimpleNamespace(weights=torch.randn(2, 32, 64).mT)
        for packed in (interleaved_input_weights(up.weights), None):
            for count in (4, 2, 0, 3):
                dh = torch.empty(count, 32)
                inputs = Inputs(*(object() for _ in range(8)))
                down = SimpleNamespace(up=up, inputs=inputs, routes=count, kernel_options=opts)
                down.dx_wave = DxWave(object(), object(), 124) if count == 4 else None
                if not count:
                    inputs.groups, inputs.ready_groups = 3, torch.zeros(1, dtype=torch.int32)
                    down.publish_empty_down = None
                    down.launch_gemm = partial(DownProjectionRunner._complete_empty_down, down)
                kernel.reset_mock()
                with patch.dict(sys.modules, {"run": SimpleNamespace(hopper_pregather_gemm=kernel)}):
                    launch = bind_input_gradient(down, dh, packed)
                if not count:
                    kernel.make_launch.assert_not_called()
                    self.assertIs(launch, down.launch_gemm)
                    launch()
                    self.assertEqual(inputs.ready_groups.item(), 3)
                    continue
                args, bound = kernel.make_launch.call_args.args
                self.assertEqual((args.routes, args.hidden), dh.shape)
                self.assertEqual(args.sm_count, 124)
                self.assertIs(bound.X, dh)
                self.assertIs(bound.A, dh)
                if packed is None:
                    self.assertEqual(kernel.make_launch.call_args.kwargs, {"interleave_b_k": True})
                    self.assertEqual(bound.W_up.data_ptr(), up.weights.data_ptr())
                    self.assertEqual(bound.W_up.stride(), up.weights.mT.stride())
                else:
                    self.assertFalse(kernel.make_launch.call_args.kwargs)
                    self.assertIs(bound.W_up, packed)
                self.assertIsNone(bound.route_weights)
                self.assertIsNotNone(inputs.route_weights)
                for name in ("scatter_row_addresses", "wave_store_workspace", "wave_ready_host_address"):
                    self.assertIs(getattr(bound, name), getattr(inputs, name))
                for name in DxWave._fields:
                    self.assertIs(getattr(bound, name), getattr(down.dx_wave or inputs, name))
                self.assertEqual(inputs.wave_work_ids, 120)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_input_gradient_reference_across_gloo_ranks(self):
        import torch.distributed as dist

        dist.init_process_group("gloo")
        try:
            rank = dist.get_rank()
            metadata = SimpleNamespace(dist=dist, group=dist.group.WORLD, rank=rank)
            w1 = torch.arange(1, 21).float().reshape(5, 4)
            up = SimpleNamespace(weights=w1[None] * (1 + rank), source_pairs=[(0, 1), (0, 0)])
            orders = [torch.tensor([2, 0]), torch.tensor([1, 0])]
            dh = torch.tensor([[1., 2., 3., 4.], [-1., -2., -3., -4.]])
            row = torch.tensor([0])
            routed = [(0, row, row), (1, row + 1, row)]
            # Independent split-gate layout and original source tokens.
            per_expert = w1 @ torch.tensor([1., 3., 2., 4.])
            for sources in (2, 1):
                expected = torch.zeros(3, 5)
                expected[2 if rank else 1] = (1 if rank else -1) * (3 if sources == 2 else 1) * per_expert
                batches = [routed if rank < sources else []]
                with torch.inference_mode():
                    check_input_gradient(torch, metadata, up, dh, expected, batches, orders, column_chunk=2)
        finally:
            dist.destroy_process_group()


@unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
                     "requires Hopper")
class HopperBackwardTests(unittest.TestCase):
    def test_packed_gather_reuses_grid_across_live_prefixes_and_outputs(self):
        from benchmark_metadata_backend import load_metadata_cute

        module = load_metadata_cute()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for width, ctas in ((136, 2), (7168, 124)):
                # Use arbitrary BF16 bit patterns, including NaNs, and repeated pool rows.
                source = torch.randint(-32768, 32768, (127, width), dtype=torch.int16, device="cuda").view(torch.bfloat16)
                indices = torch.empty(1025, dtype=torch.int32, device="cuda")
                gather = module.compile_packed_gather(source, indices, ctas, stream)
                for rows in (1, 1025, 0, 33, 7):
                    indices.fill_(-1)
                    indices[:rows].random_(0, len(source))
                    out = source.new_full((rows + 1, width), 17)
                    gather(source, indices[:rows], out[:rows])
                    expected = source.index_select(0, indices[:rows])
                    self.assertTrue(torch.equal(out[:rows].view(torch.int16), expected.view(torch.int16)))
                    self.assertTrue((out[rows] == 17).all().item())
                with self.assertRaisesRegex(ValueError, "storage"):
                    gather(source, indices[1:2], out[:1])

    def test_input_gradient_scatter_add_and_wave_publication(self):
        from down_wave_schedule import DownWaveGeometry

        root = Path(os.environ.get("QUACK_ROOT", Path(__file__).resolve().parents[3] / "quack_for_communication_overlap"))
        sys.path.insert(0, str(root))
        from run import hopper_pregather_gemm as pregather

        hidden, activation, counts = 384, 256, [19, 0, 140]
        routes, tile, tokens = sum(counts), 128, 37
        parser = argparse.ArgumentParser()
        pregather.add_kernel_arguments(parser)
        args = parser.parse_args(["--tile-m=192", "--tile-n=128", "--cluster-m=1", "--max-swizzle-size=1",
                                  "--sm-count=4", "--pingpong", "--gather-table", "--gather-table-expert-waves",
                                  "--gather-table-wave-barrier", "--gather-table-publish-ready", "--scatter-table",
                                  "--multi-buffer-scatter", "--n-tile-major-output", "--epilogue-store=bulk_rows_reduce"])
        vars(args).update(experts=len(counts), routes=routes, hidden=activation, output_dim=hidden,
                          device_capacity=9, activation=None, down_projection=False)
        generator = torch.Generator(device="cuda").manual_seed(317)
        def values(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
        w1 = (values(len(counts), 2 * activation, hidden) / hidden**.5).mT
        w2 = values(len(counts), activation, hidden)
        a, dh = values(routes, activation), values(routes, 2 * activation)
        row = torch.arange(routes, device="cuda")
        mapping = torch.stack((row % 2, (row // 2) % tokens), dim=1)
        outputs = tuple(a.new_zeros((hidden // tile, tokens * tile)) for _ in range(2))
        # An accidental second route-weight multiplication would zero all of dX.
        inputs = pregather.prepare_grouped_inputs(args, a, w2, counts, output_buffers=outputs,
                    scatter_mapping=mapping, route_weights=torch.zeros(routes, device="cuda"))
        down = SimpleNamespace(up=SimpleNamespace(weights=w1), routes=routes, inputs=inputs)
        from projection_validation import _assert_values
        dx = a.new_empty((tokens, hidden))
        for use_forward, dx_sms in ((False, 4), (True, 4), (True, 2)):
            dx_args = argparse.Namespace(**vars(args))
            dx_args.sm_count = dx_sms
            down.kernel_options = SimpleNamespace(for_routes=lambda n: argparse.Namespace(**vars(dx_args)))
            geometry = DownWaveGeometry(0, args.tile_m, hidden // tile, 1, dx_sms)
            down.dx_wave = geometry.build_dx_wave(torch, counts, inputs)
            self.assertEqual(down.dx_wave is None, dx_sms == args.sm_count)
            down.up.weights = w1.clone()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            stage = InputGradient(torch, down.up.weights, dx, dx, use_forward_w1=use_forward)
            allocated = torch.cuda.max_memory_allocated() - before
            if use_forward:
                self.assertEqual(allocated, 0)
            else:
                self.assertGreaterEqual(allocated, w1.numel() * w1.element_size())
            for step in range(3):
                if step == 1:
                    down.up.weights[:, :, activation:].mul_(-2)
                elif step == 2:
                    down.up.weights = -down.up.weights
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                stage.refresh_weights(down.up.weights)
                launch = bind_input_gradient(down, dh, stage.weights)
                if use_forward:
                    self.assertEqual(torch.cuda.max_memory_allocated(), before)
                for out in outputs:
                    out.zero_()
                inputs.wave_store_workspace.fill_(-1)
                launch()
                self.assertEqual(inputs.ready_groups.item(), hidden // tile)
                expected = dx.new_zeros((2 * tokens, hidden), dtype=torch.float32)
                for expert, lo, hi in [(0, 0, counts[0]), (2, counts[0], routes)]:
                    grad = dh[lo:hi].float()
                    gates, ups = down.up.weights[expert].float().chunk(2, dim=1)
                    contrib = grad[:, ::2] @ gates.T + grad[:, 1::2] @ ups.T
                    expected.index_add_(0, mapping[lo:hi, 0] * tokens + mapping[lo:hi, 1], contrib)
                for src, out in enumerate(outputs):
                    actual = out.view(-1, tokens, tile).transpose(0, 1).reshape(tokens, hidden)
                    _assert_values(torch, actual, expected.view(2, tokens, hidden)[src], "scattered dX", reduction=True)
            del launch, stage

    def test_prepared_forward_streams_activation_backward_and_runs_both_weight_gradients(self):
        for pingpong in (False, True):
            with self.subTest(pingpong=pingpong):
                self._check_streamed_backward(pingpong)

    def _check_streamed_backward(self, pingpong):
        root = Path(os.environ.get("QUACK_ROOT", Path(__file__).resolve().parents[3] / "quack_for_communication_overlap"))
        sys.path.insert(0, str(root))
        from quack.gemm_config import GemmConfig
        from quack.hopper_swiglu_gather import HopperSwiGLUGatherPlan
        from rdma_proxy_worker import GroupedGemmRunner

        device, dtype = "cuda", torch.bfloat16
        generator = torch.Generator(device=device).manual_seed(713)
        def tensor(*shape):
            return torch.randn(shape, generator=generator, device=device, dtype=dtype)
        m, k, n, tile_n = 159, 384, 2048, 256
        act_tile_n = 128 if pingpong else tile_n
        forward_groups, backward_groups = 2 * n // tile_n, n // act_tile_n
        x, dy = tensor(311, k), tensor(311, k)
        index = torch.empty(m, device=device, dtype=torch.int32)
        w1 = (tensor(3, 2*n, k) / k**0.5).mT
        w2 = tensor(3, n, k) / k**0.5
        p = torch.rand(m, device=device, generator=generator)
        p[::17] = 0
        tiles = [(2, 19, m), (0, 0, 19)]
        table = torch.empty((forward_groups * len(tiles), 4), dtype=torch.int32, device=device)
        ready = torch.zeros(1, dtype=torch.int32, device=device)
        h, a = tensor(m, 2*n), tensor(m, n)
        config = GemmConfig(tile_m=128, tile_n=tile_n, tile_k=64, cluster_m=2, cluster_n=1,
                            cluster_k=1, pingpong=False, is_dynamic_persistent=False, max_swizzle_size=1,
                            device_capacity=9, use_tma_gather=False)
        fwd = HopperSwiGLUGatherPlan.from_pooled(x, w1, A_idx=index, gather_work_table=table,
                   gather_work_table_ready=ready, postact_out=a, preact_out=h, config=config)
        sample = SimpleNamespace(torch=torch, x_pool=x, pooled_a_idx=index[:16], pooled_work_table=table[:forward_groups],
                                 output=a[:16], cta_tile_m=128, gemm_dimension=2*n, tile_n=tile_n, ready_rows=ready,
                                 launch=fwd.bind_launch(16, forward_groups).launch)
        GroupedGemmRunner.warmup_pooled(sample)
        ready.zero_()
        index.random_(len(x), generator=generator)
        table.copy_(torch.tensor([[e, lo, hi, g] for e, lo, hi in tiles for g in range(forward_groups)],
                                 dtype=table.dtype, device=device))
        ready.fill_(len(table))
        marks = []
        fwd.bind_launch(m, len(table)).launch(plan_observer=marks.append)
        self.assertEqual(marks, ["plan_reused"])
        for expert, lo, hi in tiles:
            ref = x[index[lo:hi].long()].float() @ w1[expert].float()
            gate, other = ref.chunk(2, dim=1)
            torch.testing.assert_close(h[lo:hi, ::2].float(), gate, atol=.01, rtol=.012)
            torch.testing.assert_close(h[lo:hi, 1::2].float(), other, atol=.01, rtol=.012)
            torch.testing.assert_close(a[lo:hi].float(), torch.nn.functional.silu(gate)*other, atol=.01, rtol=.012)
        up = SimpleNamespace(x_pool=x, pooled_a_idx=index, pooled_table_storage=table, work_table=table,
                             saved_h=h, output=a, weight_storage=True, gemm_dimension=2*n, tile_m=128,
                             tile_n=tile_n, tile_k=64, cluster_m=2, max_swizzle_size=1, ready_rows=ready,
                             sm_count=4 if pingpong else None)  # Force repeated handoffs within each CTA.
        outputs = (torch.empty_like(dy), torch.empty_like(w1), torch.empty_like(w2), torch.empty_like(p))
        model = BackwardActivation(torch, SimpleNamespace(staging=SimpleNamespace(source=dy)), up, outputs,
                                   pingpong=pingpong)
        offsets = torch.tensor([0, 19, 19, m], dtype=torch.int32, device=device)
        down = SimpleNamespace(routes=m, weights=w2, route_weights=p,
                               inputs=SimpleNamespace(cu_seqlens_m=offsets))
        packed_x = x.index_select(0, index)
        up.work_table = table[:forward_groups]
        model.bind(SimpleNamespace(routes=16, weights=w2, route_weights=p[:16]))
        up.work_table = table
        with patch.object(model.mod, "gemm", side_effect=AssertionError("missed warmup plan")):
            rows, launch = model.bind(down)
        self.assertEqual(rows, len(tiles) * backward_groups)
        self.assertEqual(model.score_partials.shape, (m, backward_groups))
        ready.zero_()
        table[:rows].copy_(torch.tensor([[e, lo, hi, g] for e, lo, hi in tiles for g in range(backward_groups)],
                                        device=device, dtype=torch.int32))
        # Copies and independent prefix writes must be runnable while all compute SMs poll.
        publication = torch.cuda.Stream()
        compute = torch.cuda.Stream()
        publication.wait_stream(torch.cuda.current_stream())
        compute.wait_stream(torch.cuda.current_stream())
        host_counts = torch.arange(1, rows + 1, dtype=torch.int32, pin_memory=True)
        indices = index.cpu().long()
        # Stage each original gradient once, before publishing any tile that can reference it.
        # This test deliberately shares source tokens between the two experts.
        with torch.cuda.stream(publication):
            x.copy_(dy)
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            publication.synchronize()
            ready.fill_(rows)
            torch.cuda.synchronize()
        with torch.cuda.stream(compute):
            launch()
        with torch.cuda.stream(publication):
            for g in range(rows):
                ready.copy_(host_counts[g:g+1], non_blocking=True)
        # Publication completion stands in for a successful transport result.
        # Consume the activation outputs in stream order, then join for the reference.
        publication.synchronize()
        gradients = WeightGradients(torch, w1, w2, outputs[1:3], collect_statistics=False)
        with torch.cuda.stream(compute):
            scores = model.score_partials.sum(dim=1)
            gradients.launch(up, down, packed_x, model.dh, model.weighted_a)
        compute.synchronize()
        from projection_validation import _assert_values
        self.assertEqual(gradients.dw1[1].count_nonzero().item(), 0)
        self.assertEqual(gradients.dw2[1].count_nonzero().item(), 0)
        for expert, lo, hi in tiles:
            hh = h[lo:hi].detach().float()
            gate, other = hh[:, ::2], hh[:, 1::2]
            sig, scale = gate.sigmoid(), p[lo:hi, None]
            unscaled_da = dy[indices[lo:hi].to(device)].float() @ w2[expert].float().T
            da = unscaled_da * scale
            products = gate * sig * other * unscaled_da
            expected_partials = products.view(hi - lo, backward_groups, act_tile_n).sum(dim=2)
            torch.testing.assert_close(model.score_partials[lo:hi], expected_partials, atol=.002, rtol=.002)
            torch.testing.assert_close(scores[lo:hi], products.sum(dim=1), atol=.002, rtol=.002)
            torch.testing.assert_close(model.dh[lo:hi, ::2].float(), da*other*sig*(1 + gate*(1-sig)), atol=.012, rtol=.018)
            torch.testing.assert_close(model.dh[lo:hi, 1::2].float(), da*gate*sig, atol=.012, rtol=.018)
            torch.testing.assert_close(model.weighted_a[lo:hi].float(), scale*gate*sig*other, atol=.012, rtol=.018)
            x_t = packed_x[lo:hi].float().T
            dw1 = torch.cat((x_t @ model.dh[lo:hi, ::2].float(), x_t @ model.dh[lo:hi, 1::2].float()), dim=1)
            dw2 = model.weighted_a[lo:hi].float().T @ dy[indices[lo:hi].to(device)].float()
            _assert_values(torch, gradients.dw1[expert], dw1, "dW1")
            _assert_values(torch, gradients.dw2[expert], dw2, "dW2")
