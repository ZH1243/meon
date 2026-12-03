"""Independent CPU references for the streamed Hopper backward stage."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from backward_activation import BackwardActivation, check_activation_gradient, check_gradient_payload, source_token_order


@unittest.skipIf(torch is None, "requires PyTorch")
class BackwardActivationTests(unittest.TestCase):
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

    def test_backward_binding_uses_live_extents_and_overwrites_forward_a(self):
        run_plan = Mock()
        model = BackwardActivation.__new__(BackwardActivation)
        model.dh_storage = None
        model.mod = Mock()
        up = model.up = SimpleNamespace(
            saved_h=torch.empty(23, 64), output=torch.empty(23, 32), gemm_dimension=64,
            x_pool=torch.empty(42, 128), ready_rows=torch.zeros(1, dtype=torch.int32),
            pooled_a_idx=torch.arange(23, dtype=torch.int32), work_table=torch.zeros(8, 6, dtype=torch.int32),
            pooled_table_storage=torch.zeros(12, 4, dtype=torch.int32), tile_m=128, tile_n=16, tile_k=None,
            cluster_m=2, max_swizzle_size=1, sm_count=12)
        down = SimpleNamespace(routes=17, weights=torch.empty(2, 32, 128), route_weights=torch.ones(17))
        with patch.dict(sys.modules, {"quack.gemm_runtime.host": SimpleNamespace(run_gemm_epi_plan=run_plan)}):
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

    def test_coordinator_and_gradient_poll_concurrently_and_restore_input(self):
        send = torch.arange(12).float().reshape(4, 3)
        x = send.clone()
        staged = torch.empty_like(x)
        stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
        model = BackwardActivation.__new__(BackwardActivation)
        model.torch = SimpleNamespace(inference_mode=torch.inference_mode, cuda=SimpleNamespace(
            stream=lambda s: contextlib.nullcontext(), current_stream=lambda device: stream))
        model.send, model.original = send, x
        model.generator = torch.Generator()
        model.metadata = SimpleNamespace(config=SimpleNamespace(router_seed=42), rank=13,
                                         staging=SimpleNamespace(launch=lambda s: staged.copy_(send.flip([0]))))
        last = None
        for epoch, entries in enumerate([3, 0, 2]):
            started, computed = threading.Event(), threading.Event()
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
                else:
                    self.assertTrue(torch.equal(x, send))
            model.bind = lambda down: (entries, compute if entries else None)
            with ThreadPoolExecutor(max_workers=1) as coordinator:
                model.run(epoch, stream, None, coordinator, native, validate=False)
            self.assertEqual(observed, ["prepare_backward", "run_backward_payload", "complete_iteration"])
            if last is not None:
                self.assertFalse(torch.equal(staged, last))
            last = staged.clone()


@unittest.skipUnless(torch is not None and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
                     "requires Hopper")
class HopperBackwardTests(unittest.TestCase):
    def test_prepared_forward_saves_h_and_streams_weighted_backward(self):
        root = Path(os.environ.get("QUACK_ROOT", Path(__file__).resolve().parents[3] / "quack_for_communication_overlap"))
        sys.path.insert(0, str(root))
        from quack.gemm_config import GemmConfig
        from quack.hopper_swiglu_gather import HopperSwiGLUGatherPlan

        device, dtype = "cuda", torch.bfloat16
        generator = torch.Generator(device=device).manual_seed(713)
        def tensor(*shape):
            return torch.randn(shape, generator=generator, device=device, dtype=dtype)
        m, k, n = 159, 256, 256
        x, dy = tensor(311, k), tensor(311, k)
        index = torch.randint(311, (m,), device=device, generator=generator, dtype=torch.int32)
        w1 = (tensor(2, 2*n, k) / k**0.5).mT
        w2 = tensor(2, n, k) / k**0.5
        p = torch.rand(m, device=device, generator=generator)
        tiles = [(1, 19, m), (0, 0, 19)]
        table = torch.tensor([[e, lo, hi, g] for e, lo, hi in tiles for g in (0, 1)],
                             dtype=torch.int32, device=device)
        ready = torch.full((1,), len(table), dtype=torch.int32, device=device)
        h, a = tensor(m, 2*n), tensor(m, n)
        config = GemmConfig(tile_m=128, tile_n=256, tile_k=64, cluster_m=2, cluster_n=1,
                            cluster_k=1, pingpong=False, is_dynamic_persistent=False, max_swizzle_size=1,
                            device_capacity=9, use_tma_gather=False)
        fwd = HopperSwiGLUGatherPlan.from_pooled(x, w1, A_idx=index, gather_work_table=table,
                   gather_work_table_ready=ready, postact_out=a, preact_out=h, config=config)
        fwd.bind_launch(m, len(table)).launch()
        for expert, lo, hi in tiles:
            ref = x[index[lo:hi].long()].float() @ w1[expert].float()
            gate, other = ref.chunk(2, dim=1)
            torch.testing.assert_close(h[lo:hi, ::2].float(), gate, atol=.01, rtol=.012)
            torch.testing.assert_close(h[lo:hi, 1::2].float(), other, atol=.01, rtol=.012)
            torch.testing.assert_close(a[lo:hi].float(), torch.nn.functional.silu(gate)*other, atol=.01, rtol=.012)
        up = SimpleNamespace(x_pool=x, pooled_a_idx=index, pooled_table_storage=table, work_table=table,
                             saved_h=h, output=a, weight_storage=True, gemm_dimension=2*n, tile_m=128,
                             tile_n=256, tile_k=64, cluster_m=2, max_swizzle_size=1, ready_rows=ready, sm_count=None)
        model = BackwardActivation(torch, SimpleNamespace(staging=SimpleNamespace(source=dy)), up)
        rows, launch = model.bind(SimpleNamespace(routes=m, weights=w2, route_weights=p))
        self.assertEqual(rows, 2)
        ready.zero_()
        table[:rows].copy_(torch.tensor([[e, lo, hi, 0] for e, lo, hi in tiles], device=device, dtype=torch.int32))
        # Copies and independent prefix writes must be runnable while all compute SMs poll.
        publication = torch.cuda.Stream()
        compute = torch.cuda.Stream()
        publication.wait_stream(torch.cuda.current_stream())
        compute.wait_stream(torch.cuda.current_stream())
        host_counts = torch.tensor([1, 2], dtype=torch.int32, pin_memory=True)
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
        compute.synchronize()
        publication.synchronize()
        for expert, lo, hi in tiles:
            hh = h[lo:hi].detach().float()
            gate, other = hh[:, ::2], hh[:, 1::2]
            sig, scale = gate.sigmoid(), p[lo:hi, None]
            da = (dy[indices[lo:hi].to(device)].float() @ w2[expert].float().T) * scale
            torch.testing.assert_close(model.dh[lo:hi, ::2].float(), da*other*sig*(1 + gate*(1-sig)), atol=.012, rtol=.018)
            torch.testing.assert_close(model.dh[lo:hi, 1::2].float(), da*gate*sig, atol=.012, rtol=.018)
            torch.testing.assert_close(model.weighted_a[lo:hi].float(), scale*gate*sig*other, atol=.012, rtol=.018)
