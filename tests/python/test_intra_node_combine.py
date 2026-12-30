"""CPU mapping checks; opt-in Hopper/Blackwell numerical/readiness checks.

RDMA_PROXY_TEST_CUDA=1 QUACK_ROOT=/path/to/quack_for_communication_overlap \
python -m unittest discover -s tests/python -p test_intra_node_combine.py -v
"""
import os
from contextlib import nullcontext
from itertools import product
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from intra_node_combine import (IntraNodeCombine, combine_budgets, combine_cluster_shape, combine_cta_capacity,
                                contribution_indices, validate_intra_node_sm_budget)


class MappingTests(unittest.TestCase):
    def test_sparse_domains_and_self_compaction(self):
        # Both domains have different gaps. Peer 2 is empty in the first one.
        domains = [[1, 2, 3, 8], [4, 12, 1]]
        for masks in domains:
            indices = contribution_indices(masks, 4)
            actual = [0] * len(masks)
            for peer, rows in enumerate(indices):
                packed = [(peer + 1) * 10 + row for row in rows]
                for row, value in zip(rows, packed):
                    actual[row] += value
            expected = [sum((peer + 1) * 10 + row for peer in range(4)
                            if mask & (1 << peer)) for row, mask in enumerate(masks)]
            self.assertEqual(actual, expected)
        self.assertEqual(contribution_indices(domains[0], 4)[2], [])
        self.assertEqual(contribution_indices(domains[0], 4)[0], [0, 2])
        self.assertEqual(contribution_indices([], 8), [[] for _ in range(8)])
        for masks in ([0], [256], [-1]):
            with self.assertRaises(ValueError):
                contribution_indices(masks, 8)


class SmBudgetTests(unittest.TestCase):
    def test_forward_and_backward_check_their_own_concurrent_grids(self):
        options = SimpleNamespace(benchmark_backward=True, down_sm_count=124, intra_node_combine_ctas=8,
                                  forward_down_sm_count=128, forward_intra_node_combine_ctas=4,
                                  down_cluster_m=2, intra_node_combine_match_down_cluster=True)
        self.assertEqual(combine_budgets(132, options), ((128, 4), (124, 8)))
        with self.assertRaisesRegex(ValueError, "forward .*--forward-down-sm-count <= 126"):
            combine_budgets(130, options)
        options.down_sm_count = 128
        with self.assertRaisesRegex(ValueError, "backward .*--down-sm-count <= 124"):
            combine_budgets(132, options)
        options.benchmark_backward = False
        self.assertEqual(combine_budgets(132, options), ((128, 4), None))

    def test_warmup_and_launch_select_each_compiled_grid_with_and_without_scores(self):
        for ctas, scores in ((8, ()), (12, ()), (4, ("scores",)), (8, ("scores",))):
            with self.subTest(ctas=ctas, scores=scores):
                combine = IntraNodeCombine.__new__(IntraNodeCombine)
                combine.torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda _: nullcontext()))
                combine.cuda = SimpleNamespace(CUstream=int)
                combine.stream, combine.exchange = Mock(cuda_stream=5), Mock()
                combine.cancel, combine.finished, combine.mapping_ready = Mock(), Mock(), Mock()
                combine.ready_groups, combine.completion_slots = Mock(), Mock()
                combine.arguments, combine.backward_args = ("input",), scores
                calls = []

                def compile_grid(kernel, *args):
                    def launch(*live):
                        self.assertEqual(live, args)
                        calls.append((kernel.num_ctas, live))
                    return launch

                cute = Mock()
                cute.compile.side_effect = compile_grid
                combine._compile_kernels(cute, SimpleNamespace(num_ctas=ctas), 8)
                combine._warmup()
                forward = (ctas, ("input", 5))
                backward = (8, ("input", 5, *scores))
                self.assertEqual(calls, [forward] if forward == backward else [forward, backward])
                self.assertEqual(cute.compile.call_count, len(calls))
                calls.clear()
                for dx in (False, True, False):
                    combine.launch(backward=dx)
                    combine.launched = False
                self.assertEqual(calls, [forward, backward, forward])

    def test_two_cta_clusters_share_the_hopper_budget(self):
        self.assertIsNone(combine_cluster_shape(8, 1))
        self.assertEqual(combine_cluster_shape(8, 2), (2, 1, 1))
        with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 116"):
            validate_intra_node_sm_budget(132, 124, 8, 2)
        for relaxed in (False, True):
            validate_intra_node_sm_budget(132, 124, 8, 2, match_down_cluster=True,
                                          relax_guard=relaxed)
            with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 124"):
                validate_intra_node_sm_budget(132, 126, 8, 2, match_down_cluster=True,
                                              relax_guard=relaxed)
            with self.assertRaisesRegex(ValueError, "divisible by cluster M"):
                validate_intra_node_sm_budget(132, 124, 7, 2, match_down_cluster=True,
                                              relax_guard=relaxed)
            with self.assertRaisesRegex(ValueError, "divisible by --down-cluster-m"):
                validate_intra_node_sm_budget(132, 123, 8, 2, match_down_cluster=True,
                                              relax_guard=relaxed)

    def test_matched_budget_respects_device_cluster_capacity(self):
        properties = SimpleNamespace(multi_processor_count=132, major=9, minor=0)
        query = Mock(return_value=65)
        with patch.dict(sys.modules, {"quack.cute_dsl_utils": SimpleNamespace(get_max_active_clusters=query)}):
            self.assertEqual(combine_cta_capacity(properties, 3, 1), 132)
            query.assert_not_called()
            capacity = combine_cta_capacity(properties, 3, 2)
            query.assert_called_once_with(2, device_capacity=(9, 0), device_id=3)
            self.assertEqual(capacity, 130)
            with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 122"):
                validate_intra_node_sm_budget(capacity, 124, 8, 2, match_down_cluster=True)
            query.return_value = 80
            self.assertEqual(combine_cta_capacity(properties, 3, 2), 132)

    def test_cluster_headroom_remains_the_default(self):
        validate_intra_node_sm_budget(148, 128, 10, 2)
        with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 128"):
            validate_intra_node_sm_budget(148, 130, 10, 2)
        with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 116"):
            validate_intra_node_sm_budget(148, 132, 16, 2)

    def test_relaxed_guard_leaves_one_sm_per_combine_cta(self):
        for down, combine in ((138, 10), (132, 16)):
            with self.subTest(down=down, combine=combine):
                validate_intra_node_sm_budget(148, down, combine, 2, relax_guard=True)
                with self.assertRaisesRegex(ValueError, rf"--down-sm-count <= {down}"):
                    validate_intra_node_sm_budget(148, down + 2, combine, 2,
                                                 relax_guard=True)

    def test_single_cta_clusters_and_missing_budget(self):
        for relaxed in (False, True):
            with self.subTest(relaxed=relaxed):
                validate_intra_node_sm_budget(132, 128, 4, 1, relax_guard=relaxed)
                for down in (129, None):
                    with self.assertRaisesRegex(ValueError, r"--down-sm-count <= 128"):
                        validate_intra_node_sm_budget(132, down, 4, 1, relax_guard=relaxed)


@unittest.skipUnless(os.environ.get("RDMA_PROXY_TEST_CUDA") == "1", "requires CUDA opt-in")
class KernelTests(unittest.TestCase):
    def test_launch_pairs_global_ctas(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("requires SM90 or SM100/SM103")
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(Path(__file__).resolve().parents[3] /
                                                          "quack_for_communication_overlap")))
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from intra_node_combine_kernel import RegisterIntraNodeKernel

        # Read the hardware coordinates through the production launch wrapper.
        # A numerical reduction alone would also pass with the cluster attribute omitted.
        class BlockRanks(RegisterIntraNodeKernel):
            @cute.kernel
            def kernel(self, received: Optional[tuple], rows: cute.Tensor, output: cute.Tensor,
                       ready_groups: Optional[cute.Tensor], score_inputs: Optional[tuple],
                       score_outputs: Optional[tuple]):
                if cute.arch.thread_idx()[0] == 0:
                    output[cute.arch.block_idx()[0]] = cute.arch.block_in_cluster_idx()[0]

        ranks = torch.full((8,), -1, dtype=torch.int32, device="cuda")
        tensor = from_dlpack(ranks)
        args = (None, tensor, tensor, None, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        kernel = BlockRanks((), 128, 128, 8, 32, 512, True, 128, cluster_m=2)
        compiled = cute.compile(kernel, *args)
        compiled(*args)
        self.assertEqual(ranks.tolist(), [0, 1] * 4)

    def test_register_prefetch_group_readiness_and_reuse(self):
        import torch
        root = os.environ.get("QUACK_ROOT", str(Path(__file__).resolve().parents[3] /
                                                "quack_for_communication_overlap"))
        sys.path.insert(0, root)
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from intra_node_combine_kernel import RegisterIntraNodeKernel
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("requires SM90 or SM100/SM103")
        width, tile = 512, 128
        cases = [(*case, 1) for case in product((1, 2, 3), (False, True), (False, True))]
        cases.append((3, True, True, 2))
        for group_tiles, poll_once, local_domains, cluster_m in cases:
            # The clustered case gives all eight CTAs payload even in the one-tile tail.
            first_rows, second_rows, ctas = (37, 19, 4) if cluster_m == 1 else (769, 271, 8)
            tokens = first_rows + second_rows
            for dtype in (torch.bfloat16, torch.float16):
                for tiled in (False, True):
                    for publish in (False, True):
                        with self.subTest(group_tiles=group_tiles, dtype=dtype, tiled=tiled,
                                          publish=publish, poll_once=poll_once,
                                          local_domains=local_domains, cluster_m=cluster_m):
                            # Two original-source domains, each reduced over eight GPUs.
                            masks = [[1 + ((row * 37) % 127) for row in range(first_rows)],
                                     [128 if row % 2 else 3 for row in range(second_rows)]]
                            selected = []
                            input_domains = []
                            offset = 0
                            for domain in masks:
                                active_rows = [[r + offset for r in rows]
                                               for rows in contribution_indices(domain, 8) if rows]
                                input_domains.append((offset, len(domain), len(selected), len(active_rows)))
                                selected += active_rows
                                offset += len(domain)
                            rows = torch.full((len(selected), tokens), -1, dtype=torch.int32, device="cuda")
                            indices = [torch.tensor(x, dtype=torch.int64, device="cuda") for x in selected]
                            counts = tuple(len(x) for x in selected)
                            buffers = [torch.empty(width * n, dtype=dtype, device="cuda") for n in counts]
                            for p, idx in enumerate(indices):
                                rows[p, idx] = torch.arange(idx.numel(), dtype=torch.int32, device="cuda")
                            output = torch.empty((tokens * width,) if tiled else (tokens, width),
                                                 dtype=dtype, device="cuda")
                            ready = torch.zeros(1, dtype=torch.int32, device="cuda")
                            cancel = torch.zeros_like(ready)
                            groups = (width // tile + group_tiles - 1) // group_tiles
                            published = torch.zeros_like(ready)
                            slots = torch.zeros(groups * ctas, dtype=torch.int32, device="cuda")
                            host_published = torch.zeros(1, dtype=torch.int32, pin_memory=True)
                            status, host_device_ptr = cuda.cuMemHostGetDevicePointer(host_published.data_ptr(), 0)
                            self.assertEqual(status, cuda.CUresult.CUDA_SUCCESS)
                            addresses = torch.tensor([ready.data_ptr(), cancel.data_ptr(), slots.data_ptr(),
                                                      published.data_ptr(), int(host_device_ptr)], dtype=torch.int64, device="cuda")
                            args = (tuple(from_dlpack(b, assumed_align=16) for b in buffers),
                                    from_dlpack(rows), from_dlpack(output, assumed_align=16), from_dlpack(addresses))
                            stream = torch.cuda.Stream()
                            kernel = RegisterIntraNodeKernel(counts, width, tile, ctas, 32, 512, True,
                                                             tile if tiled else 0, cluster_m=cluster_m)
                            kernel.publish_ready = publish
                            kernel.poll_once_per_group = poll_once
                            kernel.publish_rdma_ready = publish
                            kernel.output_domains = ((0, first_rows), (first_rows, 0), (first_rows, second_rows))
                            kernel.input_domains = tuple(input_domains) if local_domains else None
                            kernel.group_tiles, kernel.prefetch_peers, kernel.lanes_per_group = group_tiles, 4, 4
                            launch_args = (*args, cuda.CUstream(stream.cuda_stream))
                            check_scores = local_domains and tiled and publish and poll_once and group_tiles == 2
                            if check_scores:
                                score_inputs = [torch.randn((n, 8), device="cuda") for n in counts]
                                score_outputs = [torch.empty((len(domain), 8), device="cuda") for domain in masks]
                                launch_args += (tuple(from_dlpack(b) for b in score_inputs),
                                                tuple(from_dlpack(b) for b in score_outputs))
                                score_reference = torch.zeros((tokens, 8), device="cuda")
                                for idx, vals in zip(indices, score_inputs):
                                    score_reference[idx] += vals
                            compiled = cute.compile(kernel, *launch_args)
                            for iteration in range(2):
                                if check_scores:
                                    for b in score_outputs:
                                        b.fill_(float("nan"))
                                ready.zero_()
                                published.zero_()
                                host_published.zero_()
                                slots.zero_()
                                output.fill_(-100)
                                for b in buffers:
                                    b.fill_(float('nan'))
                                values = [torch.randn((n, width), device="cuda", dtype=dtype) for n in counts]
                                expected = torch.zeros((tokens, width), device="cuda", dtype=torch.float32)
                                for idx, val in zip(indices, values):
                                    expected[idx] += val.float()
                                torch.cuda.synchronize()
                                compiled(*launch_args)
                                try:
                                    time.sleep(0.05)
                                    torch.testing.assert_close(output, torch.full_like(output, -100),
                                                               rtol=0, atol=0)
                                    self.assertEqual(published.item(), 0)
                                    # Publish real data group by group while combine polls.
                                    for group in range(groups):
                                        lo, hi = group * group_tiles, min((group + 1) * group_tiles, width // tile)
                                        for b, val, n in zip(buffers, values, counts):
                                            b.view(width // tile, n, tile)[lo:hi].copy_(
                                                val.view(n, width // tile, tile).permute(1, 0, 2)[lo:hi])
                                        ready.fill_(group + 1)
                                        if publish:
                                            deadline = time.monotonic() + 20
                                            while host_published.item() < group + 1 and time.monotonic() < deadline:
                                                time.sleep(0.001)
                                            self.assertEqual(host_published.item(), group + 1)
                                            self.assertEqual(published.item(), group + 1)
                                            if check_scores and group == 0:
                                                torch.testing.assert_close(torch.cat(score_outputs), score_reference,
                                                                           rtol=0, atol=0)
                                            # Consume the finished group before releasing the next:
                                            # a prefix must imply completed stores for every source.
                                            for start, count in kernel.output_domains:
                                                if tiled:
                                                    actual = (output.view(-1)[start * width:(start + count) * width]
                                                              .view(width // tile, count, tile)[lo:hi]
                                                              .permute(1, 0, 2).reshape(count, (hi - lo) * tile))
                                                else:
                                                    actual = output[start:start + count, lo * tile:hi * tile]
                                                torch.testing.assert_close(
                                                    actual, expected[start:start + count, lo * tile:hi * tile].to(dtype),
                                                    rtol=0, atol=0)
                                    done = torch.cuda.Event()
                                    done.record(stream)
                                    # Bounded host wait; failure cancels kernel polling.
                                    deadline = time.monotonic() + 20
                                    while not done.query() and time.monotonic() < deadline:
                                        time.sleep(0.01)
                                    self.assertTrue(done.query(), "combine timed out")
                                    if tiled:
                                        # Inspect each physical column-group span directly;
                                        # unequal domains catch a mistaken global tile stride.
                                        for start, count in kernel.output_domains:
                                            packed = output.view(-1)[start * width:(start + count) * width]
                                            for group in range(groups):
                                                first = group * group_tiles
                                                tiles_in_group = min(group_tiles, width // tile - first)
                                                span = packed[first * count * tile:
                                                              (first + tiles_in_group) * count * tile]
                                                reference = (expected[start:start + count,
                                                                      first * tile:(first + tiles_in_group) * tile]
                                                             .reshape(count, tiles_in_group, tile)
                                                             .permute(1, 0, 2).contiguous().view(-1))
                                                torch.testing.assert_close(span, reference.to(dtype), rtol=0, atol=0)
                                    else:
                                        torch.testing.assert_close(output, expected.to(dtype), rtol=0, atol=0)
                                finally:
                                    cancel.fill_(1)
                                    torch.cuda.current_stream().synchronize()
                                    stream.synchronize()
                                    cancel.zero_()
                            # Cancellation also releases a launch with no ready groups.
                            host_published.zero_()
                            ready.zero_()
                            published.zero_()
                            slots.zero_()
                            torch.cuda.synchronize()
                            compiled(*launch_args)
                            cancel.fill_(1)
                            torch.cuda.current_stream().synchronize()
                            stream.synchronize()

                            self.assertEqual(published.item(), 0)
                            self.assertEqual(host_published.item(), 0)

    def test_empty_outputs_publish_without_payload(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("requires SM90 or SM100/SM103")
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(Path(__file__).resolve().parents[3] /
                                                         "quack_for_communication_overlap")))
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack
        from intra_node_combine_kernel import RegisterIntraNodeKernel
        rows = torch.full((1, 1), -1, dtype=torch.int32, device="cuda")
        output = torch.full((1,), -100, dtype=torch.bfloat16, device="cuda")
        ready = torch.zeros(1, dtype=torch.int32, device="cuda")
        cancel = torch.zeros_like(ready)
        done = torch.zeros_like(ready)
        slots = torch.zeros(8, dtype=torch.int32, device="cuda")
        pointers = torch.tensor([ready.data_ptr(), cancel.data_ptr(), slots.data_ptr(), done.data_ptr()],
                                dtype=torch.int64, device="cuda")
        args = (None, from_dlpack(rows), from_dlpack(output, assumed_align=16), from_dlpack(pointers))
        kernel = RegisterIntraNodeKernel((), 512, 128, 4, 32, 512, True, 128)
        kernel.source_tokens, kernel.publish_ready = 0, True
        kernel.input_domains = ((0, 0, 0, 0),)
        kernel.output_domains = ((0, 0),)
        kernel.group_tiles, kernel.prefetch_peers, kernel.lanes_per_group = 3, 4, 4
        stream = torch.cuda.Stream()
        compiled = cute.compile(kernel, *args, cuda.CUstream(stream.cuda_stream))
        for _ in range(2):
            done.zero_()
            slots.zero_()
            torch.cuda.synchronize()
            compiled(*args, cuda.CUstream(stream.cuda_stream))
            try:
                deadline = time.monotonic() + 20
                while done.item() < 2 and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertEqual(done.item(), 2)
                self.assertEqual(output.item(), -100)
            finally:
                cancel.fill_(1)
                torch.cuda.current_stream().synchronize()
                stream.synchronize()
                cancel.zero_()



if __name__ == "__main__":
    unittest.main()
