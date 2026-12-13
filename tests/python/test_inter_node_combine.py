"""CPU map tests and opt-in Hopper/Blackwell post-RDMA reduction tests."""
import ctypes
from contextlib import nullcontext
import os
from pathlib import Path
import sys
import time
import weakref
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
from inter_node_combine import InterNodeCombine, TokenOrderCombine, inverse_token_rows


class LaunchTests(unittest.TestCase):
    def test_external_only_combine_releases_prototype_and_launch_descriptors(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")

        class Descriptor:
            def __init__(self, tensor, **kwargs):
                self.tensor = tensor

            def __c_pointers__(self):
                return self.tensor.data_ptr()

        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        combine.inputs = (torch.empty(1, 2, 8),)
        combine.torch, combine.num_tokens, combine.width = torch, 2, 8
        combine.output = torch.empty(2, 8)
        prototype = weakref.ref(combine.output)
        combine.arguments = ((), object(), Descriptor(combine.output), None)
        combine.stream, combine.start, combine.end = Mock(), Mock(), Mock()
        combine.launch_stream, combine.score_buffers = object(), ()
        combine.check_enabled = False
        combine.compiled = combine.score_compiled = lambda *args: None
        combine.release_default_output()
        self.assertIsNone(prototype())
        with self.assertRaisesRegex(ValueError, "requires an output"):
            combine.prepare_output(None)
        with patch.dict(sys.modules, {"cutlass.cute.runtime": SimpleNamespace(from_dlpack=Descriptor)}):
            for foreground_first in (True, False):
                dx, ds = torch.empty(2, 8), torch.empty(2, 8)
                refs = weakref.ref(dx), weakref.ref(ds)
                combine.enqueue(output=combine.prepare_output(dx), scores=ds)
                del dx, ds
                self.assertTrue(all(ref() is not None for ref in refs))
                if foreground_first:
                    combine.release_after_reset()
                    self.assertTrue(all(ref() is None for ref in refs))
                    with self.assertRaisesRegex(RuntimeError, "still active"):
                        combine.enqueue()
                combine.finish()
                combine.release_after_reset()
                self.assertTrue(all(ref() is None for ref in refs))
                with self.assertRaisesRegex(RuntimeError, "no inter-node combine"):
                    combine.finish()

    def test_abort_joins_partial_map_restore_before_combine_launch(self):
        from intra_node_combine import IntraNodeCombine

        combine = IntraNodeCombine.__new__(IntraNodeCombine)
        calls = Mock()
        combine.launched, combine.stream = False, calls.stream
        combine.exchange = SimpleNamespace(return_maps=SimpleNamespace(slab=calls.slab))
        combine.torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda _: nullcontext(),
                                                            nvtx=SimpleNamespace(range=nullcontext)))
        combine._bind_return_views = Mock(side_effect=RuntimeError("view binding failed"))
        maps = SimpleNamespace(slab=object())
        with self.assertRaisesRegex(RuntimeError, "view binding failed"):
            combine.restore_return_maps(maps)
        calls.slab.copy_.assert_called_once_with(maps.slab, non_blocking=True)
        calls.stream.synchronize.assert_not_called()
        combine.abort()
        combine.abort()
        calls.stream.synchronize.assert_called_once_with()

    def test_abort_wakes_and_joins_both_consumers(self):
        from intra_node_combine import IntraNodeCombine
        combine = IntraNodeCombine.__new__(IntraNodeCombine)
        calls = Mock()
        combine.launched = True
        combine.stream, combine.control_stream = calls.local, calls.control
        combine.cancel, combine.cancel_value = calls.cancel, object()
        combine.inter_node_combine = calls.inter
        combine.torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda _: nullcontext()))
        combine.abort()
        calls.cancel.copy_.assert_called_once_with(combine.cancel_value, non_blocking=True)
        self.assertEqual([c[0] for c in calls.mock_calls],
                         ["cancel.copy_", "control.synchronize", "local.synchronize", "inter.join"])
        self.assertFalse(combine.launched)

    def test_current_local_event_precedes_each_launch(self):
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        calls = Mock()
        combine.stream, combine.start, combine.end = calls.stream, calls.start, calls.end
        combine.stream.cuda_stream = 17
        combine.cuda = SimpleNamespace(CUstream=int)
        combine.arguments = ()
        combine.output = object()
        combine.compiled = calls.launch
        combine.check_enabled = False
        for event in (object(), object()):
            calls.reset_mock()
            combine.run(local_finished=event)
            self.assertEqual([call[0] for call in calls.mock_calls],
                             ["stream.wait_event", "start.record", "launch", "end.record",
                              "end.synchronize", "start.elapsed_time"])
            combine.stream.wait_event.assert_called_once_with(event)

    def test_backward_combine_writes_and_checks_separate_output(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        combine.stream, combine.start, combine.end = Mock(), Mock(), Mock()
        combine.stream.cuda_stream = 17
        combine.cuda = SimpleNamespace(CUstream=int)
        combine.check_enabled, combine.check = True, Mock()
        combine.output = torch.full((3, 8), 5.)
        combine.num_tokens, combine.width = combine.output.shape
        combine.inputs = (combine.output,)
        combine.arguments = ((), object(), combine.output, None)
        combine.compiled = lambda buffers, rows, dest, addresses, stream: dest.fill_(7.)
        dx = torch.empty_like(combine.output)
        dlpack = SimpleNamespace(from_dlpack=lambda tensor, **kwargs: tensor)
        with patch.dict(sys.modules, {"cutlass.cute.runtime": dlpack}):
            combine.run(local_finished=object(), output=dx)
        combine.check.assert_called_once_with(output=dx)
        self.assertTrue(torch.all(dx == 7.).item())
        self.assertTrue(torch.all(combine.output == 5.).item())

    def test_prepared_output_owns_each_descriptor_until_its_launch(self):
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        calls = Mock()
        combine.stream, combine.start, combine.end = calls.stream, calls.start, calls.end
        combine.compiled, combine.check_enabled, combine.check = calls.launch, True, calls.check
        combine.launch_stream = object()
        combine.cuda = SimpleNamespace(CUstream=Mock(side_effect=AssertionError("stream was already bound")))

        def tensor(address):
            return SimpleNamespace(shape=(3, 8), dtype="bf16", device=0, is_contiguous=lambda: True,
                                   data_ptr=lambda: address)

        combine.output = tensor(16)
        combine.num_tokens, combine.width = combine.output.shape
        combine.inputs = (combine.output,)
        buffers, rows, addresses = object(), object(), None
        combine.arguments = buffers, rows, object(), addresses
        outputs = [tensor(32), tensor(48)]
        descriptors = [SimpleNamespace(__c_pointers__=Mock()) for _ in outputs]
        wrap = Mock(side_effect=descriptors)
        with patch.dict(sys.modules, {"cutlass.cute.runtime": SimpleNamespace(from_dlpack=wrap)}):
            with self.assertRaisesRegex(ValueError, "row-major layout"):
                combine.prepare_output(tensor(17))
            prepared = [combine.prepare_output(output) for output in outputs]
        self.assertEqual(wrap.call_count, 2)
        for output, descriptor in zip(outputs, descriptors):
            wrap.assert_any_call(output, assumed_align=16)
            descriptor.__c_pointers__.assert_called_once_with()
        self.assertEqual(calls.mock_calls, [])
        for idx in (1, 0):
            ready = object()
            calls.reset_mock()
            combine.run(local_finished=ready, output=prepared[idx])
            self.assertEqual([c[0] for c in calls.mock_calls],
                             ["stream.wait_event", "start.record", "launch", "end.record",
                              "end.synchronize", "start.elapsed_time", "check"])
            calls.stream.wait_event.assert_called_once_with(ready)
            calls.launch.assert_called_once_with(buffers, rows, descriptors[idx], addresses, combine.launch_stream)
            calls.check.assert_called_once_with(output=outputs[idx])

    def test_backward_keeps_both_output_descriptors_through_the_current_end_event(self):
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        combine.stream, combine.start, combine.end = Mock(), Mock(), Mock()
        combine.compiled, combine.score_compiled, combine.score_buffers = Mock(), Mock(), object()
        combine.check_enabled, combine.launch_stream = False, object()
        combine.num_tokens, combine.torch = 2, SimpleNamespace(float32="fp32")
        combine.inputs = (SimpleNamespace(device=0),)
        dx, dx_args, score_arg = object(), (object(),), object()
        scores = SimpleNamespace(shape=(2, 8), device=0, dtype="fp32", is_contiguous=lambda: True)
        combine._output_arguments = Mock(return_value=dx_args)
        combine.cuda = SimpleNamespace(CUstream=lambda _: combine.launch_stream)
        with patch.dict(sys.modules, {"cutlass.cute.runtime": SimpleNamespace(from_dlpack=lambda _: score_arg)}):
            combine.enqueue(output=dx, scores=scores)
        combine.score_compiled.assert_called_once_with(*dx_args, combine.launch_stream, combine.score_buffers,
                                                       (score_arg,))
        combine.end.synchronize.side_effect = lambda: self.assertEqual(combine._pending,
                                                                      (dx, dx_args, scores, (score_arg,)))
        combine.finish()
        self.assertIsNone(combine._pending)
        combine.stream.synchronize.assert_not_called()

    def test_preparing_zero_tokens_preserves_the_output_and_producer_wait(self):
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        combine.compiled = None
        combine.stream, combine.start, combine.end = Mock(), Mock(), Mock()
        combine.check_enabled, combine.check = True, Mock()
        output, ready = object(), object()
        self.assertIs(combine.prepare_output(output), output)
        combine.run(local_finished=ready, output=output)
        combine.stream.wait_event.assert_called_once_with(ready)
        combine.end.synchronize.assert_called_once_with()
        combine.stream.synchronize.assert_not_called()
        combine.check.assert_called_once_with(output=output)

    def test_failed_end_record_drains_launch_before_releasing_descriptor(self):
        combine = TokenOrderCombine.__new__(TokenOrderCombine)
        combine.stream, combine.start, combine.end = Mock(), Mock(), Mock()
        combine.end.record.side_effect = RuntimeError("injected event record failure")
        combine.output = object()
        combine.compiled, combine.arguments, combine.launch_stream = Mock(), (), object()
        combine.stream.cuda_stream = 17
        combine.cuda = SimpleNamespace(CUstream=int)
        combine.stream.synchronize.side_effect = lambda: self.assertIs(combine._pending[1], combine.arguments)
        with self.assertRaisesRegex(RuntimeError, "event record failure"):
            combine.run()
        combine.end.synchronize.assert_not_called()
        combine.stream.synchronize.assert_called_once_with()
        self.assertIsNone(combine._pending)


class MappingTests(unittest.TestCase):
    def test_independent_unsorted_domains(self):
        domains = [[5, 0, 2], [2, 4], [], [0, 5, 3]]
        inverse = inverse_token_rows(domains, 7)
        self.assertEqual(inverse[0], [1, -1, 2, -1, -1, 0, -1])
        # Independent scatter reference versus gather in original token order.
        expected = [0] * 7
        packed = [[100 * (node + 1) + token for token in ids]
                  for node, ids in enumerate(domains)]
        for ids, values in zip(domains, packed):
            for token, value in zip(ids, values):
                expected[token] += value
        actual = [sum(values[rows[token]] for rows, values in zip(inverse, packed)
                      if rows[token] >= 0) for token in range(7)]
        self.assertEqual(actual, expected)
        self.assertEqual(actual[6], 0)
        self.assertEqual(inverse_token_rows([[], []], 0), [[], []])

    def test_reject_invalid_routes(self):
        for ids in ([1, 1], [-1], [3]):
            with self.assertRaises(ValueError):
                inverse_token_rows([ids], 3)
        with self.assertRaises(ValueError):
            inverse_token_rows([], -1)


class DynamicMappingTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        self.torch = torch
        self.device = torch.device("cuda" if os.environ.get("RDMA_PROXY_TEST_CUDA") == "1" else "cpu")
        self.capacity, self.width, self.tile = 6, 32, 16
        if self.device.type == "cuda":
            sys.path.insert(0, os.environ.get("QUACK_ROOT", str(
                Path(__file__).resolve().parents[3] / "quack_for_communication_overlap")))

    def make_source(self, num_nodes, dynamic=True, direct=True):
        nodes = list(range(num_nodes))
        storage = [self.torch.empty(self.capacity * self.width, dtype=self.torch.bfloat16,
                                    device=self.device) for _ in nodes]
        self.queries, self.builds = [], []

        def query(handle, node, indices, size, count, total):
            self.queries.append(node)
            tokens = self.domains[node]
            ctypes.cast(count, ctypes.POINTER(ctypes.c_uint64))[0] = len(tokens)
            ctypes.cast(total, ctypes.POINTER(ctypes.c_uint64))[0] = self.capacity
            if indices is not None:
                self.assertEqual(size, len(tokens))
                indices[:] = tokens
            return 0

        def build(handle, destination_nodes, count, tokens, rows, elements):
            self.assertEqual(list(destination_nodes[:count]), nodes)
            self.assertEqual(tokens, self.capacity)
            self.assertEqual(elements, num_nodes * (tokens + 2))
            self.builds.append(ctypes.cast(rows, ctypes.c_void_p).value)
            for i, values in enumerate(self.reference_rows()):
                for j, value in enumerate(values):
                    rows[i * (tokens + 2) + j] = value
            return 0

        lib = SimpleNamespace(rdma_proxy_get_outgoing_token_indices=query)
        if direct:
            lib.rdma_proxy_build_inter_node_combine_rows = build
        # The two-node case places the local node second to exercise input ordering.
        return SimpleNamespace(
            nodes=nodes,
            dynamic_capacity=self.capacity if dynamic else None, outputs={},
            storage_for_node=storage.__getitem__,
            rdma_return=SimpleNamespace(receive_storage=storage, received={}),
            exchange=SimpleNamespace(node=nodes[-1], library=lib, handle=None, torch=self.torch,
                                     require=lambda status: self.assertEqual(status, 0)))

    def reference_rows(self):
        return [row + [len(tokens), 0] for row, tokens in
                zip(inverse_token_rows(self.domains, self.capacity), self.domains)]

    def install(self, source, routes):
        self.domains = [list(ids) for ids in routes[:len(source.nodes)]]
        expected = self.torch.zeros((self.capacity, self.width), dtype=self.torch.bfloat16,
                                    device=self.device)
        for node, ids in zip(source.nodes, self.domains):
            storage = source.storage_for_node(node)
            view = storage[:len(ids) * self.width].view(self.width // self.tile, len(ids), self.tile)
            outputs = source.outputs if node == source.exchange.node else source.rdma_return.received
            outputs[node] = view
            for row, token in enumerate(ids):
                value = 10 * (node + 1) + row
                view[:, row].fill_(value)
                expected[token] += value
        return expected

    def test_per_group_local_prefix_and_score_storage_without_network(self):
        torch = self.torch
        source = self.make_source(1)
        source.rdma_return = None
        source.cancel = torch.zeros(1, dtype=torch.int32, device=self.device)
        source.ready_groups = torch.zeros_like(source.cancel)
        source.group_tiles = 2
        scores = torch.empty((1, self.capacity, 8), device=self.device)
        source.score_storage = SimpleNamespace(scores=scores)
        self.install(source, ([1, 3],))
        options = SimpleNamespace(check_inter_node_combine=False, inter_node_combine_per_group=True,
                                  inter_node_combine_ctas=2)
        def setup(combine, inputs, *args, **kwargs):
            self.assertEqual(kwargs["receive_prefix"], source.ready_groups.data_ptr())
            self.assertIs(kwargs["cancel"], source.cancel)
            self.assertEqual(kwargs["group_tiles"], 2)
            self.assertEqual(len(inputs), 1)
            self.assertEqual(kwargs["score_buffers"][0].data_ptr(), scores.data_ptr())
            self.assertEqual(kwargs["capacity_buffers"][0].data_ptr(), source.storage_for_node(0).data_ptr())
            combine.num_ctas = 2
            combine.output = torch.empty((self.capacity, self.width), device=self.device)
        with patch.object(TokenOrderCombine, "__init__", setup):
            InterNodeCombine(source, options)

    def test_deferred_first_route_binds_registered_map_and_live_views(self):
        source = self.make_source(2)
        self.install(source, ([], []))
        rows = self.torch.empty((2, self.capacity + 2), device=self.device, dtype=self.torch.int32)
        source.exchange.return_maps = SimpleNamespace(inter_rows=rows)
        combine = InterNodeCombine.__new__(InterNodeCombine)
        inputs, _, capacity, reserved = combine._init_route_data(source, defer_routes=True)
        self.assertIs(reserved, rows)
        self.assertIsNone(combine.rows_host)
        self.assertEqual(capacity, self.capacity)
        self.assertEqual([t.shape[1] for t in inputs], [0, 0])
        self.install(source, ([4, 1], [2]))
        combine.bind_return_views(source, [2, 1])
        self.assertEqual([t.shape[1] for t in combine.inputs], [2, 1])
        self.assertEqual((self.queries, self.builds), ([], []))

    def test_direct_refresh_and_independent_check(self):
        torch = self.torch
        generations = (([], []), ([4, 1], [1, 2]), ([], [2]), ([3, 0], [0, 4]))
        for num_nodes in (1, 2):
            with self.subTest(num_nodes=num_nodes):
                source = self.make_source(num_nodes)
                uploads = []
                copy = torch.Tensor.copy_

                def track_copy(dst, src, *args, **kwargs):
                    uploads.append((dst.data_ptr(), src.data_ptr(), src.numel()))
                    return copy(dst, src, *args, **kwargs)

                for epoch, routes in enumerate(generations):
                    expected = self.install(source, routes)
                    self.queries.clear()
                    with patch.object(torch.Tensor, "copy_", track_copy):
                        if epoch == 0:
                            if self.device.type == "cuda":
                                options = SimpleNamespace(check_inter_node_combine=False, inter_node_combine_ctas=2)
                                combine = InterNodeCombine(source, options)
                            else:
                                combine = InterNodeCombine.__new__(InterNodeCombine)
                                combine.torch, combine.width = torch, self.width
                                combine.inputs, combine.token_lists, combine.num_tokens, combine.rows = (
                                    combine._init_route_data(source))
                        else:
                            combine.refresh_routes(source)
                    self.assertEqual(self.queries, [])
                    self.assertEqual(len(self.builds), epoch + 1)
                    self.assertEqual(len(uploads), epoch + 1)
                    self.assertEqual(uploads[-1], (combine.rows.data_ptr(), self.builds[-1],
                                                   num_nodes * (self.capacity + 2)))
                    self.assertEqual(uploads[-1], uploads[0])
                    self.assertEqual(combine.rows_host.is_pinned(), self.device.type == "cuda")
                    self.assertEqual(combine.rows.tolist(), self.reference_rows())
                    if self.device.type == "cuda":
                        combine.run()
                        torch.testing.assert_close(combine.output, expected)
                    else:
                        combine.output = expected
                    if epoch == len(generations) - 1:
                        # A same-length permutation in the independent x3 source must fail the check.
                        self.domains[0].reverse()
                        with self.assertRaises(AssertionError):
                            combine.check()
                    else:
                        combine.check()
                    self.assertEqual(self.queries, [n for n in source.nodes for _ in range(2)])

                source.outputs[source.exchange.node] = source.outputs[source.exchange.node][:, :1]
                with self.assertRaisesRegex(ValueError, "lengths disagree"):
                    combine.refresh_routes(source)

    def test_static_and_older_dynamic_library_use_x3_queries(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                source = self.make_source(2, dynamic=dynamic, direct=not dynamic)
                self.install(source, ([5, 1], []))
                combine = InterNodeCombine.__new__(InterNodeCombine)
                combine.torch = self.torch
                _, lists, capacity, prepared = combine._init_route_data(source)
                self.assertEqual(lists, self.domains)
                self.assertEqual(capacity, self.capacity)
                self.assertIsNone(prepared)
                self.assertEqual(self.builds, [])
                self.assertEqual(self.queries, [0, 0, 1, 1])
                if dynamic:
                    combine.num_tokens = capacity
                    combine.rows = self.torch.empty((2, capacity + 2), dtype=self.torch.int32, device=self.device)
                    self.install(source, ([], [5, 0]))
                    combine.refresh_routes(source)
                    self.assertEqual(combine.rows.tolist(), self.reference_rows())
                    self.assertEqual(combine.token_lists, self.domains)


@unittest.skipUnless(os.environ.get('RDMA_PROXY_TEST_CUDA') == '1', 'requires CUDA opt-in')
class KernelTests(unittest.TestCase):
    def test_streamed_receive_groups_reuse_partial_group_and_cancel(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("requires SM90 or SM100/SM103")
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(
            Path(__file__).resolve().parents[3] / "quack_for_communication_overlap")))
        tokens, tiles, tile = 5, 5, 128
        domains = [[4, 1], [1, 3, 0]]
        inputs = [torch.empty((tiles, len(ids), tile), device="cuda", dtype=torch.bfloat16) for ids in domains]
        prefix = torch.zeros(1, device="cuda", dtype=torch.int32)
        cancel = torch.zeros_like(prefix)
        stop = torch.ones(1, dtype=torch.int32, pin_memory=True)
        score_inputs = [torch.randn((len(ids), 8), device="cuda") for ids in domains]
        expected_scores = torch.zeros((tokens, 8), device="cuda")
        for ids, rows in zip(domains, score_inputs):
            expected_scores[ids] += rows
        remote_scores = score_inputs[1].clone()
        score_inputs[1].fill_(float("nan"))
        combine = TokenOrderCombine(inputs, domains, tokens, ctas=2, receive_prefix=prefix.data_ptr(),
                                    cancel=cancel, group_tiles=2, score_buffers=score_inputs)
        local_done = torch.cuda.Event()
        producer = torch.cuda.current_stream()
        for epoch in range(2):
            # The overlapping token, absent token and partial last group have independent reference rows.
            values = [torch.randn((len(ids), tiles * tile), device="cuda").to(torch.bfloat16)
                      for ids in domains]
            expected = torch.zeros_like(combine.output, dtype=torch.float32)
            for ids, rows in zip(domains, values):
                expected[ids] += rows.float()
            expected = expected.to(torch.bfloat16)
            output = torch.empty_like(combine.output)
            inputs[0].copy_(values[0].view(-1, tiles, tile).transpose(0, 1))
            remote = values[1].view(-1, tiles, tile).transpose(0, 1).contiguous()
            inputs[1].fill_(float("nan"))
            prefix.zero_()
            scores = torch.full_like(expected_scores, float("nan")) if epoch == 1 else None
            local_done.record(producer)
            destination = output if epoch == 0 else combine.prepare_output(output)
            combine.enqueue(local_finished=local_done, output=destination, scores=scores)
            try:
                for g, first in enumerate(range(0, tiles, 2)):
                    self.assertFalse(combine.end.query())
                    inputs[1][first:first + 2].copy_(remote[first:first + 2])
                    if g == 0 and scores is not None:
                        score_inputs[1].copy_(remote_scores)
                    prefix.fill_(g + 1)
                    producer.synchronize()
                deadline = time.monotonic() + 5
                while not combine.end.query() and time.monotonic() < deadline:
                    time.sleep(0.001)
                self.assertTrue(combine.end.query(), "final consumer did not retire all three groups")
                combine.finish()
            finally:
                cancel.copy_(stop, non_blocking=True)
                producer.synchronize()
                combine.join()
                cancel.zero_()
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
            if scores is not None:
                torch.testing.assert_close(scores, expected_scores, atol=0, rtol=0)
        # A failed transport can leave the kernel waiting on group zero indefinitely.
        prefix.zero_()
        combine.output.fill_(123)
        local_done.record(producer)
        combine.enqueue(local_finished=local_done)
        cancel.copy_(stop, non_blocking=True)
        producer.synchronize()
        combine.join()
        self.assertTrue((combine.output == 123).all().item())

    def test_score_columns_follow_token_order_and_overwrite_missing_rows(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest("requires SM90 or SM100/SM103")
        sys.path.insert(0, os.environ.get("QUACK_ROOT", str(
            Path(__file__).resolve().parents[3] / "quack_for_communication_overlap")))
        domains = [[3, 1, 2], [1, 3]]
        dx = [torch.zeros((3, len(ids), 128), device="cuda", dtype=torch.bfloat16) for ids in domains]
        for k in (4, 8, 16):
            scores = [torch.zeros((len(ids), k), device="cuda") for ids in domains]
            combine = TokenOrderCombine(dx, domains, 5, ctas=2, score_buffers=scores)
            dense = torch.empty_like(combine.output)
            combine.release_default_output()
            output = scores[0].new_full((5, k), float("nan"))
            for iteration in range(2):
                dense.fill_(float("nan"))
                expected = torch.zeros_like(output)
                for node, ids in enumerate(domains):
                    scores[node].zero_()
                    scores[node][:, k - 1 - node - iteration] = torch.arange(len(ids), device="cuda") + 1.003 + iteration
                    expected[ids] += scores[node]
                ready = torch.cuda.Event()
                ready.record()
                combine.run(local_finished=ready, output=dense, scores=output)
                self.assertTrue((dense == 0).all().item())
                torch.testing.assert_close(output, expected, atol=0, rtol=0)

    def test_token_order_empty_domains_and_iteration_reuse(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10):
            self.skipTest('requires SM90 or SM100/SM103')
        sys.path.insert(0, os.environ.get('QUACK_ROOT', str(
            Path(__file__).resolve().parents[3] / 'quack_for_communication_overlap')))
        for dtype in (torch.bfloat16, torch.float16):
            for domains, tokens in (([[5, 0, 2]], 7), ([[]], 7), ([[]], 0),
                                    ([[5, 0, 2], [2, 4]], 7),
                                    ([[5, 0, 2], [], [4, 2], [0, 5, 3]], 7),
                                    ([[], []], 7), ([[], []], 0)):
                for tile in (8, 128):
                    with self.subTest(dtype=dtype, domains=domains, tokens=tokens, tile=tile):
                        width = tile * 3
                        inputs = [torch.empty((3, len(ids), tile), dtype=dtype, device='cuda')
                                  for ids in domains]
                        combine = TokenOrderCombine(inputs, domains, tokens, check=True,
                                                    ctas=1 if tile == 8 else 4)
                        local_finished = torch.cuda.Event()
                        outputs = [combine.output, torch.empty_like(combine.output), torch.empty_like(combine.output)]
                        references = []
                        for iteration, out in enumerate(outputs):
                            expected = torch.zeros((tokens, width), dtype=torch.float32, device='cuda')
                            for tensor, ids in zip(inputs, domains):
                                values = torch.randn((len(ids), width), dtype=dtype, device='cuda') + iteration
                                tensor.copy_(values.view(len(ids), 3, tile).permute(1, 0, 2))
                                for row, token in enumerate(ids):
                                    expected[token] += values[row].float()
                            out.fill_(float('nan'))
                            local_finished.record()
                            dest = out if iteration else None
                            if iteration == 2:
                                dest = combine.prepare_output(out)
                            combine.run(local_finished=local_finished, output=dest)
                            references.append(expected.to(dtype))
                            for produced, reference in zip(outputs, references):
                                torch.testing.assert_close(produced, reference, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
