import ctypes
import os
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from native import Proxy, Stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from benchmark_metadata_backend import (BenchmarkDeviceIndices, BenchmarkDeviceWeights, BenchmarkHostRoute, BenchmarkLocalStaging,
                                        BenchmarkRouting, BenchmarkScoreRouting, BenchmarkSource, BenchmarkWeightedRouting)

class NativeAbiTests(unittest.TestCase):
    def test_receiver_overlap_is_configured_after_receiver_before_connect(self):
        for overlap in (False, True):
            lib = MagicMock()
            lib.rme2_abi_version.return_value = 15
            def create(*args):
                ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p))[0] = 123
                return 0
            lib.rme2_create.side_effect = create
            for name in ('batch_payload_copy', 'd2h_after_local_staging', 'local_staging_after_d2h',
                         'receiver_kernel', 'receiver_overlap_exchange'):
                getattr(lib, 'rme2_set_' + name).return_value = 0
            with patch('native.C.CDLL', return_value=lib):
                proxy = Proxy('unused.so', 0, 0, 33, '/test', 120, True, -1,
                              nodes=2, receiver_kernel=True, receiver_overlap_exchange=overlap)
            try:
                calls = [call[0] for call in lib.method_calls]
                self.assertLess(calls.index('rme2_set_receiver_kernel'),
                                calls.index('rme2_set_receiver_overlap_exchange'))
                lib.rme2_set_receiver_overlap_exchange.assert_called_once_with(proxy.handle, int(overlap))
                lib.rme2_connect.assert_not_called()
                self.assertEqual(lib.rme2_set_receiver_overlap_exchange.argtypes,
                                 [ctypes.c_void_p, ctypes.c_int])
                self.assertEqual(lib.rme2_submit_with_local_forwarding.argtypes,
                                 [ctypes.c_void_p, ctypes.c_uint64] + [ctypes.c_void_p] * 9)
            finally:
                proxy.close()

    def test_extended_creation_passes_shape_and_borrows_all_buffers(self):
        lib = MagicMock()
        lib.rme2_abi_version.return_value = 15
        lib.rme2_create_with_geometry.return_value = 0
        for name in ("batch_payload_copy", "d2h_after_local_staging", "local_staging_after_d2h",
                     "receiver_kernel", "receiver_overlap_exchange"):
            getattr(lib, "rme2_set_" + name).return_value = 0

        def buffer(address):
            return SimpleNamespace(numel=lambda: 33 * 16, is_contiguous=lambda: True, data_ptr=lambda: address)

        with patch("native.C.CDLL", return_value=lib):
            proxy = Proxy("unused.so", 0, 0, 33, "/test", 120, True, -1, nodes=2, num_experts=256, top_k=16,
                          weights=(buffer(4096), buffer(8192)), expert_slots=buffer(12288))
            self.assertEqual(proxy.experts_per_gpu, 16)
            self.assertEqual(lib.rme2_create_with_geometry.call_args.args[-6:-1], (256, 16, 4096, 8192, 12288))
            lib.rme2_create.assert_not_called()
            with self.assertRaisesRegex(ValueError, "shapes differ"):
                proxy.submit(1, SimpleNamespace(num_experts=256, top_k=8), None)
            del lib.rme2_create_with_geometry
            with self.assertRaisesRegex(RuntimeError, "rebuilding"):
                Proxy("unused.so", 0, 0, 33, "/test", 120, True, -1, nodes=2, num_experts=64, top_k=4)

    def test_c_layouts_match_ctypes(self):
        result = subprocess.run([os.environ['RME2_ABI_BIN']], check=True, text=True, capture_output=True)
        layout = dict(line.split() for line in result.stdout.splitlines())
        for cls in (BenchmarkSource, BenchmarkRouting, BenchmarkWeightedRouting, BenchmarkScoreRouting, BenchmarkHostRoute,
                    BenchmarkDeviceIndices, BenchmarkDeviceWeights, BenchmarkLocalStaging):
            prefix = f'RdmaProxy{cls.__name__}.'
            self.assertEqual(int(layout.pop(prefix + 'size')), ctypes.sizeof(cls))
            for field, _ in cls._fields_:
                self.assertEqual(int(layout.pop(prefix + field)), getattr(cls, field).offset, prefix + field)
        self.assertEqual(int(layout.pop('size')), ctypes.sizeof(Stats))
        for field, offset in layout.items():
            self.assertEqual(int(offset), getattr(Stats, field).offset, field)

    def test_submit_passes_the_native_target_only_for_armed_epochs(self):
        proxy = Proxy.__new__(Proxy)
        proxy.handle, proxy.nodes, proxy.lib = 123, 2, MagicMock()
        proxy.route_records = True
        proxy.lib.rme2_submit.return_value = proxy.lib.rme2_submit_with_local_forwarding.return_value = 0
        proxy.num_experts, proxy.top_k = 128, 8
        plan = MagicMock(num_nodes=2, num_experts=128, top_k=8)
        for pointer, address in zip((plan.expert_offsets, plan.expert_token_indices, plan.node_offsets,
                                     plan.x3, plan.x4), range(10, 15)):
            pointer.data_ptr.return_value = address
        stream = SimpleNamespace(cuda_stream=20)
        target = (321, object(), object())
        proxy.submit(1, plan, stream)
        proxy.submit(2, plan, stream, local_forwarding=target)
        proxy.lib.rme2_submit.assert_called_once_with(123, 1, 10, 11, 12, 13, 14, 20)
        proxy.lib.rme2_submit_with_local_forwarding.assert_called_once_with(123, 2, 10, 11, 12, 13, 14, 20, *target)

    def test_local_receiver_uses_geometry_and_submits_local_route(self):
        lib = MagicMock()
        lib.rme2_abi_version.return_value = 15
        for name in ("create_with_geometry", "set_batch_payload_copy", "set_d2h_after_local_staging",
                     "set_local_staging_after_d2h", "set_receiver_kernel", "set_receiver_overlap_exchange", "submit"):
            getattr(lib, "rme2_" + name).return_value = 0
        with patch("native.C.CDLL", return_value=lib):
            proxy = Proxy("unused.so", 0, 0, 33, "/test", 120, True, -1, nodes=1, receiver_kernel=True)
        self.assertEqual(proxy.experts_per_gpu, 16)
        lib.rme2_create.assert_not_called()
        self.assertEqual(lib.rme2_create_with_geometry.call_args.args[-8:-4], (1, 0, 128, 8))
        plan = MagicMock(num_nodes=1, num_experts=128, top_k=8)
        stream = SimpleNamespace(cuda_stream=17)
        proxy.submit(1, plan, stream)
        self.assertEqual(lib.rme2_submit.call_args.args[4:7],
                         (plan.node_offsets.data_ptr(), plan.x3.data_ptr(), plan.x4.data_ptr()))
        plan.num_nodes = 2
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            proxy.submit(2, plan, stream)

    def test_full_wait_counters_survive_the_next_wait(self):
        proxy = Proxy.__new__(Proxy)
        proxy.handle = 123
        times = iter((1.25, 2.75))
        def wait(handle, out):
            self.assertEqual(handle, proxy.handle)
            ctypes.cast(out, ctypes.POINTER(Stats)).contents.native_ms = next(times)
            return 0
        proxy.lib = SimpleNamespace(rme2_wait=wait)
        first = proxy.wait_stats()
        self.assertEqual(proxy.wait()['native_ms'], 2.75)
        self.assertEqual(first.as_dict()['native_ms'], 1.25)

    def test_direct_output_borrows_pointer_and_checks_capacity(self):
        proxy = Proxy.__new__(Proxy)
        proxy.handle, proxy.tokens = 123, 33
        for address, size, valid in ((4096, 165, True), (0, 165, False),
                                     (4097, 165, False), (4096, 164, False)):
            def enable(handle, payload, capacity):
                self.assertEqual(handle, 123)
                ctypes.cast(payload, ctypes.POINTER(ctypes.c_void_p))[0] = address
                ctypes.cast(capacity, ctypes.POINTER(ctypes.c_uint64))[0] = size
                return 0
            proxy.lib = SimpleNamespace(rme2_enable_direct_x3_x4=enable)
            if valid:
                self.assertEqual(proxy.enable_direct_x3_x4(), address)
            else:
                with self.assertRaisesRegex(RuntimeError, 'invalid native'):
                    proxy.enable_direct_x3_x4()

    def test_device_indices_preserve_address_capacity_and_session(self):
        proxy = Proxy.__new__(Proxy)
        proxy.handle, proxy.tokens = 123, 33
        proxy.top_k = 8
        proxy.lib = SimpleNamespace()
        self.assertFalse(proxy.supports_device_indices())
        for pointer, elements, valid in ((4096, 264, True), (0, 264, False),
                                         (4097, 264, False), (4096, 263, False)):
            def lookup(handle, source, address, capacity):
                self.assertEqual((handle, source), (123, 15))
                ctypes.cast(address, ctypes.POINTER(ctypes.c_void_p))[0] = pointer
                ctypes.cast(capacity, ctypes.POINTER(ctypes.c_int))[0] = elements
                return 0
            proxy.lib = SimpleNamespace(rme2_enable_device_indices=lambda handle: 0,
                                        rme2_device_indices=lookup)
            self.assertTrue(proxy.supports_device_indices())
            self.assertFalse(proxy.supports_device_weights())
            with self.assertRaisesRegex(RuntimeError, 'direct GPU weights'):
                proxy.enable_device_indices_and_weights()
            proxy.lib.rme2_enable_device_indices_and_weights = MagicMock(return_value=0)
            proxy.lib.rme2_device_weights = lookup
            self.assertTrue(proxy.supports_device_weights())
            proxy.enable_device_indices_and_weights()
            proxy.lib.rme2_enable_device_indices_and_weights.assert_called_once_with(proxy.handle)
            if valid:
                view = proxy.device_index_array(15)
                self.assertIs(view.owner, proxy)
                self.assertEqual(view.__cuda_array_interface__['data'], (pointer, False))
                self.assertEqual(view.__cuda_array_interface__['shape'], (elements,))
                self.assertEqual(view.__cuda_array_interface__['typestr'], '<i4')
                weight = proxy.device_weight_array(15)
                self.assertIs(weight.owner, proxy)
                self.assertEqual(weight.__cuda_array_interface__,
                                 {**view.__cuda_array_interface__, 'typestr': '<f4'})
            else:
                with self.assertRaisesRegex(RuntimeError, 'invalid native GPU index'):
                    proxy.device_index_array(15)
                with self.assertRaisesRegex(RuntimeError, 'invalid native GPU weight'):
                    proxy.device_weight_array(15)

    def test_staging_capture_retains_tensor_owners_and_uses_separate_api(self):
        calls = []
        proxy = Proxy.__new__(Proxy)
        proxy.handle = 123
        proxy.lib = SimpleNamespace(
            rme2_staging_capture_begin=lambda handle, stream: calls.append(('begin', handle, stream)),
            rme2_staging_capture_end=lambda handle: calls.append(('end', handle)),
        )
        stream = SimpleNamespace(cuda_stream=456)
        plan = SimpleNamespace(launch=lambda s: calls.append(('gather', s.cuda_stream)))
        proxy.capture_staging(plan, stream)
        self.assertEqual(calls, [('begin', 123, 456), ('gather', 456), ('end', 123)])
        self.assertIs(proxy._staging_plan, plan)
        self.assertIs(proxy._staging_stream, stream)

        calls.clear()
        ready = object()
        stream.wait_event = lambda event: calls.append(('wait', event))
        proxy.capture_staging(plan, stream, source_ready=ready)
        self.assertEqual(calls, [('begin', 123, 456), ('wait', ready), ('gather', 456), ('end', 123)])
        self.assertIs(proxy._staging_source_ready, ready)

    def test_cuda_staging_replay_waits_for_each_new_source(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires CUDA PyTorch")
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA PyTorch")
        try:
            ready = torch.cuda.Event(external=True)
        except TypeError:
            self.skipTest("requires torch.cuda.Event(external=True)")

        # Exercise the actual external wait and replay with one GPU. Stand in
        # for the native capture boundary so the test needs no IPC peers.
        graph = torch.cuda.CUDAGraph()
        consumer, producer = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(consumer):
            src = torch.zeros(256, device="cuda")
            dst = torch.empty_like(src)
            ready.record(consumer)
            dst.copy_(src)
            consumer.synchronize()
            proxy = Proxy.__new__(Proxy)
            proxy.handle = None
            proxy.lib = SimpleNamespace(
                rme2_staging_capture_begin=lambda *args: graph.capture_begin(capture_error_mode="thread_local"),
                rme2_staging_capture_end=lambda *args: graph.capture_end())
            proxy.capture_staging(SimpleNamespace(launch=lambda stream: dst.copy_(src)), consumer,
                                  source_ready=ready)
            for value in (11, 23, 41):
                with torch.cuda.stream(producer):
                    torch.cuda._sleep(5_000_000)
                    src.fill_(value)
                    ready.record(producer)
                graph.replay()
                consumer.synchronize()
                producer.synchronize()
                self.assertTrue(torch.all(dst == value).item())


if __name__ == '__main__':
    unittest.main()
