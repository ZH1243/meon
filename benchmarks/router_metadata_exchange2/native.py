"""ctypes ABI; no PyTorch dependency and no metadata copies in the timed path."""
import ctypes as C


class Stats(C.Structure):
    _fields_ = [(name, C.c_double) for name in (
        "metadata_launch_barrier_ms", "metadata_gpu_ms", "metadata_completion_wait_ms", "metadata_barrier_wait_ms",
        "exchange_gpu_ms", "sender_completion_wait_ms", "peer_completion_wait_ms",
        "headers_d2h_ms", "payload_d2h_ms", "payload_checks_ms", "payload_submit_ms",
        "payload_event_record_ms", "payload_completion_ms", "payload_other_ms", "install_ms", "native_ms",
        "rdma_post_ms", "rdma_poll_ms", "rdma_post_recv_ms", "rdma_work_complete_ms",
        "local_staging_gpu_ms", "local_staging_wait_ms", "staging_before_d2h_wait_ms",
        "receiver_gpu_ms", "receiver_wait_ms")]
    _fields_ += [(name, C.c_uint64) for name in (
        "received_index_bytes", "peer_received_index_bytes", "header_bytes", "rdma_sent_bytes", "rdma_received_bytes",
        "x3_x4_sent_bytes", "x3_x4_received_bytes", "receiver_copy_bytes", "payload_copy_bytes")]

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


class DeviceIndexArray:
    """A GPU routing list owned by the live exchange session."""

    def __init__(self, owner, address, capacity, typestr="<i4"):
        self.owner = owner
        self.address = address
        self.capacity = capacity
        self.__cuda_array_interface__ = {
            "version": 3, "shape": (capacity,), "typestr": typestr,
            "data": (address, False), "strides": None,
        }


class Proxy:
    def __init__(self, library, rank, device, tokens, shm_name, timeout, validate, core,
                 per_source_readback=False, metadata_barrier=False, batch_payload_copy=False,
                 nodes=1, node=0, d2h_after_local_staging=False, local_staging_after_d2h=False,
                 receiver_kernel=False, receiver_overlap_exchange=False, weights=None, expert_slots=None,
                 num_experts=128, top_k=8):
        # The standalone single-node benchmark still uses its legacy index-only layout.
        self.route_records = nodes == 2 or receiver_kernel
        extended = (num_experts, top_k) != (128, 8) or (nodes == 1 and receiver_kernel)
        if num_experts not in (64, 128, 256) or top_k not in (4, 8, 16) or (extended and not self.route_records):
            raise ValueError("unsupported metadata routing shape")
        self.num_experts, self.top_k = num_experts, top_k
        self.experts_per_gpu = num_experts // (nodes * 8)
        self.nodes = nodes
        self.tokens = tokens
        if expert_slots is not None and weights is None:
            raise ValueError("expert slots require weighted expert records")
        self.expert_slots = expert_slots
        self.weights = weights  # The exchange and captured graph borrow both device allocations.
        self.lib = C.CDLL(str(library))  # CDLL releases the GIL in native calls.
        self.handle = C.c_void_p()
        self.lib.rme2_abi_version.restype = C.c_int
        if self.lib.rme2_abi_version() != 15:
            raise RuntimeError("native ABI mismatch; rebuild the library")
        signatures = {
            "rme2_abi_version": ([], C.c_int),
            "rme2_error": ([], C.c_char_p),
            "rme2_create": ([C.c_int, C.c_int, C.c_int, C.c_char_p, C.c_double,
                              C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_void_p)], C.c_int),
            "rme2_rdma_init": ([C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_void_p, C.c_int], C.c_int),
            "rme2_rdma_connect": ([C.c_void_p, C.c_char_p], C.c_int),
            "rme2_set_batch_payload_copy": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_set_receiver_kernel": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_set_receiver_overlap_exchange": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_set_d2h_after_local_staging": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_set_local_staging_after_d2h": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_enable_direct_x3_x4": ([C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_uint64)], C.c_int),
            "rme2_export": ([C.c_void_p, C.c_void_p], C.c_int),
            "rme2_connect": ([C.c_void_p, C.c_void_p], C.c_int),
            "rme2_unlink": ([C.c_void_p], C.c_int),
            "rme2_disconnect": ([C.c_void_p], C.c_int),
            "rme2_capture_begin": ([C.c_void_p, C.c_void_p], C.c_int),
            "rme2_capture_end": ([C.c_void_p, C.c_int], C.c_int),
            "rme2_staging_capture_begin": ([C.c_void_p, C.c_void_p], C.c_int),
            "rme2_staging_capture_end": ([C.c_void_p], C.c_int),
            "rme2_submit": ([C.c_void_p, C.c_uint64] + [C.c_void_p] * 6, C.c_int),
            "rme2_wait": ([C.c_void_p, C.POINTER(Stats)], C.c_int),
            "rme2_view": ([C.c_void_p, C.c_int, C.POINTER(C.POINTER(C.c_int32)),
                            C.POINTER(C.POINTER(C.c_int32)), C.POINTER(C.c_int)], C.c_int),
            "rme2_x3_x4_view": ([C.c_void_p, C.POINTER(C.POINTER(C.c_int32)),
                                 C.POINTER(C.POINTER(C.c_uint8)), C.POINTER(C.c_int)], C.c_int),
            "rme2_destroy": ([C.c_void_p], None),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, result
        submit_forwarding = getattr(self.lib, "rme2_submit_with_local_forwarding", None)
        if submit_forwarding is not None:
            submit_forwarding.argtypes = [*self.lib.rme2_submit.argtypes, C.c_void_p, C.c_void_p, C.c_void_p]
            submit_forwarding.restype = C.c_int
        if self.supports_device_indices():
            self.lib.rme2_enable_device_indices.argtypes = [C.c_void_p]
            self.lib.rme2_enable_device_indices.restype = C.c_int
            self.lib.rme2_device_indices.argtypes = [
                C.c_void_p, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int)]
            self.lib.rme2_device_indices.restype = C.c_int
        if self.supports_device_weights():
            self.lib.rme2_enable_device_indices_and_weights.argtypes = [C.c_void_p]
            self.lib.rme2_enable_device_indices_and_weights.restype = C.c_int
            self.lib.rme2_device_weights.argtypes = self.lib.rme2_device_indices.argtypes
            self.lib.rme2_device_weights.restype = C.c_int
        create = self.lib.rme2_create
        weight_addresses = ()
        if extended:
            create = getattr(self.lib, "rme2_create_with_geometry", None)
            if create is None:
                raise RuntimeError("custom routing requires rebuilding librouter_metadata_exchange2")
            create.argtypes = [*self.lib.rme2_create.argtypes[:-1], C.c_int, C.c_int,
                               C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]
            create.restype = C.c_int
            buffers = (*(weights or (None, None)), expert_slots)
            if any(w is not None and (w.numel() != tokens * top_k or not w.is_contiguous()) for w in buffers):
                raise ValueError("routing buffers must contain tokens * top_k contiguous entries")
            weight_addresses = (num_experts, top_k, *(w.data_ptr() if w is not None else None for w in buffers))
        elif weights is not None:
            symbol = "rme2_create_with_score_slots" if expert_slots is not None else "rme2_create_weighted"
            create = getattr(self.lib, symbol, None)
            if create is None:
                raise RuntimeError("weighted routes require rebuilding librouter_metadata_exchange2")
            buffers = (*weights, expert_slots) if expert_slots is not None else weights
            create.argtypes = [*self.lib.rme2_create.argtypes[:-1], *([C.c_void_p] * len(buffers)), C.POINTER(C.c_void_p)]
            create.restype = C.c_int
            weight_addresses = tuple(w.data_ptr() for w in buffers)
        self.check(create(rank, device, tokens, shm_name.encode(), timeout, int(validate), core,
                          int(per_source_readback), int(metadata_barrier), nodes, node,
                          *weight_addresses, C.byref(self.handle)))
        try:
            self.check(self.lib.rme2_set_batch_payload_copy(self.handle, int(batch_payload_copy)))
            self.check(self.lib.rme2_set_d2h_after_local_staging(self.handle, int(d2h_after_local_staging)))
            self.check(self.lib.rme2_set_local_staging_after_d2h(self.handle, int(local_staging_after_d2h)))
            self.check(self.lib.rme2_set_receiver_kernel(self.handle, int(receiver_kernel)))
            self.check(self.lib.rme2_set_receiver_overlap_exchange(self.handle, int(receiver_overlap_exchange)))
        except Exception:
            self.close()
            raise

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.rme2_error().decode())

    def enable_direct_x3_x4(self):
        """Borrow the registered send payload until close; enable producer-owned writes."""
        payload, size = C.c_void_p(), C.c_uint64()
        self.check(self.lib.rme2_enable_direct_x3_x4(self.handle, C.byref(payload), C.byref(size)))
        if not payload.value or payload.value % 4 or size.value != self.tokens * 5:
            raise RuntimeError("invalid native x3/x4 output buffer")
        return payload.value

    def supports_device_indices(self):
        return (hasattr(self.lib, "rme2_enable_device_indices")
                and hasattr(self.lib, "rme2_device_indices"))

    def enable_device_indices(self):
        if not self.supports_device_indices():
            raise RuntimeError("rebuild the metadata exchange library for direct GPU indices")
        self.check(self.lib.rme2_enable_device_indices(self.handle))

    def supports_device_weights(self):
        return (self.supports_device_indices() and hasattr(self.lib, "rme2_enable_device_indices_and_weights")
                and hasattr(self.lib, "rme2_device_weights"))

    def enable_device_indices_and_weights(self):
        if not self.supports_device_weights():
            raise RuntimeError("rebuild the metadata exchange library for direct GPU weights")
        self.check(self.lib.rme2_enable_device_indices_and_weights(self.handle))

    def _device_array(self, source, lookup, typestr, name):
        address, capacity = C.c_void_p(), C.c_int()
        self.check(lookup(self.handle, source, C.byref(address), C.byref(capacity)))
        if not address.value or address.value % 4 or capacity.value != self.tokens * self.top_k:
            raise RuntimeError(f"invalid native GPU {name} buffer for source {source}")
        return DeviceIndexArray(self, address.value, capacity.value, typestr)

    def device_index_array(self, source):
        return self._device_array(source, self.lib.rme2_device_indices, "<i4", "index")

    def device_weight_array(self, source):
        return self._device_array(source, self.lib.rme2_device_weights, "<f4", "weight")

    def export(self):
        handle = C.create_string_buffer(64)
        self.check(self.lib.rme2_export(self.handle, handle))
        return handle.raw

    def rdma_init(self, device, port, gid):
        descriptor = C.create_string_buffer(4096)
        self.check(self.lib.rme2_rdma_init(self.handle, device.encode(), port, gid, descriptor, len(descriptor)))
        return descriptor.value

    def rdma_connect(self, descriptor):
        self.check(self.lib.rme2_rdma_connect(self.handle, descriptor))

    def connect(self, handles):
        if len(handles) != 8 or any(len(h) != 64 for h in handles):
            raise ValueError("expected eight CUDA IPC handles")
        data = C.create_string_buffer(b"".join(handles))
        self.check(self.lib.rme2_connect(self.handle, data))

    def unlink(self):
        self.check(self.lib.rme2_unlink(self.handle))

    def capture_metadata(self, plan, stream, launch_barrier=False):
        # Native owns graph executable; retain explicit owners of captured pointers.
        self._metadata_plan, self._metadata_stream = plan, stream
        self.check(self.lib.rme2_capture_begin(self.handle, stream.cuda_stream))
        plan.launch(stream)
        self.check(self.lib.rme2_capture_end(self.handle, int(launch_barrier)))

    def capture_staging(self, plan, stream, *, source_ready=None):
        # Separate graph: native records exchange readiness before launching it.
        # Keep the plan, tensors and optional external CUDA event alive.
        self._staging_plan, self._staging_stream = plan, stream
        self._staging_source_ready = source_ready
        self.check(self.lib.rme2_staging_capture_begin(self.handle, stream.cuda_stream))
        if source_ready is not None:
            stream.wait_event(source_ready)
        plan.launch(stream)
        self.check(self.lib.rme2_staging_capture_end(self.handle))

    def submit(self, iteration, plan, stream, *, local_forwarding=()):
        if self.route_records and (getattr(plan, "num_nodes", 2), getattr(plan, "num_experts", 128),
                                   getattr(plan, "top_k", 8)) != (self.nodes, self.num_experts, self.top_k):
            raise ValueError("metadata plan and exchange routing shapes differ")
        route_pointers = ((plan.node_offsets.data_ptr(), plan.x3.data_ptr(), plan.x4.data_ptr())
                          if self.route_records else (None,) * 3)
        submit = self.lib.rme2_submit_with_local_forwarding if local_forwarding else self.lib.rme2_submit
        self.check(submit(self.handle, iteration, plan.expert_offsets.data_ptr(),
                          plan.expert_token_indices.data_ptr(), *route_pointers, stream.cuda_stream, *local_forwarding))

    def wait_stats(self):
        """Finish staging and return a caller-owned copy of the native counters."""
        stats = Stats()
        self.check(self.lib.rme2_wait(self.handle, C.byref(stats)))
        return stats

    def wait(self):
        return self.wait_stats().as_dict()

    def snapshot(self, source):
        # Explicitly outside timing, for exact-content verification only.
        offsets, indices, count = C.POINTER(C.c_int32)(), C.POINTER(C.c_int32)(), C.c_int()
        self.check(self.lib.rme2_view(self.handle, source, C.byref(offsets),
                                     C.byref(indices), C.byref(count)))
        return list(offsets[:self.experts_per_gpu + 1]), list(indices[:count.value])

    def snapshot_x3_x4(self):
        # Remote same-index source's slice for this node; outside timing only.
        x3, x4, count = C.POINTER(C.c_int32)(), C.POINTER(C.c_uint8)(), C.c_int()
        self.check(self.lib.rme2_x3_x4_view(self.handle, C.byref(x3), C.byref(x4), C.byref(count)))
        return list(x3[:count.value]), list(x4[:count.value])

    def disconnect(self):
        self.check(self.lib.rme2_disconnect(self.handle))

    def close(self):
        if self.handle:
            self.lib.rme2_destroy(self.handle)
            self.handle = C.c_void_p()
