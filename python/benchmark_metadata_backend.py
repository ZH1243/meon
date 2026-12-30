"""Bridge the CuTe/rme2 metadata graphs into the running meon proxy."""

import ctypes as C
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property, partial
import importlib.util
import os
from pathlib import Path
import socket
import sys
import time
import uuid

from meon._resources import data_root

_ROOT = data_root()
_BENCH = _ROOT / "benchmarks" / "router_metadata_exchange2"
_I32P = C.POINTER(C.c_int32)
_U8P = C.POINTER(C.c_uint8)
# An interrupted job can leave another GPU with a live CUDA IPC mapping. Keep
# its allocation, graph operands and allocator owner alive until process exit.
_RETAINED = []


class BenchmarkSource(C.Structure):
    _fields_ = [("offsets", _I32P), ("indices", _I32P), ("count", C.c_uint64)]


class BenchmarkLocalStaging(C.Structure):
    _fields_ = [("struct_size", C.c_uint64), ("epoch", C.c_uint64), ("rows", C.c_uint64),
                ("x4", _U8P), ("staging_event", C.c_void_p)]


class BenchmarkRouting(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint64), ("num_sources", C.c_int32),
        ("sources", C.POINTER(BenchmarkSource)), ("remote_x3", _I32P),
        ("remote_x4", _U8P), ("remote_count", C.c_uint64),
        ("device_r", C.c_size_t), ("device_node_offsets", C.c_size_t),
        ("device_x3", C.c_size_t), ("device_x4", C.c_size_t),
    ]


class BenchmarkWeightedRouting(BenchmarkRouting):
    _fields_ = [("source_weights", C.POINTER(C.c_float) * 16), ("local_weights", C.POINTER(C.c_float))]


class BenchmarkScoreRouting(BenchmarkWeightedRouting):
    _fields_ = [("source_slots", _U8P * 16)]


class BenchmarkHostRoute(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint64), ("node_offset_count", C.c_uint64),
        ("packed_count", C.c_uint64), ("assignment_count", C.c_uint64),
        ("node_offsets", _I32P), ("x3", _I32P), ("x4", _U8P), ("r", _I32P),
    ]


class BenchmarkDeviceIndices(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("num_sources", C.c_uint32),
        ("capacity_per_source", C.c_uint64), ("indices", C.POINTER(C.c_size_t)),
    ]


class BenchmarkDeviceWeights(BenchmarkDeviceIndices):
    _fields_ = [("weights", C.POINTER(C.c_size_t))]


class BenchmarkConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint64), ("num_tokens", C.c_uint64),
        ("router_seed", C.c_uint64), ("completion_timeout_ms", C.c_uint64),
        ("cuda_device_id", C.c_int32), ("node_rank", C.c_int32),
        ("local_gpu_index", C.c_int32), ("num_gpus_per_node", C.c_int32),
        ("num_nodes", C.c_int32), ("rdma_port", C.c_int32), ("gid_index", C.c_int32),
        ("rdma_device_name", C.c_char * 128),
    ]


def _load_module(name, path):
    """Give the CuTe compiler a stable Python module/source for introspection."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_metadata_cute():
    return _load_module("_meon_metadata_cute", _ROOT / "metadata" / "metadata_cute.py")


def _generation_seed(base, global_rank, iteration):
    # Same uint64 Weyl sequence as IterationRouting::generate for this topology.
    return (base + 0x9E3779B97F4A7C15 * (iteration * 16 + global_rank)) & ((1 << 64) - 1)


@dataclass
class _SubmittedExchange:
    iteration: int
    started: int
    r_ready: int
    reuse_start: int
    exchange_start: int
    reuse_barrier: str
    copy_stream: object


@dataclass
class _PreparationStats:
    started: int
    r_ready: int
    reuse_start: int
    exchange_start: int
    exchanged: int
    collected: int
    installed: int
    staged: int
    split: bool
    counters: object
    batched_views: bool
    source_snapshot: bool
    borrowed_source: bool
    device_indices: bool
    weight_storage: str
    forwarding_handoff: str
    reuse_barrier: str

    @cached_property
    def report(self):
        stats = {
            "r_ready_ns": self.r_ready, "generation_elapsed_ns": self.r_ready - self.started,
            "exchange_staging_elapsed_ns": self.staged - self.exchange_start,
            "install_elapsed_ns": self.installed - self.exchanged, "metadata_before_staging": self.split,
            "view_collection_elapsed_ns": self.collected - self.exchanged,
            "route_view_mode": "batched" if self.batched_views else "per_source",
            "local_forwarding_handoff": self.forwarding_handoff,
            "r_ready_to_install_elapsed_ns": self.installed - self.r_ready,
            "retire_elapsed_ns": self.reuse_start - self.r_ready,
            "reuse_barrier_ns": self.exchange_start - self.reuse_start,
            "reuse_barrier": self.reuse_barrier,
            "release_barrier_ns": 0,  # Retain the timing field for older log readers.
            "source_route": "receiver" if self.source_snapshot else "device_readback",
            "source_route_storage": "borrowed" if self.borrowed_source else "copied",
            "a_idx_storage": "exchange_device" if self.device_indices else "host_upload",
            "route_weight_storage": self.weight_storage,
            "rme2_stats": self.counters.as_dict() if self.split else self.counters,
        }
        if self.split:
            stats["exchange_metadata_elapsed_ns"] = self.exchanged - self.exchange_start
        return stats


class BenchmarkMetadataBackend:
    """One benchmark metadata worker, IPC arena and same-index QP per meon rank."""

    # Older ABI-v1 libraries only accept this shape.
    num_experts = 128
    top_k = 8
    first_compute_supported = False
    first_compute_reserved = False
    uniform_iterations_supported = False
    uniform_iterations = False
    collect_statistics = True
    caller_inputs = False
    overlap_forward_input_copy = False
    reuse_after_agreement = False
    fixed_order = False
    fixed_order_training = False
    epoch_receivers = False
    score_slots = False
    has_score_slot_views = False

    def __init__(self, library, handle, torch, device_buffers, *, concurrent_compute=False, weighted=False):
        self.library = library
        self.handle = handle
        self.torch = torch
        self.device_buffers = device_buffers
        self.caller_inputs = getattr(device_buffers, "caller_inputs", False)
        self.weighted = weighted
        self.session = None
        self.dist = None
        self.group = None
        self.owns_group = False
        self.exposed = False
        self.connected = False
        self.closed = False
        self.failed = False
        self.aborted = False
        self.next_iteration = 0
        self.agreed_forward = None
        self.pending_submission = None
        self._pending_retirement = None
        self.source_snapshot_view = None
        self.batched_route_view = None
        self.wait_metadata = None
        self.wait_local_staging = None
        self.native_forwarding_submit = None
        self.exchange_metadata_reuse = None
        self.local_staging = BenchmarkLocalStaging(C.sizeof(BenchmarkLocalStaging))
        self.device_indices = None
        self.direct_weights = False
        self._last_stats = {}
        self.config = BenchmarkConfig(struct_size=C.sizeof(BenchmarkConfig))
        self._bind(concurrent_compute=concurrent_compute)
        self._check(library.rdma_proxy_get_benchmark_routing_config(handle, C.byref(self.config)),
                    "querying benchmark metadata configuration")
        query = getattr(library, "rdma_proxy_get_benchmark_routing_shape", None)
        if query is not None:
            query.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.POINTER(C.c_int32)]
            query.restype = C.c_int
            experts, k = C.c_int32(), C.c_int32()
            self._check(query(handle, C.byref(experts), C.byref(k)), "querying benchmark routing shape")
            self.num_experts, self.top_k = experts.value, k.value

    def _bind(self, *, concurrent_compute=False):
        install = getattr(self.library, "rdma_proxy_install_borrowed_benchmark_routing", None)
        retire = getattr(self.library, "rdma_proxy_retire_borrowed_benchmark_routing", None)
        if install is None or retire is None:
            install = self.library.rdma_proxy_install_benchmark_routing
            retire = None
        self.install_routing = install
        self.retire_routing = retire
        self.install_host_routing = None
        self.install_device_indices = None
        self.install_before_staging = self.complete_staging = None
        self.start_local_forwarding = None
        self.borrow_source_route = False
        if retire is not None:
            retire.argtypes, retire.restype = [C.c_void_p, C.c_uint64], C.c_int
            self.install_host_routing = getattr(self.library, "rdma_proxy_install_borrowed_benchmark_route_views", None)
            self.borrow_source_route = self.install_host_routing is not None
            if not self.borrow_source_route:
                self.install_host_routing = getattr(
                    self.library, "rdma_proxy_install_borrowed_benchmark_host_routing", None)
            if self.install_host_routing is not None:
                self.install_host_routing.argtypes = [
                    C.c_void_p, C.c_uint64, C.POINTER(BenchmarkRouting), C.POINTER(BenchmarkHostRoute)]
                self.install_host_routing.restype = C.c_int
            if self.borrow_source_route:
                self.install_device_indices = getattr(
                    self.library, "rdma_proxy_install_borrowed_benchmark_device_indices", None)
                if concurrent_compute:
                    self.install_device_indices = getattr(
                        self.library, "rdma_proxy_install_benchmark_device_indices_for_compute",
                        self.install_device_indices)
                if self.install_device_indices is not None:
                    self.install_device_indices.argtypes = [
                        C.c_void_p, C.c_uint64, C.POINTER(BenchmarkRouting),
                        C.POINTER(BenchmarkHostRoute), C.POINTER(BenchmarkDeviceIndices)]
                    self.install_device_indices.restype = C.c_int
                    if concurrent_compute:
                        early = getattr(self.library, "rdma_proxy_install_benchmark_before_staging", None)
                        complete = getattr(self.library, "rdma_proxy_complete_benchmark_staging", None)
                        if early is not None and complete is not None:
                            early.argtypes, early.restype = self.install_device_indices.argtypes, C.c_int
                            complete.argtypes, complete.restype = [C.c_void_p, C.c_uint64], C.c_int
                            self.install_before_staging, self.complete_staging = early, complete
                            start = getattr(self.library, "rdma_proxy_start_benchmark_local_forwarding", None)
                            if start is not None:
                                start.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(BenchmarkLocalStaging)]
                                start.restype = C.c_int
                                self.start_local_forwarding = start
        calls = (
            (self.library.rdma_proxy_get_benchmark_routing_config, [C.c_void_p, C.POINTER(BenchmarkConfig)]),
            (install, [C.c_void_p, C.c_uint64, C.POINTER(BenchmarkRouting)]),
            (self.library.rdma_proxy_get_routing_extents, [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]),
        )
        for fn, args in calls:
            fn.argtypes, fn.restype = args, C.c_int

    def _check(self, status, operation):
        if status:
            message = self.library.rdma_proxy_last_error()
            raise RuntimeError(f"{operation} failed: {message.decode(errors='replace') if message else 'unknown error'}")

    def _all(self, value):
        out = [None] * self.dist.get_world_size(group=self.group)
        self.dist.all_gather_object(out, value, group=self.group)
        return out

    def _setup_step(self, operation, work, *, gather_status=False):
        """Allow all participants to unwind when one rank rejects setup."""
        try:
            result = work()
            status = result if gather_status else None
        except Exception as exc:
            result, status = None, f"rank {self.rank}: {type(exc).__name__}: {exc}"
        statuses = self._all(status)
        # Successful capability votes may be booleans. Exceptions are sent as rank-tagged strings.
        failures = [error for error in statuses if isinstance(error, str) and error]
        if failures:
            raise RuntimeError(f"{operation} failed: " + " | ".join(failures))
        return statuses if gather_status else result

    def _barrier(self):
        self.dist.barrier(group=self.group)

    def _open_group(self, dist):
        self.dist = dist
        timeout = timedelta(milliseconds=self.config.completion_timeout_ms)
        if dist.is_initialized():
            # A caller's (possibly NCCL) default group has its own lifetime
            # and its own collective sequence. Use a dedicated CPU subgroup.
            self.group = dist.new_group(backend="gloo", timeout=timeout)
        else:
            dist.init_process_group("gloo", timeout=timeout)
            self.group = dist.group.WORLD
        self.owns_group = True
        self.rank = dist.get_rank(group=self.group)
        self.node, self.local = divmod(self.rank, 8)
        if dist.get_world_size(group=self.group) not in (8, 16):
            raise ValueError("benchmark metadata requires one or two torchrun nodes with eight ranks each")

    def agree_backward_mode(self, enabled, *, persistent=False, fixed_order=False, epoch_receivers=False):
        """Join all application ranks before native initialization chooses its transport layout."""
        self._open_group(self.torch.distributed)
        mode = enabled if isinstance(enabled, bool) and isinstance(fixed_order, bool) else None
        if mode is not None and (self.num_experts, self.top_k) != (128, 8):
            mode = (mode, self.num_experts, self.top_k)
        if persistent and mode is not None:
            # Incompatible shutdown policies must fail before native setup.
            mode = ("persistent", mode)
        if mode is not None and fixed_order:
            # Older workers reject fixed-order training. Make mixed versions
            # disagree here, before any rank can enter native initialization.
            mode = ("fixed_order_training" if enabled else "fixed_order", mode)
        if not isinstance(epoch_receivers, bool):
            mode = None
        elif mode is not None and epoch_receivers:
            mode = ("epoch_receivers", mode)
        if mode is not None and self.overlap_forward_input_copy:
            mode = ("overlap_forward_input_copy", mode)
        modes = self._all(mode)
        if None in modes:
            raise ValueError("enable_backward, fixed_order and epoch_receivers must be bools on every rank")
        if len(set(modes)) != 1:
            raise ValueError(f"all ranks must agree on enable_backward, num_experts and top_k, "
                             f"persistent, fixed_order, epoch_receivers and overlap_forward_input_copy, got {modes}")
        self.score_slots = enabled
        self.fixed_order = fixed_order
        self.fixed_order_training = fixed_order and enabled
        self.epoch_receivers = epoch_receivers

    def connect(self, peer_reuse):
        if self.group is None:
            self._open_group(self.torch.distributed)
        c = self.config
        def local_setup():
            if (c.num_nodes, c.num_gpus_per_node, c.node_rank, c.local_gpu_index, c.cuda_device_id) != (
                    self.dist.get_world_size(group=self.group) // 8, 8, self.node, self.local, self.local):
                raise ValueError("benchmark metadata requires contiguous node ranks and CUDA device ID equal to local rank")
            if (c.num_nodes > 1 and not c.rdma_device_name) or not 0 < c.num_tokens <= 10_000_000:
                raise ValueError("benchmark metadata requires 1 to 10,000,000 tokens and an explicit NIC for two nodes")
            torch = self.torch
            torch.cuda.set_device(self.local)
            if torch.cuda.device_count() < 8 or torch.cuda.get_device_capability(self.local)[0] < 9:
                raise ValueError("benchmark metadata requires eight visible Hopper or newer GPUs per node")
            if not all(torch.cuda.can_device_access_peer(self.local, gpu) for gpu in range(8) if gpu != self.local):
                raise ValueError("benchmark metadata requires peer access to every local GPU")
            source, destination = self.device_buffers.benchmark_staging_buffers()
            if source.shape != destination.shape or source.dtype != destination.dtype or source.shape[0] != c.num_tokens:
                raise ValueError("local staging buffers disagree with the routed workload")
            shape = (c.num_tokens, c.router_seed, tuple(source.shape), str(source.dtype))
            if (self.num_experts, self.top_k) != (128, 8):
                shape += (self.num_experts, self.top_k)
            if self.caller_inputs:
                shape += ("score_slots_v1" if self.score_slots else "caller_inputs",)
            return socket.gethostname(), shape + (("weighted",) if self.weighted else ())

        shapes = self._all(self._setup_step("checking benchmark topology", local_setup))
        if len({shape for _, shape in shapes}) != 1 or any(
                len({host for host, _ in shapes[n:n + 8]}) != 1 for n in range(0, len(shapes), 8)):
            raise ValueError("benchmark metadata shape, seed, dtype, weight mode or node rank grouping differs across ranks")

        names = ["/meon_rme2_" + uuid.uuid4().hex if self.rank == 0 else None]
        self.dist.broadcast_object_list(names, src=0, group=self.group)
        shm_name = f"{names[0]}_n{self.node}"
        library_path = os.environ.get("MEON_BENCHMARK_METADATA_LIBRARY",
                                      Path(self.library._name).resolve().with_name("librouter_metadata_exchange2.so"))

        def create():
            proxy_cls = _load_module("_meon_rme2_native", _BENCH / "native.py").Proxy
            weights = None
            if self.weighted:
                torch = self.torch
                device = torch.device("cuda", self.local)
                weights = (torch.empty((c.num_tokens, self.top_k), device=device, dtype=torch.float32),
                           torch.empty(c.num_tokens * self.top_k, device=device, dtype=torch.float32))
            slot_options = dict(num_experts=self.num_experts, top_k=self.top_k)
            if self.score_slots:
                slot_options["expert_slots"] = torch.empty(c.num_tokens * self.top_k, device=device, dtype=torch.uint8)
            self.session = proxy_cls(library_path, self.local, self.local, c.num_tokens, shm_name,
                                     c.completion_timeout_ms / 1000, False, -1, nodes=c.num_nodes, node=self.node,
                                     receiver_kernel=True, receiver_overlap_exchange=True,
                                     local_staging_after_d2h=True, weights=weights, **slot_options)

        self._setup_step("creating node metadata control", lambda: create() if self.local == 0 else None)
        self._setup_step("joining node metadata control", lambda: create() if self.local != 0 else None)
        direct_indices = self._enable_device_indices(peer_reuse)
        if c.num_nodes == 2:
            descriptor = self._setup_step("registering metadata arenas", lambda: self.session.rdma_init(
                os.fsdecode(c.rdma_device_name), c.rdma_port, c.gid_index))
            peers = self._all(descriptor)
            self._setup_step("connecting the same-index metadata QP",
                             lambda: self.session.rdma_connect(peers[self.rank ^ 8]))
        exported = self._setup_step("exporting metadata IPC arena", self.session.export)
        self.exposed = True
        handles = self._all(exported)
        self._setup_step("connecting local metadata IPC arenas",
                         lambda: self.session.connect(handles[self.node * 8:self.node * 8 + 8]))
        self.connected = True
        self._setup_step("retiring metadata control name", lambda: self.session.unlink() if self.local == 0 else None)
        if direct_indices:
            self._setup_step("binding exchange device indices", self._bind_device_indices)
        self._capture_and_negotiate_reuse(peer_reuse)

    def _capture_and_negotiate_reuse(self, peer_reuse):
        exchange = getattr(self.library, "rdma_proxy_exchange_benchmark_metadata_reuse", None)
        query = getattr(self.library, "rdma_proxy_benchmark_metadata_reuse_available", None)

        def capture():
            self._capture()
            if peer_reuse and not self.reuse_after_agreement and query is not None and exchange is not None:
                query.argtypes, query.restype = [C.c_void_p, C.POINTER(C.c_int32)], C.c_int
                available = C.c_int32()
                self._check(query(self.handle, C.byref(available)), "querying metadata reuse channel")
                if available.value:
                    return 0
            return None

        # Use the existing graph-capture status collective. Legacy workers send
        # None and accept either None or 0 as success. No extra collective may
        # be inserted here when some ranks are running the older worker.
        statuses = self._setup_step("capturing CuTe metadata and meon local staging graphs", capture,
                                    gather_status=True)
        if all(status == 0 for status in statuses):
            exchange.argtypes, exchange.restype = [C.c_void_p, C.c_uint64], C.c_int
            self.exchange_metadata_reuse = exchange

    def _enable_device_indices(self, peer_reuse=True):
        # Peers must agree on their RDMA destinations before registering the arenas.
        capable = (self.install_device_indices is not None and self.session.supports_device_indices()
                   and hasattr(self.session.lib, "rme2_enable_source_snapshot")
                   and hasattr(self.session.lib, "rme2_source_snapshot_view"))
        # Old workers send a bool, equivalent to level 0 (host lists) or 1
        # (direct indices). All workers use the same single setup collective.
        level = int(capable)
        if capable and self.weighted and self.session.supports_device_weights():
            size = getattr(self.library, "rdma_proxy_benchmark_device_weights_descriptor_size", None)
            if size is not None:
                size.argtypes, size.restype = [], C.c_uint32
                if size() == C.sizeof(BenchmarkDeviceWeights):
                    level = 2
        # Level 3 reserves the first route but still uses Gloo for its metadata.
        # Level 4 and above support the extra setup vote and a marker at zero.
        first = getattr(self.session.lib, "rme2_supports_initial_local_forwarding", None)
        if (level == (2 if self.weighted else 1) and self.install_before_staging is not None
                and getattr(self.library, "rdma_proxy_reserve_benchmark_compute", None) is not None
                and first is not None):
            first.argtypes, first.restype = [], C.c_int
            if first():
                level = 3
                if getattr(self.library, "rdma_proxy_exchange_benchmark_metadata_ready", None) is not None:
                    level = 4
        # Graph capture fixes the launch barrier. Negotiate its removal in the
        # existing pre-capture vote so a legacy rank keeps both gates everywhere.
        if (level == 4 and self.caller_inputs and peer_reuse
                and getattr(self.library, "rdma_proxy_check_benchmark_metadata_ready", None) is not None):
            level = 5
        # Training snapshots the saved route before forward_done. Forward-only
        # sessions retire and enter iteration_done in one native call.
        if level == 5 and self.fixed_order:
            symbol = ("rdma_proxy_retire_training_forward_routing" if self.fixed_order_training
                      else "rdma_proxy_complete_iteration_with_retirement")
            self._retire_fixed_order = getattr(self.library, symbol, None)
            if self._retire_fixed_order is not None:
                level = 6
        shared_level = min(self._all(level))
        if self.fixed_order:
            if shared_level < 6:
                raise RuntimeError("fixed_order requires --benchmark-peer-reuse and a rebuilt native "
                                   "library with retirement before completion on every rank")
            self._retire_fixed_order.argtypes = [C.c_void_p, C.c_uint64]
            self._retire_fixed_order.restype = C.c_int
        if not shared_level:
            return False
        self.first_compute_supported = shared_level >= 3
        self.uniform_iterations_supported = shared_level >= 4
        self.reuse_after_agreement = shared_level >= 5
        if self.reuse_after_agreement:
            check_ready = self.library.rdma_proxy_check_benchmark_metadata_ready
            check_ready.argtypes, check_ready.restype = [C.c_void_p, C.c_uint64], C.c_int
            self._check_metadata_ready = check_ready
        self.direct_weights = self.weighted and shared_level >= 2
        enable = self.session.enable_device_indices_and_weights if self.direct_weights else self.session.enable_device_indices
        self._setup_step("enabling exchange device indices", enable)
        return True

    def _bind_device_indices(self):
        gpus = self.config.num_gpus_per_node
        sources = self.config.num_nodes * gpus
        arrays = [self.session.device_index_array(source) for source in range(sources)]
        capacity = self.config.num_tokens * self.top_k
        addresses = (C.c_size_t * sources)(*(array.address for array in arrays))
        if self.direct_weights:
            weights = [self.session.device_weight_array(source) for source in range(sources)]
            self.device_buffers.bind_benchmark_index_arrays(arrays, gpus, capacity, weights)
            weight_addresses = (C.c_size_t * sources)(*(array.address for array in weights))
            self.device_indices = BenchmarkDeviceWeights(C.sizeof(BenchmarkDeviceWeights), sources, capacity,
                                                        addresses, weight_addresses)
        else:
            self.device_buffers.bind_benchmark_index_arrays(arrays, gpus, capacity)
            self.device_indices = BenchmarkDeviceIndices(C.sizeof(BenchmarkDeviceIndices), sources, capacity, addresses)

    def _enable_source_snapshot(self):
        if self.install_host_routing is None:
            return
        enable = getattr(self.session.lib, "rme2_enable_source_snapshot", None)
        view = getattr(self.session.lib, "rme2_source_snapshot_view", None)
        if enable is None or view is None:
            return  # Older exchange libraries leave the outgoing route on the device.
        enable.argtypes, enable.restype = [C.c_void_p, C.c_void_p], C.c_int
        view.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(_I32P), C.POINTER(_I32P),
                         C.POINTER(_U8P), C.POINTER(_I32P)]
        view.restype = C.c_int
        # self.r is updated in place and stays alive through benchmark shutdown.
        self.session.check(enable(self.session.handle, self.r.data_ptr()))
        self.source_snapshot_view = view
        batch = getattr(self.session.lib, "rme2_benchmark_route_views", None)
        record_type = BenchmarkWeightedRouting if self.weighted else BenchmarkRouting
        if self.score_slots:
            score_batch = getattr(self.session.lib, "rme2_benchmark_score_route_views", None)
            if score_batch is not None and hasattr(
                    self.library, "rdma_proxy_reserve_threaded_cpu_scatter_with_score_codes"):
                batch, record_type = score_batch, BenchmarkScoreRouting
                self.has_score_slot_views = True
        if batch is not None:
            batch.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(BenchmarkSource), C.c_int,
                              C.POINTER(BenchmarkRouting), C.POINTER(BenchmarkHostRoute)]
            batch.restype = C.c_int
            # Each install consumes the descriptors synchronously. The pointed-to
            # records remain owned by the exchange through retirement.
            self.route_view_buffers = ((BenchmarkSource * (self.config.num_nodes * 8))(),
                                       record_type(struct_size=C.sizeof(record_type)),
                                       BenchmarkHostRoute(struct_size=C.sizeof(BenchmarkHostRoute)))
            self.batched_route_view = batch
            self.wait_metadata = getattr(self.session.lib, "rme2_wait_metadata", None)
            if self.wait_metadata is not None:
                self.wait_metadata.argtypes, self.wait_metadata.restype = [C.c_void_p, C.c_uint64], C.c_int
            if self.start_local_forwarding is not None:
                self.wait_local_staging = getattr(self.session.lib, "rme2_wait_metadata_local_staging", None)
                if self.wait_local_staging is not None:
                    self.wait_local_staging.argtypes = [C.c_void_p, C.c_uint64, C.POINTER(BenchmarkLocalStaging)]
                    self.wait_local_staging.restype = C.c_int

    @property
    def supports_metadata_before_staging(self):
        return (self.device_indices is not None and self.wait_metadata is not None
                and self.install_before_staging is not None)

    def enable_native_forwarding(self):
        """Bind the payload entry points once for refreshed split submissions."""
        if self.start_local_forwarding is None or not self.supports_metadata_before_staging:
            return
        lib = self.session.lib
        if not hasattr(lib, "rme2_submit_with_local_forwarding") or not hasattr(lib, "rme2_abort"):
            return
        # Both entries are C library symbols. The exchange thread never enters Python.
        target = (self.handle, self.start_local_forwarding, self.library.rdma_proxy_last_error)
        self.native_forwarding_submit = partial(self.session.submit, local_forwarding=target)

    def reserve_first_compute(self, enabled):
        """Agree on one startup protocol before any rank generates its first live route."""
        if not self.first_compute_supported or not all(self._all(enabled and self.supports_metadata_before_staging)):
            return False
        reserve = self.library.rdma_proxy_reserve_benchmark_compute
        reserve.argtypes, reserve.restype = [C.c_void_p, C.POINTER(C.c_int32)], C.c_int

        def reserve_local():
            reserved = C.c_int32()
            self._check(reserve(self.handle, C.byref(reserved)), "reserving benchmark compute buffers")
            # Zero votes for the first-route protocol and None selects eager setup on all ranks.
            return 0 if reserved.value else None

        votes = self._setup_step("reserving first iteration", reserve_local, gather_status=True)
        self.first_compute_reserved = all(vote == 0 for vote in votes)
        return self.first_compute_reserved

    def begin_prepared_iterations(self, finish_setup):
        """Join startup on every rank before the first measured generation."""
        if not (self.first_compute_reserved and self.uniform_iterations_supported):
            return False
        self._setup_step("finishing prepared iteration setup", finish_setup)
        if self.exchange_metadata_reuse is not None:
            ready = self.library.rdma_proxy_exchange_benchmark_metadata_ready
            ready.argtypes, ready.restype = [C.c_void_p, C.c_uint64], C.c_int
            self.exchange_metadata_reuse = ready
        self.uniform_iterations = True
        return True

    def retire_completed(self, iteration):
        """Release this iteration's exchange storage after its final consumer has joined."""
        if self.closed or self.failed or self._pending_retirement != iteration:
            raise RuntimeError("benchmark retirement requires this iteration's live route")
        try:
            if self.fixed_order:
                self._check(self._retire_fixed_order(self.handle, iteration), "retiring fixed-order benchmark routing")
            else:
                self._check(self.retire_routing(self.handle, iteration), "retiring the completed benchmark routing")
            self._pending_retirement = None
        except BaseException:
            self.failed = True
            raise

    def enable_handoff_trace(self):
        """Enable publication and metadata-wait marks before the first submission."""
        if not self.supports_metadata_before_staging:
            return
        enable = getattr(self.session.lib, "rme2_enable_metadata_handoff_trace", None)
        if enable is not None:
            enable.argtypes, enable.restype = [C.c_void_p], C.c_int
            self.session.check(enable(self.session.handle))

    def _capture(self):
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        torch = self.torch
        module = load_metadata_cute()
        device = torch.device("cuda", self.local)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            self.r = torch.arange(self.top_k, device=device, dtype=torch.int32).expand(
                self.config.num_tokens, self.top_k).clone()
            remote = self.config.num_nodes == 2
            self.plan = module.MetadataPlan(self.r, self.local, num_experts=self.num_experts,
                                            num_nodes=self.config.num_nodes,
                                            rdma_x3_x4_payload=self.session.enable_direct_x3_x4() if remote else 0,
                                            remote_output_node=1 - self.node if remote else -1, weights=self.session.weights,
                                            expert_slots=self.session.expert_slots)
            self._enable_source_snapshot()
            if self.weighted and self.batched_route_view is None:
                raise RuntimeError("weighted benchmark routing requires the batched host route handoff")
            self.staging = module.LocalStagingPlan(self.plan, *self.device_buffers.benchmark_staging_buffers(),
                                                  node_rank=self.node)
            if self.caller_inputs:
                if self.weighted:
                    self.session.weights[0].fill_(1 / self.top_k)
            else:
                self.r_argument = from_dlpack(self.r)
                self.cu_stream = cuda.CUstream(self.stream.cuda_stream)
                self.seed_type = cutlass.Uint64
                self.generator_weights = (from_dlpack(self.session.weights[0]),) if self.weighted else ()
                generator = module.RouteGenerator(self.node, self.local, self.num_experts, self.top_k)
                self.generator = cute.compile(generator, self.r_argument,
                                              self.seed_type(self.config.router_seed), self.cu_stream, *self.generator_weights)
                self._generate(0)
            self.plan.launch(self.stream)
            self.staging.launch(self.stream)
            if self.overlap_forward_input_copy:
                # Materialize the event outside capture. An external wait is a
                # graph node, so each replay waits on that forward's recording.
                try:
                    self.send_ready = torch.cuda.Event(external=True)
                except TypeError as exc:
                    raise RuntimeError("--overlap-forward-input-copy requires PyTorch support for "
                                       "torch.cuda.Event(external=True)") from exc
                self.send_ready.record(self.stream)
            self.stream.synchronize()
            self.session.capture_metadata(self.plan, self.stream, launch_barrier=not self.reuse_after_agreement)
            if self.overlap_forward_input_copy:
                self.session.capture_staging(self.staging, self.stream, source_ready=self.send_ready)
            else:
                self.session.capture_staging(self.staging, self.stream)

    def _generate(self, iteration):
        seed = _generation_seed(self.config.router_seed, self.rank, iteration)
        self.generator(self.r_argument, self.seed_type(seed), self.cu_stream, *self.generator_weights)

    def _collect_route_views(self, iteration):
        session = self.session
        # Exchange sequences start at one and payload iterations start at zero.
        sequence = iteration + 1
        if self.batched_route_view is not None:
            sources, record, host = self.route_view_buffers
            session.check(self.batched_route_view(session.handle, sequence, sources, len(sources),
                                                  C.byref(record), C.byref(host)))
            return record, host

        sources = (BenchmarkSource * (self.config.num_nodes * 8))()
        for rank in range(len(sources)):
            offsets, indices, count = _I32P(), _I32P(), C.c_int()
            session.check(session.lib.rme2_view(session.handle, rank, C.byref(offsets), C.byref(indices), C.byref(count)))
            if not offsets or count.value < 0 or (count.value and not indices):
                raise RuntimeError(f"invalid borrowed benchmark record for source {rank}")
            sources[rank] = BenchmarkSource(offsets, indices, count.value)
        x3, x4, count = _I32P(), _U8P(), C.c_int()
        if self.config.num_nodes == 2:
            session.check(session.lib.rme2_x3_x4_view(session.handle, C.byref(x3), C.byref(x4), C.byref(count)))
        if count.value < 0 or (count.value and (not x3 or not x4)):
            raise RuntimeError("invalid borrowed remote x3/x4 record")
        record = BenchmarkRouting(C.sizeof(BenchmarkRouting), len(sources), sources, x3, x4, count.value)
        if self.source_snapshot_view is not None:
            offsets, source_x3, source_x4, r = _I32P(), _I32P(), _U8P(), _I32P()
            session.check(self.source_snapshot_view(session.handle, sequence, C.byref(offsets),
                                                    C.byref(source_x3), C.byref(source_x4), C.byref(r)))
            if not offsets:
                raise RuntimeError("benchmark source snapshot is missing its node offsets")
            nodes = self.config.num_nodes
            host = BenchmarkHostRoute(C.sizeof(BenchmarkHostRoute), nodes + 1, offsets[nodes],
                                      self.top_k * self.config.num_tokens, offsets, source_x3, source_x4, r)
            return record, host
        record.device_r, record.device_node_offsets = self.r.data_ptr(), self.plan.node_offsets.data_ptr()
        record.device_x3, record.device_x4 = self.plan.x3.data_ptr(), self.plan.x4.data_ptr()
        return record, None

    def _install(self, iteration, record, host):
        if host is None:
            status = self.install_routing(self.handle, iteration, C.byref(record))
        elif self.device_indices is not None:
            status = self.install_device_indices(self.handle, iteration, C.byref(record), C.byref(host),
                                                 C.byref(self.device_indices))
        else:
            status = self.install_host_routing(self.handle, iteration, C.byref(record), C.byref(host))
        self._check(status, "installing benchmark routing in the payload proxy")

    @property
    def last_stats(self):
        """Materialize a successful split exchange's owned counters once, when the caller reads them."""
        snapshot = self._last_stats
        return snapshot.report if isinstance(snapshot, _PreparationStats) else snapshot

    def _check_next_iteration(self, iteration, *, joining=False):
        if self.closed or self.failed or iteration != self.next_iteration:
            raise RuntimeError("benchmark metadata requires an active session and consecutive iterations")
        if self.pending_submission is not None and not joining:
            raise RuntimeError("benchmark metadata already submitted for this forward")
        if (self.uniform_iterations or self.caller_inputs) and self._pending_retirement is not None:
            raise RuntimeError("retire the completed benchmark route before generating its successor")

    def check_forward_ready(self, iteration):
        """Check local readers before the caller can stage a new forward."""
        self._check_next_iteration(iteration)
        self._check(self._check_metadata_ready(self.handle, iteration), "checking metadata reuse before call agreement")

    def submit_admitted_forward(self, iteration):
        """Start a prepared split exchange while the caller still owns the forward."""
        if not (self.caller_inputs and self.uniform_iterations and self.reuse_after_agreement
                and not self.overlap_forward_input_copy):
            raise RuntimeError("early submission requires a prepared forward with fully staged inputs")
        self._submit_exchange(iteration, split=True)

    def _submit_exchange(self, iteration, *, split, compute_extents=True, trace_route_views=False, caller_input=None):
        self._check_next_iteration(iteration)
        if self.overlap_forward_input_copy != (caller_input is not None):
            raise RuntimeError("forward input copy mode and caller input disagree")
        if self.reuse_after_agreement:
            if self.agreed_forward != iteration:
                if self.fixed_order:
                    raise RuntimeError("metadata submission requires a staged fixed-order forward")
                raise RuntimeError("metadata submission requires call agreement for this forward")
            self.agreed_forward = None
        if split and not ((iteration or self.first_compute_reserved) and compute_extents and self.supports_metadata_before_staging):
            raise RuntimeError("early metadata requires a refreshed or pre-reserved direct route and compute extents")
        native_submit = self.native_forwarding_submit if split else None
        copy_stream = None
        try:
            started = time.perf_counter_ns() if self.collect_statistics else 0
            if not self.caller_inputs:
                self._generate(iteration)
            self.stream.synchronize()
            r_ready = time.perf_counter_ns() if self.collect_statistics else 0
            # Drain readers of both the peer records and our outgoing snapshot
            # before this rank or its peers can overwrite either for the next epoch.
            reuse_start = r_ready
            if not self.uniform_iterations and not self.caller_inputs and iteration and self.retire_routing is not None:
                self._check(self.retire_routing(self.handle, iteration - 1),
                            "retiring the previous benchmark routing")
                reuse_start = time.perf_counter_ns() if self.collect_statistics else 0
            if self.reuse_after_agreement:
                # In fixed order the startup collective covers route zero.
                # Every later exchange follows the prior forward's retirement,
                # even when one or more backwards intervened.
                reuse_barrier = "call_agreement"
                if self.fixed_order:
                    completion = "forward_done" if self.fixed_order_training else "iteration_done"
                    reuse_barrier = completion if iteration else "setup"
                exchange_start = reuse_start
            else:
                if (self.uniform_iterations or iteration > 0) and self.exchange_metadata_reuse is not None:
                    reuse_barrier = "peer_tcp"
                    self._check(self.exchange_metadata_reuse(self.handle, iteration), "exchanging metadata reuse marker")
                else:
                    reuse_barrier = "gloo"
                    self._barrier()
                exchange_start = time.perf_counter_ns() if self.collect_statistics else 0
            if caller_input is not None:
                # The caller stream has already produced X, IDs and scores.
                # Record before submit can launch the staging graph on another
                # thread. Only the gather waits for X, never the metadata graph.
                copy_stream = self.torch.cuda.current_stream(self.local)
                with (self.torch.cuda.nvtx.range("meon/forward/copy_registered_input")
                      if trace_route_views else nullcontext()):
                    self.staging.source.copy_(caller_input)
                    self.send_ready.record(copy_stream)
            # Arm cleanup before the native call can borrow the payload handle,
            # including an interrupt immediately after it accepts this epoch.
            self.pending_submission = _SubmittedExchange(
                iteration, started, r_ready, reuse_start, exchange_start, reuse_barrier, copy_stream)
            (native_submit or self.session.submit)(iteration + 1, self.plan, self.stream)
        except BaseException:
            self._fail_exchange(copy_stream, native_submit)
            raise

    def prepare(self, iteration, *, compute_extents=True, trace_route_views=False, on_exchange_submitted=None,
                split_staging_wait=False, on_metadata_installed=None, caller_input=None):
        """Join an admitted exchange or submit inline, then install this iteration's route."""
        split = split_staging_wait or on_metadata_installed is not None
        submission = self.pending_submission
        if submission is not None:
            self._check_next_iteration(iteration, joining=True)
            if submission.iteration != iteration or not split or not compute_extents or caller_input is not None:
                raise RuntimeError("pending forward metadata requires its matching split preparation")
        native_submit = self.native_forwarding_submit if split else None
        caller_forwarding = split and native_submit is None and self.wait_local_staging is not None
        try:
            if submission is None:
                self._submit_exchange(iteration, split=split, compute_extents=compute_extents,
                                      trace_route_views=trace_route_views, caller_input=caller_input)
                submission = self.pending_submission
            if on_exchange_submitted is not None:
                on_exchange_submitted()
            if caller_forwarding:
                self.session.check(self.wait_local_staging(self.session.handle, iteration + 1, C.byref(self.local_staging)))
            elif split:
                self.session.check(self.wait_metadata(self.session.handle, iteration + 1))
            else:
                counters = self.session.wait() if self.collect_statistics else self.session.wait_stats()
            exchanged = time.perf_counter_ns() if self.collect_statistics else 0
            if split and trace_route_views:
                self.torch.cuda.nvtx.mark("meon/metadata/ready")
            if caller_forwarding:
                self._check(self.start_local_forwarding(self.handle, iteration, C.byref(self.local_staging)),
                            "starting benchmark local NVLink forwarding")
            if trace_route_views:
                with self.torch.cuda.nvtx.range("meon/metadata/collect_route_views"):
                    record, host = self._collect_route_views(iteration)
            else:
                record, host = self._collect_route_views(iteration)
            collected = time.perf_counter_ns() if self.collect_statistics else 0
            if submission.copy_stream is not None:
                # A split install can launch the NIC before the gather ends.
                # The graph's device wait does not protect this host consumer.
                with (self.torch.cuda.nvtx.range("meon/forward/wait_registered_input")
                      if trace_route_views else nullcontext()):
                    self.send_ready.synchronize()
                submission.copy_stream = None
            if split:
                trace_range = self.torch.cuda.nvtx.range if trace_route_views else nullcontext
                with trace_range("meon/metadata/install_before_staging"):
                    status = self.install_before_staging(self.handle, iteration, C.byref(record), C.byref(host),
                                                         C.byref(self.device_indices))
                    self._check(status, "installing early benchmark metadata")
            else:
                self._install(iteration, record, host)
            installed = time.perf_counter_ns() if self.collect_statistics else 0
            # Binding needs only the installed route and its live dimensions.
            extents = None
            if compute_extents:
                indices, rows = C.c_uint64(), C.c_uint64()
                self._check(self.library.rdma_proxy_get_routing_extents(
                    self.handle, C.byref(indices), C.byref(rows)), "querying benchmark routing extents")
                extents = (indices.value, rows.value)
            staged, released = exchanged, installed
            if split:
                if on_metadata_installed is not None:
                    on_metadata_installed(extents)
                # Release publication as soon as the gather completes, independently
                # of where the views bind.
                with trace_range("meon/metadata/wait_staging"):
                    counters = self.session.wait_stats()
                staged = time.perf_counter_ns() if self.collect_statistics else 0
                with trace_range("meon/metadata/release_staged_input"):
                    self._check(self.complete_staging(self.handle, iteration), "releasing staged benchmark input")
                released = time.perf_counter_ns() if self.collect_statistics else 0
            if self.collect_statistics:
                # The split wait returns a caller-owned ctypes copy. Keep that copy and
                # scalar timing/mode values independently of the route's lifetime.
                has_source_snapshot = self.source_snapshot_view is not None
                weight_storage = "unweighted"
                if self.weighted:
                    weight_storage = "exchange_device" if self.direct_weights else "host_upload"
                forwarding_handoff = "none"
                if native_submit is not None:
                    forwarding_handoff = "exchange_worker"
                elif caller_forwarding:
                    forwarding_handoff = "caller"
                snapshot = _PreparationStats(
                    submission.started, submission.r_ready, submission.reuse_start, submission.exchange_start,
                    exchanged, collected, installed, staged,
                    split, counters, batched_views=self.batched_route_view is not None,
                    source_snapshot=has_source_snapshot, borrowed_source=has_source_snapshot and self.borrow_source_route,
                    device_indices=self.device_indices is not None, weight_storage=weight_storage,
                    forwarding_handoff=forwarding_handoff, reuse_barrier=submission.reuse_barrier)
                self._last_stats = snapshot if split else snapshot.report
            if self.uniform_iterations or self.caller_inputs:
                self._pending_retirement = iteration
            self.next_iteration += 1
            self.pending_submission = None
            return extents, released - submission.started
        except BaseException:
            # A partial submission already ran its own cleanup. Once accepted,
            # keep the producer protected even across the return from submit.
            if self.pending_submission is not None and not self.failed:
                self._fail_exchange(self.pending_submission.copy_stream, native_submit)
            raise

    def _fail_exchange(self, copy_stream, native_submit):
        self.failed = True
        try:
            if copy_stream is not None:
                # A failed event record can leave send_ready on the previous generation.
                copy_stream.synchronize()
        finally:
            if native_submit is not None:
                # Join the exchange worker before teardown can destroy its borrowed payload handle.
                self._abort_and_retain()

    def close(self, clean=True):
        """A clean close requires confirmed shutdown of the payload and its readers of pinned routing data."""
        if self.closed:
            return
        self.closed = True
        if self.pending_submission is not None:
            self.failed = True
        if self.exposed and (not clean or self.failed or not self.connected):
            self._abort_and_retain()
            return
        try:
            if clean and not self.failed and self.connected:
                self._barrier()
                self.session.disconnect()
                self._barrier()  # Every IPC import is closed before any owner frees its arena.
                self.exposed = False
            if self.session is not None:
                self.session.close()
            if self.owns_group:
                self.dist.destroy_process_group(self.group)
                self.owns_group = False
        except BaseException:
            if self.exposed:
                self._abort_and_retain()
            raise

    def _abort_and_retain(self):
        if self.aborted:
            return
        if self not in _RETAINED:
            _RETAINED.append(self)
        # ABI 15 libraries built before rme2_abort still bound waits using the
        # configured timeout. Neither path frees memory used by unconfirmed peers.
        if self.session is not None:
            abort = getattr(self.session.lib, "rme2_abort", None)
            if abort is not None:
                abort.argtypes = [C.c_void_p]
                abort.restype = C.c_int
                self.session.check(abort(self.session.handle))
                self.aborted = True
