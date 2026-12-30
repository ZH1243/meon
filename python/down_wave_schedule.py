"""Bind the per-proxy CPU wave builder to a reusable CUDA int32 allocation."""

import ctypes as C
from dataclasses import replace
import inspect
import math
from typing import NamedTuple


class DxWave(NamedTuple):
    gather_work_table: object
    wave_ready_prefix: object
    wave_work_ids: int


class DownWavePair(NamedTuple):
    forward: tuple
    dx: DxWave


def input_gradient_inputs(down):
    """Select dX descriptors before binding a launch or snapshotting a saved route."""
    wave = getattr(down, "dx_wave", None)
    return down.inputs if wave is None else replace(down.inputs, **wave._asdict())


def _aligned_words(words):
    return (words + 3) // 4 * 4


class DownWaveGeometry(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "struct_size", "cluster_rows", "num_groups", "group_size", "max_wave_work_ids")]

    @classmethod
    def for_options(cls, up, options, *, forward=False):
        from quack.cute_dsl_utils import get_device_capacity, get_max_active_clusters
        from quack.gemm_config import cta_tile_shape_m

        device = up.output.device
        cluster_m = options.down_cluster_m
        cluster_rows = cta_tile_shape_m(options.down_tile_m, cluster_m, up.device_capacity) * cluster_m
        clusters_n = math.ceil(up.x_buffers[0].shape[1] / options.down_tile_n)
        group_size = min(options.down_max_swizzle_size, clusters_n)
        if clusters_n % group_size:
            raise ValueError("down wave schedule requires whole column groups")
        # Saved slots and dX always use the base budget.
        sm_count = getattr(options, "forward_down_sm_count", None) if forward else None
        max_ids = get_max_active_clusters(cluster_m, device_capacity=get_device_capacity(device),
                                          device_id=up.cuda_device_id, sm_count=sm_count or options.down_sm_count)
        return cls(C.sizeof(cls), cluster_rows, clusters_n // group_size, group_size, max_ids)

    @classmethod
    def for_dx_if_distinct(cls, up, options):
        override = getattr(options, "forward_down_sm_count", None)
        if getattr(options, "benchmark_backward", False) and override is not None and override != options.down_sm_count:
            return cls.for_options(up, options)
        return None

    def build_dx_wave(self, torch, counts, inputs):
        """Warmup, eager routes and libraries predating paired native publication."""
        work_ids = min(self.max_wave_work_ids, len(inputs.gather_work_table) * self.group_size)
        if work_ids == inputs.wave_work_ids:
            return None
        from run.wave_ready import build_expert_wave_schedule

        table, prefix = build_expert_wave_schedule(
            counts, cluster_rows=self.cluster_rows, num_groups=self.num_groups,
            group_size=self.group_size, wave_work_ids=work_ids)
        device = inputs.gather_work_table.device
        return DxWave(table.to(device), torch.tensor(prefix, dtype=torch.int32, device=device), work_ids)

    def saved_extents(self, rows, experts):
        # As in down_wave_capacity, the first row of each active expert needs
        # an M block. Every additional block costs cluster_rows assignments.
        active = min(rows, experts)
        table_rows = (active + (rows - active) // self.cluster_rows) * self.num_groups
        prefixes = math.ceil(table_rows * self.group_size / self.max_wave_work_ids)
        return table_rows, prefixes


class DownWaveSchedule:
    @classmethod
    def reserve_if_supported(cls, torch, library, handle, up, options, check):
        """Use the eager/deferred QuACK path with older ABI-v1 libraries or checkouts."""
        if not (options.cpu_scatter_preparation and options.cpu_scatter_publication == "threaded"
                and options.down_gather_table_publish_ready):
            return None
        try:
            capacity = library.rdma_proxy_get_down_wave_capacity
            configure = library.rdma_proxy_configure_down_wave_schedule
            start = library.rdma_proxy_start_down_wave_schedule
            wait = library.rdma_proxy_wait_down_wave_schedule
        except AttributeError:
            return None
        from run import hopper_pregather_gemm as pregather

        parameters = inspect.signature(pregather.prepare_grouped_inputs).parameters
        if not {"scatter_row_addresses", "external_wave_schedule"} <= parameters.keys():
            return None

        device = up.output.device
        geometry = DownWaveGeometry.for_options(up, options, forward=True)
        dx = DownWaveGeometry.for_dx_if_distinct(up, options)
        geo_ptr, count_ptr = C.POINTER(DownWaveGeometry), C.POINTER(C.c_uint64)
        capacity.argtypes = [C.c_void_p, geo_ptr, count_ptr]
        extra = ()
        if dx is not None:
            paired = getattr(library, "rdma_proxy_configure_down_wave_schedule_with_dx", None)
            if paired is None or dx.max_wave_work_ids == geometry.max_wave_work_ids:
                dx = None
            else:
                configure = paired
                extra = (dx.max_wave_work_ids,)
        configure.argtypes = [C.c_void_p, geo_ptr, *([C.c_uint64] if extra else []), C.c_size_t, C.c_uint64]
        start.argtypes = [C.c_void_p, C.c_uint64, count_ptr, C.c_uint64, count_ptr, count_ptr]
        wait.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t, C.c_uint64]
        for fn in (capacity, configure, start, wait):
            fn.restype = C.c_int

        def capacity_words(config):
            words = C.c_uint64()
            check(capacity(handle, C.byref(config), C.byref(words)), "querying down-wave capacity")
            return words.value

        words = capacity_words(geometry)
        if dx is not None:
            words = _aligned_words(words) + capacity_words(dx)
        slab = torch.empty(words, dtype=torch.int32, device=device)
        check(configure(handle, C.byref(geometry), *extra, slab.data_ptr(), words), "reserving down-wave storage")
        print(f"Native down-wave schedule reserved: device_bytes={words * 4} paired_dx={dx is not None} "
              f"cluster_rows={geometry.cluster_rows} column_groups={geometry.num_groups}", flush=True)
        return cls(slab, handle, start, wait, check, math.ceil(options.return_token_timeout * 1000), dx)

    def __init__(self, slab, handle, start, wait, check, timeout_ms, dx=None):
        self.slab = slab  # Native writes here. Keep the owner live until after proxy shutdown.
        self.handle = handle
        self._start = start
        self._wait = wait
        self.check = check
        self.timeout_ms = timeout_ms
        self.dx = dx

    def start(self, iteration, counts):
        """Start CPU construction and return shape-only views into this iteration's upload."""
        host_counts = (C.c_uint64 * len(counts))(*counts)
        rows, prefixes = C.c_uint64(), C.c_uint64()
        self.check(self._start(self.handle, iteration, host_counts, len(counts),
                               C.byref(rows), C.byref(prefixes)), f"starting down-wave schedule for {iteration}")
        table_words = rows.value * 4
        table = self.slab.narrow(0, 0, table_words).view(rows.value, 4)
        prefix = self.slab.narrow(0, table_words, prefixes.value)
        if self.dx is not None and rows.value:
            offset = _aligned_words(table_words + prefixes.value)
            work = rows.value * self.dx.group_size
            dx_table = self.slab.narrow(0, offset, table_words).view(rows.value, 4)
            dx_prefix = self.slab.narrow(0, offset + table_words, math.ceil(work / self.dx.max_wave_work_ids))
            return DownWavePair((table, prefix), DxWave(dx_table, dx_prefix, min(work, self.dx.max_wave_work_ids)))
        return table, prefix

    def wait(self, iteration, stream):
        self.check(self._wait(self.handle, iteration, int(stream.cuda_stream), self.timeout_ms),
                   f"waiting for down-wave schedule for {iteration}")
