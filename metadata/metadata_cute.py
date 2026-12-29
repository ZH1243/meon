"""Seven-kernel CuTe DSL routing metadata implementation for one or two nodes.

Contract: contiguous CUDA int32 R[T, K], distinct expert IDs per row in [0,E).
Topology: eight GPUs/node, E/world_size experts/GPU. All outputs match the
CUDA C++ node-mask API, including stable ordering and the direct-input exception.
This implementation uses bitmap ranks instead of CUB radix sorts. No QuACK
checkout is needed. Compile/allocate once; launch repeatedly on the chosen stream.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack


@cute.jit
def _splitmix64(value: cutlass.Uint64):
    value += cutlass.Uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> 30)) * cutlass.Uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> 27)) * cutlass.Uint64(0x94D049BB133111EB)
    return value ^ (value >> 31)


class RouteGenerator:
    """GPU input generator; seed is a runtime scalar, not a JIT specialization.

    Matches generate_r_kernel. For power-of-two expert counts, rounding an
    even stride up to the next odd number replaces the GCD loop.
    """

    def __init__(self, node_rank=0, local_gpu_id=0, num_experts=128, top_k=8):
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight_salt = (node_rank << 32) ^ local_gpu_id ^ 0xD1B54A32D192ED03

    @cute.jit
    def __call__(self, r: cute.Tensor, seed: cutlass.Uint64, stream: cuda.CUstream,
                 weights: Optional[cute.Tensor] = None):
        self.generate_routes(r, seed, weights).launch(
            grid=(cute.ceil_div(r.shape[0], 256), 1, 1),
            block=(256, 1, 1), stream=stream)

    @cute.kernel
    def generate_routes(self, r: cute.Tensor, seed: cutlass.Uint64, weights: Optional[cute.Tensor]):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        token = block * 256 + thread
        if token < r.shape[0]:
            first = _splitmix64(seed ^ cutlass.Uint64(token))
            second = _splitmix64(first)
            start = cutlass.Int32(first % cutlass.Uint64(self.num_experts))
            stride = cutlass.Int32(second % cutlass.Uint64(self.num_experts - 1)) + 1
            if stride % 2 == 0:
                stride += 1
            for k in cutlass.range_constexpr(self.top_k):
                r[token, k] = (start + k * stride) % self.num_experts
            if cutlass.const_expr(weights is not None):
                # Same draws and FP64 normalization as RouterRouting::generate_source_weights.
                source_seed = _splitmix64(seed ^ cutlass.Uint64(self.weight_salt))
                draws = cute.make_rmem_tensor((self.top_k,), cutlass.Int32)
                total = cutlass.Int32(0)
                for k in cutlass.range_constexpr(self.top_k):
                    bits = _splitmix64(source_seed ^ _splitmix64(cutlass.Uint64(token * self.top_k + k)))
                    draws[k] = cutlass.Int32(bits >> 40) + 1
                    total += draws[k]
                for k in cutlass.range_constexpr(self.top_k):
                    weights[token, k] = cutlass.Float32(cutlass.Float64(draws[k]) / cutlass.Float64(total))


@cute.jit
def _warp_scan(value: cutlass.Int32, lane: cutlass.Int32):
    for shift in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_up(value, offset=1 << shift, mask_and_clamp=0)
        if lane >= (1 << shift):
            value += other
    return value


@cute.jit
def _block_scan(value: cutlass.Int32, thread: cutlass.Int32, sums: cute.Tensor):
    """Inclusive sum of 256 values; return this thread's prefix and block total."""
    lane = thread % 32
    warp = thread // 32
    value = _warp_scan(value, lane)
    if lane == 31:
        sums[warp] = value
    cute.arch.sync_threads()
    before = cutlass.Int32(0)
    total = cutlass.Int32(0)
    for w in cutlass.range_constexpr(8):
        part = sums[w]
        total += part
        if w < warp:
            before += part
    # Every warp must finish reading before the next invocation overwrites sums.
    cute.arch.sync_threads()
    return value + before, total


@cute.jit
def _bitmap_rank(bits: cute.Tensor, group: cutlass.Int32, thread: cutlass.Int32):
    """Number of set bits for this group at token positions below thread."""
    warp = thread // 32
    lane = thread % 32
    lower = (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)
    rank = cutlass.Int32(cute.arch.popc(cutlass.Uint32(bits[group, warp]) & lower))
    for w in cutlass.range_constexpr(8):
        if w < warp:
            rank += cutlass.Int32(cute.arch.popc(cutlass.Uint32(bits[group, w])))
    return rank


class MetadataKernels:
    def __init__(self, tokens, local_gpu_id, remote_output_node=-1, num_experts=128, top_k=8, num_nodes=2):
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_nodes = num_nodes
        self.experts_per_node = num_experts // num_nodes
        self.experts_per_gpu = self.experts_per_node // 8
        self.mask_bins = num_nodes * 256
        self.input_bins = num_experts + self.mask_bins
        self.reordered_bins = self.experts_per_node + 8
        self.tokens = tokens
        self.chunks = (tokens + 255) // 256
        self.local_gpu_id = local_gpu_id
        self.remote_output_node = remote_output_node

    @cute.jit
    def __call__(self, r: cute.Tensor, b: tuple, rdma_payload: cutlass.Uint64,
                 weights: Optional[cute.Tensor], expert_weights: Optional[cute.Tensor], stream: cuda.CUstream,
                 expert_slots: Optional[cute.Tensor] = None):
        (masks, bits, counts, prefixes, mask_offsets, expert_offsets,
         x3, x4, node_offsets, reordered_bits, reordered_counts,
         reordered_prefixes, values, input_totals) = b
        self.count_input(r, masks, bits, counts).launch(
            grid=(self.chunks, 1, 1), block=(256, 1, 1), stream=stream)
        self.scan_input_chunks(counts, prefixes, input_totals).launch(
            grid=(self.input_bins // 8, 1, 1), block=(256, 1, 1), stream=stream)
        self.build_input_offsets(input_totals, mask_offsets, expert_offsets, node_offsets).launch(
            grid=(1, 1, 1), block=(256, 1, 1), stream=stream)
        self.build_node_indices(masks, bits, prefixes, mask_offsets, x3, x4,
                                node_offsets, rdma_payload).launch(
            grid=(self.chunks, 1, 1), block=(256, 1, 1), stream=stream)
        self.count_reordered(r, x3, x4, node_offsets, reordered_bits, reordered_counts).launch(
            grid=(self.chunks, self.num_nodes, 1), block=(256, 1, 1), stream=stream)
        self.scan_reordered(reordered_counts, reordered_prefixes).launch(
            grid=(self.num_nodes * self.reordered_bins // 8, 1, 1), block=(256, 1, 1), stream=stream)
        self.scatter_experts(r, x3, node_offsets, reordered_bits, reordered_prefixes,
                             expert_offsets, values, weights, expert_weights, expert_slots).launch(
            grid=(self.chunks, self.num_nodes, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def count_input(self, r: cute.Tensor, masks: cute.Tensor, bits: cute.Tensor,
                    counts: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        chunk, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        bitmap = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.mask_bins * 8,)))
        histogram = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.num_experts,)))
        for i in cutlass.range(thread, self.mask_bins * 8, 256):
            bitmap[i] = 0
        if thread < self.num_experts:
            histogram[thread] = 0
        cute.arch.sync_threads()
        token = chunk * 256 + thread
        mask0 = cutlass.Int32(0)
        mask1 = cutlass.Int32(0)
        if token < self.tokens:
            for k in cutlass.range_constexpr(self.top_k):
                expert = r[token, k]
                cute.arch.atomic_add(histogram.iterator + expert, cutlass.Int32(1))
                bit = cutlass.Int32(1) << ((self.local_gpu_id - (expert // self.experts_per_gpu) % 8 + 8) % 8)
                if expert < self.experts_per_node:
                    mask0 |= bit
                else:
                    mask1 |= bit
            masks[token, 0] = cutlass.Uint8(mask0)
            if cutlass.const_expr(self.num_nodes == 2):
                masks[token, 1] = cutlass.Uint8(mask1)
            lane_bit = cutlass.Int32(cutlass.Uint32(1) << (thread % 32))
            if mask0 != 0:
                cute.arch.atomic_or(bitmap.iterator + mask0 * 8 + thread // 32, lane_bit)
            if cutlass.const_expr(self.num_nodes == 2):
                if mask1 != 0:
                    cute.arch.atomic_or(bitmap.iterator + (256 + mask1) * 8 + thread // 32, lane_bit)
        cute.arch.sync_threads()
        for i in cutlass.range(thread, self.mask_bins * 8, 256):
            bits[chunk, i // 8, i % 8] = bitmap[i]
        if thread < self.num_experts:
            counts[chunk, thread] = histogram[thread]
        for group in cutlass.range(thread, self.mask_bins, 256):
            total = cutlass.Int32(0)
            for w in cutlass.range_constexpr(8):
                total += cutlass.Int32(cute.arch.popc(cutlass.Uint32(bitmap[group * 8 + w])))
            counts[chunk, self.num_experts + group] = total

    @cute.kernel
    def scan_input_chunks(self, counts: cute.Tensor, prefixes: cute.Tensor,
                          totals: cute.Tensor):
        """One warp per expert or node-mask bin.

        Scan 32 chunks concurrently per step. Invalid lanes contribute zero
        but participate in every shuffle, including the final carry broadcast.
        Each warp owns all prefixes and the total for its bin; no atomics or
        inter-block synchronization are needed inside this kernel.
        """
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        group = block * 8 + thread // 32
        lane = thread % 32
        carry = cutlass.Int32(0)
        for first in cutlass.range(0, self.chunks, 32):
            chunk = first + lane
            value = cutlass.Int32(0)
            if chunk < self.chunks:
                value = counts[chunk, group]
            prefix = _warp_scan(value, lane)
            if chunk < self.chunks:
                prefixes[chunk, group] = carry + prefix - value
            carry += cute.arch.shuffle_sync(prefix, offset=31)
        if lane == 0:
            totals[group] = carry

    @cute.kernel
    def build_input_offsets(self, totals: cute.Tensor, mask_offsets: cute.Tensor,
                            expert_offsets: cute.Tensor, node_offsets: cute.Tensor):
        """Only scan bin totals; chunk-prefix work is already complete."""
        thread, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        sums = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)))
        value = cutlass.Int32(0)
        if thread < self.num_experts:
            value = totals[thread]
        prefix, _ = _block_scan(value, thread, sums)
        if thread == 0:
            expert_offsets[0] = 0
            node_offsets[0] = 0
        if thread < self.num_experts:
            expert_offsets[thread + 1] = prefix
        node_base = cutlass.Int32(0)
        for node in cutlass.range_constexpr(self.num_nodes):
            mask = 255 - thread
            value = totals[self.num_experts + node * 256 + mask]
            prefix, total = _block_scan(value, thread, sums)
            mask_offsets[node * 256 + mask] = node_base + prefix - value
            node_base += total
            if thread == 0:
                node_offsets[node + 1] = node_base

    @cute.kernel
    def build_node_indices(self, masks: cute.Tensor, bits: cute.Tensor,
                           prefixes: cute.Tensor, mask_offsets: cute.Tensor,
                           x3: cute.Tensor, x4: cute.Tensor,
                           node_offsets: cute.Tensor, rdma_payload: cutlass.Uint64):
        thread, _, _ = cute.arch.thread_idx()
        chunk, _, _ = cute.arch.block_idx()
        token = chunk * 256 + thread
        if token < self.tokens:
            for node in cutlass.range_constexpr(self.num_nodes):
                mask = cutlass.Int32(masks[token, node])
                if mask != 0:
                    group = node * 256 + mask
                    rank = _bitmap_rank(bits[chunk, None, None], group, thread)
                    dst = mask_offsets[group] + prefixes[chunk, self.num_experts + group] + rank
                    x3[dst] = token
                    x4[dst] = cutlass.Uint8(mask)
                    if cutlass.const_expr(node == self.remote_output_node):
                        # Preserve canonical outputs for kernels 5/7 and gather.
                        # The registered send payload is compact: int32[N], uint8[N].
                        first = node_offsets[node]
                        count = node_offsets[node + 1] - first
                        out_x3 = cute.make_tensor(
                            cute.make_ptr(cutlass.Int32, rdma_payload,
                                          cute.AddressSpace.gmem, assumed_align=4),
                            cute.make_layout((self.tokens,)))
                        out_x4 = cute.make_tensor(
                            cute.make_ptr(cutlass.Uint8, rdma_payload + cutlass.Uint64(count) * 4,
                                          cute.AddressSpace.gmem, assumed_align=1),
                            cute.make_layout((self.tokens,)))
                        out_x3[dst - first] = token
                        out_x4[dst - first] = cutlass.Uint8(mask)
                        # Each writer fences its own stores before producer completion.
                        cute.arch.fence_acq_rel_sys()

    @cute.kernel
    def count_reordered(self, r: cute.Tensor, x3: cute.Tensor, x4: cute.Tensor,
                        node_offsets: cute.Tensor, bits: cute.Tensor, counts: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        chunk, node, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        bitmap = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.reordered_bins * 8,)))
        for i in cutlass.range(thread, self.reordered_bins * 8, 256):
            bitmap[i] = 0
        cute.arch.sync_threads()
        position = node_offsets[node] + chunk * 256 + thread
        if position < node_offsets[node + 1]:
            token = x3[position]
            lane_bit = cutlass.Int32(cutlass.Uint32(1) << (thread % 32))
            for k in cutlass.range_constexpr(self.top_k):
                expert = r[token, k]
                if expert // self.experts_per_node == node:
                    group = expert % self.experts_per_node
                    cute.arch.atomic_or(bitmap.iterator + group * 8 + thread // 32, lane_bit)
            mask = cutlass.Int32(x4[position])
            for gpu in cutlass.range_constexpr(8):
                if (mask & (1 << ((self.local_gpu_id - gpu + 8) % 8))) != 0:
                    cute.arch.atomic_or(bitmap.iterator + (self.experts_per_node + gpu) * 8 + thread // 32, lane_bit)
        cute.arch.sync_threads()
        for i in cutlass.range(thread, self.reordered_bins * 8, 256):
            bits[node, chunk, i // 8, i % 8] = bitmap[i]
        # 256 experts on one node need 264 bins including GPU counts.
        for bin_id in cutlass.range(thread, self.reordered_bins, 256):
            total = cutlass.Int32(0)
            for w in cutlass.range_constexpr(8):
                total += cutlass.Int32(cute.arch.popc(cutlass.Uint32(bitmap[bin_id * 8 + w])))
            counts[node, chunk, bin_id] = total

    @cute.kernel
    def scan_reordered(self, counts: cute.Tensor, prefixes: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        # One warp per (node, expert/GPU) bin.
        group = block * 8 + thread // 32
        node = group // self.reordered_bins
        bin_id = group % self.reordered_bins
        lane = thread % 32
        carry = cutlass.Int32(0)
        for first in cutlass.range(0, self.chunks, 32):
            chunk = first + lane
            value = cutlass.Int32(0)
            if chunk < self.chunks:
                value = counts[node, chunk, bin_id]
            prefix = _warp_scan(value, lane)
            if chunk < self.chunks:
                prefixes[node, chunk, bin_id] = carry + prefix - value
            carry += cute.arch.shuffle_sync(prefix, offset=31)

    @cute.kernel
    def scatter_experts(self, r: cute.Tensor, x3: cute.Tensor, node_offsets: cute.Tensor,
                        bits: cute.Tensor, prefixes: cute.Tensor,
                        expert_offsets: cute.Tensor, values: cute.Tensor,
                        weights: Optional[cute.Tensor], expert_weights: Optional[cute.Tensor],
                        expert_slots: Optional[cute.Tensor]):
        thread, _, _ = cute.arch.thread_idx()
        chunk, node, _ = cute.arch.block_idx()
        position = chunk * 256 + thread
        absolute = node_offsets[node] + position
        if absolute < node_offsets[node + 1]:
            token = x3[absolute]
            for k in cutlass.range_constexpr(self.top_k):
                expert = r[token, k]
                if expert // self.experts_per_node == node:
                    local_expert = expert % self.experts_per_node
                    gpu = local_expert // self.experts_per_gpu
                    rank = _bitmap_rank(bits[node, chunk, None, None], local_expert, thread)
                    dst = expert_offsets[expert] + prefixes[node, chunk, local_expert] + rank
                    index = position
                    if gpu != self.local_gpu_id:
                        index = prefixes[node, chunk, self.experts_per_node + gpu] + _bitmap_rank(
                            bits[node, chunk, None, None], self.experts_per_node + gpu, thread)
                    values[dst] = index
                    if cutlass.const_expr(expert_slots is not None):
                        expert_slots[dst] = cutlass.Uint8(k)
                    if cutlass.const_expr(weights is not None):
                        expert_weights[dst] = weights[token, k]


class LocalStagingKernel:
    """One CTA per possible local row; read the current slice bounds on GPU."""

    def __init__(self, node_rank):
        self.node_rank = node_rank

    @cute.jit
    def __call__(self, source: cute.Tensor, destination: cute.Tensor,
                 x3: cute.Tensor, offsets: cute.Tensor, stream: cuda.CUstream):
        self.gather_local_rows(source, destination, x3, offsets).launch(
            grid=(source.shape[0], 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def gather_local_rows(self, source: cute.Tensor, destination: cute.Tensor,
                          x3: cute.Tensor, offsets: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        begin = offsets[self.node_rank]
        end = offsets[self.node_rank + 1]
        if row < end - begin:
            token = x3[begin + row]
            for column in cutlass.range(thread, source.shape[1], 256):
                destination[row, column] = source[token, column]


class VectorizedLocalStagingKernel:
    """One warp per row, adjacent 16-byte lane stripes, four loads before stores."""

    def __init__(self, node_rank, warps_per_cta, num_ctas):
        self.node_rank = node_rank
        self.warps_per_cta = warps_per_cta
        self.num_ctas = num_ctas

    @cute.jit
    def __call__(self, source: cute.Tensor, destination: cute.Tensor,
                 x3: cute.Tensor, offsets: cute.Tensor, stream: cuda.CUstream):
        self.gather_local_rows_128(source, destination, x3, offsets).launch(
            grid=(self.num_ctas, 1, 1), block=(32 * self.warps_per_cta, 1, 1),
            stream=stream)

    @cute.kernel
    def gather_local_rows_128(self, source: cute.Tensor, destination: cute.Tensor,
                              x3: cute.Tensor, offsets: cute.Tensor):
        begin = offsets[self.node_rank]
        rows = offsets[self.node_rank + 1] - begin
        self.copy_rows(source, destination.iterator, x3, begin, rows)

    @cute.jit
    def copy_rows(self, source: cute.Tensor, destination: cute.Pointer, x3: cute.Tensor,
                  begin: cutlass.Int32, rows: cutlass.Int32):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane = thread % 32
        warp = thread // 32
        words = source.shape[1]  # int64 words; two words per 128-bit copy
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int64,
                                   num_bits_per_copy=128)
        staged = cute.make_rmem_tensor((2, 4), cutlass.Int64)
        for row in cutlass.range(block * self.warps_per_cta + warp, rows,
                                 self.num_ctas * self.warps_per_cta):
            token = x3[begin + row]
            source_base = cutlass.Int64(token) * words
            destination_base = cutlass.Int64(row) * words
            # Four independent 16-byte loads per lane, then four stores.
            # This exposes instruction-level parallelism without shared memory.
            for first in cutlass.range(0, words, 256):
                for stripe in cutlass.range_constexpr(4):
                    column = first + stripe * 64 + lane * 2
                    if column < words:
                        src = cute.make_tensor(
                            source.iterator + cute.assume(source_base + column, divby=2),
                            cute.make_layout((2,)))
                        cute.copy(atom, src, staged[None, stripe])
                for stripe in cutlass.range_constexpr(4):
                    column = first + stripe * 64 + lane * 2
                    if column < words:
                        dst = cute.make_tensor(
                            destination + cute.assume(destination_base + column, divby=2),
                            cute.make_layout((2,)))
                        cute.copy(atom, staged[None, stripe], dst)


class PackedRowGatherKernel(VectorizedLocalStagingKernel):
    """Gather the live pooled A_idx prefix into a different saved slot each call."""

    @cute.jit
    def __call__(self, source: cute.Tensor, indices: cute.Tensor, address: cutlass.Uint64,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.gather_packed_rows_128(source, indices, address, rows).launch(
            grid=(self.num_ctas, 1, 1), block=(32 * self.warps_per_cta, 1, 1), stream=stream)

    @cute.kernel
    def gather_packed_rows_128(self, source: cute.Tensor, indices: cute.Tensor,
                               address: cutlass.Uint64, rows: cutlass.Int32):
        destination = cute.make_ptr(cutlass.Int64, address, cute.AddressSpace.gmem, assumed_align=16)
        self.copy_rows(source, destination, indices, cutlass.Int32(0), rows)


def compile_packed_gather(source, indices, num_ctas, stream):
    """Bind stable, registered storage. The worker owns each live output through reset."""
    import torch

    if (not source.is_cuda or source.ndim != 2 or not source.is_contiguous()
            or source.device != stream.device or source.data_ptr() % 16
            or source.shape[1] * source.element_size() % 16
            or indices.device != source.device or indices.dtype != torch.int32
            or indices.ndim != 1 or not indices.is_contiguous() or num_ctas <= 0):
        raise ValueError("packed gather requires aligned CUDA rows and contiguous int32 pool indices")
    kernel = PackedRowGatherKernel(0, 8, num_ctas)
    args = (from_dlpack(source.view(torch.int64), assumed_align=16), from_dlpack(indices))
    cu_stream = cuda.CUstream(stream.cuda_stream)
    compiled = cute.compile(kernel, *args, cutlass.Uint64(0), cutlass.Int32(0), cu_stream)

    def gather(pool, live_indices, out):
        rows = len(live_indices)
        if not rows:
            return
        if (pool.data_ptr() != source.data_ptr() or live_indices.data_ptr() != indices.data_ptr()
                or rows > len(indices) or rows >= 2**31 or out.shape != (rows, source.shape[1])
                or out.device != source.device or out.dtype != source.dtype
                or not out.is_contiguous() or out.data_ptr() % 16):
            raise ValueError("invalid packed gather storage or live row count")
        compiled(*args, cutlass.Uint64(out.data_ptr()), cutlass.Int32(rows), cu_stream)

    return gather


class LocalStagingPlan:
    """Gather metadata.x3's node slice into a caller-owned payload-shaped buffer.

    Source/destination must be distinct contiguous CUDA tensors [T,D] with the
    same dtype/shape and device as metadata.r. Metadata must have been launched
    before staging on the same stream (or with an explicit dependency). Only
    destination[:node_offsets[node+1]-node_offsets[node]] is written; the tail
    remains unchanged. Bounds stay on the GPU, supporting changed-R graph replay
    and empty slices without host reads. No allocation/JIT/sync in launch().
    """

    def __init__(self, metadata, source, destination, node_rank=0, *,
                 implementation="vectorized", warps_per_cta=4, ctas_per_sm=0):
        import torch

        if not 0 <= node_rank < getattr(metadata, "num_nodes", 2):
            raise ValueError("node_rank must name a configured metadata domain")
        if implementation not in ("baseline", "vectorized"):
            raise ValueError("implementation must be baseline or vectorized")
        if warps_per_cta not in (4, 8) or ctas_per_sm < 0:
            raise ValueError("warps_per_cta must be 4 or 8; ctas_per_sm must be nonnegative")
        for tensor in (source, destination):
            if (tensor.device != metadata.r.device or tensor.ndim != 2
                    or tensor.shape[0] != metadata.r.shape[0]
                    or tensor.shape[1] < 1 or not tensor.is_contiguous()):
                raise ValueError("staging tensors must be contiguous CUDA [T,D] on the metadata GPU")
        if source.shape != destination.shape or source.dtype != destination.dtype:
            raise ValueError("staging source/destination shapes and dtypes must match")
        source_end = source.data_ptr() + source.numel() * source.element_size()
        destination_end = destination.data_ptr() + destination.numel() * destination.element_size()
        if source.data_ptr() < destination_end and destination.data_ptr() < source_end:
            raise ValueError("staging source and destination must not overlap")
        self.metadata = metadata
        self.source, self.destination = source, destination
        self.node_rank = node_rank
        row_bytes = source.shape[1] * source.element_size()
        vectorized = (implementation == "vectorized" and row_bytes % 16 == 0
                      and source.data_ptr() % 16 == 0 and destination.data_ptr() % 16 == 0)
        self.implementation = "vectorized" if vectorized else "baseline"
        self.warps_per_cta = warps_per_cta if vectorized else 8
        self.num_ctas = source.shape[0]
        kernel = LocalStagingKernel(node_rank)
        if vectorized:
            self.num_ctas = (source.shape[0] + warps_per_cta - 1) // warps_per_cta
            if ctas_per_sm:
                self.num_ctas = min(self.num_ctas, ctas_per_sm *
                                    torch.cuda.get_device_properties(source.device).multi_processor_count)
            kernel = VectorizedLocalStagingKernel(node_rank, warps_per_cta, self.num_ctas)
        # Integer views preserve all payload bits, including NaNs. Aligned rows
        # use 64-bit words; odd row widths or unaligned views use byte copies.
        word_type = (torch.int64 if row_bytes % 8 == 0
                     and source.data_ptr() % 8 == 0 and destination.data_ptr() % 8 == 0
                     else torch.uint8)
        self.views = (source.view(torch.uint8).view(word_type),
                      destination.view(torch.uint8).view(word_type))
        with torch.cuda.device(source.device):
            self.arguments = (tuple(from_dlpack(t, assumed_align=16) for t in self.views)
                              if vectorized else tuple(from_dlpack(t) for t in self.views))
            self.arguments += (from_dlpack(metadata.x3), from_dlpack(metadata.node_offsets))
            stream = cuda.CUstream(torch.cuda.current_stream(source.device).cuda_stream)
            self.compiled = cute.compile(kernel, *self.arguments, stream)

    def launch(self, stream=None):
        import torch

        if stream is None:
            stream = torch.cuda.current_stream(self.source.device)
        if stream.device != self.source.device:
            raise ValueError("launch stream and staging tensors must use the same GPU")
        with torch.cuda.device(self.source.device):
            self.compiled(*self.arguments, cuda.CUstream(stream.cuda_stream))


class MetadataPlan:
    """Own fixed-shape buffers and a compiled seven-kernel launch callable.

    Construction validates R (including copying routes to CPU); launch() does
    not allocate, compile, synchronize, or validate. R may be updated in place
    between launches provided the distinct/in-range route contract is preserved.
    Calls sharing a plan must be ordered on one stream or externally synchronized.
    Optional rdma_x3_x4_payload is a borrowed, four-byte-aligned GPU address with
    at least 5*T bytes on R's device, kept alive by the caller through all launches.
    With remote_output_node=0 or 1, kernel 4 also writes that node's compact slice
    there; the canonical outputs and seven-kernel sequence are preserved.
    Optional weights=(original, packed) pairs FP32 [T,K] inputs with a disjoint
    [T*K] output. Kernel 7 writes the original slot's weight for each expert row.
    """

    def __init__(self, r, local_gpu_id=0, *, rdma_x3_x4_payload=0, remote_output_node=-1,
                 weights=None, expert_slots=None, num_experts=128, num_nodes=2):
        import torch

        if (not r.is_cuda or r.dtype != torch.int32 or r.ndim != 2
                or r.shape[1] not in (4, 8, 16) or not r.is_contiguous()):
            raise ValueError("R must be a contiguous CUDA int32 tensor of shape [T,K] with K in (4, 8, 16)")
        if num_experts not in (64, 128, 256):
            raise ValueError("require 64, 128 or 256 experts")
        if num_nodes not in (1, 2) or (num_nodes == 1 and remote_output_node != -1):
            raise ValueError("require one or two nodes, with direct RDMA output only on two nodes")
        self.num_nodes = num_nodes
        self.num_experts, self.top_k = num_experts, r.shape[1]
        if not 1 <= r.shape[0] <= 10_000_000 or not 0 <= local_gpu_id < 8:
            raise ValueError("require 1 <= T <= 10000000 and 0 <= local_gpu_id < 8")
        if remote_output_node not in (-1, 0, 1) or bool(rdma_x3_x4_payload) != (remote_output_node >= 0):
            raise ValueError("direct x3/x4 output requires a payload pointer and destination node 0 or 1")
        if rdma_x3_x4_payload < 0 or rdma_x3_x4_payload >= 2**64 or rdma_x3_x4_payload % 4:
            raise ValueError("RDMA payload must be a four-byte-aligned uint64 GPU address")
        routes = r.cpu()
        ordered = routes.sort(dim=1).values
        if (ordered[:, 0] < 0).any() or (ordered[:, -1] >= num_experts).any():
            raise ValueError(f"expert IDs must be in [0,{num_experts})")
        if (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("each token must select distinct experts")
        self.r = r
        self.local_gpu_id = local_gpu_id
        tokens = r.shape[0]
        chunks = (tokens + 255) // 256
        kernels = MetadataKernels(tokens, local_gpu_id, remote_output_node, num_experts, self.top_k, num_nodes)
        # The exchange borrows these fixed addresses. The final scatter writes
        # exactly one expert-major weight alongside each live index.
        self.weights = weights
        if weights is not None:
            original, packed = weights
            if (original.shape != r.shape or packed.shape != (tokens * self.top_k,)
                    or any(w.dtype != torch.float32 or w.device != r.device or not w.is_contiguous()
                           for w in weights)
                    or abs(original.data_ptr() - packed.data_ptr()) < tokens * self.top_k * 4):
                raise ValueError("weights require distinct contiguous CUDA FP32 [T,K] input and [T*K] output")

        def allocate(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device=r.device)

        if expert_slots is not None and (expert_slots.shape != (tokens * self.top_k,) or expert_slots.device != r.device
                                         or expert_slots.dtype != torch.uint8 or not expert_slots.is_contiguous()):
            raise ValueError("expert slots require a contiguous CUDA uint8 [T*K] tensor")
        self.slot_args = (from_dlpack(expert_slots),) if expert_slots is not None else ()
        self.buffers = (
            allocate((tokens, num_nodes), torch.uint8), allocate((chunks, kernels.mask_bins, 8)),
            allocate((chunks, kernels.input_bins)), allocate((chunks, kernels.input_bins)), allocate((kernels.mask_bins,)),
            allocate((num_experts + 1,)), allocate((tokens * num_nodes,)), allocate((tokens * num_nodes,), torch.uint8),
            allocate((num_nodes + 1,)), allocate((num_nodes, chunks, kernels.reordered_bins, 8)),
            allocate((num_nodes, chunks, kernels.reordered_bins)),
            allocate((num_nodes, chunks, kernels.reordered_bins)), allocate((tokens * self.top_k,)),
            allocate((kernels.input_bins,)),  # Bin totals between the two input-scan kernels.
        )
        self.expert_offsets = self.buffers[5]
        self.x3, self.x4, self.node_offsets = self.buffers[6:9]
        self.expert_token_indices = self.buffers[12]
        self.input_totals = self.buffers[13]
        with torch.cuda.device(r.device):
            self.arguments = (from_dlpack(r), tuple(from_dlpack(b) for b in self.buffers),
                              cutlass.Uint64(rdma_x3_x4_payload))
            self.arguments += tuple(from_dlpack(w) for w in weights) if weights is not None else (None, None)
            stream = cuda.CUstream(torch.cuda.current_stream(r.device).cuda_stream)
            self.compiled = cute.compile(kernels, *self.arguments, stream, *self.slot_args)

    def launch(self, stream=None):
        import torch

        if stream is None:
            stream = torch.cuda.current_stream(self.r.device)
        if stream.device != self.r.device:
            raise ValueError("launch stream and routing tensor must use the same GPU")
        with torch.cuda.device(self.r.device):
            self.compiled(*self.arguments, cuda.CUstream(stream.cuda_stream), *self.slot_args)

    def check(self):
        """Validate against the existing independent CPU reference, outside timing."""
        import torch
        from run import check_node_mask_result

        torch.cuda.synchronize(self.r.device)
        check_node_mask_result(self.r, self.expert_token_indices, self.expert_offsets,
                               self.x3, self.x4, self.node_offsets, self.num_experts, self.num_experts // (self.num_nodes * 8), 8,
                               self.local_gpu_id)
