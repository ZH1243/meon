#pragma once
#include "two_node_layout.hpp"

namespace rme2::receiver {
// Outside the registered wire arena. Each directory entry owns one cache-line-separated
// readiness flag on each local destination GPU; epochs are never reset/reused.
struct alignas(64) Flag { uint64_t epoch; };
struct alignas(64) Result { uint64_t epoch; int error; };
constexpr int records = two::sources + 1; // 16 expert headers plus x3/x4 header
constexpr int timeout_error = 1, record_error = 2;
inline size_t flags_offset(int capacity, bool weighted = false, bool slots = false, two::Geometry geometry = {}) {
    const size_t bytes = two::words(capacity, weighted, slots, geometry) * sizeof(int32_t);
    return (bytes + 63) & ~size_t(63);
}
inline size_t allocation_bytes(int capacity, bool weighted = false, bool slots = false, two::Geometry geometry = {}) {
    return flags_offset(capacity, weighted, slots, geometry) + geometry.receiver_records() * sizeof(Flag);
}

// Private mapped host memory, separate from the two-node RDMA wire arena.
// Leave a 32-byte header so R and x3 start on coalesced-store boundaries.
struct SourceSnapshot {
    int32_t* node_offsets;
    int32_t* x3;
    uint8_t* x4;
    int32_t* r;
    float* weights;
};
constexpr int snapshot_header_words = 8;
inline size_t source_snapshot_bytes(int tokens, bool weighted = false, int top_k = 8, int nodes = two::nodes) {
    return (snapshot_header_words + size_t(tokens) * (top_k * (weighted ? 2 : 1) + nodes)) * sizeof(int32_t)
        + size_t(tokens) * nodes * sizeof(uint8_t);
}
inline SourceSnapshot source_snapshot(int32_t* base, int tokens, bool weighted = false, int top_k = 8, int nodes = two::nodes) {
    auto* r = base + snapshot_header_words;
    auto* after_r = r + size_t(tokens) * top_k;
    auto* x3 = weighted ? after_r + size_t(tokens) * top_k : after_r;
    return {base, x3, reinterpret_cast<uint8_t*>(x3 + size_t(tokens) * nodes), r,
            weighted ? reinterpret_cast<float*>(after_r) : nullptr};
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool valid_source_offsets(int start, int split, int end, int tokens) {
    return start == 0 && split >= 0 && split <= tokens && end >= split && end - split <= tokens;
}
} // namespace rme2::receiver
