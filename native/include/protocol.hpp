#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rdma_proxy {

struct QPInfo {
    uint32_t qp_num{0};
    uint16_t lid{0};
    uint8_t gid[16]{};
    uint32_t psn{0};
};

struct MemoryRegionInfo {
    uint64_t addr{0};
    uint32_t lkey{0};
    uint32_t rkey{0};
    std::size_t length{0};
};

struct PeerConnectionInfo {
    int node_rank{-1};
    int gpu_index{-1};
    std::vector<QPInfo> qps;
    MemoryRegionInfo recv_buffer;
    MemoryRegionInfo recv_buffer2; // addr != 0 identifies a two-device peer.
};

struct ChunkDescriptor {
    std::size_t chunk_index{0};
    std::size_t start_token{0};
    std::size_t num_tokens{0};
    std::size_t src_offset_bytes{0};
    std::size_t dst_offset_bytes{0};
    std::size_t length_bytes{0};
    int qp_index{-1};
    uint32_t imm_data{0};
    std::vector<std::size_t> source_token_indices;
};

struct RouterX3Metadata {
    int source_node_rank{-1};
    int destination_node_rank{-1};
    int local_gpu_index{-1};
    int num_nodes{0};
    int num_gpus_per_node{0};
    int num_experts{0};
    int top_k{0};
    std::size_t num_tokens{0};
    std::size_t token_dimension{0};
    std::size_t element_bytes{0};
    std::size_t tokens_per_chunk{0};
    std::vector<std::size_t> token_indices;
    std::vector<uint8_t> token_masks;
};

// A read-only range over either owned or iteration-borrowed routing records.
template <typename T>
struct RoutingArrayView {
    using value_type = T;
    const T* entries;
    std::size_t count;

    const T* data() const { return entries; }
    std::size_t size() const { return count; }
    const T* begin() const { return entries; }
    const T* end() const { return count ? entries + count : entries; }
    T operator[](std::size_t index) const { return entries[index]; }
    T front() const { return entries[0]; }
    T back() const { return entries[count - 1]; }
};
using ExpertIndexView = RoutingArrayView<int32_t>;
using RouteWeightView = RoutingArrayView<float>;
using TokenMaskView = RoutingArrayView<uint8_t>;

// Native x3 rows are size_t, while the benchmark publishes validated int32 rows.
// Consumers can read either representation without materializing another table.
class TokenIndexView {
public:
    TokenIndexView(const std::vector<std::size_t>& rows)
        : wide_(rows.data()), size_(rows.size()) {}
    TokenIndexView(const int32_t* rows, std::size_t size) : compact_(rows), size_(size) {}
    std::size_t size() const { return size_; }
    const int32_t* compact_data() const { return compact_; }
    std::size_t operator[](std::size_t i) const {
        return compact_ ? static_cast<std::size_t>(compact_[i]) : wide_[i];
    }
    // Chunks and explicit assignment queries own their row indices.
    std::vector<std::size_t> copy_rows(std::size_t first, std::size_t count) const {
        if (!count) return {};
        if (compact_) return {compact_ + first, compact_ + first + count};
        return {wide_ + first, wide_ + first + count};
    }
private:
    const std::size_t* wide_{};
    const int32_t* compact_{};
    std::size_t size_;
};

// Source-specific expert lookup table for one destination GPU. Offsets are
// normalized to the packed token indices and describe exactly
// experts_per_gpu consecutive experts starting at first_global_expert.
struct RouterExpertMetadata {
    int source_node_rank{-1};
    int source_gpu_index{-1};
    int destination_node_rank{-1};
    int destination_gpu_index{-1};
    int num_nodes{0};
    int num_gpus_per_node{0};
    int num_experts{0};
    int experts_per_gpu{0};
    int first_global_expert{0};
    std::size_t num_tokens{0};
    std::vector<int32_t> expert_token_indices;
    std::vector<int32_t> expert_offsets;
    int top_k{0};
    bool weighted_contributions{false};
    // Immutable FP32 weights aligned with A_idx list positions, not token IDs.
    std::vector<float> expert_route_weights;
    // Optional local handoff from the training metadata exchange.
    std::vector<uint8_t> expert_score_slots;

    void borrow_expert_lists(const int32_t* offsets, const int32_t* indices, std::size_t count,
                             const float* weights = nullptr, const uint8_t* score_slots = nullptr) {
        borrowed_offsets_ = offsets;
        borrowed_indices_ = {indices, count};
        borrowed_weights_ = {weights, weights ? count : 0};
        borrowed_score_slots_ = {score_slots, score_slots ? count : 0};
    }
    bool has_borrowed_expert_lists() const { return borrowed_offsets_ != nullptr; }
    ExpertIndexView offsets_view() const {
        if (has_borrowed_expert_lists())
            return {borrowed_offsets_, static_cast<std::size_t>(experts_per_gpu) + 1};
        return {expert_offsets.data(), expert_offsets.size()};
    }
    ExpertIndexView indices_view() const {
        if (has_borrowed_expert_lists()) return borrowed_indices_;
        return {expert_token_indices.data(), expert_token_indices.size()};
    }
    RouteWeightView weights_view() const {
        if (has_borrowed_expert_lists()) return borrowed_weights_;
        return {expert_route_weights.data(), expert_route_weights.size()};
    }
    RoutingArrayView<uint8_t> score_slots_view() const {
        if (has_borrowed_expert_lists()) return borrowed_score_slots_;
        return {expert_score_slots.data(), expert_score_slots.size()};
    }

private:
    // The caller keeps the borrowed lists immutable through generation retirement.
    const int32_t* borrowed_offsets_{nullptr};
    ExpertIndexView borrowed_indices_{nullptr, 0};
    RouteWeightView borrowed_weights_{nullptr, 0};
    RoutingArrayView<uint8_t> borrowed_score_slots_{nullptr, 0};
};

// Return traffic has its own immediate namespace; forward marker remains UINT32_MAX.
constexpr uint32_t kReturnImmediateBit = 1U << 31;
constexpr uint32_t kReturnMarkerBit = 1U << 30;
constexpr uint32_t kReturnSequenceLimit = (1U << 30) - 1;
constexpr uint64_t kReturnWrIdBit = 1ULL << 62;
inline bool is_return_immediate(uint32_t value) {
    return value != 0xffffffffU && (value & kReturnImmediateBit);
}
uint32_t encode_immediate(std::size_t chunk_index);
std::size_t decode_immediate(uint32_t imm_data);
uint32_t encode_marker_immediate();
bool is_marker_immediate(uint32_t imm_data);

std::vector<ChunkDescriptor> compute_chunks(
    std::size_t num_tokens,
    std::size_t token_dimension,
    std::size_t dtype_size,
    std::size_t tokens_per_chunk,
    int num_qps_per_peer,
    bool discontinuous_token_payload = false);

std::vector<ChunkDescriptor> compute_chunks_from_token_indices(
    const std::vector<std::size_t>& source_token_indices,
    std::size_t token_dimension,
    std::size_t dtype_size,
    std::size_t tokens_per_chunk,
    int num_qps_per_peer);

std::vector<ChunkDescriptor> compute_chunks_from_token_index_view(
    TokenIndexView source_token_indices,
    std::size_t token_dimension,
    std::size_t dtype_size,
    std::size_t tokens_per_chunk,
    int num_qps_per_peer);

std::string serialize_router_x3_metadata(const RouterX3Metadata& metadata);
RouterX3Metadata deserialize_router_x3_metadata(
    const std::string& payload,
    std::size_t maximum_num_tokens);

std::string serialize_router_expert_metadata(
    const RouterExpertMetadata& metadata);
RouterExpertMetadata deserialize_router_expert_metadata(
    const std::string& payload,
    std::size_t maximum_num_tokens,
    std::size_t maximum_index_count);

std::vector<uint8_t> normalize_router_x4_for_nvlink(
    const std::vector<uint8_t>& token_masks,
    int num_gpus_per_node);
std::vector<uint8_t> normalize_router_x4_view_for_nvlink(
    TokenMaskView token_masks, int num_gpus_per_node);

std::string serialize_peer_info(const PeerConnectionInfo& info);
PeerConnectionInfo deserialize_peer_info(const std::string& payload);

}  // namespace rdma_proxy
