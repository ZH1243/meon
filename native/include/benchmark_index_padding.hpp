#pragma once

#include <cstdint>

namespace rdma_proxy {

// Passed by value to the CUDA kernel. Pointers address the first expert-list
// entry of each source. Optional weight slots share the index list's extent.
struct BenchmarkIndexPadding {
    static constexpr std::uint32_t sources = 16;
    std::int32_t* indices[sources]{};
    float* weights[sources]{};
    std::uint32_t counts[sources]{};
    std::uint32_t common_count{};
};

void clear_benchmark_index_padding(const BenchmarkIndexPadding& padding, std::uint32_t max_padding);

}  // namespace rdma_proxy
