#pragma once

#include "rdma_proxy_c_api.h"

namespace rdma_proxy {

// Also exercised on the host with the bytes emitted by the CPU scatter worker.
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool write_score_gradient(const RdmaProxyScoreGradients& g, uint64_t route) {
    const unsigned bits = g.top_k == 16 ? 4 : 3;
    const unsigned code = g.codes[route];
    const unsigned source = code >> bits;
    const unsigned slot = code & ((1u << bits) - 1);
    if (source >= g.num_sources || slot >= g.top_k) return false;
    const auto offset = g.scatter_addresses[route * g.address_columns] - g.output_bases[source];
    const auto row = offset / g.tile_bytes;
    if (row >= g.capacity || row * g.tile_bytes != offset) return false;

    // The H800 profile emits eight FP32 partials. Keep the adjacent-pair
    // reduction tree and avoid a loop or cross-thread synchronization there.
    const float* p = g.partials + route * g.partial_columns;
    float sum = 0;
    if (g.partial_columns == 8) {
        sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    } else {
        for (uint64_t i = 0; i < g.partial_columns; ++i) sum += p[i];
    }
    g.scores[source * g.score_stride + row * g.top_k + slot] = sum;
    return true;
}

void launch_score_gradients(const RdmaProxyScoreGradients& gradients, uintptr_t stream);

}  // namespace rdma_proxy
