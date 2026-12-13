#pragma once
#include "../../include/rdma_proxy_c_api.h"
#include "receiver_layout.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace rme2 {
inline RdmaProxyBenchmarkLocalStaging local_staging_view(uint64_t epoch, int node, int tokens,
        const receiver::SourceSnapshot& local, void* event, int nodes = two::nodes) {
    const auto* offsets = local.node_offsets;
    if (!epoch || !event || nodes < 1 || nodes > two::nodes || node < 0 || node >= nodes || !offsets ||
        !receiver::valid_source_offsets(offsets[0], offsets[1], offsets[nodes], tokens) || (offsets[nodes] && !local.x4))
        throw std::runtime_error("invalid local staging source");
    return {sizeof(RdmaProxyBenchmarkLocalStaging), epoch, static_cast<uint64_t>(offsets[node + 1] - offsets[node]),
            local.x4 ? local.x4 + offsets[node] : nullptr, event};
}

// The caller holds the proxy mutex and has observed a successful wait for iteration.
inline void collect_benchmark_route_views(uint64_t iteration, int tokens,
        const std::array<Installed, two::sources>& installed, const two::InstalledX3X4& remote,
        const receiver::SourceSnapshot& local, RdmaProxyBenchmarkSource* sources, int source_capacity,
        RdmaProxyBenchmarkRouting* routing, RdmaProxyBenchmarkHostRoute* host_route, bool score_slots = false,
        int top_k = 8, int nodes = two::nodes) {
    if (nodes < 1 || nodes > two::nodes) throw std::runtime_error("invalid benchmark topology");
    const int source_count = nodes * gpus;
    if (!sources || source_capacity < source_count || !routing || routing->struct_size < sizeof(*routing) ||
        !host_route || host_route->struct_size < sizeof(*host_route))
        throw std::runtime_error("invalid benchmark route view outputs");
    if (nodes == 2 && (remote.iteration != iteration || remote.count < 0 || (remote.count && (!remote.x3 || !remote.x4))))
        throw std::runtime_error("invalid remote x3/x4 view for this iteration");
    const auto* offsets = local.node_offsets;
    if (local.weights && routing->struct_size < sizeof(RdmaProxyBenchmarkWeightedRouting))
        throw std::runtime_error("weighted benchmark route view requires an extended routing descriptor");
    if (score_slots && (!local.weights || routing->struct_size < sizeof(RdmaProxyBenchmarkScoreRouting)))
        throw std::runtime_error("score slot views require a weighted score routing descriptor");
    if (!offsets || !local.r || !receiver::valid_source_offsets(offsets[0], offsets[1], offsets[nodes], tokens) ||
        (offsets[nodes] && (!local.x3 || !local.x4)))
        throw std::runtime_error("invalid local source snapshot for this iteration");

    // Finish checking every source before exposing any descriptor to the caller.
    std::array<RdmaProxyBenchmarkSource, two::sources> views;
    for (int rank = 0; rank < source_count; ++rank) {
        const auto& view = installed[rank];
        if (view.iteration != iteration || !view.offsets || view.count < 0 || (view.count && !view.indices))
            throw std::runtime_error("invalid expert list view for this iteration");
        views[rank] = {view.offsets, view.indices, static_cast<uint64_t>(view.count)};
    }
    std::copy_n(views.begin(), source_count, sources);
    *routing = {sizeof(*routing), source_count, sources, nodes == 2 ? remote.x3 : nullptr,
                nodes == 2 ? remote.x4 : nullptr, nodes == 2 ? static_cast<uint64_t>(remote.count) : 0, 0, 0, 0, 0};
    if (local.weights) {
        auto* weighted = reinterpret_cast<RdmaProxyBenchmarkWeightedRouting*>(routing);
        auto* score = score_slots ? reinterpret_cast<RdmaProxyBenchmarkScoreRouting*>(routing) : nullptr;
        routing->struct_size = score ? sizeof(*score) : sizeof(*weighted);
        weighted->local_weights = local.weights;
        for (int rank = 0; rank < source_count; ++rank) {
            const auto& view = views[rank];
            weighted->source_weights[rank] = view.count ?
                reinterpret_cast<const float*>(view.indices + view.count) : nullptr;
            if (score) score->source_slots[rank] = view.count ?
                reinterpret_cast<const uint8_t*>(weighted->source_weights[rank] + view.count) : nullptr;
        }
    }
    *host_route = {sizeof(*host_route), static_cast<uint64_t>(nodes + 1), static_cast<uint64_t>(offsets[nodes]),
                   static_cast<uint64_t>(tokens) * top_k, offsets, local.x3, local.x4, local.r};
}
} // namespace rme2
