#include "proxy.hpp"
#include "iteration_trace.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>
#if RDMA_PROXY_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace rdma_proxy {
namespace {
std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::runtime_error("RDMA return byte count overflow");
    return a * b;
}
std::vector<std::vector<ChunkDescriptor>> return_chunks(
    std::size_t rows, std::size_t width, std::size_t tile, std::size_t group_tiles,
    std::size_t element, std::size_t chunk_bytes) {
    const auto tiles = width / tile;
    std::vector<std::vector<ChunkDescriptor>> result((tiles + group_tiles - 1) / group_tiles);
    const auto tile_bytes = product(product(rows, tile), element);
    for (std::size_t g = 0; g < result.size(); ++g) {
        const auto first = g * group_tiles;
        const auto begin = product(first, tile_bytes);
        const auto bytes = product(std::min(group_tiles, tiles - first), tile_bytes);
        for (std::size_t done = 0; done < bytes;) {
            ChunkDescriptor chunk;
            chunk.chunk_index = result[g].size();
            chunk.src_offset_bytes = chunk.dst_offset_bytes = begin + done;
            chunk.length_bytes = std::min(chunk_bytes, bytes - done);
            result[g].push_back(chunk);
            done += chunk.length_bytes;
        }
    }
    return result;
}
}

TokenIndexView Proxy::outgoing_token_index_view(int destination_node) const {
    if (!initialized_ || !config_.router_routing_enabled || destination_node < 0 ||
        destination_node >= config_.num_nodes)
        throw std::runtime_error("invalid outgoing token-index query");
    return active_routing().token_indices_view(destination_node);
}

std::vector<std::size_t> Proxy::outgoing_token_indices(int destination_node) const {
    auto lock = lock_forwarding_routes();
    const auto rows = outgoing_token_index_view(destination_node);
    return rows.copy_rows(0, rows.size());
}

void Proxy::copy_outgoing_token_indices(int destination_node, uint64_t* indices, uint64_t capacity,
                                        uint64_t& count, uint64_t& num_tokens) const {
    auto lock = lock_forwarding_routes();
    const auto rows = outgoing_token_index_view(destination_node);
    count = rows.size();
    num_tokens = config_.num_tokens;
    if (!indices) return;
    if (capacity < rows.size()) throw std::runtime_error("token-index capacity too small");
    for (std::size_t i = 0; i < rows.size(); ++i) indices[i] = rows[i];
}

std::size_t Proxy::rdma_return_receive_rows(int peer) const {
    if (!initialized_ || peer == config_.node_rank || peer < 0 || peer >= config_.num_nodes ||
        !config_.router_routing_enabled)
        throw std::runtime_error("invalid RDMA return receive-row query");
    auto lock = lock_forwarding_routes();
    return active_routing().token_indices_view(peer).size();
}

uintptr_t Proxy::configure_rdma_returns(
    const RdmaProxyNetworkReturnBuffer* buffers, std::size_t count,
    std::size_t width, std::size_t tile, std::size_t group_tiles, std::size_t element,
    std::size_t chunk_bytes, uint64_t timeout_ms) {
    if (!initialized_ || iteration_prepared_ || rdma_returns_ || !buffers || count != peers_.size() ||
        !count || !width || !tile || width % tile || !group_tiles || group_tiles > width / tile ||
        width != config_.token_dimension || element != dtype_size(config_.dtype) ||
        !chunk_bytes || chunk_bytes > std::numeric_limits<uint32_t>::max() ||
        !timeout_ms || !config_.num_iterations || config_.num_nodes >= (1 << 14) ||
        !config_.router_routing_enabled || !config_.router_local_input_staging_enabled)
        throw std::runtime_error("invalid RDMA return configuration");
    const auto allocation_row = product(width, element) + score_row_bytes_;
    if (allocation_row < score_row_bytes_) throw std::runtime_error("RDMA return row overflow");
    const auto groups = (width / tile + group_tiles - 1) / group_tiles;
    const auto total_groups = product(groups, product(config_.num_iterations, config_.router_backward_combine_enabled ? 2 : 1));
    if (total_groups >= kReturnSequenceLimit) throw std::runtime_error("too many RDMA return groups");
    if (config_.rdma_qp_calibration_enabled && !rdma_qp_calibration_complete_)
        calibrate_rdma_qps();
    rdma_returns_ = std::make_unique<RdmaReturnState>();
    auto& state = *rdma_returns_;
    state.groups = groups;
    state.width = width;
    state.tile = tile;
    state.group_tiles = group_tiles;
    state.element_bytes = element;
    state.chunk_bytes = chunk_bytes;
    state.timeout_ms = timeout_ms;
    try {
        if (config_.mock_mode) {
            state.host_prefix = new int32_t(0);
            state.device_prefix = reinterpret_cast<uintptr_t>(state.host_prefix);
        } else {
#if RDMA_PROXY_HAVE_CUDA
            select_cuda_device_for_thread(config_.cuda_device_id, false);
            auto check = [](cudaError_t e) {
                if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
            };
            check(cudaHostAlloc(reinterpret_cast<void**>(&state.host_prefix), sizeof(int32_t), cudaHostAllocMapped));
            void* ptr = nullptr;
            check(cudaHostGetDevicePointer(&ptr, state.host_prefix, 0));
            state.device_prefix = reinterpret_cast<uintptr_t>(ptr);
#else
            throw std::runtime_error("RDMA return publication requires CUDA");
#endif
        }
        __atomic_store_n(state.host_prefix, 0, __ATOMIC_RELEASE);
        // Register every buffer before any metadata exchange, sorted by rank so
        // multi-node pairwise TCP exchanges have the same acyclic ordering.
        std::vector<RdmaProxyNetworkReturnBuffer> sorted(buffers, buffers + count);
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.peer < b.peer; });
        int last = -1;
        for (const auto& b : sorted) {
            const auto it = std::find_if(peers_.begin(), peers_.end(), [&](const auto& p) { return p.peer_rank == b.peer; });
            if (it == peers_.end() || b.peer == last || !b.source || !b.destination)
                throw std::runtime_error("RDMA return buffer identity mismatch");
            // Dynamic callers pass full token capacity and keep the registered
            // addresses fixed. Tile strides and writes use each epoch's lengths.
            const auto send_rows = config_.router_dynamic_routing_enabled ? config_.num_tokens : it->router_x4.size();
            const auto recv_rows = config_.router_dynamic_routing_enabled ? config_.num_tokens : rdma_return_receive_rows(b.peer);
            if (b.source_rows != send_rows || b.destination_rows != recv_rows)
                throw std::runtime_error("RDMA return buffer identity/rows mismatch");
            last = b.peer;
            state.peers.emplace_back();
            auto& p = state.peers.back();
            p.peer_index = static_cast<std::size_t>(it - peers_.begin());
            const auto send_bytes = product(b.source_rows, allocation_row);
            const auto recv_bytes = product(b.destination_rows, allocation_row);
            p.source = rdma_context_.register_memory(reinterpret_cast<void*>(b.source),
                std::max(element, send_bytes), "rdma_return_source");
            p.destination = rdma_context_.register_memory(reinterpret_cast<void*>(b.destination),
                std::max(element, recv_bytes), "rdma_return_destination");
            if (rdma_context2_) {
                p.source2 = rdma_context2_->register_memory(reinterpret_cast<void*>(b.source),
                    std::max(element, send_bytes), "rdma_return_source_device2");
                p.destination2 = rdma_context2_->register_memory(reinterpret_cast<void*>(b.destination),
                    std::max(element, recv_bytes), "rdma_return_destination_device2");
            }
            if (!config_.router_dynamic_routing_enabled)
                p.chunks = return_chunks(b.source_rows, width, tile, group_tiles, element, chunk_bytes);
            for (auto& worker : it->workers)
                worker->configure_return_protocol(total_groups, config_.rdma_return_tail_nvtx_enabled ? groups : 0);
        }
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            const auto& b = sorted[i];
            auto& p = state.peers[i];
            const auto addr = std::find_if(config_.peers.begin(), config_.peers.end(),
                [&](const auto& a) { return a.node_rank == b.peer; });
            if (addr == config_.peers.end()) throw std::runtime_error("RDMA return peer address missing");
            std::ostringstream payload;
            payload << (rdma_context2_ ? "rdma_return_v2 " : "rdma_return_v1 ") << config_.node_rank << ' ' << config_.local_gpu_index << ' '
                    << width << ' ' << tile << ' ' << group_tiles << ' ' << element << ' '
                    << chunk_bytes << ' ' << config_.num_iterations << ' '
                    << b.source_rows << ' ' << b.destination_rows << ' '
                    << p.destination.addr << ' ' << p.destination.rkey << ' ' << p.destination.length;
            if (rdma_context2_) payload << ' ' << p.destination2.addr << ' '
                << p.destination2.rkey << ' ' << p.destination2.length;
            if (score_row_bytes_) payload << " scores " << score_row_bytes_;
            std::istringstream remote(connection_manager_.exchange_control_message(*addr, payload.str(), timeout_ms));
            std::string version, trailing;
            int node = -1, gpu = -1;
            std::size_t rw = 0, rt = 0, rg = 0, re = 0, rc = 0, ri = 0, rs = 0, rr = 0;
            if (!(remote >> version >> node >> gpu >> rw >> rt >> rg >> re >> rc >> ri >> rs >> rr
                         >> p.remote.addr >> p.remote.rkey >> p.remote.length) ||
                version != (rdma_context2_ ? "rdma_return_v2" : "rdma_return_v1") || node != (config_.mock_mode ? config_.node_rank : b.peer) ||
                gpu != config_.local_gpu_index || rw != width || rt != tile || rg != group_tiles ||
                re != element || rc != chunk_bytes || ri != config_.num_iterations ||
                rs != b.destination_rows || rr != b.source_rows || !p.remote.addr ||
                p.remote.length != std::max(element, product(b.source_rows, allocation_row)))
                throw std::runtime_error("RDMA return remote metadata mismatch");
            if (rdma_context2_ &&
                (!(remote >> p.remote2.addr >> p.remote2.rkey >> p.remote2.length) ||
                 p.remote2.addr != p.remote.addr || p.remote2.length != p.remote.length))
                throw std::runtime_error("RDMA return second-device metadata mismatch");
            if (score_row_bytes_) {
                std::size_t bytes;
                if (!(remote >> trailing >> bytes) || trailing != "scores" || bytes != score_row_bytes_)
                    throw std::runtime_error("RDMA score return layout mismatch");
            }
            if (remote >> trailing) throw std::runtime_error("RDMA return unexpected metadata suffix");
        }
    } catch (...) {
        release_rdma_returns();
        throw;
    }
    return state.device_prefix;
}

std::pair<uintptr_t, uintptr_t> Proxy::enable_rdma_return_receive_publication() {
    if (!initialized_ || iteration_prepared_ || !rdma_returns_ || rdma_returns_->active)
        throw std::runtime_error("configure RDMA returns before enabling receive publication, before iteration zero");
    auto& state = *rdma_returns_;
    if (!state.receive_ready) {
        state.receive_owner_flush_required = gpudirect_rdma_writes_need_owner_flush(
            config_.cuda_device_id, config_.mock_mode);
        state.receive_ready = std::make_unique<ReturnReadyPublication>(config_.cuda_device_id, config_.mock_mode);
    }
    return {state.receive_ready->host_address(), state.receive_ready->device_address()};
}

void Proxy::prepare_rdma_returns(uint64_t iteration) {
    if (!rdma_returns_) return;
    auto& state = *rdma_returns_;
    if (!state.complete || (state.active && iteration != state.iteration + 1) || (!state.active && iteration != 0))
        throw std::runtime_error("previous RDMA return iteration is not complete");
    __atomic_store_n(state.host_prefix, 0, __ATOMIC_RELEASE);
    if (state.receive_ready) state.receive_ready->reset();
    state.iteration = iteration;
    state.active = true;
    state.complete = false;
    // Rebuild group zero for the score payload on backward and remove it on the next forward.
    const bool refresh_chunks = config_.router_dynamic_routing_enabled &&
        (config_.router_delayed_backward_enabled || score_row_bytes_ ||
         !(config_.router_backward_combine_enabled && is_backward_epoch(iteration)));
    for (auto& p : state.peers) {
        p.next_group = 0;
        if (refresh_chunks) {
            const auto& peer = peers_.at(p.peer_index);
            const auto rows = peer.router_x4.size();
            if (rows > config_.num_tokens || product(product(rows, state.width), state.element_bytes) > p.remote.length)
                throw std::runtime_error("dynamic RDMA return exceeds registered capacity");
            p.chunks = return_chunks(rows, state.width, state.tile, state.group_tiles,
                                     state.element_bytes, state.chunk_bytes);
            if (score_row_bytes_ && is_backward_epoch(iteration)) {
                auto& first = p.chunks.front();
                const auto offset = product(product(config_.num_tokens, state.width), state.element_bytes);
                const auto bytes = product(rows, score_row_bytes_);
                if (offset > p.remote.length || bytes > p.remote.length - offset)
                    throw std::runtime_error("RDMA score return exceeds registered capacity");
                for (std::size_t done = 0; done < bytes;) {
                    ChunkDescriptor chunk;
                    chunk.chunk_index = first.size();
                    chunk.src_offset_bytes = chunk.dst_offset_bytes = offset + done;
                    chunk.length_bytes = std::min(state.chunk_bytes, bytes - done);
                    first.push_back(chunk);
                    done += chunk.length_bytes;
                }
            }
        }
    }
}

void Proxy::service_rdma_returns() const {
    if (!rdma_returns_ || !rdma_returns_->active || rdma_returns_->complete) return;
    auto& state = *rdma_returns_;
    const auto ready = __atomic_load_n(state.host_prefix, __ATOMIC_ACQUIRE);
    if (ready < 0 || static_cast<std::size_t>(ready) > state.groups)
        throw std::runtime_error("invalid GPU RDMA return-ready prefix");
    for (auto& p : state.peers) {
        auto& peer = peers_[p.peer_index];
        if (static_cast<std::size_t>(ready) < p.next_group)
            throw std::runtime_error("RDMA return-ready prefix regressed");
        while (p.next_group < static_cast<std::size_t>(ready)) {
            const auto sequence = state.iteration * state.groups + p.next_group;
            auto distributor = std::make_shared<DynamicChunkDistributor>(
                p.chunks[p.next_group], peer.peer_rank, peer.workers.size(),
                p.source.addr, p.source.lkey, p.remote.addr, p.remote.rkey, sequence);
            configure_distributor_memory(*distributor, peer.workers.size(),
                p.source, p.remote, p.source2, p.remote2);
            for (auto& worker : peer.workers) {
                SendTask task;
                task.distributor = distributor;
                worker->enqueue(std::move(task));
            }
            ++p.next_group;
        }
    }
    // All local combine stores precede its final outgoing prefix. The consumer also
    // waits on the kernel's end event. Coalesce earlier arrivals into the first write.
    if (!state.receive_ready || static_cast<std::size_t>(ready) != state.groups) return;
    const auto published = state.receive_ready->host_value();
    if (published == ready) return;
    const uint64_t base = state.iteration * state.groups;
    uint64_t received = base + state.groups;
    for (const auto& p : state.peers)
        for (const auto& worker : peers_[p.peer_index].workers)
            received = std::min(received, worker->return_recv_markers());
    if (received > base + static_cast<uint64_t>(published)) {
        // The ordered end marker covers all writes on its QP, including an empty group.
        // Establish visibility to the owning GPU before its resident kernel can observe the flag.
        if (state.receive_owner_flush_required)
            flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
        state.receive_ready->publish(static_cast<int32_t>(received - base));
    }
}

void Proxy::finish_rdma_returns() const {
    // run_iteration drains outgoing/incoming forwarding and its notifications
    // before this point. Even a rank with no local expert work can owe peers
    // the data that lets their resident up-GEMMs finish.
    if (!rdma_returns_) return;
    auto& state = *rdma_returns_;
    if (config_.rdma_return_tail_nvtx_enabled) mark_iteration("meon/return_tail/coordinator_wait_enter", state.iteration);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(state.timeout_ms);
    const auto expected = (state.iteration + 1) * state.groups;
    for (;;) {
        cuda_buffers_.check_early_up_cancelled();
        cuda_buffers_.check_down_metadata_error();
        service_rdma_returns();
        check_forwarding_error();
        // A final CQ marker may have arrived just after service_rdma_returns sampled it.
        bool complete = !state.receive_ready ||
            static_cast<std::size_t>(state.receive_ready->host_value()) == state.groups;
        for (auto& p : state.peers) {
            if (p.next_group != state.groups) complete = false;
            for (const auto& worker : peers_[p.peer_index].workers) {
                if (worker->post_errors() || worker->cq_errors())
                    throw std::runtime_error("RDMA return worker failure: " + worker->last_error());
                if (worker->return_send_markers() != expected || worker->return_recv_markers() != expected)
                    complete = false;
            }
        }
        if (complete) break;
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("RDMA returns timed out");
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    if (config_.rdma_return_tail_nvtx_enabled) mark_iteration("meon/return_tail/all_markers", state.iteration);
    if (state.receive_ready)
        state.receive_ready->drain();
    else if (gpudirect_rdma_writes_need_owner_flush(config_.cuda_device_id, config_.mock_mode))
        flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
    state.complete = true;
    if (config_.rdma_return_tail_nvtx_enabled) mark_iteration("meon/return_tail/receive_visible", state.iteration);
}

void Proxy::check_rdma_return(int peer, const std::string& sent, const std::string& received) const {
    if (!rdma_returns_ || !rdma_returns_->active || !rdma_returns_->complete ||
        sent.size() != 64 || received.size() != 64)
        throw std::runtime_error("invalid RDMA return checksum check");
    const auto addr = std::find_if(config_.peers.begin(), config_.peers.end(),
        [&](const auto& a) { return a.node_rank == peer; });
    if (addr == config_.peers.end()) throw std::runtime_error("RDMA return checksum peer missing");
    const auto prefix = "rdma_return_check " + std::to_string(rdma_returns_->iteration) + " ";
    const auto remote = connection_manager_.exchange_control_message(*addr, prefix + sent + " " + received,
                                                                     rdma_returns_->timeout_ms);
    if (remote != prefix + received + " " + sent)
        throw std::runtime_error("RDMA return SHA256 mismatch");
}

void Proxy::release_rdma_returns() {
    if (!rdma_returns_) return;
    for (auto& p : rdma_returns_->peers) {
        if (p.source.addr) rdma_context_.deregister_memory(p.source);
        if (p.destination.addr) rdma_context_.deregister_memory(p.destination);
        if (rdma_context2_) {
            if (p.source2.addr) rdma_context2_->deregister_memory(p.source2);
            if (p.destination2.addr) rdma_context2_->deregister_memory(p.destination2);
        }
    }
    if (config_.mock_mode) delete rdma_returns_->host_prefix;
#if RDMA_PROXY_HAVE_CUDA
    else if (rdma_returns_->host_prefix) cudaFreeHost(rdma_returns_->host_prefix);
#endif
    rdma_returns_.reset();
}
} // namespace rdma_proxy
