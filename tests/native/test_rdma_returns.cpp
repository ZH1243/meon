#include "proxy.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace rdma_proxy {
struct RdmaReturnsTestAccess {
    static void require(bool value, const char* message) {
        if (!value) throw std::runtime_error(message);
    }
    static void connect_loopback_qps(Proxy& proxy, Proxy::PeerState& peer, int count) {
        for (int q = 0; q < count; ++q) {
            auto qp = std::make_unique<RdmaQueuePair>(proxy.qp_context(q), proxy.qp_config(q), peer.peer_rank, q);
            qp->connect(qp->local_info());
            auto worker = std::make_unique<QPWorker>(*qp, 16, 2);
            worker->configure_expected_chunks(1);
            worker->post_initial_receives(128);
            worker->start();
            peer.qps.push_back(std::move(qp));
            peer.workers.push_back(std::move(worker));
        }
    }
    static void staggered_receive_markers() {
        ProxyConfig config;
        config.mock_mode = true;
        config.num_qps_per_peer = 2;
        Proxy proxy(config);
        proxy.rdma_context_.initialize();
        proxy.initialized_ = true;
        proxy.peers_.emplace_back();
        auto& peer = proxy.peers_.front();
        peer.peer_rank = 1;
        connect_loopback_qps(proxy, peer, 2);
        proxy.rdma_returns_ = std::make_unique<Proxy::RdmaReturnState>();
        auto& state = *proxy.rdma_returns_;
        state.groups = 3;
        state.host_prefix = new int32_t(0);
        state.peers.emplace_back();
        for (auto& worker : peer.workers) worker->configure_return_protocol(3);
        const auto flags = proxy.enable_rdma_return_receive_publication();
        proxy.prepare_rdma_returns(0);
        auto receive = [&](int qp, unsigned group) {
            // Model the remote sender independently of local return send completions.
            peer.qps[qp]->post_send_with_immediate(1, kReturnImmediateBit | kReturnMarkerBit | group);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (peer.workers[qp]->return_recv_markers() < group + 1) {
                require(std::chrono::steady_clock::now() < deadline, "missing injected receive marker");
                std::this_thread::yield();
            }
        };
        auto check = [&](int expected) {
            proxy.service_rdma_returns();
            for (auto address : {flags.first, flags.second})
                require(__atomic_load_n(reinterpret_cast<int32_t*>(address), __ATOMIC_ACQUIRE) == expected,
                        "wrong incoming RDMA prefix");
        };
        receive(0, 0);
        receive(1, 0);
        receive(1, 1);
        check(0); // The local producer is still running.
        state.peers.front().next_group = 3; // Local sends have been queued and can remain in flight.
        __atomic_store_n(state.host_prefix, 3, __ATOMIC_RELEASE);
        check(1);
        receive(1, 2);
        check(1);
        receive(0, 1);
        check(2);
        receive(0, 2);
        check(3);
        for (const auto& worker : peer.workers)
            require(worker->return_send_markers() == 0, "receive publication depended on a send marker");
    }
    static void failed_map_with_no_local_expert_work() {
        ProxyConfig config;
        config.mock_mode = config.router_routing_enabled = config.router_dynamic_routing_enabled = true;
        config.router_local_input_staging_enabled = config.nvlink_forwarding_enabled = true;
        config.nvlink_forward_completion_notifications_enabled = true;
        config.num_nodes = config.num_gpus_per_node = config.router_num_experts = config.router_top_k = 1;
        config.num_tokens = 2;
        config.token_dimension = config.expert_gemm_dimension = config.expert_gemm_n_tile = 1;
        int32_t maps[8]{}, duplicate_tokens[]{1, 1};
        Proxy proxy(config);
        auto& buffers = proxy.cuda_buffers_;
        buffers.initialize();
        RouterExpertMetadata empty;
        empty.source_node_rank = empty.source_gpu_index = empty.destination_node_rank = empty.destination_gpu_index = 0;
        empty.num_nodes = empty.num_gpus_per_node = empty.num_experts = empty.experts_per_gpu = 1;
        empty.num_tokens = config.num_tokens;
        empty.expert_offsets = {0, 0};
        buffers.install_iteration_expert_metadata({empty}, 0);
        buffers.configure_return_maps(1, true, reinterpret_cast<uintptr_t>(maps), 8);
        buffers.start_return_maps(0, {{{nullptr, 0}}, {{duplicate_tokens, 2}}});
        const auto expect_map_error = [](auto operation) {
            try {
                operation();
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("invalid original token") != std::string::npos) return;
                throw;
            }
            throw std::runtime_error("lost the asynchronous return map failure");
        };
        expect_map_error([&] { buffers.wait_return_maps(0, 1, 5000); });
        buffers.begin_router_notification_iteration(0);
        buffers.synchronize_router_notification_stream();
        require(buffers.router_computation_scheduler_state().final_ready_submitted, "zero-row gather did not finish");

        // Empty local gather can finish before this proxy forwards any peer's data.
        // Forwarding and mixed forward/return polls must still run. The return-only
        // coordinator must then report the map failure without waiting for a prefix.
        proxy.rdma_returns_ = std::make_unique<Proxy::RdmaReturnState>();
        proxy.rdma_returns_->active = true;
        proxy.rdma_returns_->complete = false;
        proxy.rdma_returns_->groups = 1;
        proxy.rdma_returns_->host_prefix = new int32_t(0);
        proxy.check_forwarding_error();
        proxy.service_rdma_returns();
        expect_map_error([&] { proxy.finish_rdma_returns(); });
    }
    static void exercise(bool empty, bool dual = false, bool dynamic = false, bool backward_combine = false,
                         bool scores = false, bool delayed = false) {
        ProxyConfig config;
        config.mock_mode = true;
        config.rdma_return_tail_nvtx_enabled = dynamic;
        config.num_nodes = 2;
        config.num_gpus_per_node = 8;
        config.num_iterations = delayed ? 3 : 2;
        config.router_routing_enabled = true;
        config.router_dynamic_routing_enabled = dynamic;
        config.router_backward_combine_enabled = config.router_backward_dispatch_enabled = backward_combine;
        config.router_delayed_backward_enabled = delayed;
        config.router_local_input_staging_enabled = true;
        config.router_num_experts = 128;
        config.router_top_k = empty ? 1 : 8;
        config.num_tokens = empty ? 0 : 64;
        config.token_dimension = 40;
        config.dtype = DataType::kFP16;
        config.peers = {PeerAddress{1, "mock", 12345}};
        // The reverse path must bypass the forward per-token scatter layout.
        config.rdma_chunk_per_token_sge_enabled = true;
        config.num_qps_per_peer = 8;
        if (dual) { config.rdma_device_name = "mock0"; config.rdma_device_name2 = "mock1"; }
        Proxy proxy(config);
        proxy.rdma_context_.initialize();
        if (dual) {
            proxy.rdma_context2_ = std::make_unique<RdmaContext>(proxy.qp_config(4));
            proxy.rdma_context2_->initialize();
        }
        proxy.router_routing_.initialize();
        proxy.initialized_ = true;
        Proxy::PeerState peer;
        peer.peer_rank = 1;
        peer.router_x4 = proxy.router_routing_.token_masks_for_node(1);
        const auto capacity = dynamic ? config.num_tokens : peer.router_x4.size();
        connect_loopback_qps(proxy, peer, 8);
        proxy.peers_.push_back(std::move(peer));
        const auto capacity_bytes = capacity * 40 * 2;
        if (scores) proxy.enable_score_returns();
        std::vector<unsigned char> source(std::max(std::size_t{2}, capacity_bytes + (scores ? capacity * 32 : 0)));
        std::vector<unsigned char> dest(source.size(), 0);
        RdmaProxyNetworkReturnBuffer buffer{1, reinterpret_cast<uintptr_t>(source.data()),
            reinterpret_cast<uintptr_t>(dest.data()), capacity, capacity};
        const auto address = proxy.configure_rdma_returns(&buffer, 1, 40, 8, 2, 2, 37, 3000);
        auto* prefix = reinterpret_cast<int32_t*>(address);
        require(!proxy.rdma_returns_->receive_ready, "receive publication enabled by default");
        auto* incoming = dynamic ? reinterpret_cast<int32_t*>(proxy.enable_rdma_return_receive_publication().second) : nullptr;
        std::vector<unsigned char> forward_source(80, 19), forward_dest(80);
        const auto phases = config.num_iterations * (backward_combine ? 2 : 1);
        for (uint64_t iteration = 0; iteration < phases; ++iteration) {
            const bool backward = backward_combine && (delayed ? iteration >= 3 : iteration % 2 != 0);
            const auto route = delayed ? (backward ? phases - iteration - 1 : iteration)
                                       : iteration / (backward_combine ? 2 : 1);
            if (delayed) {
                proxy.transport_epoch_.store(iteration);
                proxy.transport_route_.store(route);
                if (backward) proxy.selected_backward_epoch_.store(iteration);
            }
            // Reuse the same MRs and QPs for empty, full and partial routes.
            const auto rows = !dynamic || route == 1 ? capacity : (route == 0 ? 0 : capacity / 2);
            if (dynamic) proxy.peers_[0].router_x4.resize(rows);
            const auto bytes = rows * 40 * 2;
            std::fill(dest.begin(), dest.end(), 0);
            for (std::size_t i = 0; i < bytes; ++i) source[i] = 1 + (i + iteration) % 254;
            std::fill(source.begin() + capacity_bytes, source.end(), 77);
            proxy.prepare_rdma_returns(iteration);
            require(__atomic_load_n(prefix, __ATOMIC_ACQUIRE) == 0, "prefix not reset");
            if (incoming) require(__atomic_load_n(incoming, __ATOMIC_ACQUIRE) == 0, "stale receive prefix");
            auto forward = std::make_shared<DynamicChunkDistributor>(
                compute_chunks(1, 40, 2, 1, 8), 1, 8,
                reinterpret_cast<uintptr_t>(forward_source.data()), 0,
                reinterpret_cast<uintptr_t>(forward_dest.data()), 0);
            for (auto& w : proxy.peers_[0].workers) {
                SendTask task;
                task.distributor = forward;
                w->enqueue(task);
            }
            proxy.service_rdma_returns();
            require(proxy.rdma_returns_->peers[0].next_group == 0, "released unready work");
            __atomic_store_n(prefix, 4, __ATOMIC_RELEASE);
            bool rejected = false;
            try { proxy.service_rdma_returns(); } catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "accepted an out-of-range ready prefix");
            __atomic_store_n(prefix, 1, __ATOMIC_RELEASE);
            proxy.service_rdma_returns();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            for (;;) {
                bool complete = true;
                for (const auto& w : proxy.peers_[0].workers) {
                    require(!w->cq_errors() && !w->post_errors(), "worker error");
                    complete &= w->return_recv_markers() == iteration * 3 + 1;
                }
                if (complete) break;
                require(std::chrono::steady_clock::now() < deadline, "group timeout");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const auto first_bytes = rows * 16 * 2;
            require(std::equal(source.begin(), source.begin() + first_bytes, dest.begin()), "first group differs");
            require(std::all_of(dest.begin() + first_bytes, dest.begin() + capacity_bytes, [](auto b) { return b == 0; }), "unready group transferred");
            const auto score_bytes = scores && backward ? rows * 32 : 0;
            require(std::all_of(dest.begin() + capacity_bytes, dest.begin() + capacity_bytes + score_bytes,
                                [](auto b) { return b == 77; }), "marker preceded score payload");
            require(std::all_of(dest.begin() + capacity_bytes + score_bytes, dest.end(),
                                [](auto b) { return b == 0; }), "stale score transfer");
            // Skip a polled prefix and include a partial final group (5 tiles / 2).
            __atomic_store_n(prefix, 3, __ATOMIC_RELEASE);
            proxy.finish_rdma_returns();
            if (incoming) require(__atomic_load_n(incoming, __ATOMIC_ACQUIRE) == 3, "final receive prefix missing");
            require(std::equal(source.begin(), source.begin() + bytes, dest.begin()), "full payload differs");
            uint64_t sends = 0, recvs = 0;
            for (const auto& w : proxy.peers_[0].workers) {
                sends += w->send_completions();
                recvs += w->recv_completions();
                require(w->send_marker_completions() == iteration + 1 && w->recv_marker_completions() == iteration + 1,
                        "return markers polluted forward counts");
                require(w->return_send_markers() == (iteration + 1) * 3 &&
                        w->return_recv_markers() == (iteration + 1) * 3, "incomplete return epoch on a QP");
            }
            require(sends == iteration + 1 && recvs == iteration + 1, "return data polluted forward counts");
            require(forward_dest == forward_source, "forward payload differs");
        }
        // A stale marker must fail the return protocol, not count as a forward arrival.
        auto& qp = proxy.peers_[0].qps[0];
        auto& worker = proxy.peers_[0].workers[0];
        qp->post_send_with_immediate(kReturnWrIdBit | (1ULL << 63),
                                    kReturnImmediateBit | kReturnMarkerBit | 5);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!worker->cq_errors() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(worker->cq_errors() == 1, "stale return marker was accepted");
        proxy.shutdown();
    }
};
}
int main() {
    rdma_proxy::RdmaReturnsTestAccess::staggered_receive_markers();
    rdma_proxy::RdmaReturnsTestAccess::failed_map_with_no_local_expert_work();
    rdma_proxy::RdmaReturnsTestAccess::exercise(false);
    rdma_proxy::RdmaReturnsTestAccess::exercise(true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(true, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, false, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, true, true, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, true, true, true, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, true, true, true, true, true);
    rdma_proxy::RdmaReturnsTestAccess::exercise(false, false, true, true, false, true);
    std::cout << "test_rdma_returns passed\n";
}
