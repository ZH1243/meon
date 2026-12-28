#include "proxy.hpp"
#include "../../benchmarks/router_metadata_exchange2/epoch_barrier.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace rdma_proxy {

// Exercise peer setup and the actual start/done entry points without GPU memory or QPs.
struct IterationBarrierTestAccess {
    static void ready(Proxy& proxy) {
        const auto& address = proxy.config_.peers.at(0);
        auto& peer = proxy.peers_.emplace_back();
        peer.peer_rank = address.node_rank;
        peer.remote_gpu_index = proxy.config_.local_gpu_index;
        proxy.synchronize_peer_ready(address, peer);
    }
    static IterationControlChannel* channel(Proxy& proxy) {
        return proxy.peers_.at(0).iteration_control.get();
    }
    static void phase(Proxy& proxy, bool start, uint64_t iteration) {
        if (start) proxy.synchronize_iteration_start(iteration);
        else proxy.synchronize_iteration(iteration);
    }
    static void before_metadata(Proxy& proxy, uint64_t iteration) {
        proxy.initialized_ = true;
        if (iteration) proxy.routing_iteration_ = iteration - 1;
        proxy.completed_routing_iterations_ = iteration;
    }
    static void reserve_first(Proxy& proxy) { proxy.benchmark_compute_reserved_ = true; }
    static void map_local(Proxy& proxy) {
        proxy.initialize_local_iteration_sync();
        proxy.initialized_ = true;
    }
    static bool has_vote_storage(const Proxy& proxy) { return proxy.training_vote_slots_ != nullptr; }
    static void arm_forward_done(Proxy& proxy, uint64_t generation, uint64_t epoch) {
        proxy.iteration_prepared_ = true;
        proxy.prepared_iteration_ = generation;
        proxy.transport_route_ = generation;
        proxy.transport_epoch_ = epoch;
        proxy.payload_state_ = Proxy::PayloadState::ReadyForDone;
        proxy.dynamic_payload_active_ = true;
    }
    static void arm_borrowed_forward(Proxy& proxy, uint64_t iteration) {
        arm_forward_done(proxy, iteration, iteration);
        proxy.routing_iteration_ = iteration;
        proxy.benchmark_expert_lists_borrowed_ = true;
    }
    static bool retired(const Proxy& proxy) {
        auto reader = proxy.lock_forwarding_routes();
        return !proxy.benchmark_expert_lists_borrowed_ && !proxy.dynamic_payload_active_;
    }
    static bool saved_successfully(const Proxy& proxy) {
        return proxy.payload_state_ == Proxy::PayloadState::ForwardDone && !proxy.dynamic_payload_active_;
    }
    static bool failed(const Proxy& proxy) { return proxy.payload_state_ == Proxy::PayloadState::Failed; }
};

} // namespace rdma_proxy

namespace {
using namespace rdma_proxy;
using Access = IterationBarrierTestAccess;
constexpr uint64_t timeout_ms = 2000;

ProxyConfig endpoint(int rank, uint16_t port) {
    ProxyConfig config;
    config.node_rank = rank;
    config.num_nodes = 2;
    config.num_gpus_per_node = 1;
    config.mock_mode = false;
    config.listen_port = port;
    config.completion_timeout_ms = timeout_ms;
    config.peers.push_back({1 - rank, "::1", port});
    return config;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void negotiate(Proxy& client, Proxy& server) {
    auto ready = std::async(std::launch::async, [&] { Access::ready(server); });
    Access::ready(client);
    ready.get();
    require(Access::channel(client) && Access::channel(server), "peers did not negotiate a persistent channel");
}

std::string marker(bool start, int rank, uint64_t iteration) {
    return std::string(start ? "iteration_start" : "iteration_done") +
           " rank=" + std::to_string(rank) + " gpu=0 iteration=" + std::to_string(iteration);
}

void check_repeated_barriers(uint16_t port) {
    auto a = endpoint(0, port), b = endpoint(1, port);
    Proxy client(a), server(b);
    negotiate(client, server);
    ConnectionManager left(a), right(b);
    for (uint64_t iteration = 0; iteration < 3; ++iteration) {
        for (bool start : {true, false}) {
            auto waiting = std::async(std::launch::async, [&] { Access::phase(server, start, iteration); });
            Access::phase(client, start, iteration);
            waiting.get();
        }
        // Optional RDMA return checks still perform a one-shot exchange on this port.
        auto checksum = std::async(std::launch::async, [&] {
            return right.exchange_control_message(b.peers.front(), "rdma_return_check right", timeout_ms);
        });
        require(left.exchange_control_message(a.peers.front(), "rdma_return_check left", timeout_ms) ==
                "rdma_return_check right", "server control port was unavailable after the barrier");
        require(checksum.get() == "rdma_return_check left", "one-shot exchange was consumed by a barrier");
    }
}

void check_backward_barrier(uint16_t port) {
    auto a = endpoint(0, port), b = endpoint(1, port);
    a.router_backward_dispatch_enabled = b.router_backward_dispatch_enabled = true;
    {
        Proxy client(a), server(b);
        negotiate(client, server);
        auto peer = std::async(std::launch::async, [&] {
            return Access::channel(server)->exchange("backward_start rank=1 gpu=0 iteration=3", timeout_ms);
        });
        Access::phase(client, true, 3);
        require(peer.get() == "backward_start rank=0 gpu=0 iteration=3", "incorrect backward start marker");
    }
    const auto rejected = [](Proxy& endpoint) {
        try { Access::ready(endpoint); }
        catch (const std::runtime_error& e) { return std::string(e.what()).find("differs across") != std::string::npos; }
        return false;
    };
    for (bool combine : {false, true}) {
        b.router_backward_dispatch_enabled = combine;
        a.router_backward_combine_enabled = combine;
        Proxy client(a), server(b);
        auto peer = std::async(std::launch::async, [&] { return rejected(server); });
        require(rejected(client) && peer.get(), "different backward policies negotiated successfully");
    }
}

void check_legacy_peer(int updated_rank, uint16_t port) {
    const int old_rank = 1 - updated_rank;
    Proxy updated(endpoint(updated_rank, port));
    const auto old = endpoint(old_rank, port);
    ConnectionManager legacy(old);
    auto legacy_peer = std::async(std::launch::async, [&] {
        const auto exchange = [&](const std::string& message) {
            return legacy.exchange_control_message(old.peers.front(), message, timeout_ms);
        };
        const auto ready = exchange("peer_ready rank=" + std::to_string(old_rank) +
                                    " gpu=0 peer_rank=" + std::to_string(updated_rank) + " remote_gpu=0");
        require(ready.find(" iteration_control_v1") != std::string::npos, "updated peer omitted its capability");
        for (uint64_t iteration = 0; iteration < 2; ++iteration)
            for (bool start : {true, false})
                require(exchange(marker(start, old_rank, iteration)) == marker(start, updated_rank, iteration),
                        "iteration barrier was incompatible with the legacy peer");
    });
    Access::ready(updated);
    require(!Access::channel(updated), "upgraded a legacy peer");
    for (uint64_t iteration = 0; iteration < 2; ++iteration)
        for (bool start : {true, false}) Access::phase(updated, start, iteration);
    legacy_peer.get();
}

enum class MetadataGate { PeerMarker, CallAgreement, FixedOrder };

void check_metadata_launch_with_late_peer(uint16_t port, MetadataGate gate) {
    constexpr int gpus = 8, world = 2 * gpus;
    const bool call_agreement = gate == MetadataGate::CallAgreement;
    const bool fixed_order = gate == MetadataGate::FixedOrder;
    std::array<std::unique_ptr<Proxy>, world> ranks;
    std::array<std::atomic<uint64_t>, world> launch_arrivals;
    for (int rank = 0; rank < world; ++rank) {
        auto config = endpoint(rank / gpus, port);
        config.num_gpus_per_node = gpus;
        config.local_gpu_index = rank % gpus;
        config.router_dynamic_routing_enabled = config.router_benchmark_metadata_enabled = true;
        config.router_call_agreement_enabled = call_agreement;
        config.local_iteration_sync_run_id = "metadata-votes-" + std::to_string(port);
        config.num_iterations = 3;
        ranks[rank] = std::make_unique<Proxy>(config);
        if (call_agreement || fixed_order) Access::map_local(*ranks[rank]);
        launch_arrivals[rank].store(0);
    }
    for (int gpu = 0; gpu < gpus; ++gpu) negotiate(*ranks[gpu], *ranks[gpus + gpu]);

    for (uint64_t iteration = 0; iteration < 3; ++iteration) {
        if (fixed_order) {
            for (auto& rank : ranks) {
                if (!iteration) Access::reserve_first(*rank);
                rank->check_benchmark_metadata_ready(iteration);
                Access::arm_borrowed_forward(*rank, iteration);
            }
        }
        const int late = iteration % 2 == 0 ? world - 1 : 0;
        const auto sequence = iteration + 1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        auto pause = [&] {
            require(std::chrono::steady_clock::now() < deadline, "metadata launch barrier timed out");
            std::this_thread::yield();
        };
        auto submit = [&](int rank) {
            auto& proxy = *ranks[rank];
            if (fixed_order) {
                proxy.complete_iteration_step(iteration, /*retire_before_done=*/true);
                return;
            }
            Access::before_metadata(proxy, iteration);
            if (iteration == 0) {
                bool rejected = false;
                try {
                    if (call_agreement) proxy.check_benchmark_metadata_ready(0);
                    else proxy.exchange_benchmark_metadata_ready(0);
                } catch (const std::runtime_error& e) {
                    rejected = std::string(e.what()).find("reserved compute") != std::string::npos;
                }
                require(rejected, "accepted first metadata marker without compute reservation");
                Access::reserve_first(proxy);
            }
            if (call_agreement) {
                // No metadata marker or launch barrier. A single late reader
                // on either node must still hold every graph until it votes.
                proxy.check_benchmark_metadata_ready(iteration);
                launch_arrivals[rank].store(sequence);
                require(proxy.training_vote(RDMA_PROXY_TRAINING_FORWARD, iteration, iteration, false) ==
                            RDMA_PROXY_TRAINING_PROCEED, "metadata call agreement failed");
                return;
            }
            proxy.exchange_benchmark_metadata_ready(iteration);
            // The metadata worker publishes this sequence before its graph can write.
            launch_arrivals[rank].store(sequence);
            const int base = rank / gpus * gpus;
            rme2::wait_epoch_all(gpus, sequence, [&](int gpu) { return launch_arrivals[base + gpu].load(); }, pause);
        };
        std::array<std::future<void>, world> launches;
        for (int rank = 0; rank < world; ++rank)
            if (rank != late) launches[rank] = std::async(std::launch::async, submit, rank);
        for (int rank = 0; rank < world; ++rank) {
            if (fixed_order) {
                // Even the late rank's TCP peer must retire before waiting
                // for its reply. No rank may then reuse a record until all do.
                if (rank != late) while (!Access::retired(*ranks[rank])) pause();
            } else if (call_agreement ? rank != late : rank % gpus != late % gpus) {
                // With separate peer markers the late rank's peer cannot reach the local gate.
                while (launch_arrivals[rank].load() < sequence) pause();
            }
        }
        for (auto& launch : launches)
            if (launch.valid())
                require(launch.wait_for(std::chrono::seconds(0)) == std::future_status::timeout,
                        "a node launched metadata while the opposite node still held a route");
        submit(late);
        for (auto& launch : launches) if (launch.valid()) launch.get();
        if (gate != MetadataGate::PeerMarker) continue;
        bool duplicate = false;
        try { ranks.front()->exchange_benchmark_metadata_ready(iteration); }
        catch (const std::runtime_error& e) { duplicate = std::string(e.what()).find("already exchanged") != std::string::npos; }
        require(duplicate, "accepted a duplicate metadata marker");
    }
}

void check_vote_layout_compatibility(uint16_t port, bool ProxyConfig::*vote_option) {
    for (bool new_creator : {false, true}) {
        auto c = endpoint(0, port);
        c.num_gpus_per_node = 2;
        c.local_iteration_sync_enabled = true;
        c.local_iteration_sync_run_id = "training-layout-" + std::to_string(port);
        c.*vote_option = new_creator;
        Proxy first(c);
        Access::map_local(first);
        c.local_gpu_index = 1;
        c.*vote_option = !new_creator;
        Proxy second(c);
        Access::map_local(second);
        require(Access::has_vote_storage(first) == new_creator && !Access::has_vote_storage(second),
                "optional training trailer broke mapping of the legacy prefix");
    }
}

enum class VoteScenario { Save, Disconnect, Epoch, ForwardOnly, ForwardOnlyFinish };

void check_call_votes(uint16_t port, VoteScenario scenario) {
    constexpr int gpus = 8, world = 2 * gpus;
    const bool delayed = scenario != VoteScenario::ForwardOnly && scenario != VoteScenario::ForwardOnlyFinish;
    const auto open_ranks = [&] {
        std::array<std::unique_ptr<Proxy>, world> ranks;
        for (int rank = 0; rank < world; ++rank) {
            auto c = endpoint(rank / gpus, port);
            c.num_gpus_per_node = gpus;
            c.local_gpu_index = rank % gpus;
            c.local_iteration_sync_run_id = "training-votes-" + std::to_string(port);
            c.num_iterations = 4;
            c.router_dynamic_routing_enabled = true;
            c.router_backward_dispatch_enabled = c.router_delayed_backward_enabled = delayed;
            c.router_call_agreement_enabled = !delayed;
            ranks[rank] = std::make_unique<Proxy>(c);
            Access::map_local(*ranks[rank]);
            require(!ranks[rank]->training_vote_available(), "advertised training votes without a peer channel");
        }
        for (int gpu = 0; gpu < gpus; ++gpu) negotiate(*ranks[gpu], *ranks[gpus + gpu]);
        return ranks;
    };
    auto ranks = open_ranks();

    std::array<std::future<void>, world> participants;
    for (int rank = 0; rank < world; ++rank) participants[rank] = std::async(std::launch::async, [&, rank] {
        auto& p = *ranks[rank];
        require(p.training_vote_available(), "training vote unavailable after setup");
        const auto vote = [&](uint32_t call, uint64_t op, uint64_t gen, bool failed, int expected) {
            require(p.training_vote(call, op, gen, failed) == expected, "different global call decision");
        };
        if (scenario == VoteScenario::ForwardOnly) {
            // A rejected request consumes a vote round but leaves forward zero available.
            vote(RDMA_PROXY_TRAINING_FORWARD, 0, 0, rank == 13, RDMA_PROXY_TRAINING_DIAGNOSE);
            vote(RDMA_PROXY_TRAINING_FORWARD, 0, rank % gpus == 1 ? 1 : 0, false, RDMA_PROXY_TRAINING_DIAGNOSE);
            vote(RDMA_PROXY_TRAINING_SAVED_FORWARD, 0, 0, false, RDMA_PROXY_TRAINING_DIAGNOSE);
            vote(RDMA_PROXY_TRAINING_BACKWARD, 0, 0, false, RDMA_PROXY_TRAINING_DIAGNOSE);
            for (uint64_t i = 0; i < 3; ++i) {
                vote(RDMA_PROXY_TRAINING_FORWARD, i, i, false, RDMA_PROXY_TRAINING_PROCEED);
                Access::phase(p, true, i);
                Access::arm_forward_done(p, i, i);
                p.complete_iteration_step(i); // Ordinary iteration_done shares the TCP channel with admission.
            }
            vote(rank == 14 ? RDMA_PROXY_TRAINING_CLOSE : RDMA_PROXY_TRAINING_FORWARD,
                 3, 3, false, RDMA_PROXY_TRAINING_CLOSE_ALL);
            return;
        }
        if (scenario != VoteScenario::Save) {
            uint32_t call = RDMA_PROXY_TRAINING_FORWARD;
            if (scenario == VoteScenario::Epoch || scenario == VoteScenario::ForwardOnlyFinish) {
                const uint64_t epoch = delayed ? 6 + (rank % gpus == 1) : 0;
                Access::arm_forward_done(p, 0, epoch);
                call = RDMA_PROXY_TRAINING_FINISH_SAVED;
            } else if (rank == 9) Access::channel(p)->close();
            try { p.training_vote(call, 0, 0, false); }
            catch (const std::runtime_error&) {
                require(Access::failed(p), "broken protocol left an active training control");
                return;
            }
            throw std::runtime_error("a rank proceeded after a transport failure or epoch mismatch");
        }
        const auto op = (uint64_t{1} << 40) + 7;
        vote(RDMA_PROXY_TRAINING_SAVED_FORWARD, op, 10, false, RDMA_PROXY_TRAINING_PROCEED);
        Access::arm_forward_done(p, 10, 27);
        vote(RDMA_PROXY_TRAINING_FINISH_SAVED, 0, 10, false, RDMA_PROXY_TRAINING_PROCEED);
        require(Access::saved_successfully(p), "successful save did not complete forward_done");
        // Each TCP pair agrees internally. Only comparison across local slots detects the mismatch.
        vote(RDMA_PROXY_TRAINING_BACKWARD, op + 1, rank % gpus ? 10 : 9, false, RDMA_PROXY_TRAINING_DIAGNOSE);
        vote(RDMA_PROXY_TRAINING_BACKWARD, op + (rank == 9), 10, false, RDMA_PROXY_TRAINING_DIAGNOSE);
        vote(rank == 1 ? RDMA_PROXY_TRAINING_FORWARD : RDMA_PROXY_TRAINING_SAVED_FORWARD,
             op + 1, 11, false, RDMA_PROXY_TRAINING_DIAGNOSE);
        vote(RDMA_PROXY_TRAINING_BACKWARD, op + 1, 10, rank == 13, RDMA_PROXY_TRAINING_DIAGNOSE);
        // Consecutive attempts progress independently on each rank, with no test barrier between them.
        for (int i = 0; i < 32; ++i)
            vote(RDMA_PROXY_TRAINING_BACKWARD, op + 1 + i, 10, false, RDMA_PROXY_TRAINING_PROCEED);
        vote(rank == 14 ? RDMA_PROXY_TRAINING_CLOSE : RDMA_PROXY_TRAINING_BACKWARD,
             op + 33, 10, rank == 2, RDMA_PROXY_TRAINING_CLOSE_ALL);
        Access::arm_forward_done(p, 11, 42);
        vote(RDMA_PROXY_TRAINING_FINISH_SAVED, 0, 11, rank == 7, RDMA_PROXY_TRAINING_DIAGNOSE);
        require(Access::failed(p), "failed save permitted forward storage reuse");
    });
    for (auto& p : participants) p.get();
    if (scenario == VoteScenario::Disconnect) {
        // Reopen the same named regions after an aborted run, before unlink.
        auto restarted = open_ranks();
        for (int rank = 0; rank < world; ++rank) participants[rank] = std::async(std::launch::async, [&, rank] {
            require(restarted[rank]->training_vote(RDMA_PROXY_TRAINING_FORWARD, 0, 0, false) ==
                    RDMA_PROXY_TRAINING_PROCEED, "new session inherited stale votes or cancellation");
        });
        for (auto& p : participants) p.get();
    }
}

void check_invalid_marker(uint16_t port, const std::string& wrong) {
    Proxy client(endpoint(0, port)), server(endpoint(1, port));
    negotiate(client, server);
    auto response = std::async(std::launch::async, [&] {
        return Access::channel(server)->exchange(wrong, timeout_ms);
    });
    bool rejected = false;
    try { Access::phase(client, true, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    require(response.get() == marker(true, 0, 1), "peer did not receive the expected barrier request");
    require(rejected, "mismatched barrier marker allowed the proxy to continue");

    // A malformed marker is terminal. Even a valid next response cannot release this epoch.
    auto retry = std::async(std::launch::async, [&] {
        try { Access::phase(server, true, 1); }
        catch (const std::runtime_error&) { return true; }
        return false;
    });
    rejected = false;
    try { Access::phase(client, true, 1); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected && retry.get(), "a failed stream was reused after a protocol mismatch");
}
} // namespace

void test_proxy_iteration_barrier(uint16_t port) {
    check_repeated_barriers(port);
    check_backward_barrier(port);
    for (auto gate : {MetadataGate::PeerMarker, MetadataGate::CallAgreement, MetadataGate::FixedOrder})
        check_metadata_launch_with_late_peer(port, gate);
    check_vote_layout_compatibility(port, &ProxyConfig::router_delayed_backward_enabled);
    check_vote_layout_compatibility(port, &ProxyConfig::router_call_agreement_enabled);
    for (auto scenario : {VoteScenario::Save, VoteScenario::Disconnect, VoteScenario::Epoch,
                          VoteScenario::ForwardOnly, VoteScenario::ForwardOnlyFinish})
        check_call_votes(port, scenario);
    check_legacy_peer(0, port);
    check_legacy_peer(1, port);
    check_invalid_marker(port, "iteration_done rank=1 gpu=0 iteration=1");
    check_invalid_marker(port, "iteration_start rank=1 gpu=0 iteration=10");
    check_invalid_marker(port, "iteration_start rank=0 gpu=0 iteration=1");
    check_invalid_marker(port, "iteration_start rank=1 gpu=1 iteration=1");
}
