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

void check_metadata_launch_with_late_peer(uint16_t port) {
    constexpr int gpus = 8, world = 2 * gpus;
    std::array<std::unique_ptr<Proxy>, world> ranks;
    std::array<std::atomic<uint64_t>, world> launch_arrivals;
    for (int rank = 0; rank < world; ++rank) {
        auto config = endpoint(rank / gpus, port);
        config.num_gpus_per_node = gpus;
        config.local_gpu_index = rank % gpus;
        config.router_dynamic_routing_enabled = config.router_benchmark_metadata_enabled = true;
        config.num_iterations = 3;
        ranks[rank] = std::make_unique<Proxy>(config);
        launch_arrivals[rank].store(0);
    }
    for (int gpu = 0; gpu < gpus; ++gpu) negotiate(*ranks[gpu], *ranks[gpus + gpu]);

    for (uint64_t iteration = 0; iteration < 3; ++iteration) {
        const int late = iteration % 2 == 0 ? world - 1 : 0;
        const auto sequence = iteration + 1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        auto pause = [&] {
            require(std::chrono::steady_clock::now() < deadline, "metadata launch barrier timed out");
            std::this_thread::yield();
        };
        auto submit = [&](int rank) {
            auto& proxy = *ranks[rank];
            Access::before_metadata(proxy, iteration);
            if (iteration == 0) {
                bool rejected = false;
                try { proxy.exchange_benchmark_metadata_ready(0); }
                catch (const std::runtime_error& e) {
                    rejected = std::string(e.what()).find("reserved compute") != std::string::npos;
                }
                require(rejected, "accepted first metadata marker without compute reservation");
                Access::reserve_first(proxy);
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
        // Allow the seven independent pairs to reach their local graph gates.
        for (int rank = 0; rank < world; ++rank)
            if (rank % gpus != late % gpus)
                while (launch_arrivals[rank].load() < sequence) pause();
        for (auto& launch : launches)
            if (launch.valid())
                require(launch.wait_for(std::chrono::seconds(0)) == std::future_status::timeout,
                        "a node launched metadata while the opposite node still held a route");
        submit(late);
        for (auto& launch : launches) if (launch.valid()) launch.get();
        bool duplicate = false;
        try { ranks.front()->exchange_benchmark_metadata_ready(iteration); }
        catch (const std::runtime_error& e) { duplicate = std::string(e.what()).find("already exchanged") != std::string::npos; }
        require(duplicate, "accepted a duplicate metadata marker");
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
    check_metadata_launch_with_late_peer(port);
    check_legacy_peer(0, port);
    check_legacy_peer(1, port);
    check_invalid_marker(port, "iteration_done rank=1 gpu=0 iteration=1");
    check_invalid_marker(port, "iteration_start rank=1 gpu=0 iteration=10");
    check_invalid_marker(port, "iteration_start rank=0 gpu=0 iteration=1");
    check_invalid_marker(port, "iteration_start rank=1 gpu=1 iteration=1");
}
