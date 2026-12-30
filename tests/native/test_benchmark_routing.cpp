#include "logging.hpp"
#include "proxy.hpp"
#include "rdma_proxy_c_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <future>
#include <iterator>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>

using namespace rdma_proxy;

namespace {
struct MockStagingEvent {
    std::atomic<bool> queried{false}, ready{true};
    bool expect_warmup{false};
};
std::atomic<unsigned> setup_queries{0};
enum class FirstIteration { Eager, Reserved, FailQuery };
enum class BackwardStop { None, BeforeLastAcceptance, BeforePayload };
template<class F> void expect_error(F operation) {
    try { operation(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid benchmark routing operation");
}
}

namespace rdma_proxy {
struct BenchmarkRoutingTestAccess {
    static bool split_storage_reserved(const Proxy& proxy) {
        const auto tokens = proxy.config_.num_tokens;
        return proxy.split_benchmark_receive_.indices.capacity() >= tokens &&
               proxy.split_benchmark_receive_.next_masks.capacity() >= tokens &&
               proxy.peers_.at(0).router_x4.capacity() >= tokens &&
               proxy.local_router_next_destination_token_.capacity() >= proxy.forwarding_destinations_.size();
    }
    static void use_mock_staging_event(Proxy& proxy, bool fail_setup) {
        if (fail_setup) {
            proxy.benchmark_staging_event_ready_ = [](void*, bool) { return false; };
            return;
        }
        proxy.benchmark_staging_event_ready_ = [](void* handle, bool mock) {
            static thread_local bool warmed = false;
            // The private CudaForwardEvent has a null native handle in mock mode.
            // Every live handoff supplies its own non-null MockStagingEvent.
            if (mock && !handle) {
                if (warmed) throw std::runtime_error("submission thread warmed twice");
                warmed = true;
                ++setup_queries;
                return true;
            }
            auto& event = *static_cast<MockStagingEvent*>(handle);
            if (warmed != event.expect_warmup)
                throw std::runtime_error("live event queried on a thread with the wrong setup");
            event.queried.store(true);
            return event.ready.load();
        };
    }
    static auto hold_compute_install(Proxy& proxy) { return proxy.lock_forwarding_routes(); }
    static std::pair<uint64_t, uint64_t> forward_completions(const Proxy& proxy) {
        std::pair<uint64_t, uint64_t> counts{};
        for (const auto& worker : proxy.peers_.at(0).workers) {
            counts.first += worker->send_completions();
            counts.second += worker->send_marker_completions();
        }
        return counts;
    }
    static uint64_t completed_local_iterations(const Proxy& proxy) {
        return proxy.local_router_forwarding_completed_iterations_.load();
    }
    static void wait_for_early_send(const Proxy& proxy, uint64_t previous_markers) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (forward_completions(proxy).second == previous_markers) {
            if (std::chrono::steady_clock::now() >= until)
                throw std::runtime_error("payload dispatch waited for a late receiver");
            std::this_thread::yield();
        }
    }
    static void check_early_receive(Proxy& proxy, uint8_t* destination) {
        // Inject a write and marker through the real mock CQ before installing
        // a route. Neither may disappear during binding, even for an idle QP.
        auto& peer = proxy.peers_.at(0);
        auto& qp = *peer.qps.at(0);
        auto& worker = *peer.workers.at(0);
        const auto& base = proxy.receive_epoch_->baselines.at(0).at(0);
        const std::vector<uint8_t> source(proxy.config_.token_dimension * dtype_size(proxy.config_.dtype), 93);
        std::memset(destination, 0, source.size());
        qp.post_write_with_immediate(0, reinterpret_cast<uintptr_t>(source.data()), 0,
                                     reinterpret_cast<uintptr_t>(destination), 0, source.size(), encode_immediate(0), false);
        qp.post_send_with_immediate(uint64_t{1} << 63, encode_marker_immediate());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (worker.recv_marker_completions() == base.recv_markers) {
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("early CQ timed out");
            std::this_thread::yield();
        }
        expect_error([&] { proxy.bind_receive_chunks(peer, 0); });
        proxy.bind_receive_chunks(peer, 1);
        if (!std::equal(source.begin(), source.end(), destination) || worker.received_immediate_count(0) != 1 ||
            worker.recv_completions() != base.recvs + 1 || worker.recv_marker_completions() != base.recv_markers + 1)
            throw std::runtime_error("early RDMA write or completion was lost");
    }

    // Hold the same read lock as scatter during construction. Keep the finished
    // tables until the next route is installed to exercise the generation check.
    static std::function<void()> prepare_peer_tables_with_reader(Proxy& proxy, uint64_t iteration) {
        auto reader = proxy.lock_forwarding_routes();
        const auto& peer = proxy.peers_.at(0);
        const auto qp_counts = [&] {
            std::vector<std::vector<uint64_t>> counts;
            for (const auto& worker : peer.workers) counts.push_back(worker->received_immediate_counts());
            return counts;
        };
        const auto previous_counts = qp_counts();
        auto build = std::async(std::launch::async, [&] { return proxy.build_benchmark_peer_tables(iteration); });
        if (build.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            reader.unlock();
            throw std::runtime_error("peer table construction blocked on the scatter route reader");
        }
        auto tables = build.get();
        std::vector<std::size_t> rows;
        for (const auto& chunk : tables.receive_chunks)
            rows.insert(rows.end(), chunk.source_token_indices.begin(), chunk.source_token_indices.end());
        // In epoch one GPU 0 receives both remote tokens, in order, on its own GPU.
        if (rows != std::vector<std::size_t>{0, 1} || tables.forwarding_masks != std::vector<uint8_t>{1, 1})
            throw std::runtime_error("private peer tables lost incoming token rows or forwarding masks");
        // Epoch zero had no remote rows. Growing QP storage for epoch one must
        // leave that published route and its counter extents intact.
        if (!peer.receive_chunks.empty() || !peer.forwarding_routing_table.empty() || qp_counts() != previous_counts)
            throw std::runtime_error("peer table construction changed the published route");
        const auto* indices = proxy.split_benchmark_receive_.indices.data();
        const auto* masks = peer.router_x4.data();
        return [&proxy, tables = std::move(tables), indices, masks]() mutable {
            // Epoch two has fewer rows. Its published masks use the other buffer.
            if (proxy.split_benchmark_receive_.indices.data() != indices ||
                proxy.split_benchmark_receive_.next_masks.data() != masks)
                throw std::runtime_error("split refresh discarded the previous receive allocation");
            expect_error([&] { proxy.install_benchmark_peer_tables(std::move(tables)); });
        };
    }

    // Use the real start/done framing with mock QPs. The test controls exactly
    // when the opposite same-index GPU replies, without a listening TCP port.
    static std::unique_ptr<IterationControlChannel> attach_peer(Proxy& proxy, int& peer_fd) {
        int fds[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) throw std::runtime_error("socketpair failed");
        auto client = std::unique_ptr<IterationControlChannel>(new IterationControlChannel(fds[0], true, 1));
        auto server = std::unique_ptr<IterationControlChannel>(new IterationControlChannel(fds[1], false, 0));
        for (int fd : fds)
            if (::fcntl(fd, F_SETFL, O_NONBLOCK) < 0) throw std::runtime_error("nonblocking control socket failed");
        proxy.peers_.at(0).iteration_control = std::move(client);
        peer_fd = fds[1];
        return server;
    }
    static void detach_peer(Proxy& proxy) { proxy.peers_.at(0).iteration_control.reset(); }
};
}

namespace {
constexpr int gpus = 8, nodes = 2, experts_per_gpu = 8, tokens = 2;
constexpr int row_bytes = 16;
constexpr int combine_row_stride = nodes * tokens + 2;

struct ExpectedForward {
    std::vector<int32_t> local_x3, pooled_indices;
    std::vector<int32_t> expert_ids;
    std::vector<float> weights;
    std::array<int32_t, nodes * (tokens + 2)> inter_rows;
    std::array<int32_t, nodes * gpus * combine_row_stride> intra_rows;
};

struct Rank {
    std::array<ExpectedForward, 3> forwards;
    std::vector<std::unique_ptr<uint8_t[]>> allocations;
    uint8_t* send{};
    uint8_t* rdma_receive{};
    uint8_t* pool{};
    std::array<uint8_t*, nodes*gpus> inputs{};
    std::array<int32_t*, nodes*gpus> device_indices{};
    bool weighted{};
    MockStagingEvent staging_event;
    std::array<float*, nodes*gpus> device_weights{};
    std::array<std::array<float, tokens*experts_per_gpu>, nodes*gpus> expert_weights{};
    std::array<std::array<uint8_t, tokens*experts_per_gpu>, nodes*gpus> expert_slots{};
    std::array<float, tokens*experts_per_gpu> source_weights{};
    std::array<std::array<int32_t, experts_per_gpu+1>, nodes*gpus> offsets{};
    std::array<std::vector<int32_t>, nodes*gpus> indices;
    // Receiver-owned storage. Keep its addresses alive through retirement or
    // shutdown, including when a new install fails after accepting a view.
    std::array<int32_t, nodes + 1> source_offsets{};
    std::array<int32_t, tokens> source_x3{};
    std::array<uint8_t, tokens> source_x4{};
    std::array<int32_t, tokens * experts_per_gpu> source_r{};
    std::array<int32_t, nodes * gpus * combine_row_stride> combine_rows{};
    std::array<int32_t, nodes * (tokens + 2)> inter_rows{};
    std::array<int32_t, nodes * gpus * combine_row_stride + nodes * (tokens + 2)> packed_maps{};
    alignas(16) std::array<int64_t, 2 * nodes*gpus*tokens*experts_per_gpu> scatter_slab{};
    std::array<int64_t, nodes*gpus> scatter_counts{};
    std::unique_ptr<Proxy> proxy;

    RdmaProxyBenchmarkWeightedRouting handoff(RdmaProxyBenchmarkRouting routing) const {
        RdmaProxyBenchmarkWeightedRouting result{routing, {}, source_weights.data()};
        result.routing.struct_size = sizeof(result);
        for (int s = 0; s < nodes*gpus; ++s)
            result.source_weights[s] = routing.sources[s].count ? expert_weights[s].data() : nullptr;
        return result;
    }

    void bind_scatter(std::size_t bytes) {
        std::array<int32_t, 2 * nodes*gpus> pairs;
        std::array<uint64_t, nodes*gpus> bases;
        for (int i = 0; i < nodes*gpus; ++i) {
            pairs[2*i] = i / gpus;
            pairs[2*i + 1] = i % gpus;
            bases[i] = reinterpret_cast<uintptr_t>(inputs[i]);
        }
        RdmaProxyCpuScatterConfig scatter{sizeof(scatter), nodes*gpus, 0, tokens, row_bytes / 2, 4, 2,
            reinterpret_cast<uintptr_t>(scatter_slab.data()), pairs.data(), bases.data(), scatter_counts.data(), nullptr};
        proxy->bind_native_local_publication(1, &scatter, bytes);
    }

    template<class T>
    static std::array<uintptr_t, nodes*gpus> addresses_of(const std::array<T*, nodes*gpus>& slots) {
        std::array<uintptr_t, nodes*gpus> addresses{};
        for (int source = 0; source < nodes*gpus; ++source)
            addresses[source] = reinterpret_cast<uintptr_t>(slots[source]);
        return addresses;
    }

    void poison_expert_records() {
        for (auto& source : indices) std::fill(source.begin(), source.end(), -1);
        for (auto& source : offsets) source.fill(-1);
        for (auto& source : expert_weights) source.fill(0);
        for (auto& source : expert_slots) source.fill(0xff);
    }

    void poison_source_route() {
        source_offsets.fill(-1);
        source_x3.fill(-1);
        source_x4.fill(0);
        source_r.fill(-1);
        source_weights.fill(0);
    }
};

template<class F> void on_all_gpus(F work) {
    std::vector<std::future<void>> jobs;
    for (int gpu = 0; gpu < gpus; ++gpu)
        jobs.emplace_back(std::async(std::launch::async, work, gpu));
    for (auto& job : jobs) job.get();
}

bool borrow_source(int epoch, int gpu) {
    return (epoch == 1 && gpu % 3 == 0) || (epoch == 2 && gpu % 2 == 0);
}

void check_split_receive_copy(bool validate) {
    ProxyConfig config;
    config.num_tokens = 4;
    config.num_gpus_per_node = gpus;
    config.router_benchmark_metadata_validation_enabled = validate;
    RouterRouting route(config);
    std::array<int32_t, 4> x3{2, 0, 1, 3};
    std::array<uint8_t, 4> x4{0x80, 3, 3, 1};
    std::vector<int32_t> indices;
    std::vector<uint8_t> masks;
    const auto copy = [&](std::size_t count) {
        route.copy_split_benchmark_receive_slice(x3.data(), x4.data(), count, indices, masks);
    };
    copy(x3.size());
    const auto* index_storage = indices.data();
    const auto* mask_storage = masks.data();
    x3.back() = 0;
    x4.back() = 2;
    if (indices != std::vector<int32_t>{2, 0, 1, 3} || masks != std::vector<uint8_t>{0x80, 3, 3, 1})
        throw std::runtime_error("split receive rows or masks still reference the caller");
    if (validate) expect_error([&] { copy(4); });  // Duplicate token across masks.
    else copy(4);
    x3.back() = 3;
    x4.back() = 4;
    if (validate) expect_error([&] { copy(4); });  // Increasing mask.
    else copy(4);
    x4.back() = 1;
    expect_error([&] { copy(5); });
    expect_error([&] { route.copy_split_benchmark_receive_slice(nullptr, x4.data(), 1, indices, masks); });
    expect_error([&] { route.copy_split_benchmark_receive_slice(x3.data(), nullptr, 1, indices, masks); });
    route.copy_split_benchmark_receive_slice(nullptr, nullptr, 0, indices, masks);
    if (!indices.empty() || !masks.empty()) throw std::runtime_error("empty split route retained live rows");
    copy(2);
    copy(4);
    if (indices.data() != index_storage || masks.data() != mask_storage ||
        !std::equal(x3.begin(), x3.end(), indices.begin(), indices.end()) ||
        !std::equal(x4.begin(), x4.end(), masks.begin(), masks.end()))
        throw std::runtime_error("split receive storage was not reused across an empty route and regrowth");
}

void check_borrowed_source_views(const ProxyConfig& config) {
    // Equal token IDs across destination nodes are valid. The two slices have
    // different lengths, so incorrect offsets or a lost mask are observable.
    std::array<int32_t, nodes + 1> offsets{0, 2, 3};
    std::array<int32_t, 3> x3{1, 0, 1};
    std::array<uint8_t, 3> x4{2, 1, 4};
    std::array<int32_t, tokens * experts_per_gpu> r{};
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = static_cast<int32_t>(i);
    auto check_install = [&](bool should_reject) {
        auto borrow = [&] {
            RouterRouting route(config);
            route.borrow_benchmark_host(r.data(), offsets.data(), x3.data(), x4.data(), x3.size());
        };
        auto copy = [&] {
            RouterRouting route(config);
            route.initialize_benchmark_host(r.data(), offsets.data(), x3.data(), x4.data(), x3.size());
        };
        if (should_reject) {
            expect_error(borrow);
            expect_error(copy);
        } else {
            borrow();
            copy();
        }
    };
    const bool validate = config.router_benchmark_metadata_validation_enabled;
    offsets[1] = 3;
    check_install(true);
    offsets[1] = 2;
    x3[0] = tokens;
    check_install(true);
    x3[0] = -1;
    check_install(true);
    x3[0] = 0;
    check_install(validate); // Duplicate original token in the first node.
    x3[0] = 1;
    x4[0] = 0;
    check_install(validate);
    x4[0] = 1;
    check_install(validate); // Equal masks require increasing original token IDs.
    x4[0] = 2;
    r[0] = config.router_num_experts;
    check_install(validate);
    r[0] = 0;

    RouterRouting route(config);
    route.borrow_benchmark_host(r.data(), offsets.data(), x3.data(), x4.data(), x3.size());
    if (!route.has_borrowed_source_route() || route.original_experts_view().data() != r.data())
        throw std::runtime_error("borrowed expert IDs do not reference the receiver");
    for (int node = 0; node < nodes; ++node) {
        const auto indices = route.token_indices_view(node);
        const auto masks = route.token_masks_view(node);
        const auto first = offsets[node];
        const auto size = static_cast<std::size_t>(offsets[node + 1] - first);
        if (indices.compact_data() != x3.data() + first || masks.data() != x4.data() + first ||
            indices.size() != size || masks.size() != size)
            throw std::runtime_error("borrowed forwarding slice does not reference the receiver");
        for (std::size_t i = 0; i < size; ++i)
            if (indices[i] != static_cast<std::size_t>(x3[first + i]) || masks[i] != x4[first + i])
                throw std::runtime_error("incorrect borrowed row coordinates or mask");
    }
}

// Each token chooses all eight experts on one GPU. The mock NIC reflects
// payloads, so incoming and outgoing remote compact buffers have equal lengths.
int destination_node(int epoch, int token) {
    if (epoch == 0) return 0;
    if (epoch == 1) return 1;
    return token == 0 ? 1 : 0;
}
int destination_gpu(int epoch, int source_gpu, int source_node, bool first_reserved) {
    if (epoch == 0 && first_reserved) return (source_gpu + 1) % gpus;
    if (epoch != 2) return source_gpu;
    // Rank zero has enough work from its own staged source to publish before
    // peer traffic. The other ranks still exercise distinct remote/local masks.
    if (source_node == 0 && source_gpu == 0) return 0;
    if (source_node == 0 && source_gpu == gpus - 1) return 1;
    if (source_node == 1 && source_gpu == 1) return 1;
    if (source_node == 1 && source_gpu == 3) return 3;  // GPU 2 receives only staged rows from GPU 1.
    return (source_gpu + (source_node == 0 ? 1 : gpus - 1)) % gpus;
}
uint8_t payload_value(int epoch, int gpu, int token) {
    return static_cast<uint8_t>(epoch*40 + gpu*3 + token + 1);
}

void wait_for_staged_descriptor(const Rank& rank, int epoch, int source) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        const auto state = rank.proxy->router_computation_scheduler_state();
        if (state.iteration_initialized && state.iteration == static_cast<uint64_t>(epoch) && state.published_rows) {
            const auto& pub = rank.proxy->router_notification_publication_buffers();
            const auto* table = static_cast<const int32_t*>(pub.device_table.ptr);
            if (*static_cast<const int32_t*>(pub.device_ready_rows.ptr) <= 0)
                throw std::runtime_error("missing device gather prefix");
            for (std::size_t row = 0; row < state.published_rows; ++row) {
                const auto* ranges = table + row * pub.table_width + 2;
                for (int slot = 0; slot < nodes*gpus; ++slot)
                    if (ranges[2*slot+1] - ranges[2*slot] != (slot == source ? 1 : 0))
                        throw std::runtime_error("early gather descriptor selected the wrong staged source");
                if (rank.pool) {
                    const auto* pooled = static_cast<const int32_t*>(pub.device_pooled_table.ptr) + 4*row;
                    const auto* flat = static_cast<const int32_t*>(pub.device_pooled_a_idx.ptr);
                    if (pooled[2] != pooled[1] + 1 || flat[pooled[1]] !=
                        source * tokens + rank.indices[source].at(ranges[2*source]))
                        throw std::runtime_error("early pooled prefix preceded its flat source index");
                }
            }
            if (!std::all_of(rank.inputs[source], rank.inputs[source] + row_bytes, [&](uint8_t byte) {
                    return byte == payload_value(epoch, source, 1); }))
                throw std::runtime_error("gather prefix preceded the staged payload copy");
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("timed out waiting for staged descriptor from GPU " + std::to_string(source));
        std::this_thread::yield();
    }
}

void stage_test_gradient(Rank& rank, int gpu, int epoch, const ExpectedForward& saved) {
    // Use a distinct payload with the original token identity in every byte.
    for (int token = 0; token < tokens; ++token)
        std::memset(rank.send + token * row_bytes, payload_value(epoch, gpu, token) + 128, row_bytes);
    for (std::size_t row = 0; row < saved.local_x3.size(); ++row)
        std::memcpy(rank.inputs[gpu] + row * row_bytes, rank.send + saved.local_x3[row] * row_bytes, row_bytes);
}

// Drive the actual paired vote with eight mock peers. Leave GPU 7 unprepared
// until every other same-index pair has exchanged its vote.
std::array<uint64_t, gpus> vote_backward(std::array<Rank, gpus>& ranks, uint64_t id,
                                         uint64_t operation, uint64_t round, bool reject) {
    std::array<std::future<int32_t>, gpus> decisions;
    std::array<uint64_t, gpus> rows;
    for (int gpu = 0; gpu < gpus; ++gpu) {
        auto& proxy = *ranks[gpu].proxy;
        if (gpu == gpus - 1 && decisions[0].wait_for(std::chrono::seconds(0)) != std::future_status::timeout)
            throw std::runtime_error("backward vote released before the last receiver was ready");
        const auto before = BenchmarkRoutingTestAccess::forward_completions(proxy);
        expect_error([&] { proxy.prepare_backward_receivers(id, operation + 1); });
        stage_test_gradient(ranks[gpu], gpu, id, ranks[gpu].forwards[id % 3]);
        rows[gpu] = proxy.prepare_backward_receivers(id, operation);
        expect_error([&] { proxy.run_backward_payload(id); });
        expect_error([&] { proxy.resolve_backward_receivers(id + 1, true); });
        if (BenchmarkRoutingTestAccess::forward_completions(proxy) != before ||
            *static_cast<int32_t*>(proxy.router_notification_publication_buffers().device_ready_rows.ptr))
            throw std::runtime_error("preparation sent payload or published a gather prefix");
        int fd;
        auto peer = BenchmarkRoutingTestAccess::attach_peer(proxy, fd);
        decisions[gpu] = std::async(std::launch::async, [&, gpu] {
            return ranks[gpu].proxy->training_vote(RDMA_PROXY_TRAINING_BACKWARD, operation, id, false);
        });
        const TrainingBallot remote{operation, id + (reject && gpu == gpus - 1), RDMA_PROXY_TRAINING_BACKWARD, 0};
        const auto local = peer->exchange_training_vote(remote, round, gpus + gpu, gpu, 5000, nullptr);
        if (local.operation != operation || local.generation != id || local.call != remote.call || local.failed)
            throw std::runtime_error("backward vote lost the operation or saved ID");
    }
    for (int gpu = 0; gpu < gpus; ++gpu) {
        if (decisions[gpu].get() != (reject ? RDMA_PROXY_TRAINING_DIAGNOSE : RDMA_PROXY_TRAINING_PROCEED))
            throw std::runtime_error("wrong backward vote result");
        auto& proxy = *ranks[gpu].proxy;
        BenchmarkRoutingTestAccess::detach_peer(proxy);
        if (reject) proxy.resolve_backward_receivers(id, false);
    }
    return rows;
}

void check_gradient_rows(const std::array<Rank, gpus>& ranks, int id, bool first_reserved, bool local_only) {
    for (int source = 0; source < gpus; ++source) {
        std::array<std::size_t, nodes> row{};
        for (int token = 0; token < tokens; ++token) {
            const int node = destination_node(id, token);
            if (local_only && node != 0) continue;
            const auto& rank = ranks[destination_gpu(id, source, node, first_reserved)];
            const auto* input = rank.inputs[node*gpus + source] + row[node]++ * row_bytes;
            const auto value = static_cast<uint8_t>(payload_value(id, source, token) + 128);
            if (!std::all_of(input, input + row_bytes, [value](uint8_t b) { return b == value; }))
                throw std::runtime_error("delayed gradient reached the wrong receiver or row");
        }
    }
}

// Hold every run_backward_payload call until the local phase has retired. This
// also exercises empty phases and saved IDs different from the transport epoch.
std::array<uint64_t, gpus> release_test_gradients(std::array<Rank, gpus>& ranks, int id,
                                                 uint64_t operation, bool hold_last = false) {
    std::array<uint64_t, gpus> rows{};
    std::array<std::pair<uint64_t, uint64_t>, gpus> before;
    for (int gpu = 0; gpu < gpus; ++gpu) {
        auto& rank = ranks[gpu];
        auto& proxy = *rank.proxy;
        before[gpu] = BenchmarkRoutingTestAccess::forward_completions(proxy);
        stage_test_gradient(rank, gpu, id, rank.forwards[id % 3]);
        rows[gpu] = proxy.prepare_backward_receivers(id, operation);
        if (gpu == gpus - 1) {
            for (auto& other : ranks)
                if (BenchmarkRoutingTestAccess::completed_local_iterations(*other.proxy) != operation)
                    throw std::runtime_error("backward forwarding passed an uncommitted receiver");
            if (hold_last) return rows;
        }
        proxy.resolve_backward_receivers(id, true);
        expect_error([&] { proxy.resolve_backward_receivers(id, true); });
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (int gpu = 0; gpu < gpus; ++gpu) {
        const auto& proxy = *ranks[gpu].proxy;
        while (BenchmarkRoutingTestAccess::completed_local_iterations(proxy) < operation + 1) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("local backward forwarding waited for payload dispatch");
            std::this_thread::yield();
        }
        if (BenchmarkRoutingTestAccess::forward_completions(proxy) != before[gpu])
            throw std::runtime_error("local backward release started RDMA");
    }
    check_gradient_rows(ranks, id, /*first_reserved=*/true, /*local_only=*/true);
    return rows;
}

void dispatch_test_gradient(Rank& rank, int gpu, int epoch, const ExpectedForward& saved,
                            std::optional<uint64_t> prepared = std::nullopt, bool resolved = false) {
    // Combined admission must preserve the payload staged before route restoration.
    if (!prepared) stage_test_gradient(rank, gpu, epoch, saved);
    const auto& pub = rank.proxy->router_notification_publication_buffers();
    const auto* indices = static_cast<const int32_t*>(pub.device_pooled_a_idx.ptr);
    if (prepared && !resolved) {
        rank.proxy->resolve_backward_receivers(epoch, true);
        expect_error([&] { rank.proxy->resolve_backward_receivers(epoch, true); });
    }
    const auto entries = prepared ? *prepared : rank.proxy->prepare_backward_step(epoch);
    expect_error([&] { rank.proxy->prepare_backward_step(epoch); });
    rank.proxy->run_backward_payload(epoch);
    if (static_cast<uint64_t>(*static_cast<int32_t*>(pub.device_ready_rows.ptr)) != entries ||
        !std::equal(saved.pooled_indices.begin(), saved.pooled_indices.end(), indices))
        throw std::runtime_error("backward dispatch lost a row or changed the forward route");
    expect_error([&] { rank.proxy->run_backward_payload(epoch); });
}

void run_benchmark_iteration(Rank& rank, int gpu, int epoch, bool split_transport, bool prebound,
                             std::atomic<int>& finished_consumers, const std::function<void()>& after_install,
                             const std::function<void()>& before_staging, bool event_forwarding, bool backward,
                             bool first_reserved, bool delayed, bool save, bool retire_before_done) {
    if (delayed) rank.proxy->begin_training_forward(epoch, save);
    std::array<std::vector<int32_t>, nodes> rows;
    std::vector<int32_t> r;
    // Rotate eight positive slots per token. The remote and local GPUs with
    // the same index also get different weights.
    const auto weight = [epoch](int source, int token, int slot) {
        return (1 + (slot + token + epoch + source % gpus + 3 * (source / gpus)) % experts_per_gpu) / 36.0f;
    };
    const auto dest = destination_gpu(epoch, gpu, 0, first_reserved);
    for (int token = 0; token < tokens; ++token) {
        const auto node = destination_node(epoch, token);
        const auto first_expert = (node*gpus + dest) * experts_per_gpu;
        for (int k = 0; k < experts_per_gpu; ++k) {
            r.push_back(first_expert + k);
            rank.source_weights[token * experts_per_gpu + k] = weight(gpu, token, k);
        }
        const auto value = payload_value(epoch, gpu, token);
        if (node == 0) {
            // Only the completed external gather has the correct bytes. A
            // second native gather would overwrite them with this poison.
            std::memset(rank.inputs[gpu] + rows[0].size()*row_bytes, value, row_bytes);
            std::memset(rank.send + token*row_bytes, 0xff, row_bytes);
        } else {
            std::memset(rank.send + token*row_bytes, value, row_bytes);
        }
        rows[node].push_back(token);
    }
    std::vector<int32_t> x3 = rows[0];
    x3.insert(x3.end(), rows[1].begin(), rows[1].end());
    const auto mask = static_cast<uint8_t>(1u << ((gpu - dest + gpus) % gpus));
    std::vector<uint8_t> x4(x3.size(), mask);
    const int remote_dest = destination_gpu(epoch, gpu, 1, first_reserved);
    auto remote_rows = rows[1];
    if (epoch == 2) remote_rows = {1};  // This GPU sends token 0 and receives the remote source's token 1.
    std::vector<uint8_t> remote_masks(remote_rows.size(), 1u << ((gpu - remote_dest + gpus) % gpus));
    std::array<int32_t, nodes + 1> node_offsets{0, static_cast<int32_t>(rows[0].size()), tokens};
    auto& offsets = rank.offsets;
    auto& indices = rank.indices;
    std::array<RdmaProxyBenchmarkSource, nodes*gpus> sources;
    for (int s = 0; s < nodes*gpus; ++s) {
        offsets[s][0] = 0;
        indices[s].clear();
        const auto count = destination_gpu(epoch, s % gpus, s / gpus, first_reserved) == gpu ? rows[s/gpus].size() : 0;
        for (int expert = 0; expert < experts_per_gpu; ++expert) {
            for (std::size_t i = 0; i < count; ++i) {
                rank.expert_weights[s][indices[s].size()] = weight(s, rows[s/gpus][i], expert);
                rank.expert_slots[s][indices[s].size()] = static_cast<uint8_t>(expert);
                indices[s].push_back(static_cast<int32_t>(i));
            }
            offsets[s][expert+1] = static_cast<int32_t>(indices[s].size());
        }
        sources[s] = {offsets[s].data(), indices[s].empty() ? nullptr : indices[s].data(), indices[s].size()};
    }
    RdmaProxyBenchmarkRouting data{sizeof(data), nodes*gpus, sources.data(), remote_rows.data(),
        remote_masks.data(), remote_rows.size(), reinterpret_cast<uintptr_t>(r.data()),
        reinterpret_cast<uintptr_t>(node_offsets.data()), reinterpret_cast<uintptr_t>(x3.data()),
        reinterpret_cast<uintptr_t>(x4.data())};
    expect_error([&] { rank.proxy->prepare_routing(epoch); });
    if (!epoch) {
        expect_error([&] { rank.proxy->install_benchmark_routing(1, data); });
        auto corrupt = data;
        --corrupt.num_sources;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, corrupt); });
        corrupt = data;
        --corrupt.struct_size;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, corrupt); });
        corrupt = data;
        corrupt.remote_count = tokens + 1;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, corrupt); });
        const auto saved = offsets[gpu][1];
        offsets[gpu][1] = -1;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, data); });
        offsets[gpu][1] = saved;
    }
    RdmaProxyBenchmarkScoreRouting score_route{rank.handoff(data), {}};
    auto& extended = score_route.weighted;
    if (backward) {
        extended.routing.struct_size = sizeof(score_route);
        for (int s = 0; s < nodes*gpus; ++s)
            score_route.source_slots[s] = indices[s].empty() ? nullptr : rank.expert_slots[s].data();
    }
    if (rank.weighted && !epoch) {
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, data); });
        auto bad = score_route;
        const auto live = std::find_if(indices.begin(), indices.end(), [](const auto& list) { return !list.empty(); });
        if (live == indices.end()) throw std::runtime_error("missing nonempty source for weighted handoff test");
        bad.weighted.source_weights[live - indices.begin()] = nullptr;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, bad.weighted.routing); });
        bad = score_route;
        bad.weighted.local_weights = nullptr;
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch, bad.weighted.routing); });
        if (backward) {
            bad = score_route;
            bad.source_slots[live - indices.begin()] = nullptr;
            expect_error([&] { rank.proxy->install_benchmark_routing(epoch, bad.weighted.routing); });
            bad.weighted.routing.struct_size = sizeof(extended);
            expect_error([&] { rank.proxy->install_benchmark_routing(epoch, bad.weighted.routing); });
        }
    }
    const bool first_split = first_reserved && epoch == 0;
    const bool direct_on_all_gpus = prebound && (epoch == 2 || first_split || (delayed && epoch >= 3));
    const bool borrowed_source = borrow_source(epoch, gpu) || direct_on_all_gpus;
    // The eager first route copies the handoff. Reserved first routes and all
    // later generations borrow the producer storage with explicit retirement.
    if (epoch == 0 && !first_split) {
        rank.proxy->install_benchmark_routing(epoch, extended.routing);
        rank.source_weights.fill(0);
        expect_error([&] { rank.proxy->retire_borrowed_benchmark_routing(epoch); });
    } else {
        if (borrowed_source || epoch == 2 || gpu % 2 == 0) {
            // The new installer consumes only the outgoing host snapshot. The
            // device fields are deliberately unusable, including in mock mode.
            extended.routing.device_r = extended.routing.device_node_offsets = 0;
            extended.routing.device_x3 = extended.routing.device_x4 = 0;
            rank.source_offsets = node_offsets;
            std::copy(x3.begin(), x3.end(), rank.source_x3.begin());
            std::copy(x4.begin(), x4.end(), rank.source_x4.begin());
            std::copy(r.begin(), r.end(), rank.source_r.begin());
            RdmaProxyBenchmarkHostRoute host{sizeof(host), nodes + 1, x3.size(), r.size(),
                rank.source_offsets.data(), rank.source_x3.data(), rank.source_x4.data(), rank.source_r.data()};
            auto install = [&](const RdmaProxyBenchmarkHostRoute& source) {
                if (borrowed_source)
                    rank.proxy->install_borrowed_benchmark_route_views(epoch, extended.routing, source);
                else
                    rank.proxy->install_borrowed_benchmark_routing(epoch, extended.routing, &source);
            };
            auto reject = [&](const RdmaProxyBenchmarkHostRoute& bad) {
                expect_error([&] { install(bad); });
            };
            auto bad = host;
            --bad.struct_size;
            reject(bad);
            bad = host;
            --bad.node_offset_count;
            reject(bad);
            bad = host;
            --bad.packed_count;
            reject(bad);
            bad = host;
            --bad.assignment_count;
            reject(bad);
            bad = host;
            bad.r = nullptr;
            reject(bad);
            const int32_t saved = rank.source_x3[0];
            rank.source_x3[0] = tokens;
            reject(host);
            rank.source_x3[0] = saved;
            if (gpu == 0 || direct_on_all_gpus) {
                // Simulate exchange delivery to the device. Keep one weighted
                // rank on the older index-only handoff to exercise host upload.
                const bool direct_weights = rank.weighted && gpu != 5;
                for (int s = 0; s < nodes*gpus; ++s) {
                    std::fill_n(rank.device_indices[s], tokens * experts_per_gpu, -7);
                    std::copy(indices[s].begin(), indices[s].end(), rank.device_indices[s]);
                    if (direct_weights) {
                        std::fill_n(rank.device_weights[s], tokens * experts_per_gpu, -7.f);
                        std::copy_n(rank.expert_weights[s].begin(), indices[s].size(), rank.device_weights[s]);
                    }
                }
                auto addresses = Rank::addresses_of(rank.device_indices);
                auto weight_addresses = Rank::addresses_of(rank.device_weights);
                RdmaProxyBenchmarkDeviceWeights slots{{sizeof(RdmaProxyBenchmarkDeviceIndices), nodes*gpus,
                    tokens*experts_per_gpu, addresses.data()}, weight_addresses.data()};
                auto& views = slots.device_indices;
                auto mode = split_transport ? BenchmarkInstall::ForCompute : BenchmarkInstall::Synchronous;
                if (prebound && (gpu != 5 || first_reserved)) mode = BenchmarkInstall::BeforeStaging;
                const auto direct_install = [&](const RdmaProxyBenchmarkDeviceIndices& views) {
                    rank.proxy->install_borrowed_benchmark_route_views(epoch, extended.routing, host, &views, mode);
                };
                auto invalid = views;
                --invalid.struct_size;
                expect_error([&] { direct_install(invalid); });
                invalid = views;
                --invalid.num_sources;
                expect_error([&] { direct_install(invalid); });
                invalid = views;
                --invalid.capacity_per_source;
                expect_error([&] { direct_install(invalid); });
                const auto first = addresses[0];
                addresses[0] = addresses[1];
                expect_error([&] { direct_install(views); });
                addresses[0] = first;
                if (direct_weights) {
                    views.struct_size = sizeof(slots);
                    slots.weights = nullptr;
                    expect_error([&] { direct_install(views); });
                    slots.weights = weight_addresses.data();
                    const auto saved = weight_addresses[0];
                    for (uintptr_t bad_weight : {uintptr_t{0}, saved + 1, weight_addresses[1],
                                                 addresses[1] + sizeof(int32_t)}) {
                        weight_addresses[0] = bad_weight;
                        expect_error([&] { direct_install(views); });
                    }
                    weight_addresses[0] = saved;
                }
                if (split_transport && !remote_masks.empty()) {
                    const auto previous_masks = rank.proxy->intra_node_source_masks(1);
                    const auto reject_remote = [&] {
                        expect_error([&] { direct_install(views); });
                        if (rank.proxy->intra_node_source_masks(1) != previous_masks)
                            throw std::runtime_error("rejected split install changed published peer masks");
                    };
                    const auto token = remote_rows.back();
                    for (int32_t bad : {-1, tokens}) {
                        remote_rows.back() = bad;
                        reject_remote();
                    }
                    remote_rows.back() = token;
                    const auto mask = remote_masks.back();
                    remote_masks.back() = 0;
                    reject_remote();
                    remote_masks.back() = mask;
                }
                // A canary in one live device prefix distinguishes direct consumption
                // from a redundant host copy. Restore it before normal consumers run.
                const auto live = std::find_if(indices.begin(), indices.end(), [](const auto& list) {
                    return !list.empty();
                }) - indices.begin();
                rank.device_indices.at(live)[0] = -11;
                if (direct_weights) rank.device_weights.at(live)[0] = -11.f;
                const bool automatic = split_transport && (gpu != 5 || first_reserved) && (epoch == 2 || prebound);
                if (automatic && !prebound) rank.bind_scatter(sizeof(rank.scatter_slab));
                if (event_forwarding && mode == BenchmarkInstall::BeforeStaging) {
                    RdmaProxyBenchmarkLocalStaging staging{sizeof(staging), uint64_t(epoch + 1),
                        uint64_t(node_offsets[1]), host.x4, &rank.staging_event};
                    auto stale = staging;
                    --stale.epoch;
                    expect_error([&] { rank.proxy->start_benchmark_local_forwarding(epoch, stale); });
                    rank.proxy->start_benchmark_local_forwarding(epoch, staging);
                    expect_error([&] { rank.proxy->start_benchmark_local_forwarding(epoch, staging); });
                    expect_error([&] { install(host); }); // A synchronous reinstall would race the producer.
                    if (staging.rows) {
                        auto other = host;
                        other.x4 = x4.data();
                        expect_error([&] { rank.proxy->install_borrowed_benchmark_route_views(
                            epoch, extended.routing, other, &views, mode); });
                    }
                }
                direct_install(views);
                std::fill(remote_rows.begin(), remote_rows.end(), -1);
                std::fill(remote_masks.begin(), remote_masks.end(), 0);
                if (direct_weights) {
                    if (rank.device_weights[live][0] != -11.f)
                        throw std::runtime_error("direct weight installation overwrote a live device weight");
                    rank.device_weights[live][0] = rank.expert_weights[live][0];
                }
                const auto& pub = rank.proxy->router_notification_publication_buffers();
                if (mode == BenchmarkInstall::BeforeStaging) {
                    if (!pub.table_rows || rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_INACTIVE ||
                        rank.proxy->router_computation_scheduler_state().iteration_initialized)
                        throw std::runtime_error("expected live extents with publication held");
                    expect_error([&] { rank.proxy->prepare_local_publication(epoch); });
                    expect_error([&] { rank.proxy->prepare_early_up(epoch, 1); });
                    expect_error([&] { rank.proxy->run_iteration_payload(epoch); });
                    expect_error([&] { rank.proxy->complete_benchmark_staging(epoch - 1); });
                    if (before_staging) before_staging();
                    rank.proxy->complete_benchmark_staging(epoch);
                    expect_error([&] { rank.proxy->complete_benchmark_staging(epoch); });
                }
                if (automatic) {
                    if (rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_REQUESTED)
                        throw std::runtime_error("native install did not request local publication");
                    expect_error([&] { rank.bind_scatter(sizeof(rank.scatter_slab)); });
                } else {
                    expect_error([&] { rank.proxy->prepare_local_publication(epoch); });
                    if (rank.proxy->prepare_early_up(epoch, 1) != split_transport)
                        throw std::runtime_error("incorrect early up eligibility");
                }
                if (split_transport && !automatic) {
                    if (*static_cast<const int32_t*>(pub.device_ready_rows.ptr) != 0 ||
                        rank.proxy->router_computation_scheduler_state().iteration_initialized)
                        throw std::runtime_error("early up must reset the device prefix before scheduler setup");
                    expect_error([&] { rank.proxy->prepare_early_up(epoch, 1); });
                    expect_error([&] { rank.proxy->cancel_early_up(epoch - 1); });
                }
                if (rank.device_indices[live][0] != -11)
                    throw std::runtime_error("direct A_idx installation overwrote a live device index");
                rank.device_indices[live][0] = indices[live][0];
            } else {
                install(host);
            }
            if (!borrowed_source) rank.poison_source_route();
        } else {
            rank.proxy->install_borrowed_benchmark_routing(epoch, extended.routing);
        }
        expect_error([&] { rank.proxy->retire_borrowed_benchmark_routing(epoch); });
        expect_error([&] { rank.proxy->install_borrowed_benchmark_routing(epoch, data); });
    }
    if (after_install) after_install();
    // Even the direct-device installer only borrows remote_x3/x4 for the
    // call. Neither transport setup nor return maps may read these later.
    std::fill(remote_rows.begin(), remote_rows.end(), -1);
    std::fill(remote_masks.begin(), remote_masks.end(), 0);
    expect_error([&] { rank.proxy->install_benchmark_routing(epoch, data); });
    rank.proxy->prepare_routing(epoch);
    const auto expected_r = r;
    // Retain epoch one's descriptor for the attempted unretired reinstall below.
    // These arrays are distinct from the leased outgoing source storage above.
    if (epoch != 1) {
        std::fill(std::begin(node_offsets), std::end(node_offsets), -1);
        std::fill(x3.begin(), x3.end(), -1);
        std::fill(x4.begin(), x4.end(), 0);
        std::fill(r.begin(), r.end(), -1);
    }
    const auto common_indices = std::max(rows[0].size(), rows[1].size()) * experts_per_gpu;
    for (int s = 0; s < nodes*gpus; ++s) {
        const auto& installed = rank.proxy->router_expert_metadata_for_source(s / gpus, s % gpus);
        const bool borrowed = epoch > 0 || first_split;
        const bool shares_offsets = installed.offsets_view().data() == sources[s].offsets;
        const bool shares_indices = installed.indices_view().data() == sources[s].indices;
        if (shares_offsets != borrowed || (!indices[s].empty() && shares_indices != borrowed))
            throw std::runtime_error("incorrect ownership of installed expert records");
        const auto slots = installed.score_slots_view();
        if (slots.size() != (backward && save ? indices[s].size() : 0) ||
            (slots.size() && (slots.data() == rank.expert_slots[s].data()) != borrowed))
            throw std::runtime_error("incorrect ownership or extent of installed score slots");
        const auto* device = rank.device_indices[s];
        if (rank.weighted) {
            const auto* weights = rank.device_weights[s];
            const auto size = indices[s].size();
            if (installed.weights_view().size() != size ||
                (size && (installed.weights_view().data() == rank.expert_weights[s].data()) != borrowed) ||
                !weights || !std::equal(rank.expert_weights[s].begin(), rank.expert_weights[s].begin() + size, weights) ||
                !std::all_of(weights + size, weights + common_indices, [](float w) { return w == 0; }))
                throw std::runtime_error("incorrect expert weight ownership, upload or padding");
            if (gpu == 0 && epoch && !std::all_of(weights + common_indices, weights + tokens*experts_per_gpu,
                                                   [](float w) { return w == -7.f; }))
                throw std::runtime_error("direct weight padding wrote beyond the logical extent");
        }
        if (!device || !std::equal(indices[s].begin(), indices[s].end(), device) ||
            !std::all_of(device + indices[s].size(), device + common_indices, [](int32_t n) { return n == 0; }))
            throw std::runtime_error("incorrect valid indices or stale padding in device A_idx");
        if (gpu == 0 && epoch && !std::all_of(device + common_indices, device + tokens*experts_per_gpu,
                                               [](int32_t n) { return n == -7; }))
            throw std::runtime_error("direct A_idx padding wrote beyond the logical extent");
        if (borrowed) {
            const auto decoded = deserialize_router_expert_metadata(
                serialize_router_expert_metadata(installed), tokens, tokens * experts_per_gpu);
            if (!std::equal(offsets[s].begin(), offsets[s].end(),
                            decoded.expert_offsets.begin(), decoded.expert_offsets.end()) ||
                decoded.expert_token_indices != indices[s])
                throw std::runtime_error("borrowed expert records changed on the wire");
        }
    }
    if (epoch == 0 && !first_split) rank.poison_expert_records();
    uint64_t count{}, num_tokens{}, top_k{};
    auto query = [&](int32_t* ids, float* weights, uint64_t capacity) {
        rank.proxy->copy_original_router_assignments(ids, weights, capacity, count, num_tokens, top_k);
    };
    query(nullptr, nullptr, 0);
    if (count != expected_r.size() || num_tokens != tokens || top_k != experts_per_gpu)
        throw std::runtime_error("incorrect source routing assignment dimensions");
    std::vector<int32_t> actual_r(count, -1);
    std::vector<float> weights(count, -1);
    expect_error([&] { query(actual_r.data(), weights.data(), count - 1); });
    if (count != expected_r.size() || weights.front() != -1 || actual_r.front() != -1)
        throw std::runtime_error("undersized source assignment query wrote partial results");
    query(actual_r.data(), weights.data(), count);
    std::vector<float> expected_weights(r.size(), 1);
    if (rank.weighted)
        for (int i = 0; i < tokens * experts_per_gpu; ++i)
            expected_weights[i] = weight(gpu, i / experts_per_gpu, i % experts_per_gpu);
    if (actual_r != expected_r || weights != expected_weights)
        throw std::runtime_error("incorrect source routing snapshot");
    for (int n = 0; n < nodes; ++n) {
        std::array<uint64_t, tokens> outgoing{};
        uint64_t row_count{}, total_tokens{};
        rank.proxy->copy_outgoing_token_indices(n, outgoing.data(), outgoing.size(), row_count, total_tokens);
        if (row_count != rows[n].size() || total_tokens != tokens ||
            !std::equal(rows[n].begin(), rows[n].end(), outgoing.begin()) ||
            rank.proxy->intra_node_source_masks(n) !=
                std::vector<uint8_t>(rows[n].size(), 1u << destination_gpu(epoch, gpu, n, first_reserved)))
            throw std::runtime_error("incorrect outgoing rows or incoming source masks");
    }
    // Use remote-first order for both combine kernels, including when one
    // domain is empty or shrinks after being full in the previous generation.
    const std::array<int32_t, nodes> domain_nodes{1, 0};
    if (!epoch) {
        rank.inter_rows.fill(37);
        for (int32_t bad_node : {1, -1, nodes}) {
            const std::array<int32_t, nodes> invalid{1, bad_node};
            expect_error([&] {
                rank.proxy->build_inter_node_combine_rows(invalid.data(), nodes, tokens,
                    rank.inter_rows.data(), rank.inter_rows.size());
            });
            if (!std::all_of(rank.inter_rows.begin(), rank.inter_rows.end(), [](int32_t x) { return x == 37; }))
                throw std::runtime_error("partial inter-node combine table after invalid destinations");
        }
    }
    rank.proxy->build_inter_node_combine_rows(domain_nodes.data(), nodes, tokens,
        rank.inter_rows.data(), rank.inter_rows.size());
    // Expected inverse of outgoing x3. Include missing tokens, the packed stride
    // and the zero trailer in every comparison so stale storage is observable.
    constexpr int inter_stride = tokens + 2;
    for (int domain = 0; domain < nodes; ++domain) {
        const auto& outgoing = rows[domain_nodes[domain]];
        std::array<int32_t, inter_stride> expected;
        expected.fill(-1);
        for (std::size_t slot = 0; slot < outgoing.size(); ++slot)
            expected[outgoing[slot]] = static_cast<int32_t>(slot);
        expected[tokens] = static_cast<int32_t>(outgoing.size());
        expected[tokens + 1] = 0;
        if (!std::equal(expected.begin(), expected.end(), rank.inter_rows.begin() + domain * inter_stride))
            throw std::runtime_error("incorrect original-token to outgoing x3 lookup");
    }
    std::array<int32_t, inter_stride> remote_only;
    rank.proxy->build_inter_node_combine_rows(domain_nodes.data(), 1, tokens,
        remote_only.data(), remote_only.size());
    if (!std::equal(remote_only.begin(), remote_only.end(), rank.inter_rows.begin()))
        throw std::runtime_error("incorrect remote-only inter-node combine lookup");
    std::array<uint64_t, nodes> domain_counts{};
    if (!epoch) {
        rank.combine_rows.fill(37);
        domain_counts.fill(99);
        const std::array<int32_t, nodes> duplicate{1, 1};
        expect_error([&] {
            rank.proxy->build_intra_node_combine_rows(duplicate.data(), nodes, tokens,
                rank.combine_rows.data(), rank.combine_rows.size(), domain_counts.data());
        });
        if (!std::all_of(rank.combine_rows.begin(), rank.combine_rows.end(), [](int32_t x) { return x == 37; }) ||
            domain_counts != std::array<uint64_t, nodes>{99, 99})
            throw std::runtime_error("partial combine table after invalid source nodes");
    }
    rank.proxy->build_intra_node_combine_rows(domain_nodes.data(), nodes, tokens,
        rank.combine_rows.data(), rank.combine_rows.size(), domain_counts.data());
    for (int domain = 0; domain < nodes; ++domain) {
        const int node = domain_nodes[domain];
        const int valid = static_cast<int>(rows[node].size());
        if (domain_counts[domain] != static_cast<uint64_t>(valid))
            throw std::runtime_error("incorrect combine domain length");
        for (int peer = 0; peer < gpus; ++peer) {
            const bool selected = peer == destination_gpu(epoch, gpu, node, first_reserved);
            const auto* row = rank.combine_rows.data() + (domain * gpus + peer) * combine_row_stride;
            for (int column = 0; column < nodes * tokens; ++column) {
                const int local = column - domain * tokens;
                const int expected = selected && local >= 0 && local < valid ? local : -1;
                if (row[column] != expected) throw std::runtime_error("incorrect combine lookup row");
            }
            if (row[combine_row_stride - 2] != (selected ? valid : 0) || row[combine_row_stride - 1] != valid)
                throw std::runtime_error("incorrect combine input stride or domain count");
        }
    }
    if (!epoch && !first_reserved) {
        rank.proxy->configure_return_maps(domain_nodes.data(), nodes, tokens,
            reinterpret_cast<uintptr_t>(rank.packed_maps.data()), rank.packed_maps.size(), true);
    }
    std::array<uint64_t, nodes> mask_counts{}, token_counts{};
    if (split_transport && gpu == 0 && epoch == 2) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!rank.proxy->router_computation_scheduler_state().published_rows) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("local publication waited for return maps or full preparation");
            std::this_thread::yield();
        }
        rank.proxy->prepare_local_publication(epoch);
    }
    rank.proxy->start_return_maps(epoch, mask_counts.data(), token_counts.data(), nodes);
    for (int domain = 0; domain < nodes; ++domain) {
        if (mask_counts[domain] != domain_counts[domain] || token_counts[domain] != rows[domain_nodes[domain]].size())
            throw std::runtime_error("incorrect async return map extents");
    }
    if (split_transport && gpu == 0 && epoch != 0) {
        const auto& publication = rank.proxy->router_notification_publication_buffers();
        const auto before = publication.ready_rows_publication_count;
        rank.proxy->prepare_iteration_step(epoch);
        if (publication.ready_rows_publication_count != before)
            throw std::runtime_error("full preparation republished the current prefix");
        const auto state = rank.proxy->router_computation_scheduler_state();
        rank.proxy->prepare_iteration_step(epoch);
        if (rank.proxy->router_computation_scheduler_state().published_rows != state.published_rows ||
            (epoch == 1 && state.published_rows != 0))
            throw std::runtime_error("repeated preparation changed the local prefix");
    }
    if (split_transport) {
        expect_error([&] { rank.proxy->complete_iteration_step(epoch); });
        rank.proxy->run_iteration_payload(epoch);
        expect_error([&] { rank.proxy->run_iteration_step(epoch); });
        expect_error([&] { rank.proxy->complete_iteration_step(epoch + 1); });
        expect_error([&] { rank.proxy->prepare_routing(epoch + 1); });
        expect_error([&] { rank.proxy->finish_run(); });
        // Hold one simulated GPU consumer until every other rank can enter done.
        if (gpu == gpus - 1) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (finished_consumers.load() < gpus - 1) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("payload completion waited for a peer's final consumer");
                std::this_thread::yield();
            }
        }
        if (retire_before_done) {
            rank.proxy->wait_return_maps(epoch, 1, 5000);
            rank.proxy->retire_training_forward_routing(epoch);
        }
        ++finished_consumers;
        if (backward) {
            expect_error([&] { rank.proxy->prepare_backward_step(epoch); });
            expect_error([&] { rank.proxy->complete_iteration_step(epoch); });
            rank.proxy->complete_forward_step(epoch);
            if (finished_consumers.load() != gpus) throw std::runtime_error("forward_done missed a consumer");
            if (retire_before_done) {
                // A fast peer can reuse the exchange before release_forward runs.
                rank.poison_source_route();
                rank.poison_expert_records();
            }
            expect_error([&] { rank.proxy->prepare_routing(epoch + 1); });
            expect_error([&] { rank.proxy->run_backward_payload(epoch); });
            const auto& pub = rank.proxy->router_notification_publication_buffers();
            const auto* indices = static_cast<const int32_t*>(pub.device_pooled_a_idx.ptr);
            auto& saved = rank.forwards[epoch % 3];
            saved.expert_ids = expected_r;
            saved.weights = expected_weights;
            saved.local_x3 = rows[0];
            saved.pooled_indices.assign(indices, indices + rank.proxy->router_computation_num_tokens());
            saved.inter_rows = rank.inter_rows;
            saved.intra_rows = rank.combine_rows;
            if (delayed) rank.proxy->release_forward(epoch);
            else dispatch_test_gradient(rank, gpu, epoch, saved);
        }
        if (!delayed) rank.proxy->complete_iteration_step(epoch);
        if (finished_consumers.load() != gpus)
            throw std::runtime_error("iteration_done released before every consumer finished");
        expect_error([&] { rank.proxy->complete_iteration_step(epoch); });
    } else {
        rank.proxy->run_iteration_step(epoch);
    }
    if (split_transport && gpu == 0 && epoch == 2) {
        rank.proxy->wait_cpu_scatter_ready(epoch, 1, 5000);
        for (int source = 0; source < nodes*gpus; ++source) {
            const auto& indices = rank.indices[source];
            const auto expected = indices.empty() ? 0 : indices.back() + 1;
            if (rank.scatter_counts[source] != expected)
                throw std::runtime_error("incorrect scatter count from automatic publication");
        }
        if (rank.scatter_slab.front() != reinterpret_cast<int64_t>(rank.inputs[0]))
            throw std::runtime_error("first local scatter row has the wrong output address");
        if (rank.weighted) {
            const auto routes = rank.proxy->router_computation_num_tokens();
            const auto* packed = reinterpret_cast<const float*>(rank.scatter_slab.data() + 2 * routes);
            const auto code_offset = scatter_slab_layout(routes, 2, true, backward).score_code_offset;
            const auto* codes = reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(rank.scatter_slab.data()) + code_offset);
            const auto& pub = rank.proxy->router_notification_publication_buffers();
            for (std::size_t row = 0; row < pub.table_rows; row += pub.n_groups_per_m_cluster) {
                const auto* ranges = static_cast<const int32_t*>(pub.device_table.ptr) + row * pub.table_width + 2;
                std::size_t output = 0;
                for (int s = 0; s < nodes*gpus; ++s) output += ranges[2*s];
                for (int s = 0; s < nodes*gpus; ++s)
                    for (int i = ranges[2*s]; i < ranges[2*s+1]; ++i, ++output) {
                        if (output >= routes || packed[output] != rank.expert_weights[s][i])
                            throw std::runtime_error("threaded scatter packed the wrong source/assignment weight");
                        if (backward && codes[output] != ((s << 3) | rank.expert_slots[s][i]))
                            throw std::runtime_error("threaded scatter packed the wrong source/assignment slot");
                    }
            }
        }
    }
    if (!retire_before_done) rank.proxy->wait_return_maps(epoch, 1, 5000);
    if (!std::equal(rank.combine_rows.begin(), rank.combine_rows.end(), rank.packed_maps.begin()) ||
        !std::equal(rank.inter_rows.begin(), rank.inter_rows.end(), rank.packed_maps.begin() + rank.combine_rows.size()))
        throw std::runtime_error("async return map disagrees with original-token/compact-row lookup");
    if (epoch == 1) {
        // A completed payload alone cannot authorize either install path to
        // replace expert records while the producer still has an active lease.
        expect_error([&] { rank.proxy->install_benchmark_routing(epoch + 1, data); });
        expect_error([&] { rank.proxy->install_borrowed_benchmark_routing(epoch + 1, data); });
    }
}

void check_final_borrowed_install(Rank& rank, uint64_t epoch, std::vector<int32_t> rows,
                                  bool swap_device_sources, const char* expected_error) {
    std::array<RdmaProxyBenchmarkSource, nodes * gpus> sources{};
    for (std::size_t i = 0; i < sources.size(); ++i) {
        rank.offsets[i].fill(0);
        rank.indices[i].clear();
        sources[i] = {rank.offsets[i].data(), nullptr, 0};
    }
    // Keep all arrays alive through shutdown, including after a partial installation.
    rank.indices[0] = std::move(rows);
    rank.offsets[0].back() = static_cast<int32_t>(rank.indices[0].size());
    sources[0] = {rank.offsets[0].data(), rank.indices[0].data(), rank.indices[0].size()};
    rank.source_offsets.fill(0);
    rank.source_r.fill(0);
    RdmaProxyBenchmarkRouting routing{sizeof(routing), nodes * gpus, sources.data()};
    RdmaProxyBenchmarkHostRoute source{sizeof(source), nodes + 1, 0, rank.source_r.size(),
        rank.source_offsets.data(), nullptr, nullptr, rank.source_r.data()};
    auto addresses = Rank::addresses_of(rank.device_indices);
    auto weights = Rank::addresses_of(rank.device_weights);
    RdmaProxyBenchmarkDeviceWeights slots{{sizeof(RdmaProxyBenchmarkDeviceIndices), nodes*gpus,
        tokens*experts_per_gpu, addresses.data()}, weights.data()};
    if (swap_device_sources) {
        if (rank.weighted) {
            slots.device_indices.struct_size = sizeof(slots);
            std::swap(weights[0], weights[1]);
            for (auto* slot : rank.device_weights) std::fill_n(slot, tokens*experts_per_gpu, -9.f);
        } else {
            std::swap(addresses[0], addresses[1]);
        }
        for (auto* slot : rank.device_indices) std::fill_n(slot, tokens*experts_per_gpu, -9);
    }
    auto extended = rank.handoff(routing);
    auto install = [&] {
        rank.proxy->install_borrowed_benchmark_route_views(epoch, extended.routing, source,
                                                           swap_device_sources ? &slots.device_indices : nullptr);
    };
    if (!expected_error) {
        // Observe that trusted mode skips this scan. Never dispatch the deliberately bad list.
        install();
        return;
    }
    try {
        install();
        throw std::logic_error("partial borrowed installation unexpectedly succeeded");
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected_error) == std::string::npos) throw;
    }
    if (swap_device_sources)
        for (const auto* slot : rank.device_indices)
            if (!std::all_of(slot, slot + tokens*experts_per_gpu, [](int32_t n) { return n == -9; }))
                throw std::runtime_error("failed installation corrupted a device slot");
    if (swap_device_sources && rank.weighted)
        for (const auto* slot : rank.device_weights)
            if (!std::all_of(slot, slot + tokens*experts_per_gpu, [](float w) { return w == -9.f; }))
                throw std::runtime_error("failed installation corrupted device weights");
    uint64_t count{}, num_tokens{}, top_k{};
    expect_error([&] {
        rank.proxy->copy_original_router_assignments(nullptr, nullptr, 0, count, num_tokens, top_k);
    });
    expect_error([&] { rank.proxy->retire_borrowed_benchmark_routing(epoch); });
    expect_error([&] { rank.proxy->install_borrowed_benchmark_route_views(epoch, routing, source); });
}

void check_empty_device_indices(Rank& rank, uint64_t epoch, bool split_transport, bool abandon_before_arm = false) {
    std::array<RdmaProxyBenchmarkSource, nodes*gpus> sources{};
    for (int s = 0; s < nodes*gpus; ++s) {
        rank.offsets[s].fill(0);
        sources[s] = {rank.offsets[s].data(), nullptr, 0};
        std::fill_n(rank.device_indices[s], tokens*experts_per_gpu, -5);
        if (rank.weighted) std::fill_n(rank.device_weights[s], tokens*experts_per_gpu, -5.f);
    }
    rank.source_offsets.fill(0);
    rank.source_r.fill(0);
    RdmaProxyBenchmarkRouting routing{sizeof(routing), nodes*gpus, sources.data()};
    RdmaProxyBenchmarkHostRoute host{sizeof(host), nodes + 1, 0, rank.source_r.size(),
        rank.source_offsets.data(), nullptr, nullptr, rank.source_r.data()};
    const auto addresses = Rank::addresses_of(rank.device_indices);
    const auto weights = Rank::addresses_of(rank.device_weights);
    RdmaProxyBenchmarkDeviceWeights slots{{sizeof(RdmaProxyBenchmarkDeviceIndices), nodes*gpus,
        tokens*experts_per_gpu, addresses.data()}, weights.data()};
    if (rank.weighted) slots.device_indices.struct_size = sizeof(slots);
    if (split_transport) rank.proxy->bind_native_local_publication(1, nullptr, 0);
    auto extended = rank.handoff(routing);
    if (abandon_before_arm) {
        RdmaProxyBenchmarkLocalStaging staging{sizeof(staging), epoch + 1, 0, nullptr, &rank.staging_event};
        rank.proxy->start_benchmark_local_forwarding(epoch, staging);
    }
    rank.proxy->install_borrowed_benchmark_route_views(epoch, extended.routing, host, &slots.device_indices,
        split_transport ? BenchmarkInstall::BeforeStaging : BenchmarkInstall::Synchronous);
    if (abandon_before_arm) return;
    if (split_transport) {
        expect_error([&] { rank.proxy->prepare_iteration_step(epoch); });
        rank.proxy->complete_benchmark_staging(epoch);
    }
    if (rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_INACTIVE)
        throw std::runtime_error("empty route requested publication");
    for (const auto* slot : rank.device_indices)
        if (slot[0] != 0 || !std::all_of(slot + 1, slot + tokens*experts_per_gpu, [](int32_t n) { return n == -5; }))
            throw std::runtime_error("empty source lists must expose exactly one zero index");
    if (rank.weighted)
        for (const auto* slot : rank.device_weights)
            if (slot[0] != 0 || !std::all_of(slot + 1, slot + tokens*experts_per_gpu, [](float w) { return w == -5.f; }))
                throw std::runtime_error("empty weight lists must expose exactly one zero weight");
    if (rank.proxy->prepare_early_up(epoch, 1)) throw std::runtime_error("empty up route was armed");
    if (split_transport)
        rank.proxy->prepare_iteration_step(epoch);  // Shutdown before peer transport starts.
}

void check_cancelled_publication(Rank& rank, int gpu, bool publish_local, bool grow = false) {
    constexpr uint64_t epoch = 3;
    std::array<RdmaProxyBenchmarkSource, nodes*gpus> sources{};
    for (int s = 0; s < nodes*gpus; ++s) {
        rank.offsets[s].fill(0);
        rank.indices[s].clear();
        if (s == gpu || s == gpus + gpu) {
            // Distinct experts, so this rank can publish its first complete
            // batch from its local row while the remote descriptor stays pending.
            std::fill(rank.offsets[s].begin() + (s == gpu ? 1 : 2), rank.offsets[s].end(), 1);
            rank.indices[s].push_back(0);
        }
        sources[s] = {rank.offsets[s].data(), rank.indices[s].data(), rank.indices[s].size()};
    }
    rank.source_offsets = {0, 1, 1};
    rank.source_x3[0] = 0;
    rank.source_x4[0] = 1;
    rank.source_r.fill(0);
    int32_t remote_row = 0;
    uint8_t remote_mask = 1;
    RdmaProxyBenchmarkRouting route{sizeof(route), nodes*gpus, sources.data(), &remote_row, &remote_mask, 1};
    RdmaProxyBenchmarkHostRoute host{sizeof(host), nodes+1, 1, rank.source_r.size(),
        rank.source_offsets.data(), rank.source_x3.data(), rank.source_x4.data(), rank.source_r.data()};
    auto slots = Rank::addresses_of(rank.device_indices);
    RdmaProxyBenchmarkDeviceIndices views{sizeof(views), nodes*gpus, tokens*experts_per_gpu, slots.data()};
    if (publish_local) {
        if (grow) rank.bind_scatter(16);  // One row. The route needs two.
        else rank.proxy->bind_native_local_publication(1, nullptr, 0);
    }
    auto extended = rank.handoff(route);
    rank.proxy->install_borrowed_benchmark_route_views(epoch, extended.routing, host, &views,
        grow ? BenchmarkInstall::BeforeStaging : BenchmarkInstall::ForCompute);
    if (grow) {
        rank.bind_scatter(16);
        if (rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_INACTIVE)
            throw std::runtime_error("rebinding a pending staging generation enabled publication");
        rank.proxy->complete_benchmark_staging(epoch);
        if (rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_NEEDS_STORAGE ||
            rank.proxy->router_computation_scheduler_state().iteration_initialized)
            throw std::runtime_error("undersized scatter slab did not defer publication");
        rank.bind_scatter(rank.weighted ? 40 : 32);
    }
    const auto& pub = rank.proxy->router_notification_publication_buffers();
    auto* table = static_cast<int32_t*>(pub.device_table.ptr);
    const auto words = pub.table_width * pub.table_rows;
    if (!publish_local) {
        if (!rank.proxy->prepare_early_up(epoch, 1)) throw std::runtime_error("expected early up launch");
        std::fill_n(table, words, -9);
    } else {
        if (rank.proxy->native_local_publication_state(epoch) != RDMA_PROXY_LOCAL_REQUESTED)
            throw std::runtime_error("missing native local request before cancellation");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!rank.proxy->router_computation_scheduler_state().published_rows) {
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("missing local publication");
            std::this_thread::yield();
        }
    }
    const auto ready = *static_cast<const int32_t*>(pub.device_ready_rows.ptr);
    if (ready < 0 || static_cast<std::size_t>(ready) >= pub.table_rows || (ready != 0) != publish_local)
        throw std::runtime_error("incorrect prefix before cancellation");
    const std::vector<int32_t> prefix(table, table + ready*pub.table_width);
    rank.proxy->cancel_early_up(epoch);
    rank.proxy->cancel_early_up(epoch);
    expect_error([&] { rank.proxy->native_local_publication_state(epoch); });
    expect_error([&] { rank.proxy->prepare_iteration_step(epoch); });
    expect_error([&] { rank.proxy->run_iteration_step(epoch); });
    if (static_cast<std::size_t>(*static_cast<const int32_t*>(pub.device_ready_rows.ptr)) != pub.table_rows ||
        !std::equal(prefix.begin(), prefix.end(), table) ||
        !std::all_of(table + prefix.size(), table + words, [](auto v) { return v == 0; }))
        throw std::runtime_error("failed to release only the unpublished suffix");
}

void initialize_ranks(ProxyConfig config, std::array<Rank, gpus>& ranks, bool event_forwarding, FirstIteration first) {
    const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    config.local_iteration_sync_run_id = "bench_handoff_" + id;
    config.nvlink_forward_exchange_dir = "/tmp/meon_bench_handoff_" + id;
    const bool first_reserved = first == FirstIteration::Reserved;
    for (int gpu = 0; gpu < gpus; ++gpu) {
        auto& rank = ranks[gpu];
        rank.weighted = config.router_weighted_contributions_enabled;
        config.cuda_device_id = config.local_gpu_index = gpu;
        rank.proxy = std::make_unique<Proxy>(config);
        if (event_forwarding) {
            rank.staging_event.expect_warmup = first_reserved;
            BenchmarkRoutingTestAccess::use_mock_staging_event(*rank.proxy, first == FirstIteration::FailQuery && gpu == 0);
        }
        rank.proxy->set_external_device_buffer_allocator([&rank, gpu](const DeviceBufferAllocationRequest& r) {
            const auto source = r.source_node_rank*gpus + r.source_gpu_index;
            if (rank.pool && r.kind == DeviceBufferKind::kRdmaReceive)
                return rank.rdma_receive = rank.pool + (r.peer_rank*gpus + gpu)*tokens*row_bytes;
            if (rank.pool && r.kind == DeviceBufferKind::kNvlinkReceive)
                return rank.inputs.at(source) = rank.pool + source*tokens*row_bytes;
            if (r.kind == DeviceBufferKind::kNvlinkReceive && source == gpus + gpu)
                return rank.inputs[source] = rank.rdma_receive;
            rank.allocations.emplace_back(std::make_unique<uint8_t[]>(r.bytes));
            auto* ptr = rank.allocations.back().get();
            if (r.kind == DeviceBufferKind::kInputPool) rank.pool = ptr;
            if (r.kind == DeviceBufferKind::kRdmaSend) rank.send = ptr;
            if (r.kind == DeviceBufferKind::kRdmaReceive) rank.rdma_receive = ptr;
            if (r.kind == DeviceBufferKind::kNvlinkReceive) rank.inputs.at(source) = ptr;
            if (r.kind == DeviceBufferKind::kRouterAIdx)
                rank.device_indices.at(source) = reinterpret_cast<int32_t*>(ptr);
            if (r.kind == DeviceBufferKind::kRouterRouteWeights)
                rank.device_weights.at(source) = reinterpret_cast<float*>(ptr);
            return ptr;
        });
    }
    on_all_gpus([&](int gpu) { ranks[gpu].proxy->initialize(); });
    if (config.router_backward_dispatch_enabled)
        for (auto& rank : ranks) rank.proxy->reserve_threaded_cpu_scatter(2, true);
}

// The same 128 experts and top-8 now span eight ranks. Rotate the destinations
// through NVLink peers, pairs sharing one GPU (empty odd ranks), then self.
void run_local_stack(bool backward, bool fixed_order = false, bool epoch_receivers = false) {
    constexpr int local = 16, k = 8;
    ProxyConfig c;
    c.num_nodes = 1;
    c.num_gpus_per_node = gpus;
    c.num_tokens = tokens;
    c.token_dimension = row_bytes / dtype_size(c.dtype);
    c.num_iterations = 6;
    c.mock_mode = true;
    c.fill_test_data = c.validate_data = false;
    c.router_num_experts = gpus * local;
    c.router_top_k = k;
    c.router_call_agreement_enabled = true;
    c.router_backward_dispatch_enabled = c.router_delayed_backward_enabled = backward;
    c.router_routing_enabled = c.router_dynamic_routing_enabled = c.router_benchmark_metadata_enabled = true;
    c.router_weighted_contributions_enabled = c.router_pooled_up_gemm_enabled = true;
    c.router_local_input_staging_enabled = c.router_local_input_early_ready_enabled = true;
    c.nvlink_forwarding_enabled = c.nvlink_forward_synchronize_batches = true;
    c.nvlink_forward_completion_notifications_enabled = c.nvlink_forward_preparation_enabled = true;
    c.nvlink_forward_local_staging_prepared_enabled = c.nvlink_forward_submit_epilogue_enabled = true;
    c.nvlink_forward_prepared_atomic_ring_enabled = c.nvlink_forward_local_batch_sync_enabled = true;
    c.local_forwarding_rdma_overlap_enabled = c.sequential_peer_transfers = true;
    c.nvlink_forward_prepared_batch_chunks = c.nvlink_forward_prepared_first_two_batch_chunks = 1;
    c.nvlink_forward_prepared_first_two_batch_padding_enabled = c.nvlink_forward_prepared_remaining_batch_padding_enabled = true;
    c.nvlink_forward_notification_scheduling_mode = "complete_round";
    c.nvlink_forward_threshold_tokens = c.nvlink_forward_chunk_tokens = 1;
    c.local_iteration_sync_enabled = true;
    c.completion_timeout_ms = 10000;
    std::array<Rank, gpus> ranks;
    initialize_ranks(c, ranks, true, FirstIteration::Reserved);
    for (auto& rank : ranks) {
        expect_error([&] { rank.proxy->enable_epoch_receivers(); });
        if (!rank.proxy->training_vote_available() || !rank.proxy->reserve_benchmark_compute())
            throw std::runtime_error("single-node control or reservation unavailable");
        if (epoch_receivers) {
            rank.proxy->enable_epoch_receivers();
            expect_error([&] { rank.proxy->enable_epoch_receivers(); });
        }
        rank.proxy->bind_native_local_publication(1, nullptr, 0);
    }
    on_all_gpus([&](int gpu) {
        auto& rank = ranks[gpu];
        auto& proxy = *rank.proxy;
        uint64_t op = 0;
        const auto call = backward ? RDMA_PROXY_TRAINING_SAVED_FORWARD : RDMA_PROXY_TRAINING_FORWARD;
        if (!fixed_order && proxy.training_vote(call, 0, 0, gpu == 7) != RDMA_PROXY_TRAINING_DIAGNOSE)
            throw std::runtime_error("local rejection did not reach all ranks");
        const auto destination = [](int epoch, int src) {
            return epoch % 3 == 0 ? (src + 1) % gpus : epoch % 3 == 1 ? (src & ~1) : src;
        };
        const auto check_rows = [&](int epoch, bool gradient) {
            for (int src = 0; src < gpus; ++src) {
                if (destination(epoch, src) != gpu) continue;
                for (int t = 0; t < tokens; ++t) {
                    const auto* row = rank.inputs[src] + t * row_bytes;
                    const auto value = static_cast<uint8_t>(payload_value(epoch, src, t) + (gradient ? 128 : 0));
                    if (!std::all_of(row, row + row_bytes, [value](uint8_t b) { return b == value; }))
                        throw std::runtime_error("single-node payload reached the wrong receiver or row");
                }
            }
        };
        for (int epoch = 0; epoch < 6; ++epoch) {
            const auto dest = [epoch, destination](int src) { return destination(epoch, src); };
            proxy.check_benchmark_metadata_ready(epoch);
            if (!fixed_order && proxy.training_vote(call, op, epoch, false) != RDMA_PROXY_TRAINING_PROCEED)
                throw std::runtime_error("single-node forward rejected");
            ++op;
            rank.source_offsets = {0, tokens};
            for (int t = 0; t < tokens; ++t) {
                rank.source_x3[t] = t;
                rank.source_x4[t] = 1u << ((gpu - dest(gpu) + gpus) % gpus);
                std::memset(rank.inputs[gpu] + t * row_bytes, payload_value(epoch, gpu, t), row_bytes);
                for (int slot = 0; slot < k; ++slot) {
                    rank.source_r[t*k + slot] = dest(gpu)*local + (epoch % 2)*k + slot;
                    rank.source_weights[t*k + slot] = 1.f/k;
                }
            }
            std::array<std::array<int32_t, local + 1>, gpus> offsets{};
            std::array<RdmaProxyBenchmarkSource, gpus> sources{};
            RdmaProxyBenchmarkScoreRouting score{};
            auto& route = score.weighted.routing;
            route = {backward ? sizeof(score) : sizeof(score.weighted), gpus, sources.data()};
            score.weighted.local_weights = rank.source_weights.data();
            int expected = 0;
            for (int src = 0; src < gpus; ++src) {
                auto& list = rank.indices[src];
                list.clear();
                for (int e = 0; e < local; ++e) {
                    if (dest(src) == gpu && e/k == epoch%2) {
                        for (int t = 0; t < tokens; ++t) {
                            rank.expert_slots[src][list.size()] = e%k;
                            rank.expert_weights[src][list.size()] = 1.f/k;
                            list.push_back(t);
                        }
                    }
                    offsets[src][e+1] = list.size();
                }
                expected += list.size();
                sources[src] = {offsets[src].data(), list.data(), list.size()};
                score.weighted.source_weights[src] = rank.expert_weights[src].data();
                score.source_slots[src] = rank.expert_slots[src].data();
                std::copy(list.begin(), list.end(), rank.device_indices[src]);
                std::copy_n(rank.expert_weights[src].begin(), list.size(), rank.device_weights[src]);
            }
            auto indices = Rank::addresses_of(rank.device_indices);
            auto weights = Rank::addresses_of(rank.device_weights);
            RdmaProxyBenchmarkDeviceWeights slots{{sizeof(slots), gpus, tokens*k, indices.data()}, weights.data()};
            RdmaProxyBenchmarkHostRoute host{sizeof(host), 2, tokens, tokens*k, rank.source_offsets.data(),
                rank.source_x3.data(), rank.source_x4.data(), rank.source_r.data()};
            RdmaProxyBenchmarkLocalStaging staging{sizeof(staging), uint64_t(epoch + 1), tokens,
                                                    host.x4, &rank.staging_event};
            proxy.start_benchmark_local_forwarding(epoch, staging);
            // A submitted exchange can hand off local staging before the
            // caller sets the save flag. Installation must still come last.
            if (backward) proxy.begin_training_forward(epoch, true);
            proxy.install_borrowed_benchmark_route_views(epoch, route, host, &slots.device_indices,
                                                         BenchmarkInstall::BeforeStaging);
            proxy.complete_benchmark_staging(epoch);
            const auto publication = expected ? RDMA_PROXY_LOCAL_REQUESTED : RDMA_PROXY_LOCAL_INACTIVE;
            if (proxy.native_local_publication_state(epoch) != publication ||
                proxy.router_computation_num_tokens() != static_cast<uint64_t>(expected))
                throw std::runtime_error("missing local publication or incorrect expert extent");
            const int32_t node = 0;
            uint64_t count = 0;
            proxy.build_inter_node_combine_rows(&node, 1, tokens, rank.inter_rows.data(), tokens + 2);
            proxy.build_intra_node_combine_rows(&node, 1, tokens, rank.combine_rows.data(), gpus * (tokens + 2), &count);
            if (count != tokens || rank.inter_rows[1] != 1 || rank.combine_rows[dest(gpu)*(tokens+2)+1] != 1)
                throw std::runtime_error("incorrect local return map");
            proxy.prepare_iteration_step(epoch);
            expect_error([&] { proxy.retire_training_forward_routing(epoch); });
            expect_error([&] { proxy.complete_iteration_step(epoch, true); });
            proxy.run_iteration_payload(epoch);
            check_rows(epoch, false);
            expect_error([&] { proxy.complete_iteration_step(epoch + 1, true); });
            if (backward) {
                expect_error([&] { proxy.complete_iteration_step(epoch, true); });
                auto& saved = rank.forwards[epoch%3];
                saved.local_x3 = {0, 1};
                const auto& pub = proxy.router_notification_publication_buffers();
                auto* rows = static_cast<int32_t*>(pub.device_pooled_a_idx.ptr);
                saved.pooled_indices.assign(rows, rows + expected);
                if (fixed_order) {
                    expect_error([&] { proxy.retire_training_forward_routing(epoch + 1); });
                    proxy.retire_training_forward_routing(epoch);
                    expect_error([&] { proxy.retire_training_forward_routing(epoch); });
                    expect_error([&] { proxy.release_forward(epoch); });
                    expect_error([&] { proxy.check_benchmark_metadata_ready(epoch + 1); });
                    expect_error([&] { (void)proxy.outgoing_token_indices(0); });
                    expect_error([&] { (void)proxy.router_expert_metadata_for_source(0, 0); });
                }
                if (proxy.training_vote(RDMA_PROXY_TRAINING_FINISH_SAVED, 0, epoch, false) != RDMA_PROXY_TRAINING_PROCEED)
                    throw std::runtime_error("local save failed");
                if (fixed_order) rank.poison_source_route();
                proxy.release_forward(epoch);
            } else {
                expect_error([&] { proxy.retire_training_forward_routing(epoch); });
                proxy.complete_iteration_step(epoch, fixed_order);
            }
            if (!fixed_order) proxy.retire_borrowed_benchmark_routing(epoch);
            expect_error([&] { proxy.retire_borrowed_benchmark_routing(epoch); });
            expect_error([&] { proxy.complete_iteration_step(epoch, true); });
            expect_error([&] { (void)proxy.router_expert_metadata_for_source(0, 0); });
            expect_error([&] { (void)proxy.outgoing_token_indices(0); });
            rank.poison_source_route();
            rank.poison_expert_records();
            if (backward && epoch%3 == 2) {
                for (int id = epoch; id > epoch-3; --id) {
                    stage_test_gradient(rank, gpu, id, rank.forwards[id%3]);
                    const auto rows = proxy.prepare_backward_receivers(id, op);
                    if (!epoch_receivers &&
                        proxy.training_vote(RDMA_PROXY_TRAINING_BACKWARD, op, id, false) != RDMA_PROXY_TRAINING_PROCEED)
                        throw std::runtime_error("local backward rejected");
                    ++op;
                    dispatch_test_gradient(rank, gpu, id, rank.forwards[id%3], rows);
                    check_rows(id, true);
                    proxy.complete_iteration_step(id);
                }
            }
        }
        proxy.finish_run();
    });
    on_all_gpus([&](int gpu) { ranks[gpu].proxy->shutdown(); });
}

void run(bool prepared, bool validate, bool split_transport, bool atomic_ring = false, bool batch_sync = false,
         bool early_rdma = true, bool pooled = false, bool weighted = false, bool event_forwarding = false,
         bool backward = false, FirstIteration first = FirstIteration::Eager, bool delayed = false,
         bool skip_middle = false, bool epoch_receivers = false, BackwardStop stop = BackwardStop::None) {
    const bool first_reserved = first == FirstIteration::Reserved;
    ProxyConfig config;
    config.num_nodes = nodes;
    config.num_gpus_per_node = gpus;
    config.num_tokens = tokens;
    config.token_dimension = row_bytes / dtype_size(config.dtype);
    config.num_iterations = delayed ? 6 : 4;
    config.mock_mode = true;
    config.router_pooled_up_gemm_enabled = pooled;
    config.router_backward_dispatch_enabled = backward;
    config.router_delayed_backward_enabled = delayed;
    config.fill_test_data = config.validate_data = false;
    config.router_routing_enabled = config.router_dynamic_routing_enabled = true;
    config.router_benchmark_metadata_enabled = config.router_local_input_staging_enabled = true;
    config.router_benchmark_metadata_validation_enabled = validate;
    config.router_benchmark_early_forward_rdma_enabled = early_rdma;
    // The reserved first-iteration workload traces staging release with detailed forwarding NVTX off.
    config.nvlink_forward_prepared_nvtx_enabled = prepared && !first_reserved;
    config.router_benchmark_staging_release_nvtx_enabled = split_transport;
    config.num_qps_per_peer = prepared ? 2 : 1;
    config.router_local_input_early_ready_enabled = split_transport;
    if (prepared && split_transport) config.nvlink_forward_notification_scheduling_mode = "complete_round";
    config.router_num_experts = nodes*gpus*experts_per_gpu;
    config.router_top_k = experts_per_gpu;
    config.nvlink_forwarding_enabled = config.nvlink_forward_synchronize_batches = true;
    config.nvlink_forward_completion_notifications_enabled = true;
    config.nvlink_forward_preparation_enabled = prepared;
    config.nvlink_forward_local_staging_prepared_enabled = prepared;
    config.nvlink_forward_submit_epilogue_enabled = prepared;
    config.nvlink_forward_prepared_atomic_ring_enabled = atomic_ring;
    config.nvlink_forward_local_batch_sync_enabled = batch_sync;
    config.local_forwarding_rdma_overlap_enabled = config.sequential_peer_transfers = prepared && split_transport;
    config.nvlink_forward_prepared_batch_chunks = event_forwarding ? 2 : 1;
    config.nvlink_forward_prepared_first_two_batch_chunks = event_forwarding ? 1 : 0;
    config.nvlink_forward_prepared_first_two_batch_padding_enabled = event_forwarding;
    config.nvlink_forward_prepared_remaining_batch_padding_enabled = event_forwarding;
    config.nvlink_forward_threshold_tokens = config.nvlink_forward_chunk_tokens = 1;
    config.local_iteration_sync_enabled = true;
    config.completion_timeout_ms = 10000;
    config.peers.push_back(PeerAddress{1, "mock-peer", 18515});
    check_borrowed_source_views(config);
    config.router_weighted_contributions_enabled = weighted;
    std::array<Rank, gpus> ranks;
    initialize_ranks(config, ranks, event_forwarding, first);
    if (first == FirstIteration::FailQuery) {
        auto& proxy = *ranks[0].proxy;
        try {
            proxy.reserve_benchmark_compute();
            throw std::logic_error("accepted a failed NVLink setup query");
        } catch (const std::runtime_error& error) {
            if (std::string(error.what()).find("completed NVLink setup event reported not ready") == std::string::npos)
                throw;
        }
        expect_error([&] { proxy.reserve_benchmark_compute(); });
        on_all_gpus([&](int gpu) { ranks[gpu].proxy->shutdown(); });
        return;
    }
    if (first_reserved) {
        const std::array<int32_t, nodes> domains{1, 0};
        for (int gpu = 0; gpu < gpus; ++gpu) {
            auto& rank = ranks[gpu];
            const auto before = setup_queries.load();
            if (!rank.proxy->reserve_benchmark_compute()) throw std::runtime_error("missing initial reservation");
            if (setup_queries.load() != before + 1 || BenchmarkRoutingTestAccess::completed_local_iterations(*rank.proxy) ||
                BenchmarkRoutingTestAccess::forward_completions(*rank.proxy) != std::pair<uint64_t, uint64_t>{})
                throw std::runtime_error("reservation did not finish exactly one query before dispatch");
            const auto allocations = rank.allocations.size();
            rank.proxy->reserve_benchmark_compute();
            const auto& pub = rank.proxy->router_notification_publication_buffers();
            if (!BenchmarkRoutingTestAccess::split_storage_reserved(*rank.proxy) ||
                setup_queries.load() != before + 1 || rank.allocations.size() != allocations ||
                pub.a_idx_capacity || pub.table_rows ||
                !pub.device_pooled_table.ptr || !rank.device_indices[0] ||
                rank.proxy->router_computation_scheduler_state().initialized)
                throw std::runtime_error("reservation installed a route or lost persistent storage");
            std::array<uint64_t, nodes> counts{};
            rank.proxy->configure_return_maps(domains.data(), nodes, tokens,
                reinterpret_cast<uintptr_t>(rank.packed_maps.data()), rank.packed_maps.size(), true);
            expect_error([&] { rank.proxy->start_return_maps(0, counts.data(), counts.data(), nodes); });
            if (gpu == 0) rank.bind_scatter(sizeof(rank.scatter_slab));
            else rank.proxy->bind_native_local_publication(1, nullptr, 0);
            if (epoch_receivers) rank.proxy->enable_epoch_receivers();
        }
    }
    std::function<void()> check_previous_peer_tables;
    const int forwards = delayed ? 6 : 3;
    for (int epoch = 0; epoch < forwards; ++epoch) {
        if (first_reserved) {
            // Caller admission also runs after intervening saved backwards.
            for (auto& rank : ranks) rank.proxy->check_benchmark_metadata_ready(epoch);
        }
        // Exercise early retirement on the second stack, including an unsaved
        // middle layer. The first stack checks the ordinary retirement order.
        const bool retire_before_done = delayed && epoch_receivers && epoch >= 3;
        std::atomic<int> finished_consumers{0};
        const bool hold_first_gather = first_reserved && epoch == 0;
        if (hold_first_gather) ranks.back().staging_event.ready.store(false);
        const bool hold_remote = !backward && prepared && split_transport && epoch == 2;
        const bool send_before_staging = hold_remote && early_rdma && atomic_ring && !batch_sync;
        std::array<std::pair<uint64_t, uint64_t>, gpus> before;
        for (int gpu = 0; gpu < gpus; ++gpu)
            before[gpu] = BenchmarkRoutingTestAccess::forward_completions(*ranks[gpu].proxy);
        std::atomic<int> installed{0};
        int peer_fd = -1;
        std::unique_ptr<IterationControlChannel> peer;
        std::future<void> done_reply;
        if (hold_remote) {
            peer = BenchmarkRoutingTestAccess::attach_peer(*ranks[0].proxy, peer_fd);
            std::memset(ranks[2].inputs[1], 0xee, row_bytes);
            // Every mock payload WR copies directly into the registered receive slice.
            for (auto& rank : ranks) std::memset(rank.rdma_receive, 0xee, tokens * row_bytes);
        }
        const auto exchange = [&](const std::string& phase) {
            const auto suffix = " gpu=0 iteration=" + std::to_string(epoch);
            if (peer->exchange(phase + " rank=1" + suffix, 10000) != phase + " rank=0" + suffix)
                throw std::runtime_error("wrong same-index iteration marker");
        };
        if (hold_remote) {
            auto& proxy = *ranks[0].proxy;
            if (!proxy.benchmark_metadata_reuse_available()) throw std::runtime_error("missing reuse capability");
            expect_error([&] { proxy.exchange_benchmark_metadata_reuse(0); });
            expect_error([&] { proxy.exchange_benchmark_metadata_reuse(epoch + 1); });
            auto reuse = std::async(std::launch::async, [&] { proxy.exchange_benchmark_metadata_reuse(epoch); });
            pollfd request{peer_fd, POLLIN, 0};
            if (::poll(&request, 1, 5000) != 1 || !(request.revents & POLLIN) ||
                reuse.wait_for(std::chrono::seconds(0)) != std::future_status::timeout)
                throw std::runtime_error("metadata reuse did not wait for its peer");
            exchange("metadata_reuse");
            reuse.get();
            expect_error([&] { proxy.exchange_benchmark_metadata_reuse(epoch); });
        }
        const auto release_peer = [&] {
            exchange("iteration_start");
            done_reply = std::async(std::launch::async, [&] { exchange("iteration_done"); });
        };
        std::future<void> delayed_install;
        if (event_forwarding && hold_remote) {
            auto& last = ranks.back();
            last.staging_event.queried.store(false);
            last.staging_event.ready.store(false);
            std::promise<void> locked;
            auto acquired = locked.get_future();
            delayed_install = std::async(std::launch::async, [&, locked = std::move(locked)]() mutable {
                auto reader = BenchmarkRoutingTestAccess::hold_compute_install(*last.proxy);
                locked.set_value();
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!last.staging_event.queried.load()) {
                    if (std::chrono::steady_clock::now() >= deadline)
                        throw std::runtime_error("local submitter waited for compute route installation");
                    std::this_thread::yield();
                }
                // GPU 7 has reached its staging fence. GPU 1 must still wait for it at the batch handshake.
                if (BenchmarkRoutingTestAccess::completed_local_iterations(*ranks[1].proxy) != uint64_t(epoch))
                    throw std::runtime_error("first local batch passed a pending source gather");
                last.staging_event.ready.store(true);
                for (auto& rank : ranks) {
                    while (BenchmarkRoutingTestAccess::completed_local_iterations(*rank.proxy) != uint64_t(epoch + 1)) {
                        if (std::chrono::steady_clock::now() >= deadline)
                            throw std::runtime_error("NVLink copies waited for the last compute route or scatter setup");
                        std::this_thread::yield();
                    }
                }
                if (ranks[2].inputs[1][0] != payload_value(epoch, 1, 1))
                    throw std::runtime_error("copy during installation used the wrong staged token");
            });
            acquired.get();
        }
        on_all_gpus([&](int gpu) {
            std::function<void()> after_install, before_staging;
            if (hold_first_gather && gpu == gpus - 1) {
                before_staging = [&] {
                    auto& last = ranks.back();
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (!last.staging_event.queried.load()) {
                        if (std::chrono::steady_clock::now() >= deadline)
                            throw std::runtime_error("warmed submitter skipped the first live gather event");
                        std::this_thread::yield();
                    }
                    if (BenchmarkRoutingTestAccess::completed_local_iterations(*last.proxy))
                        throw std::runtime_error("setup event released the first live batch");
                    last.staging_event.ready.store(true);
                };
            }
            if (gpu == 0 && prepared && split_transport && !early_rdma && epoch > 0) {
                before_staging = [&] {
                    if (epoch == 1)
                        check_previous_peer_tables = BenchmarkRoutingTestAccess::prepare_peer_tables_with_reader(
                            *ranks[0].proxy, epoch);
                    else
                        check_previous_peer_tables();
                };
            }
            if (hold_remote && gpu != gpus - 1) after_install = [&] { ++installed; };
            if (split_transport && epoch == 2 && gpu == gpus - 1) {
                // GPU 7 has not installed its forward route. GPU 0 must be
                // able to send to its same-index peer even at this point.
                if (epoch_receivers)
                    BenchmarkRoutingTestAccess::wait_for_early_send(*ranks[0].proxy, before[0].second);
                wait_for_staged_descriptor(ranks[0], epoch, 0);
                if (hold_remote) {
                    before_staging = [&] {
                        pollfd waiting{peer_fd, POLLIN, 0};
                        if (::poll(&waiting, 1, 5000) != 1 || !(waiting.revents & POLLIN))
                            throw std::runtime_error("rank zero did not reach the same-index start exchange");
                        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                        while (installed.load() < gpus - 1) {
                            if (std::chrono::steady_clock::now() >= deadline)
                                throw std::runtime_error("local route installation waited for another GPU");
                            std::this_thread::yield();
                        }
                        const auto state = ranks[2].proxy->router_computation_scheduler_state();
                        if (!event_forwarding && (state.iteration != static_cast<uint64_t>(epoch) || state.published_rows ||
                            !std::all_of(ranks[2].inputs[1], ranks[2].inputs[1] + row_bytes,
                                         [](uint8_t byte) { return byte == 0xee; })))
                            throw std::runtime_error("peer copy or gather prefix preceded the last staged receiver");
                        if (send_before_staging) {
                            expect_error([&] { ranks.back().proxy->finish_run(); });
                            release_peer();
                            for (int i = 0; i < gpus; ++i) {
                                while (BenchmarkRoutingTestAccess::forward_completions(*ranks[i].proxy).first ==
                                       before[i].first) {
                                    if (std::chrono::steady_clock::now() >= deadline)
                                        throw std::runtime_error("forward RDMA waited for staging or down preparation");
                                    std::this_thread::yield();
                                }
                                if (ranks[i].rdma_receive[0] != payload_value(epoch, i, 0))
                                    throw std::runtime_error("early RDMA used the wrong source row");
                            }
                            if (ranks.back().proxy->router_computation_scheduler_state().iteration_initialized ||
                                ranks[2].proxy->router_computation_scheduler_state().published_rows)
                                throw std::runtime_error("early RDMA landing exposed unready gather rows");
                        }
                    };
                    after_install = [&] {
                        // GPU 7 has installed its native binding but has not entered payload preparation.
                        // GPU 1 must now reach GPU 2 while GPU 0's remote start reply is still withheld.
                        wait_for_staged_descriptor(ranks[2], epoch, 1);
                        if (send_before_staging) return;
                        for (const auto& rank : ranks)
                            if (!std::all_of(rank.rdma_receive, rank.rdma_receive + tokens * row_bytes,
                                             [](uint8_t byte) { return byte == 0xee; }))
                                throw std::runtime_error("payload RDMA write preceded the remote start reply");
                        release_peer();
                    };
                }
            }
            run_benchmark_iteration(ranks[gpu], gpu, epoch, split_transport, prepared && split_transport,
                                    finished_consumers, after_install, before_staging, event_forwarding, backward,
                                    first_reserved, delayed, !(skip_middle && epoch % 3 == 1), retire_before_done);
        });
        if (delayed_install.valid()) delayed_install.get();
        if (done_reply.valid()) done_reply.get();
        uint64_t remote_chunks = 0;
        for (int token = 0; token < tokens; ++token) remote_chunks += destination_node(epoch, token) == 1;
        for (int i = 0; i < gpus; ++i) {
            const auto after = BenchmarkRoutingTestAccess::forward_completions(*ranks[i].proxy);
            const auto dispatches = backward && !delayed ? 2u : 1u;
            if (after.first - before[i].first != dispatches * remote_chunks ||
                after.second - before[i].second != dispatches * static_cast<uint64_t>(config.num_qps_per_peer))
                throw std::runtime_error("incorrect number of forward data writes or QP markers");
        }
        if (!epoch && !first_reserved) {
            const auto state = ranks[0].proxy->native_local_publication_state(epoch);
            if (state != (split_transport ? RDMA_PROXY_LOCAL_UNBOUND : RDMA_PROXY_LOCAL_INACTIVE))
                throw std::runtime_error("incorrect publication eligibility at startup");
            if (prepared && split_transport) {
                ranks[0].bind_scatter(sizeof(ranks[0].scatter_slab));
                // GPU 5 exercises the explicit prepare call and cancellation without a binding.
                for (int gpu = 1; gpu < gpus; ++gpu)
                    if (gpu != 5) ranks[gpu].proxy->bind_native_local_publication(1, nullptr, 0);
            }
        }
        for (int source = 0; source < gpus; ++source) {
            std::array<std::size_t, nodes> row{};
            for (int token = 0; token < tokens; ++token) {
                const int node = destination_node(epoch, token);
                const auto& rank = ranks[destination_gpu(epoch, source, node, first_reserved)];
                auto* input = rank.inputs[node*gpus + source] + row[node]++ * row_bytes;
                if (!std::all_of(input, input + row_bytes, [&](uint8_t v) {
                        return v == payload_value(epoch, source, token) + (backward && !delayed ? 128 : 0); }))
                    throw std::runtime_error("benchmark handoff forwarded incorrect payload");
            }
            if (retire_before_done) continue;
            for (int node = 0; node < nodes; ++node) {
                const auto& rank = ranks[destination_gpu(epoch, source, node, first_reserved)];
                const auto& table = rank.proxy->router_expert_metadata_for_source(node, source);
                const auto state = rank.proxy->router_expert_token_head_state_for_source(node, source);
                if (table.indices_view().size() != row[node]*experts_per_gpu ||
                    state.received_token_frontier != row[node])
                    throw std::runtime_error("incorrect benchmark source table or completion frontier");
            }
        }
        if (epoch > 0 || first_reserved) {
            for (int gpu = 0; gpu < gpus; ++gpu) {
                auto& rank = ranks[gpu];
                // The worker may shut down directly after the last iteration.
                if (epoch == 2 && gpu == 0 && !delayed) {
                    if (hold_remote) expect_error([&] { rank.proxy->exchange_benchmark_metadata_reuse(epoch + 1); });
                    continue;
                }
                expect_error([&] { rank.proxy->retire_borrowed_benchmark_routing(epoch - 1); });
                if (!retire_before_done) {
                    if (epoch + 1 < forwards)
                        expect_error([&] { rank.proxy->check_benchmark_metadata_ready(epoch + 1); });
                    rank.proxy->retire_borrowed_benchmark_routing(epoch);
                }
                expect_error([&] { rank.proxy->cancel_early_up(epoch); });
                expect_error([&] { rank.proxy->retire_borrowed_benchmark_routing(epoch); });
                expect_error([&] { (void)rank.proxy->router_expert_metadata_for_source(0, 0); });
                rank.poison_expert_records();
                rank.poison_source_route();
                uint64_t count{}, num_tokens{}, top_k{};
                const auto query_size = [&] {
                    rank.proxy->copy_original_router_assignments(nullptr, nullptr, 0, count, num_tokens, top_k);
                };
                if (borrow_source(epoch, gpu) || (prepared && split_transport && epoch == 2) || (delayed && epoch >= 3) ||
                    (first_reserved && epoch == 0)) {
                    expect_error(query_size);
                    expect_error([&] { (void)rank.proxy->outgoing_token_indices(0); });
                } else {
                    query_size();
                    if (count != rank.source_r.size()) throw std::runtime_error("retirement lost an owned route");
                }
            }
        }
        if (stop != BackwardStop::None && epoch == 0) {
            release_test_gradients(ranks, 0, 1, stop == BackwardStop::BeforeLastAcceptance);
            on_all_gpus([&](int gpu) { ranks[gpu].proxy->shutdown(); });
            return;
        }
        if (delayed && !epoch_receivers && epoch == 0) {
            // A rejected tentative backward can be followed by a forward
            // at the same transport epoch and a later retry of context zero.
            for (auto& rank : ranks) {
                rank.proxy->prepare_backward_receivers(0, 1);
                rank.proxy->resolve_backward_receivers(0, false);
                expect_error([&] { rank.proxy->run_backward_payload(0); });
            }
        }
        if (!delayed || epoch % 3 != 2) continue;
        // The exchange records (including x3/x4 and expert lists) have been poisoned.
        // Replaying a context must reproduce its exact maps, packed rows and gradient payload.
        uint64_t operation = epoch == 2 ? 3 : (skip_middle ? 8 : 9), vote_round = 0;
        for (int id = epoch; id > epoch - 3; --id) {
            // Run the mixed route both with a delayed receiver and with
            // dispatch withheld. Route 1 has an empty local phase.
            std::optional<std::array<uint64_t, gpus>> prepared_rows;
            const bool unsaved = skip_middle && id % 3 == 1;
            const bool delay_receiver = epoch_receivers && id == 2 && !skip_middle;
            const bool released = epoch_receivers && !delay_receiver && !unsaved;
            if (released) {
                prepared_rows = release_test_gradients(ranks, id, operation);
            } else if (!epoch_receivers && epoch == 2 && !unsaved) {
                vote_backward(ranks, id, operation, ++vote_round, true);
                prepared_rows = vote_backward(ranks, id, operation++, ++vote_round, false);
            }
            const auto markers = BenchmarkRoutingTestAccess::forward_completions(*ranks[0].proxy).second;
            on_all_gpus([&](int gpu) {
                auto& rank = ranks[gpu];
                if (unsaved) {
                    expect_error([&] { rank.proxy->activate_saved_forward(id); });
                    return;
                }
                auto& forward = rank.forwards[id % 3];
                std::optional<uint64_t> rows;
                if (delay_receiver) {
                    if (gpu == gpus - 1)
                        BenchmarkRoutingTestAccess::wait_for_early_send(*ranks[0].proxy, markers);
                    stage_test_gradient(rank, gpu, id, forward);
                    rows = rank.proxy->prepare_backward_receivers(id, operation);
                } else if (prepared_rows) rows = (*prepared_rows)[gpu];
                else rank.proxy->activate_saved_forward(id);
                if (rank.proxy->original_router_experts() != forward.expert_ids ||
                    rank.proxy->original_router_weights() != forward.weights)
                    throw std::runtime_error("restored source assignments disagree with original forward");
                if (rows) {
                    dispatch_test_gradient(rank, gpu, id, forward, rows, released);
                } else {
                    const std::array<int32_t, nodes> domain_nodes{1, 0};
                    std::array<uint64_t, nodes> counts{};
                    rank.proxy->build_inter_node_combine_rows(domain_nodes.data(), nodes, tokens,
                        rank.inter_rows.data(), rank.inter_rows.size());
                    rank.proxy->build_intra_node_combine_rows(domain_nodes.data(), nodes, tokens,
                        rank.combine_rows.data(), rank.combine_rows.size(), counts.data());
                    if (rank.inter_rows != forward.inter_rows || rank.combine_rows != forward.intra_rows)
                        throw std::runtime_error("restored combine maps disagree with original forward");
                    dispatch_test_gradient(rank, gpu, id, forward);
                }
                rank.proxy->complete_iteration_step(id);
                expect_error([&] { rank.proxy->activate_saved_forward(id); });
            });
            if (unsaved) continue;
            if (epoch_receivers) ++operation;
            check_gradient_rows(ranks, id, first_reserved, /*local_only=*/false);
        }
    }
    if (backward) {
        if (epoch_receivers)
            BenchmarkRoutingTestAccess::check_early_receive(*ranks[0].proxy, ranks[0].rdma_receive);
        on_all_gpus([&](int gpu) { ranks[gpu].proxy->finish_run(); ranks[gpu].proxy->shutdown(); });
        return;
    }
    std::unique_ptr<IterationControlChannel> withheld_peer;
    int withheld_fd = -1;
    if (batch_sync) {
        // Shut down with the remote phase still closed. In the event-backed
        // run, also abandon a sender after its local handoff, before route install.
        ranks[0].proxy->retire_borrowed_benchmark_routing(2);
        withheld_peer = BenchmarkRoutingTestAccess::attach_peer(*ranks[0].proxy, withheld_fd);
        for (int gpu = 0; gpu < gpus; ++gpu) {
            auto& rank = ranks[gpu];
            if (event_forwarding && gpu == 1) {
                rank.source_x4.fill(0x80); // Both staged rows go from GPU 1 to GPU 2, in separate batches.
                for (int row = 0; row < tokens; ++row)
                    std::memset(rank.inputs[gpu] + row * row_bytes, 40 + row, row_bytes);
                RdmaProxyBenchmarkLocalStaging staging{sizeof(staging), 4, tokens, rank.source_x4.data(),
                                                       &rank.staging_event};
                rank.proxy->start_benchmark_local_forwarding(3, staging);
                expect_error([&] { rank.proxy->finish_run(); });
            } else {
                check_empty_device_indices(rank, 3, true, event_forwarding);
            }
        }
        pollfd waiting{withheld_fd, POLLIN, 0};
        if (::poll(&waiting, 1, 5000) != 1 || !(waiting.revents & POLLIN))
            throw std::runtime_error("early transport did not start on the empty route");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (const auto& rank : ranks) {
            while (BenchmarkRoutingTestAccess::completed_local_iterations(*rank.proxy) != 4) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("empty staging phase waited for payload startup");
                std::this_thread::yield();
            }
        }
        if (event_forwarding) {
            for (int row = 0; row < tokens; ++row) {
                const auto* begin = ranks[2].inputs[1] + row * row_bytes;
                if (!std::all_of(begin, begin + row_bytes, [row](uint8_t value) { return value == 40 + row; }))
                    throw std::runtime_error("early forwarding lost a packed row across batches");
            }
        }
    } else {
        if (prepared && split_transport) {
            // Even after retiring route two, a stale reply cannot authorize overwriting its buffers.
            auto& proxy = *ranks[7].proxy;
            int fd;
            auto peer = BenchmarkRoutingTestAccess::attach_peer(proxy, fd);
            auto reply = std::async(std::launch::async, [&] {
                return peer->exchange("metadata_reuse rank=1 gpu=7 iteration=2", 5000);
            });
            expect_error([&] { proxy.exchange_benchmark_metadata_reuse(3); });
            if (reply.get() != "metadata_reuse rank=0 gpu=7 iteration=3")
                throw std::runtime_error("metadata reuse sent the wrong epoch");
            expect_error([&] { proxy.exchange_benchmark_metadata_reuse(3); });
            expect_error([&] { proxy.prepare_routing(3); });
        }
        check_final_borrowed_install(ranks[1], 3, {tokens}, false, validate ? "invalid token index" : nullptr);
        check_final_borrowed_install(ranks[2], 3, {0}, true,
                                     ranks[2].weighted ? "device weight slot disagrees" : "device index slot disagrees");
        std::unique_ptr<IterationControlChannel> wrong_peer;
        int wrong_fd;
        if (prepared && split_transport && early_rdma)
            wrong_peer = BenchmarkRoutingTestAccess::attach_peer(*ranks[3].proxy, wrong_fd);
        check_empty_device_indices(ranks[3], 3, split_transport);
        if (wrong_peer) {
            const auto before = BenchmarkRoutingTestAccess::forward_completions(*ranks[3].proxy);
            if (wrong_peer->exchange("iteration_start rank=1 gpu=3 iteration=2", 5000) !=
                    "iteration_start rank=0 gpu=3 iteration=3")
                throw std::runtime_error("missing start request for failed generation");
            try {
                ranks[3].proxy->run_iteration_payload(3);
                throw std::logic_error("coordinator accepted stale peer acknowledgement");
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("expected peer marker") == std::string::npos) throw;
            }
            expect_error([&] { ranks[3].proxy->run_iteration_payload(3); });
            if (BenchmarkRoutingTestAccess::forward_completions(*ranks[3].proxy) != before)
                throw std::runtime_error("failed startup posted forward work");
        }
        if (split_transport) {
            check_cancelled_publication(ranks[5], 5, false);
            check_cancelled_publication(ranks[6], 6, true, prepared);
        }
        check_final_borrowed_install(ranks[4], 3, {1, 0}, false, validate ? "not monotonic" : nullptr);
    }
    const auto shutdown_start = std::chrono::steady_clock::now();
    on_all_gpus([&](int gpu) { ranks[gpu].proxy->shutdown(); });
    if (withheld_peer && std::chrono::steady_clock::now() - shutdown_start >= std::chrono::seconds(5))
        throw std::runtime_error("shutdown waited for an abandoned peer handshake");
    expect_error([&] { (void)ranks[0].proxy->router_expert_metadata_for_source(0, 0); });
    for (int gpu : {0, 1}) {
        ranks[gpu].poison_source_route();
        uint64_t count{}, num_tokens{}, top_k{};
        expect_error([&] {
            ranks[gpu].proxy->copy_original_router_assignments(nullptr, nullptr, 0, count, num_tokens, top_k);
        });
    }
    ranks[0].poison_expert_records();
}
}

int main() {
    Logger::instance().set_level(LogLevel::kError);
    for (bool backward : {false, true}) run_local_stack(backward);
    run_local_stack(false, /*fixed_order=*/true);
    run_local_stack(false, /*fixed_order=*/true, /*epoch_receivers=*/true);
    run_local_stack(true, /*fixed_order=*/false, /*epoch_receivers=*/true);
    run_local_stack(true, /*fixed_order=*/true);
    run_local_stack(true, /*fixed_order=*/true, /*epoch_receivers=*/true);
    for (bool validate : {false, true}) check_split_receive_copy(validate);
    for (bool prepared : {false, true}) run(prepared, true, false);
    run(false, true, true);
    run(true, false, true);
    run(true, false, true, false, false, false);
    run(true, false, true, true);
    run(true, false, true, true, true);
    run(true, false, true, true, true, true, /*pooled=*/true);
    run(true, true, true, true, false, true, /*pooled=*/true, /*weighted=*/true);
    run(true, false, true, true, true, true, /*pooled=*/true, /*weighted=*/true, /*event_forwarding=*/true);
    run(true, false, true, true, true, true, /*pooled=*/true, /*weighted=*/true,
        /*event_forwarding=*/true, /*backward=*/true);
    run(true, false, true, true, true, true, /*pooled=*/true, /*weighted=*/true,
        /*event_forwarding=*/true, /*backward=*/true, FirstIteration::Reserved);
    for (bool skip_middle : {false, true})
        run(true, false, true, true, true, true, true, true, true, true, FirstIteration::Reserved,
            /*delayed=*/true, skip_middle);
    for (bool skip_middle : {false, true})
        run(true, false, true, true, true, true, true, true, true, true, FirstIteration::Reserved,
            /*delayed=*/true, skip_middle, /*epoch_receivers=*/true);
    for (auto stop : {BackwardStop::BeforeLastAcceptance, BackwardStop::BeforePayload})
        run(true, false, true, true, true, true, true, true, true, true, FirstIteration::Reserved,
            /*delayed=*/true, /*skip_middle=*/false, /*epoch_receivers=*/true, stop);
    run(true, false, true, false, true, true, /*pooled=*/true, /*weighted=*/true,
        /*event_forwarding=*/true, /*backward=*/false, FirstIteration::FailQuery);
}
