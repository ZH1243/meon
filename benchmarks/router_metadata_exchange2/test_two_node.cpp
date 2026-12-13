#include "two_node_layout.hpp"
#include "benchmark_route_views.hpp"
#include "rdma_transport.hpp"
#include "router_routing.hpp"
#include "logging.hpp"
#include <cstring>
#include <iostream>
#include <vector>

void check(bool ok) { if (!ok) throw std::runtime_error("two-node contract test failed"); }
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected);
}
void test_benchmark_route_views(bool weighted, bool slots, rme2::two::Geometry geometry) {
    using namespace rme2;
    constexpr int tokens = 32;
    const uint64_t epoch = (uint64_t{1} << 32) + 3;
    const int nodes = geometry.num_nodes, world = geometry.source_count();
    const int k = geometry.top_k, capacity = tokens * k;
    const int header = geometry.expert_words(), last = 7 + geometry.local_experts();
    const auto words = two::words(capacity, weighted, slots, geometry);
    const auto route_offset = two::x3_x4_offset(capacity, weighted, slots, geometry);
    check((route_offset + (nodes == 2 ? two::x3_x4_bytes(tokens) / 4 : 0)) == words);
    check(receiver::flags_offset(capacity, weighted, slots, geometry) >= words * 4);
    std::vector<int32_t> arena(words);
    std::array<int32_t*, two::sources> records{};
    for (int rank = 0; rank < world; ++rank) {
        const auto offset = two::record_offset(rank, capacity, weighted, slots, geometry);
        check(offset >= size_t(geometry.directory_size()));
        check(offset + two::stride(capacity, weighted, slots, geometry) <= route_offset);
        records[rank] = arena.data() + offset;
    }
    std::array<Installed, two::sources> installed{};
    for (int rank = 0; rank < world; ++rank) {
        auto* h = records[rank];
        h[0] = two::magic;
        h[1] = two::record_version(weighted, slots, geometry);
        h[2] = int32_t(uint32_t(epoch));
        h[3] = int32_t(epoch >> 32);
        h[4] = rank;
        h[last] = rank;
        const auto bytes = two::record_bytes(rank, weighted, slots, geometry);
        two::check_received(h, capacity, epoch, rank, 0, bytes, weighted, slots, geometry);
        auto mismatch = geometry;
        mismatch.top_k = k == 4 ? 8 : 4;
        rejects([&] { two::check_received(h, capacity, epoch, rank, 0, bytes, weighted, slots, mismatch); });
        rejects([&] { two::check_received(h, capacity, epoch, rank, 0, bytes, !weighted, false, geometry); });
        if (weighted && rank) {
            rejects([&] { two::check_received(h, capacity, epoch, rank, 0, two::record_bytes(rank, false, false, geometry), true, slots, geometry); });
            std::vector<float> weights(rank, rank / 16.0f);
            std::memcpy(h + header + rank, weights.data(), rank * sizeof(float));
            if (slots) std::memset(h + header + 2 * rank, rank % k, rank);
        }
        install(installed[rank], h + 6, rank ? h + header : nullptr, tokens, epoch, false, geometry.local_experts(), k);
    }
    int32_t remote_x3[] = {2, 7};
    uint8_t remote_x4[] = {0x80, 3};
    two::InstalledX3X4 remote{remote_x3, remote_x4, 2, epoch};
    std::vector<int32_t> storage((receiver::source_snapshot_bytes(tokens, weighted, k, nodes) + 3) / 4);
    const auto local = receiver::source_snapshot(storage.data(), tokens, weighted, k, nodes);
    check(local.x3 == local.r + capacity * (weighted ? 2 : 1));
    if (weighted) check(local.weights == reinterpret_cast<float*>(local.r + capacity));
    check(local.x4 + nodes * tokens == reinterpret_cast<uint8_t*>(storage.data() + storage.size()));
    local.node_offsets[1] = 3;
    local.node_offsets[2] = 7;
    int event;
    for (int node = 0; node < nodes; ++node) {
        const auto staged = local_staging_view(epoch, node, tokens, local, &event, nodes);
        check(staged.struct_size == sizeof(staged) && staged.epoch == epoch && staged.staging_event == &event);
        check(staged.rows == (node ? 4u : 3u) && staged.x4 == local.x4 + local.node_offsets[node]);
    }
    local.node_offsets[1] = 0;
    check(local_staging_view(epoch, 0, tokens, local, &event, nodes).rows == 0);
    local.node_offsets[1] = -1;
    rejects([&] { local_staging_view(epoch, 1, tokens, local, &event, nodes); });
    local.node_offsets[1] = 3;
    rejects([&] { local_staging_view(epoch, 0, tokens, local, nullptr, nodes); });
    std::vector<RdmaProxyBenchmarkSource> sources(world);
    RdmaProxyBenchmarkScoreRouting scores{};
    auto& extended = scores.weighted;
    auto& route = extended.routing;
    RdmaProxyBenchmarkHostRoute host{};
    const auto size = slots ? sizeof(scores) : weighted ? sizeof(extended) : sizeof(route);
    route.struct_size = size;
    host.struct_size = sizeof(host);
    auto collect = [&](uint64_t requested, int capacity = -1) {
        collect_benchmark_route_views(requested, tokens, installed, remote, local,
                                      sources.data(), capacity < 0 ? world : capacity, &route, &host, slots, k, nodes);
    };
    collect(epoch);
    check(route.num_sources == world && route.sources == sources.data() && route.struct_size == size);
    if (weighted) check(extended.local_weights == local.weights && !extended.source_weights[0]);
    for (int rank = 0; rank < world; ++rank) {
        check(sources[rank].offsets == installed[rank].offsets && sources[rank].indices == installed[rank].indices);
        check(sources[rank].count == static_cast<uint64_t>(rank));
        if (weighted && rank) {
            check(extended.source_weights[rank] == reinterpret_cast<const float*>(installed[rank].indices + rank));
            check(extended.source_weights[rank][rank - 1] == rank / 16.0f);
            if (slots) {
                check(scores.source_slots[rank] == reinterpret_cast<const uint8_t*>(installed[rank].indices + 2*rank));
                check(scores.source_slots[rank][rank - 1] == rank % k);
            }
        }
    }
    if (nodes == 1) check(!route.remote_x3 && !route.remote_x4 && !route.remote_count);
    else check(route.remote_x3 == remote_x3 && route.remote_x4 == remote_x4 && route.remote_count == 2);
    check(!route.device_r && !route.device_node_offsets && !route.device_x3 && !route.device_x4);
    check(host.node_offset_count == uint64_t(nodes + 1) && host.packed_count == uint64_t(local.node_offsets[nodes]) && host.assignment_count == uint64_t(capacity));
    check(host.node_offsets == local.node_offsets && host.x3 == local.x3 && host.x4 == local.x4 && host.r == local.r);
    rejects([&] { collect(epoch, world - 1); });
    --host.struct_size;
    rejects([&] { collect(epoch); });
    host.struct_size = sizeof(host);
    --route.struct_size;
    rejects([&] { collect(epoch); });
    route.struct_size = size;

    // Reuse the descriptors for an empty generation. A stale last source or
    // remote slice must leave every output from the previous handoff intact.
    for (int rank = 0; rank < world; ++rank) {
        records[rank][last] = 0;
        install(installed[rank], records[rank] + 6, nullptr, tokens, epoch + 1, false, geometry.local_experts(), k);
    }
    local.node_offsets[1] = local.node_offsets[2] = 0;
    if (nodes == 2) rejects([&] { collect(epoch + 1); });  // Remote view is stale.
    remote = {nullptr, nullptr, 0, epoch + 1};
    installed[world - 1].iteration = epoch;
    rejects([&] { collect(epoch + 1); });
    check(sources.back().count == world - 1 && sources[1].count == 1);
    check(route.remote_count == (nodes == 2 ? 2u : 0u) && host.packed_count == (nodes == 2 ? 7u : 3u));
    installed[world - 1].iteration = epoch + 1;
    installed[world - 1].count = 1;  // A live prefix needs an index pointer.
    rejects([&] { collect(epoch + 1); });
    installed[world - 1].count = 0;
    collect(epoch + 1);
    check(!route.remote_count && !route.remote_x3 && !route.remote_x4 && !host.packed_count);
    for (const auto& view : sources) check(view.offsets && !view.indices && !view.count);
    if (weighted)
        for (auto ptr : extended.source_weights) check(!ptr);
    if (slots)
        for (auto ptr : scores.source_slots) check(!ptr);
    rejects([&] { collect(epoch); });
}

void test_device_index_endpoint(bool weighted, bool direct_weights = false,
                                rme2::two::Geometry geometry = {}, bool slots = false) {
    const int capacity = 32 * geometry.top_k;
    const auto gpu_bytes = rme2::two::remote_slot_bytes(capacity, direct_weights);
    rme2::MetadataEndpoint endpoint;
    endpoint.direct_weights = direct_weights;
    endpoint.host.node_rank = 1;
    endpoint.host.gpu_index = 3;
    endpoint.host.recv_buffer = {0x10000, 17, 18, 4096};
    endpoint.host.qps.resize(1);
    const auto legacy = endpoint.serialize();
    check(legacy == rdma_proxy::serialize_peer_info(endpoint.host));
    check(!rme2::MetadataEndpoint::parse(legacy, 0).indices.addr);
    rejects([&] { rme2::MetadataEndpoint::parse(legacy, gpu_bytes); });

    endpoint.indices = {0x20000, 21, 22, gpu_bytes};
    const auto direct = endpoint.serialize();
    const auto parse = [&](const std::string& descriptor, size_t bytes) {
        return rme2::MetadataEndpoint::parse(descriptor, bytes, direct_weights);
    };
    const auto peer = parse(direct, gpu_bytes);
    check(peer.host.node_rank == 1 && peer.host.gpu_index == 3 && peer.host.recv_buffer.rkey == 18);
    check(peer.indices.addr == endpoint.indices.addr && peer.indices.rkey == 22 && peer.indices.length == gpu_bytes);
    check(peer.direct_weights == direct_weights);
    rejects([&] { rme2::MetadataEndpoint::parse(direct, gpu_bytes, !direct_weights); });
    rejects([&] { parse(direct, 0); });
    rejects([&] { parse(direct, gpu_bytes - 4); });
    rejects([&] { parse(direct.substr(0, direct.find('\n')), gpu_bytes); });
    rejects([&] { parse("unknown_indices_v2 131072 22 8192\n" + legacy, gpu_bytes); });
    endpoint.indices.addr++;
    rejects([&] { parse(endpoint.serialize(), gpu_bytes); });
    endpoint.indices.addr = endpoint.host.recv_buffer.addr;
    rejects([&] { parse(endpoint.serialize(), gpu_bytes); });
    // Every source's live values are mirrored from its outbound relay record.
    // The incoming host record still holds the complete compact payload.
    constexpr uint64_t send = 0x400000;
    for (int node = 0; node < 2; ++node)
        for (int source = 0; source < 8; ++source)
            for (int count : {0, 1, capacity / 3, capacity}) {
                const auto writes = rme2::device_route_writes(send, peer.indices, node, source, capacity,
                                                              count, weighted, direct_weights, slots, geometry);
                const auto disabled = rme2::device_route_writes(send, {}, node, source, capacity,
                                                                count, weighted, direct_weights, slots, geometry);
                check(!disabled[0].bytes && !disabled[1].bytes);
                const auto& prefix = writes[0];
                const auto& weights = writes[1];
                check(prefix.bytes == size_t(count) * sizeof(int32_t));
                check(weights.bytes == (direct_weights ? prefix.bytes : 0));
                if (!count) continue;
                const int outbound_slot = (node == 0 ? 8 : 0) + source;
                const auto record = rme2::two::record_offset(outbound_slot, capacity, weighted, slots, geometry);
                const int header_bytes = geometry.num_experts == 256 ? 96 : 64;
                check(prefix.from == send + record * sizeof(int32_t) + header_bytes);
                check(prefix.to == peer.indices.addr + size_t(source) * capacity * sizeof(int32_t));
                check(prefix.rkey == peer.indices.rkey && prefix.to + prefix.bytes <= peer.indices.addr + gpu_bytes);
                if (direct_weights) {
                    check(weights.from == prefix.from + prefix.bytes);
                    check(weights.to == peer.indices.addr + size_t(8 + source) * capacity * sizeof(float));
                    check(weights.rkey == peer.indices.rkey && weights.to + weights.bytes <= peer.indices.addr + gpu_bytes);
                    check(rme2::two::device_weights_offset(source, capacity, true) == size_t(16 + source) * capacity);
                }
            }
}

void test_x3_x4(const std::vector<std::size_t>& indices, const std::vector<uint8_t>& masks,
                int tokens, int source) {
    namespace two = rme2::two;
    const uint64_t iteration = (uint64_t(1) << 32) + 19;
    const int count = int(indices.size()), destination = source ^ 8;
    check(indices.size() == masks.size());
    const size_t bytes = two::x3_x4_bytes(count);
    std::vector<int32_t> storage((two::x3_x4_bytes(tokens) + 3) / 4, -1);
    auto* h = storage.data();
    std::fill(h, h + two::header_words, 0);
    h[0] = two::x3_x4_magic; h[1] = two::version;
    h[2] = int32_t(uint32_t(iteration)); h[3] = int32_t(iteration >> 32);
    h[4] = source; h[5] = destination; h[6] = count;
    auto* x3 = h + two::header_words;
    auto* x4 = reinterpret_cast<uint8_t*>(x3 + count);
    std::copy(indices.begin(), indices.end(), x3);
    std::copy(masks.begin(), masks.end(), x4);
    two::InstalledX3X4 view;
    const auto install = [&](size_t length, bool validate = true) {
        two::install_x3_x4(view, h, tokens, iteration, source, destination, length, validate);
    };
    install(bytes);
    check(view.x3 == x3 && view.x4 == x4 && view.count == count && view.iteration == iteration);
    check(std::equal(indices.begin(), indices.end(), view.x3));
    check(std::equal(masks.begin(), masks.end(), view.x4));
    rejects([&] { install(bytes - 1); });
    rejects([&] { install(bytes + 1); });
    for (int field : {0, 1, 2, 3, 4, 5, 7, 15}) {
        h[field] ^= 1;
        rejects([&] { install(bytes, false); }); // structural checks survive skip-index-validation
        h[field] ^= 1;
    }
    h[6] = tokens + 1; rejects([&] { install(bytes, false); });
    h[6] = -1; rejects([&] { install(bytes, false); });
    h[6] = count;
    if (count) {
        const auto saved_token = x3[0];
        x3[0] = tokens; rejects([&] { install(bytes); });
        install(bytes, false); x3[0] = saved_token;
        const auto saved_mask = x4[0];
        x4[0] = 0; rejects([&] { install(bytes); }); x4[0] = saved_mask;
    }
    // Reuse a full record for an empty next iteration; no stale payload exposed.
    h[6] = 0; ++h[2];
    two::install_x3_x4(view, h, tokens, iteration + 1, source, destination, two::x3_x4_bytes(0), true);
    check(view.count == 0 && view.iteration == iteration + 1 && view.x4 == reinterpret_cast<const uint8_t*>(view.x3));
}
int main() {
    try {
        namespace two = rme2::two;
        rdma_proxy::Logger::instance().set_level(rdma_proxy::LogLevel::kError);
        constexpr int tokens = 257, capacity = tokens * 8;
        for (bool weighted : {false, true}) test_device_index_endpoint(weighted);
        for (int experts : {64, 128, 256}) {
            for (int k : {4, 8, 16}) {
                const two::Geometry geometry{experts, k};
                check(geometry.valid() && geometry.local_experts() == experts / 16);
                test_benchmark_route_views(false, false, geometry);
                test_benchmark_route_views(true, false, geometry);
                test_benchmark_route_views(true, true, geometry);
                test_device_index_endpoint(true, true, geometry, true);
                const two::Geometry local{experts, k, 1};
                check(local.valid() && local.local_experts() == experts / 8 && local.receiver_records() == 8);
                test_benchmark_route_views(false, false, local);
                test_benchmark_route_views(true, false, local);
                test_benchmark_route_views(true, true, local);
            }
        }
        test_device_index_endpoint(true, true);
        for (int source = 0; source < 16; ++source) {
            rdma_proxy::ProxyConfig c;
            c.num_nodes = 2; c.num_gpus_per_node = 8; c.num_tokens = tokens;
            c.node_rank = source / 8; c.local_gpu_index = source % 8;
            c.router_num_experts = 128; c.router_top_k = 8;
            c.router_routing_enabled = true; c.mock_mode = true;
            c.router_seed = UINT64_MAX - source;
            rdma_proxy::RouterRouting routing(c); routing.initialize();
            int base = 0;
            for (int dest = 0; dest < 16; ++dest) {
                auto m = routing.expert_metadata_for_gpu(dest / 8, dest % 8);
                std::vector<int32_t> record(two::header_words + m.expert_token_indices.size());
                auto* h = record.data();
                const uint64_t iteration = (uint64_t(1) << 32) + 17;
                h[0] = two::magic; h[1] = two::version;
                h[2] = int32_t(uint32_t(iteration)); h[3] = int32_t(iteration >> 32);
                h[4] = source; h[5] = dest; h[6] = base;
                std::copy(m.expert_offsets.begin(), m.expert_offsets.end(), h + 7);
                std::copy(m.expert_token_indices.begin(), m.expert_token_indices.end(), h + two::header_words);
                size_t bytes = record.size() * 4;
                two::check_received(h, capacity, iteration, source, dest, bytes);
                rme2::Installed view;
                rme2::install(view, h + 6, h + two::header_words, tokens, iteration, true, 8);
                check(view.offsets == h + 7 && view.indices == h + two::header_words);
                check(view.count == int(m.expert_token_indices.size()));
                base += view.count;
                rejects([&] { two::check_received(h, capacity, iteration + 1, source, dest, bytes); });
                rejects([&] { two::check_received(h, capacity, iteration, source ^ 1, dest, bytes); });
                rejects([&] { two::check_received(h, capacity, iteration, source, dest ^ 8, bytes); });
                rejects([&] { two::check_received(h, capacity, iteration, source, dest, bytes - 1); });
                h[15] = capacity + 1;
                rejects([&] { two::check_record(h, capacity, iteration, source, dest); });
                h[6] = 0; std::fill(h + 7, h + 16, 0);
                view.heads.fill(9); view.tails.fill(7);
                two::check_received(h, capacity, iteration, source, dest, two::record_bytes(0));
                rme2::install(view, h + 6, h + 16, tokens, iteration, true, 8);
                check(view.count == 0 && view.heads[0] == 0 && view.tails[7] == 0);
                h[0] = 0;
                rejects([&] { two::check_record(h, capacity, iteration, source, dest); });
            }
            check(base == capacity);
            test_x3_x4(routing.token_indices_for_node(1 - c.node_rank),
                       routing.token_masks_for_node(1 - c.node_rank), tokens, source);
        }
        test_x3_x4({}, {}, tokens, 0);
        test_x3_x4({256}, {128}, tokens, 15); // odd-byte record length and partial payload
        test_x3_x4({0, 4, 1}, {128, 128, 1}, tokens, 7); // stable mask order, not globally sorted x3
        rejects([&] { test_x3_x4({4, 0}, {128, 128}, tokens, 7); });
        rejects([&] { test_x3_x4({0, 1}, {1, 128}, tokens, 7); });
        for (int s = 0; s < 16; ++s) {
            check(two::record_offset(s, capacity) + two::stride(capacity) <= two::words(capacity));
            if (s) check(two::record_offset(s, capacity) == two::record_offset(s - 1, capacity) + two::stride(capacity));
        }
        check(two::record_offset(15, capacity) + two::stride(capacity) == two::x3_x4_offset(capacity));
        check(two::x3_x4_offset(capacity) * 4 + two::x3_x4_bytes(tokens) <= two::words(capacity) * 4);
        check(two::directory_words == 17 * two::header_words);
        rejects([&] { two::send_id(0, 0); });
        rejects([&] { two::send_id(UINT64_MAX, 0); });
        rejects([&] { two::send_id(3, 9); });
        check(two::send_id(3, 7) == 55);
        check(two::send_id(3, two::x3_x4_tag) == 56);
        two::CompletionProgress progress(5);
        rejects([&] { progress.complete_send(two::send_id(4, 0)); });
        rejects([&] { progress.receive_source(4, 0); });
        rejects([&] { progress.receive_source(5, 9); });
        for (int s = 7; s >= 0; --s) {
            check(!progress.complete());
            progress.complete_send(two::send_id(5, s));
            rejects([&] { progress.complete_send(two::send_id(5, s)); });
            check(progress.receive_source(5, s) == s);
            check(!progress.complete()); // delivery is not installation
            progress.installed(s);
            rejects([&] { progress.receive_source(5, s); });
        }
        check(!progress.complete()); // all expert tables alone no longer complete an iteration
        progress.complete_send(two::send_id(5, two::x3_x4_tag));
        check(progress.receive_source(5, two::x3_x4_tag) == two::x3_x4_tag);
        check(!progress.complete());
        progress.installed(two::x3_x4_tag);
        check(progress.complete());
        rejects([&] { progress.receive_source(5, two::x3_x4_tag); });
        rejects([&] { progress.complete_send(two::send_id(5, two::x3_x4_tag)); });
        // Incoming x3/x4 can complete first; the final outgoing send still gates reuse.
        two::CompletionProgress early(6);
        early.installed(early.receive_source(6, two::x3_x4_tag));
        for (int s = 0; s < 8; ++s) {
            early.installed(early.receive_source(6, s));
            early.complete_send(two::send_id(6, s));
        }
        check(!early.complete());
        early.complete_send(two::send_id(6, two::x3_x4_tag));
        check(early.complete());
        std::cout << "two-node expert/x3/x4 routing, record identity, bounds, installation and completion: PASS\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
