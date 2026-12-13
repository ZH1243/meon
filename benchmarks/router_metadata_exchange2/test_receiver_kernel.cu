// Remote-only, eight peer-accessible GPUs; exercises the actual exchange and
// receiver kernels without Python, CuTe, IPC setup, or an RDMA fabric.
#include "exchange.cuh"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
__global__ void delay(uint64_t cycles) {
    const auto begin = clock64();
    while (clock64() - begin < cycles) __nanosleep(256);
}
// Stand in for work queued after the receiver: read its host output on the
// work stream without any intervening CPU synchronization. A delayed producer
// must not let this consumer observe stale headers or partially copied payloads.
__global__ void consume_host(const int32_t* arena, const int32_t* host, int node,
                              int capacity, uint64_t epoch, bool weighted, bool slots, const float* weight_slots,
                              const rme2::receiver::Result* results, int32_t* status, rme2::two::Geometry geometry) {
    namespace two = rme2::two;
    __shared__ int bad;
    if (threadIdx.x == 0) bad = 0;
    __syncthreads();
    for (int slot = 0; slot < geometry.receiver_records(); ++slot) {
        const size_t offset = two::record_offset(slot, capacity, weighted, slots, geometry);
        if (threadIdx.x == 0 && (results[slot].epoch != epoch || results[slot].error))
            atomicOr(&bad, 1);
        if (threadIdx.x < (slot == two::sources ? two::header_words : geometry.expert_words()) &&
            host[slot * geometry.expert_words() + threadIdx.x] != arena[offset + threadIdx.x])
            atomicOr(&bad, 1);
        if (slot < two::sources && slot / 8 == node) {
            const int count = arena[offset + 7 + geometry.local_experts()];
            for (int i = threadIdx.x; i < geometry.expert_words() + count * (weighted ? 2 : 1); i += blockDim.x)
                if (host[offset + i] != arena[offset + i]) atomicOr(&bad, 1);
            if (weight_slots) {
                const float* weights = weight_slots + size_t(slot % 8) * capacity;
                for (int i = threadIdx.x; i < capacity; i += blockDim.x) {
                    const int32_t expected = i < count ? host[offset + geometry.expert_words() + count + i] : 0;
                    if (__float_as_int(weights[i]) != expected) atomicOr(&bad, 1);
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        *status = bad || (weight_slots && (weight_slots[-1] != 0.f || weight_slots[8 * capacity] != 0.f));
}
struct Device {
    int32_t *arena{}, *host{}, *mapped{}, *offsets{}, *values{};
    float* weight_storage{};
    int32_t *source_device{}, *source_host{}, *source_mapped{};
    int32_t *consumer_status{}, *mapped_consumer_status{};
    rme2::receiver::Result *results{}, *mapped_results{};
    cudaStream_t send{}, receive{};
    cudaEvent_t exchange_start{}, sent{}, received{}, consumed{};
    uint64_t cycles_per_ms{};
    std::vector<int32_t> offsets_cpu, values_cpu, source_cpu;
};
constexpr int sentinel = -777777;
constexpr size_t source_guard_bytes = 16;
constexpr uint8_t source_guard = 0x5a;

ReceiverSourceCopy source_copy(Device& d, int tokens, bool weighted, rme2::two::Geometry geometry) {
    const auto input = rme2::receiver::source_snapshot(d.source_device, tokens, weighted, geometry.top_k, geometry.num_nodes);
    return {input.node_offsets, input.x3, input.x4, input.r,
            rme2::receiver::source_snapshot(d.source_mapped, tokens, weighted, geometry.top_k, geometry.num_nodes), input.weights};
}

void prepare_source(Device& d, int tokens, int source, int pattern, uint64_t epoch, bool weighted, rme2::two::Geometry geometry) {
    const auto bytes = rme2::receiver::source_snapshot_bytes(tokens, weighted, geometry.top_k, geometry.num_nodes);
    // Give input tails a different value from the output guard to catch over-copies.
    d.source_cpu.assign((bytes + 3) / 4, -1);
    const auto input = rme2::receiver::source_snapshot(d.source_cpu.data(), tokens, weighted, geometry.top_k, geometry.num_nodes);
    const int lengths[][2] = {{0, 0}, {tokens, tokens}, {tokens, 0}, {0, tokens},
                              {tokens / 2, (tokens + 1) / 2}};
    input.node_offsets[0] = 0;
    for (int node = 0; node < geometry.num_nodes; ++node) {
        const int count = lengths[pattern][node];
        const int first = input.node_offsets[node];
        input.node_offsets[node + 1] = first + count;
        for (int i = 0; i < count; ++i) {
            input.x3[first + i] = tokens - count + i;
            input.x4[first + i] = uint8_t(1u << ((source + node + pattern) % 8));
        }
    }
    for (int i = 0; i < geometry.top_k * tokens; ++i) {
        input.r[i] = int((epoch + i + geometry.top_k * source) % geometry.num_experts);
        if (weighted) input.weights[i] = (input.r[i] + 1) / float(geometry.num_experts);
    }
    check(cudaMemcpyAsync(d.source_device, d.source_cpu.data(), bytes, cudaMemcpyHostToDevice, d.send));
    std::memset(d.source_host, source_guard, bytes + source_guard_bytes);
}

void check_source(Device& d, int tokens, bool enabled, bool weighted, rme2::two::Geometry geometry) {
    const auto bytes = rme2::receiver::source_snapshot_bytes(tokens, weighted, geometry.top_k, geometry.num_nodes);
    std::vector<int32_t> expected((bytes + source_guard_bytes + 3) / 4);
    std::memset(expected.data(), source_guard, expected.size() * sizeof(int32_t));
    if (enabled) {
        const auto input = rme2::receiver::source_snapshot(d.source_cpu.data(), tokens, weighted, geometry.top_k, geometry.num_nodes);
        const auto out = rme2::receiver::source_snapshot(expected.data(), tokens, weighted, geometry.top_k, geometry.num_nodes);
        std::copy_n(input.node_offsets, geometry.num_nodes + 1, out.node_offsets);
        std::copy_n(input.x3, input.node_offsets[geometry.num_nodes], out.x3);
        std::copy_n(input.x4, input.node_offsets[geometry.num_nodes], out.x4);
        std::copy_n(input.r, geometry.top_k * tokens, out.r);
        if (weighted) std::copy_n(input.weights, geometry.top_k * tokens, out.weights);
    }
    require(std::memcmp(expected.data(), d.source_host, bytes + source_guard_bytes) == 0,
            "outgoing source snapshot, unused tail or end guard differs");
}

void run(int tokens, bool overlap_exchange, bool weighted = false, bool slots = false, rme2::two::Geometry geometry = {}) {
    using namespace rme2;
    const int capacity = tokens * geometry.top_k;
    const size_t words = two::words(capacity, weighted, slots, geometry);
    std::array<Device, 8> gpu{};
    PeerArenas peers{};
    for (int g = 0; g < 8; ++g) {
        check(cudaSetDevice(g));
        auto& d = gpu[g];
        int clock_rate_khz = 0;
        check(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, g));
        require(clock_rate_khz > 0, "receiver test requires a positive GPU clock rate");
        d.cycles_per_ms = static_cast<uint64_t>(clock_rate_khz);
        check(cudaMalloc(reinterpret_cast<void**>(&d.arena), receiver::allocation_bytes(capacity, weighted, slots, geometry)));
        check(cudaMemset(d.arena, 0, receiver::allocation_bytes(capacity, weighted, slots, geometry)));
        peers.ptr[g] = d.arena;
        check(cudaHostAlloc(reinterpret_cast<void**>(&d.host), words * 4, cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.mapped), d.host, 0));
        check(cudaHostAlloc(reinterpret_cast<void**>(&d.results), geometry.receiver_records() * sizeof(receiver::Result), cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.mapped_results), d.results, 0));
        check(cudaHostAlloc(reinterpret_cast<void**>(&d.consumer_status), 4, cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.mapped_consumer_status), d.consumer_status, 0));
        check(cudaMalloc(reinterpret_cast<void**>(&d.offsets), (geometry.num_experts + 1) * 4));
        check(cudaMalloc(reinterpret_cast<void**>(&d.values), capacity * 4));
        if (weighted)
            check(cudaMalloc(reinterpret_cast<void**>(&d.weight_storage), (8 * capacity + 2) * sizeof(float)));
        const auto bytes = receiver::source_snapshot_bytes(tokens, weighted, geometry.top_k, geometry.num_nodes);
        check(cudaMalloc(reinterpret_cast<void**>(&d.source_device), bytes));
        check(cudaHostAlloc(reinterpret_cast<void**>(&d.source_host), bytes + source_guard_bytes, cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d.source_mapped), d.source_host, 0));
        check(cudaStreamCreateWithFlags(&d.send, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&d.receive, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&d.exchange_start, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&d.sent, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&d.received, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&d.consumed, cudaEventDisableTiming));
        check(cudaDeviceSynchronize());
    }
    uint64_t epoch = uint64_t{1} << 32; // Exercise both halves of the wire epoch.
    for (int node = 0; node < geometry.num_nodes; ++node) {
        // Reuse every allocation/flag. Include empty, balanced, concentrated,
        // shrinking and growing records, both banks and partial CUDA blocks.
        for (int pattern = 0; pattern < 5; ++pattern) {
            ++epoch;
            for (int source = 0; source < 8; ++source) {
                check(cudaSetDevice(source));
                auto& d = gpu[source];
                std::fill(d.host, d.host + words, sentinel);
                *d.consumer_status = sentinel;
                for (int s = 0; s < geometry.receiver_records(); ++s) d.results[s] = {};
                d.offsets_cpu.assign(geometry.num_experts + 1, 0);
                d.values_cpu.resize(capacity);
                const int routes = pattern == 0 ? 0 : pattern == 4 ? capacity / 3 : capacity;
                for (int i = 0; i < routes; ++i) {
                    const int e = pattern == 2 ? ((source + 1) % 8 + node * 8) * geometry.local_experts() :
                                  pattern == 3 ? ((source + 3) % 8 + (geometry.num_nodes - 1 - node) * 8) * geometry.local_experts() : i % geometry.num_experts;
                    ++d.offsets_cpu[e + 1];
                }
                for (int e = 0; e < geometry.num_experts; ++e) d.offsets_cpu[e + 1] += d.offsets_cpu[e];
                for (int i = 0; i < capacity; ++i)
                    d.values_cpu[i] = int(epoch & 0xffff) * 10000000 + source * 1000000 + i;
                // exchange_start orders all three fixture uploads before either receiver gate.
                check(cudaMemcpyAsync(d.offsets, d.offsets_cpu.data(), (geometry.num_experts + 1) * 4, cudaMemcpyHostToDevice, d.send));
                check(cudaMemcpyAsync(d.values, d.values_cpu.data(), capacity * 4, cudaMemcpyHostToDevice, d.send));
                prepare_source(d, tokens, source, pattern, epoch, weighted, geometry);
            }
            // Delay one producer. Early receivers must wait for its current
            // epoch rather than reading last iteration's payload or header.
            for (int source = 0; source < 8; ++source) {
                check(cudaSetDevice(source));
                auto& d = gpu[source];
                // In overlap mode, GPU 7's receiver may proceed while its own
                // outbound work is delayed; all incoming records still need
                // this iteration's peer publications. No global start barrier.
                float* weight_slots = weighted ? d.weight_storage + 1 : nullptr;
                if (weighted) check(cudaMemsetAsync(d.weight_storage, 0, (8 * capacity + 2) * sizeof(float), d.send));
                check(cudaEventRecord(d.exchange_start, d.send));
                if (source == 7) delay<<<1, 1, 0, d.send>>>(d.cycles_per_ms * 5);
                const auto local = source_copy(d, tokens, weighted, geometry);
                launch_exchange_two(peers, source, node, capacity, epoch, d.offsets, d.values,
                                    local.node_offsets, local.x3, local.x4, false, true, d.send, local.weights,
                                    slots ? reinterpret_cast<const uint8_t*>(d.values) : nullptr, geometry);
                check(cudaGetLastError());
                check(cudaEventRecord(d.sent, d.send));
                check(cudaStreamWaitEvent(d.receive, overlap_exchange ? d.exchange_start : d.sent, 0));
                launch_receiver(d.arena, d.mapped, source, node, capacity, epoch,
                                d.cycles_per_ms * 10000, d.mapped_results, d.receive,
                                source % 2 == 0 ? local : ReceiverSourceCopy{}, weighted, weight_slots, slots, geometry);
                check(cudaGetLastError());
                check(cudaEventRecord(d.received, d.receive));
                check(cudaStreamWaitEvent(d.send, d.received, 0));
                consume_host<<<1, 256, 0, d.send>>>(d.arena, d.mapped, node, capacity, epoch, weighted, slots, weight_slots,
                                                   d.mapped_results, d.mapped_consumer_status, geometry);
                check(cudaGetLastError());
                check(cudaEventRecord(d.consumed, d.send));
            }
            for (int dest = 0; dest < 8; ++dest) {
                check(cudaSetDevice(dest));
                auto& d = gpu[dest];
                check(cudaEventSynchronize(d.received));
                check_source(d, tokens, dest % 2 == 0, weighted, geometry);
                // A receiver can now finish before its local exchange. Both
                // streams must drain before inputs/arenas are reused or freed.
                check(cudaEventSynchronize(d.sent));
                check(cudaEventSynchronize(d.consumed));
                require(*d.consumer_status == 0, "downstream consumer saw incorrect host or GPU routing records");
                std::vector<int32_t> expected(words, sentinel);
                for (int slot = 0; slot < geometry.receiver_records(); ++slot)
                    require(d.results[slot].epoch == epoch && !d.results[slot].error,
                            "receiver completion mismatch");
                for (int slot = 0; slot < geometry.source_count(); ++slot) {
                    const int source = slot % 8;
                    const auto& input = gpu[source];
                    const int global_dest = (slot / 8) * 8 + dest;
                    const int first = input.offsets_cpu[global_dest * geometry.local_experts()];
                    const int count = input.offsets_cpu[(global_dest + 1) * geometry.local_experts()] - first;
                    auto* out = expected.data() + slot * geometry.expert_words();
                    std::fill_n(out, geometry.expert_words(), 0);
                    out[0] = two::magic; out[1] = two::record_version(weighted, slots, geometry);
                    out[2] = int32_t(uint32_t(epoch)); out[3] = int32_t(uint32_t(epoch >> 32));
                    out[4] = node * 8 + source; out[5] = global_dest; out[6] = first;
                    for (int e = 0; e <= geometry.local_experts(); ++e)
                        out[7 + e] = input.offsets_cpu[global_dest * geometry.local_experts() + e] - first;
                    if (slot / 8 == node) {
                        auto* record = expected.data() + two::record_offset(slot, capacity, weighted, slots, geometry);
                        std::copy_n(out, geometry.expert_words(), record);
                        std::copy_n(input.values_cpu.data() + first, count, record + geometry.expert_words());
                        if (weighted) {
                            const auto snapshot = receiver::source_snapshot(gpu[source].source_cpu.data(), tokens, true, geometry.top_k, geometry.num_nodes);
                            if (slots)
                                std::memcpy(record + geometry.expert_words() + 2 * count,
                                            reinterpret_cast<const uint8_t*>(input.values_cpu.data()) + first, count);
                            std::memcpy(record + geometry.expert_words() + count, snapshot.weights + first, count * sizeof(float));
                        }
                    }
                }
                if (geometry.num_nodes == 2) {
                    auto* route_header = expected.data() + two::sources * geometry.expert_words();
                    std::fill_n(route_header, two::header_words, 0);
                    route_header[0] = two::x3_x4_magic; route_header[1] = two::version;
                    route_header[2] = int32_t(uint32_t(epoch)); route_header[3] = int32_t(uint32_t(epoch >> 32));
                    route_header[4] = node * 8 + dest; route_header[5] = (1 - node) * 8 + dest;
                    const auto* offsets = receiver::source_snapshot(d.source_cpu.data(), tokens, weighted, geometry.top_k, geometry.num_nodes).node_offsets;
                    route_header[6] = offsets[2 - node] - offsets[1 - node];
                }
                // Includes self, the entire directory, untouched incoming RDMA
                // bank/x3/x4 receive record, and every unused capacity tail.
                require(std::equal(expected.begin(), expected.end(), d.host), "payload/guard mismatch");
            }
        }
    }
    check(cudaSetDevice(0));
    auto& d = gpu[0];
    const int last_node = geometry.num_nodes - 1, invalid_source = last_node * 8 + 1;
    const auto bad_slot = two::record_offset(invalid_source, capacity, weighted, slots, geometry);
    const int32_t invalid_count = capacity + 1;
    check(cudaMemcpyAsync(d.arena + bad_slot + 7 + geometry.local_experts(), &invalid_count, sizeof(invalid_count),
                          cudaMemcpyHostToDevice, d.receive));
    std::fill(d.host, d.host + words, sentinel);
    launch_receiver(d.arena, d.mapped, 0, last_node, capacity, epoch, d.cycles_per_ms * 1000,
                    d.mapped_results, d.receive, {}, weighted, nullptr, slots, geometry);
    check(cudaStreamSynchronize(d.receive));
    require(d.results[invalid_source].error == receiver::record_error, "invalid count was not rejected");
    require(d.host[bad_slot] == sentinel && d.host[invalid_source * geometry.expert_words()] == sentinel, "invalid record overwrote host memory");
    // Reuse the same published inbox and replace only the source offsets.
    // Rejecting this length must happen before reading x3/x4 beyond capacity.
    const auto local = source_copy(d, tokens, weighted, geometry);
    const int32_t too_long[] = {0, tokens + (geometry.num_nodes == 1), 2 * tokens + 1};
    const auto device_source = receiver::source_snapshot(d.source_device, tokens, weighted, geometry.top_k, geometry.num_nodes);
    check(cudaMemcpyAsync(device_source.node_offsets, too_long, (geometry.num_nodes + 1) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, d.receive));
    std::memset(d.source_host, source_guard, receiver::source_snapshot_bytes(tokens, weighted, geometry.top_k, geometry.num_nodes) + source_guard_bytes);
    launch_receiver(d.arena, d.mapped, 0, last_node, capacity, epoch, d.cycles_per_ms * 1000,
                    d.mapped_results, d.receive, local, weighted, nullptr, slots, geometry);
    check(cudaStreamSynchronize(d.receive));
    const auto snapshot = receiver::source_snapshot(d.source_host, tokens, weighted, geometry.top_k, geometry.num_nodes);
    require(std::equal(too_long, too_long + geometry.num_nodes + 1, snapshot.node_offsets) &&
            !receiver::valid_source_offsets(snapshot.node_offsets[0], snapshot.node_offsets[1],
                                            snapshot.node_offsets[geometry.num_nodes], tokens),
            "invalid source node offsets were not exposed for rejection");
    const auto* x3_bytes = reinterpret_cast<const uint8_t*>(snapshot.x3);
    const auto guard_intact = [](uint8_t b) { return b == source_guard; };
    require(std::all_of(x3_bytes, x3_bytes + geometry.num_nodes * tokens * sizeof(int32_t), guard_intact) &&
            std::all_of(snapshot.x4, snapshot.x4 + geometry.num_nodes * tokens, guard_intact),
            "invalid source offsets overwrote pinned x3/x4");
    std::fill(d.host, d.host + words, sentinel);
    launch_receiver(d.arena, d.mapped, 0, last_node, capacity, epoch + 1, d.cycles_per_ms * 5,
                    d.mapped_results, d.receive, {}, weighted, nullptr, slots, geometry);
    check(cudaStreamSynchronize(d.receive));
    for (int s = 0; s < geometry.receiver_records(); ++s)
        require(d.results[s].epoch == epoch + 1 && d.results[s].error == receiver::timeout_error,
                "missing producer/stale epoch did not time out");
    require(std::all_of(d.host, d.host + words, [](int x) { return x == sentinel; }),
            "stale epoch copied data");
    for (int g = 0; g < 8; ++g) {
        check(cudaSetDevice(g));
        auto& item = gpu[g];
        check(cudaStreamDestroy(item.send)); check(cudaStreamDestroy(item.receive));
        check(cudaEventDestroy(item.sent)); check(cudaEventDestroy(item.received));
        check(cudaEventDestroy(item.exchange_start)); check(cudaEventDestroy(item.consumed));
        check(cudaFree(item.arena)); check(cudaFree(item.offsets));
        check(cudaFree(item.values)); check(cudaFree(item.source_device));
        if (item.weight_storage) check(cudaFree(item.weight_storage));
        check(cudaFreeHost(item.source_host));
        check(cudaFreeHost(item.host)); check(cudaFreeHost(item.results));
        check(cudaFreeHost(item.consumer_status));
    }
}
} // namespace
int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 8) return 77;
        for (int source = 0; source < 8; ++source) {
            check(cudaSetDevice(source));
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop, source));
            if (prop.major < 9 || !prop.canMapHostMemory || !prop.concurrentKernels) return 77;
            for (int dest = 0; dest < 8; ++dest) if (source != dest) {
                int supported = 0;
                check(cudaDeviceGetP2PAttribute(&supported, cudaDevP2PAttrNativeAtomicSupported, source, dest));
                if (!supported) return 77;
                const auto status = cudaDeviceEnablePeerAccess(dest, 0);
                if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else check(status);
            }
        }
        for (bool overlap : {false, true}) {
            for (int tokens : {1, 33, 257, 20480}) run(tokens, overlap);
            run(257, overlap, true);
            for (int experts : {64, 128, 256})
                for (int k : {4, 8, 16})
                    for (int nodes : {1, 2})
                        run(257, overlap, true, true, {experts, k, nodes});
            std::cout << "receiver CUDA: overlap_exchange=" << overlap
                      << "; publication, self/directory readback, downstream ordering, guards and timeout passed\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
