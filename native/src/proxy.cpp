#include "proxy.hpp"
#include "benchmark_index_padding.hpp"
#include "forwarding_rounds.hpp"
#include "iteration_routing_internal.hpp"
#include "iteration_trace.hpp"

#include "logging.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if RDMA_PROXY_HAVE_CUDA
#include <nvtx3/nvToolsExt.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rdma_proxy {

struct alignas(64) Proxy::LocalIterationSyncHeader {
    uint64_t magic{0};
    uint32_t version{0};
    uint32_t initialized{0};
    int32_t node_rank{-1};
    uint32_t num_gpus_per_node{0};
    uint32_t header_bytes{0};
    uint32_t slot_bytes{0};
    uint32_t pad_first_two{0}; // Used only by the remaining-batch padding protocol.
    uint32_t training_vote_version{0}; // Optional trailer. Legacy readers ignore these padding bytes.
    uint32_t training_vote_aborted{0};
    char padding[20]{};
};

struct alignas(64) Proxy::TrainingVoteSlot {
    struct alignas(64) Round {
        uint64_t sequence;
        TrainingBallot pair[2];
    } rounds[2];
    static_assert(sizeof(Round) == 64, "training vote v1 slot layout");
};

struct alignas(64) Proxy::LocalIterationSyncSlot {
    int32_t pid{0};
    int32_t gpu_index{-1};
    uint64_t iteration_start{0};
    uint64_t iteration_done{0};
    uint64_t nvlink_forward_batch_iteration{0};
    uint64_t nvlink_forward_batch_phase{0};
    uint64_t nvlink_forward_batch_round{0};
    uint64_t nvlink_forward_batch_chunks{0};
    uint64_t nvlink_forward_batch_selected_iteration{0};
    uint64_t nvlink_forward_batch_selected_phase{0};
    uint64_t nvlink_forward_batch_selected_round{0};
    uint64_t nvlink_forward_batch_selected_chunks{0};
    uint64_t nvlink_local_staging_completed_iteration{0};
    uint64_t nvlink_remote_forward_completed_iteration{0};
    // Prepared mode has independent arrival state for each phase. A source
    // entering remote forwarding must not overwrite a staging arrival.
    struct PreparedArrival {
        uint64_t iteration{0};
        uint64_t round{0};
    } prepared_arrivals[4]; // local, legacy remote, ping-pong2 A, ping-pong2 B
    // Separate reusable two-phase barrier for calibration; normal iteration
    // markers remain untouched. These fields occupy the former padding.
    uint64_t calibration_marker{0};
    uint64_t calibration_value{0};
    uint64_t calibration_signature{0};
};

// Separate phases let a sender retire local staging while peers still read its
// sizes. Within each phase, consecutive rounds alternate between two records.
struct alignas(64) Proxy::LocalForwardPaddingSlot {
    struct Round {
        uint64_t epoch;
        ForwardPaddingBytes bytes;
    } rounds[2][2];
};

struct alignas(64) Proxy::NvlinkForwardNotification {
    uint64_t sequence{0};
    uint64_t iteration{0};
    uint64_t batch_index{0};
    uint64_t peer_slot{0};
    uint64_t start_token{0};
    uint64_t num_tokens{0};
    uint64_t byte_offset{0};
    uint64_t bytes{0};
    int32_t source_gpu{-1};
    int32_t destination_gpu{-1};
    int32_t peer_rank{-1};
    uint32_t flags{0};
    uint64_t round_index{0}; // Per (iteration, local/remote phase, source node) ordinal.
    char padding[4]{};
};

struct alignas(64) Proxy::NvlinkForwardNotificationQueue {
    int32_t source_gpu{-1};
    uint32_t capacity{0};
    uint64_t head{0};
    uint64_t tail{0};
    uint64_t dropped{0};
    uint64_t sender_done{0};
    uint64_t completed_iteration{0};
    char padding[16]{};
};

struct alignas(64) Proxy::NvlinkForwardNotificationHeader {
    uint64_t magic{0};
    uint32_t version{0};
    uint32_t initialized{0};
    int32_t node_rank{-1};
    int32_t gpu_index{-1};
    int32_t pid{0};
    uint32_t num_gpus_per_node{0};
    uint32_t queue_count{0};
    uint32_t queue_capacity{0};
    uint32_t header_bytes{0};
    uint32_t queue_bytes{0};
    uint32_t notification_bytes{0};
    uint32_t entry_bytes{0};
    uint32_t reserved{0};
    // Version 6: one persistent arrival watermark per producing local GPU.
    // Publish group before iteration (both one-based); never clear on reset.
    // A later group/iteration proves arrival at an earlier barrier.
    uint64_t return_sync_iteration{0};
    uint64_t return_sync_group{0};
    uint64_t return_sync_width{0};
    uint64_t return_sync_tile{0};
    uint64_t return_sync_group_tiles{0};
    uint64_t return_sync_element_bytes{0};
    uint32_t return_sync_groups{0};
    uint32_t return_sync_configured{0}; // Release-publishes immutable geometry.
    uint32_t return_sync_cancelled{0}; // Sticky until this proxy is destroyed.
};

struct Proxy::NvlinkForwardNotificationDispatchState {
    struct Entry {
        std::vector<NvlinkForwardNotification> notifications;
        std::shared_ptr<CudaForwardEvent> event;
    };
    struct PreparedEntry {
        uint64_t submission_sequence{0};
        std::array<NvlinkForwardNotification, 8> notifications;
        std::size_t count{0};
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Entry> pending;
    std::deque<std::pair<uint64_t, int>> returns; // Receiver -> dispatcher, one per group.
    // Used only in prepared mode, also by the local-staging producer.
    std::vector<PreparedEntry> prepared;
    std::size_t prepared_head{0};
    std::size_t prepared_tail{0};
    std::size_t prepared_count{0};
    struct LaneQueue {
        std::vector<PreparedEntry> entries;
        std::size_t head{0}, tail{0}, count{0};
    } lanes[2];
};

struct Proxy::ForwardingRoundState {
    struct Sender {
        uint64_t iteration{std::numeric_limits<uint64_t>::max()};
        uint64_t next{0};
        bool finished{false};
    };
    std::vector<Sender> senders; // One producer per source-node context.
    std::vector<ForwardingRoundPhase> phases;
    std::unique_ptr<ForwardingRoundCollector<NvlinkForwardNotification>> collector;
    uint64_t receiver_epoch{0};
    uint64_t rounds{0}, delay_ns{0}, max_delay_ns{0};
};

struct Proxy::PreparedBatchCursor {
    std::size_t first_chunk{0};
    std::size_t batch_index{0};

    void advance(std::size_t chunks) {
        first_chunk += chunks;
        ++batch_index;
    }
};

struct Proxy::PreparedForwardingBatch {
    bool local_source{false};
    bool local_phase_end{false};
    uint64_t submission_sequence{0};
    uint64_t lane_round{0};
    double copy_seconds{0}; // X writes before publishing completion to Y
    uint64_t iteration{0};
    std::size_t peer_index{0};
    std::size_t first_chunk{0};
    std::size_t chunk_count{0};
    std::size_t batch_index{0};
    std::size_t bytes{0};
    ForwardPaddingBytes slot_bytes{};
    // The preparer can advance the live cursors before the submitter pads this batch.
    std::array<ForwardPaddingTail, kMaxPaddedForwardSlots> padding_tails{};
    std::size_t padding_bytes{0};
    std::vector<CudaPreparedForwardBatch> destinations;
    std::array<NvlinkForwardNotification, 8> notifications;
    std::size_t notification_count{0};
};

struct Proxy::PreparedForwardingState {
    std::size_t padding_capacity{0};
    std::shared_ptr<void> padding_source;
    std::array<std::shared_ptr<void>, kMaxPaddedForwardSlots> padding_overflow_destinations;
    struct LaneQueue {
        std::mutex mutex;
        std::condition_variable changed;
        std::vector<PreparedForwardingBatch> slots;
        std::size_t produced{0}, consumed{0};
    } lanes[2];
    // CPU ownership token: only the expected sequence may enter the barrier/CUDA.
    alignas(64) std::atomic<uint64_t> next_sequence{0};
    // X publishes a completed prefix; Y retires slots via consumed under mutex.
    alignas(64) std::atomic<std::size_t> copy_completed{0};
    // Single-writer prefixes for the optional atomic ring. X alone may append a
    // padding copy after publication. Y releases the slot after completion.
    alignas(64) std::atomic<std::size_t> published{0};
    alignas(64) std::atomic<std::size_t> retired{0};
    std::mutex mutex;
    std::condition_variable changed;
    // Only used before the first local or remote forwarding release.
    std::packaged_task<void()> submitter_warmup;
    std::vector<PreparedForwardingBatch> slots;
    // Producer alone fills slots[produced % capacity]; consumer retains its
    // slot until completion and notification handoff, then advances consumed.
    // In submit/epilogue mode X has a separate cursor; only Y advances consumed.
    std::size_t produced{0};
    std::size_t consumed{0};
    std::atomic<bool> failed{false};
    // Written by the exchange caller before local_iteration is released. The previous
    // generation's producer and submitter retire before its route can be replaced.
    RdmaProxyBenchmarkLocalStaging staging{};
    std::size_t staging_chunks{0};
    std::atomic<uint64_t> local_iteration{0};  // local destination buffers may receive copies
    std::atomic<uint64_t> active_iteration{0}; // payload start barrier passed
    std::atomic<uint64_t> scanned_iteration{0}; // final metadata read by the preparer

    bool local_only(uint64_t marker) const {
        return local_iteration.load(std::memory_order_acquire) == marker &&
               active_iteration.load(std::memory_order_acquire) < marker;
    }
};

struct Proxy::ForwardingBatchCompletion {
    std::shared_ptr<CudaForwardEvent> handoff;
    std::shared_ptr<CudaForwardEvent> end;
    std::chrono::steady_clock::time_point start;
    uint64_t iteration{0};
    std::size_t bytes{0};
};

struct Proxy::ForwardingPingPongState {
    std::mutex mutex;
    std::condition_variable changed;
    int turn{0};
    std::shared_ptr<CudaForwardEvent> handoff;
    // Only the owner of turn accesses these. Both lanes use the same barrier
    // generation, and only one lane may enter a local-proxy barrier at a time.
    uint64_t iteration{std::numeric_limits<uint64_t>::max()};
    uint64_t round{0};
};

namespace {

// Transport-only arrivals are deliberately unequal to the ordinary epoch.
// Existing readers wait for the plain value before activating NVLink or compute.
constexpr uint64_t kTransportOnlyStart = uint64_t{1} << 63;

std::size_t prepared_batch_chunk_limit(const ProxyConfig& config, std::size_t iteration_batch) {
    if (iteration_batch < 2 && config.nvlink_forward_prepared_first_two_batch_chunks)
        return config.nvlink_forward_prepared_first_two_batch_chunks;
    return config.nvlink_forward_prepared_batch_chunks;
}

bool pad_prepared_batch(const ProxyConfig& config, bool first_two) {
    return first_two ? config.nvlink_forward_prepared_first_two_batch_padding_enabled :
                       config.nvlink_forward_prepared_remaining_batch_padding_enabled;
}

#if RDMA_PROXY_HAVE_CUDA
class ScopedHandoffWaitRange {
public:
    explicit ScopedHandoffWaitRange(int lane) {
        nvtxRangePushA(lane == 0 ? "nvlink_handoff_event_wait_A" :
                                 "nvlink_handoff_event_wait_B");
    }
    ~ScopedHandoffWaitRange() { nvtxRangePop(); }
    ScopedHandoffWaitRange(const ScopedHandoffWaitRange&) = delete;
    ScopedHandoffWaitRange& operator=(const ScopedHandoffWaitRange&) = delete;
};
#endif

constexpr uint64_t kLocalIterationSyncMagic = 0x52444d415053594eULL;  // "RDMAPSyn"
constexpr uint32_t kLocalIterationSyncVersion = 7;
constexpr uint32_t kLocalIterationSyncPaddingVersion = 8;
constexpr uint32_t kLocalIterationSyncRemainingPaddingVersion = 9;
constexpr uint64_t kNvlinkForwardNotificationMagic = 0x52444d414e464e51ULL;  // "RDMANFNQ"
constexpr uint32_t kNvlinkForwardNotificationVersion = 6;
constexpr uint32_t kNvlinkForwardRoundRobinFlag = 1U;
constexpr uint32_t kDirectRdmaInputFlag = 1U << 1;
constexpr uint32_t kForwardRoundBatchFlag = 1U << 2;
constexpr uint32_t kForwardRoundPhaseEndFlag = 1U << 3;
constexpr uint32_t kForwardRoundLocalFlag = 1U << 4;

std::size_t checked_add(std::size_t a, std::size_t b, const char* description) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::runtime_error(std::string(description) + " overflows size_t");
    }
    return a + b;
}

std::size_t checked_multiply(std::size_t a, std::size_t b, const char* description) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(std::string(description) + " overflows size_t");
    }
    return a * b;
}

uint32_t atomic_load_u32(const uint32_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

void atomic_store_u32(uint32_t* ptr, uint32_t value) {
    __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}

int32_t atomic_load_i32(const int32_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

void atomic_store_i32(int32_t* ptr, int32_t value) {
    __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}

uint64_t atomic_load_u64(const uint64_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

void atomic_store_u64(uint64_t* ptr, uint64_t value) {
    __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}

uint64_t atomic_fetch_add_u64(uint64_t* ptr, uint64_t value) {
    return __atomic_fetch_add(ptr, value, __ATOMIC_ACQ_REL);
}

void atomic_thread_fence_release() {
    __atomic_thread_fence(__ATOMIC_RELEASE);
}

void atomic_thread_fence_acquire() {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

int current_process_id() {
#if defined(__unix__) || defined(__APPLE__)
    return static_cast<int>(getpid());
#else
    return 0;
#endif
}

bool process_is_alive(int pid) {
    if (pid <= 0) return false;
#if defined(__unix__) || defined(__APPLE__)
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#else
    return true;
#endif
}

std::string sanitize_path_component(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (const char c : value) {
        const auto uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '.' || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? "default" : out;
}

std::string default_local_iteration_sync_run_id(const ProxyConfig& config) {
    std::ostringstream out;
    out << "nodes_" << config.num_nodes
        << "_gpus_" << config.num_gpus_per_node;
    return out.str();
}

uint64_t fnv1a64(const std::string& value) {
    uint64_t hash = 1469598103934665603ULL;
    for (const auto c : value) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint8_t routing_column_mask(std::size_t column) {
    return static_cast<uint8_t>(1U << (7U - column));
}

std::size_t active_routing_columns(int num_gpus_per_node) {
    return static_cast<std::size_t>(num_gpus_per_node - 1);
}

int routing_column_to_gpu(int local_gpu, std::size_t column, int num_gpus_per_node) {
    if (column >= active_routing_columns(num_gpus_per_node)) return -1;
    return (local_gpu + 1 + static_cast<int>(column)) % num_gpus_per_node;
}

int64_t elapsed_us_since(
    std::chrono::steady_clock::time_point time,
    std::chrono::steady_clock::time_point start) {
    if (time == std::chrono::steady_clock::time_point{}) return -1;
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(time - start).count());
}

int64_t nonnegative_delta_us(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end) {
    if (start == std::chrono::steady_clock::time_point{} ||
        end == std::chrono::steady_clock::time_point{}) {
        return -1;
    }
    const auto delta = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
    return std::max<int64_t>(0, delta);
}

std::size_t routing_column_for_gpu(int local_gpu, int dst_gpu, int num_gpus_per_node) {
    const auto column = static_cast<std::size_t>(
        (dst_gpu - local_gpu - 1 + num_gpus_per_node) % num_gpus_per_node);
    if (column >= active_routing_columns(num_gpus_per_node)) {
        throw std::runtime_error("NVLink routing destination maps outside active routing columns");
    }
    return column;
}

std::size_t nvlink_notification_queue_index_for_source(int receiver_gpu, int source_gpu) {
    (void)receiver_gpu;
    return static_cast<std::size_t>(source_gpu);
}

uint64_t unix_epoch_nanoseconds_now() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
}

}  // namespace

Proxy::Proxy(ProxyConfig config)
    : config_(std::move(config)),
      cuda_buffers_(config_),
      router_routing_(config_),
      rdma_context_(config_),
      connection_manager_(config_) {}

Proxy::~Proxy() {
    try { shutdown(); }
    catch (const std::exception& error) {
        RDMA_PROXY_LOG_WARN("proxy shutdown: ", error.what());
    }
}

void Proxy::set_external_device_buffer_allocator(
    ExternalDeviceBufferAllocator allocator) {
    if (initialized_) {
        throw std::runtime_error(
            "external device-buffer allocator must be set before proxy initialization");
    }
    cuda_buffers_.set_external_device_buffer_allocator(std::move(allocator));
}

bool Proxy::second_device(int qp) const {
    return !config_.rdma_device_name2.empty() && qp >= config_.num_qps_per_peer / 2;
}

ProxyConfig Proxy::qp_config(int qp) const {
    auto config = config_;
    if (second_device(qp)) {
        config.rdma_device_name = config_.rdma_device_name2;
        config.rdma_port = config_.rdma_port2 ? config_.rdma_port2 : config_.rdma_port;
        config.gid_index = config_.gid_index2 == -2 ? config_.gid_index : config_.gid_index2;
    }
    return config;
}

RdmaContext& Proxy::qp_context(int qp) {
    return second_device(qp) ? *rdma_context2_ : rdma_context_;
}

void Proxy::configure_distributor_memory(
    DynamicChunkDistributor& distributor, std::size_t qps,
    const MemoryRegionInfo& source, const MemoryRegionInfo& remote,
    const MemoryRegionInfo& source2, const MemoryRegionInfo& remote2) const {
    if (config_.rdma_device_name2.empty()) return;
    std::vector<std::pair<MemoryRegionInfo, MemoryRegionInfo>> memory;
    for (std::size_t q = 0; q < qps; ++q)
        memory.emplace_back(second_device(q) ? source2 : source,
                            second_device(q) ? remote2 : remote);
    distributor.set_qp_memory(std::move(memory));
}

void Proxy::initialize() {
    if (initialized_) return;
    if (config_.router_benchmark_metadata_enabled || !config_.rdma_device_name2.empty()) validate_config(config_);
    RDMA_PROXY_LOG_INFO("initializing proxy: ", config_summary(config_));

    rdma_iteration_bandwidth_gbps_.clear();
    metadata_exchange_reports_.clear();
    rdma_bandwidth_reports_.clear();
    rdma_bandwidth_summary_.clear();
    initialize_local_iteration_sync();
    if (!config_.router_dynamic_routing_enabled) router_routing_.initialize();
    cuda_buffers_.initialize();
    if (!config_.router_dynamic_routing_enabled) {
        exchange_router_expert_metadata_all_to_all();
    } else if (!config_.router_benchmark_metadata_enabled) {
        iteration_routing_ = std::make_unique<IterationRouting>(config_);
        iteration_routing_->initialize();
    }
    if (!config_.peers.empty()) rdma_context_.initialize();
    if (!config_.peers.empty() && !config_.rdma_device_name2.empty()) {
        rdma_context2_ = std::make_unique<RdmaContext>(qp_config(config_.num_qps_per_peer / 2));
        rdma_context2_->initialize();
    }

    for (auto& peer_buffers : cuda_buffers_.peer_buffers()) {
        setup_peer(peer_buffers);
    }
    start_forwarding_thread();
    early_forward_stop_ = false;
    if (config_.router_benchmark_metadata_enabled && config_.router_benchmark_early_forward_rdma_enabled &&
        config_.router_local_input_early_ready_enabled && config_.local_forwarding_rdma_overlap_enabled &&
        config_.nvlink_forward_local_staging_prepared_enabled && !config_.fill_test_data &&
        peers_.size() == 1 && (peers_.front().iteration_control || config_.mock_mode)) {
        if (config_.router_benchmark_staging_release_nvtx_enabled || config_.nvlink_forward_prepared_nvtx_enabled) {
            // The first NVTX push on this thread can allocate profiler TLS while the route lock is held.
            std::packaged_task<void()> warm_trace([] {
                ScopedPreparedRange setup(true, "meon/setup/early_forward_trace", 0);
            });
            auto trace_ready = warm_trace.get_future();
            early_forward_thread_ = std::thread([this, warm = std::move(warm_trace)]() mutable {
                warm();
                early_forward_loop();
            });
            trace_ready.get();
        } else {
            early_forward_thread_ = std::thread(&Proxy::early_forward_loop, this);
        }
    }
    initialized_ = true;
}

const RouterRouting& Proxy::active_routing() const {
    if (!config_.router_dynamic_routing_enabled) return router_routing_;
    if (!iteration_source_) throw std::runtime_error("iteration routing has not been prepared");
    return *iteration_source_;
}

std::shared_lock<std::shared_mutex> Proxy::lock_forwarding_routes() const {
    std::shared_lock<std::shared_mutex> lock(forwarding_routes_mutex_, std::defer_lock);
    if (config_.router_dynamic_routing_enabled) lock.lock();
    return lock;
}

bool Proxy::routing_install_required(uint64_t iteration) const {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    if (!config_.router_dynamic_routing_enabled) return false;
    if (routing_failed_) throw std::runtime_error("iteration routing previously failed");
    if (iteration != completed_routing_iterations_.load() ||
        (config_.num_iterations && iteration >= config_.num_iterations))
        throw std::runtime_error("iteration routing requires the next consecutive iteration");
    if (routing_iteration_ == iteration) return false;
    if (iteration_prepared_ || payload_state_ != PayloadState::Pending)
        throw std::runtime_error("cannot replace routing for a pending iteration");
    return true;
}

void Proxy::prepare_routing(uint64_t iteration) {
    if (!routing_install_required(iteration)) return;
    if (config_.router_benchmark_metadata_enabled)
        throw std::runtime_error("install the completed benchmark routing before preparing payloads");
    IterationRouteData route;
    try {
        std::function<void(const RouterRouting&, void*)> stage;
        if (config_.router_local_input_staging_enabled) {
            stage = [this](const RouterRouting& route, void* stream) {
                cuda_buffers_.stage_local_router_input(route.token_indices_for_node(config_.node_rank),
                                                      route.device_token_indices_for_node(config_.node_rank), stream);
            };
        }
        route = iteration_routing_->prepare(iteration, stage);
    } catch (...) {
        routing_failed_ = true;
        throw;
    }
    install_iteration_routing(iteration, std::move(route));
}

void Proxy::install_benchmark_routing(uint64_t iteration, const RdmaProxyBenchmarkRouting& handoff) {
    install_benchmark_routing_impl(iteration, handoff, BenchmarkBorrow::None, nullptr);
}

void Proxy::install_borrowed_benchmark_routing(uint64_t iteration, const RdmaProxyBenchmarkRouting& handoff,
                                              const RdmaProxyBenchmarkHostRoute* host_route) {
    install_benchmark_routing_impl(iteration, handoff, BenchmarkBorrow::ExpertLists, host_route);
}

void Proxy::install_borrowed_benchmark_route_views(uint64_t iteration, const RdmaProxyBenchmarkRouting& handoff,
                                                  const RdmaProxyBenchmarkHostRoute& host_route,
                                                  const RdmaProxyBenchmarkDeviceIndices* device_indices,
                                                  BenchmarkInstall mode) {
    if (device_indices) {
        const auto sources = static_cast<uint32_t>(config_.num_nodes * config_.num_gpus_per_node);
        std::array<uintptr_t, 2 * BenchmarkIndexPadding::sources> addresses{};
        if (sources > BenchmarkIndexPadding::sources || device_indices->struct_size < sizeof(*device_indices) ||
            device_indices->num_sources != sources || !device_indices->indices ||
            device_indices->capacity_per_source < config_.num_tokens * config_.router_top_k ||
            device_indices->capacity_per_source > std::numeric_limits<uintptr_t>::max() / sizeof(int32_t))
            throw std::runtime_error("invalid benchmark device index descriptor or capacity");
        const auto bytes = device_indices->capacity_per_source * sizeof(int32_t);
        auto end = std::copy_n(device_indices->indices, sources, addresses.begin());
        if (config_.router_weighted_contributions_enabled &&
            device_indices->struct_size >= sizeof(RdmaProxyBenchmarkDeviceWeights)) {
            const auto* weights = reinterpret_cast<const RdmaProxyBenchmarkDeviceWeights*>(device_indices)->weights;
            if (!weights) throw std::runtime_error("missing benchmark device weight slots");
            end = std::copy_n(weights, sources, end);
        }
        std::sort(addresses.begin(), end);
        for (auto slot = addresses.begin(); slot != end; ++slot) {
            const auto address = *slot;
            if (!address || address % alignof(int32_t) ||
                address > std::numeric_limits<uintptr_t>::max() - bytes ||
                (slot != addresses.begin() && address - slot[-1] < bytes))
                throw std::runtime_error("invalid or overlapping benchmark device routing slots");
        }
    }
    const bool first_split = mode == BenchmarkInstall::BeforeStaging && benchmark_compute_reserved_;
    const bool split = mode != BenchmarkInstall::Synchronous && (iteration != 0 || first_split) && device_indices &&
        config_.router_local_input_early_ready_enabled && config_.num_gpus_per_node == 8;
    if (mode == BenchmarkInstall::BeforeStaging && (!split || !local_publication_binding_.stream))
        throw std::runtime_error("installation before staging requires a refreshed, bound direct compute route");
    install_benchmark_routing_impl(iteration, handoff, BenchmarkBorrow::RouteViews, &host_route,
                                   device_indices, split ? mode : BenchmarkInstall::Synchronous);
    try {
        if (split && early_forward_thread_.joinable() && iteration < kTransportOnlyStart - 1 &&
            (!config_.rdma_qp_calibration_enabled || rdma_qp_calibration_complete_))
            queue_early_forward(iteration);
        if (mode == BenchmarkInstall::BeforeStaging)
            local_publication_binding_.state = RDMA_PROXY_LOCAL_INACTIVE;
        else if (split && local_publication_binding_.stream)
            try_native_local_publication(iteration);
    } catch (...) {
        routing_failed_ = true;
        cancel_early_forward();
        throw;
    }
}

void Proxy::start_benchmark_local_forwarding(uint64_t iteration, const RdmaProxyBenchmarkLocalStaging& staging) {
    if (staging.struct_size < sizeof(staging) || (!iteration && !benchmark_compute_reserved_) ||
        !staging.epoch || staging.epoch != iteration + 1 ||
        !staging.staging_event || staging.rows > config_.num_tokens || (staging.rows && !staging.x4))
        throw std::runtime_error("invalid benchmark local staging handoff");
    if (!config_.router_benchmark_metadata_enabled || !local_publication_binding_.stream ||
        config_.num_gpus_per_node != 8 || !routing_install_required(iteration) ||
        benchmark_expert_lists_borrowed_)
        throw std::runtime_error("local forwarding requires a refreshed bound route after retirement");
    if (!config_.nvlink_forward_local_staging_prepared_enabled || !forwarding_rounds_) return;
    const auto epoch = forward_epoch(iteration);
    if (prepared_forwarding_->staging.epoch == epoch + 1)
        throw std::runtime_error("benchmark local forwarding already released for this iteration");
    prepared_forwarding_->staging = staging;
    prepared_forwarding_->staging.epoch = epoch + 1;
    prepared_forwarding_->staging_chunks = staging.rows / config_.tokens_per_chunk +
        (staging.rows % config_.tokens_per_chunk != 0);
    release_prepared_local_forwarding(epoch);
    if (config_.router_benchmark_staging_release_nvtx_enabled)
        mark_iteration("router/staging_release/local_forwarding_requested", iteration);
}

void Proxy::complete_benchmark_staging(uint64_t iteration) {
    if (routing_failed_ || !has_split_benchmark_route(iteration) || local_router_input_staged_)
        throw std::runtime_error("staging completion requires the matching pending benchmark route");
    local_router_input_staged_ = true;
    try_native_local_publication(iteration);
}

void Proxy::install_benchmark_routing_impl(uint64_t iteration, const RdmaProxyBenchmarkRouting& handoff,
                                           BenchmarkBorrow borrow, const RdmaProxyBenchmarkHostRoute* host_route,
                                           const RdmaProxyBenchmarkDeviceIndices* device_indices,
                                           BenchmarkInstall mode) {
    if (!config_.router_benchmark_metadata_enabled)
        throw std::runtime_error("benchmark metadata handoff is disabled");
    if (!routing_install_required(iteration))
        throw std::runtime_error("benchmark routing already installed for this iteration");
    if (benchmark_expert_lists_borrowed_)
        throw std::runtime_error("retire the previous borrowed benchmark routing before installing its successor");
    const auto* staging = prepared_forwarding_ && prepared_forwarding_->staging.epoch == forward_epoch(iteration) + 1 ?
        &prepared_forwarding_->staging : nullptr;
    if (staging && mode != BenchmarkInstall::BeforeStaging)
        throw std::runtime_error("released local forwarding requires the matching split installer");
    const int world = config_.num_nodes * config_.num_gpus_per_node;
    if (handoff.struct_size < sizeof(handoff) || handoff.num_sources != world || !handoff.sources)
        throw std::runtime_error("invalid benchmark routing descriptor or source count");
    const RdmaProxyBenchmarkWeightedRouting* weighted = nullptr;
    if (config_.router_weighted_contributions_enabled) {
        if (handoff.struct_size < sizeof(RdmaProxyBenchmarkWeightedRouting))
            throw std::runtime_error("weighted benchmark routing requires FP32 weights from the metadata exchange");
        weighted = reinterpret_cast<const RdmaProxyBenchmarkWeightedRouting*>(&handoff);
    }
    const RdmaProxyBenchmarkScoreRouting* score_route = nullptr;
    if (cuda_buffers_.cpu_scatter_score_codes_enabled()) {
        if (!weighted || handoff.struct_size < sizeof(RdmaProxyBenchmarkScoreRouting))
            throw std::runtime_error("threaded score scatter requires original top-k slot views");
        score_route = reinterpret_cast<const RdmaProxyBenchmarkScoreRouting*>(&handoff);
    }
    if (host_route && (host_route->struct_size < sizeof(*host_route) ||
                       host_route->node_offset_count != static_cast<uint64_t>(config_.num_nodes) + 1 ||
                       host_route->assignment_count != config_.num_tokens * config_.router_top_k))
        throw std::runtime_error("invalid benchmark outgoing host route dimensions");
    const int experts = config_.router_num_experts / world;
    const bool trace_install = mode == BenchmarkInstall::BeforeStaging &&
                               config_.router_benchmark_staging_release_nvtx_enabled;
    IterationRouteData route;
    route.source = std::make_unique<RouterRouting>(config_);
    ScopedPreparedRange remote_route(trace_install, "router/route_install/remote_x3_x4", iteration);
    if (config_.num_nodes == 1) {
        if (handoff.remote_count)
            throw std::runtime_error("a single-node route cannot contain remote rows");
    } else if (mode == BenchmarkInstall::Synchronous) {
        const int other = 1 - config_.node_rank;
        auto remote = iteration_node_record(config_, other, config_.node_rank);
        route.source->copy_benchmark_node_slice(handoff.remote_x3, handoff.remote_x4, handoff.remote_count,
                                                remote.token_indices, remote.token_masks);
        route.incoming_nodes.emplace(other, std::move(remote));
    } else {
        route.source->copy_split_benchmark_receive_slice(
            handoff.remote_x3, handoff.remote_x4, handoff.remote_count,
            split_benchmark_receive_.indices, split_benchmark_receive_.next_masks);
    }
    remote_route.end();
    ScopedPreparedRange expert_views(trace_install, "router/route_install/expert_views", iteration);
    route.incoming_experts.reserve(world);
    for (int source = 0; source < world; ++source) {
        const auto& view = handoff.sources[source];
        if (!view.offsets || (view.count && !view.indices) ||
            view.count > config_.num_tokens * std::min(config_.router_top_k, experts) ||
            view.offsets[0] != 0 || view.offsets[experts] < 0 ||
            static_cast<uint64_t>(view.offsets[experts]) != view.count)
            throw std::runtime_error("invalid benchmark expert metadata view");
        for (int expert = 0; expert < experts; ++expert) {
            const int32_t begin = view.offsets[expert], end = view.offsets[expert + 1];
            if (end < begin || static_cast<std::size_t>(end - begin) > config_.num_tokens)
                throw std::runtime_error("invalid benchmark per-expert offsets or token count");
        }
        auto& table = route.incoming_experts.emplace_back();
        table.source_node_rank = source / config_.num_gpus_per_node;
        table.source_gpu_index = source % config_.num_gpus_per_node;
        table.destination_node_rank = config_.node_rank;
        table.destination_gpu_index = config_.local_gpu_index;
        table.num_nodes = config_.num_nodes;
        table.num_gpus_per_node = config_.num_gpus_per_node;
        table.num_experts = config_.router_num_experts;
        table.experts_per_gpu = experts;
        table.first_global_expert = (config_.node_rank * config_.num_gpus_per_node + config_.local_gpu_index) * experts;
        table.num_tokens = config_.num_tokens;
        table.top_k = config_.router_top_k;
        table.weighted_contributions = weighted != nullptr;
        const float* weights = weighted ? weighted->source_weights[source] : nullptr;
        if ((weighted && view.count && !weights) || reinterpret_cast<uintptr_t>(weights) % alignof(float))
            throw std::runtime_error("invalid benchmark expert weight address");
        const auto* slots = score_route ? score_route->source_slots[source] : nullptr;
        if (score_route && view.count && !slots)
            throw std::runtime_error("missing benchmark expert score slots");
        if (borrow != BenchmarkBorrow::None) {
            table.borrow_expert_lists(view.offsets, view.indices, view.count, weights, slots);
        } else {
            table.expert_offsets.assign(view.offsets, view.offsets + experts + 1);
            if (view.count) table.expert_token_indices.assign(view.indices, view.indices + view.count);
            if (weights && view.count) table.expert_route_weights.assign(weights, weights + view.count);
            if (slots && view.count) table.expert_score_slots.assign(slots, slots + view.count);
        }
    }
    expert_views.end();
    const float* local_weights = weighted ? weighted->local_weights : nullptr;
    if (borrow == BenchmarkBorrow::RouteViews) {
        ScopedPreparedRange source_route(trace_install, "router/route_install/source_route_validation", iteration);
        route.source->borrow_benchmark_host(host_route->r, host_route->node_offsets, host_route->x3,
                                           host_route->x4, host_route->packed_count, local_weights);
        if (staging) {
            const auto masks = route.source->token_masks_view(config_.node_rank);
            if (masks.size() != staging->rows || (staging->rows && masks.data() != staging->x4))
                throw std::runtime_error("compute route does not match the released local forwarding slice");
        }
    } else if (host_route) {
        route.source->initialize_benchmark_host(host_route->r, host_route->node_offsets, host_route->x3,
                                                host_route->x4, host_route->packed_count, local_weights);
    } else {
        route.source->initialize_benchmark(handoff.device_r, handoff.device_node_offsets, handoff.device_x3,
                                           handoff.device_x4, local_weights);
    }
    // From this point a partial install may already have retained source pointers.
    // Shutdown retires these as well if the installation fails.
    benchmark_expert_lists_borrowed_ = borrow != BenchmarkBorrow::None;
    install_iteration_routing(iteration, std::move(route), device_indices, mode, trace_install);
}

void Proxy::retire_borrowed_benchmark_routing(uint64_t iteration) {
    if (!initialized_ || routing_failed_ || !benchmark_expert_lists_borrowed_ ||
        routing_iteration_ != iteration || completed_routing_iterations_.load() <= iteration)
        throw std::runtime_error("retirement requires the completed iteration's active borrowed benchmark routing");
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    retire_benchmark_route_readers_locked();
}

void Proxy::retire_benchmark_route_readers_locked() {
    // The last forwarding scan may already hold a shared lock. Once it exits,
    // subsequent scans skip this completed generation while the payload is idle.
    cuda_buffers_.retire_return_maps();
    cuda_buffers_.retire_borrowed_expert_metadata();
    if (iteration_source_ && iteration_source_->has_borrowed_source_route())
        iteration_source_.reset();
    benchmark_expert_lists_borrowed_ = false;
}

bool Proxy::benchmark_metadata_reuse_available() const {
    return initialized_ && config_.router_benchmark_metadata_enabled && peers_.size() == 1 &&
           peers_.front().iteration_control != nullptr;
}

void Proxy::exchange_benchmark_metadata_reuse(uint64_t iteration) {
    if (!iteration && benchmark_metadata_reuse_available())
        throw std::runtime_error("metadata reuse requires a completed previous iteration with its borrowed route retired");
    exchange_benchmark_metadata_ready(iteration);
}

void Proxy::check_benchmark_metadata_ready(uint64_t iteration) const {
    if (!config_.router_benchmark_metadata_enabled)
        throw std::runtime_error("metadata readiness requires benchmark routing");
    const bool ready_to_install = routing_install_required(iteration) && !benchmark_expert_lists_borrowed_;
    if (iteration == 0) {
        if (!benchmark_compute_reserved_ || routing_iteration_ || !ready_to_install)
            throw std::runtime_error("the first metadata marker requires reserved compute storage before route submission");
    } else if (!ready_to_install || routing_iteration_ != iteration - 1) {
        throw std::runtime_error("metadata reuse requires a completed previous iteration with its borrowed route retired");
    }
    if (prepared_forwarding_ && prepared_forwarding_->staging.epoch == forward_epoch(iteration) + 1)
        throw std::runtime_error("metadata readiness must precede local staging release");
    if (metadata_reuse_iteration_ == iteration)
        throw std::runtime_error("metadata reuse already exchanged for iteration " + std::to_string(iteration));
}

void Proxy::exchange_benchmark_metadata_ready(uint64_t iteration) {
    if (!benchmark_metadata_reuse_available())
        throw std::runtime_error("benchmark metadata reuse requires a persistent peer channel");
    check_benchmark_metadata_ready(iteration);
    try {
        // The exchange worker supplies the eight-rank local gate before the
        // first graph write. Only the same-index TCP exchange belongs here.
        exchange_peer_phase("metadata_reuse", iteration, &early_forward_stop_);
        metadata_reuse_iteration_ = iteration;
    } catch (...) {
        // Part of the frame may already have reached the peer.
        routing_failed_ = true;
        throw;
    }
}

void Proxy::install_iteration_routing(uint64_t iteration, IterationRouteData route,
                                      const RdmaProxyBenchmarkDeviceIndices* device_indices,
                                      BenchmarkInstall mode, bool trace_install) {
    // The previous completion barrier retired all data WRs, but the ready
    // thread may still be leaving its last scan. Hold the lock through
    // validation and rollback so readers can only see a committed route.
    ScopedPreparedRange route_lock_wait(trace_install, "router/route_install/route_lock_wait", iteration);
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    route_lock_wait.end();
    try {
        // Return-map construction borrows both the local route and peer x4 storage.
        cuda_buffers_.retire_return_maps();
        const bool split = mode != BenchmarkInstall::Synchronous;
        const auto incoming_peers = split ? static_cast<size_t>(config_.num_nodes - 1) : route.incoming_nodes.size();
        if (!route.source || incoming_peers != peers_.size())
            throw std::runtime_error("iteration route is missing source or peer metadata");
        if (split) {
            if (!peers_.empty()) peers_.front().router_x4.swap(split_benchmark_receive_.next_masks);
        } else {
            for (auto& peer : peers_) {
                auto& remote = route.incoming_nodes.at(peer.peer_rank);
                if (remote.token_indices.size() != remote.token_masks.size())
                    throw std::runtime_error("iteration receive x3/x4 length mismatch");
                auto chunks = make_receive_chunks(remote.token_indices);
                swap_receive_chunks(peer, chunks);
                peer.router_x4 = std::move(remote.token_masks);
            }
        }
        iteration_source_ = std::move(route.source);
        if (config_.nvlink_forwarding_enabled) {
            cuda_buffers_.install_iteration_expert_metadata(std::move(route.incoming_experts), iteration,
                                                           device_indices, trace_install);
            if (!split) {
                prepare_forwarding_routing_tables();
                reset_peer_forwarding_progress();
            }
            if (!split || (peers_.empty() && !config_.nvlink_forward_local_staging_prepared_enabled))
                prepare_local_forwarding_routing_table();
        }
        local_router_input_staged_ = config_.router_local_input_staging_enabled && mode != BenchmarkInstall::BeforeStaging;
        routing_iteration_ = iteration;
        split_benchmark_receive_.transport_pending = split;
    } catch (...) {
        // Some peers may already have published the generation. Retrying a
        // partially installed iteration on this handle would reuse its epoch.
        routing_failed_ = true;
        if (iteration_source_ && iteration_source_->has_borrowed_source_route())
            iteration_source_.reset();
        throw;
    }
}

std::vector<ChunkDescriptor> Proxy::make_receive_chunks(TokenIndexView token_indices) const {
    return compute_chunks_from_token_index_view(token_indices, config_.token_dimension,
        dtype_size(config_.dtype), config_.tokens_per_chunk, config_.num_qps_per_peer);
}

void Proxy::enable_epoch_receivers() {
    if (!initialized_ || !benchmark_compute_reserved_ || routing_iteration_ || routing_failed_ ||
        iteration_prepared_ || receive_epoch_ || !uses_benchmark_staging_event() ||
        !config_.nvlink_forward_local_batch_sync_enabled || config_.nvlink_forward_out_of_order_chunks_enabled ||
        (config_.router_backward_dispatch_enabled && !config_.router_delayed_backward_enabled) ||
        (config_.rdma_qp_calibration_enabled && !rdma_qp_calibration_complete_))
        throw std::runtime_error("epoch receivers require reserved complete-round benchmark compute, "
                                 "prepared local batch synchronization and no pending calibration before route zero");
    // The caller's setup collective covers the first epoch.
    arm_receive_epoch(0);
}

void Proxy::arm_receive_epoch(uint64_t epoch) {
    // Payload QPs deliver an ordered end marker even for empty routes. Every
    // marker, verifier and forwarding reader has retired before rearming. No
    // peer can send again until our forward_done / iteration_done arrival.
    // Return traffic on the same QPs has separate counters and markers.
    ReceiveEpoch next{epoch, {}};
    const auto capacity = config_.num_tokens / config_.tokens_per_chunk +
                          (config_.num_tokens % config_.tokens_per_chunk != 0);
    for (const auto& peer : peers_) {
        for (const auto& worker : peer.workers) worker->configure_expected_chunks(capacity);
        next.baselines.push_back(capture_baselines(peer, {}));
    }
    receive_epoch_ = std::move(next);
}

void Proxy::bind_receive_chunks(PeerState& peer, std::size_t count) {
    for (const auto& worker : peer.workers) {
        if (receive_epoch_) worker->bind_expected_chunks(count);
        else worker->configure_expected_chunks(count);
    }
}

void Proxy::swap_receive_chunks(PeerState& peer, std::vector<ChunkDescriptor>& chunks) {
    bind_receive_chunks(peer, chunks.size());
    peer.receive_chunks.swap(chunks);
}

void Proxy::reset_peer_forwarding_progress() {
    for (std::size_t p = 0; p < peers_.size(); ++p) {
        forwarding_next_chunk_by_peer_[p] = 0;
        forwarding_next_batch_by_peer_[p] = 0;
        forwarding_ready_chunks_by_peer_[p].store(0);
        forwarding_ready_batches_by_peer_[p].store(0);
    }
}

bool Proxy::has_split_benchmark_route(uint64_t iteration) const {
    return split_benchmark_receive_.transport_pending && routing_iteration_ == iteration;
}

Proxy::BenchmarkPeerTables Proxy::build_benchmark_peer_tables(uint64_t iteration) const {
    auto read_lock = lock_forwarding_routes();
    if (!has_split_benchmark_route(iteration))
        throw std::runtime_error("no pending benchmark transport for this iteration");
    // The split two-node route has one same-index peer. Both tables own their rows
    // before the read lock releases the installed x3 and x4.
    const auto& peer = peers_.at(0);
    const auto& indices = split_benchmark_receive_.indices;
    BenchmarkPeerTables tables{iteration, make_receive_chunks({indices.data(), indices.size()}),
                               make_peer_forwarding_masks(peer, indices.size())};
    if (tables.receive_chunks.size() > peer.receive_chunks.size()) {
        // Grow storage without changing the live QP counters or their extent.
        for (const auto& worker : peer.workers) worker->reserve_expected_chunks(tables.receive_chunks.size());
    }
    return tables;
}

void Proxy::install_benchmark_peer_tables(BenchmarkPeerTables tables) {
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    ScopedPreparedRange held(config_.router_benchmark_staging_release_nvtx_enabled,
                             "router/peer_transport_route_lock_held", tables.iteration);
    if (!has_split_benchmark_route(tables.iteration))
        throw std::runtime_error("no pending benchmark transport for this iteration");
    if (early_forward_stop_) throw std::runtime_error("benchmark forward transfer cancelled");
    if (!config_.nvlink_forward_local_staging_prepared_enabled)
        prepare_local_forwarding_routing_table();
    auto& peer = peers_.at(0);
    swap_receive_chunks(peer, tables.receive_chunks);
    peer.forwarding_routing_table.swap(tables.forwarding_masks);
    reset_peer_forwarding_progress();
    // The old per-chunk row lists are destroyed with tables after unlocking.
}

void Proxy::queue_early_forward(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(early_forward_mutex_);
    if (early_forward_stop_ || early_forward_result_.valid())
        throw std::runtime_error("cannot start another benchmark forward transfer");
    early_forward_job_ = std::packaged_task<ForwardTransfer()>(
        [this, iteration] { return prepare_forward_transfer(forward_epoch(iteration), true); });
    early_forward_result_ = early_forward_job_.get_future();
    early_forward_changed_.notify_one();
}

void Proxy::early_forward_loop() {
    std::unique_lock<std::mutex> lock(early_forward_mutex_);
    for (;;) {
        early_forward_changed_.wait(lock, [&] { return early_forward_stop_ || early_forward_job_.valid(); });
        if (!early_forward_job_.valid()) return;
        auto job = std::move(early_forward_job_);
        lock.unlock();
        job();  // The future carries both the distributor and setup/peer failures.
        lock.lock();
    }
}

void Proxy::cancel_early_forward() {
    std::lock_guard<std::mutex> lock(early_forward_mutex_);
    early_forward_stop_ = true;
    early_forward_changed_.notify_one();
}

void Proxy::cancel_early_up(uint64_t iteration) {
    cuda_buffers_.cancel_early_up(iteration);
    cancel_early_forward();
}

const RouterExpertMetadata& Proxy::router_expert_metadata_for_source(
    int source_node_rank,
    int source_gpu_index) const {
    const auto& buffer = cuda_buffers_.nvlink_receive_buffer_for_source(
        source_node_rank, source_gpu_index);
    if (!buffer.expert_metadata_ready) {
        throw std::runtime_error("router expert metadata is not ready for source GPU");
    }
    return buffer.expert_metadata;
}

RouterExpertTokenHeadState Proxy::router_expert_token_head_state_for_source(
    int source_node_rank,
    int source_gpu_index) const {
    return cuda_buffers_.expert_token_head_state_for_source(
        source_node_rank, source_gpu_index);
}

RouterComputationSchedulerState
Proxy::router_computation_scheduler_state() const {
    return cuda_buffers_.router_computation_scheduler_state();
}

const RouterNotificationPublicationBuffers&
Proxy::router_notification_publication_buffers() const {
    return cuda_buffers_.router_notification_publication_buffers();
}

void Proxy::run_once() {
    run_iteration_step(0);
    report_rdma_bandwidth_summary();
}

void Proxy::run() {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    for (uint64_t iteration = 0;
         config_.num_iterations == 0 || iteration < static_cast<uint64_t>(config_.num_iterations);
         ++iteration) {
        run_iteration_step(iteration);
    }
    finish_run();
}

bool Proxy::prepare_early_up(uint64_t iteration, uintptr_t stream) {
    if (!initialized_ || routing_failed_ || routing_iteration_ != iteration || iteration_prepared_)
        throw std::runtime_error("early up launch requires an installed, unprepared route");
    if (!has_split_benchmark_route(iteration) || config_.expert_gemm_device_capacity != 9)
        return false;
    if (!local_router_input_staged_)
        throw std::runtime_error("early up requires benchmark staging completion");
    return cuda_buffers_.prepare_early_up(iteration, stream);
}

bool Proxy::native_local_publication_supported() const {
    return config_.router_benchmark_metadata_enabled && config_.router_local_input_early_ready_enabled &&
        config_.expert_gemm_device_capacity == 9;
}

int Proxy::native_local_publication_state(uint64_t iteration) const {
    cuda_buffers_.check_early_up_cancelled();
    if (!initialized_ || routing_failed_ || routing_iteration_ != iteration)
        throw std::runtime_error("native local publication requires the installed route");
    if (!local_publication_binding_.stream)
        return native_local_publication_supported() ? RDMA_PROXY_LOCAL_UNBOUND : RDMA_PROXY_LOCAL_INACTIVE;
    return has_split_benchmark_route(iteration) ? local_publication_binding_.state : RDMA_PROXY_LOCAL_INACTIVE;
}

void Proxy::bind_native_local_publication(uintptr_t stream, const RdmaProxyCpuScatterConfig* scatter,
                                          std::size_t bytes) {
    cuda_buffers_.check_early_up_cancelled();
    if (!initialized_ || routing_failed_ || iteration_prepared_ || !stream ||
        !native_local_publication_supported() ||
        (scatter != nullptr) != (bytes != 0))
        throw std::runtime_error("invalid native local-publication binding");
    if (routing_iteration_ && has_split_benchmark_route(*routing_iteration_) &&
        local_router_input_early_ready_requested_.load(std::memory_order_acquire) == forward_epoch(*routing_iteration_) + 1)
        throw std::runtime_error("cannot replace an active local-publication binding");
    LocalPublicationBinding next;
    next.stream = stream;
    next.slab_bytes = bytes;
    if (scatter) {
        if (scatter->struct_size != sizeof(*scatter) || scatter->num_sources == 0 ||
            scatter->num_sources > static_cast<uint64_t>(config_.num_nodes) * config_.num_gpus_per_node ||
            !scatter->source_pairs || !scatter->output_bases || !scatter->counts ||
            !scatter->scatter_addresses || scatter->scatter_addresses % 16 ||
            bytes > std::numeric_limits<uintptr_t>::max() - scatter->scatter_addresses)
            throw std::runtime_error("invalid persistent scatter slab or source geometry");
        next.scatter = *scatter;
        next.sources.assign(scatter->source_pairs, scatter->source_pairs + 2 * scatter->num_sources);
        next.bases.assign(scatter->output_bases, scatter->output_bases + scatter->num_sources);
        next.scatter.source_pairs = nullptr;
        next.scatter.output_bases = nullptr;
    }
    local_publication_binding_ = std::move(next);
    if (local_router_input_staged_ && routing_iteration_ && has_split_benchmark_route(*routing_iteration_))
        try_native_local_publication(*routing_iteration_);
}

void Proxy::try_native_local_publication(uint64_t iteration) {
    auto& binding = local_publication_binding_;
    binding.state = RDMA_PROXY_LOCAL_INACTIVE;
    if (!cuda_buffers_.router_notification_publication_buffers().table_rows) return;
    if (!local_router_input_staged_) throw std::runtime_error("local benchmark staging is incomplete");
    try {
        auto scatter = binding.scatter;
        ScatterSlabLayout layout{};
        uintptr_t packed_weights = 0;
        if (binding.slab_bytes) {
            scatter.source_pairs = binding.sources.data();
            scatter.output_bases = binding.bases.data();
            scatter.routes = cuda_buffers_.router_computation_num_tokens();
            layout = scatter_slab_layout(scatter.routes, scatter.tile_n ? 2 : 1,
                                         config_.router_weighted_contributions_enabled,
                                         cuda_buffers_.cpu_scatter_score_codes_enabled());
            if (layout.total_bytes > binding.slab_bytes) {
                binding.state = RDMA_PROXY_LOCAL_NEEDS_STORAGE;
                return;
            }
            if (config_.router_weighted_contributions_enabled)
                packed_weights = scatter.scatter_addresses + layout.weight_offset;
        }
        const bool trace = config_.router_benchmark_staging_release_nvtx_enabled;
        {
            ScopedPreparedRange arm(trace, "router/staging_release/arm_up", iteration);
            if (!prepare_early_up(iteration, binding.stream)) return;
        }
        if (binding.slab_bytes) {
            ScopedPreparedRange scatter_setup(trace, "router/staging_release/scatter_setup", iteration);
            configure_cpu_scatter_async(scatter, packed_weights, layout.total_bytes);
        }
        prepare_local_publication(iteration);
        binding.state = RDMA_PROXY_LOCAL_REQUESTED;
    } catch (...) {
        routing_failed_ = true;
        cancel_early_forward();
        throw;
    }
}

void Proxy::prepare_gather_inputs(uint64_t iteration, bool require_early_up) {
    const bool trace = require_early_up && config_.router_benchmark_staging_release_nvtx_enabled;
    if (has_split_benchmark_route(iteration) && !local_router_input_staged_)
        throw std::runtime_error("gather preparation requires benchmark staging completion");
    if (config_.router_local_input_early_ready_enabled) {
        const auto requested = local_router_input_early_ready_requested_.load(std::memory_order_acquire);
        if (requested) {
            ScopedPreparedRange wait(trace, "router/staging_release/wait_previous_local", iteration);
            wait_for_local_router_input_ready(requested - 1);
        }
    }
    if (forwarding_rounds_ && forwarding_round_requested_.load(std::memory_order_acquire) !=
        forwarding_round_completed_.load(std::memory_order_acquire))
        throw std::runtime_error("cannot reset while forwarding rounds are pending");
    {
        ScopedPreparedRange reset(trace, "router/staging_release/scheduler_reset", iteration);
        cuda_buffers_.begin_router_notification_iteration(iteration, require_early_up);
    }
    // The publication stream owns ready_rows=0. On the early path prepare_early_up
    // already queued it. Join that reset before requesting local input.
    {
        ScopedPreparedRange sync(trace, "router/staging_release/stream_sync", iteration);
        cuda_buffers_.synchronize_router_notification_stream();
    }
    if (config_.router_local_input_staging_enabled && !local_router_input_staged_) {
        const auto& local_x3 =
            router_routing_.token_indices_for_node(config_.node_rank);
        cuda_buffers_.stage_local_router_input(
            local_x3,
            router_routing_.device_token_indices_for_node(config_.node_rank));
        local_router_input_staged_ = true;
        RDMA_PROXY_LOG_INFO(
            "staged local router input source_node=", config_.node_rank,
            " source_gpu=", config_.local_gpu_index,
            " tokens=", local_x3.size());
    }
    prepared_iteration_ = iteration;
}

void Proxy::prepare_local_publication(uint64_t iteration) {
    cuda_buffers_.check_early_up_cancelled();
    if (!initialized_ || routing_failed_ || iteration_prepared_ || !has_split_benchmark_route(iteration) ||
        !config_.router_local_input_early_ready_enabled)
        throw std::runtime_error("local publication requires the installed early benchmark route");
    if (local_router_input_early_ready_requested_.load(std::memory_order_acquire) == forward_epoch(iteration) + 1) return;
    prepare_gather_inputs(iteration, true);
    request_benchmark_local_input(iteration);
    if (config_.router_benchmark_staging_release_nvtx_enabled)
        mark_iteration("router/staging_release/input_requested", iteration);
}

void Proxy::request_benchmark_local_input(uint64_t iteration) {
    const auto epoch = forward_epoch(iteration);
    request_local_router_input_ready(epoch);
    if (!config_.nvlink_forward_local_staging_prepared_enabled) return;
    const auto marker = epoch + 1;
    if (forwarding_rounds_) forwarding_round_requested_.store(marker, std::memory_order_release);
    // An event-backed sender may already have advanced to round one or later.
    if (prepared_forwarding_->local_iteration.load(std::memory_order_acquire) != marker)
        release_prepared_local_forwarding(epoch);
}

void Proxy::release_prepared_local_forwarding(uint64_t epoch) {
    const auto marker = epoch + 1;
    // Round zero advertises reusable destination storage. The first real batch
    // still participates in the existing per-round bandwidth handshake.
    auto& arrival = local_iteration_sync_slot(config_.local_gpu_index)->prepared_arrivals[
        static_cast<std::size_t>(LocalNvlinkBatchSyncPhase::kLocalInputStaging)];
    atomic_store_u64(&arrival.round, 0);
    atomic_store_u64(&arrival.iteration, marker);
    prepared_forwarding_->local_iteration.store(marker, std::memory_order_release);
    prepared_forwarding_->changed.notify_all();
}

void Proxy::prepare_iteration_step(uint64_t iteration) {
    if (payload_state_ != PayloadState::Pending)
        throw std::runtime_error("cannot prepare after an unfinished or failed payload");
    cuda_buffers_.check_early_up_cancelled();
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    if (config_.num_iterations != 0 && iteration >= config_.num_iterations) {
        throw std::runtime_error("proxy iteration index exceeds configured num_iterations");
    }
    if (config_.router_dynamic_routing_enabled) prepare_routing(iteration);
    if (config_.rdma_qp_calibration_enabled && !rdma_qp_calibration_complete_) {
        calibrate_rdma_qps();
    }
    if (iteration_prepared_) {
        if (prepared_iteration_ == iteration) return;
        throw std::runtime_error(
            "cannot prepare a new proxy iteration while another is pending");
    }
    const bool local_requested = has_split_benchmark_route(iteration) &&
        local_router_input_early_ready_requested_.load(std::memory_order_acquire) == forward_epoch(iteration) + 1;
    if (!local_requested) prepare_gather_inputs(iteration, false);
    prepare_return_epoch(forward_return_epoch(iteration));
    iteration_prepared_ = true;
    if (has_split_benchmark_route(iteration)) {
        try {
            if (!local_requested) request_benchmark_local_input(iteration);
        } catch (...) {
            routing_failed_ = true;
            iteration_prepared_ = false;
            throw;
        }
    } else if (forwarding_rounds_) {
        forwarding_round_requested_.store(forward_epoch(iteration) + 1, std::memory_order_release);
    }
}

void Proxy::run_iteration_step(uint64_t iteration) {
    if (config_.router_backward_dispatch_enabled)
        throw std::runtime_error("backward dispatch requires the split forward/backward embedding API");
    run_iteration_payload(iteration);
    complete_iteration_step(iteration);
}

void Proxy::prepare_return_epoch(uint64_t epoch) {
    if (config_.nvlink_return_completion_notifications_enabled) {
        if (!return_copies_configured_)
            throw std::runtime_error("return notifications require configured per-group return copies");
        if (epoch && !return_notifications_complete(epoch - 1))
            throw std::runtime_error("previous return notifications have not drained");
        return_group_progress_.reset(epoch);
    }
    prepare_rdma_returns(epoch);
    down_ready_trace_.reset(epoch, config_.router_backward_combine_enabled && is_backward_epoch(epoch));
}

void Proxy::run_iteration_payload(uint64_t iteration) {
    if (payload_state_ != PayloadState::Pending)
        throw std::runtime_error("iteration payload already ran or failed");
    cuda_buffers_.check_early_up_cancelled();
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    if (config_.num_iterations != 0 && iteration >= config_.num_iterations) {
        throw std::runtime_error("proxy iteration index exceeds configured num_iterations");
    }
    if (!iteration_prepared_) prepare_iteration_step(iteration);
    if (prepared_iteration_ != iteration) {
        throw std::runtime_error("prepared proxy iteration index does not match run request");
    }
    try {
        run_iteration(forward_epoch(iteration));
        finish_rdma_returns();
        cuda_buffers_.check_down_metadata_error();
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        if (has_split_benchmark_route(iteration)) routing_failed_ = true;
        throw;
    }
    // Routes, receive buffers and the generation remain live for the embedder.
    payload_state_ = PayloadState::ReadyForDone;
    if (config_.rdma_return_tail_nvtx_enabled && rdma_returns_)
        mark_iteration("meon/return_tail/native_payload_done", rdma_returns_->iteration);
}

void Proxy::mark_forward_done() {
    dynamic_payload_active_.store(false);
    payload_state_ = PayloadState::ForwardDone;
}

void Proxy::complete_forward_step(uint64_t iteration) {
    if (!config_.router_backward_dispatch_enabled || prepared_iteration_ != iteration ||
        payload_state_ != PayloadState::ReadyForDone)
        throw std::runtime_error("forward_done requires the matching completed forward payload");
    try {
        synchronize_iteration_phase("forward_done", forward_epoch(iteration));
        mark_forward_done();
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

bool Proxy::training_vote_available() const {
    if (!initialized_ || !training_vote_slots_) return false;
    if (config_.num_nodes == 1) return peers_.empty();
    return config_.num_nodes == 2 && peers_.size() == 1 && peers_[0].iteration_control &&
           peers_[0].remote_gpu_index == config_.local_gpu_index && peers_[0].peer_rank == 1 - config_.node_rank;
}

int32_t Proxy::training_vote(uint32_t call, uint64_t operation, uint64_t generation, bool failed) {
    if (!training_vote_available()) throw std::runtime_error("native training vote is unavailable");
    const bool finish = call == RDMA_PROXY_TRAINING_FINISH_SAVED;
    constexpr uint32_t invalid_state = 2; // A native protocol failure is terminal on every rank.
    const bool unsupported = !config_.router_delayed_backward_enabled &&
        (call == RDMA_PROXY_TRAINING_SAVED_FORWARD || call == RDMA_PROXY_TRAINING_BACKWARD);
    TrainingBallot local{operation, generation, call, static_cast<uint32_t>(failed || unsupported)};
    if (payload_state_ == PayloadState::Failed) local.failed = invalid_state;
    if (payload_state_ == PayloadState::BackwardVoting &&
        (call != RDMA_PROXY_TRAINING_BACKWARD || operation != transport_epoch_.load() ||
         !selected_backward(generation)))
        local.failed = invalid_state;
    if (finish) {
        local.operation = forward_epoch(generation);
        if (!config_.router_delayed_backward_enabled || prepared_iteration_ != generation ||
            route_iteration(local.operation) != generation || payload_state_ != PayloadState::ReadyForDone)
            local.failed = invalid_state;
    }
    const int gpu = config_.local_gpu_index, gpus = config_.num_gpus_per_node;
    auto* channel = peers_.empty() ? nullptr : peers_[0].iteration_control.get();
    try {
        if (atomic_load_u32(&local_iteration_sync_header_->training_vote_aborted))
            throw std::runtime_error("native training control was aborted");
        // Count attempted votes, including retries of the same API operation.
        const auto round = ++training_vote_round_;
        if (!round) throw std::runtime_error("training vote control round exhausted");
        auto& slot = training_vote_slots_[gpu].rounds[round % 2];
        slot.pair[0] = local;
        if (channel)
            slot.pair[1] = channel->exchange_training_vote(local, round, config_.node_rank * gpus + gpu,
                peers_[0].peer_rank * gpus + gpu, config_.completion_timeout_ms, &early_forward_stop_);
        atomic_store_u64(&slot.sequence, round);

        // Round n+2 cannot publish until every local reader has entered n+1.
        // The second slot lets a fast caller retry without overwriting n's votes.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.completion_timeout_ms);
        bool close_requested = false, has_error = false, invalid = false, mismatch = false;
        for (int i = 0; i < gpus; ++i) {
            const auto& arrival = training_vote_slots_[i].rounds[round % 2];
            while (atomic_load_u64(&arrival.sequence) != round) {
                if (early_forward_stop_ || atomic_load_u32(&local_iteration_sync_header_->training_vote_aborted))
                    throw std::runtime_error("native training vote cancelled");
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("local training vote timed out waiting for GPU " + std::to_string(i));
                std::this_thread::yield();
            }
            for (int n = 0; n < config_.num_nodes; ++n) {
                const auto& vote = arrival.pair[n];
                invalid |= vote.call < RDMA_PROXY_TRAINING_FORWARD || vote.call > RDMA_PROXY_TRAINING_FINISH_SAVED ||
                           vote.failed > 1 || finish != (vote.call == RDMA_PROXY_TRAINING_FINISH_SAVED);
                close_requested |= vote.call == RDMA_PROXY_TRAINING_CLOSE;
                has_error |= vote.failed != 0;
                mismatch |= vote.call != local.call || vote.operation != local.operation ||
                            vote.generation != local.generation;
            }
        }
        if (invalid || (finish && mismatch))
            throw std::runtime_error("invalid training vote phase, forward state or transport epoch");
        if (finish) {
            if (has_error) payload_state_ = PayloadState::Failed;
            else mark_forward_done();
        }
        if (close_requested) return RDMA_PROXY_TRAINING_CLOSE_ALL;
        return has_error || mismatch ? RDMA_PROXY_TRAINING_DIAGNOSE : RDMA_PROXY_TRAINING_PROCEED;
    } catch (...) {
        atomic_store_u32(&local_iteration_sync_header_->training_vote_aborted, 1);
        if (channel) channel->close();
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

void Proxy::begin_training_forward(uint64_t iteration, bool save) {
    if (!config_.router_delayed_backward_enabled || payload_state_ != PayloadState::Pending ||
        !routing_install_required(iteration) || benchmark_expert_lists_borrowed_)
        throw std::runtime_error("begin a training forward before installing its route");
    cuda_buffers_.set_save_forward(save);
}

void Proxy::save_training_route_locked(uint64_t iteration) {
    if (cuda_buffers_.save_forward()) {
        SavedRoute route;
        route.source = active_routing().snapshot_dispatch_route();
        for (const auto& peer : peers_) route.peers.push_back({peer.receive_chunks, peer.router_x4});
        route.gather = cuda_buffers_.save_backward_gather(iteration);
        saved_routes_.emplace(iteration, std::move(route));
    }
}

void Proxy::retire_training_forward_routing(uint64_t iteration) {
    if (!initialized_ || !config_.router_delayed_backward_enabled || !iteration_prepared_ ||
        payload_state_ != PayloadState::ReadyForDone || prepared_iteration_ != iteration ||
        routing_failed_ || !benchmark_expert_lists_borrowed_ || routing_iteration_ != iteration ||
        completed_routing_iterations_.load() != iteration)
        throw std::runtime_error("training retirement requires the current borrowed forward before forward_done");
    try {
        cuda_buffers_.check_early_up_cancelled();
        if (config_.router_backward_combine_enabled) wait_return_epoch(forward_return_epoch(iteration));
        // Once forward_done is visible, a peer may overwrite the exchange even
        // before our release_forward. Keep only owned data past that point.
        dynamic_payload_active_.store(false);
        std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
        save_training_route_locked(iteration);
        retire_benchmark_route_readers_locked();
        cuda_buffers_.check_down_metadata_error();
        training_route_retired_ = true;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

void Proxy::release_forward(uint64_t iteration) {
    if (!config_.router_delayed_backward_enabled || routing_iteration_ != iteration ||
        payload_state_ != PayloadState::ForwardDone)
        throw std::runtime_error("release requires the completed training forward");
    if (!training_route_retired_ && config_.router_backward_combine_enabled)
        wait_return_epoch(forward_return_epoch(iteration));
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    if (!training_route_retired_) save_training_route_locked(iteration);
    training_route_retired_ = false;
    iteration_prepared_ = false;
    payload_state_ = PayloadState::Pending;
    transport_route_.store(++completed_routing_iterations_);
    ++transport_epoch_;
}

void Proxy::activate_saved_forward(uint64_t iteration) {
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    auto found = saved_routes_.find(iteration);
    if (!config_.router_delayed_backward_enabled || found == saved_routes_.end() ||
        payload_state_ != PayloadState::Pending || benchmark_expert_lists_borrowed_ ||
        routing_iteration_ == completed_routing_iterations_.load())
        throw std::runtime_error("backward requires an outstanding context and retired forward readers");
    auto& saved = found->second;
    try {
        iteration_source_ = std::move(saved.source);
        for (std::size_t i = 0; i < peers_.size(); ++i) {
            peers_[i].router_x4 = std::move(saved.peers[i].masks);
            peers_[i].receive_chunks = std::move(saved.peers[i].chunks);
        }
        prepare_forwarding_routing_tables();
        routing_iteration_ = prepared_iteration_ = iteration;
        transport_route_.store(iteration);
        selected_backward_epoch_.store(transport_epoch_.load());
        local_router_input_staged_ = true;
        payload_state_ = PayloadState::SavedRouteActive;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

bool Proxy::selected_backward(uint64_t iteration) const {
    return config_.router_delayed_backward_enabled && is_backward_epoch(transport_epoch_.load()) &&
           transport_route_.load() == iteration;
}

uint64_t Proxy::arm_backward_receivers(uint64_t iteration) {
    const bool delayed = config_.router_delayed_backward_enabled;
    if (!config_.router_backward_dispatch_enabled || routing_iteration_ != iteration ||
        payload_state_ != (delayed ? PayloadState::SavedRouteActive : PayloadState::ForwardDone))
        throw std::runtime_error("backward_start requires the matching forward_done");
    try {
        const auto rows = cuda_buffers_.enqueue_backward_gather(iteration,
            delayed ? &saved_routes_.at(iteration).gather : nullptr);
        {
            std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
            for (auto& peer : peers_) bind_receive_chunks(peer, peer.receive_chunks.size());
            reset_peer_forwarding_progress();
            prepare_local_forwarding_routing_table();
        }
        backward_transfer_ = build_transfer(backward_epoch(iteration));
        // Receiver setup uses only host routing data. Join the uploads here,
        // outside the route lock and before either start protocol admits sends.
        cuda_buffers_.synchronize_router_notification_stream();
        iteration_prepared_ = true;
        payload_state_ = PayloadState::BackwardVoting;
        return rows;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        // A failed enqueue or transfer build can leave DMA reading pinned slabs.
        if (!backward_transfer_) cuda_buffers_.synchronize_router_notification_stream();
        throw;
    }
}

void Proxy::commit_backward_receivers(uint64_t epoch) {
    // A fast peer can already have sent a notification. The receiver holds
    // future epochs in their queues until this request. Never start a round
    // for a rejected call, which can retry with a different route at this epoch.
    if (forwarding_rounds_) forwarding_round_requested_.store(epoch + 1, std::memory_order_release);
    if (config_.router_local_input_early_ready_enabled)
        backward_transfer_->start = statistics_time();
    payload_state_ = PayloadState::BackwardPrepared;
}

uint64_t Proxy::prepare_backward_step(uint64_t iteration) {
    const auto rows = arm_backward_receivers(iteration);
    try {
        const auto epoch = backward_epoch(iteration);
        if (!receive_epoch_) synchronize_iteration_start(epoch);
        commit_backward_receivers(epoch);
        return rows;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

uint64_t Proxy::prepare_backward_receivers(uint64_t iteration, uint64_t operation) {
    // In delayed training every accepted API operation consumes one transport
    // epoch. The collective will compare operation and saved ID across ranks.
    if (operation != transport_epoch_.load())
        throw std::runtime_error("backward operation does not match the transport epoch");
    activate_saved_forward(iteration);
    return arm_backward_receivers(iteration);
}

void Proxy::resolve_backward_receivers(uint64_t iteration, bool accepted) {
    if (payload_state_ != PayloadState::BackwardVoting || !selected_backward(iteration))
        throw std::runtime_error("no matching backward receiver preparation to resolve");
    if (accepted) {
        const auto epoch = backward_epoch(iteration);
        commit_backward_receivers(epoch);
        if (receive_epoch_) {
            // The caller joined the dO gather before acceptance. Release only
            // the staged x3 rows while it replays the saved compute operands.
            // run_backward_payload still owns RDMA and remote forwarding.
            release_prepared_local_forwarding(epoch);
            if (config_.router_benchmark_staging_release_nvtx_enabled || config_.nvlink_forward_prepared_nvtx_enabled)
                mark_iteration("meon/backward/local_forwarding_requested", epoch);
        }
        return;
    }
    if (receive_epoch_) {
        // A peer may have already sent data for this epoch. Never reinterpret
        // it as a retry of another saved route.
        payload_state_ = PayloadState::Failed;
        throw std::runtime_error("cannot retry a backward with epoch receivers");
    }

    // All ranks rejected before dispatch. Give ownership back to the saved
    // context without advancing the transport or metadata generation.
    cuda_buffers_.discard_backward_gather(iteration);
    std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
    backward_transfer_.reset();
    auto& saved = saved_routes_.at(iteration);
    saved.source = std::move(iteration_source_);
    for (std::size_t i = 0; i < peers_.size(); ++i) {
        saved.peers[i].masks = std::move(peers_[i].router_x4);
        saved.peers[i].chunks = std::move(peers_[i].receive_chunks);
    }
    const auto completed = completed_routing_iterations_.load();
    routing_iteration_ = prepared_iteration_ = completed - 1;
    transport_route_.store(completed);
    selected_backward_epoch_.store(UINT64_MAX);
    iteration_prepared_ = false;
    payload_state_ = PayloadState::Pending;
}

void Proxy::run_backward_payload(uint64_t iteration) {
    if (!config_.router_backward_dispatch_enabled || routing_iteration_ != iteration ||
        payload_state_ != PayloadState::BackwardPrepared)
        throw std::runtime_error("backward dispatch requires the matching backward_start");
    try {
        run_iteration(backward_epoch(iteration));
        cuda_buffers_.finish_backward_gather(iteration, false);
        payload_state_ = PayloadState::BackwardDone;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        cuda_buffers_.finish_backward_gather(iteration, true);
        throw;
    }
}

void Proxy::start_backward_returns(uint64_t iteration) {
    if (!config_.router_backward_combine_enabled || prepared_iteration_ != iteration ||
        payload_state_ != PayloadState::BackwardDone)
        throw std::runtime_error("backward returns require the matching completed gradient dispatch");
    try {
        if (!config_.router_delayed_backward_enabled) wait_return_epoch(forward_return_epoch(iteration));
        const auto epoch = backward_epoch(iteration);
        prepare_return_epoch(epoch);
        // The pinned counts and scatter addresses still describe the forward route.
        // Per-group copies acquire the new producer's prefix before reading payload.
        down_ready_trace_.arm_returns(epoch);
        payload_state_ = PayloadState::BackwardReturnsActive;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

void Proxy::finish_backward_returns(uint64_t iteration) {
    if (!config_.router_backward_combine_enabled || prepared_iteration_ != iteration ||
        payload_state_ != PayloadState::BackwardReturnsActive)
        throw std::runtime_error("backward return completion requires the matching active returns");
    try {
        finish_rdma_returns();
        wait_return_epoch(backward_epoch(iteration));
        payload_state_ = PayloadState::BackwardReturnsDone;
    } catch (...) {
        payload_state_ = PayloadState::Failed;
        throw;
    }
}

void Proxy::complete_iteration_step(uint64_t iteration, bool retire_before_done) {
    const auto required = config_.router_backward_combine_enabled ? PayloadState::BackwardReturnsDone :
                          config_.router_backward_dispatch_enabled ? PayloadState::BackwardDone : PayloadState::ReadyForDone;
    if (!initialized_ || !iteration_prepared_ || prepared_iteration_ != iteration ||
        payload_state_ != required)
        throw std::runtime_error("iteration completion requires the matching finished payload");
    if (retire_before_done && (config_.router_backward_dispatch_enabled || !config_.router_benchmark_metadata_enabled ||
        routing_failed_ || !benchmark_expert_lists_borrowed_ || routing_iteration_ != iteration ||
        completed_routing_iterations_.load() != iteration))
        throw std::runtime_error("combined retirement requires the current borrowed forward-only benchmark route");
    try {
        cuda_buffers_.check_early_up_cancelled();
        if (retire_before_done) {
            // Stop new forwarding scans and drain current readers before either
            // the peer or local completion marker can authorize an overwrite.
            dynamic_payload_active_.store(false);
            std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
            retire_benchmark_route_readers_locked();
            cuda_buffers_.check_down_metadata_error();
        }
        synchronize_iteration(config_.router_backward_dispatch_enabled ? backward_epoch(iteration) : forward_epoch(iteration));
        if (!retire_before_done) cuda_buffers_.check_down_metadata_error();
    } catch (...) {
        // Some peers may already have consumed our marker.
        payload_state_ = PayloadState::Failed;
        throw;
    }
    payload_state_ = PayloadState::Pending;
    iteration_prepared_ = false;
    if (config_.router_dynamic_routing_enabled) {
        if (!retire_before_done) dynamic_payload_active_.store(false);
        if (config_.router_delayed_backward_enabled) {
            std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
            saved_routes_.erase(iteration);
            iteration_source_.reset();
            // Metadata exchange numbers only forwards. Its next reuse marker
            // names the most recently retired exchange, even after several backwards.
            routing_iteration_ = completed_routing_iterations_.load() - 1;
            transport_route_.store(completed_routing_iterations_.load());
            ++transport_epoch_;
        } else {
            ++completed_routing_iterations_;
        }
    }
}

void Proxy::record_router_computation_end(
    uint64_t iteration,
    uintptr_t cuda_stream) {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    cuda_buffers_.record_router_computation_end(iteration, cuda_stream);
}

float Proxy::router_computation_elapsed_ms(uint64_t iteration) {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    return cuda_buffers_.router_computation_elapsed_ms(iteration);
}

std::size_t Proxy::router_computation_num_tokens() const {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    return cuda_buffers_.router_computation_num_tokens();
}

void Proxy::reserve_threaded_cpu_scatter(std::size_t address_columns, bool score_codes) {
    if (!initialized_ || !config_.router_dynamic_routing_enabled || routing_iteration_ || routing_failed_)
        throw std::runtime_error("reserve threaded CPU scatter before preparing the first dynamic route");
    if (score_codes && !config_.router_benchmark_metadata_enabled)
        throw std::runtime_error("packed score codes require benchmark routing with original top-k slots");
    cuda_buffers_.reserve_threaded_cpu_scatter(address_columns, score_codes);
}

bool Proxy::uses_benchmark_staging_event() const {
    return native_local_publication_supported() && config_.nvlink_forward_local_staging_prepared_enabled &&
           forwarding_rounds_ != nullptr;
}

std::future<void> Proxy::start_benchmark_staging_query_warmup() {
    if (!uses_benchmark_staging_event()) return {};
    std::packaged_task<void()> query([this] {
        ScopedPreparedRange warmup(true, "meon/setup/nvlink_submit_event_query");
        CudaForwardEvent event(config_.mock_mode);
        event.record(forwarding_stream_);
        event.synchronize();
        if (!benchmark_staging_event_ready_(event.native_handle(), config_.mock_mode))
            throw std::runtime_error("completed NVLink setup event reported not ready");
    });
    auto done = query.get_future();
    auto& state = *prepared_forwarding_;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.submitter_warmup = std::move(query);
    }
    state.changed.notify_all();
    return done;
}

bool Proxy::reserve_benchmark_compute() {
    if (!initialized_ || routing_iteration_ || routing_failed_ || iteration_prepared_)
        throw std::runtime_error("reserve benchmark compute before the first route");
    if (!native_local_publication_supported() || !config_.nvlink_forward_completion_notifications_enabled ||
        config_.nvlink_forward_notification_flush_only_enabled)
        return false;
    if (!benchmark_compute_reserved_) {
        try {
            auto warmup = start_benchmark_staging_query_warmup();
            cuda_buffers_.reserve_benchmark_compute();
            std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
            split_benchmark_receive_.indices.reserve(config_.num_tokens);
            split_benchmark_receive_.next_masks.reserve(config_.num_tokens);
            local_router_next_destination_token_.reserve(forwarding_destinations_.size());
            const auto chunks = config_.num_tokens / config_.tokens_per_chunk +
                                (config_.num_tokens % config_.tokens_per_chunk != 0);
            for (auto& peer : peers_) {
                // The split installer swaps this storage with next_masks each iteration.
                peer.router_x4.reserve(config_.num_tokens);
                for (auto& worker : peer.workers) worker->reserve_expected_chunks(chunks);
            }
            lock.unlock();
            if (warmup.valid()) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.completion_timeout_ms);
                for (;;) {
                    const auto status = warmup.wait_for(std::chrono::milliseconds(1));
                    check_forwarding_error();
                    if (forwarding_stop_.load()) throw std::runtime_error("NVLink submission stopped during setup");
                    if (status == std::future_status::ready) break;
                    if (std::chrono::steady_clock::now() >= deadline)
                        throw std::runtime_error("NVLink submission setup timed out");
                }
                warmup.get();
            }
            benchmark_compute_reserved_ = true;
        } catch (...) {
            routing_failed_ = true;
            throw;
        }
    }
    return true;
}

std::size_t Proxy::down_wave_capacity_words(const DownWaveGeometry& geometry) const {
    if (!initialized_) throw std::runtime_error("down wave sizing requires an initialized proxy");
    const auto routes = cuda_buffers_.dynamic_computation_route_capacity();
    const auto experts = config_.router_num_experts / (config_.num_nodes * config_.num_gpus_per_node);
    return down_wave_capacity(geometry, routes, experts).bytes / sizeof(int32_t);
}

void Proxy::configure_down_wave_schedule(const DownWaveGeometry& geometry, uintptr_t slab, uint64_t words) {
    if (iteration_prepared_ || words > std::numeric_limits<std::size_t>::max() / sizeof(int32_t) ||
        words < down_wave_capacity_words(geometry))
        throw std::runtime_error("down wave reservation requires an idle proxy and a full-capacity slab");
    cuda_buffers_.configure_down_wave_schedule(slab, static_cast<std::size_t>(words), geometry);
}

DownWaveLayout Proxy::start_down_wave_schedule(uint64_t iteration, const uint64_t* counts, uint64_t num_experts) {
    auto lock = lock_forwarding_routes();
    const auto experts = config_.router_num_experts / (config_.num_nodes * config_.num_gpus_per_node);
    if (!initialized_ || !counts || num_experts != static_cast<uint64_t>(experts) || iteration_prepared_ ||
        routing_failed_ || routing_iteration_ != iteration || iteration != completed_routing_iterations_.load())
        throw std::runtime_error("down wave start requires the current idle route and its local expert counts");
    std::vector<std::size_t> snapshot;
    snapshot.reserve(num_experts);
    for (std::size_t i = 0; i < num_experts; ++i) {
        if (counts[i] > std::numeric_limits<int32_t>::max())
            throw std::runtime_error("down wave expert count exceeds the descriptor range");
        snapshot.push_back(static_cast<std::size_t>(counts[i]));
    }
    return cuda_buffers_.start_down_wave_schedule(iteration, snapshot);
}

void Proxy::wait_down_wave_schedule(uint64_t iteration, uintptr_t stream, uint64_t timeout_ms) {
    cuda_buffers_.wait_down_wave_schedule(iteration, stream, timeout_ms);
}

void Proxy::configure_cpu_scatter(const RdmaProxyCpuScatterConfig& config) {
    if (!initialized_ || iteration_prepared_)
        throw std::runtime_error("CPU scatter requires initialized idle proxy");
    cuda_buffers_.configure_cpu_scatter(config);
}

void Proxy::configure_cpu_scatter_async(const RdmaProxyCpuScatterConfig& config,
                                        uintptr_t packed_weights, std::size_t slab_bytes) {
    // The enclosing staging-release range identifies the iteration before we can read the locked route.
    ScopedPreparedRange wait(config_.router_benchmark_staging_release_nvtx_enabled,
                             "router/scatter_route_lock_wait");
    auto lock = lock_forwarding_routes();
    wait.end();
    if (!initialized_ || !config_.router_dynamic_routing_enabled || iteration_prepared_ ||
        routing_failed_ || routing_iteration_ != completed_routing_iterations_.load())
        throw std::runtime_error("async CPU scatter requires a freshly installed idle dynamic route");
    cuda_buffers_.configure_cpu_scatter_async(config, packed_weights, slab_bytes, *routing_iteration_);
}

void Proxy::configure_cpu_route_weights(uintptr_t packed_weights, std::size_t routes) {
    if (!initialized_ || iteration_prepared_)
        throw std::runtime_error("CPU route weights require initialized idle proxy");
    cuda_buffers_.configure_cpu_route_weights(packed_weights, routes);
}

void Proxy::configure_cpu_scatter_deferred(std::size_t bytes) {
    if (!initialized_ || iteration_prepared_)
        throw std::runtime_error("deferred CPU scatter requires initialized idle proxy");
    cuda_buffers_.configure_cpu_scatter_deferred(bytes);
}

void Proxy::configure_cpu_scatter_threaded(std::size_t bytes) {
    if (!initialized_ || iteration_prepared_)
        throw std::runtime_error("threaded CPU scatter requires initialized idle proxy");
    cuda_buffers_.configure_cpu_scatter_threaded(bytes);
}

void Proxy::wait_cpu_scatter_ready(uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    if (!initialized_)
        throw std::runtime_error("CPU scatter wait requires initialized proxy");
    // The scheduler owns the synchronized prepared generation. Do not inspect
    // iteration_prepared_: the communication coordinator updates it concurrently.
    cuda_buffers_.wait_cpu_scatter_ready(iteration, cuda_stream, timeout_ms);
}

void Proxy::copy_original_router_assignments(int32_t* experts, float* weights, uint64_t capacity,
                                            uint64_t& count, uint64_t& num_tokens, uint64_t& top_k) const {
    if ((experts == nullptr) != (weights == nullptr) || (!experts && capacity))
        throw std::runtime_error("invalid original router assignment query");
    auto lock = lock_forwarding_routes();
    const auto& route = active_routing();
    const auto ids = route.original_experts_view();
    count = ids.size();
    num_tokens = config_.num_tokens;
    top_k = static_cast<uint64_t>(config_.router_top_k);
    if (!experts) return;
    if (capacity < ids.size()) throw std::runtime_error("original router assignment capacity too small");
    std::copy(ids.begin(), ids.end(), experts);
    route.copy_original_weights(weights);
}

std::vector<int32_t> Proxy::original_router_experts() const {
    auto lock = lock_forwarding_routes();
    const auto ids = active_routing().original_experts_view();
    return {ids.begin(), ids.end()};
}

std::vector<float> Proxy::original_router_weights() const {
    auto lock = lock_forwarding_routes();
    const auto& route = active_routing();
    std::vector<float> weights(route.original_experts_view().size());
    route.copy_original_weights(weights.data());
    return weights;
}

uintptr_t Proxy::configure_down_ready_trace(int groups) {
    if (!initialized_ || iteration_prepared_ || !config_.router_routing_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled ||
        !nvlink_forward_notification_thread_.joinable() || config_.num_iterations == 0) {
        throw std::runtime_error("down-ready trace requires an initialized finite-run notification receiver");
    }
    if (config_.nvlink_return_completion_notifications_enabled &&
        (groups <= 0 || static_cast<std::size_t>(groups) > config_.nvlink_forward_notification_queue_depth))
        throw std::runtime_error("return notification queue depth must hold all column groups of one iteration");
    const auto address = down_ready_trace_.configure(
        config_.cuda_device_id, groups, config_.completion_timeout_ms, config_.mock_mode, config_.collect_statistics());
    if (config_.nvlink_return_completion_notifications_enabled) {
        return_group_progress_.configure(config_.num_gpus_per_node, config_.local_gpu_index, groups,
            config_.nvlink_return_ready_gpu_publication_enabled, config_.cuda_device_id, config_.mock_mode);
        return_notification_groups_ = groups;
    }
    return address;
}

std::vector<std::pair<int32_t, double>> Proxy::read_down_ready_trace(uint64_t iteration) {
    return wait_return_epoch(forward_return_epoch(iteration));
}

std::vector<std::pair<int32_t, double>> Proxy::wait_return_epoch(uint64_t epoch) {
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    std::vector<std::pair<int32_t, double>> result;
    while (true) {
        check_forwarding_error();
        cuda_buffers_.check_down_metadata_error();
        if (down_ready_trace_.read(epoch, result) &&
            (!config_.nvlink_return_completion_notifications_enabled ||
             return_notifications_complete(epoch))) return result;
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("timed out waiting for down-ready trace");
        std::this_thread::yield();
    }
}

TokenMaskView Proxy::intra_node_raw_masks(int source_node) const {
    if (!initialized_ || !config_.router_routing_enabled ||
        !config_.router_local_input_staging_enabled ||
        source_node < 0 || source_node >= config_.num_nodes)
        throw std::runtime_error("invalid intra-node source-mask query");
    if (source_node == config_.node_rank)
        return active_routing().token_masks_view(source_node);
    for (const auto& peer : peers_)
        if (peer.peer_rank == source_node) return {peer.router_x4.data(), peer.router_x4.size()};
    throw std::runtime_error("intra-node source peer not found");
}

std::vector<uint8_t> Proxy::intra_node_source_masks(int source_node) const {
    auto lock = lock_forwarding_routes();
    const auto masks = intra_node_raw_masks(source_node);
    // x4 bit b denotes GPU (source_gpu - b) modulo local world size.
    // Export natural GPU bit positions, in the full staging/RDMA row order.
    std::vector<uint8_t> result(masks.size(), 0);
    for (std::size_t row = 0; row < masks.size(); ++row)
        for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
            const int bit = (config_.local_gpu_index - gpu + config_.num_gpus_per_node) %
                config_.num_gpus_per_node;
            if (masks[row] & (1U << bit)) result[row] |= 1U << gpu;
        }
    return result;
}

std::shared_lock<std::shared_mutex> Proxy::lock_installed_combine_route() const {
    auto routes_lock = lock_forwarding_routes();
    require_installed_combine_route();
    return routes_lock;
}

void Proxy::require_installed_combine_route() const {
    if (!initialized_ || !config_.router_dynamic_routing_enabled || iteration_prepared_ ||
        routing_failed_ || (payload_state_ != PayloadState::SavedRouteActive &&
                            routing_iteration_ != completed_routing_iterations_.load()))
        throw std::runtime_error("combine rows require a freshly installed, idle dynamic route");
}

void Proxy::configure_return_maps(const int32_t* nodes, uint64_t num_nodes, uint64_t capacity,
                                  uintptr_t device_slab, uint64_t words, bool include_inter) {
    std::unique_lock<std::shared_mutex> routes_lock(forwarding_routes_mutex_);
    if (!benchmark_compute_reserved_ || routing_iteration_ || routing_failed_) require_installed_combine_route();
    if (!nodes || !num_nodes || num_nodes > static_cast<uint64_t>(config_.num_nodes) ||
        capacity != config_.num_tokens || words > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("invalid async return map dimensions");
    std::vector<int32_t> ordered;
    for (uint64_t i = 0; i < num_nodes; ++i) {
        if (nodes[i] < 0 || nodes[i] >= config_.num_nodes ||
            std::find(ordered.begin(), ordered.end(), nodes[i]) != ordered.end())
            throw std::runtime_error("invalid or duplicate async return map node");
        ordered.push_back(nodes[i]);
    }
    cuda_buffers_.configure_return_maps(ordered.size(), include_inter, device_slab, words);
    return_map_nodes_ = std::move(ordered);
    return_map_inter_ = include_inter;
}

void Proxy::start_return_maps(uint64_t iteration, uint64_t* intra_counts,
                             uint64_t* outgoing_counts, uint64_t num_nodes) {
    auto routes_lock = lock_installed_combine_route();
    if (!intra_counts || !outgoing_counts || intra_counts == outgoing_counts || !num_nodes ||
        num_nodes != return_map_nodes_.size() || routing_iteration_ != iteration)
        throw std::runtime_error("return map job requires distinct count arrays and the installed route");
    ReturnMapRoute route;
    route.masks.reserve(num_nodes);
    if (return_map_inter_) route.tokens.reserve(num_nodes);
    for (std::size_t d = 0; d < num_nodes; ++d) {
        const auto masks = intra_node_raw_masks(return_map_nodes_[d]);
        const auto tokens = outgoing_token_index_view(return_map_nodes_[d]);
        if (masks.size() > config_.num_tokens || tokens.size() > config_.num_tokens)
            throw std::runtime_error("async return map domain exceeds token capacity");
        route.masks.push_back(masks);
        if (return_map_inter_) route.tokens.push_back(tokens);
        // Lengths are available before the worker fills a single map row. No
        // output pointer is retained; only the backing route is leased to the job.
        intra_counts[d] = masks.size();
        outgoing_counts[d] = tokens.size();
    }
    cuda_buffers_.start_return_maps(iteration, std::move(route));
}

void Proxy::wait_return_maps(uint64_t iteration, uintptr_t consumer_stream, uint64_t timeout_ms) {
    cuda_buffers_.wait_return_maps(iteration, consumer_stream, timeout_ms);
}

void Proxy::build_intra_node_combine_rows(
    const int32_t* source_nodes, uint64_t num_nodes, uint64_t capacity, int32_t* rows,
    uint64_t row_elements, uint64_t* domain_counts) const {
    auto routes_lock = lock_installed_combine_route();
    if (!source_nodes || !rows || !domain_counts || !num_nodes ||
        num_nodes > static_cast<uint64_t>(config_.num_nodes) || capacity != config_.num_tokens ||
        capacity > std::numeric_limits<int32_t>::max() / num_nodes)
        throw std::runtime_error("invalid combine row table dimensions or host arrays");
    const int peers = config_.num_gpus_per_node;
    if (row_elements != intra_return_map_words(num_nodes, capacity, peers))
        throw std::runtime_error("combine row table has incorrect element count");

    // Resolve every domain before modifying caller storage. The route lock
    // keeps both owned and borrowed domains stable while constructing rows.
    std::vector<TokenMaskView> domains;
    domains.reserve(num_nodes);
    for (uint64_t d = 0; d < num_nodes; ++d) {
        if (std::find(source_nodes, source_nodes + d, source_nodes[d]) != source_nodes + d)
            throw std::runtime_error("duplicate combine source node");
        const auto masks = intra_node_raw_masks(source_nodes[d]);
        if (masks.size() > capacity)
            throw std::runtime_error("combine source domain exceeds row capacity");
        domains.push_back(masks);
    }
    for (std::size_t d = 0; d < domains.size(); ++d) domain_counts[d] = domains[d].size();
    fill_intra_return_rows(domains, capacity, peers, config_.local_gpu_index, rows);
}

void Proxy::build_inter_node_combine_rows(
    const int32_t* destination_nodes, uint64_t num_nodes, uint64_t num_tokens,
    int32_t* rows, uint64_t row_elements) const {
    auto routes_lock = lock_installed_combine_route();
    if (!destination_nodes || !rows || !num_nodes ||
        num_nodes > static_cast<uint64_t>(config_.num_nodes) || num_tokens != config_.num_tokens ||
        num_tokens > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("invalid inter-node combine row table dimensions or host arrays");
    if (row_elements != inter_return_map_words(num_nodes, num_tokens))
        throw std::runtime_error("inter-node combine row table has incorrect element count");

    std::vector<TokenIndexView> domains;
    domains.reserve(num_nodes);
    for (uint64_t d = 0; d < num_nodes; ++d) {
        if (std::find(destination_nodes, destination_nodes + d, destination_nodes[d]) !=
            destination_nodes + d)
            throw std::runtime_error("duplicate inter-node combine destination node");
        const auto tokens = outgoing_token_index_view(destination_nodes[d]);
        if (tokens.size() > num_tokens)
            throw std::runtime_error("inter-node combine destination exceeds token capacity");
        domains.push_back(tokens);
    }
    fill_inter_return_rows(domains, num_tokens, rows);
}

int Proxy::return_ready_prefix(uint64_t iteration) const {
    if (!config_.nvlink_return_completion_notifications_enabled)
        throw std::runtime_error("return completion notifications are disabled");
    return return_group_progress_.prefix(forward_return_epoch(iteration));
}

std::pair<uintptr_t, uintptr_t> Proxy::return_ready_publication_addresses() const {
    return return_group_progress_.publication_addresses();
}

bool Proxy::return_notifications_complete(uint64_t iteration) const {
    if (return_group_progress_.prefix(iteration) != return_notification_groups_) return false;
    const auto expected = (iteration + 1) * static_cast<uint64_t>(return_notification_groups_);
    if (return_notifications_sent_.load(std::memory_order_acquire) < expected) return false;
    // The prefix is published during consumption, before the queue tail. Wait
    // for slot retirement too before permitting another full iteration.
    for (int peer = 0; peer < config_.num_gpus_per_node; ++peer) {
        auto* queue = nvlink_forward_notification_queue_for_source(
            nvlink_forward_notification_header_, peer, true);
        if (atomic_load_u64(&queue->tail) < expected) return false;
    }
    // Also retire our outgoing slots before reuse, even for a C++ embedder
    // without Python's subsequent all-rank barrier.
    for (const auto& destination : forwarding_notification_destinations_) {
        auto* queue = nvlink_forward_notification_queue_for_source(
            destination.header, config_.local_gpu_index, true);
        if (atomic_load_u64(&queue->tail) < expected) return false;
    }
    return return_group_progress_.publication_complete();
}

void Proxy::enable_score_returns() {
    if (!initialized_ || iteration_prepared_ || return_copies_configured_ || rdma_returns_ ||
        !config_.router_dynamic_routing_enabled || !config_.router_backward_combine_enabled ||
        (config_.router_top_k != 4 && config_.router_top_k != 8 && config_.router_top_k != 16))
        throw std::runtime_error("score returns require idle dynamic top-4/8/16 backward setup");
    score_row_bytes_ = config_.router_top_k * sizeof(float);
}

void Proxy::configure_return_copies(
    const RdmaProxyReturnCopy* copies, std::size_t count, const int64_t* rows,
    std::size_t row_count, std::size_t width, std::size_t tile,
    std::size_t group_tiles, std::size_t element_bytes, bool per_group, uintptr_t down_done) {
    if (!initialized_ || iteration_prepared_)
        throw std::runtime_error("return copies require initialized, idle proxy");
    std::function<void(uint64_t, int)> completed;
    std::function<bool(uint64_t, int)> start_ready;
    if (config_.nvlink_return_local_batch_sync_enabled) {
        if (!per_group || !config_.nvlink_return_completion_notifications_enabled ||
            !nvlink_forward_notification_header_ || return_notification_groups_ <= 0)
            throw std::runtime_error("return batch synchronization requires configured per-group return notifications");
        start_ready = [this](uint64_t iteration, int group) {
            return poll_local_nvlink_return_batch_start(iteration, group);
        };
    }
    if (config_.nvlink_return_completion_notifications_enabled) {
        if (!per_group || !copies || !return_notification_groups_)
            throw std::runtime_error("return notifications require configured trace and per-group returns");
        std::vector<bool> destinations(config_.num_gpus_per_node, false);
        for (std::size_t i = 0; i < count; ++i) {
            const auto peer = copies[i].peer;
            if (peer < 0 || peer >= config_.num_gpus_per_node || peer == config_.local_gpu_index)
                throw std::runtime_error("return notification destination must be another local GPU");
            destinations[peer] = true;
        }
        destinations[config_.local_gpu_index] = true;
        if (std::find(destinations.begin(), destinations.end(), false) != destinations.end())
            throw std::runtime_error("return notifications require descriptors for every local peer, including empty outputs");
        completed = [this](uint64_t iteration, int group) {
            enqueue_return_group_notification(iteration, group);
        };
    }
    down_ready_trace_.configure_returns(copies, count, rows, row_count, width,
                                       tile, group_tiles, element_bytes, per_group, down_done,
                                       config_.local_gpu_index,
                                       std::move(completed), std::move(start_ready), score_row_bytes_);
    if (config_.nvlink_return_local_batch_sync_enabled)
        configure_local_nvlink_return_batch_sync(
            return_notification_groups_, width, tile, group_tiles, element_bytes);
    return_copies_configured_ = true;
}

void Proxy::arm_return_copies(uint64_t iteration) {
    down_ready_trace_.arm_returns(forward_return_epoch(iteration));
}

void Proxy::finish_run() {
    if (!initialized_) throw std::runtime_error("proxy is not initialized");
    if (payload_state_ != PayloadState::Pending || !saved_routes_.empty() || early_forward_result_.valid() ||
        (prepared_forwarding_ && prepared_forwarding_->staging.epoch > forward_epoch(completed_routing_iterations_.load())))
        throw std::runtime_error("cannot finish run with an incomplete iteration");
    if (config_.num_iterations != 0) {
        report_rdma_bandwidth_summary();
    }
}

void Proxy::shutdown() {
    cancel_early_forward();
    if (early_forward_thread_.joinable()) early_forward_thread_.join();
    early_forward_result_ = {};
    cancel_local_nvlink_return_batch_sync();
    down_ready_trace_.cancel();
    std::exception_ptr shutdown_error;
    if (backward_transfer_) {
        // The transfer is still local, including when a broken vote already
        // marked the proxy failed. Only a committed pass can have polling CTAs.
        try {
            if (payload_state_ == PayloadState::BackwardPrepared)
                cuda_buffers_.finish_backward_gather(prepared_iteration_, true);
            else
                cuda_buffers_.discard_backward_gather(prepared_iteration_);
        } catch (...) {
            shutdown_error = std::current_exception();
        }
        backward_transfer_.reset();
        payload_state_ = PayloadState::Failed;
    }
    try {
        stop_forwarding_thread();
    } catch (...) {
        if (!shutdown_error) shutdown_error = std::current_exception();
    }
    // Forwarding producers have joined. Drain every writer of borrowed buffers,
    // including when a preceding join or CUDA/IPC cleanup reported an error.
    for (auto stop : {&CudaBuffers::stop_cpu_scatter_worker, &CudaBuffers::stop_down_wave_worker,
                      &CudaBuffers::stop_return_map_worker}) {
        try {
            (cuda_buffers_.*stop)();
        } catch (...) {
            if (!shutdown_error) shutdown_error = std::current_exception();
        }
    }
    if (shutdown_error) std::rethrow_exception(shutdown_error);
    if (benchmark_expert_lists_borrowed_) {
        cuda_buffers_.retire_borrowed_expert_metadata();
        benchmark_expert_lists_borrowed_ = false;
    }
    return_group_progress_.shutdown_publication();
    down_ready_trace_.drain_returns();
    for (auto& peer : peers_) {
        for (auto& worker : peer.workers) {
            if (worker) worker->stop();
        }
        // A cancelled iteration can have posted writes without a final marker.
        // Retire the QPs before deregistering the storage those writes reference.
        peer.workers.clear();
        peer.qps.clear();
        rdma_context_.deregister_memory(peer.local_send_mr);
        rdma_context_.deregister_memory(peer.local_recv_mr);
        if (rdma_context2_) {
            rdma_context2_->deregister_memory(peer.local_send_mr2);
            rdma_context2_->deregister_memory(peer.local_recv_mr2);
        }
    }
    release_rdma_returns();
    receive_epoch_.reset();
    peers_.clear();
    std::exception_ptr routing_error;
    if (iteration_routing_) {
        try { iteration_routing_->shutdown(); }
        catch (...) { routing_error = std::current_exception(); }
    }
    iteration_routing_.reset();
    {
        std::unique_lock<std::shared_mutex> lock(forwarding_routes_mutex_);
        iteration_source_.reset();
        routing_iteration_.reset();
        split_benchmark_receive_ = {};
    }
    local_publication_binding_ = {};
    benchmark_compute_reserved_ = false;
    completed_routing_iterations_ = 0;
    saved_routes_.clear();
    training_route_retired_ = false;
    transport_route_ = transport_epoch_ = 0;
    selected_backward_epoch_ = UINT64_MAX;
    metadata_reuse_iteration_.reset();
    dynamic_payload_active_.store(false);
    routing_failed_ = false;
    release_local_iteration_sync();
    payload_state_ = PayloadState::Pending;
    iteration_prepared_ = false;
    local_router_input_staged_ = false;
    // stop_forwarding_thread has joined the mailbox consumer before reset.
    local_router_input_early_ready_requested_.store(0, std::memory_order_relaxed);
    local_router_input_early_ready_completed_.store(0, std::memory_order_relaxed);
    local_router_input_early_ready_tokens_ = 0;
    rdma_qp_calibration_complete_ = false;
    calibration_barrier_sequence_ = 0;
    // Persistent sessions end at a voted boundary, usually well before
    // finish_run's configured count. Summarize only after transport cleanup.
    const bool summarize = initialized_ && config_.persistent_return_group_columns && rdma_bandwidth_summary_.empty();
    initialized_ = false;
    if (summarize) report_rdma_bandwidth_summary();
    // The Python worker prints its iteration results before shutting down.
    // Clear after reporting so the destructor's second shutdown is silent.
    for (const auto& report : metadata_exchange_reports_) {
        RDMA_PROXY_LOG_INFO(report);
    }
    metadata_exchange_reports_.clear();
    for (const auto& report : rdma_bandwidth_reports_) {
        RDMA_PROXY_LOG_INFO(report);
    }
    rdma_bandwidth_reports_.clear();
    if (!rdma_bandwidth_summary_.empty()) {
        if (config_.rdma_bandwidth_summary_dir.empty()) RDMA_PROXY_LOG_INFO(rdma_bandwidth_summary_);
        rdma_bandwidth_summary_.clear();
    }
    if (routing_error) std::rethrow_exception(routing_error);
    check_forwarding_error();
    cuda_buffers_.check_down_metadata_error();
}

PeerConnectionInfo Proxy::make_local_peer_info(const PeerState& peer) const {
    PeerConnectionInfo info;
    info.node_rank = config_.node_rank;
    info.gpu_index = config_.local_gpu_index;
    info.recv_buffer = peer.local_recv_mr;
    info.recv_buffer2 = peer.local_recv_mr2;
    info.qps.reserve(peer.qps.size());
    for (const auto& qp : peer.qps) {
        info.qps.push_back(qp->local_info());
    }
    return info;
}

void Proxy::setup_peer(PeerGpuBuffers& buffers) {
    PeerState peer;
    peer.peer_rank = buffers.peer_rank;
    peer.local_send_mr = rdma_context_.register_memory(
        buffers.send.ptr, buffers.send.bytes, "send_buffer_peer_" + std::to_string(buffers.peer_rank));
    // In pooled mode this is the peer's same-index source slice. Advertise
    // that slice's start and extent on each PD, just as for a separate receive.
    peer.local_recv_mr = rdma_context_.register_memory(
        buffers.recv.ptr, buffers.recv.bytes, "recv_buffer_peer_" + std::to_string(buffers.peer_rank));

    if (rdma_context2_) {
        peer.local_send_mr2 = rdma_context2_->register_memory(
            buffers.send.ptr, buffers.send.bytes, "send_buffer_device2");
        peer.local_recv_mr2 = rdma_context2_->register_memory(
            buffers.recv.ptr, buffers.recv.bytes, "recv_buffer_device2");
    }
    for (int q = 0; q < config_.num_qps_per_peer; ++q) {
        peer.qps.emplace_back(new RdmaQueuePair(qp_context(q), qp_config(q), buffers.peer_rank, q));
        RDMA_PROXY_LOG_INFO("QP device assignment peer=", buffers.peer_rank, " qp=", q,
                            " device=", qp_config(q).rdma_device_name);
    }

    const auto local_info = make_local_peer_info(peer);
    const auto& peer_addr = *std::find_if(config_.peers.begin(), config_.peers.end(), [&](const PeerAddress& p) {
        return p.node_rank == buffers.peer_rank;
    });
    const auto remote_info = connection_manager_.exchange_peer_info(peer_addr, local_info);
    if (remote_info.qps.size() != peer.qps.size()) {
        throw std::runtime_error("remote QP count does not match local QP count");
    }
    if (bool(remote_info.recv_buffer2.addr) != bool(rdma_context2_))
        throw std::runtime_error("peer RDMA device count mismatch");
    peer.remote_recv_mr2 = remote_info.recv_buffer2;
    peer.remote_recv_mr = remote_info.recv_buffer;
    peer.remote_gpu_index = remote_info.gpu_index;
    // Dynamic receive geometry is installed after this persistent connection
    // is made, before the corresponding generation's payload start barrier.
    if (config_.router_routing_enabled && !config_.router_dynamic_routing_enabled) {
        auto remote_router = exchange_router_receive_metadata(peer_addr);
        peer.receive_chunks = make_receive_chunks(remote_router.token_indices);
        peer.router_x4 = std::move(remote_router.token_masks);
    } else if (!config_.router_routing_enabled) {
        peer.receive_chunks = make_chunks();
    }

    for (std::size_t q = 0; q < peer.qps.size(); ++q) {
        peer.qps[q]->connect(remote_info.qps[q]);
        auto worker = std::make_unique<QPWorker>(
            *peer.qps[q],
            config_.completion_poll_batch_size,
            config_.max_in_flight_chunks_per_qp, config_.collect_statistics());
        worker->configure_expected_chunks(peer.receive_chunks.size());
        if (config_.nvlink_forward_out_of_order_chunks_enabled) {
            const auto peer_index = peers_.size();
            worker->set_receive_immediate_callback(
                [this, peer_index](std::size_t chunk_index) {
                    record_out_of_order_forwarding_arrival(peer_index, chunk_index);
                });
        }
        worker->post_initial_receives(config_.recv_queue_depth);
        worker->start();
        peer.workers.emplace_back(std::move(worker));
    }

    synchronize_peer_ready(peer_addr, peer);
    RDMA_PROXY_LOG_INFO("peer ", buffers.peer_rank, " initialized with ", peer.qps.size(), " RC QPs");
    peers_.push_back(std::move(peer));
}

uint64_t Proxy::calibration_remaining_ms() const {
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
        calibration_deadline_ - std::chrono::steady_clock::now()).count();
    if (remaining <= 0) throw std::runtime_error("RDMA QP calibration timed out");
    return std::min(config_.completion_timeout_ms, static_cast<uint64_t>(remaining));
}

bool Proxy::calibration_local_all(bool value, uint64_t signature) {
    if (config_.num_gpus_per_node == 1) return value;
    if (!local_iteration_sync_header_) throw std::runtime_error("missing calibration shared memory");
    auto* local = local_iteration_sync_slot(config_.local_gpu_index);
    atomic_store_u64(&local->calibration_value, value ? 1 : 0);
    atomic_store_u64(&local->calibration_signature, signature);
    const auto barrier = [&] {
        const auto marker = ++calibration_barrier_sequence_;
        atomic_store_u64(&local->calibration_marker, marker);
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(calibration_remaining_ms());
        for (;;) {
            bool ready = true;
            for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
                const auto* slot = local_iteration_sync_slot(gpu);
                ready = ready && atomic_load_u64(&slot->calibration_marker) >= marker;
            }
            if (ready) break;
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("timed out waiting for local RDMA QP calibration barrier");
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    };
    barrier();
    bool all = true;
    for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
        const auto* slot = local_iteration_sync_slot(gpu);
        if (atomic_load_u64(&slot->calibration_signature) != signature)
            throw std::runtime_error("RDMA QP calibration settings/phase differ between local GPUs");
        all = all && atomic_load_u64(&slot->calibration_value) != 0;
    }
    // No participant may overwrite its value until every participant read it.
    barrier();
    return all;
}

void Proxy::recreate_peer_qps(PeerState& peer) {
    // The caller has exchanged a drained decision with the remote endpoint.
    for (auto& worker : peer.workers) worker->stop();
    peer.workers.clear(); // Workers hold references into qps.
    peer.qps.clear();
    for (int q = 0; q < config_.num_qps_per_peer; ++q)
        peer.qps.emplace_back(new RdmaQueuePair(qp_context(q), qp_config(q), peer.peer_rank, q));
    const auto& address = config_.peers.front();
    const auto remote = connection_manager_.exchange_peer_info(address, make_local_peer_info(peer), calibration_remaining_ms());
    if (remote.qps.size() != peer.qps.size())
        throw std::runtime_error("calibration remote QP count mismatch");
    if (bool(remote.recv_buffer2.addr) != bool(rdma_context2_))
        throw std::runtime_error("calibration peer RDMA device count mismatch");
    peer.remote_recv_mr2 = remote.recv_buffer2;
    peer.remote_recv_mr = remote.recv_buffer;
    for (std::size_t q = 0; q < peer.qps.size(); ++q) {
        peer.qps[q]->connect(remote.qps[q]);
        auto worker = std::make_unique<QPWorker>(*peer.qps[q], config_.completion_poll_batch_size,
                                               config_.max_in_flight_chunks_per_qp, config_.collect_statistics());
        worker->configure_expected_chunks(peer.receive_chunks.size());
        worker->post_initial_receives(config_.recv_queue_depth);
        worker->start();
        peer.workers.push_back(std::move(worker));
    }
    const std::string ready = "qp_calibration_recreated_ready";
    if (connection_manager_.exchange_control_message(address, ready, calibration_remaining_ms()) != ready)
        throw std::runtime_error("calibration recreated QP readiness mismatch");
}

void Proxy::calibrate_rdma_qps() {
    if (peers_.size() != 1 || config_.nvlink_forwarding_enabled)
        throw std::runtime_error("QP calibration requires a two-node RDMA-only run");
    calibration_deadline_ = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.rdma_qp_calibration_timeout_ms);
    auto& peer = peers_.front();
    const auto& address = config_.peers.front();
    const auto& buffers = cuda_buffers_.peer_buffers().front();
    const auto chunks = make_chunks(peer.peer_rank);
    std::size_t bytes = 0;
    for (const auto& chunk : chunks) bytes += chunk.length_bytes;

    std::ostringstream settings;
    settings << std::setprecision(17) << "qp_calibration_v3 "
             << config_.min_bandwidth_gbps_needed << ' '
             << config_.rdma_qp_calibration_warmup_iterations << ' '
             << config_.rdma_qp_calibration_sample_iterations << ' '
             << config_.rdma_qp_calibration_max_attempts << ' '
             << config_.rdma_qp_calibration_timeout_ms << ' '
             << config_.num_qps_per_peer << ' ' << config_.num_gpus_per_node;
    const auto exchange = [&](const std::string& message) {
        return connection_manager_.exchange_control_message(address, message, calibration_remaining_ms());
    };
    if (exchange(settings.str()) != settings.str())
        throw std::runtime_error("RDMA QP calibration settings differ between endpoints");
    const auto signature = fnv1a64(settings.str());
    calibration_local_all(true, signature);
    if (bytes == 0 || peer.receive_chunks.empty())
        throw std::runtime_error("RDMA QP calibration requires nonempty traffic in both directions");

    int generations = 1;
    bool qp_set_retained = false;
    uint64_t round = 0;
    std::ostringstream history;
    history << std::fixed << std::setprecision(3);
    for (;;) {
        ++round;
        std::vector<double> samples;
        const int sample_count = config_.rdma_qp_calibration_warmup_iterations +
                                 config_.rdma_qp_calibration_sample_iterations;
        for (int sample = 0; sample < sample_count; ++sample) {
            fill_iteration_send_buffers(0);
            const auto baselines = capture_baselines(peer, peer.receive_chunks);
            const std::string phase = "qp_calibration_sample " + std::to_string(round) + " " +
                                      std::to_string(sample);
            calibration_local_all(true, signature);
            if (exchange(phase) != phase) throw std::runtime_error("calibration sample phase mismatch");
            calibration_local_all(true, signature);
            const auto start = std::chrono::steady_clock::now();
            const auto distributor = enqueue_chunks(peer, buffers, chunks);
            wait_for_iteration(peer, baselines, distributor);
            const auto end = std::chrono::steady_clock::now();
            calibration_remaining_ms();
            if (verify_immediates(peer, peer.receive_chunks, baselines, distributor->assignment(), 0) != 0 ||
                validate_received_data(0) != 0)
                throw std::runtime_error("RDMA QP calibration sample validation failed");
            const double seconds = std::chrono::duration<double>(end - start).count();
            const double gbps = static_cast<double>(bytes) * 8.0 / seconds / 1e9;
            if (sample >= config_.rdma_qp_calibration_warmup_iterations) samples.push_back(gbps);
            // Both endpoints finish consuming the receive buffer before reuse.
            if (exchange(phase + " done") != phase + " done")
                throw std::runtime_error("calibration sample completion phase mismatch");
        }
        std::sort(samples.begin(), samples.end());
        const auto middle = samples.size() / 2;
        const double median = samples.size() % 2 ? samples[middle] :
            (samples[middle - 1] + samples[middle]) / 2.0;
        // Exchange both directions, not a sum of bidirectional bandwidth.
        std::ostringstream result;
        result << std::setprecision(17) << "qp_calibration_result " << round << ' ' << median;
        std::istringstream remote(exchange(result.str()));
        std::string tag;
        uint64_t remote_round = 0;
        double remote_median = 0;
        if (!(remote >> tag >> remote_round >> remote_median) || tag != "qp_calibration_result" ||
            remote_round != round || !std::isfinite(remote_median) || remote_median < 0)
            throw std::runtime_error("invalid calibration result from peer");
        const bool pass = median >= config_.min_bandwidth_gbps_needed &&
                          remote_median >= config_.min_bandwidth_gbps_needed;
        // Once both endpoints have passed, keep this QP set for the rest of
        // calibration, even if a later sample dips below the threshold.
        qp_set_retained = qp_set_retained || pass;
        // Keep every round, including rounds that reused a passing QP set.
        // Appending this to the exception makes it visible through the C ABI
        // and Python RuntimeError even when informational logging is disabled.
        history << "  round=" << round << " generation=" << generations
                << " local_min_gbps=" << samples.front()
                << " local_max_gbps=" << samples.back()
                << " local_median_gbps=" << median
                << " remote_median_gbps=" << remote_median
                << " pair_min_median_gbps=" << std::min(median, remote_median)
                << " pair_pass=" << pass << " qp_set_retained=" << qp_set_retained << '\n';
        RDMA_PROXY_LOG_INFO("qp_calibration round=", round, " generation=", generations,
                            " local_rank=", config_.node_rank, " local_gpu=", config_.local_gpu_index,
                            " payload_bytes=", bytes, " local_min_gbps=", samples.front(),
                            " local_max_gbps=", samples.back(),
                            " local_median_gbps=", median, " remote_median_gbps=", remote_median,
                            " threshold_gbps=", config_.min_bandwidth_gbps_needed,
                            " pair_pass=", pass, " qp_set_retained=", qp_set_retained);
        const bool all_retained = calibration_local_all(qp_set_retained, signature);
        if (all_retained) {
            const std::string accepted = "qp_calibration_accepted " + std::to_string(round);
            if (exchange(accepted) != accepted) throw std::runtime_error("calibration acceptance mismatch");
            calibration_local_all(true, signature);
            rdma_qp_calibration_complete_ = true;
            RDMA_PROXY_LOG_INFO("qp_calibration complete local_gpu=", config_.local_gpu_index,
                                " generations=", generations, " rounds=", round);
            return;
        }
        // All ranks fail together when any pair exhausts its QP generations.
        if (!calibration_local_all(qp_set_retained || generations < config_.rdma_qp_calibration_max_attempts, signature)) {
            std::ostringstream error;
            error << "RDMA QP calibration exhausted max attempts; real iterations were not started";
            if (!pass) {
                error << "\nqp_calibration_history local_rank=" << config_.node_rank
                      << " local_gpu=" << config_.local_gpu_index
                      << " remote_rank=" << peer.peer_rank
                      << " remote_gpu=" << peer.remote_gpu_index
                      << " threshold_gbps=" << config_.min_bandwidth_gbps_needed
                      << " payload_bytes=" << bytes << '\n'
                      << history.str();
            } else {
                error << "\nThis GPU pair passed the current round; another pair exhausted its attempts.";
            }
            throw std::runtime_error(error.str());
        }
        if (!qp_set_retained) {
            const std::string retry = "qp_calibration_recreate " + std::to_string(round);
            if (exchange(retry) != retry) throw std::runtime_error("calibration retry mismatch");
            recreate_peer_qps(peer);
            ++generations;
        }
    }
}

RouterX3Metadata Proxy::exchange_router_receive_metadata(
    const PeerAddress& peer_addr) {
    const auto exchange_start = statistics_time();
    RouterX3Metadata local;
    local.source_node_rank = config_.node_rank;
    local.destination_node_rank = peer_addr.node_rank;
    local.local_gpu_index = config_.local_gpu_index;
    local.num_nodes = config_.num_nodes;
    local.num_gpus_per_node = config_.num_gpus_per_node;
    local.num_experts = config_.router_num_experts;
    local.top_k = config_.router_top_k;
    local.num_tokens = config_.num_tokens;
    local.token_dimension = config_.token_dimension;
    local.element_bytes = dtype_size(config_.dtype);
    local.tokens_per_chunk = config_.tokens_per_chunk;
    local.token_indices = router_routing_.token_indices_for_node(peer_addr.node_rank);
    local.token_masks = router_routing_.token_masks_for_node(peer_addr.node_rank);

    const auto remote_payload = connection_manager_.exchange_control_message(
        peer_addr,
        serialize_router_x3_metadata(local),
        config_.completion_timeout_ms);
    const auto remote = deserialize_router_x3_metadata(remote_payload, config_.num_tokens);
    const int expected_source = config_.mock_mode ? config_.node_rank : peer_addr.node_rank;
    const int expected_destination = config_.mock_mode ? peer_addr.node_rank : config_.node_rank;
    if (remote.source_node_rank != expected_source ||
        remote.destination_node_rank != expected_destination ||
        remote.local_gpu_index != config_.local_gpu_index) {
        throw std::runtime_error("router x3/x4 TCP metadata rank/GPU mismatch");
    }
    if (remote.num_nodes != config_.num_nodes ||
        remote.num_gpus_per_node != config_.num_gpus_per_node ||
        remote.num_experts != config_.router_num_experts ||
        remote.top_k != config_.router_top_k ||
        remote.num_tokens != config_.num_tokens ||
        remote.token_dimension != config_.token_dimension ||
        remote.element_bytes != dtype_size(config_.dtype) ||
        remote.tokens_per_chunk != config_.tokens_per_chunk) {
        throw std::runtime_error("router x3/x4 TCP metadata tensor/chunk configuration mismatch");
    }
    if (!config_.mock_mode && config_.collect_statistics()) {
        const double exchange_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - exchange_start).count();
        std::ostringstream report;
        report << "router metadata exchange: node=" << config_.node_rank
               << " gpu=" << config_.local_gpu_index
               << " phase=x3_x4 peer_node=" << peer_addr.node_rank
               << " elapsed_ms=" << std::fixed << std::setprecision(4) << exchange_ms;
        append_statistic(metadata_exchange_reports_, report.str());
    }
    RDMA_PROXY_LOG_INFO(
        "received router x3/x4 metadata peer=", peer_addr.node_rank,
        " routed_tokens=", remote.token_indices.size(),
        " chunks=", (remote.token_indices.size() + config_.tokens_per_chunk - 1) /
            config_.tokens_per_chunk);
    return remote;
}

void Proxy::exchange_router_expert_metadata_all_to_all() {
    if (!config_.router_routing_enabled || !config_.nvlink_forwarding_enabled) return;
    const auto exchange_start = statistics_time();

    const auto maximum_index_count = config_.num_tokens *
        static_cast<std::size_t>(config_.router_top_k);
    const auto install = [&](RouterExpertMetadata metadata) {
        if (metadata.destination_node_rank != config_.node_rank ||
            metadata.destination_gpu_index != config_.local_gpu_index ||
            metadata.num_nodes != config_.num_nodes ||
            metadata.num_gpus_per_node != config_.num_gpus_per_node ||
            metadata.num_experts != config_.router_num_experts ||
            metadata.experts_per_gpu != router_routing_.experts_per_gpu() ||
            metadata.num_tokens != config_.num_tokens ||
            metadata.weighted_contributions != config_.router_weighted_contributions_enabled ||
            metadata.top_k != config_.router_top_k) {
            throw std::runtime_error(
                "received router expert metadata does not match local topology");
        }
        cuda_buffers_.install_expert_metadata(std::move(metadata));
    };

    if (config_.mock_mode) {
        // A one-process mock run has no remote proxies. Recreate their
        // deterministic router state so every source-specific buffer still
        // receives semantically valid expert metadata.
        for (int source_node = 0; source_node < config_.num_nodes; ++source_node) {
            for (int source_gpu = 0; source_gpu < config_.num_gpus_per_node; ++source_gpu) {
                if (source_node == config_.node_rank &&
                    source_gpu == config_.local_gpu_index) {
                    install(router_routing_.expert_metadata_for_gpu(
                        config_.node_rank, config_.local_gpu_index));
                    continue;
                }
                auto source_config = config_;
                source_config.node_rank = source_node;
                source_config.local_gpu_index = source_gpu;
                RouterRouting source_routing(std::move(source_config));
                source_routing.initialize();
                install(source_routing.expert_metadata_for_gpu(
                    config_.node_rank, config_.local_gpu_index));
            }
        }
        return;
    }

    const uint16_t local_metadata_port = static_cast<uint16_t>(
        static_cast<unsigned>(config_.router_metadata_port_base) +
        static_cast<unsigned>(config_.local_gpu_index));
    install(router_routing_.expert_metadata_for_gpu(
        config_.node_rank, config_.local_gpu_index));

    struct OutgoingExpertMetadata {
        PeerAddress endpoint;
        std::string payload;
    };
    std::vector<OutgoingExpertMetadata> outgoing;
    const auto total_gpus = static_cast<std::size_t>(
        config_.num_nodes * config_.num_gpus_per_node);
    outgoing.reserve(total_gpus - 1);
    for (int peer_node = 0; peer_node < config_.num_nodes; ++peer_node) {
        std::string peer_host = "::1";
        if (peer_node != config_.node_rank) {
            const auto node_peer = std::find_if(
                config_.peers.begin(), config_.peers.end(),
                [&](const PeerAddress& candidate) {
                    return candidate.node_rank == peer_node;
                });
            if (node_peer == config_.peers.end()) {
                throw std::runtime_error(
                    "missing node host for router expert metadata exchange");
            }
            peer_host = node_peer->host;
        }
        for (int peer_gpu = 0; peer_gpu < config_.num_gpus_per_node; ++peer_gpu) {
            if (peer_node == config_.node_rank &&
                peer_gpu == config_.local_gpu_index) {
                continue;
            }

            OutgoingExpertMetadata message;
            message.endpoint.node_rank = peer_node;
            message.endpoint.host = peer_host;
            message.endpoint.port = static_cast<uint16_t>(
                static_cast<unsigned>(config_.router_metadata_port_base) +
                static_cast<unsigned>(peer_gpu));
            message.payload = serialize_router_expert_metadata(
                router_routing_.expert_metadata_for_gpu(peer_node, peer_gpu));
            outgoing.push_back(std::move(message));
        }
    }

    if (maximum_index_count >
        (std::numeric_limits<std::size_t>::max() - 4096 -
         static_cast<std::size_t>(router_routing_.experts_per_gpu() + 1) * 16) / 32) {
        throw std::runtime_error("router expert metadata payload bound overflows size_t");
    }
    const auto maximum_payload_bytes = std::size_t{4096} +
        maximum_index_count * 32 +
        static_cast<std::size_t>(router_routing_.experts_per_gpu() + 1) * 16;
    std::vector<std::string> received_payloads;
    std::exception_ptr receive_error;
    std::thread receiver([&] {
        try {
            received_payloads = connection_manager_.receive_global_control_messages(
                local_metadata_port,
                total_gpus - 1,
                maximum_payload_bytes,
                config_.completion_timeout_ms);
        } catch (...) {
            receive_error = std::current_exception();
        }
    });

    std::exception_ptr send_error;
    for (const auto& message : outgoing) {
        try {
            connection_manager_.send_global_control_message(
                message.endpoint, message.payload, config_.completion_timeout_ms);
        } catch (...) {
            if (!send_error) send_error = std::current_exception();
        }
    }
    receiver.join();
    if (send_error) std::rethrow_exception(send_error);
    if (receive_error) std::rethrow_exception(receive_error);

    for (const auto& remote_payload : received_payloads) {
        auto remote = deserialize_router_expert_metadata(
            remote_payload, config_.num_tokens, maximum_index_count);
        if (remote.source_node_rank < 0 ||
            remote.source_node_rank >= config_.num_nodes ||
            remote.source_gpu_index < 0 ||
            remote.source_gpu_index >= config_.num_gpus_per_node ||
            remote.destination_node_rank != config_.node_rank ||
            remote.destination_gpu_index != config_.local_gpu_index ||
            (remote.source_node_rank == config_.node_rank &&
             remote.source_gpu_index == config_.local_gpu_index)) {
            throw std::runtime_error(
                "router expert metadata source/destination identity mismatch");
        }
        RDMA_PROXY_LOG_INFO(
            "received router expert metadata source_node=", remote.source_node_rank,
            " source_gpu=", remote.source_gpu_index,
            " destination_node=", config_.node_rank,
            " destination_gpu=", config_.local_gpu_index,
            " experts=", remote.experts_per_gpu,
            " indices=", remote.expert_token_indices.size());
        install(std::move(remote));
    }
    if (!config_.collect_statistics()) return;
    const double exchange_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - exchange_start).count();
    std::ostringstream report;
    report << "router metadata exchange: node=" << config_.node_rank
           << " gpu=" << config_.local_gpu_index
           << " phase=expert_all_to_all peers=" << total_gpus - 1
           << " elapsed_ms=" << std::fixed << std::setprecision(4) << exchange_ms;
    append_statistic(metadata_exchange_reports_, report.str());
}

void Proxy::synchronize_peer_ready(const PeerAddress& peer_addr, PeerState& peer) const {
    const auto ready = [](int rank, int gpu, int peer_rank, int remote_gpu) {
        return "peer_ready rank=" + std::to_string(rank) + " gpu=" + std::to_string(gpu) +
               " peer_rank=" + std::to_string(peer_rank) + " remote_gpu=" + std::to_string(remote_gpu);
    };
    auto local = ready(config_.node_rank, config_.local_gpu_index, peer.peer_rank, peer.remote_gpu_index);
    const auto expected = ready(peer.peer_rank, peer.remote_gpu_index, config_.node_rank, config_.local_gpu_index);
    constexpr char capability[] = "iteration_control_v1";

    RDMA_PROXY_LOG_INFO("local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " waiting for peer ready remote_rank=", peer.peer_rank,
                        " remote_gpu=", peer.remote_gpu_index);
    // Keep the peer_ready socket only if both endpoints advertise reuse. Older
    // peers ignore trailing fields and close their end after this same exchange.
    std::unique_ptr<IterationControlChannel> channel;
    if (config_.num_nodes == 2 && !config_.mock_mode && !config_.rdma_qp_calibration_enabled) {
        channel = connection_manager_.open_iteration_control(peer_addr, config_.completion_timeout_ms);
        local += std::string(" ") + capability;
    }
    constexpr char backward_mode[] = "backward_dispatch_v1";
    constexpr char backward_combine[] = "backward_combine_v1";
    if (config_.router_backward_dispatch_enabled)
        local += std::string(" ") + (config_.router_backward_combine_enabled ? backward_combine : backward_mode);
    constexpr char delayed_mode[] = "delayed_backward_v1";
    if (config_.router_delayed_backward_enabled) local += std::string(" ") + delayed_mode;
    const auto remote = channel ? channel->exchange(local, config_.completion_timeout_ms) :
        connection_manager_.exchange_control_message(peer_addr, local, config_.completion_timeout_ms);
    const bool mock_echo = config_.mock_mode && remote == local;
    if (!mock_echo && (remote.compare(0, expected.size(), expected) != 0 ||
        (remote.size() > expected.size() && remote[expected.size()] != ' '))) {
        throw std::runtime_error("peer ready synchronization mismatch: " + remote);
    }
    if (!mock_echo) {
        bool remote_backward = false, remote_combine = false, remote_delayed = false, persistent = false;
        std::istringstream features(remote.substr(expected.size()));
        for (std::string feature; features >> feature;) {
            if (feature == backward_mode) remote_backward = true;
            if (feature == backward_combine) remote_combine = remote_backward = true;
            if (feature == delayed_mode) remote_delayed = true;
            if (feature == capability) persistent = true;
        }
        if (remote_backward != config_.router_backward_dispatch_enabled)
            throw std::runtime_error("backward dispatch mode differs across RDMA peers");
        if (remote_delayed != config_.router_delayed_backward_enabled)
            throw std::runtime_error("delayed backward mode differs across RDMA peers");
        if (remote_combine != config_.router_backward_combine_enabled)
            throw std::runtime_error("backward combine mode differs across RDMA peers");
        if (persistent) peer.iteration_control = std::move(channel);
    }
    RDMA_PROXY_LOG_INFO("local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " peer ready remote_rank=", peer.peer_rank,
                        " remote_gpu=", peer.remote_gpu_index,
                        " iteration_control=", peer.iteration_control ? "persistent_tcp" :
                                               config_.mock_mode ? "mock" : "per_exchange_tcp");
}

std::string Proxy::local_iteration_sync_shm_name() const {
    const auto run_id = config_.local_iteration_sync_run_id.empty() ?
        default_local_iteration_sync_run_id(config_) : config_.local_iteration_sync_run_id;
    std::ostringstream material;
    material << run_id
             << "|node=" << config_.node_rank
             << "|num_nodes=" << config_.num_nodes
             << "|gpus=" << config_.num_gpus_per_node;
    std::ostringstream out;
    out << "/rdma_lis_" << std::hex << fnv1a64(material.str());
    return out.str();
}

Proxy::LocalIterationSyncSlot* Proxy::local_iteration_sync_slot(int gpu_index) const {
    if (!local_iteration_sync_header_) return nullptr;
    if (gpu_index < 0 || gpu_index >= config_.num_gpus_per_node) {
        throw std::runtime_error("local iteration sync GPU index out of range");
    }
    auto* base = reinterpret_cast<char*>(local_iteration_sync_header_);
    return reinterpret_cast<LocalIterationSyncSlot*>(
        base + sizeof(LocalIterationSyncHeader) +
        static_cast<std::size_t>(gpu_index) * local_iteration_sync_header_->slot_bytes);
}

void Proxy::initialize_local_iteration_sync() {
    const bool sync_required =
        needs_local_payload_start_barrier() || config_.nvlink_forward_local_batch_sync_enabled ||
        config_.rdma_qp_calibration_enabled;
    if (!sync_required || config_.num_gpus_per_node <= 1) return;
    if (local_iteration_sync_header_) return;

#if defined(__unix__) || defined(__APPLE__)
    local_iteration_sync_name_ = local_iteration_sync_shm_name();
    const bool padding = nvlink_forward_padding_enabled(config_);
    const bool remaining = config_.nvlink_forward_prepared_remaining_batch_padding_enabled;
    const auto version = remaining ? kLocalIterationSyncRemainingPaddingVersion :
                         padding ? kLocalIterationSyncPaddingVersion : kLocalIterationSyncVersion;
    // Versions 7 and 8 leave this header field zero.
    const uint32_t pad_first_two = remaining && config_.nvlink_forward_prepared_first_two_batch_padding_enabled;
    const auto slot_bytes = sizeof(LocalIterationSyncSlot) + (padding ? sizeof(LocalForwardPaddingSlot) : 0);
    const auto legacy_bytes = sizeof(LocalIterationSyncHeader) +
        static_cast<std::size_t>(config_.num_gpus_per_node) * slot_bytes;
    const bool call_agreement = config_.router_call_agreement_enabled || config_.router_delayed_backward_enabled;
    const auto vote_bytes = config_.num_gpus_per_node * sizeof(TrainingVoteSlot);
    local_iteration_sync_size_ = legacy_bytes + (call_agreement ? vote_bytes : 0);

    bool created = false;
    int fd = shm_open(local_iteration_sync_name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) {
        created = true;
        if (ftruncate(fd, static_cast<off_t>(local_iteration_sync_size_)) != 0) {
            const auto error = errno;
            shm_unlink(local_iteration_sync_name_.c_str());
            close(fd);
            throw std::runtime_error("failed to size local iteration shared memory " +
                                     local_iteration_sync_name_ + ": errno=" + std::to_string(error));
        }
    } else if (errno == EEXIST) {
        fd = shm_open(local_iteration_sync_name_.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            throw std::runtime_error("failed to open local iteration shared memory " +
                                     local_iteration_sync_name_ + ": errno=" + std::to_string(errno));
        }
    } else {
        throw std::runtime_error("failed to create local iteration shared memory " +
                                 local_iteration_sync_name_ + ": errno=" + std::to_string(errno));
    }

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    while (!created) {
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            const auto error = errno;
            close(fd);
            throw std::runtime_error("failed to stat local iteration shared memory " +
                                     local_iteration_sync_name_ + ": errno=" + std::to_string(error));
        }
        if (st.st_size >= static_cast<off_t>(legacy_bytes)) {
            // An older creator only allocated the original prefix. Such a node
            // declines the optional vote during the collective capability check.
            if (st.st_size < static_cast<off_t>(local_iteration_sync_size_))
                local_iteration_sync_size_ = legacy_bytes;
            break;
        }
        if (st.st_size != 0) {
            close(fd);
            throw std::runtime_error("local iteration shared memory size mismatch; check the GPU count, "
                                     "forwarding padding setting and run ID across local ranks");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            close(fd);
            throw std::runtime_error("timed out waiting for local iteration shared memory sizing: " +
                                     local_iteration_sync_name_);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    void* mapping = mmap(
        nullptr,
        local_iteration_sync_size_,
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        fd,
        0);
    if (mapping == MAP_FAILED) {
        const auto error = errno;
        if (created) shm_unlink(local_iteration_sync_name_.c_str());
        close(fd);
        throw std::runtime_error("failed to map local iteration shared memory " +
                                 local_iteration_sync_name_ + ": errno=" + std::to_string(error));
    }

    auto* header = reinterpret_cast<LocalIterationSyncHeader*>(mapping);
    if (created) {
        std::memset(mapping, 0, local_iteration_sync_size_);
        header->magic = kLocalIterationSyncMagic;
        header->version = version;
        header->node_rank = config_.node_rank;
        header->num_gpus_per_node = static_cast<uint32_t>(config_.num_gpus_per_node);
        header->header_bytes = static_cast<uint32_t>(sizeof(LocalIterationSyncHeader));
        header->slot_bytes = static_cast<uint32_t>(slot_bytes);
        header->pad_first_two = pad_first_two;
        header->training_vote_version = call_agreement ? 1 : 0;
        atomic_store_u32(&header->initialized, 1);
    } else {
        while (atomic_load_u32(&header->initialized) != 1) {
            if (std::chrono::steady_clock::now() >= deadline) {
                munmap(mapping, local_iteration_sync_size_);
                close(fd);
                throw std::runtime_error("timed out waiting for local iteration shared memory initialization: " +
                                         local_iteration_sync_name_);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (header->magic != kLocalIterationSyncMagic ||
            header->version != version ||
            header->node_rank != config_.node_rank ||
            header->num_gpus_per_node != static_cast<uint32_t>(config_.num_gpus_per_node) ||
            header->header_bytes != sizeof(LocalIterationSyncHeader) ||
            header->slot_bytes != slot_bytes || header->pad_first_two != pad_first_two) {
            munmap(mapping, local_iteration_sync_size_);
            close(fd);
            throw std::runtime_error("local iteration shared memory metadata mismatch for " +
                                     local_iteration_sync_name_ +
                                     "; check the forwarding padding settings and local_iteration_sync_run_id");
        }
    }

    local_iteration_sync_fd_ = fd;
    local_iteration_sync_header_ = header;
    if (call_agreement && header->training_vote_version == 1 &&
        local_iteration_sync_size_ == legacy_bytes + vote_bytes) {
        training_vote_slots_ = reinterpret_cast<TrainingVoteSlot*>(static_cast<char*>(mapping) + legacy_bytes);
        // A previous process may have exited without unlinking this run ID.
        // All ranks negotiate capability after initializing their own records.
        for (auto& round : training_vote_slots_[config_.local_gpu_index].rounds)
            atomic_store_u64(&round.sequence, 0);
        if (config_.local_gpu_index == 0) atomic_store_u32(&header->training_vote_aborted, 0);
    }

    auto* slot = local_iteration_sync_slot(config_.local_gpu_index);
    atomic_store_i32(&slot->gpu_index, config_.local_gpu_index);
    atomic_store_u64(&slot->iteration_start, 0);
    atomic_store_u64(&slot->iteration_done, 0);
    atomic_store_u64(&slot->calibration_marker, 0);
    atomic_store_u64(&slot->calibration_value, 0);
    atomic_store_u64(&slot->calibration_signature, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_iteration, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_phase, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_round, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_chunks, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_selected_iteration, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_selected_phase, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_selected_round, 0);
    atomic_store_u64(&slot->nvlink_forward_batch_selected_chunks, 0);
    atomic_store_u64(&slot->nvlink_local_staging_completed_iteration, 0);
    atomic_store_u64(&slot->nvlink_remote_forward_completed_iteration, 0);
    for (auto& arrival : slot->prepared_arrivals) {
        atomic_store_u64(&arrival.round, 0);
        atomic_store_u64(&arrival.iteration, 0);
    }
    if (padding) {
        auto* sizes = reinterpret_cast<LocalForwardPaddingSlot*>(slot + 1);
        for (auto& phase : sizes->rounds)
            for (auto& round : phase) atomic_store_u64(&round.epoch, 0);
    }
    atomic_store_i32(&slot->pid, current_process_id());

    RDMA_PROXY_LOG_DEBUG("mapped local iteration shared memory local_rank=", config_.node_rank,
                         " local_gpu=", config_.local_gpu_index,
                         " name=", local_iteration_sync_name_,
                         " bytes=", local_iteration_sync_size_,
                         " created=", created ? "true" : "false");
#else
    throw std::runtime_error("local iteration shared-memory synchronization requires POSIX shared memory");
#endif
}

void Proxy::release_local_iteration_sync() {
    training_vote_slots_ = nullptr;
    training_vote_round_ = 0;
#if defined(__unix__) || defined(__APPLE__)
    if (local_iteration_sync_header_) {
        shm_unlink(local_iteration_sync_name_.c_str());
        munmap(local_iteration_sync_header_, local_iteration_sync_size_);
        local_iteration_sync_header_ = nullptr;
    }
    if (local_iteration_sync_fd_ >= 0) {
        close(local_iteration_sync_fd_);
        local_iteration_sync_fd_ = -1;
    }
    local_iteration_sync_size_ = 0;
    local_iteration_sync_name_.clear();
#else
    local_iteration_sync_header_ = nullptr;
    local_iteration_sync_size_ = 0;
    local_iteration_sync_fd_ = -1;
    local_iteration_sync_name_.clear();
#endif
}

std::string Proxy::nvlink_forward_notification_shm_name(int gpu_index) const {
    const auto run_id = config_.local_iteration_sync_run_id.empty() ?
        default_local_iteration_sync_run_id(config_) : config_.local_iteration_sync_run_id;
    std::ostringstream material;
    material << run_id
             << "|node=" << config_.node_rank
             << "|num_nodes=" << config_.num_nodes
             << "|gpus=" << config_.num_gpus_per_node
             << "|nvlink_notifications_gpu=" << gpu_index;
    std::ostringstream out;
    out << "/rdma_nfn_" << std::hex << fnv1a64(material.str());
    return out.str();
}

Proxy::NvlinkForwardNotificationQueue* Proxy::nvlink_forward_notification_queue_for_source(
    NvlinkForwardNotificationHeader* header,
    int source_gpu, bool returning) const {
    if (!header) throw std::runtime_error("NVLink notification shared memory is not mapped");
    if (source_gpu < 0 || source_gpu >= static_cast<int>(header->num_gpus_per_node)) {
        throw std::runtime_error("NVLink notification source GPU out of range");
    }
    const auto queue_index = nvlink_notification_queue_index_for_source(header->gpu_index, source_gpu) +
        (returning ? header->num_gpus_per_node : 0);
    if (queue_index >= header->queue_count) {
        throw std::runtime_error("NVLink notification queue index out of range");
    }
    auto* base = reinterpret_cast<char*>(header);
    auto* queues = reinterpret_cast<NvlinkForwardNotificationQueue*>(base + header->header_bytes);
    auto* queue = reinterpret_cast<NvlinkForwardNotificationQueue*>(
        reinterpret_cast<char*>(queues) + queue_index * header->queue_bytes);
    if (queue->source_gpu != source_gpu) {
        throw std::runtime_error("NVLink notification queue source GPU metadata mismatch");
    }
    return queue;
}

Proxy::NvlinkForwardNotification* Proxy::nvlink_forward_notification_entry(
    NvlinkForwardNotificationHeader* header,
    NvlinkForwardNotificationQueue* queue,
    uint64_t position, bool returning) const {
    if (!header || !queue) throw std::runtime_error("NVLink notification queue is not mapped");
    if (queue->capacity == 0 || header->entry_bytes < sizeof(NvlinkForwardNotification)) {
        throw std::runtime_error("NVLink notification entry metadata is invalid");
    }
    const auto queue_index = nvlink_notification_queue_index_for_source(header->gpu_index, queue->source_gpu) +
        (returning ? header->num_gpus_per_node : 0);
    auto* base = reinterpret_cast<char*>(header);
    const auto queues_bytes =
        static_cast<std::size_t>(header->queue_count) * static_cast<std::size_t>(header->queue_bytes);
    const auto entries_offset = static_cast<std::size_t>(header->header_bytes) + queues_bytes +
        queue_index * static_cast<std::size_t>(header->queue_capacity) *
            static_cast<std::size_t>(header->entry_bytes);
    const auto entry_offset = (position % queue->capacity) * static_cast<std::size_t>(header->entry_bytes);
    return reinterpret_cast<NvlinkForwardNotification*>(base + entries_offset + entry_offset);
}

void Proxy::initialize_nvlink_forward_notifications() {
    if (!config_.nvlink_forward_completion_notifications_enabled || config_.num_gpus_per_node <= 1) return;
    if (nvlink_forward_notification_header_) return;

#if defined(__unix__) || defined(__APPLE__)
    const auto queue_count = static_cast<std::size_t>(config_.num_gpus_per_node) *
        (config_.nvlink_return_completion_notifications_enabled ? 2 : 1);
    const auto queue_capacity = config_.nvlink_forward_notification_queue_depth;
    const auto entry_bytes = sizeof(NvlinkForwardNotification);
    if (entry_bytes > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("NVLink notification entry size exceeds uint32 range");
    }
    const auto queue_header_bytes = checked_multiply(
        queue_count, sizeof(NvlinkForwardNotificationQueue), "NVLink notification queue headers");
    const auto queue_entry_bytes = checked_multiply(
        checked_multiply(queue_count, queue_capacity, "NVLink notification queue slots"),
        entry_bytes,
        "NVLink notification queue entry storage");
    nvlink_forward_notification_size_ = checked_add(
        checked_add(
            sizeof(NvlinkForwardNotificationHeader),
            queue_header_bytes,
            "NVLink notification shared memory header size"),
        queue_entry_bytes,
        "NVLink notification shared memory size");
    nvlink_forward_notification_name_ = nvlink_forward_notification_shm_name(config_.local_gpu_index);

    int fd = shm_open(nvlink_forward_notification_name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0 && errno == EEXIST) {
        int stale_fd = shm_open(nvlink_forward_notification_name_.c_str(), O_RDWR, 0600);
        if (stale_fd >= 0) {
            struct stat st {};
            // The fixed prefix through PID is shared by protocol versions.
            // Never unlink a live old-version owner just because its layout is smaller.
            constexpr auto owner_prefix_bytes = offsetof(NvlinkForwardNotificationHeader, pid) + sizeof(int32_t);
            if (fstat(stale_fd, &st) == 0 &&
                st.st_size >= static_cast<off_t>(owner_prefix_bytes)) {
                void* stale_mapping = mmap(
                    nullptr,
                    owner_prefix_bytes,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    stale_fd,
                    0);
                if (stale_mapping != MAP_FAILED) {
                    auto* stale_header = reinterpret_cast<NvlinkForwardNotificationHeader*>(stale_mapping);
                    const bool same_segment =
                        stale_header->magic == kNvlinkForwardNotificationMagic &&
                        stale_header->node_rank == config_.node_rank &&
                        stale_header->gpu_index == config_.local_gpu_index;
                    const bool live_owner = same_segment && process_is_alive(atomic_load_i32(&stale_header->pid));
                    munmap(stale_mapping, owner_prefix_bytes);
                    if (live_owner) {
                        close(stale_fd);
                        throw std::runtime_error("NVLink notification shared memory already has a live owner: " +
                                                 nvlink_forward_notification_name_);
                    }
                }
            }
            close(stale_fd);
        }
        shm_unlink(nvlink_forward_notification_name_.c_str());
        fd = shm_open(nvlink_forward_notification_name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    }
    if (fd < 0) {
        throw std::runtime_error("failed to create NVLink notification shared memory " +
                                 nvlink_forward_notification_name_ +
                                 ": errno=" + std::to_string(errno));
    }
    if (ftruncate(fd, static_cast<off_t>(nvlink_forward_notification_size_)) != 0) {
        const auto error = errno;
        close(fd);
        shm_unlink(nvlink_forward_notification_name_.c_str());
        throw std::runtime_error("failed to size NVLink notification shared memory " +
                                 nvlink_forward_notification_name_ +
                                 ": errno=" + std::to_string(error));
    }

    void* mapping = mmap(
        nullptr,
        nvlink_forward_notification_size_,
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        fd,
        0);
    if (mapping == MAP_FAILED) {
        const auto error = errno;
        close(fd);
        shm_unlink(nvlink_forward_notification_name_.c_str());
        throw std::runtime_error("failed to map NVLink notification shared memory " +
                                 nvlink_forward_notification_name_ +
                                 ": errno=" + std::to_string(error));
    }

    std::memset(mapping, 0, nvlink_forward_notification_size_);
    auto* header = reinterpret_cast<NvlinkForwardNotificationHeader*>(mapping);
    header->magic = kNvlinkForwardNotificationMagic;
    header->version = kNvlinkForwardNotificationVersion;
    header->node_rank = config_.node_rank;
    header->gpu_index = config_.local_gpu_index;
    header->num_gpus_per_node = static_cast<uint32_t>(config_.num_gpus_per_node);
    header->queue_count = static_cast<uint32_t>(queue_count);
    header->queue_capacity = static_cast<uint32_t>(queue_capacity);
    header->header_bytes = static_cast<uint32_t>(sizeof(NvlinkForwardNotificationHeader));
    header->queue_bytes = static_cast<uint32_t>(sizeof(NvlinkForwardNotificationQueue));
    header->notification_bytes = static_cast<uint32_t>(sizeof(NvlinkForwardNotification));
    header->entry_bytes = static_cast<uint32_t>(entry_bytes);
    // Bits: ping-pong watermarks, return queues, complete rounds, local staging,
    // diagnostics, return batch-start barrier, backward dispatch and backward combine.
    // Legacy diagnostics also require iteration drain watermarks.
    // All local proxies must agree on policy and participating phase contexts.
    header->reserved = (config_.nvlink_forward_ping_pong_enabled ? 1U : 0U) |
        (config_.nvlink_return_completion_notifications_enabled ? 2U : 0U) |
        (config_.nvlink_forward_notification_scheduling_mode == "complete_round" ? 4U : 0U) |
        (config_.router_local_input_staging_enabled ? 8U : 0U) |
        (config_.nvlink_forward_notification_scheduling_diagnostics ? 16U : 0U) |
        (config_.nvlink_return_local_batch_sync_enabled ? 32U : 0U) |
        (config_.router_backward_dispatch_enabled ? 64U : 0U) |
        (config_.router_backward_combine_enabled ? 128U : 0U) |
        (config_.router_delayed_backward_enabled ? 256U : 0U);

    auto* queues = reinterpret_cast<NvlinkForwardNotificationQueue*>(
        reinterpret_cast<char*>(mapping) + sizeof(NvlinkForwardNotificationHeader));
    for (std::size_t source_gpu = 0; source_gpu < queue_count; ++source_gpu) {
        auto* queue = reinterpret_cast<NvlinkForwardNotificationQueue*>(
            reinterpret_cast<char*>(queues) +
            static_cast<std::size_t>(source_gpu) * sizeof(NvlinkForwardNotificationQueue));
        queue->source_gpu = source_gpu % config_.num_gpus_per_node;
        queue->capacity = static_cast<uint32_t>(queue_capacity);
        atomic_store_u64(&queue->head, 0);
        atomic_store_u64(&queue->tail, 0);
        atomic_store_u64(&queue->dropped, 0);
        atomic_store_u64(&queue->sender_done, 0);
        atomic_store_u64(&queue->completed_iteration, 0);
    }
    atomic_store_i32(&header->pid, current_process_id());
    atomic_store_u32(&header->initialized, 1);

    nvlink_forward_notification_fd_ = fd;
    nvlink_forward_notification_header_ = header;
    nvlink_forward_notification_receiver_stop_.store(false);
    nvlink_forward_notifications_sent_.store(0);
    nvlink_forward_notifications_received_.store(0);
    nvlink_forward_notifications_dropped_.store(0);

    RDMA_PROXY_LOG_INFO("created NVLink completion notification shared memory local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " name=", nvlink_forward_notification_name_,
                        " queues=", queue_count,
                        " queue_depth=", queue_capacity,
                        " bytes=", nvlink_forward_notification_size_);
#else
    throw std::runtime_error("NVLink completion notifications require POSIX shared memory");
#endif
}

void Proxy::retire_input_pool_exports() {
    if (!cuda_buffers_.input_pool_exported()) return;
#if defined(__unix__) || defined(__APPLE__)
    if (!initialized_ || forwarding_notification_failed_.load() ||
        forwarding_notification_destinations_.size() != static_cast<std::size_t>(config_.num_gpus_per_node))
        throw std::runtime_error("retaining exported input pool after incomplete forwarding setup or shutdown");
    // Each importer unlinks its own notification object after its last CUDA
    // IPC close. Our still-open mappings identify this generation even if a
    // new job subsequently creates objects with the same names.
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    for (const auto& dst : forwarding_notification_destinations_) {
        if (dst.gpu_index == config_.local_gpu_index) continue;
        const auto name = nvlink_forward_notification_shm_name(dst.gpu_index);
        while (true) {
            const int fd = shm_open(name.c_str(), O_RDONLY, 0600);
            if (fd < 0) {
                if (errno == ENOENT) break;
                throw std::runtime_error("cannot confirm peer IPC retirement for " + name);
            }
            struct stat original{}, current{};
            const bool stat_ok = fstat(dst.fd, &original) == 0 && fstat(fd, &current) == 0;
            close(fd);
            if (stat_ok && (original.st_dev != current.st_dev || original.st_ino != current.st_ino))
                break;
            if (!process_is_alive(atomic_load_i32(&dst.header->pid)) ||
                std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("unconfirmed peer IPC close; retaining input pool for " + name);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    cuda_buffers_.set_input_pool_exported(false);
#endif
}

void Proxy::release_nvlink_forward_notifications() {
    cancel_local_nvlink_return_batch_sync();
#if defined(__unix__) || defined(__APPLE__)
    const bool owned = nvlink_forward_notification_fd_ >= 0;
    if (owned) {
        if (forward_ipc_close_failed_) {
            // Leave the name present so peers cannot interpret a failed CUDA
            // close as permission to free their exported allocations.
            if (cuda_buffers_.input_pool_exported())
                set_forwarding_error("failed to close a forwarding CUDA IPC mapping");
        } else if (shm_unlink(nvlink_forward_notification_name_.c_str()) != 0 && errno != ENOENT) {
            if (cuda_buffers_.input_pool_exported())
                set_forwarding_error("failed to unlink NVLink notification shared memory during shutdown");
        }
        try { retire_input_pool_exports(); }
        catch (const std::exception& error) { set_forwarding_error(error.what()); }
    }
    for (auto& dst : forwarding_notification_destinations_) {
        if (dst.header) {
            munmap(dst.header, dst.bytes);
            dst.header = nullptr;
        }
        if (dst.fd >= 0) {
            close(dst.fd);
            dst.fd = -1;
        }
    }
    forwarding_notification_destinations_.clear();

    if (nvlink_forward_notification_header_) {
        munmap(nvlink_forward_notification_header_, nvlink_forward_notification_size_);
        nvlink_forward_notification_header_ = nullptr;
    }
    if (nvlink_forward_notification_fd_ >= 0) {
        close(nvlink_forward_notification_fd_);
        nvlink_forward_notification_fd_ = -1;
    }
    nvlink_forward_notification_size_ = 0;
    nvlink_forward_notification_name_.clear();
#else
    forwarding_notification_destinations_.clear();
    nvlink_forward_notification_header_ = nullptr;
    nvlink_forward_notification_size_ = 0;
    nvlink_forward_notification_fd_ = -1;
    nvlink_forward_notification_name_.clear();
#endif
}

void Proxy::prepare_forwarding_notification_destinations() {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;

#if defined(__unix__) || defined(__APPLE__)
    forwarding_notification_destinations_.clear();
    forwarding_notification_destinations_.reserve(
        static_cast<std::size_t>(config_.num_gpus_per_node));
    const uint32_t expected_policy = (config_.nvlink_forward_ping_pong_enabled ? 1U : 0U) |
        (config_.nvlink_return_completion_notifications_enabled ? 2U : 0U) |
        (config_.nvlink_forward_notification_scheduling_mode == "complete_round" ? 4U : 0U) |
        (config_.router_local_input_staging_enabled ? 8U : 0U) |
        (config_.nvlink_forward_notification_scheduling_diagnostics ? 16U : 0U) |
        (config_.nvlink_return_local_batch_sync_enabled ? 32U : 0U) |
        (config_.router_backward_dispatch_enabled ? 64U : 0U) |
        (config_.router_backward_combine_enabled ? 128U : 0U) |
        (config_.router_delayed_backward_enabled ? 256U : 0U);
    const auto queue_count = static_cast<std::size_t>(config_.num_gpus_per_node) *
        (config_.nvlink_return_completion_notifications_enabled ? 2 : 1);
    const auto entry_bytes = sizeof(NvlinkForwardNotification);
    if (entry_bytes > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("NVLink notification entry size exceeds uint32 range");
    }
    const auto queue_header_bytes = checked_multiply(
        queue_count, sizeof(NvlinkForwardNotificationQueue), "NVLink notification queue headers");
    const auto queue_entry_bytes = checked_multiply(
        checked_multiply(
            queue_count,
            config_.nvlink_forward_notification_queue_depth,
            "NVLink notification queue slots"),
        entry_bytes,
        "NVLink notification queue entry storage");
    const auto expected_size = checked_add(
        checked_add(
            sizeof(NvlinkForwardNotificationHeader),
            queue_header_bytes,
            "NVLink notification shared memory header size"),
        queue_entry_bytes,
        "NVLink notification shared memory size");
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);

    std::vector<int> destination_gpus;
    destination_gpus.reserve(static_cast<std::size_t>(config_.num_gpus_per_node));
    destination_gpus.push_back(config_.local_gpu_index);
    for (const auto& dst : forwarding_destinations_) {
        destination_gpus.push_back(dst.gpu_index);
    }
    for (const int destination_gpu : destination_gpus) {
        const auto name = nvlink_forward_notification_shm_name(destination_gpu);
        std::string last_wait_reason = "shared memory not present";
        while (std::chrono::steady_clock::now() < deadline) {
            int fd = shm_open(name.c_str(), O_RDWR, 0600);
            if (fd < 0) {
                last_wait_reason = "shm_open errno=" + std::to_string(errno);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            struct stat st {};
            const bool stat_ok = fstat(fd, &st) == 0;
            // The v5/v6 fixed prefix is readable even when an old segment is
            // smaller than our expected v6 size. Reject a live mismatched
            // worker immediately instead of waiting for its file to grow.
            constexpr auto prefix_bytes = offsetof(NvlinkForwardNotificationHeader, return_sync_iteration);
            if (stat_ok && st.st_size >= static_cast<off_t>(prefix_bytes)) {
                void* prefix = mmap(nullptr, prefix_bytes, PROT_READ, MAP_SHARED, fd, 0);
                if (prefix != MAP_FAILED) {
                    const auto* peer = static_cast<const NvlinkForwardNotificationHeader*>(prefix);
                    const bool mismatch = atomic_load_u32(&peer->initialized) == 1 &&
                        peer->magic == kNvlinkForwardNotificationMagic &&
                        peer->node_rank == config_.node_rank && peer->gpu_index == destination_gpu &&
                        process_is_alive(atomic_load_i32(&peer->pid)) &&
                        (peer->version != kNvlinkForwardNotificationVersion ||
                         peer->reserved != expected_policy);
                    munmap(prefix, prefix_bytes);
                    if (mismatch) {
                        close(fd);
                        throw std::runtime_error("NVLink notification protocol/policy mismatch with local GPU " +
                            std::to_string(destination_gpu) + "; rebuild/restart all local proxies with matching policies");
                    }
                }
            }
            if (!stat_ok || st.st_size < static_cast<off_t>(expected_size)) {
                last_wait_reason = "shared memory is not fully sized";
                close(fd);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            void* mapping = mmap(nullptr, expected_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (mapping == MAP_FAILED) {
                last_wait_reason = "mmap errno=" + std::to_string(errno);
                close(fd);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            auto* header = reinterpret_cast<NvlinkForwardNotificationHeader*>(mapping);
            if (atomic_load_u32(&header->initialized) != 1 ||
                header->magic != kNvlinkForwardNotificationMagic ||
                header->version != kNvlinkForwardNotificationVersion ||
                header->node_rank != config_.node_rank ||
                header->gpu_index != destination_gpu ||
                header->num_gpus_per_node != static_cast<uint32_t>(config_.num_gpus_per_node) ||
                header->queue_count != static_cast<uint32_t>(queue_count) ||
                header->queue_capacity != static_cast<uint32_t>(config_.nvlink_forward_notification_queue_depth) ||
                header->header_bytes != sizeof(NvlinkForwardNotificationHeader) ||
                header->queue_bytes != sizeof(NvlinkForwardNotificationQueue) ||
                header->notification_bytes != sizeof(NvlinkForwardNotification) ||
                header->entry_bytes != entry_bytes ||
                header->reserved != expected_policy) {
                last_wait_reason = "metadata incomplete or mismatched";
                munmap(mapping, expected_size);
                close(fd);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            const auto receiver_pid = atomic_load_i32(&header->pid);
            if (!process_is_alive(receiver_pid)) {
                last_wait_reason = "receiver PID is not alive";
                munmap(mapping, expected_size);
                close(fd);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            forwarding_notification_destinations_.push_back(
                ForwardNotificationDestinationState{destination_gpu, header, expected_size, fd});
            RDMA_PROXY_LOG_INFO("mapped NVLink completion notification queue local_rank=", config_.node_rank,
                                " src_gpu=", config_.local_gpu_index,
                                " dst_gpu=", destination_gpu,
                                " receiver_pid=", receiver_pid,
                                " name=", name);
            break;
        }
        if (forwarding_notification_destinations_.empty() ||
            forwarding_notification_destinations_.back().gpu_index != destination_gpu) {
            throw std::runtime_error("timed out waiting for NVLink completion notification shared memory " +
                                     name + " reason=" + last_wait_reason);
        }
    }
#else
    throw std::runtime_error("NVLink completion notifications require POSIX shared memory");
#endif
}

void Proxy::initialize_nvlink_forward_notification_dispatch() {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;
    nvlink_forward_notification_dispatch_.reset(new NvlinkForwardNotificationDispatchState);
    nvlink_forward_notification_dispatch_stop_.store(false);
    nvlink_forward_notifications_enqueued_.store(0);
    if (config_.nvlink_forward_preparation_enabled) {
        nvlink_forward_notification_dispatch_->prepared.resize(
            config_.nvlink_forward_notification_queue_depth);
        if (config_.nvlink_forward_ping_pong2_enabled) {
            for (auto& lane : nvlink_forward_notification_dispatch_->lanes) {
                lane.entries.resize(config_.nvlink_forward_notification_queue_depth);
            }
        }
    }
}

void Proxy::enqueue_forward_completion_notifications(
    std::vector<NvlinkForwardNotification>&& notifications,
    std::shared_ptr<CudaForwardEvent> event) {
    if (!config_.nvlink_forward_completion_notifications_enabled ||
        (notifications.empty() && !event)) return;
    if (!nvlink_forward_notification_dispatch_) {
        throw std::runtime_error("NVLink completion notification dispatch queue is not initialized");
    }
    if (config_.nvlink_forward_preparation_enabled) {
        enqueue_prepared_notifications(notifications.data(), notifications.size());
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    const auto count = notifications.size();
    while (true) {
        {
            std::lock_guard<std::mutex> lock(nvlink_forward_notification_dispatch_->mutex);
            if (!config_.nvlink_forward_ping_pong_enabled ||
                nvlink_forward_notification_dispatch_->pending.size() <
                config_.nvlink_forward_notification_queue_depth) {
                // Dispatch capacity counts batches; receiver ring capacity and
                // iteration-drain counters still count individual notifications.
                nvlink_forward_notification_dispatch_->pending.push_back(
                    {std::move(notifications), std::move(event)});
                nvlink_forward_notifications_enqueued_.fetch_add(count);
                break;
            }
        }
        check_forwarding_error();
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("timed out waiting for NVLink batch dispatch queue space");
        }
        cpu_relax();
    }
    if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
        RDMA_PROXY_LOG_INFO("nvlink_forward_notifications_enqueued local_rank=", config_.node_rank,
                            " src_gpu=", config_.local_gpu_index,
                            " count=", count);
    }
}

void Proxy::enqueue_prepared_notifications(
    const NvlinkForwardNotification* notifications, std::size_t count, int lane, uint64_t sequence) {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;
    if (count == 0 && lane < 0) return;
    if (count > 8) throw std::runtime_error("too many prepared notifications");
    auto& dispatch = *nvlink_forward_notification_dispatch_;
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    ScopedPreparedRange acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_lock");
    std::unique_lock<std::mutex> lock(dispatch.mutex);
    acquire.end();
    auto& entries = lane < 0 ? dispatch.prepared : dispatch.lanes[lane].entries;
    auto& head = lane < 0 ? dispatch.prepared_head : dispatch.lanes[lane].head;
    auto& queued = lane < 0 ? dispatch.prepared_count : dispatch.lanes[lane].count;
    while (queued == entries.size()) {
        // During prepared-only teardown the dispatcher still drains submitted local copies.
        if (prepared_forwarding_->failed.load() || (forwarding_stop_.load() &&
            !(count && prepared_forwarding_->local_only(notifications[0].iteration + 1)))) {
            throw std::runtime_error("prepared notification enqueue cancelled");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("timed out waiting for prepared notification dispatch space");
        }
        ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_queue_full_wait");
        dispatch.changed.wait_for(lock, std::chrono::milliseconds(1));
    }
    ScopedPreparedRange publish(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_publish_and_wake");
    auto& entry = entries[head];
    entry.submission_sequence = sequence;
    std::copy_n(notifications, count, entry.notifications.begin());
    entry.count = count;
    head = (head + 1) % entries.size();
    ++queued;
    nvlink_forward_notifications_enqueued_.fetch_add(count);
    lock.unlock();
    dispatch.changed.notify_all();
}

void Proxy::wait_for_forward_event(const std::shared_ptr<CudaForwardEvent>& event) const {
    if (!event) return;
    check_forwarding_error();
    event->synchronize();
    check_forwarding_error();
}

void Proxy::drain_forwarding_iteration_notifications(uint64_t iteration) {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;
    // Called after all local batch submissions/completions and phase retirement.
    // Publish a watermark only after the dispatcher has sent the entire prefix.
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    const auto required = nvlink_forward_notifications_enqueued_.load();
    auto poll = [&](const char* stage, int waiting_source) {
        check_forwarding_error();
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out draining NVLink iteration notifications"
                << " node_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " iteration=" << iteration
                << " stage=" << stage
                << " waiting_source_gpu=" << waiting_source
                << " timeout_ms=" << config_.completion_timeout_ms
                << " required_sent=" << required
                << " enqueued=" << nvlink_forward_notifications_enqueued_.load()
                << " sent=" << nvlink_forward_notifications_sent_.load()
                << " received=" << nvlink_forward_notifications_received_.load();
            // Include every source: the first queue we wait on need not be the
            // only stalled worker. A missing watermark can be an upstream
            // RDMA/forwarding stall, whereas head > tail identifies queued work.
            for (int source = 0; source < config_.num_gpus_per_node; ++source) {
                auto* queue = nvlink_forward_notification_queue_for_source(
                    nvlink_forward_notification_header_, source);
                out << " source[" << source << "]={completed_iteration="
                    << atomic_load_u64(&queue->completed_iteration)
                    << ",expected_iteration=" << iteration + 1
                    << ",head=" << atomic_load_u64(&queue->head)
                    << ",tail=" << atomic_load_u64(&queue->tail)
                    << ",sender_done=" << atomic_load_u64(&queue->sender_done);
                for (const auto& dst : forwarding_notification_destinations_) {
                    if (dst.gpu_index == source) {
                        const auto pid = atomic_load_i32(&dst.header->pid);
                        out << ",pid=" << pid << ",alive=" << process_is_alive(pid);
                        break;
                    }
                }
                out << '}';
            }
            throw std::runtime_error(out.str());
        }
        cpu_relax();
    };
    while (nvlink_forward_notifications_sent_.load() < required) poll("outgoing_dispatch", -1);
    for (const auto& dst : forwarding_notification_destinations_) {
        auto* queue = nvlink_forward_notification_queue_for_source(dst.header, config_.local_gpu_index);
        atomic_store_u64(&queue->completed_iteration, iteration + 1);
    }
    // In epoch-aware backward the receiver accounts for every source's phase
    // end, including empty sources. A peer coordinator may publish its watermark
    // later. Keep publishing ours for peers that still wait for it.
    const bool epoch_backward = forwarding_rounds_ && receive_epoch_ && is_backward_epoch(iteration);
    if (!epoch_backward) {
        for (int source = 0; source < config_.num_gpus_per_node; ++source) {
            auto* queue = nvlink_forward_notification_queue_for_source(
                nvlink_forward_notification_header_, source);
            while (atomic_load_u64(&queue->completed_iteration) < iteration + 1 ||
                   (!forwarding_rounds_ && atomic_load_u64(&queue->tail) != atomic_load_u64(&queue->head))) {
                poll("incoming_drain", source);
            }
        }
    }
    if (forwarding_rounds_) {
        // The collector proves this epoch's records were consumed. A faster
        // source can already have next-epoch records queued behind its marker;
        // those must remain gated until local reset, not hold this drain open.
        while (forwarding_round_completed_.load(std::memory_order_acquire) < iteration + 1)
            poll("pending_complete_round", -1);
        // An already completed round can bypass every polling error check.
        if (epoch_backward && forwarding_notification_failed_.load()) check_forwarding_error();
    }
}

void Proxy::initialize_forwarding_rounds() {
    if (config_.nvlink_forward_notification_scheduling_mode != "complete_round") return;
    forwarding_rounds_ = std::make_unique<ForwardingRoundState>();
    auto& state = *forwarding_rounds_;
    state.senders.resize(config_.num_nodes);
    if (config_.router_local_input_staging_enabled)
        state.phases.push_back({ForwardingRoundPhase::Kind::kLocal, config_.node_rank});
    for (auto p : nvlink_forward_peer_order())
        state.phases.push_back({ForwardingRoundPhase::Kind::kRemote, peers_[p].peer_rank});
    // Each nonempty batch consumes at least one input token. Buffering the
    // entire maximum iteration keeps draining independent of a slow source.
    const auto bound = checked_multiply(checked_multiply(config_.num_nodes,
        config_.num_gpus_per_node, "forward round sources"),
        checked_add(config_.num_tokens, 1, "forward round tokens"), "forward round records");
    state.collector = std::make_unique<ForwardingRoundCollector<NvlinkForwardNotification>>(
        config_.num_gpus_per_node, state.phases, bound);
    forwarding_round_requested_.store(0);
    forwarding_round_completed_.store(0);
}

void Proxy::begin_forwarding_round_iteration() {
    if (!forwarding_rounds_) return;
    auto& state = *forwarding_rounds_;
    const auto epoch = forwarding_round_requested_.load(std::memory_order_acquire);
    if (epoch == state.receiver_epoch) return;
    state.collector->begin_iteration(epoch - 1);
    state.receiver_epoch = epoch;
    state.rounds = state.delay_ns = state.max_delay_ns = 0;
    if (state.collector->complete())
        forwarding_round_completed_.store(epoch, std::memory_order_release);
}

void Proxy::complete_forwarding_round_records(
    NvlinkForwardNotification* entries, std::size_t& count, uint64_t iteration,
    int source_node, std::size_t peer_slot, bool has_batch, bool final) {
    if (!forwarding_rounds_) return;
    auto& sender = forwarding_rounds_->senders.at(source_node);
    if (sender.iteration != iteration) {
        if (sender.iteration != std::numeric_limits<uint64_t>::max() &&
            (iteration <= sender.iteration || !sender.finished))
            throw std::runtime_error("forward round sender crossed an unfinished iteration");
        sender.iteration = iteration;
        sender.next = 0;
        sender.finished = false;
    }
    if (sender.finished || (!has_batch && (!final || count != 0)))
        throw std::runtime_error("invalid forward round completion marker");
    for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
        auto* entry = std::find_if(entries, entries + count,
            [gpu](const auto& n) { return n.destination_gpu == gpu; });
        if (entry == entries + count) {
            if (count >= 8) throw std::runtime_error("forward round destination overflow");
            entry = &entries[count++];
            *entry = {};
            entry->iteration = iteration;
            entry->peer_slot = peer_slot;
            entry->source_gpu = config_.local_gpu_index;
            entry->destination_gpu = gpu;
            entry->peer_rank = source_node;
        }
        entry->round_index = sender.next;
        entry->flags |= (has_batch ? kForwardRoundBatchFlag : 0U) |
            (final ? kForwardRoundPhaseEndFlag : 0U) |
            (source_node == config_.node_rank ? kForwardRoundLocalFlag : 0U);
    }
    if (has_batch) ++sender.next;
    sender.finished = final;
}

void Proxy::complete_forwarding_round_records(
    std::vector<NvlinkForwardNotification>& entries, uint64_t iteration,
    int source_node, std::size_t peer_slot, bool final) {
    if (!forwarding_rounds_) return;
    auto count = entries.size();
    entries.resize(8);
    complete_forwarding_round_records(entries.data(), count, iteration, source_node, peer_slot, true, final);
    entries.resize(count);
}

void Proxy::enqueue_empty_forwarding_phases(uint64_t iteration) {
    if (!forwarding_rounds_) return;
    auto empty_phase = [&](int node, std::size_t slot) {
        std::vector<NvlinkForwardNotification> entries(8);
        std::size_t count = 0;
        complete_forwarding_round_records(entries.data(), count, iteration, node, slot, false, true);
        entries.resize(count);
        enqueue_forward_completion_notifications(std::move(entries));
    };
    if (config_.router_local_input_staging_enabled && !config_.nvlink_forward_local_staging_prepared_enabled &&
        local_router_forwarding_chunks_.empty())
        empty_phase(config_.node_rank, peers_.size());
    for (std::size_t p = 0; p < peers_.size(); ++p)
        if (peers_[p].receive_chunks.empty()) empty_phase(peers_[p].peer_rank, p);
}

void Proxy::dispatch_completion(int node, int gpu, uint64_t epoch, std::size_t start,
                                std::size_t count, bool schedule) {
    const auto iteration = route_iteration(epoch);
    if (is_backward_epoch(epoch)) {
        cuda_buffers_.ingest_backward_completion(node, gpu, iteration, start, count);
        if (schedule) cuda_buffers_.publish_backward_gather(iteration);
    } else if (schedule) {
        cuda_buffers_.process_router_notification_completion(node, gpu, iteration, start, count);
    } else {
        cuda_buffers_.ingest_router_notification_completion(node, gpu, iteration, start, count);
    }
}

void Proxy::collect_forwarding_round_notification(const NvlinkForwardNotification& notification) {
    auto& state = *forwarding_rounds_;
    const auto kind = (notification.flags & kForwardRoundLocalFlag) ?
        ForwardingRoundPhase::Kind::kLocal : ForwardingRoundPhase::Kind::kRemote;
    const auto phase_it = std::find_if(state.phases.begin(), state.phases.end(), [&](const auto& phase) {
        return phase.kind == kind && phase.source_node_rank == notification.peer_rank;
    });
    if (phase_it == state.phases.end() ||
        !(notification.flags & (kForwardRoundBatchFlag | kForwardRoundPhaseEndFlag)) ||
        (notification.flags & ~(kDirectRdmaInputFlag | kForwardRoundBatchFlag |
                               kForwardRoundPhaseEndFlag | kForwardRoundLocalFlag)))
        throw std::runtime_error("invalid forward round phase or flags");
    const auto phase = static_cast<std::size_t>(phase_it - state.phases.begin());
    const auto source = notification.source_gpu;
    const auto round = notification.round_index;
    if (notification.flags & kForwardRoundBatchFlag) {
        if (notification.num_tokens)
            state.collector->add_data(notification.iteration, phase, source, round, notification);
        uint64_t now = 0;
        if (config_.collect_statistics() && config_.nvlink_forward_notification_scheduling_diagnostics)
            now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        state.collector->complete_batch(notification.iteration, phase, source, round, now);
    } else if (notification.num_tokens || notification.bytes) {
        throw std::runtime_error("empty forward phase marker contains data");
    }
    if (notification.flags & kForwardRoundPhaseEndFlag)
        state.collector->complete_phase(notification.iteration, phase, source,
            round + ((notification.flags & kForwardRoundBatchFlag) ? 1 : 0));
    ForwardingRound<NvlinkForwardNotification> ready;
    while (state.collector->pop_ready(ready)) {
        for (const auto& data : ready.payloads)
            dispatch_completion(data.peer_rank, data.source_gpu, data.iteration, data.start_token, data.num_tokens, false);
        if (is_backward_epoch(ready.iteration))
            cuda_buffers_.publish_backward_gather(route_iteration(ready.iteration));
        else
            cuda_buffers_.schedule_router_notification_completions(route_iteration(ready.iteration));
        if (config_.collect_statistics() && config_.nvlink_forward_notification_scheduling_diagnostics) {
            const auto now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
            const auto delay = ready.first_completion_ns ? now - ready.first_completion_ns : 0;
            ++state.rounds;
            state.delay_ns += delay;
            state.max_delay_ns = std::max(state.max_delay_ns, delay);
        }
    }
    if (state.collector->complete())
        forwarding_round_completed_.store(notification.iteration + 1, std::memory_order_release);
}

void Proxy::publish_forward_completion_notification(
    const NvlinkForwardNotification& notification) {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;
    const auto dst_it = std::find_if(
        forwarding_notification_destinations_.begin(),
        forwarding_notification_destinations_.end(),
        [&](const ForwardNotificationDestinationState& dst) {
            return dst.gpu_index == notification.destination_gpu;
        });
    if (dst_it == forwarding_notification_destinations_.end()) {
        throw std::runtime_error("missing NVLink completion notification destination for GPU " +
                                 std::to_string(notification.destination_gpu));
    }

    auto* queue = nvlink_forward_notification_queue_for_source(dst_it->header, config_.local_gpu_index);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    while (true) {
        if (forwarding_notification_failed_.load()) {
            throw std::runtime_error("notification publication cancelled after forwarding failure");
        }
        const auto head = atomic_load_u64(&queue->head);
        const auto tail = atomic_load_u64(&queue->tail);
        if (head - tail < queue->capacity) {
            auto entry = notification;
            entry.sequence = head + 1;
            auto* wire_entry = nvlink_forward_notification_entry(dst_it->header, queue, head);
            *wire_entry = entry;
            atomic_thread_fence_release();
            atomic_store_u64(&queue->head, head + 1);
            nvlink_forward_notifications_sent_.fetch_add(1);
            if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                RDMA_PROXY_LOG_INFO("nvlink_forward_notification_sent iteration=", entry.iteration,
                                    " local_rank=", config_.node_rank,
                                    " src_gpu=", entry.source_gpu,
                                    " dst_gpu=", entry.destination_gpu,
                                    " peer_rank=", entry.peer_rank,
                                    " batch=", entry.batch_index,
                                    " start_token=", entry.start_token,
                                    " tokens=", entry.num_tokens,
                                    " byte_offset=", entry.byte_offset,
                                    " bytes=", entry.bytes,
                                    " sequence=", entry.sequence);
            }
            return;
        }
        if (!process_is_alive(atomic_load_i32(&dst_it->header->pid))) {
            atomic_fetch_add_u64(&queue->dropped, 1);
            nvlink_forward_notifications_dropped_.fetch_add(1);
            throw std::runtime_error("NVLink completion notification receiver is not alive for GPU " +
                                     std::to_string(notification.destination_gpu));
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            atomic_fetch_add_u64(&queue->dropped, 1);
            nvlink_forward_notifications_dropped_.fetch_add(1);
            throw std::runtime_error("timed out waiting for NVLink completion notification queue space dst_gpu=" +
                                     std::to_string(notification.destination_gpu) +
                                     " source_gpu=" + std::to_string(config_.local_gpu_index));
        }
        cpu_relax();
    }
}

void Proxy::mark_forward_notification_senders_done() {
    if (!config_.nvlink_forward_completion_notifications_enabled) return;
    for (const auto& dst : forwarding_notification_destinations_) {
        auto* queue = nvlink_forward_notification_queue_for_source(dst.header, config_.local_gpu_index);
        atomic_store_u64(&queue->sender_done, 1);
        if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
            RDMA_PROXY_LOG_INFO("nvlink_forward_notification_sender_done local_rank=", config_.node_rank,
                                " src_gpu=", config_.local_gpu_index,
                                " dst_gpu=", dst.gpu_index);
        }
    }
}

bool Proxy::nvlink_forward_notification_queues_complete() const {
    if (!nvlink_forward_notification_header_) return true;
    auto* base = reinterpret_cast<char*>(nvlink_forward_notification_header_);
    for (std::size_t i = 0; i < nvlink_forward_notification_header_->num_gpus_per_node; ++i) {
        auto* queue = reinterpret_cast<NvlinkForwardNotificationQueue*>(
            base + nvlink_forward_notification_header_->header_bytes +
            i * nvlink_forward_notification_header_->queue_bytes);
        if (atomic_load_u64(&queue->sender_done) == 0) {
            return false;
        }
        if (atomic_load_u64(&queue->head) != atomic_load_u64(&queue->tail)) {
            return false;
        }
    }
    return true;
}

void Proxy::configure_local_nvlink_return_batch_sync(
    int groups, std::size_t width, std::size_t tile,
    std::size_t group_tiles, std::size_t element_bytes) {
    auto* header = nvlink_forward_notification_header_;
    if (!header || groups <= 0 || !width || !tile || !group_tiles || !element_bytes ||
        atomic_load_u32(&header->return_sync_configured))
        throw std::runtime_error("invalid return batch synchronization configuration");
    header->return_sync_groups = static_cast<uint32_t>(groups);
    header->return_sync_width = width;
    header->return_sync_tile = tile;
    header->return_sync_group_tiles = group_tiles;
    header->return_sync_element_bytes = element_bytes;
    atomic_store_u32(&header->return_sync_configured, 1);
}

void Proxy::cancel_local_nvlink_return_batch_sync() noexcept {
    if (config_.nvlink_return_local_batch_sync_enabled && nvlink_forward_notification_header_)
        atomic_store_u32(&nvlink_forward_notification_header_->return_sync_cancelled, 1);
}

bool Proxy::poll_local_nvlink_return_batch_start(uint64_t iteration, int group) {
    if (!config_.nvlink_return_local_batch_sync_enabled) return true;
    auto* local = nvlink_forward_notification_header_;
    if (!local || !atomic_load_u32(&local->return_sync_configured) || group < 0 ||
        static_cast<uint32_t>(group) >= local->return_sync_groups ||
        iteration == std::numeric_limits<uint64_t>::max())
        throw std::runtime_error("invalid return batch-start barrier state/iteration/group");
    if (forwarding_stop_.load() || forwarding_notification_failed_.load() ||
        atomic_load_u32(&local->return_sync_cancelled))
        throw std::runtime_error("return batch-start barrier cancelled");
    if (forwarding_notification_destinations_.size() !=
        static_cast<std::size_t>(config_.num_gpus_per_node))
        throw std::runtime_error("return batch-start barrier requires every local proxy");

    const auto marker = iteration + 1;
    const auto round = static_cast<uint64_t>(group) + 1;
    const auto previous_iteration = atomic_load_u64(&local->return_sync_iteration);
    const auto previous_group = atomic_load_u64(&local->return_sync_group);
    if (marker < previous_iteration ||
        (marker == previous_iteration && (round < previous_group || round > previous_group + 1)) ||
        (marker > previous_iteration && (round != 1 ||
            (previous_iteration && previous_group != local->return_sync_groups))))
        throw std::runtime_error("return batch-start barrier arrival is stale or skips a group");

    // The gate is called only when this GPU's down-ready prefix covers this
    // group, and after its previous group's return stream has completed.
    // No rows/bytes is still an arrival; no participant retires mid-iteration.
    if (marker != previous_iteration || round != previous_group) {
        atomic_store_u64(&local->return_sync_group, round);
        atomic_store_u64(&local->return_sync_iteration, marker);
    }
    if (return_batch_wait_iteration_ != iteration || return_batch_wait_group_ != group) {
        return_batch_wait_iteration_ = iteration;
        return_batch_wait_group_ = group;
        return_batch_wait_start_ = std::chrono::steady_clock::now();
    }

    bool ready = true;
    int waiting_gpu = -1;
    for (const auto& destination : forwarding_notification_destinations_) {
        const auto* peer = destination.header;
        if (atomic_load_u32(&peer->return_sync_cancelled) || atomic_load_i32(&peer->pid) <= 0)
            throw std::runtime_error("return batch-start barrier cancelled by local GPU " +
                                     std::to_string(destination.gpu_index));
        bool arrived = atomic_load_u32(&peer->return_sync_configured) != 0;
        if (arrived) {
            if (peer->return_sync_groups != local->return_sync_groups ||
                peer->return_sync_width != local->return_sync_width ||
                peer->return_sync_tile != local->return_sync_tile ||
                peer->return_sync_group_tiles != local->return_sync_group_tiles ||
                peer->return_sync_element_bytes != local->return_sync_element_bytes)
                throw std::runtime_error("return batch-start barrier geometry mismatch with local GPU " +
                                         std::to_string(destination.gpu_index));
            const auto peer_iteration = atomic_load_u64(&peer->return_sync_iteration);
            arrived = peer_iteration > marker || (peer_iteration == marker &&
                atomic_load_u64(&peer->return_sync_group) >= round);
        }
        if (!arrived) {
            ready = false;
            if (waiting_gpu < 0) waiting_gpu = destination.gpu_index;
        }
    }
    if (ready) return true;
    if (std::chrono::steady_clock::now() - return_batch_wait_start_ >=
        std::chrono::milliseconds(config_.completion_timeout_ms)) {
        throw std::runtime_error("timed out waiting for return batch-start barrier node=" +
            std::to_string(config_.node_rank) + " iteration=" + std::to_string(iteration) +
            " group=" + std::to_string(group) + " waiting_gpu=" + std::to_string(waiting_gpu));
    }
    // Never wait here: the same receiver must drain forward queues to let
    // slower peers finish their up/down GEMMs and reach this group.
    return false;
}

void Proxy::enqueue_return_group_notification(uint64_t iteration, int group) {
    // Called only after the receiver synchronized all destinations for this
    // group, whose down-ready prefix was already observed. Include self for
    // retained outputs and peers with zero rows: all satisfy the same barrier.
    auto& dispatch = *nvlink_forward_notification_dispatch_;
    {
        std::lock_guard<std::mutex> lock(dispatch.mutex);
        if (nvlink_forward_notification_dispatch_stop_.load())
            throw std::runtime_error("return notification dispatcher has stopped");
        dispatch.returns.emplace_back(iteration, group);
    }
    dispatch.changed.notify_all();
}

void Proxy::dispatch_return_group_notification(uint64_t iteration, int group) {
    for (const auto& destination : forwarding_notification_destinations_) {
        auto* queue = nvlink_forward_notification_queue_for_source(
            destination.header, config_.local_gpu_index, true);
        const auto head = atomic_load_u64(&queue->head);
        // Each queue holds an entire iteration. Waiting for all incoming and
        // outgoing notifications before reuse prevents cross-direction queue
        // backpressure from blocking the forward dispatcher.
        if (head - atomic_load_u64(&queue->tail) >= queue->capacity)
            throw std::runtime_error("return notification queue full: previous iteration was not drained");
        auto* entry = nvlink_forward_notification_entry(destination.header, queue, head, true);
        *entry = {};
        entry->iteration = iteration;
        entry->batch_index = static_cast<uint64_t>(group);
        atomic_thread_fence_release();
        atomic_store_u64(&queue->head, head + 1);
    }
    return_notifications_sent_.fetch_add(1, std::memory_order_release);
}

void Proxy::drain_return_notifications() {
    // Only the forwarding submitter drains these queues. Source/destination
    // identity comes from the queue and its owner, not the message payload.
    if (!nvlink_forward_notification_header_) return;
    for (int peer = 0; peer < config_.num_gpus_per_node; ++peer) {
        auto* queue = nvlink_forward_notification_queue_for_source(
            nvlink_forward_notification_header_, peer, true);
        while (true) {
            const auto tail = atomic_load_u64(&queue->tail);
            if (tail == atomic_load_u64(&queue->head)) break;
            atomic_thread_fence_acquire();
            const auto entry = *nvlink_forward_notification_entry(
                nvlink_forward_notification_header_, queue, tail, true);
            if (entry.batch_index > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("invalid return column group");
            if (!return_group_progress_.consume(peer, entry.iteration, static_cast<int>(entry.batch_index)))
                break; // Next iteration arrived before local preparation.
            atomic_store_u64(&queue->tail, tail + 1);
        }
    }
}

void Proxy::nvlink_forward_notification_dispatch_loop() {
    try {
        if (!nvlink_forward_notification_dispatch_) return;
        if (config_.nvlink_forward_ping_pong_enabled) {
            select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        }
        if (config_.nvlink_forward_preparation_enabled) {
            auto& dispatch = *nvlink_forward_notification_dispatch_;
            uint64_t next_sequence = 0;
            auto ready_lane = [&]() -> int {
                if (!config_.nvlink_forward_ping_pong2_enabled) return -1;
                for (int lane = 0; lane < 2; ++lane) {
                    const auto& q = dispatch.lanes[lane];
                    if (q.count && q.entries[q.tail].submission_sequence == next_sequence) return lane;
                }
                return -1;
            };
            while (true) {
                NvlinkForwardNotificationDispatchState::PreparedEntry entry;
                std::pair<uint64_t, int> returned;
                bool have_return = false;
                {
                    std::unique_lock<std::mutex> lock(dispatch.mutex);
                    while (dispatch.prepared_count == 0 && ready_lane() < 0 && dispatch.returns.empty() &&
                           !nvlink_forward_notification_dispatch_stop_.load() &&
                           !prepared_forwarding_->failed.load()) {
                        dispatch.changed.wait_for(lock, std::chrono::milliseconds(1));
                    }
                    if (prepared_forwarding_->failed.load()) return;
                    const int lane = dispatch.prepared_count ? -1 : ready_lane();
                    if (dispatch.prepared_count == 0 && lane < 0 && dispatch.returns.empty()) {
                        if (dispatch.lanes[0].count || dispatch.lanes[1].count) {
                            throw std::runtime_error("ping-pong2 notification sequence missing at shutdown");
                        }
                        lock.unlock();
                        mark_forward_notification_senders_done();
                        return;
                    }
                    if (!dispatch.returns.empty()) {
                        returned = dispatch.returns.front();
                        dispatch.returns.pop_front();
                        have_return = true;
                    } else if (lane < 0) {
                        entry = dispatch.prepared[dispatch.prepared_tail];
                        dispatch.prepared_tail = (dispatch.prepared_tail + 1) % dispatch.prepared.size();
                        --dispatch.prepared_count;
                    } else {
                        auto& q = dispatch.lanes[lane];
                        entry = q.entries[q.tail];
                        q.tail = (q.tail + 1) % q.entries.size();
                        --q.count;
                        ++next_sequence;
                    }
                }
                dispatch.changed.notify_all();
                if (have_return) {
                    dispatch_return_group_notification(returned.first, returned.second);
                    continue;
                }
                for (std::size_t i = 0; i < entry.count; ++i) {
                    publish_forward_completion_notification(entry.notifications[i]);
                }
            }
        }
        while (true) {
            NvlinkForwardNotificationDispatchState::Entry entry;
            if (forwarding_notification_failed_.load()) return;
            bool have_notification = false;
            {
                std::lock_guard<std::mutex> lock(nvlink_forward_notification_dispatch_->mutex);
                if (!nvlink_forward_notification_dispatch_->pending.empty()) {
                    entry = std::move(nvlink_forward_notification_dispatch_->pending.front());
                    nvlink_forward_notification_dispatch_->pending.pop_front();
                    have_notification = true;
                }
            }

            if (have_notification) {
                // Hold the entire FIFO batch outside the mutex while waiting
                // and publishing. Later batches cannot interleave, including
                // already-completed local-staging batches with no event.
                wait_for_forward_event(entry.event);
                for (const auto& notification : entry.notifications) {
                    publish_forward_completion_notification(notification);
                }
                continue;
            }
            if (nvlink_forward_notification_dispatch_stop_.load()) {
                mark_forward_notification_senders_done();
                return;
            }
            // std::this_thread::sleep_for(std::chrono::microseconds(10));
            cpu_relax();
        }
    } catch (const std::exception& e) {
        set_forwarding_error(e.what());
    }
}

std::string Proxy::format_nvlink_forward_notification_log(
    const NvlinkForwardNotification& notification,
    uint64_t dequeue_timestamp_ns) const {
    std::ostringstream out;
    out << "nvlink_forward_notification"
        << " dequeue_timestamp_ns=" << dequeue_timestamp_ns
        << " local_rank=" << config_.node_rank
        << " recv_gpu=" << config_.local_gpu_index
        << " src_gpu=" << notification.source_gpu
        << " dst_gpu=" << notification.destination_gpu
        << " peer_rank=" << notification.peer_rank
        << " peer_slot=" << notification.peer_slot
        << " iteration=" << notification.iteration
        << " round=" << notification.round_index
        << " batch=" << notification.batch_index
        << " start_token=" << notification.start_token
        << " num_tokens=" << notification.num_tokens
        << " byte_offset=" << notification.byte_offset
        << " bytes=" << notification.bytes
        << " sequence=" << notification.sequence
        << " flags=" << notification.flags;
    return out.str();
}

void Proxy::enqueue_nvlink_forward_notification_log(
    const NvlinkForwardNotification& notification,
    uint64_t dequeue_timestamp_ns) {
    if (!config_.collect_statistics() || !config_.nvlink_forward_notification_log_enabled) return;
    std::lock_guard<std::mutex> lock(nvlink_forward_notification_log_mutex_);
    append_statistic(nvlink_forward_notification_log_queue_,
                     format_nvlink_forward_notification_log(notification, dequeue_timestamp_ns));
}

void Proxy::flush_nvlink_forward_notification_log_queue() {
    if (!config_.collect_statistics() || !config_.nvlink_forward_notification_log_enabled) return;

    std::deque<std::string> messages;
    {
        std::lock_guard<std::mutex> lock(nvlink_forward_notification_log_mutex_);
        messages.swap(nvlink_forward_notification_log_queue_);
    }

    std::filesystem::path path(config_.nvlink_forward_notification_log_dir);
    path /= "nvlink_forward_notifications_rank_" + std::to_string(config_.node_rank) +
        "_gpu_" + std::to_string(config_.local_gpu_index) + ".log";
    if (messages.empty() && std::filesystem::exists(path)) {
        return;
    }

    std::filesystem::create_directories(config_.nvlink_forward_notification_log_dir);
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to open NVLink notification log file: " + path.string());
    }
    while (!messages.empty()) {
        out << messages.front() << '\n';
        messages.pop_front();
    }
    out.close();
    if (!out) {
        throw std::runtime_error("failed to flush NVLink notification log file: " + path.string());
    }
    RDMA_PROXY_LOG_INFO("wrote NVLink notification log local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " entries=", nvlink_forward_notifications_received_.load(),
                        " path=", path.string());
}

void Proxy::drain_nvlink_forward_notification_queue(NvlinkForwardNotificationQueue* queue) {
    if (!queue || !nvlink_forward_notification_header_) return;
    while (true) {
        const auto tail = atomic_load_u64(&queue->tail);
        const auto head = atomic_load_u64(&queue->head);
        // Acquire the incoming head first. Its sender may have observed our
        // receiver-ready arrival since the receiver last checked the mailbox.
        begin_forwarding_round_iteration();
        consume_local_router_input_ready();
        if (tail >= head) return;
        atomic_thread_fence_acquire();
        auto* wire_entry = nvlink_forward_notification_entry(
            nvlink_forward_notification_header_, queue, tail);
        const auto notification = *wire_entry;
        if (notification.destination_gpu != config_.local_gpu_index ||
            notification.source_gpu != queue->source_gpu) {
            throw std::runtime_error(
                "NVLink forwarding notification source/destination identity mismatch");
        }
        if (forwarding_rounds_) {
            // A faster peer may enqueue the next epoch before local reset.
            // Do not feed it to either readiness or the current collector.
            // Use the receiver's installed epoch: the coordinator can publish
            // a new request after begin_forwarding_round_iteration() above.
            if (notification.iteration >= forwarding_rounds_->receiver_epoch) {
                // A staged-only generation can be torn down before its gather
                // scheduler is armed. Drain these records without exposing rows.
                if (forwarding_stop_.load() && (notification.flags & kForwardRoundLocalFlag) &&
                    prepared_forwarding_ && prepared_forwarding_->local_only(notification.iteration + 1)) {
                    atomic_store_u64(&queue->tail, tail + 1);
                    continue;
                }
                return;
            }
            collect_forwarding_round_notification(notification);
        } else if (config_.router_routing_enabled) {
            dispatch_completion(notification.peer_rank, notification.source_gpu, notification.iteration,
                                notification.start_token, notification.num_tokens, true);
        }
        atomic_store_u64(&queue->tail, tail + 1);
        down_ready_trace_.poll();
        const auto dequeue_timestamp_ns = config_.collect_statistics() &&
            (config_.nvlink_forward_notification_log_enabled || config_.nvlink_forward_log_batches) ?
            unix_epoch_nanoseconds_now() : 0;
        nvlink_forward_notifications_received_.fetch_add(1);
        enqueue_nvlink_forward_notification_log(notification, dequeue_timestamp_ns);
        if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
            RDMA_PROXY_LOG_INFO("nvlink_forward_notification_received iteration=", notification.iteration,
                                " dequeue_timestamp_ns=", dequeue_timestamp_ns,
                                " local_rank=", config_.node_rank,
                                " recv_gpu=", config_.local_gpu_index,
                                " src_gpu=", notification.source_gpu,
                                " peer_rank=", notification.peer_rank,
                                " batch=", notification.batch_index,
                                " start_token=", notification.start_token,
                                " tokens=", notification.num_tokens,
                                " byte_offset=", notification.byte_offset,
                                " bytes=", notification.bytes,
                                " sequence=", notification.sequence);
        }
    }
}

void Proxy::nvlink_forward_notification_loop() {
    try {
        if (!nvlink_forward_notification_header_) return;
        select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        bool stopping = false;
        auto stop_deadline = std::chrono::steady_clock::time_point{};
        while (true) {
            // Failed prepared batches cannot publish a successful drain marker.
            // Do not wait a full receiver timeout for their abandoned records.
            if (forwarding_notification_failed_.load()) {
                if (forwarding_rounds_) forwarding_rounds_->collector->cancel();
                return;
            }
            begin_forwarding_round_iteration();
            bool progressed = consume_local_router_input_ready();
            auto* base = reinterpret_cast<char*>(nvlink_forward_notification_header_);
            for (std::size_t i = 0; i < nvlink_forward_notification_header_->num_gpus_per_node; ++i) {
                auto* queue = reinterpret_cast<NvlinkForwardNotificationQueue*>(
                    base + nvlink_forward_notification_header_->header_bytes +
                    i * nvlink_forward_notification_header_->queue_bytes);
                const auto before = atomic_load_u64(&queue->tail);
                drain_nvlink_forward_notification_queue(queue);
                progressed = progressed || atomic_load_u64(&queue->tail) != before;
            }
            // Interleave observations with publication; after input draining this
            // same receiver continues polling without waiting for a CPU handoff.
            down_ready_trace_.poll();
            if (!progressed) {
                // std::this_thread::sleep_for(std::chrono::microseconds(10));
                cpu_relax();
            }
            if (nvlink_forward_notification_receiver_stop_.load()) {
                if (!stopping) {
                    stopping = true;
                    stop_deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(config_.completion_timeout_ms);
                }
                if (nvlink_forward_notification_queues_complete() && forwarding_rounds_ &&
                    forwarding_rounds_->collector->active() && !forwarding_rounds_->collector->complete()) {
                    forwarding_rounds_->collector->cancel();
                    // A prepared-only generation can end here without ever releasing peer transport.
                    const auto epoch = forwarding_rounds_->receiver_epoch;
                    if (!prepared_forwarding_ || !prepared_forwarding_->local_only(epoch))
                        throw std::runtime_error("shutdown with incomplete forwarding rounds");
                }
                if (nvlink_forward_notification_queues_complete() &&
                    (!forwarding_rounds_ || !forwarding_rounds_->collector->active() ||
                     forwarding_rounds_->collector->complete()) &&
                    local_router_input_early_ready_requested_.load(std::memory_order_acquire) ==
                        local_router_input_early_ready_completed_.load(std::memory_order_acquire)) {
                    return;
                }
                if (std::chrono::steady_clock::now() >= stop_deadline) {
                    throw std::runtime_error(
                        "timed out waiting for inbound NVLink notification queues to drain");
                }
            }
        }
    } catch (const std::exception& e) {
        if (forwarding_rounds_) forwarding_rounds_->collector->cancel();
        set_forwarding_error(e.what());
    }
}

Proxy::ForwardTransfer Proxy::prepare_forward_transfer(uint64_t iteration, bool early) {
    if (early && early_forward_stop_) throw std::runtime_error("benchmark forward transfer cancelled");
    if (!is_backward_epoch(iteration) && has_split_benchmark_route(route_iteration(iteration))) {
        ScopedPreparedRange range(config_.nvlink_forward_prepared_nvtx_enabled, "router/prepare_peer_transport");
        if (!peers_.empty()) install_benchmark_peer_tables(build_benchmark_peer_tables(route_iteration(iteration)));
        if (forwarding_rounds_ && !config_.nvlink_forward_local_staging_prepared_enabled)
            forwarding_round_requested_.store(iteration + 1, std::memory_order_release);
    }
    auto transfer = build_transfer(iteration);
    if (!receive_epoch_) synchronize_iteration_start(iteration, early);
    if (config_.router_local_input_early_ready_enabled)
        transfer.start = statistics_time();
    if (early) {
        // The split benchmark route has exactly one same-index peer. The QPs
        // own their descriptors from here, even if Python has not released staging.
        std::lock_guard<std::mutex> lock(early_forward_mutex_);
        if (early_forward_stop_) throw std::runtime_error("benchmark forward transfer cancelled");
        transfer.dispatchers[0] = enqueue_chunks(peers_[0], cuda_buffers_.peer_buffers()[0],
                                                 std::move(transfer.chunks[0]), iteration);
    }
    return transfer;
}

Proxy::ForwardTransfer Proxy::build_transfer(uint64_t iteration) {
    ForwardTransfer transfer;
    transfer.chunks.reserve(peers_.size());
    transfer.dispatchers.resize(peers_.size());
    for (const auto& peer : peers_) {
        transfer.chunks.push_back(make_chunks(peer.peer_rank));
        if (config_.collect_statistics())
            for (const auto& chunk : transfer.chunks.back()) transfer.total_bytes += chunk.length_bytes;
    }
    fill_iteration_send_buffers(iteration);
    if (receive_epoch_) {
        if (receive_epoch_->number != iteration || receive_epoch_->baselines.size() != peers_.size())
            throw std::runtime_error("payload does not match the armed receive epoch");
        transfer.baselines = std::move(receive_epoch_->baselines);
        // At arm time all chunk counts were zero. Sampling them now would
        // subtract early completions from this iteration, including markers.
        for (std::size_t p = 0; p < peers_.size(); ++p)
            for (auto& baseline : transfer.baselines[p])
                baseline.immediate_counts.resize(peers_[p].receive_chunks.size(), 0);
    } else {
        transfer.baselines.reserve(peers_.size());
        for (const auto& peer : peers_)
            transfer.baselines.push_back(capture_baselines(peer, peer.receive_chunks));
    }
    return transfer;
}

void Proxy::run_iteration(uint64_t iteration) {
    const bool local_input_requested = !is_backward_epoch(iteration) && has_split_benchmark_route(route_iteration(iteration));
    const bool early = early_forward_result_.valid();
    auto transfer = backward_transfer_ ? std::move(*backward_transfer_) :
        early ? early_forward_result_.get() : prepare_forward_transfer(iteration, false);
    backward_transfer_.reset();
    split_benchmark_receive_.transport_pending = false;
    if (early && !receive_epoch_) {
        // The earlier barrier armed the NIC. All local schedulers must also
        // have reset before ordinary forwarding or a remote prefix is released.
        synchronize_local_iteration_phase("iteration_start", iteration);
    }
    if (config_.router_dynamic_routing_enabled) dynamic_payload_active_.store(true);
    if (config_.router_local_input_early_ready_enabled && !local_input_requested)
        request_local_router_input_ready(iteration);
    enqueue_empty_forwarding_phases(iteration);
    if (prepared_forwarding_) {
        prepared_forwarding_->active_iteration.store(iteration + 1);
        prepared_forwarding_->changed.notify_all();
    }

    // Retain the existing timing boundary when early readiness is disabled.
    if (!config_.router_local_input_early_ready_enabled)
        transfer.start = statistics_time();
    auto& dispatchers = transfer.dispatchers;
    const auto& baselines = transfer.baselines;
    const auto enqueue = [&](std::size_t i) {
        if (!dispatchers[i])
            dispatchers[i] = enqueue_chunks(peers_[i], cuda_buffers_.peer_buffers()[i],
                                            std::move(transfer.chunks[i]), iteration);
    };
    std::vector<std::size_t> sequential_order;
    if (config_.sequential_peer_transfers) {
        sequential_order = sequential_peer_order();
        if (config_.local_forwarding_rdma_overlap_enabled &&
            !sequential_order.empty()) {
            enqueue(sequential_order.front());
        }
    }

    // The local x3 staging buffer has no CQ/immediate readiness source. Drain
    // it before permitting ordinary remote-node forwarding. In the opt-in
    // overlap mode, the first sequential remote transfer was primed above and
    // can progress independently while this local source is drained.
    if (!config_.nvlink_forward_local_staging_prepared_enabled) {
        process_local_router_forwarding_iteration(iteration);
    } else if (!config_.local_forwarding_rdma_overlap_enabled) {
        // Preserve the non-overlap contract: local copies retire before RDMA starts.
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(config_.completion_timeout_ms);
        while (local_router_forwarding_completed_iterations_.load() < iteration + 1) {
            check_forwarding_error();
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("timed out waiting for prepared local forwarding");
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }
    if (config_.sequential_peer_transfers) {
        for (const auto peer_index : sequential_order) {
            enqueue(peer_index);
            wait_for_outgoing_transfer(peers_[peer_index], baselines[peer_index], dispatchers[peer_index]);
        }
        for (std::size_t i = 0; i < peers_.size(); ++i) {
            wait_for_iteration(peers_[i], baselines[i], dispatchers[i]);
        }
    } else {
        for (std::size_t i = 0; i < peers_.size(); ++i) {
            enqueue(i);
        }
        for (std::size_t i = 0; i < peers_.size(); ++i) {
            wait_for_iteration(peers_[i], baselines[i], dispatchers[i]);
        }
    }

    // All peer QPs have completed their send/receive markers. Exclude the
    // remaining NVLink forwarding tail from RDMA throughput, but still drain
    // forwarding before validation or any next-iteration buffer reuse.
    const auto end = statistics_time();
    wait_for_forwarding_iteration(iteration);

    std::vector<IterationAssignment> assignments;
    assignments.reserve(dispatchers.size());
    for (const auto& dispatcher : dispatchers) {
        assignments.push_back(dispatcher->assignment());
    }

    std::size_t verification_errors = 0;
    for (std::size_t i = 0; i < peers_.size(); ++i) {
        verification_errors += verify_immediates(
            peers_[i], peers_[i].receive_chunks, baselines[i], assignments[i], iteration);
    }
    const auto validation_errors = validate_received_data(iteration);

    if (config_.collect_statistics()) {
        const auto seconds = std::chrono::duration<double>(end - transfer.start).count();
        report_iteration(iteration, transfer.start, seconds, transfer.total_bytes, baselines, assignments,
                         verification_errors, validation_errors);
    }
    if (verification_errors != 0) {
        if (receive_epoch_) throw std::runtime_error("unexpected chunk count in receive epoch");
        RDMA_PROXY_LOG_WARN("iteration=", iteration,
                            " observed ", verification_errors,
                            " missing/extra data immediate completion count(s); payload validation decides pass/fail");
    }
    if (validation_errors != 0) {
        throw std::runtime_error("iteration " + std::to_string(iteration) +
                                 " completed with " + std::to_string(validation_errors) +
                                 " payload validation errors");
    }
    if (receive_epoch_) arm_receive_epoch(iteration + 1);
}

void Proxy::fill_iteration_send_buffers(uint64_t iteration) {
    if (!config_.fill_test_data) return;
    if (config_.router_routing_enabled) {
        cuda_buffers_.fill_router_test_pattern(config_.node_rank, iteration);
        return;
    }
    for (const auto& buffers : cuda_buffers_.peer_buffers()) {
        cuda_buffers_.fill_test_pattern(buffers.peer_rank, config_.node_rank, buffers.peer_rank, iteration);
    }
}

void Proxy::synchronize_iteration_start(uint64_t iteration, bool transport_only) const {
    synchronize_iteration_phase(is_backward_epoch(iteration) ? "backward_start" : "iteration_start", iteration, transport_only);
}

void Proxy::synchronize_iteration(uint64_t iteration) const {
    synchronize_iteration_phase("iteration_done", iteration);
}

bool Proxy::local_iteration_done_enabled() const {
    return config_.num_gpus_per_node > 1 &&
           (config_.local_iteration_sync_enabled || config_.router_dynamic_routing_enabled);
}

void Proxy::synchronize_iteration_phase(const std::string& phase, uint64_t iteration, bool transport_only) const {
    if (peers_.empty()) {
        synchronize_local_iteration_phase(phase, iteration, transport_only);
        return;
    }
    const auto started = std::chrono::steady_clock::now();
    const auto peer_phase = config_.router_delayed_backward_enabled
        ? phase + " route=" + std::to_string(route_iteration(iteration)) : phase;
    exchange_peer_phase(peer_phase, iteration, transport_only ? &early_forward_stop_ : nullptr);
    const auto peer_ready = std::chrono::steady_clock::now();
    synchronize_local_iteration_phase(phase, iteration, transport_only);
    const auto local_ready = std::chrono::steady_clock::now();
    RDMA_PROXY_LOG_INFO("iteration=", iteration, " phase=", phase,
                        " peer_wait_us=", std::chrono::duration_cast<std::chrono::microseconds>(peer_ready - started).count(),
                        " local_wait_us=", std::chrono::duration_cast<std::chrono::microseconds>(local_ready - peer_ready).count());
}

void Proxy::exchange_peer_phase(const std::string& phase, uint64_t iteration,
                                const std::atomic<bool>* cancelled) const {
    const auto marker = [&](int rank, int gpu) {
        return phase + " rank=" + std::to_string(rank) + " gpu=" + std::to_string(gpu) +
               " iteration=" + std::to_string(iteration);
    };
    const auto local = marker(config_.node_rank, config_.local_gpu_index);
    for (const auto& peer : peers_) {
        std::string remote;
        if (peer.iteration_control) {
            remote = peer.iteration_control->exchange(local, config_.completion_timeout_ms, cancelled);
        } else {
            const auto address = std::find_if(config_.peers.begin(), config_.peers.end(), [&](const PeerAddress& p) {
                return p.node_rank == peer.peer_rank;
            });
            if (address == config_.peers.end())
                throw std::runtime_error("cannot synchronize unknown peer rank " + std::to_string(peer.peer_rank));
            remote = connection_manager_.exchange_control_message(*address, local, config_.completion_timeout_ms);
        }
        const auto expected = marker(peer.peer_rank, peer.remote_gpu_index);
        if (remote != expected && !(config_.mock_mode && remote == local)) {
            if (peer.iteration_control) peer.iteration_control->close();
            throw std::runtime_error("expected peer marker '" + expected + "', received '" + remote + "'");
        }
    }
}

bool Proxy::needs_local_payload_start_barrier() const {
    if (config_.local_iteration_sync_enabled || config_.router_dynamic_routing_enabled) return true;
    // In the legacy router path, without a local batch barrier a faster GPU
    // can send next-iteration notifications before a destination resets its
    // scheduler. The drain protects old records, the start gate new records.
    return config_.num_iterations != 1 && config_.router_routing_enabled &&
        config_.nvlink_forward_completion_notifications_enabled &&
        !config_.nvlink_forward_preparation_enabled && !config_.nvlink_forward_local_batch_sync_enabled;
}

void Proxy::synchronize_local_iteration_phase(const std::string& phase, uint64_t iteration, bool transport_only) const {
    const bool start = phase == "iteration_start" || phase == "backward_start";
    const bool required = start
        ? config_.num_gpus_per_node > 1 && needs_local_payload_start_barrier()
        : local_iteration_done_enabled();
    if (!required) return;
    if (!local_iteration_sync_header_) {
        throw std::runtime_error("local iteration shared memory is not initialized");
    }

    // Each forward ID has one start/done pair in each direction. A rank selecting
    // another context must not satisfy this barrier at the same transport epoch.
    const uint64_t marker = config_.router_delayed_backward_enabled
        ? 2 * route_iteration(iteration) + 1 + is_backward_epoch(iteration) : iteration + 1;
    uint64_t Proxy::LocalIterationSyncSlot::* marker_field = nullptr;
    if (start) {
        marker_field = &LocalIterationSyncSlot::iteration_start;
    } else if (phase == "iteration_done" || phase == "forward_done") {
        marker_field = &LocalIterationSyncSlot::iteration_done;
    } else {
        throw std::runtime_error("unknown local iteration synchronization phase: " + phase);
    }

    auto* local_slot = local_iteration_sync_slot(config_.local_gpu_index);
    atomic_store_i32(&local_slot->gpu_index, config_.local_gpu_index);
    atomic_store_i32(&local_slot->pid, current_process_id());
    atomic_store_u64(&(local_slot->*marker_field), transport_only ? marker | kTransportOnlyStart : marker);

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    std::vector<std::string> waiting_reasons(static_cast<std::size_t>(config_.num_gpus_per_node));
    RDMA_PROXY_LOG_DEBUG("iteration=", iteration,
                         " waiting for local shared-memory ", phase,
                         " barrier local_rank=", config_.node_rank,
                         " local_gpu=", config_.local_gpu_index,
                         " gpus=", config_.num_gpus_per_node);

    while (true) {
        if (early_forward_stop_) throw std::runtime_error("local iteration synchronization cancelled");
        bool complete = true;
        for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
            const auto* slot = local_iteration_sync_slot(gpu);
            const auto pid = atomic_load_i32(&slot->pid);
            const auto slot_gpu = atomic_load_i32(&slot->gpu_index);
            const auto slot_marker = atomic_load_u64(&(slot->*marker_field));
            auto& reason = waiting_reasons[static_cast<std::size_t>(gpu)];
            if (pid <= 0) {
                reason = "missing";
                complete = false;
            } else if (slot_gpu != gpu) {
                reason = "metadata mismatch";
                complete = false;
            } else if (slot_marker != marker && !(transport_only && slot_marker == (marker | kTransportOnlyStart))) {
                reason = process_is_alive(pid) ?
                    "waiting marker=" + std::to_string(slot_marker) :
                    "process not alive";
                complete = false;
            } else {
                reason.clear();
            }
        }
        if (complete) {
            RDMA_PROXY_LOG_DEBUG("iteration=", iteration,
                                 " local shared-memory ", phase,
                                 " barrier complete local_rank=", config_.node_rank,
                                 " local_gpu=", config_.local_gpu_index);
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for local shared-memory " << phase
                << " barrier iteration=" << iteration
                << " local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " shm_name=" << local_iteration_sync_name_;
            for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
                const auto& reason = waiting_reasons[static_cast<std::size_t>(gpu)];
                if (!reason.empty()) out << " gpu" << gpu << "=" << reason;
            }
            throw std::runtime_error(out.str());
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

std::size_t Proxy::synchronize_prepared_nvlink_batch_start(
    LocalNvlinkBatchSyncPhase phase, uint64_t iteration,
    uint64_t batch_round, std::size_t batch_chunks, int lane,
    ForwardPaddingBytes* padding, bool compute_padding) const {
    const auto phase_index = lane < 0 ? static_cast<std::size_t>(phase) : 2 + lane;
    const auto marker = iteration + 1;
    auto* local = local_iteration_sync_slot(config_.local_gpu_index);
    auto& arrival = local->prepared_arrivals[phase_index];
    const bool reusing_padding_record = lane < 0 ? batch_round > 2 : batch_round > 1;
    const auto padding_record = [&](LocalIterationSyncSlot* slot) -> LocalForwardPaddingSlot::Round& {
        const auto index = lane < 0 ? (batch_round - 1) % 2 : static_cast<uint64_t>(lane);
        return reinterpret_cast<LocalForwardPaddingSlot*>(slot + 1)->rounds[static_cast<std::size_t>(phase)][index];
    };
    const bool diagnostics = RDMA_PROXY_HAVE_CUDA && config_.nvlink_forward_prepared_nvtx_enabled;
    uint64_t error_lock_acquire_ns = 0;
#if RDMA_PROXY_HAVE_CUDA
    // Format before publishing so there is no formatting between the arrival
    // stores and the marker. Both phases can use the same iteration/round.
    char arrival_label[256];
    if (diagnostics) {
        std::snprintf(arrival_label, sizeof(arrival_label),
            "nvlink_prepared/barrier_arrival_published node=%d gpu=%d phase=%s%s iteration=%llu round=%llu",
            config_.node_rank, config_.local_gpu_index,
            phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ? "local" : "remote",
            lane < 0 ? "" : lane == 0 ? " lane=A" : " lane=B",
            static_cast<unsigned long long>(iteration),
            static_cast<unsigned long long>(batch_round));
    }
#endif
    // Publish the round before the iteration. Acquiring a new iteration then
    // guarantees that its first round is visible. Within an iteration rounds
    // only increase; a later iteration also proves arrival at every old round.
    {
        ScopedPreparedRange publication(diagnostics, "nvlink_prepared/barrier_publish_arrival");
        if (padding) {
            // Entering R+2 requires passing the R+1 barrier. Every participant
            // has then read R or retired, including with ordered ping-pong lanes.
            // The iteration drain protects reuse across iterations.
            auto& record = padding_record(local);
            record.bytes = *padding;
            atomic_store_u64(&record.epoch, marker);
        }
        atomic_store_u64(&arrival.round, batch_round);
        atomic_store_u64(&arrival.iteration, marker);
#if RDMA_PROXY_HAVE_CUDA
        if (diagnostics) nvtxMarkA(arrival_label);
#endif
    }

    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    uint64_t polls = 0;
    while (true) {
        if (config_.nvlink_forward_ping_pong2_enabled) {
            // Failure publication is atomic; successful polls never take the stats/error mutex.
            if (prepared_forwarding_ && prepared_forwarding_->failed.load(std::memory_order_acquire)) {
                check_forwarding_error();
            }
        } else if (diagnostics) {
            // Same lock and error semantics as check_forwarding_error(). Time
            // acquisition only; do not emit NVTX events in this polling loop.
            const auto lock_start = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(forwarding_mutex_);
            const auto lock_acquired = std::chrono::steady_clock::now();
            error_lock_acquire_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    lock_acquired - lock_start).count());
            if (!forwarding_error_.empty()) {
                throw std::runtime_error("NVLink forwarding failed: " + forwarding_error_);
            }
        } else {
            check_forwarding_error();
        }
        if (forwarding_stop_.load()) {
            if (phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging &&
                prepared_forwarding_ && prepared_forwarding_->local_only(marker))
                return 0;
            throw std::runtime_error("prepared batch barrier cancelled");
        }
        bool complete = true;
        for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
            const auto* slot = local_iteration_sync_slot(gpu);
            if (atomic_load_i32(&slot->pid) <= 0 || atomic_load_i32(&slot->gpu_index) != gpu) {
                complete = false;
                break;
            }
            const auto completed = phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
                &slot->nvlink_local_staging_completed_iteration :
                &slot->nvlink_remote_forward_completed_iteration;
            if (atomic_load_u64(completed) >= marker) continue;
            const auto& peer_arrival = slot->prepared_arrivals[phase_index];
            const auto ready_iteration = atomic_load_u64(&peer_arrival.iteration);
            if (ready_iteration > marker) continue;
            if (ready_iteration == marker &&
                atomic_load_u64(&peer_arrival.round) >= batch_round) continue;
            complete = false;
            break;
        }
        if (complete) {
            if (padding && compute_padding) {
                auto maxima = *padding;
                for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
                    auto* peer = local_iteration_sync_slot(gpu);
                    const auto& record = padding_record(peer);
                    // Include peers that finished this round. A peer that retired
                    // earlier can still have R-2's sizes in the same record.
                    if (atomic_load_u64(&record.epoch) != marker ||
                        (reusing_padding_record &&
                         atomic_load_u64(&peer->prepared_arrivals[phase_index].round) < batch_round)) continue;
                    for (int d = 0; d < config_.num_gpus_per_node - 2; ++d)
                        maxima[d] = std::max(maxima[d], record.bytes[d]);
                }
                for (int d = 0; d < config_.num_gpus_per_node - 2; ++d)
                    (*padding)[d] = maxima[d] - (*padding)[d];
            }
#if RDMA_PROXY_HAVE_CUDA
            if (diagnostics) {
                char summary[384];
                std::snprintf(summary, sizeof(summary),
                    "nvlink_prepared/barrier_exit node=%d gpu=%d phase=%s%s iteration=%llu round=%llu polls=%llu error_lock_acquire_ns=%llu",
                    config_.node_rank, config_.local_gpu_index,
                    phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ? "local" : "remote",
                    lane < 0 ? "" : lane == 0 ? " lane=A" : " lane=B",
                    static_cast<unsigned long long>(iteration),
                    static_cast<unsigned long long>(batch_round),
                    static_cast<unsigned long long>(polls + 1),
                    static_cast<unsigned long long>(error_lock_acquire_ns));
                nvtxMarkA(summary);
            }
#endif
            return batch_chunks;
        }
        if ((++polls & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for prepared NVLink batch-start barrier"
                << " iteration=" << iteration
                << " phase=" << (phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
                    "local-input-staging" : "remote-forwarding")
                << " lane=" << lane << " round=" << batch_round << " local_gpu=" << config_.local_gpu_index
                << " shm_name=" << local_iteration_sync_name_;
            throw std::runtime_error(out.str());
        }
        cpu_relax();
    }
}

std::size_t Proxy::synchronize_local_nvlink_batch_start(
    LocalNvlinkBatchSyncPhase phase,
    uint64_t iteration,
    std::size_t batch_index_in_iteration,
    uint64_t batch_round,
    std::size_t available_batch_chunks) const {
    if (!config_.nvlink_forward_local_batch_sync_enabled || config_.num_gpus_per_node <= 1) {
        return available_batch_chunks;
    }
    if (!local_iteration_sync_header_) {
        throw std::runtime_error("local shared memory is not initialized for NVLink batch synchronization");
    }
    if (config_.nvlink_forward_preparation_enabled) {
        return synchronize_prepared_nvlink_batch_start(
            phase, iteration, batch_round, available_batch_chunks);
    }

    auto* local_slot = local_iteration_sync_slot(config_.local_gpu_index);
    const uint64_t iteration_marker = iteration + 1;
    const uint64_t phase_marker = static_cast<uint64_t>(phase) + 1;
    const char* phase_name = phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
        "local-input-staging" : "remote-forwarding";
    const auto completed_iteration_for_slot = [&](const LocalIterationSyncSlot* slot) {
        return phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
            atomic_load_u64(&slot->nvlink_local_staging_completed_iteration) :
            atomic_load_u64(&slot->nvlink_remote_forward_completed_iteration);
    };
    atomic_store_i32(&local_slot->gpu_index, config_.local_gpu_index);
    atomic_store_i32(&local_slot->pid, current_process_id());
    atomic_store_u64(&local_slot->nvlink_forward_batch_chunks,
                     static_cast<uint64_t>(available_batch_chunks));
    atomic_store_u64(&local_slot->nvlink_forward_batch_round, batch_round);
    atomic_store_u64(&local_slot->nvlink_forward_batch_phase, phase_marker);
    atomic_store_u64(&local_slot->nvlink_forward_batch_iteration, iteration_marker);

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    RDMA_PROXY_LOG_DEBUG("iteration=", iteration,
                         " waiting for local NVLink forwarding batch-start barrier"
                         " local_rank=", config_.node_rank,
                         " local_gpu=", config_.local_gpu_index,
                         " phase=", phase_name,
                         " batch=", batch_index_in_iteration,
                         " round=", batch_round,
                         " chunks=", available_batch_chunks,
                         " gpus=", config_.num_gpus_per_node);

    uint64_t poll_count = 0;
    std::size_t selected_batch_chunks = 0;
    while (true) {
        if (config_.nvlink_forward_preparation_enabled) {
            check_forwarding_error();
            if (forwarding_stop_.load()) throw std::runtime_error("prepared batch barrier cancelled");
        }
        bool complete = true;
        std::size_t min_batch_chunks = std::numeric_limits<std::size_t>::max();
        std::size_t active_proxies = 0;
        for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
            const auto* slot = local_iteration_sync_slot(gpu);
            const auto pid = atomic_load_i32(&slot->pid);
            const auto slot_gpu = atomic_load_i32(&slot->gpu_index);
            if (pid <= 0 || slot_gpu != gpu) {
                complete = false;
                break;
            }
            const auto completed_iteration = completed_iteration_for_slot(slot);
            if (completed_iteration >= iteration_marker) {
                continue;
            }
            const auto ready_iteration =
                atomic_load_u64(&slot->nvlink_forward_batch_iteration);
            const auto ready_phase =
                atomic_load_u64(&slot->nvlink_forward_batch_phase);
            const auto ready_round =
                atomic_load_u64(&slot->nvlink_forward_batch_round);
            if (ready_iteration != iteration_marker ||
                ready_phase != phase_marker ||
                ready_round < batch_round) {
                complete = false;
                break;
            }
            if (!config_.nvlink_forward_preparation_enabled) {
                const auto slot_chunks = static_cast<std::size_t>(
                    atomic_load_u64(&slot->nvlink_forward_batch_chunks));
                min_batch_chunks = std::min(min_batch_chunks, slot_chunks);
            }
            ++active_proxies;
        }
        if (complete) {
            if (active_proxies == 0) {
                throw std::runtime_error(
                    "local NVLink forwarding batch barrier has no active proxies");
            }
            selected_batch_chunks = config_.nvlink_forward_preparation_enabled ?
                available_batch_chunks : min_batch_chunks;
            atomic_store_u64(&local_slot->nvlink_forward_batch_selected_chunks,
                             static_cast<uint64_t>(selected_batch_chunks));
            atomic_store_u64(&local_slot->nvlink_forward_batch_selected_round, batch_round);
            atomic_store_u64(&local_slot->nvlink_forward_batch_selected_phase, phase_marker);
            atomic_store_u64(
                &local_slot->nvlink_forward_batch_selected_iteration,
                iteration_marker);
            break;
        }

        ++poll_count;
        if ((poll_count & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for local NVLink forwarding batch-start barrier"
                << " iteration=" << iteration
                << " phase=" << phase_name
                << " batch=" << batch_index_in_iteration
                << " round=" << batch_round
                << " local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " shm_name=" << local_iteration_sync_name_;
            for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
                const auto* slot = local_iteration_sync_slot(gpu);
                const auto pid = atomic_load_i32(&slot->pid);
                const auto slot_gpu = atomic_load_i32(&slot->gpu_index);
                if (pid <= 0) {
                    out << " gpu" << gpu << "=missing";
                } else if (slot_gpu != gpu) {
                    out << " gpu" << gpu << "=metadata mismatch";
                } else {
                    const auto completed_iteration = completed_iteration_for_slot(slot);
                    const auto ready_iteration =
                        atomic_load_u64(&slot->nvlink_forward_batch_iteration);
                    const auto ready_phase =
                        atomic_load_u64(&slot->nvlink_forward_batch_phase);
                    const auto ready_round =
                        atomic_load_u64(&slot->nvlink_forward_batch_round);
                    if (completed_iteration < iteration_marker &&
                        (ready_iteration != iteration_marker ||
                         ready_phase != phase_marker ||
                         ready_round < batch_round)) {
                        out << " gpu" << gpu << "="
                            << (process_is_alive(pid) ? "waiting" : "process not alive")
                            << " completed_iteration=" << completed_iteration
                            << " ready_iteration=" << ready_iteration
                            << " ready_phase=" << ready_phase
                            << " ready_round=" << ready_round;
                    }
                }
            }
            throw std::runtime_error(out.str());
        }
        cpu_relax();
    }

    poll_count = 0;
    while (true) {
        if (config_.nvlink_forward_preparation_enabled) {
            check_forwarding_error();
            if (forwarding_stop_.load()) throw std::runtime_error("prepared batch barrier cancelled");
        }
        bool complete = true;
        for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
            const auto* slot = local_iteration_sync_slot(gpu);
            const auto pid = atomic_load_i32(&slot->pid);
            const auto slot_gpu = atomic_load_i32(&slot->gpu_index);
            if (pid <= 0 || slot_gpu != gpu) {
                complete = false;
                break;
            }
            const auto completed_iteration = completed_iteration_for_slot(slot);
            if (completed_iteration >= iteration_marker) {
                continue;
            }
            const auto selected_iteration =
                atomic_load_u64(&slot->nvlink_forward_batch_selected_iteration);
            const auto selected_phase =
                atomic_load_u64(&slot->nvlink_forward_batch_selected_phase);
            const auto selected_round =
                atomic_load_u64(&slot->nvlink_forward_batch_selected_round);
            if (selected_iteration != iteration_marker ||
                selected_phase != phase_marker ||
                selected_round < batch_round) {
                complete = false;
                break;
            }
        }
        if (complete) {
            RDMA_PROXY_LOG_DEBUG("iteration=", iteration,
                                 " local NVLink forwarding batch-start barrier complete"
                                 " local_rank=", config_.node_rank,
                                 " local_gpu=", config_.local_gpu_index,
                                 " phase=", phase_name,
                                 " batch=", batch_index_in_iteration,
                                 " round=", batch_round,
                                 " selected_chunks=", selected_batch_chunks);
            return selected_batch_chunks;
        }

        ++poll_count;
        if ((poll_count & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for local NVLink forwarding batch-selected barrier"
                << " iteration=" << iteration
                << " phase=" << phase_name
                << " batch=" << batch_index_in_iteration
                << " round=" << batch_round
                << " local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " shm_name=" << local_iteration_sync_name_;
            for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
                const auto* slot = local_iteration_sync_slot(gpu);
                const auto pid = atomic_load_i32(&slot->pid);
                const auto slot_gpu = atomic_load_i32(&slot->gpu_index);
                if (pid <= 0) {
                    out << " gpu" << gpu << "=missing";
                } else if (slot_gpu != gpu) {
                    out << " gpu" << gpu << "=metadata mismatch";
                } else {
                    const auto completed_iteration = completed_iteration_for_slot(slot);
                    const auto selected_iteration =
                        atomic_load_u64(&slot->nvlink_forward_batch_selected_iteration);
                    const auto selected_phase =
                        atomic_load_u64(&slot->nvlink_forward_batch_selected_phase);
                    const auto selected_round =
                        atomic_load_u64(&slot->nvlink_forward_batch_selected_round);
                    if (completed_iteration < iteration_marker &&
                        (selected_iteration != iteration_marker ||
                         selected_phase != phase_marker ||
                         selected_round < batch_round)) {
                        out << " gpu" << gpu << "="
                            << (process_is_alive(pid) ? "waiting" : "process not alive")
                            << " completed_iteration=" << completed_iteration
                            << " selected_iteration=" << selected_iteration
                            << " selected_phase=" << selected_phase
                            << " selected_round=" << selected_round;
                    }
                }
            }
            throw std::runtime_error(out.str());
        }
        cpu_relax();
    }
}

void Proxy::mark_local_nvlink_batch_phase_complete(
    LocalNvlinkBatchSyncPhase phase,
    uint64_t iteration) const {
    if (!config_.nvlink_forward_local_batch_sync_enabled ||
        config_.num_gpus_per_node <= 1) {
        return;
    }
    if (!local_iteration_sync_header_) {
        throw std::runtime_error(
            "local shared memory is not initialized for NVLink batch synchronization");
    }

    auto* local_slot = local_iteration_sync_slot(config_.local_gpu_index);
    atomic_store_i32(&local_slot->gpu_index, config_.local_gpu_index);
    atomic_store_i32(&local_slot->pid, current_process_id());
    auto* completed_iteration =
        phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
        &local_slot->nvlink_local_staging_completed_iteration :
        &local_slot->nvlink_remote_forward_completed_iteration;
    atomic_store_u64(completed_iteration, iteration + 1);
    const char* phase_name = phase == LocalNvlinkBatchSyncPhase::kLocalInputStaging ?
        "local-input-staging" : "remote-forwarding";
    RDMA_PROXY_LOG_DEBUG(
        "iteration=", iteration,
        " phase=", phase_name,
        " retired from local NVLink batch barriers local_rank=",
        config_.node_rank,
        " local_gpu=", config_.local_gpu_index);
}

std::vector<ChunkDescriptor> Proxy::make_chunks(int peer_rank) const {
    if (config_.router_routing_enabled) {
        if (peer_rank < 0) {
            throw std::runtime_error("router chunk construction requires a peer node rank");
        }
        return compute_chunks_from_token_index_view(
            active_routing().token_indices_view(peer_rank),
            config_.token_dimension,
            dtype_size(config_.dtype),
            config_.tokens_per_chunk,
            config_.num_qps_per_peer);
    }
    return compute_chunks(
        config_.num_tokens,
        config_.token_dimension,
        dtype_size(config_.dtype),
        config_.tokens_per_chunk,
        config_.num_qps_per_peer,
        effective_rdma_discontinuous_token_payload_enabled(config_));
}

std::vector<std::size_t> Proxy::sequential_peer_order() const {
    std::vector<std::size_t> order;
    order.reserve(peers_.size());
    for (int offset = 1; offset < config_.num_nodes; ++offset) {
        const int target_rank = (config_.node_rank + offset) % config_.num_nodes;
        const auto it = std::find_if(peers_.begin(), peers_.end(), [&](const PeerState& peer) {
            return peer.peer_rank == target_rank;
        });
        if (it == peers_.end()) {
            throw std::runtime_error(
                "sequential peer transfer order cannot find peer rank " + std::to_string(target_rank));
        }
        order.push_back(static_cast<std::size_t>(std::distance(peers_.begin(), it)));
    }
    return order;
}

std::vector<Proxy::QPCompletionBaseline> Proxy::capture_baselines(
    const PeerState& peer,
    const std::vector<ChunkDescriptor>& chunks) const {
    std::vector<QPCompletionBaseline> baselines(peer.workers.size());
    for (std::size_t q = 0; q < peer.workers.size(); ++q) {
        const auto& worker = peer.workers[q];
        auto& baseline = baselines[q];
        baseline.sends = worker->send_completions();
        baseline.recvs = worker->recv_completions();
        baseline.send_markers = worker->send_marker_completions();
        baseline.recv_markers = worker->recv_marker_completions();
        baseline.post_errors = worker->post_errors();
        baseline.cq_errors = worker->cq_errors();
        baseline.unexpected_imms = worker->unexpected_immediate_completions();
        baseline.immediate_counts.resize(chunks.size());
        for (const auto& chunk : chunks) {
            baseline.immediate_counts[chunk.chunk_index] = worker->received_immediate_count(chunk.chunk_index);
        }
    }
    return baselines;
}

std::shared_ptr<DynamicChunkDistributor> Proxy::enqueue_chunks(
    PeerState& peer,
    const PeerGpuBuffers& buffers,
    std::vector<ChunkDescriptor> chunks, std::optional<uint64_t> iteration) {
    auto distributor = std::make_shared<DynamicChunkDistributor>(
        std::move(chunks),
        peer.peer_rank,
        peer.workers.size(),
        reinterpret_cast<uintptr_t>(buffers.send.ptr),
        peer.local_send_mr.lkey,
        static_cast<uintptr_t>(peer.remote_recv_mr.addr),
        peer.remote_recv_mr.rkey);
    configure_distributor_memory(*distributor, peer.workers.size(),
        peer.local_send_mr, peer.remote_recv_mr, peer.local_send_mr2, peer.remote_recv_mr2);

    if (iteration && config_.router_benchmark_metadata_enabled && config_.nvlink_forward_prepared_nvtx_enabled)
        distributor->trace_forward_post(*iteration);
    for (std::size_t q = 0; q < peer.workers.size(); ++q) {
        SendTask task;
        task.distributor = distributor;
        peer.workers[q]->enqueue(task);
    }
    RDMA_PROXY_LOG_INFO("started dynamic distributor for ", distributor->chunk_count(),
                        " chunks peer=", peer.peer_rank,
                        " qps=", peer.workers.size());
    return distributor;
}

void Proxy::wait_for_iteration(
    const PeerState& peer,
    const std::vector<QPCompletionBaseline>& baselines,
    const std::shared_ptr<DynamicChunkDistributor>& distributor) const {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.rdma_qp_calibration_enabled && !rdma_qp_calibration_complete_ ?
                              calibration_remaining_ms() : config_.completion_timeout_ms);
    while (true) {
        cuda_buffers_.check_early_up_cancelled();
        service_rdma_returns();
        bool complete = true;
        for (std::size_t q = 0; q < peer.workers.size(); ++q) {
            const auto& worker = peer.workers[q];
            if (worker->post_errors() != baselines[q].post_errors ||
                worker->cq_errors() != baselines[q].cq_errors ||
                worker->unexpected_immediate_completions() != baselines[q].unexpected_imms) {
                const auto error = worker->last_error();
                throw std::runtime_error("QP error local_rank=" + std::to_string(config_.node_rank) +
                                         " local_gpu=" + std::to_string(config_.local_gpu_index) +
                                         " remote_rank=" + std::to_string(peer.peer_rank) +
                                         " remote_gpu=" + std::to_string(peer.remote_gpu_index) +
                                         " qp=" + std::to_string(q) +
                                         (error.empty() ? "" : " last_error=" + error));
            }
            if (worker->send_marker_completions() < baselines[q].send_markers + 1 ||
                worker->recv_marker_completions() < baselines[q].recv_markers + 1) {
                complete = false;
            }
        }
        if (complete) return;
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for completions local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " remote_rank=" << peer.peer_rank
                << " remote_gpu=" << peer.remote_gpu_index;
            const auto assignment = distributor->assignment();
            for (std::size_t q = 0; q < peer.workers.size(); ++q) {
                out << " qp" << q
                    << " send=" << (peer.workers[q]->send_completions() - baselines[q].sends)
                    << "/" << assignment.expected_send_completions_by_qp[q]
                    << " recv=" << (peer.workers[q]->recv_completions() - baselines[q].recvs)
                    << " assigned_chunks=" << assignment.chunks_by_qp[q]
                    << " send_marker=" << (peer.workers[q]->send_marker_completions() - baselines[q].send_markers)
                    << "/1"
                    << " recv_marker=" << (peer.workers[q]->recv_marker_completions() - baselines[q].recv_markers)
                    << "/1";
            }
            out << " assigned_total=" << assignment.assigned_chunks()
                << "/" << distributor->chunk_count();
            throw std::runtime_error(out.str());
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void Proxy::wait_for_outgoing_transfer(
    const PeerState& peer,
    const std::vector<QPCompletionBaseline>& baselines,
    const std::shared_ptr<DynamicChunkDistributor>& distributor) const {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    while (true) {
        cuda_buffers_.check_early_up_cancelled();
        service_rdma_returns();
        bool complete = true;
        for (std::size_t q = 0; q < peer.workers.size(); ++q) {
            const auto& worker = peer.workers[q];
            if (worker->post_errors() != baselines[q].post_errors ||
                worker->cq_errors() != baselines[q].cq_errors ||
                worker->unexpected_immediate_completions() != baselines[q].unexpected_imms) {
                const auto error = worker->last_error();
                throw std::runtime_error("QP error local_rank=" + std::to_string(config_.node_rank) +
                                         " local_gpu=" + std::to_string(config_.local_gpu_index) +
                                         " remote_rank=" + std::to_string(peer.peer_rank) +
                                         " remote_gpu=" + std::to_string(peer.remote_gpu_index) +
                                         (error.empty() ? "" : " last_error=" + error));
            }
            if (worker->send_marker_completions() < baselines[q].send_markers + 1) {
                complete = false;
            }
        }
        if (complete) return;
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for outgoing transfer local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index
                << " remote_rank=" << peer.peer_rank
                << " remote_gpu=" << peer.remote_gpu_index;
            const auto assignment = distributor->assignment();
            for (std::size_t q = 0; q < peer.workers.size(); ++q) {
                out << " qp" << q
                    << " send=" << (peer.workers[q]->send_completions() - baselines[q].sends)
                    << "/" << assignment.expected_send_completions_by_qp[q]
                    << " assigned_chunks=" << assignment.chunks_by_qp[q]
                    << " send_marker=" << (peer.workers[q]->send_marker_completions() - baselines[q].send_markers)
                    << "/1";
            }
            out << " assigned_total=" << assignment.assigned_chunks()
                << "/" << distributor->chunk_count();
            throw std::runtime_error(out.str());
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void Proxy::start_forwarding_thread() {
    if (!config_.nvlink_forwarding_enabled) return;
    if (forwarding_thread_.joinable()) return;

    forwarding_rdma_owner_flush_required_ =
        config_.router_routing_enabled && !config_.nvlink_forward_use_round_robin &&
        config_.nvlink_forward_completion_notifications_enabled &&
        gpudirect_rdma_writes_need_owner_flush(config_.cuda_device_id, config_.mock_mode);

    forwarding_stream_ = create_cuda_stream(
        config_.cuda_device_id,
        config_.nvlink_forward_stream_nonblocking,
        config_.mock_mode);
    if (config_.nvlink_forward_ping_pong_enabled) {
        forwarding_event_pool_.reset(new CudaForwardEventPool(
            2 * static_cast<std::size_t>(config_.num_gpus_per_node),
            config_.cuda_device_id, config_.mock_mode));
    }
    initialize_nvlink_forward_notifications();
    publish_local_nvlink_receive_buffers();
    prepare_forwarding_destinations();
    prepare_forwarding_notification_destinations();
    initialize_nvlink_forward_notification_dispatch();
    if (config_.router_local_input_staging_enabled)
        local_router_staging_buffer_ = &cuda_buffers_.nvlink_receive_buffer_for_source(
            config_.node_rank, config_.local_gpu_index).recv;
    if (!config_.router_dynamic_routing_enabled) {
        if (!config_.nvlink_forward_use_round_robin) prepare_forwarding_routing_tables();
        prepare_local_forwarding_routing_table();
    }
    local_router_forwarding_completed_iterations_.store(0);
    for (const auto& dst : forwarding_destinations_) {
        enable_cuda_peer_access(config_.cuda_device_id, dst.cuda_device_id, config_.mock_mode);
    }

    {
        std::lock_guard<std::mutex> lock(forwarding_mutex_);
        forwarding_next_batch_by_peer_.assign(peers_.size(), 0);
        forwarding_next_chunk_by_peer_.assign(peers_.size(), 0);
        forwarding_compaction_iteration_by_peer_.assign(
            peers_.size(), std::numeric_limits<uint64_t>::max());
        forwarding_compaction_next_source_token_by_peer_.assign(peers_.size(), 0);
        forwarding_compaction_next_destination_token_by_peer_.assign(
            peers_.size(), std::vector<std::size_t>(forwarding_destinations_.size(), 0));
        forwarding_out_of_order_next_batch_by_peer_.assign(peers_.size(), 0);
        forwarding_iteration_stats_.clear();
        forwarding_error_.clear();
    }
    {
        std::lock_guard<std::mutex> lock(nvlink_forward_notification_log_mutex_);
        nvlink_forward_notification_log_queue_.clear();
    }
    forwarding_ready_peer_count_ = peers_.size();
    forwarding_ready_batches_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    for (std::size_t i = 0; i < forwarding_ready_peer_count_; ++i) {
        forwarding_ready_batches_by_peer_[i].store(0);
    }
    forwarding_ready_chunks_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    for (std::size_t i = 0; i < forwarding_ready_peer_count_; ++i) {
        forwarding_ready_chunks_by_peer_[i].store(0);
    }
    const bool out_of_order_chunks = config_.nvlink_forward_out_of_order_chunks_enabled;
    forwarding_out_of_order_current_start_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_current_end_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_current_length_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_current_tail_ready_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_current_version_by_peer_.reset(
        new std::atomic<uint64_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_ready_next_batch_by_peer_.reset(
        new std::atomic<uint64_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_command_start_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_command_length_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_command_sequence_by_peer_.reset(
        new std::atomic<uint64_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_command_ack_by_peer_.reset(
        new std::atomic<uint64_t>[forwarding_ready_peer_count_]);
    forwarding_out_of_order_issued_chunks_by_peer_.reset(
        new std::atomic<std::size_t>[forwarding_ready_peer_count_]);
    for (std::size_t i = 0; i < forwarding_ready_peer_count_; ++i) {
        forwarding_out_of_order_current_start_by_peer_[i].store(0);
        forwarding_out_of_order_current_end_by_peer_[i].store(0);
        forwarding_out_of_order_current_length_by_peer_[i].store(0);
        forwarding_out_of_order_current_tail_ready_by_peer_[i].store(0);
        forwarding_out_of_order_current_version_by_peer_[i].store(0);
        forwarding_out_of_order_ready_next_batch_by_peer_[i].store(0);
        forwarding_out_of_order_command_start_by_peer_[i].store(0);
        forwarding_out_of_order_command_length_by_peer_[i].store(0);
        forwarding_out_of_order_command_sequence_by_peer_[i].store(0);
        forwarding_out_of_order_command_ack_by_peer_[i].store(0);
        forwarding_out_of_order_issued_chunks_by_peer_[i].store(0);
    }
    forwarding_out_of_order_peer_states_.clear();
    if (out_of_order_chunks) {
        forwarding_out_of_order_peer_states_.resize(peers_.size());
        for (std::size_t peer_index = 0; peer_index < peers_.size(); ++peer_index) {
            auto& state = forwarding_out_of_order_peer_states_[peer_index];
            const auto chunks_per_iteration = peers_[peer_index].receive_chunks.size();
            const auto total_chunks = config_.num_iterations * chunks_per_iteration;
            state.total_chunks = total_chunks;
            state.chunks_per_iteration = chunks_per_iteration;
            state.chunk_status.reset(new std::atomic<int8_t>[total_chunks]);
            state.arrivals_by_chunk.reset(new std::atomic<uint64_t>[chunks_per_iteration]);
            for (std::size_t i = 0; i < total_chunks; ++i) {
                state.chunk_status[i].store(-1);
            }
            for (std::size_t i = 0; i < chunks_per_iteration; ++i) {
                state.arrivals_by_chunk[i].store(0);
            }
            state.applied_batch_sequence = 0;
        }
    }
    forwarding_batch_available_calls_.store(0);
    forwarding_batch_available_total_ns_.store(0);
    forwarding_batches_issued_.store(0);
    forwarding_batches_in_flight_.store(0);
    if (config_.nvlink_forward_ping_pong_enabled) {
        forwarding_ping_pong_.reset(new ForwardingPingPongState);
    }
    forwarding_stop_.store(false);
    forwarding_notification_failed_.store(false);
    initialize_forwarding_rounds();
    if (config_.nvlink_forward_preparation_enabled) initialize_prepared_forwarding();
    if (config_.nvlink_forward_completion_notifications_enabled) {
        nvlink_forward_notification_dispatch_thread_ =
            std::thread(&Proxy::nvlink_forward_notification_dispatch_loop, this);
        nvlink_forward_notification_thread_ =
            std::thread(&Proxy::nvlink_forward_notification_loop, this);
    }
    forwarding_ready_thread_ = std::thread(&Proxy::forwarding_ready_loop, this);
    forwarding_thread_ = std::thread(&Proxy::forwarding_loop, this, 0);
    if (config_.nvlink_forward_ping_pong_enabled || config_.nvlink_forward_ping_pong2_enabled ||
        config_.nvlink_forward_submit_epilogue_enabled) {
        forwarding_second_thread_ = std::thread(&Proxy::forwarding_loop, this, 1);
    }
    const auto forward_threshold_tokens = effective_nvlink_forward_threshold_tokens(config_);
    RDMA_PROXY_LOG_INFO("NVLink forwarding thread started local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " threshold_tokens=", forward_threshold_tokens,
                        " threshold_chunks=", config_.nvlink_forward_threshold_chunks,
                        " min_threshold_chunks=", config_.nvlink_forward_min_threshold_chunks,
                        " max_threshold_chunks=", config_.nvlink_forward_max_threshold_chunks,
                        " out_of_order_chunks=", out_of_order_chunks ? "true" : "false",
                        " chunk_tokens=", config_.nvlink_forward_chunk_tokens,
                        " use_batch_api=", config_.nvlink_forward_use_batch_api ? "true" : "false");
}

void Proxy::stop_forwarding_thread() {
    cancel_local_nvlink_return_batch_sync();
    forwarding_stop_.store(true);
    if (prepared_forwarding_) {
        prepared_forwarding_->changed.notify_all();
        for (auto& lane : prepared_forwarding_->lanes) lane.changed.notify_all();
    }
    if (nvlink_forward_notification_dispatch_) nvlink_forward_notification_dispatch_->changed.notify_all();
    if (forwarding_event_pool_) forwarding_event_pool_->stop();
    if (forwarding_ping_pong_) forwarding_ping_pong_->changed.notify_all();
    if (forwarding_ready_thread_.joinable()) forwarding_ready_thread_.join();
    if (forwarding_thread_.joinable()) forwarding_thread_.join();
    if (forwarding_second_thread_.joinable()) forwarding_second_thread_.join();
    nvlink_forward_notification_dispatch_stop_.store(true);
    if (nvlink_forward_notification_dispatch_) nvlink_forward_notification_dispatch_->changed.notify_all();
    if (nvlink_forward_notification_dispatch_thread_.joinable()) {
        nvlink_forward_notification_dispatch_thread_.join();
    }
    nvlink_forward_notification_receiver_stop_.store(true);
    if (nvlink_forward_notification_thread_.joinable()) {
        nvlink_forward_notification_thread_.join();
    }
    forwarding_rounds_.reset();
    forwarding_round_requested_.store(0);
    forwarding_round_completed_.store(0);
    // Release all event consumers before any later cleanup can throw. Failed
    // or unconfirmed recordings have remained quarantined until this point.
    nvlink_forward_notification_dispatch_.reset();
    // Even on a partial submission failure, finish stream work before closing
    // IPC mappings or releasing prepared argument storage.
    if ((prepared_forwarding_ || config_.router_pooled_up_gemm_enabled) && forwarding_stream_) {
        synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
    }
    prepared_forwarding_.reset();
    forwarding_ping_pong_.reset();
    forwarding_event_pool_.reset();
    flush_nvlink_forward_notification_log_queue();
    for (auto& dst : forwarding_destinations_) {
        for (auto& source_buffer : dst.source_buffers) {
            if (source_buffer.imported_cuda_ipc && !close_cuda_ipc_memory_handle(
                    source_buffer.imported_cuda_ipc_base, config_.mock_mode))
                forward_ipc_close_failed_ = true;
            source_buffer.ptr = nullptr;
            source_buffer.imported_cuda_ipc = false;
            source_buffer.imported_cuda_ipc_base = nullptr;
        }
    }
    forwarding_destinations_.clear();
    local_router_forwarding_chunks_.clear();
    local_router_forwarding_routing_table_.clear();
    local_router_next_destination_token_.clear();
    local_router_staging_buffer_ = nullptr;
    local_router_forwarding_completed_iterations_.store(0);
    forwarding_ready_batches_by_peer_.reset();
    forwarding_ready_chunks_by_peer_.reset();
    forwarding_out_of_order_current_start_by_peer_.reset();
    forwarding_out_of_order_current_end_by_peer_.reset();
    forwarding_out_of_order_current_length_by_peer_.reset();
    forwarding_out_of_order_current_tail_ready_by_peer_.reset();
    forwarding_out_of_order_current_version_by_peer_.reset();
    forwarding_out_of_order_ready_next_batch_by_peer_.reset();
    forwarding_out_of_order_command_start_by_peer_.reset();
    forwarding_out_of_order_command_length_by_peer_.reset();
    forwarding_out_of_order_command_sequence_by_peer_.reset();
    forwarding_out_of_order_command_ack_by_peer_.reset();
    forwarding_out_of_order_issued_chunks_by_peer_.reset();
    forwarding_ready_peer_count_ = 0;
    forwarding_compaction_iteration_by_peer_.clear();
    forwarding_compaction_next_source_token_by_peer_.clear();
    forwarding_compaction_next_destination_token_by_peer_.clear();
    forwarding_out_of_order_peer_states_.clear();
    release_nvlink_forward_notifications();
    destroy_cuda_stream(forwarding_stream_, config_.mock_mode);
    forwarding_stream_ = nullptr;
}

bool Proxy::uses_borrowed_local_forwarding_masks() const {
    // Raw x4 already has forwarding's bit order when all eight positions are in use.
    return config_.num_gpus_per_node == 8 && iteration_source_ &&
        iteration_source_->has_borrowed_source_route();
}

TokenMaskView Proxy::local_forwarding_masks() const {
    if (uses_borrowed_local_forwarding_masks()) return iteration_source_->token_masks_view(config_.node_rank);
    return {local_router_forwarding_routing_table_.data(), local_router_forwarding_routing_table_.size()};
}

void Proxy::prepare_local_forwarding_routing_table() {
    local_router_forwarding_chunks_.clear();
    local_router_forwarding_routing_table_.clear();
    local_router_next_destination_token_.clear();
    if (config_.router_local_input_staging_enabled) {
        const auto local_x3 = active_routing().token_indices_view(config_.node_rank);
        const auto local_x4 = active_routing().token_masks_view(config_.node_rank);
        if (local_x3.size() != local_x4.size()) {
            throw std::runtime_error("local router x3/x4 lengths do not match");
        }
        if (uses_borrowed_local_forwarding_masks()) {
            // The benchmark has already packed the staging buffer in x3 order.
            // Its forwarding chunks index contiguous staged rows.
            local_router_forwarding_chunks_ = compute_chunks(local_x3.size(), config_.token_dimension,
                dtype_size(config_.dtype), config_.tokens_per_chunk, config_.num_qps_per_peer);
        } else {
            local_router_forwarding_chunks_ = compute_chunks_from_token_index_view(local_x3,
                config_.token_dimension, dtype_size(config_.dtype), config_.tokens_per_chunk, config_.num_qps_per_peer);
            local_router_forwarding_routing_table_ = normalize_router_x4_view_for_nvlink(
                local_x4, config_.num_gpus_per_node);
        }
        local_router_next_destination_token_.assign(
            forwarding_destinations_.size(), 0);
        RDMA_PROXY_LOG_INFO(
            "initialized local router forwarding source node=", config_.node_rank,
            " gpu=", config_.local_gpu_index,
            " tokens=", local_x3.size(),
            " chunks=", local_router_forwarding_chunks_.size());
    }
}

std::vector<uint8_t> Proxy::make_peer_forwarding_masks(const PeerState& peer, std::size_t token_count) const {
    if (peer.router_x4.size() != token_count)
        throw std::runtime_error("router x4 length does not match received x3 token count");
    auto masks = normalize_router_x4_for_nvlink(peer.router_x4, config_.num_gpus_per_node);
    RDMA_PROXY_LOG_INFO("prepared router x4 NVLink forwarding table peer_rank=", peer.peer_rank,
                        " rows=", masks.size(), " active_columns=", active_routing_columns(config_.num_gpus_per_node));
    return masks;
}

void Proxy::prepare_forwarding_routing_tables() {
    std::mt19937_64 rng(config_.nvlink_routing_seed);
    std::bernoulli_distribution route(config_.nvlink_routing_probability);

    for (auto& peer : peers_) {
        if (config_.router_routing_enabled) {
            peer.forwarding_routing_table = make_peer_forwarding_masks(peer, forwarding_tokens_for_peer(peer));
            continue;
        }

        std::vector<uint8_t> table(config_.num_tokens, 0);
        for (auto& row : table) {
            for (std::size_t column = 0; column < 8; ++column) {
                if (route(rng)) {
                    row = static_cast<uint8_t>(row | routing_column_mask(column));
                }
            }
        }

        std::sort(table.begin(), table.end(), std::greater<uint8_t>());
        peer.forwarding_routing_table = std::move(table);
        RDMA_PROXY_LOG_INFO("generated NVLink routing table peer_rank=", peer.peer_rank,
                            " rows=", config_.num_tokens,
                            " active_columns=", active_routing_columns(config_.num_gpus_per_node),
                            " ignored_columns=", 8 - active_routing_columns(config_.num_gpus_per_node),
                            " probability=", config_.nvlink_routing_probability,
                            " seed=", config_.nvlink_routing_seed);
    }

}

std::size_t Proxy::forwarding_tokens_for_peer(const PeerState& peer) const {
    if (config_.router_routing_enabled) {
        if (peer.receive_chunks.empty()) return 0;
        const auto& last = peer.receive_chunks.back();
        return last.start_token + last.num_tokens;
    }
    return config_.num_tokens;
}

std::string Proxy::nvlink_exchange_file(int gpu_index) const {
    std::filesystem::path path(config_.nvlink_forward_exchange_dir);
    path /= "node_" + std::to_string(config_.node_rank) + "_gpu_" + std::to_string(gpu_index) + ".txt";
    return path.string();
}

void Proxy::publish_local_nvlink_receive_buffers() {
    if (!config_.nvlink_forward_destinations.empty()) return;

    std::filesystem::create_directories(config_.nvlink_forward_exchange_dir);
    const auto path = nvlink_exchange_file(config_.local_gpu_index);
    const auto tmp_path = path + ".tmp." + std::to_string(current_process_id());
    std::ofstream out(tmp_path, std::ios::trunc);
    if (!out) throw std::runtime_error("failed to write NVLink exchange file: " + tmp_path);
    out << "node_rank " << config_.node_rank << '\n'
        << "gpu_index " << config_.local_gpu_index << '\n'
        << "exporter_pid " << current_process_id() << '\n'
        << "cuda_device_id " << config_.cuda_device_id << '\n'
        << "buffer_bytes " << cuda_buffers_.nvlink_receive_buffer_bytes() << '\n';
    const auto& pool = cuda_buffers_.input_pool();
    const auto pool_ipc = pool.ptr
        ? export_cuda_ipc_memory_handle(pool.ptr, config_.mock_mode)
        : CudaIpcMemoryHandle{};
    for (const auto& entry : cuda_buffers_.nvlink_receive_buffers()) {
        // pool.ptr can itself start inside a torch CUDA allocation. Add the
        // slice displacement to that allocation offset before publishing.
        const auto ipc = pool.ptr ? pool_ipc :
            export_cuda_ipc_memory_handle(entry.recv.ptr, config_.mock_mode);
        const auto export_ptr = pool.ptr ? pool.ptr : entry.recv.ptr;
        const auto slice_offset = reinterpret_cast<uintptr_t>(entry.recv.ptr) -
            reinterpret_cast<uintptr_t>(export_ptr);
        if (entry.source_node_rank >= 0) {
            out << "source_node " << entry.source_node_rank << ' ';
        }
        out << "source_gpu " << entry.source_gpu_index
            << " mock_addr " << reinterpret_cast<uintptr_t>(export_ptr)
            << " ipc_handle " << ipc.handle_hex
            << " ipc_offset " << ipc.offset + slice_offset
            << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("failed to flush NVLink exchange file: " + tmp_path);
    std::filesystem::rename(tmp_path, path);
    cuda_buffers_.set_input_pool_exported(pool.ptr != nullptr);
    RDMA_PROXY_LOG_INFO("published NVLink receive buffers local_rank=", config_.node_rank,
                        " local_gpu=", config_.local_gpu_index,
                        " path=", path,
                        " buffers=", cuda_buffers_.nvlink_receive_buffers().size(),
                        " bytes_per_buffer=", cuda_buffers_.nvlink_receive_buffer_bytes());
}

Proxy::ForwardDestinationState Proxy::load_forward_destination(int dst_gpu) {
    if (!config_.nvlink_forward_destinations.empty()) {
        const auto it = std::find_if(
            config_.nvlink_forward_destinations.begin(),
            config_.nvlink_forward_destinations.end(),
            [&](const NvlinkForwardDestination& dst) { return dst.gpu_index == dst_gpu; });
        if (it == config_.nvlink_forward_destinations.end()) {
            throw std::runtime_error("missing manual NVLink forwarding destination for GPU " + std::to_string(dst_gpu));
        }
        ForwardDestinationState destination;
        destination.gpu_index = it->gpu_index;
        destination.cuda_device_id = it->cuda_device_id;
        destination.source_buffers.push_back(ForwardDestinationBufferState{
            -1,
            reinterpret_cast<void*>(static_cast<uintptr_t>(it->buffer_addr)),
            it->buffer_bytes,
            false,
            nullptr});
        return destination;
    }

    struct PublishedBuffer {
        int source_node_rank{-1};
        int source_gpu_index{-1};
        uint64_t mock_addr{0};
        std::string ipc_handle;
        std::size_t ipc_offset{0};
    };

    const auto path = nvlink_exchange_file(dst_gpu);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    std::string last_wait_reason = "file not present";
    while (std::chrono::steady_clock::now() < deadline) {
        if (!std::filesystem::exists(path)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        std::ifstream in(path);
        if (!in) {
            last_wait_reason = "file not readable";
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        int node_rank = -1;
        int gpu_index = -1;
        int exporter_pid = -1;
        int cuda_device_id = -1;
        std::size_t buffer_bytes = 0;
        std::vector<PublishedBuffer> published_buffers;
        std::string key;
        while (in >> key) {
            if (key == "node_rank") {
                in >> node_rank;
            } else if (key == "gpu_index") {
                in >> gpu_index;
            } else if (key == "exporter_pid") {
                in >> exporter_pid;
            } else if (key == "cuda_device_id") {
                in >> cuda_device_id;
            } else if (key == "buffer_bytes") {
                in >> buffer_bytes;
            } else if (key == "source_node") {
                PublishedBuffer entry;
                std::string source_gpu_key;
                std::string mock_key;
                std::string handle_key;
                std::string offset_key;
                in >> entry.source_node_rank
                   >> source_gpu_key >> entry.source_gpu_index
                   >> mock_key >> entry.mock_addr
                   >> handle_key >> entry.ipc_handle
                   >> offset_key >> entry.ipc_offset;
                if (!in || source_gpu_key != "source_gpu" ||
                    mock_key != "mock_addr" || handle_key != "ipc_handle" ||
                    offset_key != "ipc_offset") {
                    throw std::runtime_error("malformed node-aware NVLink source buffer entry in " + path);
                }
                published_buffers.push_back(std::move(entry));
            } else if (key == "source_gpu") {
                PublishedBuffer entry;
                std::string mock_key;
                std::string handle_key;
                std::string offset_key;
                in >> entry.source_gpu_index
                   >> mock_key >> entry.mock_addr
                   >> handle_key >> entry.ipc_handle
                   >> offset_key >> entry.ipc_offset;
                if (!in || mock_key != "mock_addr" || handle_key != "ipc_handle" ||
                    offset_key != "ipc_offset") {
                    throw std::runtime_error("malformed NVLink source buffer entry in " + path);
                }
                published_buffers.push_back(std::move(entry));
            } else {
                throw std::runtime_error("unknown key in NVLink exchange file " + path + ": " + key);
            }
        }

        if (!process_is_alive(exporter_pid)) {
            last_wait_reason = "exporter PID is not alive";
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        std::vector<const PublishedBuffer*> selected_buffers;
        if (config_.router_routing_enabled) {
            selected_buffers.reserve(
                config_.peers.size() +
                (config_.router_local_input_staging_enabled ? 1 : 0));
            if (config_.router_local_input_staging_enabled) {
                const auto local_entry = std::find_if(
                    published_buffers.begin(),
                    published_buffers.end(),
                    [&](const PublishedBuffer& candidate) {
                        return candidate.source_node_rank == config_.node_rank &&
                            candidate.source_gpu_index == config_.local_gpu_index;
                    });
                if (local_entry != published_buffers.end()) {
                    selected_buffers.push_back(&*local_entry);
                }
            }
            for (const auto& peer : config_.peers) {
                const auto entry = std::find_if(
                    published_buffers.begin(),
                    published_buffers.end(),
                    [&](const PublishedBuffer& candidate) {
                        return candidate.source_node_rank == peer.node_rank &&
                            candidate.source_gpu_index == config_.local_gpu_index;
                    });
                if (entry != published_buffers.end()) selected_buffers.push_back(&*entry);
            }
        } else {
            const auto entry = std::find_if(
                published_buffers.begin(),
                published_buffers.end(),
                [&](const PublishedBuffer& candidate) {
                    return candidate.source_node_rank < 0 &&
                        candidate.source_gpu_index == config_.local_gpu_index;
                });
            if (entry != published_buffers.end()) selected_buffers.push_back(&*entry);
        }
        const auto expected_buffer_count = config_.router_routing_enabled ?
            config_.peers.size() +
                (config_.router_local_input_staging_enabled ? 1 : 0) :
            std::size_t{1};
        if (node_rank != config_.node_rank || gpu_index != dst_gpu || cuda_device_id < 0 ||
            buffer_bytes == 0 || selected_buffers.size() != expected_buffer_count) {
            last_wait_reason = "metadata incomplete or mismatched";
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        ForwardDestinationState destination;
        destination.gpu_index = dst_gpu;
        destination.cuda_device_id = cuda_device_id;
        destination.source_buffers.reserve(selected_buffers.size());
        // PyTorch may suballocate several tensors from one CUDA allocation.
        // Their exported IPC handles are then identical and must be opened and
        // closed only once in this importing process.
        std::unordered_map<std::string, void*> opened_ipc_allocations;
        try {
            for (const auto* published : selected_buffers) {
                auto [allocation, owns_ipc_import] =
                    opened_ipc_allocations.try_emplace(published->ipc_handle, nullptr);
                if (owns_ipc_import) {
                    allocation->second = open_cuda_ipc_memory_handle(
                        published->ipc_handle,
                        published->mock_addr,
                        config_.mock_mode);
                }
                void* ipc_base = allocation->second;
                void* ptr = reinterpret_cast<void*>(
                    reinterpret_cast<uintptr_t>(ipc_base) + published->ipc_offset);
                destination.source_buffers.push_back(ForwardDestinationBufferState{
                    published->source_node_rank,
                    ptr,
                    buffer_bytes,
                    owns_ipc_import,
                    ipc_base});
                RDMA_PROXY_LOG_INFO(
                    "imported NVLink receive buffer local_rank=", config_.node_rank,
                    " source_node=", published->source_node_rank,
                    " src_gpu=", config_.local_gpu_index,
                    " dst_gpu=", dst_gpu,
                    " exporter_pid=", exporter_pid,
                    " cuda_device_id=", cuda_device_id,
                    " bytes=", buffer_bytes,
                    " ptr=", reinterpret_cast<uintptr_t>(ptr),
                    " path=", path);
            }
        } catch (...) {
            for (auto& source_buffer : destination.source_buffers) {
                if (source_buffer.imported_cuda_ipc && !close_cuda_ipc_memory_handle(
                        source_buffer.imported_cuda_ipc_base, config_.mock_mode))
                    forward_ipc_close_failed_ = true;
            }
            throw;
        }
        return destination;
    }

    throw std::runtime_error("timed out waiting for live NVLink exchange file: " + path +
                             " reason=" + last_wait_reason);
}

const Proxy::ForwardDestinationBufferState& Proxy::forward_destination_buffer(
    const ForwardDestinationState& destination,
    int source_node_rank) const {
    const auto exact = std::find_if(
        destination.source_buffers.begin(),
        destination.source_buffers.end(),
        [&](const ForwardDestinationBufferState& buffer) {
            return buffer.source_node_rank == source_node_rank;
        });
    if (exact != destination.source_buffers.end()) return *exact;

    const auto wildcard = std::find_if(
        destination.source_buffers.begin(),
        destination.source_buffers.end(),
        [](const ForwardDestinationBufferState& buffer) {
            return buffer.source_node_rank < 0;
        });
    if (wildcard != destination.source_buffers.end()) return *wildcard;

    throw std::runtime_error(
        "missing NVLink forwarding destination buffer for source node " +
        std::to_string(source_node_rank) + " and destination GPU " +
        std::to_string(destination.gpu_index));
}

void Proxy::prepare_forwarding_destinations() {
    forwarding_destinations_.clear();
    forwarding_destinations_.reserve(static_cast<std::size_t>(config_.num_gpus_per_node - 1));
    for (std::size_t chunk_index = 0;
         chunk_index < static_cast<std::size_t>(config_.num_gpus_per_node - 1);
         ++chunk_index) {
        const int dst_gpu =
            (config_.local_gpu_index + 1 + static_cast<int>(chunk_index)) % config_.num_gpus_per_node;
        forwarding_destinations_.push_back(load_forward_destination(dst_gpu));
    }
}

std::vector<std::size_t> Proxy::nvlink_forward_peer_order() const {
    std::vector<std::size_t> order;
    order.reserve(peers_.size());
    for (int offset = config_.num_nodes - 1; offset >= 1; --offset) {
        const int target_rank = (config_.node_rank + offset) % config_.num_nodes;
        const auto it = std::find_if(peers_.begin(), peers_.end(), [&](const PeerState& peer) {
            return peer.peer_rank == target_rank;
        });
        if (it == peers_.end()) {
            throw std::runtime_error(
                "NVLink forwarding peer order cannot find peer rank " + std::to_string(target_rank));
        }
        order.push_back(static_cast<std::size_t>(std::distance(peers_.begin(), it)));
    }
    return order;
}

bool Proxy::forwarding_batch_available(
    const PeerState& peer,
    const std::vector<ChunkDescriptor>& chunks,
    std::size_t batch_start_token,
    std::size_t batch_tokens,
    uint64_t required_count) const {
    if (chunks.empty() || batch_tokens == 0) return false;
    const auto batch_end_token = batch_start_token + batch_tokens;
    const auto first_chunk = batch_start_token / config_.tokens_per_chunk;
    const auto last_chunk = (batch_end_token - 1) / config_.tokens_per_chunk;
    if (first_chunk >= chunks.size()) return false;

    bool overlaps_any_chunk = false;
    const auto last_existing_chunk = std::min(last_chunk, chunks.size() - 1);
    for (std::size_t chunk_pos = first_chunk; chunk_pos <= last_existing_chunk; ++chunk_pos) {
        const auto& chunk = chunks[chunk_pos];
        const auto chunk_end_token = chunk.start_token + chunk.num_tokens;
        if (chunk.start_token >= batch_end_token || chunk_end_token <= batch_start_token) {
            continue;
        }
        overlaps_any_chunk = true;

        uint64_t total = 0;
        for (const auto& worker : peer.workers) {
            total += worker->received_immediate_count(chunk.chunk_index);
        }
        if (total < required_count) {
            return false;
        }
    }
    return overlaps_any_chunk;
}

bool Proxy::forwarding_chunk_available(
    const PeerState& peer,
    const ChunkDescriptor& chunk,
    uint64_t required_count) const {
    uint64_t total = 0;
    for (const auto& worker : peer.workers) {
        total += worker->received_immediate_count(chunk.chunk_index);
    }
    return total >= required_count;
}

Proxy::ForwardingBatchCompletion Proxy::issue_forwarding_batch(
    const PeerState& peer,
    const PeerGpuBuffers& buffers,
    uint64_t iteration,
    std::size_t batch_index_in_iteration,
    std::size_t batch_start_token,
    std::size_t batch_tokens) {
    // Reserve a whole batch before submitting any copies. Dispatcher progress
    // can free old leases without needing the stream or ping-pong mutex.
    std::vector<std::shared_ptr<CudaForwardEvent>> events;
    if (config_.nvlink_forward_ping_pong_enabled) {
        events = forwarding_event_pool_->acquire_batch(
            2,
            std::chrono::milliseconds(config_.completion_timeout_ms));
    }
    auto acquire_event = [&] {
        auto event = std::move(events.back());
        events.pop_back();
        return event;
    };
    std::lock_guard<std::mutex> stream_lock(forwarding_stream_mutex_);
    const auto token_bytes = config_.token_dimension * dtype_size(config_.dtype);
    const auto batch_timing_start = statistics_time();
    std::size_t batch_bytes = 0;
    std::vector<NvlinkForwardNotification> completed_notifications;
    ForwardingBatchCompletion completion;
    completion.start = batch_timing_start;
    completion.iteration = iteration;
    std::size_t copy_calls = 0;
    auto notify_copy = [&](const NvlinkForwardNotification& notification) {
        completed_notifications.push_back(notification);
        if (!config_.nvlink_forward_ping_pong_enabled) {
            return;
        }
        ++copy_calls;
        if (copy_calls == config_.nvlink_forward_ping_pong_handoff_copy) {
            completion.handoff = acquire_event();
            completion.handoff->record(forwarding_stream_);
        }
    };
    if (batch_start_token + batch_tokens > forwarding_tokens_for_peer(peer)) {
        throw std::runtime_error("NVLink forwarding batch exceeds token range");
    }

    const auto peer_buffer_it = std::find_if(
        cuda_buffers_.peer_buffers().cbegin(),
        cuda_buffers_.peer_buffers().cend(),
        [&](const PeerGpuBuffers& entry) { return &entry == &buffers; });
    if (peer_buffer_it == cuda_buffers_.peer_buffers().cend()) {
        throw std::runtime_error("cannot find NVLink forwarding peer buffer slot");
    }
    const auto peer_slot = static_cast<std::size_t>(
        std::distance(cuda_buffers_.peer_buffers().cbegin(), peer_buffer_it));
    const auto legacy_peer_slot_offset = cuda_buffers_.token_buffer_bytes() * peer_slot;
    const bool compact_router_destinations =
        config_.router_routing_enabled && !config_.nvlink_forward_use_round_robin;
    if (compact_router_destinations &&
        config_.nvlink_forward_completion_notifications_enabled) {
        // The same-local-GPU source already resides in this proxy's peer RDMA
        // receive buffer. Publish the full newly arrived x3 range through the
        // ordinary notification pipeline, but issue no NVLink copy.
        NvlinkForwardNotification notification;
        notification.iteration = iteration;
        notification.batch_index = batch_index_in_iteration;
        notification.peer_slot = peer_slot;
        notification.start_token = batch_start_token;
        notification.num_tokens = batch_tokens;
        notification.byte_offset = batch_start_token * token_bytes;
        notification.bytes = batch_tokens * token_bytes;
        notification.source_gpu = config_.local_gpu_index;
        notification.destination_gpu = config_.local_gpu_index;
        notification.peer_rank = peer.peer_rank;
        notification.flags = kDirectRdmaInputFlag;
        completed_notifications.push_back(notification);
    }
    if (compact_router_destinations) {
        if (peer_slot >= forwarding_compaction_iteration_by_peer_.size() ||
            peer_slot >= forwarding_compaction_next_source_token_by_peer_.size() ||
            peer_slot >= forwarding_compaction_next_destination_token_by_peer_.size() ||
            forwarding_compaction_next_destination_token_by_peer_[peer_slot].size() !=
                forwarding_destinations_.size()) {
            throw std::runtime_error("missing router NVLink destination compaction state");
        }
        auto& cursor_iteration = forwarding_compaction_iteration_by_peer_[peer_slot];
        if (cursor_iteration != iteration) {
            cursor_iteration = iteration;
            forwarding_compaction_next_source_token_by_peer_[peer_slot] = 0;
            std::fill(
                forwarding_compaction_next_destination_token_by_peer_[peer_slot].begin(),
                forwarding_compaction_next_destination_token_by_peer_[peer_slot].end(),
                std::size_t{0});
        }
        if (batch_start_token != forwarding_compaction_next_source_token_by_peer_[peer_slot]) {
            throw std::runtime_error(
                "router NVLink forwarding batch is out of order for peer " +
                std::to_string(peer.peer_rank) + ": expected source token " +
                std::to_string(forwarding_compaction_next_source_token_by_peer_[peer_slot]) +
                ", got " + std::to_string(batch_start_token));
        }
    }

    if (config_.nvlink_forward_use_round_robin) {
        for (std::size_t chunk_index = 0;
             chunk_index < static_cast<std::size_t>(config_.num_gpus_per_node - 1);
             ++chunk_index) {
            const int dst_gpu =
                (config_.local_gpu_index + 1 + static_cast<int>(chunk_index)) % config_.num_gpus_per_node;
            const auto dst_it = std::find_if(
                forwarding_destinations_.begin(),
                forwarding_destinations_.end(),
                [&](const ForwardDestinationState& dst) { return dst.gpu_index == dst_gpu; });
            if (dst_it == forwarding_destinations_.end()) {
                throw std::runtime_error("missing NVLink forwarding destination for GPU " + std::to_string(dst_gpu));
            }
            const auto& destination_buffer = forward_destination_buffer(*dst_it, peer.peer_rank);

            const auto token_offset = batch_start_token + chunk_index * config_.nvlink_forward_chunk_tokens;
            const auto source_byte_offset = token_offset * token_bytes;
            const auto destination_byte_offset = legacy_peer_slot_offset + source_byte_offset;
            const auto bytes = config_.nvlink_forward_chunk_tokens * token_bytes;
            if (source_byte_offset + bytes > buffers.recv.bytes ||
                destination_byte_offset + bytes > destination_buffer.bytes) {
                throw std::runtime_error("NVLink forwarding copy exceeds source or destination buffer size");
            }

            CudaForwardCopy copy;
            copy.src = static_cast<const char*>(buffers.recv.ptr) + source_byte_offset;
            copy.dst = static_cast<char*>(destination_buffer.ptr) + destination_byte_offset;
            copy.bytes = bytes;
            batch_bytes += bytes;

            if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                RDMA_PROXY_LOG_INFO("nvlink_forward_round_robin iteration=", iteration,
                                    " local_rank=", config_.node_rank,
                                    " src_gpu=", config_.local_gpu_index,
                                    " dst_gpu=", dst_gpu,
                                    " peer_rank=", peer.peer_rank,
                                    " batch=", batch_index_in_iteration,
                                    " chunk=", chunk_index,
                                    " token_offset=", token_offset,
                                    " token_count=", config_.nvlink_forward_chunk_tokens,
                                    " peer_slot_offset=", legacy_peer_slot_offset,
                                    " bytes=", bytes,
                                    " src_addr=", reinterpret_cast<uintptr_t>(copy.src),
                                    " dst_addr=", reinterpret_cast<uintptr_t>(copy.dst));
            }
            launch_cuda_forward_copy_batch_async(
                copy,
                forwarding_stream_,
                config_.nvlink_forward_use_batch_api,
                config_.mock_mode);
            if (config_.nvlink_forward_completion_notifications_enabled) {
                NvlinkForwardNotification notification;
                notification.iteration = iteration;
                notification.batch_index = batch_index_in_iteration;
                notification.peer_slot = peer_slot;
                notification.start_token = token_offset;
                notification.num_tokens = config_.nvlink_forward_chunk_tokens;
                notification.byte_offset = destination_byte_offset;
                notification.bytes = bytes;
                notification.source_gpu = config_.local_gpu_index;
                notification.destination_gpu = dst_gpu;
                notification.peer_rank = peer.peer_rank;
                notification.flags = kNvlinkForwardRoundRobinFlag;
                notify_copy(notification);
            }
        }
    } else {
        const auto& routing_table = peer.forwarding_routing_table;
        if (routing_table.size() != forwarding_tokens_for_peer(peer)) {
            throw std::runtime_error("missing or mis-sized NVLink routing table for peer");
        }

        // Each routing row is one uint8_t for one received token. Columns
        // 0..num_gpus_per_node-2 map to local destination GPUs via
        // (local_gpu + 1 + column) % num_gpus_per_node. The remaining columns
        // are still generated and included in sorting, but are ignored for
        // forwarding because they do not represent unique peer GPUs.
        for (std::size_t destination_index = 0;
             destination_index < forwarding_destinations_.size();
             ++destination_index) {
            const auto& dst = forwarding_destinations_[destination_index];
            const auto& destination_buffer = forward_destination_buffer(dst, peer.peer_rank);
            // Exact source-node buffers are private to one global source GPU.
            // A manual wildcard destination retains the legacy peer-slot layout.
            const auto destination_slot_offset = destination_buffer.source_node_rank >= 0 ?
                std::size_t{0} : legacy_peer_slot_offset;
            const auto route_column =
                routing_column_for_gpu(config_.local_gpu_index, dst.gpu_index, config_.num_gpus_per_node);
            const int mapped_gpu =
                routing_column_to_gpu(config_.local_gpu_index, route_column, config_.num_gpus_per_node);
            if (mapped_gpu != dst.gpu_index) {
                throw std::runtime_error("NVLink routing destination mapping mismatch");
            }

            std::vector<CudaForwardCopy> copies;
            copies.reserve(batch_tokens);
            const auto destination_start_token = compact_router_destinations ?
                forwarding_compaction_next_destination_token_by_peer_[peer_slot][destination_index] :
                batch_start_token;
            const auto destination_base_offset =
                destination_slot_offset + destination_start_token * token_bytes;
            std::size_t routed_tokens = 0;
            std::size_t run_start_token = 0;
            std::size_t run_tokens = 0;
            auto flush_run = [&]() {
                if (run_tokens == 0) return;
                const auto source_byte_offset = run_start_token * token_bytes;
                const auto destination_byte_offset = destination_base_offset + routed_tokens * token_bytes;
                const auto bytes = run_tokens * token_bytes;
                if (source_byte_offset + bytes > buffers.recv.bytes ||
                    destination_byte_offset + bytes > destination_buffer.bytes) {
                    throw std::runtime_error("NVLink forwarding copy exceeds source or destination buffer size");
                }

                CudaForwardCopy copy;
                copy.src = static_cast<const char*>(buffers.recv.ptr) + source_byte_offset;
                copy.dst = static_cast<char*>(destination_buffer.ptr) + destination_byte_offset;
                copy.bytes = bytes;
                copies.push_back(copy);
                routed_tokens += run_tokens;
                run_tokens = 0;
            };

            for (std::size_t token = 0; token < batch_tokens; ++token) {
                const auto token_index = batch_start_token + token;
                if ((routing_table[token_index] & routing_column_mask(route_column)) == 0) {
                    flush_run();
                    continue;
                }

                if (run_tokens == 0) {
                    run_start_token = token_index;
                }
                ++run_tokens;
            }
            flush_run();

            if (compact_router_destinations) {
                forwarding_compaction_next_destination_token_by_peer_[peer_slot][destination_index] +=
                    routed_tokens;
            }

            if (copies.empty()) {
                if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                    RDMA_PROXY_LOG_INFO("nvlink_forward_route_empty iteration=", iteration,
                                        " local_rank=", config_.node_rank,
                                        " src_gpu=", config_.local_gpu_index,
                                        " dst_gpu=", dst.gpu_index,
                                        " peer_rank=", peer.peer_rank,
                                        " batch=", batch_index_in_iteration,
                                        " route_column=", route_column);
                }
                continue;
            }

            const auto bytes = routed_tokens * token_bytes;
            batch_bytes += bytes;
            if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                RDMA_PROXY_LOG_INFO("nvlink_forward iteration=", iteration,
                                    " local_rank=", config_.node_rank,
                                    " src_gpu=", config_.local_gpu_index,
                                    " dst_gpu=", dst.gpu_index,
                                    " peer_rank=", peer.peer_rank,
                                    " batch=", batch_index_in_iteration,
                                    " route_column=", route_column,
                                    " batch_start_token=", batch_start_token,
                                    " destination_start_token=", destination_start_token,
                                    " routed_tokens=", routed_tokens,
                                    " batch_entries=", copies.size(),
                                    " peer_slot_offset=", destination_slot_offset,
                                    " bytes=", bytes,
                                    " first_src_addr=", reinterpret_cast<uintptr_t>(copies.front().src),
                                    " first_dst_addr=", reinterpret_cast<uintptr_t>(copies.front().dst));
            }
            launch_cuda_forward_copy_batch_async(
                copies,
                forwarding_stream_,
                config_.nvlink_forward_use_batch_api,
                config_.mock_mode);
            if (config_.nvlink_forward_completion_notifications_enabled) {
                NvlinkForwardNotification notification;
                notification.iteration = iteration;
                notification.batch_index = batch_index_in_iteration;
                notification.peer_slot = peer_slot;
                notification.start_token = destination_start_token;
                notification.num_tokens = routed_tokens;
                notification.byte_offset = destination_base_offset;
                notification.bytes = bytes;
                notification.source_gpu = config_.local_gpu_index;
                notification.destination_gpu = dst.gpu_index;
                notification.peer_rank = peer.peer_rank;
                notification.flags = 0;
                notify_copy(notification);
            }
        }
        if (compact_router_destinations) {
            forwarding_compaction_next_source_token_by_peer_[peer_slot] += batch_tokens;
        }
    }
    complete_forwarding_round_records(completed_notifications, iteration, peer.peer_rank,
        peer_slot, batch_start_token + batch_tokens == forwarding_tokens_for_peer(peer));
    if (config_.nvlink_forward_ping_pong_enabled) {
        if (forwarding_rdma_owner_flush_required_) {
            // Submit all destination copies before flushing direct same-GPU
            // RDMA input visibility. Keep the flush before notification enqueue
            // and turn handoff, including batches with no destination copies.
            flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
        }
        completion.end = acquire_event();
        completion.end->record(forwarding_stream_);
        // Short batches use their end event, including batches with zero copies.
        // The end marker still captures previous work in the shared stream.
        if (!completion.handoff) completion.handoff = completion.end;
        // Commit one complete notification batch before complete_batch() can
        // pass the turn. Both dispatcher and submitting lane retain the end
        // event; the pool cannot reuse it until both release their leases.
        enqueue_forward_completion_notifications(
            std::move(completed_notifications), completion.end);
        completion.bytes = batch_bytes;
        forwarding_batches_in_flight_.fetch_add(1);
        return completion;
    }
    if (config_.nvlink_forward_synchronize_batches) {
        synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
        if (forwarding_rdma_owner_flush_required_) {
            // Unlike forwarded inputs, the direct same-local-GPU input has no
            // CUDA copy submission between CQ readiness and consumption by the
            // already-running GroupedGEMM. Make GPUDirect writes visible before
            // its notification can publish gather-table work.
            flush_gpudirect_rdma_writes(
                config_.cuda_device_id, config_.mock_mode);
        }
        const auto batch_timing_end = statistics_time();
        enqueue_forward_completion_notifications(std::move(completed_notifications));
        if (!config_.collect_statistics()) return completion;
        const auto batch_seconds = std::chrono::duration<double>(batch_timing_end - batch_timing_start).count();
        {
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            record_forwarding_batch(iteration, batch_bytes, 0, batch_seconds);
        }
        if (config_.nvlink_forward_log_batches) {
            const double batch_gbytes_per_sec = batch_seconds > 0.0 ? batch_bytes / batch_seconds / 1.0e9 : 0.0;
            const double batch_gbits_per_sec = batch_gbytes_per_sec * 8.0;
            RDMA_PROXY_LOG_INFO("nvlink_forward_batch_complete iteration=", iteration,
                                " local_rank=", config_.node_rank,
                                " local_gpu=", config_.local_gpu_index,
                                " peer_rank=", peer.peer_rank,
                                " batch=", batch_index_in_iteration,
                                " bytes=", batch_bytes,
                                " elapsed_us=", static_cast<uint64_t>(batch_seconds * 1.0e6),
                                " bandwidth_GBps=", std::fixed, std::setprecision(3), batch_gbytes_per_sec,
                                " bandwidth_gbps=", std::fixed, std::setprecision(3), batch_gbits_per_sec);
        }
    }
    return completion;
}

void Proxy::issue_local_router_forwarding_batch(
    uint64_t iteration,
    std::size_t batch_index_in_iteration,
    std::size_t batch_start_token,
    std::size_t batch_tokens,
    const ForwardPaddingBytes* padding) {
    std::lock_guard<std::mutex> stream_lock(forwarding_stream_mutex_);
    if (!local_router_staging_buffer_ || !local_router_staging_buffer_->ptr) {
        throw std::runtime_error("local router staging buffer is not initialized");
    }
    const auto routes = local_forwarding_masks();
    const auto forwarding_tokens = routes.size();
    if (batch_start_token > forwarding_tokens ||
        batch_tokens > forwarding_tokens - batch_start_token) {
        throw std::runtime_error("local router forwarding batch exceeds token range");
    }
    if (local_router_next_destination_token_.size() !=
        forwarding_destinations_.size()) {
        throw std::runtime_error("local router forwarding cursor count mismatch");
    }

    const auto token_bytes = config_.token_dimension * dtype_size(config_.dtype);
    const auto batch_timing_start = statistics_time();
    std::size_t batch_bytes = 0;
    std::vector<NvlinkForwardNotification> completed_notifications;

    // The source GPU consumes the complete local-node x3 sequence directly
    // from its staging buffer, just as it consumes a remote same-index RDMA
    // receive buffer directly.
    if (config_.nvlink_forward_completion_notifications_enabled &&
        !config_.router_local_input_early_ready_enabled) {
        NvlinkForwardNotification direct;
        direct.iteration = iteration;
        direct.batch_index = batch_index_in_iteration;
        direct.peer_slot = peers_.size();
        direct.start_token = batch_start_token;
        direct.num_tokens = batch_tokens;
        direct.byte_offset = batch_start_token * token_bytes;
        direct.bytes = batch_tokens * token_bytes;
        direct.source_gpu = config_.local_gpu_index;
        direct.destination_gpu = config_.local_gpu_index;
        direct.peer_rank = config_.node_rank;
        direct.flags = kDirectRdmaInputFlag;
        completed_notifications.push_back(direct);
    }

    for (std::size_t destination_index = 0;
         destination_index < forwarding_destinations_.size();
         ++destination_index) {
        const auto& dst = forwarding_destinations_[destination_index];
        const auto& destination_buffer = forward_destination_buffer(
            dst, config_.node_rank);
        const auto route_column = routing_column_for_gpu(
            config_.local_gpu_index,
            dst.gpu_index,
            config_.num_gpus_per_node);
        const auto destination_start_token =
            local_router_next_destination_token_[destination_index];
        const auto destination_base_offset = destination_start_token * token_bytes;

        std::vector<CudaForwardCopy> copies;
        copies.reserve(batch_tokens);
        std::size_t routed_tokens = 0;
        std::size_t run_start_token = 0;
        std::size_t run_tokens = 0;
        auto flush_run = [&]() {
            if (run_tokens == 0) return;
            const auto source_byte_offset = run_start_token * token_bytes;
            const auto destination_byte_offset =
                destination_base_offset + routed_tokens * token_bytes;
            const auto bytes = run_tokens * token_bytes;
            if (source_byte_offset + bytes > local_router_staging_buffer_->bytes ||
                destination_byte_offset + bytes > destination_buffer.bytes) {
                throw std::runtime_error(
                    "local router NVLink copy exceeds source or destination buffer");
            }
            copies.push_back(CudaForwardCopy{
                static_cast<char*>(destination_buffer.ptr) + destination_byte_offset,
                static_cast<const char*>(local_router_staging_buffer_->ptr) +
                    source_byte_offset,
                bytes});
            routed_tokens += run_tokens;
            run_tokens = 0;
        };

        for (std::size_t token = 0; token < batch_tokens; ++token) {
            const auto token_index = batch_start_token + token;
            if ((routes[token_index] &
                 routing_column_mask(route_column)) == 0) {
                flush_run();
                continue;
            }
            if (run_tokens == 0) run_start_token = token_index;
            ++run_tokens;
        }
        flush_run();
        local_router_next_destination_token_[destination_index] += routed_tokens;
        const auto bytes = routed_tokens * token_bytes;
        if (padding && destination_index + 1 < forwarding_destinations_.size() && (*padding)[destination_index]) {
            const auto tail = forward_padding_tail(destination_buffer, 0, destination_base_offset + bytes);
            copies.push_back(forward_padding_copy(destination_index, tail, (*padding)[destination_index]));
        }
        if (copies.empty()) continue;

        batch_bytes += bytes;
        launch_cuda_forward_copy_batch_async(
            copies,
            forwarding_stream_,
            config_.nvlink_forward_use_batch_api,
            config_.mock_mode);

        if (routed_tokens && config_.nvlink_forward_completion_notifications_enabled) {
            NvlinkForwardNotification notification;
            notification.iteration = iteration;
            notification.batch_index = batch_index_in_iteration;
            notification.peer_slot = peers_.size();
            notification.start_token = destination_start_token;
            notification.num_tokens = routed_tokens;
            notification.byte_offset = destination_base_offset;
            notification.bytes = bytes;
            notification.source_gpu = config_.local_gpu_index;
            notification.destination_gpu = dst.gpu_index;
            notification.peer_rank = config_.node_rank;
            notification.flags = 0;
            completed_notifications.push_back(notification);
        }
    }

    complete_forwarding_round_records(completed_notifications, iteration, config_.node_rank,
        peers_.size(), batch_start_token + batch_tokens == forwarding_tokens);
    // Completion notifications are enabled only with synchronized batches, so
    // their publication proves both the staging read and peer copies complete.
    synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
    const auto batch_timing_end = statistics_time();
    enqueue_forward_completion_notifications(std::move(completed_notifications));

    if (!config_.collect_statistics()) return;
    const auto batch_seconds = std::chrono::duration<double>(batch_timing_end - batch_timing_start).count();
    const auto padding_bytes = padding ? std::accumulate(padding->begin(), padding->end(), uint64_t{0}) : 0;
    std::lock_guard<std::mutex> stats_lock(forwarding_mutex_);
    record_forwarding_batch(iteration, batch_bytes, padding_bytes, batch_seconds);
}

void Proxy::request_local_router_input_ready(uint64_t iteration) {
    if (!config_.router_local_input_early_ready_enabled) return;
    if (!config_.router_local_input_staging_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled ||
        prepared_iteration_ != route_iteration(iteration) || (!iteration_prepared_ && !has_split_benchmark_route(route_iteration(iteration))) ||
        !local_router_input_staged_ || !local_router_staging_buffer_ ||
        !local_router_staging_buffer_->ptr) {
        throw std::runtime_error("early local input readiness requires this iteration's staged input");
    }
    if (iteration == std::numeric_limits<uint64_t>::max())
        throw std::runtime_error("early local input readiness epoch overflows");
    check_forwarding_error();
    if (forwarding_stop_.load() || nvlink_forward_notification_receiver_stop_.load())
        throw std::runtime_error("early local input readiness receiver is stopping");
    const auto marker = iteration + 1;
    const auto requested = local_router_input_early_ready_requested_.load(std::memory_order_acquire);
    if (marker < requested)
        throw std::runtime_error("cannot request stale early local input readiness");
    if (marker == requested) return;
    if (local_router_input_early_ready_completed_.load(std::memory_order_acquire) != requested)
        throw std::runtime_error("previous early local input readiness request is still pending");
    const auto local_x3 = active_routing().token_indices_view(config_.node_rank);
    const auto token_bytes = config_.token_dimension * dtype_size(config_.dtype);
    if (!token_bytes || local_x3.size() > config_.num_tokens ||
        local_x3.size() != local_forwarding_masks().size() ||
        local_x3.size() > local_router_staging_buffer_->bytes / token_bytes) {
        throw std::runtime_error("early local input readiness exceeds the staged x3 range");
    }
    // All coordinator-owned iteration/staging checks happen before release.
    // The receiver consumes only this payload and immutable source identity.
    local_router_input_early_ready_tokens_ = local_x3.size();
    local_router_input_early_ready_requested_.store(marker, std::memory_order_release);
}

bool Proxy::consume_local_router_input_ready() {
    if (!config_.router_local_input_early_ready_enabled) return false;
    const auto requested = local_router_input_early_ready_requested_.load(std::memory_order_acquire);
    const auto completed = local_router_input_early_ready_completed_.load(std::memory_order_relaxed);
    if (requested == completed) return false;
    if (requested < completed)
        throw std::runtime_error("early local input readiness mailbox epoch regressed");
    const auto tokens = local_router_input_early_ready_tokens_;
    if (local_router_input_early_ready_test_hook_) local_router_input_early_ready_test_hook_();
    {
        // Runs only on the notification receiver, before its ordinary queue
        // entries. Normal scheduling preserves partial-cluster and metadata
        // ordering; this local request implies no peer-copy completion.
        ScopedPreparedRange publication(config_.nvlink_forward_prepared_nvtx_enabled,
                                        "router/local_input_early_ready");
        dispatch_completion(config_.node_rank, config_.local_gpu_index, requested - 1, 0, tokens, true);
    }
    // Completion means all scheduler/table/ready submissions have returned.
    // Iteration reset can now synchronize their stream and reuse host storage.
    local_router_input_early_ready_completed_.store(requested, std::memory_order_release);
    return true;
}

void Proxy::wait_for_local_router_input_ready(uint64_t iteration) const {
    if (!config_.router_local_input_early_ready_enabled) return;
    if (iteration == std::numeric_limits<uint64_t>::max() ||
        local_router_input_early_ready_requested_.load(std::memory_order_acquire) != iteration + 1)
        throw std::runtime_error("early local input readiness wait has no matching request");
    const auto marker = iteration + 1;
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(config_.completion_timeout_ms);
    while (local_router_input_early_ready_completed_.load(std::memory_order_acquire) != marker) {
        check_forwarding_error();
        if (forwarding_stop_.load() || nvlink_forward_notification_receiver_stop_.load())
            throw std::runtime_error("early local input readiness wait cancelled during shutdown");
        if (local_router_input_early_ready_requested_.load(std::memory_order_acquire) != marker)
            throw std::runtime_error("early local input readiness request changed during wait");
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("timed out waiting for early local input readiness iteration=" +
                                     std::to_string(iteration));
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    check_forwarding_error();
}

void Proxy::process_local_router_forwarding_iteration(uint64_t iteration) {
    if (!config_.router_local_input_staging_enabled) return;
    if (!local_router_input_staged_) {
        throw std::runtime_error("local router input was not staged before forwarding");
    }
    std::fill(
        local_router_next_destination_token_.begin(),
        local_router_next_destination_token_.end(),
        std::size_t{0});
    const auto forwarding_tokens = local_forwarding_masks().size();
    const bool dynamic_threshold = nvlink_forward_dynamic_threshold_enabled(config_);
    if (dynamic_threshold || config_.nvlink_forward_preparation_enabled) {
        std::size_t next_chunk = 0;
        std::size_t batch_index = 0;
        while (next_chunk < local_router_forwarding_chunks_.size()) {
            auto batch_chunks = std::min(
                config_.nvlink_forward_preparation_enabled ?
                    prepared_batch_chunk_limit(config_, batch_index) : config_.nvlink_forward_max_threshold_chunks,
                local_router_forwarding_chunks_.size() - next_chunk);
            ForwardPaddingBytes padding{};
            const bool pad = pad_prepared_batch(config_, batch_index < 2) && prepared_forwarding_->padding_source;
            if (pad) {
                // The coordinator builds its copy lists one destination at a
                // time. Count the useful bytes before entering the barrier.
                const auto routes = local_forwarding_masks();
                const auto first = local_router_forwarding_chunks_[next_chunk].start_token;
                const auto& last = local_router_forwarding_chunks_[next_chunk + batch_chunks - 1];
                const auto row_bytes = config_.token_dimension * dtype_size(config_.dtype);
                for (std::size_t d = 0; d + 1 < forwarding_destinations_.size(); ++d) {
                    const auto mask = routing_column_mask(d);
                    for (auto row = first; row < last.start_token + last.num_tokens; ++row)
                        if (routes[row] & mask) padding[d] += row_bytes;
                }
                batch_chunks = synchronize_prepared_nvlink_batch_start(LocalNvlinkBatchSyncPhase::kLocalInputStaging,
                    iteration, batch_index + 1, batch_chunks, -1, &padding);
            } else {
                batch_chunks = synchronize_local_nvlink_batch_start(LocalNvlinkBatchSyncPhase::kLocalInputStaging,
                    iteration, batch_index, batch_index + 1, batch_chunks);
            }
            if (batch_chunks == 0 ||
                batch_chunks > local_router_forwarding_chunks_.size() - next_chunk) {
                throw std::runtime_error(
                    "local NVLink staging batch synchronization selected an invalid batch size");
            }
            const auto batch_start_token =
                local_router_forwarding_chunks_[next_chunk].start_token;
            const auto& last_chunk = local_router_forwarding_chunks_[
                next_chunk + batch_chunks - 1];
            const auto batch_end_token =
                last_chunk.start_token + last_chunk.num_tokens;
            issue_local_router_forwarding_batch(
                iteration,
                batch_index,
                batch_start_token,
                batch_end_token - batch_start_token,
                pad ? &padding : nullptr);
            next_chunk += batch_chunks;
            ++batch_index;
        }
    } else {
        const auto threshold = effective_nvlink_forward_threshold_tokens(config_);
        for (std::size_t start = 0, batch = 0;
             start < forwarding_tokens;
             start += threshold, ++batch) {
            synchronize_local_nvlink_batch_start(
                LocalNvlinkBatchSyncPhase::kLocalInputStaging,
                iteration,
                batch,
                batch + 1,
                0);
            issue_local_router_forwarding_batch(
                iteration,
                batch,
                start,
                std::min(threshold, forwarding_tokens - start));
        }
    }
    mark_local_nvlink_batch_phase_complete(
        LocalNvlinkBatchSyncPhase::kLocalInputStaging,
        iteration);
    local_router_forwarding_completed_iterations_.store(iteration + 1);
    if (prepared_forwarding_) {
        prepared_forwarding_->changed.notify_all();
        for (auto& lane : prepared_forwarding_->lanes) lane.changed.notify_all();
    }
}

void Proxy::initialize_prepared_forwarding() {
    prepared_forwarding_.reset(new PreparedForwardingState);
    auto& state = *prepared_forwarding_;
    if (config_.nvlink_forward_ping_pong2_enabled) {
        for (auto& lane : state.lanes) lane.slots.resize(config_.nvlink_forward_prepared_queue_depth);
    } else {
        state.slots.resize(config_.nvlink_forward_prepared_queue_depth);
    }
    // Dynamic routes are installed after persistent IPC/worker startup.
    std::size_t max_tokens = config_.router_dynamic_routing_enabled ? config_.num_tokens : 0;
    for (const auto& peer : peers_) {
        max_tokens = std::max(max_tokens, forwarding_tokens_for_peer(peer));
    }
    if (config_.nvlink_forward_local_staging_prepared_enabled)
        max_tokens = std::max(max_tokens, local_forwarding_masks().size());
    const auto max_batch_chunks = std::max(config_.nvlink_forward_prepared_batch_chunks,
                                           config_.nvlink_forward_prepared_first_two_batch_chunks);
    if (nvlink_forward_padding_enabled(config_) && forwarding_destinations_.size() > 1) {
        // Regular batches can also contribute to an opening RDMA round when
        // ranks used different numbers of batches during local staging.
        const bool mixed = config_.router_local_input_staging_enabled && !peers_.empty();
        const auto opening_chunks = mixed || config_.nvlink_forward_prepared_first_two_batch_padding_enabled ?
            prepared_batch_chunk_limit(config_, 0) : 0;
        const auto regular_chunks = mixed || config_.nvlink_forward_prepared_remaining_batch_padding_enabled ?
            config_.nvlink_forward_prepared_batch_chunks : 0;
        const auto rows = std::min(config_.num_tokens, std::max(opening_chunks, regular_chunks) * config_.tokens_per_chunk);
        state.padding_capacity = checked_multiply(rows, checked_multiply(config_.token_dimension,
            dtype_size(config_.dtype), "forwarding row bytes"), "forwarding padding capacity");
        state.padding_source = allocate_cuda_forward_padding(config_.cuda_device_id, state.padding_capacity,
                                                             config_.mock_mode);
    }
    max_tokens = std::min(max_tokens, max_batch_chunks * config_.tokens_per_chunk);
    // A selected/unselected alternating sequence maximizes consecutive runs.
    const auto max_segments = max_tokens / 2 + max_tokens % 2;
    auto reserve = [&](std::vector<PreparedForwardingBatch>& slots) {
        for (auto& slot : slots) {
            slot.destinations.resize(forwarding_destinations_.size());
            for (auto& destination : slot.destinations)
                destination.reserve(max_segments + (state.padding_source ? 1 : 0));
        }
    };
    reserve(state.slots);
    for (auto& lane : state.lanes) reserve(lane.slots);
}

std::size_t Proxy::initial_batches_used_by_local_staging(uint64_t iteration) const {
    if (!config_.router_local_input_staging_enabled ||
        (!config_.nvlink_forward_prepared_first_two_batch_chunks &&
         !nvlink_forward_padding_enabled(config_))) return 0;
    // Remote descriptors can be built while the coordinator is still copying local rows.
    // Count the first two nonempty local batches from the published route.
    const auto chunks = prepared_forwarding_->staging.epoch == iteration + 1 ?
        prepared_forwarding_->staging_chunks : local_router_forwarding_chunks_.size();
    if (!chunks) return 0;
    return chunks <= prepared_batch_chunk_limit(config_, 0) ? 1 : 2;
}

Proxy::ForwardPaddingTail Proxy::forward_padding_tail(
    const ForwardDestinationBufferState& buffer, std::size_t slice_offset, std::size_t compacted_end_bytes) const {
    if (!buffer.ptr || slice_offset > buffer.bytes)
        throw std::runtime_error("forwarding padding has no receive slice");
    // A manual destination can contain several peers' slices in the same buffer.
    const auto capacity = std::min(cuda_buffers_.token_buffer_bytes(), buffer.bytes - slice_offset);
    if (compacted_end_bytes > capacity)
        throw std::runtime_error("forwarding padding cursor exceeds receive slice");
    return {static_cast<char*>(buffer.ptr) + slice_offset + compacted_end_bytes,
            capacity - compacted_end_bytes};
}

CudaForwardCopy Proxy::forward_padding_copy(std::size_t slot, ForwardPaddingTail tail, std::size_t bytes) {
    auto& state = *prepared_forwarding_;
    if (bytes > state.padding_capacity)
        throw std::runtime_error("forwarding padding exceeds scratch capacity; check peer batch settings");
    if (bytes <= tail.capacity) return {tail.dst, state.padding_source.get(), bytes};
    // A larger peer round can exceed the remaining tail. Only the active submitter
    // accesses this scratch, and consecutive batches complete on the forwarding stream.
    auto& overflow = state.padding_overflow_destinations.at(slot);
    if (!overflow)
        overflow = allocate_cuda_forward_padding(forwarding_destinations_[slot].cuda_device_id,
                                                 state.padding_capacity, config_.mock_mode);
    return {overflow.get(), state.padding_source.get(), bytes};
}

void Proxy::synchronize_prepared_forwarding_batch(PreparedForwardingBatch& batch,
                                                 uint64_t phase_round, int lane) {
    if (!config_.nvlink_forward_local_batch_sync_enabled || config_.num_gpus_per_node <= 1) return;
    if (!local_iteration_sync_header_) throw std::runtime_error("prepared batch barrier requires local shared memory");
    const auto phase = batch.local_source ? LocalNvlinkBatchSyncPhase::kLocalInputStaging :
                                            LocalNvlinkBatchSyncPhase::kRemoteForwarding;
    const auto barrier_round = lane < 0 ? phase_round : batch.lane_round;
    const bool exchange_sizes = prepared_forwarding_->padding_source &&
        (phase_round <= 2 || config_.nvlink_forward_prepared_remaining_batch_padding_enabled);
    const bool opening = exchange_sizes && phase_round <= 2 &&
        (batch.local_source || initial_batches_used_by_local_staging(batch.iteration) + phase_round <= 2);
    const bool pad = exchange_sizes && pad_prepared_batch(config_, opening);
    const auto chunks = synchronize_prepared_nvlink_batch_start(phase, batch.iteration, barrier_round,
        batch.chunk_count, lane, exchange_sizes ? &batch.slot_bytes : nullptr, pad);
    if (!pad || !chunks) return;
    for (std::size_t d = 0; d + 1 < batch.destinations.size(); ++d) {
        if (batch.slot_bytes[d] == 0) continue;
        const auto copy = forward_padding_copy(d, batch.padding_tails[d], batch.slot_bytes[d]);
        batch.destinations[d].append(copy.dst, copy.src, copy.bytes);
        batch.padding_bytes += copy.bytes;
    }
}

void Proxy::prepare_forwarding_batch(
    PreparedForwardingBatch& batch, std::size_t peer_index,
    uint64_t iteration, PreparedBatchCursor cursor, std::size_t chunk_count) {
    const auto first_chunk = cursor.first_chunk;
    const bool local = config_.nvlink_forward_local_staging_prepared_enabled && peer_index == peers_.size();
    const auto& chunks = local ? local_router_forwarding_chunks_ : peers_.at(peer_index).receive_chunks;
    const bool packed_staging = local && prepared_forwarding_->staging.epoch == iteration + 1;
    const auto total_chunks = packed_staging ? prepared_forwarding_->staging_chunks : chunks.size();
    batch.local_source = local;
    batch.padding_bytes = 0;
    batch.local_phase_end = local && first_chunk + chunk_count == total_chunks;
    // Empty local sources still retire a phase marker, releasing other proxies' barriers.
    if (local && total_chunks == 0) {
        batch.iteration = iteration;
        batch.peer_index = peer_index;
        batch.first_chunk = batch.chunk_count = batch.batch_index = batch.bytes = batch.notification_count = 0;
        for (auto& destination : batch.destinations) destination.clear();
        complete_forwarding_round_records(batch.notifications.data(), batch.notification_count,
            iteration, config_.node_rank, peer_index, false, true);
        return;
    }
    if (chunk_count == 0 || first_chunk >= total_chunks || chunk_count > total_chunks - first_chunk) {
        throw std::runtime_error("invalid prepared forwarding chunk range");
    }
    const auto next_chunk = first_chunk + chunk_count;
    std::size_t start, end;
    TokenMaskView routes;
    if (packed_staging) {
        const auto& staging = prepared_forwarding_->staging;
        routes = {staging.x4, staging.rows};
        start = first_chunk * config_.tokens_per_chunk;
        end = next_chunk == total_chunks ? staging.rows : next_chunk * config_.tokens_per_chunk;
    } else {
        routes = local ? local_forwarding_masks() :
            TokenMaskView{peers_[peer_index].forwarding_routing_table.data(),
                          peers_[peer_index].forwarding_routing_table.size()};
        start = chunks[first_chunk].start_token;
        const auto& last = chunks[next_chunk - 1];
        end = last.start_token + last.num_tokens;
    }
    if (end > routes.size() || start >= end) {
        throw std::runtime_error("invalid prepared forwarding routing range");
    }
    auto& destination_cursors = local ? local_router_next_destination_token_ :
        forwarding_compaction_next_destination_token_by_peer_.at(peer_index);
    if (local) {
        // This producer publishes local chunks in order and owns these cursors.
        if (first_chunk == 0)
            std::fill(destination_cursors.begin(), destination_cursors.end(), 0);
    } else {
        auto& cursor_iteration = forwarding_compaction_iteration_by_peer_.at(peer_index);
        auto& source_cursor = forwarding_compaction_next_source_token_by_peer_.at(peer_index);
        if (cursor_iteration != iteration) {
            cursor_iteration = iteration;
            source_cursor = 0;
            std::fill(destination_cursors.begin(), destination_cursors.end(), 0);
        }
        if (source_cursor != start) throw std::runtime_error("prepared forwarding source is out of order");
    }
    const auto& source = local ? *local_router_staging_buffer_ : cuda_buffers_.peer_buffers().at(peer_index).recv;
    const int source_node = local ? config_.node_rank : peers_.at(peer_index).peer_rank;
    const auto token_bytes = config_.token_dimension * dtype_size(config_.dtype);
    batch.iteration = iteration;
    batch.peer_index = peer_index;
    batch.first_chunk = first_chunk;
    batch.chunk_count = chunk_count;
    batch.batch_index = cursor.batch_index;
    batch.bytes = 0;
    batch.notification_count = 0;
    auto notify = [&](int gpu, std::size_t token_start, std::size_t tokens,
                      std::size_t byte_offset, uint32_t flags) {
        if (!config_.nvlink_forward_completion_notifications_enabled) return;
        auto& entry = batch.notifications.at(batch.notification_count++);
        entry = {};
        entry.iteration = iteration;
        entry.batch_index = batch.batch_index;
        entry.peer_slot = peer_index;
        entry.start_token = token_start;
        entry.num_tokens = tokens;
        entry.byte_offset = byte_offset;
        entry.bytes = tokens * token_bytes;
        entry.source_gpu = config_.local_gpu_index;
        entry.destination_gpu = gpu;
        entry.peer_rank = source_node;
        entry.flags = flags;
    };
    // Remote direct inputs still require their RDMA visibility/completion path.
    // Only the immutable local staging source can have been published early.
    if (!local || !config_.router_local_input_early_ready_enabled)
        notify(config_.local_gpu_index, start, end - start, start * token_bytes, kDirectRdmaInputFlag);
    for (std::size_t d = 0; d < forwarding_destinations_.size(); ++d) {
        auto& arguments = batch.destinations[d];
        arguments.clear();
        const auto& destination = forwarding_destinations_[d];
        const auto& buffer = forward_destination_buffer(destination, source_node);
        const auto mask = routing_column_mask(routing_column_for_gpu(
            config_.local_gpu_index, destination.gpu_index, config_.num_gpus_per_node));
        const auto destination_start = destination_cursors[d];
        const auto slot_offset = buffer.source_node_rank >= 0 ? std::size_t{0} :
            checked_multiply(peer_index, cuda_buffers_.token_buffer_bytes(), "forwarding receive slice offset");
        const auto base = slot_offset + destination_start * token_bytes;
        std::size_t selected = 0;
        for (std::size_t token = start; token < end;) {
            if ((routes[token] & mask) == 0) { ++token; continue; }
            const auto run_start = token++;
            while (token < end && (routes[token] & mask) != 0) ++token;
            const auto source_offset = run_start * token_bytes;
            const auto destination_offset = base + selected * token_bytes;
            const auto bytes = (token - run_start) * token_bytes;
            if (source_offset > source.bytes || bytes > source.bytes - source_offset ||
                destination_offset > buffer.bytes || bytes > buffer.bytes - destination_offset) {
                throw std::runtime_error("prepared forwarding copy exceeds buffer bounds");
            }
            arguments.append(static_cast<char*>(buffer.ptr) + destination_offset,
                             static_cast<const char*>(source.ptr) + source_offset, bytes);
            selected += token - run_start;
        }
        destination_cursors[d] += selected;
        batch.bytes += selected * token_bytes;
        if (prepared_forwarding_->padding_source && d + 1 < batch.destinations.size() &&
            (cursor.batch_index < 2 || config_.nvlink_forward_prepared_remaining_batch_padding_enabled)) {
            batch.slot_bytes[d] = selected * token_bytes;
            batch.padding_tails[d] = forward_padding_tail(buffer, slot_offset, destination_cursors[d] * token_bytes);
        }
        if (selected != 0) notify(destination.gpu_index, destination_start, selected, base, 0);
    }
    complete_forwarding_round_records(batch.notifications.data(), batch.notification_count,
        iteration, source_node, peer_index, true, next_chunk == total_chunks);
    if (!local) forwarding_compaction_next_source_token_by_peer_[peer_index] = end;
}

bool Proxy::wait_for_local_staging_receivers(uint64_t iteration) {
    ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_receivers_ready");
    const auto marker = iteration + 1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config_.completion_timeout_ms);
    const bool backward = is_backward_epoch(iteration);
    if (!backward && prepared_forwarding_->staging.epoch == marker) {
        ScopedPreparedRange staging(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/staging_event_wait");
        while (!benchmark_staging_event_ready_(prepared_forwarding_->staging.staging_event, config_.mock_mode)) {
            if (forwarding_stop_.load() || prepared_forwarding_->failed.load()) return false;
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("timed out waiting for the local staging gather");
            cpu_relax();
        }
    }
    for (int gpu = 0; gpu < config_.num_gpus_per_node; ++gpu) {
        const auto* slot = local_iteration_sync_slot(gpu);
        const auto& arrival = slot->prepared_arrivals[
            static_cast<std::size_t>(LocalNvlinkBatchSyncPhase::kLocalInputStaging)];
        uint64_t polls = 0;
        while (atomic_load_u64(&arrival.iteration) < marker) {
            if (forwarding_stop_.load() || prepared_forwarding_->failed.load()) return false;
            // Epoch backward has no payload start barrier. Even if our own
            // payload has started, wait for each receiver. An older empty
            // sender can retire the phase without announcing round zero.
            if (backward) {
                if (atomic_load_u64(&slot->nvlink_local_staging_completed_iteration) >= marker) break;
            } else if (prepared_forwarding_->active_iteration.load(std::memory_order_acquire) >= marker) {
                return true;
            }
            if ((++polls & 0x3ffULL) == 0) {
                if (config_.nvlink_return_completion_notifications_enabled) drain_return_notifications();
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("timed out waiting for local staging receiver gpu=" +
                        std::to_string(gpu) + " iteration=" + std::to_string(iteration));
            }
            cpu_relax();
        }
    }
    return true;
}

bool Proxy::publish_prepared_forwarding_batch(uint64_t iteration, std::size_t peer_index,
    PreparedBatchCursor cursor, std::size_t count, std::size_t& published) {
    auto& state = *prepared_forwarding_;
    const bool atomic_ring = config_.nvlink_forward_prepared_atomic_ring_enabled;
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    std::size_t slot_index;
    if (atomic_ring) {
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(config_.completion_timeout_ms);
        if (published - state.retired.load(std::memory_order_acquire) == state.slots.size()) {
            ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled,
                                     "nvlink_prepare/queue_full_wait");
            uint64_t polls = 0;
            while (published - state.retired.load(std::memory_order_acquire) == state.slots.size()) {
                if (cancelled()) return false;
                if ((++polls & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error("timed out waiting for a free prepared forwarding slot");
                }
                cpu_relax();
            }
        }
        if (cancelled()) return false;
        slot_index = published % state.slots.size();
    } else {
        std::unique_lock<std::mutex> lock(state.mutex);
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(config_.completion_timeout_ms);
        while (!cancelled() && state.produced - state.consumed == state.slots.size()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("timed out waiting for a free prepared forwarding slot");
            }
            ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/queue_full_wait");
            state.changed.wait_for(lock, std::chrono::milliseconds(1));
        }
        if (cancelled()) return false;
        slot_index = state.produced % state.slots.size();
    }
    // No queue or stream lock while scanning metadata.
    ScopedPreparedRange prepare(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/build_batch");
    prepare_forwarding_batch(state.slots[slot_index], peer_index, iteration, cursor, count);
    prepare.end();
    ScopedPreparedRange publish(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/publish_batch");
    if (atomic_ring) {
        // Account before X can observe the descriptor and Y can retire it.
        forwarding_batches_in_flight_.fetch_add(1);
        state.published.store(++published, std::memory_order_release);
    } else {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (config_.nvlink_forward_submit_epilogue_enabled) {
            forwarding_batches_in_flight_.fetch_add(1);
        }
        ++state.produced; // mutex release publishes all argument arrays
    }
    if (!atomic_ring) state.changed.notify_all();
    return true;
}

void Proxy::prepared_forwarding_ready_loop() {
    auto& state = *prepared_forwarding_;
    const auto order = nvlink_forward_peer_order();
    std::vector<PreparedBatchCursor> cursors(peers_.size());
    std::size_t published = 0;
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    const auto wait_for_release = [&](uint64_t marker, bool local) {
        const auto ready = [&] {
            return state.active_iteration.load(std::memory_order_acquire) >= marker ||
                   (local && state.local_iteration.load(std::memory_order_acquire) >= marker);
        };
        if (config_.nvlink_forward_prepared_atomic_ring_enabled) {
            while (!ready() && !cancelled()) cpu_relax();
        } else {
            std::unique_lock<std::mutex> lock(state.mutex);
            while (!ready() && !cancelled()) state.changed.wait_for(lock, std::chrono::milliseconds(1));
        }
        return !cancelled();
    };
    for (uint64_t iteration = 0;
         !cancelled() && has_dispatch_budget(iteration);
         ++iteration) {
        const auto marker = iteration + 1;
        if (config_.nvlink_forward_local_staging_prepared_enabled) {
            if (!wait_for_release(marker, true)) return;
            const bool packed_staging = state.staging.epoch == marker;
            if (packed_staging) {
                // The first batch needs only its packed row range and seven cursors.
                local_router_next_destination_token_.resize(forwarding_destinations_.size());
            } else if (state.local_iteration.load(std::memory_order_acquire) == marker &&
                       !is_backward_epoch(iteration)) {
                // Only split forwards need the producer to build these tables.
                // Backward already installed them in arm_backward_receivers.
                prepare_local_forwarding_routing_table();
            }
            const auto chunks = packed_staging ? state.staging_chunks : local_router_forwarding_chunks_.size();
            PreparedBatchCursor local;
            do {
                const auto count = std::min(prepared_batch_chunk_limit(config_, local.batch_index),
                                            chunks - local.first_chunk);
                if (!publish_prepared_forwarding_batch(iteration, peers_.size(), local, count, published)) return;
                local.advance(count);
            } while (local.first_chunk < chunks);
        }

        // Wait outside the route lock so the coordinator can finish peer transport setup.
        if (!wait_for_release(marker, false)) return;
        auto routes_lock = lock_forwarding_routes();
        if (config_.router_dynamic_routing_enabled && routing_iteration_ != route_iteration(iteration))
            throw std::runtime_error("forwarding activated before installing the iteration routes");
        const auto required_count = config_.router_dynamic_routing_enabled ? 1 : marker;
        std::fill(cursors.begin(), cursors.end(), PreparedBatchCursor{});
        auto iteration_batch = initial_batches_used_by_local_staging(iteration);
        while (!cancelled()) {
            bool all_prepared = true;
            bool progressed = false;
            for (const auto p : order) {
                const auto& chunks = peers_[p].receive_chunks;
                auto& cursor = cursors[p];
                if (cursor.first_chunk == chunks.size()) continue;
                all_prepared = false;
                const auto count = std::min(prepared_batch_chunk_limit(config_, iteration_batch),
                                            chunks.size() - cursor.first_chunk);
                bool ready = true;
                for (std::size_t c = 0; c < count; ++c) {
                    if (!forwarding_chunk_available(peers_[p], chunks[cursor.first_chunk + c], required_count)) {
                        ready = false;
                        break;
                    }
                }
                if (!ready) continue;
                if (!publish_prepared_forwarding_batch(iteration, p, cursor, count, published)) return;
                cursor.advance(count);
                ++iteration_batch;
                progressed = true;
            }
            if (all_prepared) break;
            if (!progressed) {
                ScopedPreparedRange backoff(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/no_ready_batch_backoff");
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
        if (!cancelled() && config_.router_dynamic_routing_enabled) state.scanned_iteration.store(marker);
    }
}

void Proxy::ping_pong2_ready_loop() {
    auto& state = *prepared_forwarding_;
    uint64_t sequence = 0;
    const auto order = nvlink_forward_peer_order();
    std::vector<PreparedBatchCursor> cursors(peers_.size());
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    for (uint64_t iteration = 0;
         !cancelled() && has_dispatch_budget(iteration);
         ++iteration) {
        {
            std::unique_lock<std::mutex> lock(state.mutex);
            while (!cancelled() && state.active_iteration.load() < iteration + 1) {
                state.changed.wait_for(lock, std::chrono::milliseconds(1));
            }
        }
        if (cancelled()) return;
        uint64_t ordinal = 0; // Every iteration starts on A, even after an odd tail.
        const auto required_count = config_.router_dynamic_routing_enabled ? 1 : iteration + 1;
        auto routes_lock = lock_forwarding_routes();
        if (config_.router_dynamic_routing_enabled && routing_iteration_ != route_iteration(iteration))
            throw std::runtime_error("forwarding activated before installing the iteration routes");
        std::fill(cursors.begin(), cursors.end(), PreparedBatchCursor{});
        const auto initial_local_batches = initial_batches_used_by_local_staging(iteration);
        while (!cancelled()) {
            bool all_prepared = true;
            bool progressed = false;
            for (const auto p : order) {
                const auto& peer = peers_[p];
                const auto& chunks = peer.receive_chunks;
                auto& cursor = cursors[p];
                if (cursor.first_chunk == chunks.size()) continue;
                all_prepared = false;
                const auto count = std::min(prepared_batch_chunk_limit(config_, initial_local_batches + ordinal),
                                            chunks.size() - cursor.first_chunk);
                bool ready = true;
                for (std::size_t c = 0; c < count; ++c) {
                    if (!forwarding_chunk_available(peer, chunks[cursor.first_chunk + c], required_count)) {
                        ready = false;
                        break;
                    }
                }
                if (!ready) continue;
                auto& queue = state.lanes[ordinal % 2];
                std::size_t slot_index;
                {
                    std::unique_lock<std::mutex> lock(queue.mutex);
                    const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(config_.completion_timeout_ms);
                    while (!cancelled() && queue.produced - queue.consumed == queue.slots.size()) {
                        if (std::chrono::steady_clock::now() >= deadline) {
                            throw std::runtime_error("timed out waiting for a free prepared forwarding slot");
                        }
                        ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/queue_full_wait");
                        queue.changed.wait_for(lock, std::chrono::milliseconds(1));
                    }
                    if (cancelled()) return;
                    slot_index = queue.produced % queue.slots.size();
                }
                // No queue or stream lock while scanning metadata.
                ScopedPreparedRange prepare(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/build_batch");
                prepare_forwarding_batch(queue.slots[slot_index], p, iteration, cursor, count);
                queue.slots[slot_index].submission_sequence = sequence++;
                queue.slots[slot_index].lane_round = ordinal / 2 + 1;
                ++ordinal;
                prepare.end();
                ScopedPreparedRange publish(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/publish_batch");
                {
                    std::lock_guard<std::mutex> lock(queue.mutex);
                    forwarding_batches_in_flight_.fetch_add(1);
                    ++queue.produced; // mutex release publishes all argument arrays
                }
                queue.changed.notify_all();
                cursor.advance(count);
                progressed = true;
            }
            if (all_prepared) break;
            if (!progressed) {
                ScopedPreparedRange backoff(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepare/no_ready_batch_backoff");
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
        if (config_.router_dynamic_routing_enabled) state.scanned_iteration.store(iteration + 1);
    }
}

void Proxy::prepared_forwarding_loop() {
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    auto& state = *prepared_forwarding_;
    uint64_t current_iteration = std::numeric_limits<uint64_t>::max();
    uint64_t round = 0;
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    while (!cancelled()) {
        PreparedForwardingBatch* batch;
        {
            ScopedPreparedRange acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/acquire_next_batch");
            ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_lock");
            std::unique_lock<std::mutex> lock(state.mutex);
            queue_lock.end();
            while (!cancelled() && state.produced == state.consumed) {
                ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_empty_wait");
                state.changed.wait_for(lock, std::chrono::milliseconds(1));
            }
            if (cancelled()) return;
            batch = &state.slots[state.consumed % state.slots.size()];
            while (!cancelled() && config_.router_local_input_staging_enabled &&
                   local_router_forwarding_completed_iterations_.load() < batch->iteration + 1) {
                ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_staging_wait");
                state.changed.wait_for(lock, std::chrono::milliseconds(1));
            }
            if (cancelled()) return;
        }
        ScopedPreparedRange setup(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/iteration_bookkeeping");
        if (current_iteration != batch->iteration) {
            current_iteration = batch->iteration;
            round = 0;
        }
        setup.end();
        // Start-only in this mode: the immutable prepared range is never shrunk.
        ScopedPreparedRange barrier(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_batch_barrier");
        synchronize_prepared_forwarding_batch(*batch, ++round);
        barrier.end();
        const auto start = statistics_time();
        {
            ScopedPreparedRange stream_acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_lock");
            std::lock_guard<std::mutex> stream_lock(forwarding_stream_mutex_);
            stream_acquire.end();
            ScopedPreparedRange submit(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/submit_copies");
            for (auto& destination : batch->destinations) {
                launch_cuda_prepared_forward_batch_async(destination, forwarding_stream_, config_.mock_mode);
            }
            submit.end();
            ScopedPreparedRange sync(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_sync");
            synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
            sync.end();
            if (forwarding_rdma_owner_flush_required_) {
                ScopedPreparedRange flush(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/rdma_owner_flush");
                flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
            }
        }
        ScopedPreparedRange completion(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/completion_bookkeeping");
        const auto seconds = std::chrono::duration<double>(
            statistics_time() - start).count();
        completion.end();
        ScopedPreparedRange notifications(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_handoff");
        enqueue_prepared_notifications(batch->notifications.data(), batch->notification_count);
        notifications.end();
        {
            ScopedPreparedRange stats_range(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/completion_stats");
            ScopedPreparedRange stats_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stats_lock");
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            stats_lock.end();
            record_forwarding_batch(batch->iteration, batch->bytes, batch->padding_bytes, seconds);
            // These remain COMPLETED chunks, never preparation progress.
            forwarding_next_chunk_by_peer_[batch->peer_index] += batch->chunk_count;
        }
        ScopedPreparedRange logging(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/batch_counter_and_log");
        if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
        if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
            RDMA_PROXY_LOG_INFO("nvlink_forward_prepared_batch_complete iteration=", batch->iteration,
                " peer_rank=", peers_[batch->peer_index].peer_rank,
                " batch=", batch->batch_index, " chunks=", batch->chunk_count,
                " bytes=", batch->bytes, " padding_bytes=", batch->padding_bytes);
        }
        logging.end();
        ScopedPreparedRange release(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot");
        {
            ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot_lock");
            std::lock_guard<std::mutex> lock(state.mutex);
            queue_lock.end();
            ++state.consumed;
        }
        release.end();
        ScopedPreparedRange wake(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/wake_producer");
        state.changed.notify_all();
    }
}

void Proxy::submit_forwarding_loop() {
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    auto& state = *prepared_forwarding_;
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    if (uses_benchmark_staging_event()) {
        std::unique_lock<std::mutex> lock(state.mutex);
        // A caller that skips reservation releases its ordinary first route.
        while (!state.submitter_warmup.valid() && !state.local_iteration.load() && !state.active_iteration.load() &&
               !cancelled()) {
            state.changed.wait_for(lock, std::chrono::milliseconds(1));
            if (config_.nvlink_return_completion_notifications_enabled) {
                lock.unlock();
                drain_return_notifications();
                lock.lock();
            }
        }
        auto warmup = std::move(state.submitter_warmup);
        lock.unlock();
        if (warmup.valid() && !cancelled()) warmup();
    }
    uint64_t current_iteration = std::numeric_limits<uint64_t>::max();
    uint64_t round = 0;
    std::size_t submitted = 0;
    while (!cancelled()) {
        if (config_.nvlink_return_completion_notifications_enabled) drain_return_notifications();
        PreparedForwardingBatch* batch;
        {
            ScopedPreparedRange acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/acquire_next_batch");
            if (config_.nvlink_forward_prepared_atomic_ring_enabled) {
                if (state.published.load(std::memory_order_acquire) == submitted) {
                    ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled,
                                             "nvlink_prepared/queue_empty_wait");
                    while (state.published.load(std::memory_order_acquire) == submitted) {
                        if (cancelled()) return;
                        if (config_.nvlink_return_completion_notifications_enabled) drain_return_notifications();
                        cpu_relax();
                    }
                }
                if (cancelled()) return;
                batch = &state.slots[submitted % state.slots.size()];
                if (!batch->local_source && config_.router_local_input_staging_enabled &&
                    local_router_forwarding_completed_iterations_.load() < batch->iteration + 1) {
                    ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled,
                                             "nvlink_prepared/local_staging_wait");
                    while (local_router_forwarding_completed_iterations_.load() < batch->iteration + 1) {
                        if (cancelled()) return;
                        if (config_.nvlink_return_completion_notifications_enabled) drain_return_notifications();
                        cpu_relax();
                    }
                }
                if (cancelled()) return;
            } else {
                ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_lock");
                std::unique_lock<std::mutex> lock(state.mutex);
                queue_lock.end();
                while (!cancelled() && state.produced == submitted) {
                    if (config_.nvlink_return_completion_notifications_enabled) drain_return_notifications();
                    ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_empty_wait");
                    state.changed.wait_for(lock, std::chrono::milliseconds(1));
                }
                if (cancelled()) return;
                batch = &state.slots[submitted % state.slots.size()];
                while (!cancelled() && !batch->local_source && config_.router_local_input_staging_enabled &&
                       local_router_forwarding_completed_iterations_.load() < batch->iteration + 1) {
                    ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_staging_wait");
                    state.changed.wait_for(lock, std::chrono::milliseconds(1));
                }
                if (cancelled()) return;
            }
        }
        ScopedPreparedRange setup(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/iteration_bookkeeping");
        if (current_iteration != batch->iteration) {
            current_iteration = batch->iteration;
            round = 0;
        }
        setup.end();
        // Descriptors can be built while a destination is still resetting. Gate
        // the first submission, including an empty phase, before any peer-visible work.
        if (batch->local_source && batch->first_chunk == 0 &&
            state.local_iteration.load(std::memory_order_acquire) == batch->iteration + 1 &&
            !wait_for_local_staging_receivers(batch->iteration)) return;
        // Start-only in this mode: the immutable prepared range is never shrunk.
        ScopedPreparedRange barrier(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_batch_barrier");
        if (!batch->local_source || batch->chunk_count != 0) {
            synchronize_prepared_forwarding_batch(*batch, batch->local_source ? batch->batch_index + 1 : ++round);
        }
        barrier.end();
        if (cancelled()) return;
        const auto start = statistics_time();
        {
            ScopedPreparedRange stream_acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_lock");
            std::lock_guard<std::mutex> stream_lock(forwarding_stream_mutex_);
            stream_acquire.end();
            ScopedPreparedRange submit(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/submit_copies");
            for (auto& destination : batch->destinations) {
                launch_cuda_prepared_forward_batch_async(destination, forwarding_stream_, config_.mock_mode);
            }
            submit.end();
            if (config_.nvlink_forward_completion_mode == "stream_query") {
                ScopedPreparedRange query(config_.nvlink_forward_prepared_nvtx_enabled,
                                          "nvlink_prepared/stream_query");
                const auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(config_.completion_timeout_ms);
                uint64_t polls = 0;
                for (;;) {
                    if (cancelled()) {
                        // Finish in-flight peer writes before shutdown advertises sender_done.
                        synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
                        return;
                    }
                    if (query_cuda_stream(forwarding_stream_, config_.mock_mode)) break;
                    if ((++polls & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
                        throw std::runtime_error("timed out querying prepared forwarding stream completion");
                    }
                    cpu_relax();
                }
            } else {
                ScopedPreparedRange sync(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_sync");
                synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
                sync.end();
            }
        }
        if (config_.collect_statistics())
            batch->copy_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        // This is the last access to the slot by X: Y can immediately retire it.
        ScopedPreparedRange signal(config_.nvlink_forward_prepared_nvtx_enabled,
                                   "nvlink_submit_epilogue/copy_done_publish");
        state.copy_completed.store(++submitted, std::memory_order_release);
    }
}

void Proxy::epilogue_forwarding_loop() {
    auto& state = *prepared_forwarding_;
    std::size_t retired = 0;
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    while (!cancelled()) {
        {
            ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled,
                                     "nvlink_submit_epilogue/copy_done_wait");
            while (state.copy_completed.load(std::memory_order_acquire) == retired) {
                if (cancelled()) return;
                cpu_relax();
            }
        }
        if (cancelled()) return;
        auto* batch = &state.slots[retired % state.slots.size()];
        if (!batch->local_source && forwarding_rdma_owner_flush_required_) {
            ScopedPreparedRange flush(config_.nvlink_forward_prepared_nvtx_enabled,
                                      "nvlink_prepared/rdma_owner_flush");
            flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
        }
        const auto seconds = batch->copy_seconds;
        ScopedPreparedRange notifications(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_handoff");
        enqueue_prepared_notifications(batch->notifications.data(), batch->notification_count);
        notifications.end();
        {
            ScopedPreparedRange stats_range(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/completion_stats");
            ScopedPreparedRange stats_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stats_lock");
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            stats_lock.end();
            record_forwarding_batch(batch->iteration, batch->bytes, batch->padding_bytes, seconds,
                                    !batch->local_source || batch->chunk_count != 0);
            // These remain COMPLETED chunks, never preparation progress.
            if (!batch->local_source)
                forwarding_next_chunk_by_peer_[batch->peer_index] += batch->chunk_count;
        }
        ScopedPreparedRange logging(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/batch_counter_and_log");
        if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
        if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
            RDMA_PROXY_LOG_INFO("nvlink_forward_prepared_batch_complete iteration=", batch->iteration,
                " peer_rank=", batch->local_source ? config_.node_rank : peers_[batch->peer_index].peer_rank,
                " batch=", batch->batch_index, " chunks=", batch->chunk_count,
                " bytes=", batch->bytes, " padding_bytes=", batch->padding_bytes);
        }
        logging.end();
        if (batch->local_phase_end) {
            mark_local_nvlink_batch_phase_complete(LocalNvlinkBatchSyncPhase::kLocalInputStaging, batch->iteration);
            local_router_forwarding_completed_iterations_.store(batch->iteration + 1);
        }
        ScopedPreparedRange release(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot");
        if (config_.nvlink_forward_prepared_atomic_ring_enabled) {
            // Last slot access precedes this store. Preparation acquire-loads it
            // before overwriting either the descriptor or its argument arrays.
            state.retired.store(retired + 1, std::memory_order_release);
        } else {
            ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot_lock");
            std::lock_guard<std::mutex> lock(state.mutex);
            queue_lock.end();
            ++state.consumed;
        }
        release.end();
        ScopedPreparedRange wake(config_.nvlink_forward_prepared_nvtx_enabled &&
                                 !config_.nvlink_forward_prepared_atomic_ring_enabled,
                                 "nvlink_prepared/wake_producer");
        if (!config_.nvlink_forward_prepared_atomic_ring_enabled) state.changed.notify_all();
        ++retired;
        // Last: iteration completion must include notification enqueue and release.
        forwarding_batches_in_flight_.fetch_sub(1);
    }
}

void Proxy::ping_pong2_forwarding_loop(int lane) {
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    auto& state = *prepared_forwarding_;
    auto& queue = state.lanes[lane];
    const auto cancelled = [&] { return forwarding_stop_.load() || state.failed.load(); };
    while (!cancelled()) {
        PreparedForwardingBatch* batch;
        {
            ScopedPreparedRange acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/acquire_next_batch");
            ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_lock");
            std::unique_lock<std::mutex> lock(queue.mutex);
            queue_lock.end();
            while (!cancelled() && queue.produced == queue.consumed) {
                ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/queue_empty_wait");
                queue.changed.wait_for(lock, std::chrono::milliseconds(1));
            }
            if (cancelled()) return;
            batch = &queue.slots[queue.consumed % queue.slots.size()];
            while (!cancelled() && config_.router_local_input_staging_enabled &&
                   local_router_forwarding_completed_iterations_.load() < batch->iteration + 1) {
                ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_staging_wait");
                queue.changed.wait_for(lock, std::chrono::milliseconds(1));
            }
            if (cancelled()) return;
        }
        {
            ScopedPreparedRange wait(config_.nvlink_forward_prepared_nvtx_enabled,
                lane == 0 ? "nvlink_ping_pong2/handoff_wait_A" : "nvlink_ping_pong2/handoff_wait_B");
            const auto deadline = std::chrono::steady_clock::now() +
                std::chrono::milliseconds(config_.completion_timeout_ms);
            uint64_t polls = 0;
            while (state.next_sequence.load(std::memory_order_acquire) != batch->submission_sequence) {
                if (cancelled()) return;
                if ((++polls & 0x3ffULL) == 0 && std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error("timed out waiting for ping-pong2 handoff");
                }
                cpu_relax();
            }
            if (cancelled()) return;
        }
        ScopedPreparedRange barrier(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/local_batch_barrier");
        synchronize_prepared_forwarding_batch(*batch, 2 * (batch->lane_round - 1) + lane + 1, lane);
        barrier.end();
        const auto start = statistics_time();
        std::chrono::steady_clock::time_point copy_end;
        {
            ScopedPreparedRange stream_acquire(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_lock");
            std::lock_guard<std::mutex> stream_lock(forwarding_stream_mutex_);
            stream_acquire.end();
            ScopedPreparedRange submit(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/submit_copies");
            for (auto& destination : batch->destinations) {
                launch_cuda_prepared_forward_batch_async(destination, forwarding_stream_, config_.mock_mode);
            }
            submit.end();
            ScopedPreparedRange sync(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stream_sync");
            synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
            copy_end = statistics_time();
            sync.end();
        } // Unlock the stream before making the next lane runnable.
        {
            ScopedPreparedRange handoff(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_ping_pong2/handoff_publish");
            // Successful synchronization is the only point that authorizes the next batch.
            state.next_sequence.store(batch->submission_sequence + 1, std::memory_order_release);
        }
        if (forwarding_rdma_owner_flush_required_) {
            // This owner-scoped flush concerns the direct RDMA input, not the
            // next lane's CUDA copies. It must finish before this envelope is
            // visible to dispatch; dispatch preserves envelope order.
            ScopedPreparedRange flush(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/rdma_owner_flush");
            flush_gpudirect_rdma_writes(config_.cuda_device_id, config_.mock_mode);
        }
        ScopedPreparedRange completion(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/completion_bookkeeping");
        const auto seconds = std::chrono::duration<double>(
            copy_end - start).count();
        completion.end();
        ScopedPreparedRange notifications(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/notification_handoff");
        enqueue_prepared_notifications(batch->notifications.data(), batch->notification_count,
                                       lane, batch->submission_sequence);
        notifications.end();
        {
            ScopedPreparedRange stats_range(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/completion_stats");
            ScopedPreparedRange stats_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/stats_lock");
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            stats_lock.end();
            record_forwarding_batch(batch->iteration, batch->bytes, batch->padding_bytes, seconds);
            // These remain COMPLETED chunks, never preparation progress.
            forwarding_next_chunk_by_peer_[batch->peer_index] += batch->chunk_count;
        }
        ScopedPreparedRange logging(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/batch_counter_and_log");
        if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
        if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
            RDMA_PROXY_LOG_INFO("nvlink_forward_prepared_batch_complete iteration=", batch->iteration,
                " peer_rank=", peers_[batch->peer_index].peer_rank,
                " batch=", batch->batch_index, " chunks=", batch->chunk_count,
                " bytes=", batch->bytes, " padding_bytes=", batch->padding_bytes);
        }
        logging.end();
        ScopedPreparedRange release(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot");
        {
            ScopedPreparedRange queue_lock(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/release_slot_lock");
            std::lock_guard<std::mutex> lock(queue.mutex);
            queue_lock.end();
            ++queue.consumed;
        }
        release.end();
        ScopedPreparedRange wake(config_.nvlink_forward_prepared_nvtx_enabled, "nvlink_prepared/wake_producer");
        queue.changed.notify_all();
        // The coordinator must not retire the iteration while either lane
        // still owns a slot or owes notification/accounting work.
        forwarding_batches_in_flight_.fetch_sub(1);
    }
}

void Proxy::forwarding_ready_loop() {
    try {
        if (config_.nvlink_forward_preparation_enabled) {
            if (config_.nvlink_forward_ping_pong2_enabled) ping_pong2_ready_loop();
            else prepared_forwarding_ready_loop();
            return;
        }
        const auto peer_order = nvlink_forward_peer_order();
        const bool dynamic_threshold = nvlink_forward_dynamic_threshold_enabled(config_);
        const auto forward_threshold_tokens = effective_nvlink_forward_threshold_tokens(config_);
        const auto plan_iterations = config_.router_dynamic_routing_enabled ? 1 : config_.num_iterations;
        const bool finite_iterations = plan_iterations != 0;

        while (!forwarding_stop_.load()) {
            check_forwarding_error();
            auto routes_lock = lock_forwarding_routes();
            if (config_.router_dynamic_routing_enabled && !dynamic_payload_active_.load()) {
                routes_lock.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(10));
                continue;
            }
            bool progressed = false;
            for (const auto peer_index : peer_order) {
                if (peer_index >= forwarding_ready_peer_count_) {
                    throw std::runtime_error("NVLink forwarding ready peer index out of range");
                }

                const auto& peer = peers_[peer_index];
                const auto& chunks = peer.receive_chunks;
                const auto chunks_per_iteration = chunks.size();
                const auto forwarding_tokens = forwarding_tokens_for_peer(peer);
                const auto batches_per_iteration = dynamic_threshold || forwarding_tokens == 0 ?
                    std::size_t{0} :
                    (forwarding_tokens + forward_threshold_tokens - 1) / forward_threshold_tokens;
                const auto total_batches = finite_iterations ?
                    plan_iterations * batches_per_iteration : std::size_t{0};
                const auto total_chunks = finite_iterations ?
                    plan_iterations * chunks_per_iteration : std::size_t{0};
                if (chunks.empty()) continue;

                if (dynamic_threshold && config_.nvlink_forward_out_of_order_chunks_enabled) {
                    if (peer_index >= forwarding_out_of_order_peer_states_.size()) {
                        throw std::runtime_error("missing NVLink out-of-order forwarding state");
                    }
                    auto& state = forwarding_out_of_order_peer_states_[peer_index];
                    uint64_t pending_ack_sequence = 0;

                    const auto command_sequence =
                        forwarding_out_of_order_command_sequence_by_peer_[peer_index].load();
                    if (command_sequence > state.applied_batch_sequence) {
                        const auto command_start =
                            forwarding_out_of_order_command_start_by_peer_[peer_index].load();
                        const auto command_length =
                            forwarding_out_of_order_command_length_by_peer_[peer_index].load();
                        if (command_length == 0 || command_start + command_length > state.total_chunks) {
                            throw std::runtime_error("invalid NVLink out-of-order forwarded range command");
                        }
                        for (std::size_t i = 0; i < command_length; ++i) {
                            state.chunk_status[command_start + i].store(1);
                        }
                        state.applied_batch_sequence = command_sequence;
                        pending_ack_sequence = command_sequence;
                    }

                    if (pending_ack_sequence == 0) {
                        const auto published_length =
                            forwarding_out_of_order_current_length_by_peer_[peer_index].load();
                        const bool published_tail_ready =
                            forwarding_out_of_order_current_tail_ready_by_peer_[peer_index].load() != 0;
                        if (published_length >= config_.nvlink_forward_min_threshold_chunks ||
                            (published_tail_ready && published_length > 0)) {
                            continue;
                        }
                    }

                    const auto issued_chunks =
                        forwarding_out_of_order_issued_chunks_by_peer_[peer_index].load();
                    if (finite_iterations && issued_chunks >= total_chunks) {
                        continue;
                    }
                    const auto active_iteration = issued_chunks / chunks_per_iteration;
                    const auto active_iteration_start = active_iteration * chunks_per_iteration;
                    const auto active_iteration_end = active_iteration_start + chunks_per_iteration;

                    std::size_t best_start = 0;
                    std::size_t best_length = 0;
                    bool best_tail_ready = false;
                    bool any_unforwarded = false;
                    bool all_unforwarded_ready = true;
                    for (std::size_t global_chunk = active_iteration_start;
                         global_chunk < active_iteration_end;
                         ++global_chunk) {
                        const auto status = state.chunk_status[global_chunk].load();
                        if (status == 1) continue;
                        any_unforwarded = true;
                        if (status == -1) {
                            all_unforwarded_ready = false;
                        }
                    }
                    std::size_t run_start = 0;
                    std::size_t run_length = 0;
                    auto flush_run = [&]() {
                        if (run_length == 0) return;
                        if (best_length == 0 &&
                            (run_length >= config_.nvlink_forward_min_threshold_chunks ||
                             (any_unforwarded && all_unforwarded_ready))) {
                            best_start = run_start;
                            best_length = run_length;
                            best_tail_ready = any_unforwarded && all_unforwarded_ready;
                        }
                        run_length = 0;
                    };
                    for (std::size_t global_chunk = active_iteration_start;
                         global_chunk < active_iteration_end;
                         ++global_chunk) {
                        const bool available = state.chunk_status[global_chunk].load() == 0;
                        if (!available) {
                            flush_run();
                            if (best_length != 0) break;
                            continue;
                        }
                        if (run_length == 0) {
                            run_start = global_chunk;
                        }
                        ++run_length;
                    }
                    if (best_length == 0) {
                        flush_run();
                    }

                    const auto current_version =
                        forwarding_out_of_order_current_version_by_peer_[peer_index].load();
                    forwarding_out_of_order_current_version_by_peer_[peer_index].store(current_version + 1);
                    forwarding_out_of_order_current_start_by_peer_[peer_index].store(best_start);
                    forwarding_out_of_order_current_end_by_peer_[peer_index].store(
                        best_length == 0 ? best_start : best_start + best_length - 1);
                    forwarding_out_of_order_current_length_by_peer_[peer_index].store(best_length);
                    forwarding_out_of_order_current_tail_ready_by_peer_[peer_index].store(
                        best_tail_ready ? 1 : 0);
                    forwarding_out_of_order_current_version_by_peer_[peer_index].store(current_version + 2);
                    if (pending_ack_sequence != 0) {
                        forwarding_out_of_order_ready_next_batch_by_peer_[peer_index].store(pending_ack_sequence);
                        forwarding_out_of_order_command_ack_by_peer_[peer_index].store(pending_ack_sequence);
                    }
                    progressed = true;
                } else if (dynamic_threshold) {
                    auto next_ready_chunk =
                        forwarding_ready_chunks_by_peer_[peer_index].load();
                    if (finite_iterations && next_ready_chunk >= total_chunks) {
                        continue;
                    }

                    std::size_t advanced = 0;
                    const auto availability_start = statistics_time();
                    while (!forwarding_stop_.load()) {
                        if (finite_iterations && next_ready_chunk >= total_chunks) {
                            break;
                        }
                        const uint64_t iteration =
                            static_cast<uint64_t>(next_ready_chunk / chunks_per_iteration);
                        const auto chunk_in_iteration = next_ready_chunk % chunks_per_iteration;
                        const auto required_count = config_.router_dynamic_routing_enabled ? 1 : iteration + 1;
                        if (!forwarding_chunk_available(
                                peer,
                                chunks[chunk_in_iteration],
                                required_count)) {
                            break;
                        }
                        ++next_ready_chunk;
                        ++advanced;
                    }
                    record_availability(availability_start);

                    if (advanced == 0) {
                        continue;
                    }

                    forwarding_ready_chunks_by_peer_[peer_index].store(next_ready_chunk);
                    progressed = true;
                } else {
                    const auto next_batch =
                        forwarding_ready_batches_by_peer_[peer_index].load();
                    if (finite_iterations && next_batch >= total_batches) {
                        continue;
                    }

                    const uint64_t iteration = config_.router_dynamic_routing_enabled ?
                        *routing_iteration_ : static_cast<uint64_t>(next_batch / batches_per_iteration);
                    const auto batch_in_iteration = next_batch % batches_per_iteration;
                    const auto batch_start_token =
                        batch_in_iteration * forward_threshold_tokens;
                    const auto batch_tokens =
                        std::min(forward_threshold_tokens, forwarding_tokens - batch_start_token);
                    const auto required_count = config_.router_dynamic_routing_enabled ? 1 : iteration + 1;

                    const auto availability_start = statistics_time();
                    const bool batch_available = forwarding_batch_available(
                        peer,
                        chunks,
                        batch_start_token,
                        batch_tokens,
                        required_count);
                    record_availability(availability_start);

                    if (!batch_available) {
                        continue;
                    }

                    forwarding_ready_batches_by_peer_[peer_index].store(next_batch + 1);
                    progressed = true;
                }
            }
            if (!progressed) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
    } catch (const std::exception& e) {
        set_forwarding_error(e.what());
    }
}

void Proxy::record_out_of_order_forwarding_arrival(
    std::size_t peer_index,
    std::size_t chunk_index) {
    if (!config_.nvlink_forward_out_of_order_chunks_enabled ||
        forwarding_stop_.load() ||
        peer_index >= forwarding_out_of_order_peer_states_.size()) {
        return;
    }
    auto& state = forwarding_out_of_order_peer_states_[peer_index];
    if (!state.arrivals_by_chunk || !state.chunk_status ||
        chunk_index >= state.chunks_per_iteration) {
        return;
    }
    const auto arrival_count = state.arrivals_by_chunk[chunk_index].fetch_add(1) + 1;
    if (arrival_count == 0 || arrival_count > config_.num_iterations) {
        return;
    }
    const auto global_chunk =
        static_cast<std::size_t>(arrival_count - 1) * state.chunks_per_iteration + chunk_index;
    if (global_chunk >= state.total_chunks) {
        return;
    }
    int8_t expected = -1;
    state.chunk_status[global_chunk].compare_exchange_strong(expected, 0);
}

void Proxy::forwarding_loop(int lane) {
    try {
        if (config_.nvlink_forward_preparation_enabled) {
            if (config_.nvlink_forward_submit_epilogue_enabled) {
                if (lane == 0) submit_forwarding_loop();
                else epilogue_forwarding_loop();
            }
            else if (config_.nvlink_forward_ping_pong2_enabled) ping_pong2_forwarding_loop(lane);
            else prepared_forwarding_loop();
            return;
        }
        select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        const auto peer_order = nvlink_forward_peer_order();
        const bool dynamic_threshold = nvlink_forward_dynamic_threshold_enabled(config_);
        const auto forward_threshold_tokens = effective_nvlink_forward_threshold_tokens(config_);
        const auto plan_iterations = config_.router_dynamic_routing_enabled ? 1 : config_.num_iterations;
        const bool finite_iterations = plan_iterations != 0;
        uint64_t legacy_sync_iteration = std::numeric_limits<uint64_t>::max();
        uint64_t legacy_sync_round = 0;
        auto& local_batch_sync_iteration = forwarding_ping_pong_ ?
            forwarding_ping_pong_->iteration : legacy_sync_iteration;
        auto& local_batch_sync_round = forwarding_ping_pong_ ?
            forwarding_ping_pong_->round : legacy_sync_round;
        auto pass_turn = [&](std::shared_ptr<CudaForwardEvent> event, int next_lane) {
            auto& state = *forwarding_ping_pong_;
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                state.handoff = std::move(event);
                state.turn = next_lane;
            }
            state.changed.notify_all();
        };
        auto complete_batch = [&](ForwardingBatchCompletion completion) {
            if (!forwarding_ping_pong_) return;
            // All copies, events, notifications, and source/destination cursors
            // are committed before releasing the next producer.
            pass_turn(std::move(completion.handoff), 1 - lane);
            wait_for_forward_event(completion.end);
            const auto seconds = std::chrono::duration<double>(statistics_time() - completion.start).count();
            if (config_.collect_statistics()) {
                std::lock_guard<std::mutex> lock(forwarding_mutex_);
                record_forwarding_batch(completion.iteration, completion.bytes, 0, seconds);
            }
            forwarding_batches_in_flight_.fetch_sub(1);
            if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                RDMA_PROXY_LOG_INFO("nvlink_forward_ping_pong_batch_complete iteration=", completion.iteration,
                                    " local_gpu=", config_.local_gpu_index,
                                    " lane=", lane == 0 ? "A" : "B",
                                    " bytes=", completion.bytes,
                                    " elapsed_us=", static_cast<uint64_t>(seconds * 1.0e6));
            }
        };
        auto next_local_batch_sync_round = [&](uint64_t iteration) {
            if (iteration != local_batch_sync_iteration) {
                if (local_batch_sync_iteration != std::numeric_limits<uint64_t>::max() &&
                    iteration < local_batch_sync_iteration) {
                    throw std::runtime_error(
                        "local NVLink forwarding batch iteration moved backwards");
                }
                local_batch_sync_iteration = iteration;
                local_batch_sync_round = 0;
            }
            return ++local_batch_sync_round;
        };

        while (!forwarding_stop_.load()) {
            check_forwarding_error();
            if (forwarding_ping_pong_) {
                auto& state = *forwarding_ping_pong_;
                std::shared_ptr<CudaForwardEvent> handoff;
                {
                    std::unique_lock<std::mutex> lock(state.mutex);
                    state.changed.wait_for(lock, std::chrono::milliseconds(1), [&] {
                        return forwarding_stop_.load() || state.turn == lane;
                    });
                    if (forwarding_stop_.load()) return;
                    if (state.turn != lane) continue;
                    handoff = std::move(state.handoff);
                }
                if (handoff) {
                    check_forwarding_error();
                    {
#if RDMA_PROXY_HAVE_CUDA
                        ScopedHandoffWaitRange range(lane);
#endif
                        // Includes waiting for the shared event's mutex, or
                        // observing completion already established by dispatch.
                        handoff->synchronize();
                    }
                    check_forwarding_error();
                }
            }
            auto routes_lock = lock_forwarding_routes();
            if (config_.router_dynamic_routing_enabled && !dynamic_payload_active_.load()) {
                routes_lock.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(10));
                continue;
            }
            bool progressed = false;
            for (const auto peer_index : peer_order) {
                if (peer_index >= forwarding_ready_peer_count_) {
                    throw std::runtime_error("NVLink forwarding ready peer index out of range");
                }
                const auto& peer = peers_[peer_index];
                const auto& chunks = peer.receive_chunks;
                const auto chunks_per_iteration = chunks.size();
                const auto forwarding_tokens = forwarding_tokens_for_peer(peer);
                const auto batches_per_iteration = dynamic_threshold || forwarding_tokens == 0 ?
                    std::size_t{0} :
                    (forwarding_tokens + forward_threshold_tokens - 1) / forward_threshold_tokens;
                const auto total_batches = finite_iterations ?
                    plan_iterations * batches_per_iteration : std::size_t{0};
                const auto total_chunks = finite_iterations ?
                    plan_iterations * chunks_per_iteration : std::size_t{0};
                if (chunks.empty()) continue;

                if (dynamic_threshold && config_.nvlink_forward_out_of_order_chunks_enabled) {
                    uint64_t next_batch = 0;
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        next_batch = forwarding_out_of_order_next_batch_by_peer_.at(peer_index);
                    }
                    const auto ready_next_batch =
                        forwarding_out_of_order_ready_next_batch_by_peer_[peer_index].load();
                    if (ready_next_batch != next_batch) {
                        continue;
                    }
                    if (finite_iterations) {
                        const auto issued_chunks =
                            forwarding_out_of_order_issued_chunks_by_peer_[peer_index].load();
                        if (issued_chunks >= total_chunks) {
                            continue;
                        }
                    }

                    std::size_t current_start = 0;
                    std::size_t current_length = 0;
                    bool tail_ready = false;
                    bool snapshot_valid = false;
                    for (int attempt = 0; attempt < 4; ++attempt) {
                        const auto version_before =
                            forwarding_out_of_order_current_version_by_peer_[peer_index].load();
                        if ((version_before & 1ULL) != 0) {
                            cpu_relax();
                            continue;
                        }
                        current_start =
                            forwarding_out_of_order_current_start_by_peer_[peer_index].load();
                        current_length =
                            forwarding_out_of_order_current_length_by_peer_[peer_index].load();
                        tail_ready =
                            forwarding_out_of_order_current_tail_ready_by_peer_[peer_index].load() != 0;
                        const auto version_after =
                            forwarding_out_of_order_current_version_by_peer_[peer_index].load();
                        if (version_before == version_after && (version_after & 1ULL) == 0) {
                            snapshot_valid = true;
                            break;
                        }
                        cpu_relax();
                    }
                    if (!snapshot_valid) {
                        continue;
                    }
                    if (current_length == 0) {
                        continue;
                    }

                    std::size_t batch_chunks =
                        std::min(current_length, config_.nvlink_forward_max_threshold_chunks);
                    if (batch_chunks < config_.nvlink_forward_min_threshold_chunks) {
                        if (!tail_ready) {
                            continue;
                        }
                        batch_chunks = current_length;
                    }
                    if (batch_chunks == 0) {
                        continue;
                    }

                    const uint64_t iteration = static_cast<uint64_t>(current_start / chunks_per_iteration);
                    const auto chunk_in_iteration = current_start % chunks_per_iteration;
                    if (chunk_in_iteration + batch_chunks > chunks_per_iteration) {
                        throw std::runtime_error("NVLink out-of-order forwarding batch crosses iteration boundary");
                    }
                    if (config_.router_local_input_staging_enabled &&
                        local_router_forwarding_completed_iterations_.load() < iteration + 1) {
                        continue;
                    }

                    // Every iteration starts with lane A even when proxies
                    // retired after different numbers of batches last time.
                    if (forwarding_ping_pong_ && lane != 0 &&
                        iteration != local_batch_sync_iteration) {
                        pass_turn({}, 0);
                        progressed = true;
                        break;
                    }

                    if (config_.nvlink_forward_local_batch_sync_enabled) {
                        batch_chunks = synchronize_local_nvlink_batch_start(
                            LocalNvlinkBatchSyncPhase::kRemoteForwarding,
                            iteration,
                            chunk_in_iteration,
                            next_local_batch_sync_round(iteration),
                            batch_chunks);
                    }
                    if (batch_chunks == 0 || batch_chunks > current_length ||
                        chunk_in_iteration + batch_chunks > chunks_per_iteration) {
                        throw std::runtime_error("local NVLink forwarding batch synchronization selected "
                                                 "an invalid out-of-order batch size");
                    }

                    const auto command_sequence = next_batch + 1;
                    forwarding_out_of_order_command_start_by_peer_[peer_index].store(current_start);
                    forwarding_out_of_order_command_length_by_peer_[peer_index].store(batch_chunks);
                    forwarding_out_of_order_command_sequence_by_peer_[peer_index].store(command_sequence);

                    const auto batch_start_token = chunks[chunk_in_iteration].start_token;
                    const auto last_chunk = chunk_in_iteration + batch_chunks - 1;
                    const auto batch_end_token =
                        chunks[last_chunk].start_token + chunks[last_chunk].num_tokens;
                    const auto batch_tokens = batch_end_token - batch_start_token;

                    if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                        RDMA_PROXY_LOG_INFO("nvlink_forward_out_of_order_batch_ready iteration=", iteration,
                                            " local_rank=", config_.node_rank,
                                            " local_gpu=", config_.local_gpu_index,
                                            " peer_rank=", peer.peer_rank,
                                            " batch_sequence=", command_sequence,
                                            " batch_start_chunk=", chunk_in_iteration,
                                            " global_start_chunk=", current_start,
                                            " batch_chunks=", batch_chunks,
                                            " available_run_chunks=", current_length,
                                            " batch_start_token=", batch_start_token,
                                            " batch_tokens=", batch_tokens);
                    }
                    auto completion = issue_forwarding_batch(
                        peer,
                        cuda_buffers_.peer_buffers()[peer_index],
                        iteration,
                        chunk_in_iteration,
                        batch_start_token,
                        batch_tokens);
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        forwarding_out_of_order_next_batch_by_peer_.at(peer_index) = command_sequence;
                    }
                    forwarding_out_of_order_issued_chunks_by_peer_[peer_index].fetch_add(batch_chunks);
                    if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
                    complete_batch(std::move(completion));
                    progressed = true;
                } else if (dynamic_threshold) {
                    std::size_t next_chunk = 0;
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        next_chunk = forwarding_next_chunk_by_peer_.at(peer_index);
                    }
                    if (finite_iterations && next_chunk >= total_chunks) {
                        continue;
                    }

                    const uint64_t iteration = config_.router_dynamic_routing_enabled ?
                        *routing_iteration_ : static_cast<uint64_t>(next_chunk / chunks_per_iteration);
                    const auto chunk_in_iteration = next_chunk % chunks_per_iteration;
                    const auto iteration_end_chunk = config_.router_dynamic_routing_enabled ?
                        chunks_per_iteration : (static_cast<std::size_t>(iteration) + 1) * chunks_per_iteration;
                    const auto ready_chunks =
                        forwarding_ready_chunks_by_peer_[peer_index].load();
                    if (next_chunk >= ready_chunks) {
                        continue;
                    }

                    const auto available_chunks =
                        std::min(ready_chunks, iteration_end_chunk) - next_chunk;
                    const auto remaining_chunks = iteration_end_chunk - next_chunk;
                    std::size_t batch_chunks =
                        std::min(available_chunks, config_.nvlink_forward_max_threshold_chunks);
                    const bool final_iteration_tail_ready =
                        available_chunks == remaining_chunks &&
                        remaining_chunks < config_.nvlink_forward_min_threshold_chunks;
                    if (batch_chunks < config_.nvlink_forward_min_threshold_chunks) {
                        if (!final_iteration_tail_ready) {
                            continue;
                        }
                        batch_chunks = remaining_chunks;
                    }
                    if (batch_chunks == 0) {
                        continue;
                    }
                    if (config_.router_local_input_staging_enabled &&
                        local_router_forwarding_completed_iterations_.load() < iteration + 1) {
                        continue;
                    }

                    // Every iteration starts with lane A even when proxies
                    // retired after different numbers of batches last time.
                    if (forwarding_ping_pong_ && lane != 0 &&
                        iteration != local_batch_sync_iteration) {
                        pass_turn({}, 0);
                        progressed = true;
                        break;
                    }

                    if (config_.nvlink_forward_local_batch_sync_enabled) {
                        batch_chunks = synchronize_local_nvlink_batch_start(
                            LocalNvlinkBatchSyncPhase::kRemoteForwarding,
                            iteration,
                            chunk_in_iteration,
                            next_local_batch_sync_round(iteration),
                            batch_chunks);
                    }
                    if (batch_chunks == 0 || batch_chunks > available_chunks) {
                        throw std::runtime_error("local NVLink forwarding batch synchronization selected "
                                                 "an invalid dynamic batch size");
                    }

                    const auto batch_start_token = chunks[chunk_in_iteration].start_token;
                    const auto last_chunk = chunk_in_iteration + batch_chunks - 1;
                    const auto batch_end_token =
                        chunks[last_chunk].start_token + chunks[last_chunk].num_tokens;
                    const auto batch_tokens = batch_end_token - batch_start_token;

                    if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                        RDMA_PROXY_LOG_INFO("nvlink_forward_dynamic_batch_ready iteration=", iteration,
                                            " local_rank=", config_.node_rank,
                                            " local_gpu=", config_.local_gpu_index,
                                            " peer_rank=", peer.peer_rank,
                                            " batch_start_chunk=", chunk_in_iteration,
                                            " batch_chunks=", batch_chunks,
                                            " available_chunks=", available_chunks,
                                            " batch_start_token=", batch_start_token,
                                            " batch_tokens=", batch_tokens);
                    }
                    auto completion = issue_forwarding_batch(
                        peer,
                        cuda_buffers_.peer_buffers()[peer_index],
                        iteration,
                        chunk_in_iteration,
                        batch_start_token,
                        batch_tokens);
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        forwarding_next_chunk_by_peer_.at(peer_index) = next_chunk + batch_chunks;
                    }
                    if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
                    complete_batch(std::move(completion));
                    progressed = true;
                } else {
                    std::size_t next_batch = 0;
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        next_batch = forwarding_next_batch_by_peer_.at(peer_index);
                    }
                    if (finite_iterations && next_batch >= total_batches) {
                        continue;
                    }

                    const uint64_t iteration = config_.router_dynamic_routing_enabled ?
                        *routing_iteration_ : static_cast<uint64_t>(next_batch / batches_per_iteration);
                    const auto batch_in_iteration = next_batch % batches_per_iteration;
                    const auto batch_start_token =
                        batch_in_iteration * forward_threshold_tokens;
                    const auto batch_tokens =
                        std::min(forward_threshold_tokens, forwarding_tokens - batch_start_token);
                    if (config_.router_local_input_staging_enabled &&
                        local_router_forwarding_completed_iterations_.load() < iteration + 1) {
                        continue;
                    }
                    const auto ready_batches =
                        forwarding_ready_batches_by_peer_[peer_index].load();
                    if (next_batch >= ready_batches) {
                        continue;
                    }

                    if (config_.collect_statistics() && config_.nvlink_forward_log_batches) {
                        RDMA_PROXY_LOG_INFO("nvlink_forward_batch_ready iteration=", iteration,
                                            " local_rank=", config_.node_rank,
                                            " local_gpu=", config_.local_gpu_index,
                                            " peer_rank=", peer.peer_rank,
                                            " batch=", batch_in_iteration,
                                            " batch_start_token=", batch_start_token,
                                            " batch_tokens=", batch_tokens);
                    }
                    // Every iteration starts with lane A even when proxies
                    // retired after different numbers of batches last time.
                    if (forwarding_ping_pong_ && lane != 0 &&
                        iteration != local_batch_sync_iteration) {
                        pass_turn({}, 0);
                        progressed = true;
                        break;
                    }

                    if (config_.nvlink_forward_local_batch_sync_enabled) {
                        synchronize_local_nvlink_batch_start(
                            LocalNvlinkBatchSyncPhase::kRemoteForwarding,
                            iteration,
                            batch_in_iteration,
                            next_local_batch_sync_round(iteration),
                            0);
                    }
                    auto completion = issue_forwarding_batch(
                        peer,
                        cuda_buffers_.peer_buffers()[peer_index],
                        iteration,
                        batch_in_iteration,
                        batch_start_token,
                        batch_tokens);
                    {
                        std::lock_guard<std::mutex> lock(forwarding_mutex_);
                        forwarding_next_batch_by_peer_.at(peer_index) = next_batch + 1;
                    }
                    if (config_.collect_statistics()) forwarding_batches_issued_.fetch_add(1);
                    complete_batch(std::move(completion));
                    progressed = true;
                }
                if (forwarding_ping_pong_ && progressed) break;
            }
            if (!progressed) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        }
    } catch (const std::exception& e) {
        set_forwarding_error(e.what());
    }
}

void Proxy::record_availability(std::chrono::steady_clock::time_point start) {
    if (!config_.collect_statistics()) return;
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    forwarding_batch_available_calls_.fetch_add(1);
    forwarding_batch_available_total_ns_.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, elapsed)));
}

Proxy::ForwardingIterationStats& Proxy::forwarding_stats(uint64_t iteration) {
    // Index by transport epoch, independent of saved-route replay order.
    // A local batch can arrive before run_iteration, and an empty dispatch
    // can reach the reader without any batches. Reset each slot exactly once.
    const auto index = config_.statistics_mode == StatisticsMode::Bounded ?
        iteration % config_.statistics_capacity : iteration;
    if (forwarding_iteration_stats_.size() <= index) forwarding_iteration_stats_.resize(index + 1);
    auto& stats = forwarding_iteration_stats_[index];
    if (stats.iteration != iteration) {
        stats = {};
        stats.iteration = iteration;
    }
    return stats;
}

void Proxy::record_forwarding_batch(uint64_t iteration, std::size_t bytes, std::size_t padding,
                                    double seconds, bool count_batch) {
    if (!config_.collect_statistics()) return;
    auto& stats = forwarding_stats(iteration);
    if (count_batch) ++stats.batch_count;
    stats.total_bytes += bytes;
    stats.padding_bytes += padding;
    if (bytes) {
        ++stats.bandwidth_sample_count;
        stats.total_seconds += seconds;
        const double gbps = seconds > 0 ? bytes / seconds / 1.0e9 : 0.0;
        stats.sum_batch_bandwidth_gbytes_per_sec += gbps;
        stats.sum_batch_bandwidth_gbits_per_sec += gbps * 8.0;
    }
}

void Proxy::wait_for_forwarding_iteration(uint64_t iteration) {
    if (!config_.nvlink_forwarding_enabled) return;
    const auto plan_iterations = config_.router_dynamic_routing_enabled ? std::size_t{1} :
        static_cast<std::size_t>(iteration + 1);
    const bool dynamic_threshold = config_.nvlink_forward_preparation_enabled ||
        nvlink_forward_dynamic_threshold_enabled(config_);
    const bool out_of_order_chunks =
        dynamic_threshold && config_.nvlink_forward_out_of_order_chunks_enabled;
    const auto forward_threshold_tokens = effective_nvlink_forward_threshold_tokens(config_);
    const auto batches_per_iteration =
        dynamic_threshold ? std::size_t{0} :
        (config_.num_tokens + forward_threshold_tokens - 1) / forward_threshold_tokens;
    const auto chunks_per_iteration = peers_.empty() ?
        std::size_t{0} : peers_.front().receive_chunks.size();
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(config_.completion_timeout_ms);
    while (true) {
        service_rdma_returns();
        check_forwarding_error();
        bool complete = true;
        {
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            if (out_of_order_chunks) {
                for (std::size_t i = 0; i < forwarding_ready_peer_count_; ++i) {
                    const auto required_chunks = plan_iterations *
                        peers_[i].receive_chunks.size();
                    if (forwarding_out_of_order_issued_chunks_by_peer_[i].load() < required_chunks) {
                        complete = false;
                        break;
                    }
                }
            } else if (dynamic_threshold) {
                for (std::size_t i = 0; i < forwarding_next_chunk_by_peer_.size(); ++i) {
                    const auto required_chunks = plan_iterations *
                        peers_[i].receive_chunks.size();
                    if (forwarding_next_chunk_by_peer_[i] < required_chunks) {
                        complete = false;
                        break;
                    }
                }
            } else {
                for (std::size_t i = 0; i < forwarding_next_batch_by_peer_.size(); ++i) {
                    const auto forwarding_tokens = forwarding_tokens_for_peer(peers_[i]);
                    const auto peer_batches = forwarding_tokens == 0 ? std::size_t{0} :
                        (forwarding_tokens + forward_threshold_tokens - 1) / forward_threshold_tokens;
                    const auto required_batches =
                        plan_iterations * peer_batches;
                    if (forwarding_next_batch_by_peer_[i] < required_batches) {
                        complete = false;
                        break;
                    }
                }
            }
        }
        if (config_.router_dynamic_routing_enabled && prepared_forwarding_ &&
            prepared_forwarding_->scanned_iteration.load() < iteration + 1) complete = false;
        if (config_.nvlink_forward_local_staging_prepared_enabled &&
            local_router_forwarding_completed_iterations_.load() < iteration + 1) complete = false;
        if (complete && (config_.nvlink_forward_ping_pong_enabled || config_.nvlink_forward_ping_pong2_enabled ||
                         config_.nvlink_forward_submit_epilogue_enabled) &&
            forwarding_batches_in_flight_.load() != 0) {
            complete = false;
        }
        if (complete) {
            // Includes legacy forwarding, whose ordinary notification queues
            // are not otherwise drained here. The mailbox cannot cross reset.
            wait_for_local_router_input_ready(iteration);
            if (config_.nvlink_forward_synchronize_iteration) {
                synchronize_cuda_stream(forwarding_stream_, config_.mock_mode);
            }
            mark_local_nvlink_batch_phase_complete(
                LocalNvlinkBatchSyncPhase::kRemoteForwarding,
                iteration);
            // The next prepare clears expert frontiers. Legacy forwarding
            // also owes the receiver its previous-generation completions.
            if ((config_.router_routing_enabled && config_.nvlink_forward_completion_notifications_enabled) ||
                config_.nvlink_forward_ping_pong_enabled || config_.nvlink_forward_preparation_enabled ||
                forwarding_rounds_ || config_.nvlink_forward_notification_scheduling_diagnostics) {
                drain_forwarding_iteration_notifications(iteration);
            }
            if (!config_.collect_statistics()) return;
            if (config_.nvlink_forward_notification_scheduling_diagnostics) {
                const auto d = cuda_buffers_.router_notification_scheduling_diagnostics();
                const auto rounds = forwarding_rounds_ ? forwarding_rounds_->rounds : 0;
                RDMA_PROXY_LOG_INFO("forwarding_round_schedule iteration=", iteration,
                    " local_rank=", config_.node_rank, " local_gpu=", config_.local_gpu_index,
                    " policy=", config_.nvlink_forward_notification_scheduling_mode,
                    " scheduling_passes=", d.scheduling_passes,
                    " table_flush_count_total=", d.table_flush_count,
                    " gather_metadata_submissions_total=", d.gather_metadata_submissions,
                    " pooled_index_uploads_total=", d.pooled_index_uploads,
                    " pooled_table_uploads_total=", d.pooled_table_uploads,
                    " ready_publications_total=", d.ready_rows_publication_count,
                    " m_clusters=", d.m_clusters, " expert_runs=", d.expert_runs,
                    " max_consecutive_m_clusters=", d.max_consecutive_m_clusters,
                    " completed_rounds=", rounds,
                    " collection_delay_mean_us=", rounds ? forwarding_rounds_->delay_ns / (1000.0 * rounds) : 0.0,
                    " collection_delay_max_us=", forwarding_rounds_ ? forwarding_rounds_->max_delay_ns / 1000.0 : 0.0);
            }
            ForwardingIterationStats stats;
            if (config_.nvlink_forward_synchronize_batches) {
                std::lock_guard<std::mutex> lock(forwarding_mutex_);
                stats = forwarding_stats(iteration);
            }
            const double avg_batch_gbytes_per_sec = stats.bandwidth_sample_count > 0 ?
                stats.sum_batch_bandwidth_gbytes_per_sec /
                    static_cast<double>(stats.bandwidth_sample_count) : 0.0;
            const double avg_batch_gbits_per_sec = stats.bandwidth_sample_count > 0 ?
                stats.sum_batch_bandwidth_gbits_per_sec /
                    static_cast<double>(stats.bandwidth_sample_count) : 0.0;
            const double aggregate_gbytes_per_sec = stats.total_seconds > 0.0 ?
                static_cast<double>(stats.total_bytes) / stats.total_seconds / 1.0e9 : 0.0;
            const double aggregate_gbits_per_sec = aggregate_gbytes_per_sec * 8.0;
            if (config_.nvlink_forward_synchronize_batches) {
                RDMA_PROXY_LOG_INFO("nvlink_forward_iteration_complete iteration=", iteration,
                                    " local_rank=", config_.node_rank,
                                    " local_gpu=", config_.local_gpu_index,
                                    " batches_per_peer=", dynamic_threshold ? std::size_t{0} : batches_per_iteration,
                                    " chunks_per_peer=", dynamic_threshold ? chunks_per_iteration : std::size_t{0},
                                    " dynamic_batch_count=", dynamic_threshold ? stats.batch_count : std::size_t{0},
                                    " out_of_order_chunks=", out_of_order_chunks ? "true" : "false",
                                    " synchronized_batch_count=", stats.batch_count,
                                    " bandwidth_sample_count=", stats.bandwidth_sample_count,
                                    " empty_bandwidth_sample_count=",
                                        stats.batch_count - stats.bandwidth_sample_count,
                                    " synchronized_batch_bytes=", stats.total_bytes,
                                    " synchronized_padding_bytes=", stats.padding_bytes,
                                    " average_batch_bandwidth_GBps=", std::fixed, std::setprecision(3),
                                        avg_batch_gbytes_per_sec,
                                    " average_batch_bandwidth_gbps=", std::fixed, std::setprecision(3),
                                        avg_batch_gbits_per_sec,
                                    " aggregate_synchronized_bandwidth_GBps=", std::fixed, std::setprecision(3),
                                        aggregate_gbytes_per_sec,
                                    " aggregate_synchronized_bandwidth_gbps=", std::fixed, std::setprecision(3),
                                        aggregate_gbits_per_sec);
            } else {
                RDMA_PROXY_LOG_INFO("nvlink_forward_iteration_complete iteration=", iteration,
                                    " local_rank=", config_.node_rank,
                                    " local_gpu=", config_.local_gpu_index,
                                    " batches_per_peer=", dynamic_threshold ? std::size_t{0} : batches_per_iteration,
                                    " chunks_per_peer=", dynamic_threshold ? chunks_per_iteration : std::size_t{0},
                                    " out_of_order_chunks=", out_of_order_chunks ? "true" : "false");
            }
            return;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            std::ostringstream out;
            out << "timed out waiting for NVLink forwarding iteration=" << iteration
                << " local_rank=" << config_.node_rank
                << " local_gpu=" << config_.local_gpu_index;
            std::lock_guard<std::mutex> lock(forwarding_mutex_);
            if (out_of_order_chunks) {
                for (std::size_t i = 0; i < forwarding_ready_peer_count_; ++i) {
                    const auto required_chunks = plan_iterations *
                        peers_[i].receive_chunks.size();
                    out << " peer" << peers_[i].peer_rank
                        << "_issued_chunks=" << forwarding_out_of_order_issued_chunks_by_peer_[i].load()
                        << "/" << required_chunks;
                }
            } else if (dynamic_threshold) {
                for (std::size_t i = 0; i < forwarding_next_chunk_by_peer_.size(); ++i) {
                    const auto required_chunks = plan_iterations *
                        peers_[i].receive_chunks.size();
                    out << " peer" << peers_[i].peer_rank
                        << "_chunks=" << forwarding_next_chunk_by_peer_[i]
                        << "/" << required_chunks;
                }
            } else {
                for (std::size_t i = 0; i < forwarding_next_batch_by_peer_.size(); ++i) {
                    const auto forwarding_tokens = forwarding_tokens_for_peer(peers_[i]);
                    const auto peer_batches = forwarding_tokens == 0 ? std::size_t{0} :
                        (forwarding_tokens + forward_threshold_tokens - 1) / forward_threshold_tokens;
                    const auto required_batches =
                        plan_iterations * peer_batches;
                    out << " peer" << peers_[i].peer_rank
                        << "_batches=" << forwarding_next_batch_by_peer_[i]
                        << "/" << required_batches;
                }
            }
            throw std::runtime_error(out.str());
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void Proxy::set_forwarding_error(const std::string& error) {
    cancel_local_nvlink_return_batch_sync();
    std::lock_guard<std::mutex> lock(forwarding_mutex_);
    if ((config_.nvlink_forward_ping_pong_enabled || config_.nvlink_forward_preparation_enabled) &&
        !forwarding_error_.empty()) return;
    forwarding_error_ = error;
    forwarding_notification_failed_.store(true);
    if (prepared_forwarding_) {
        prepared_forwarding_->failed.store(true);
        prepared_forwarding_->changed.notify_all();
        for (auto& lane : prepared_forwarding_->lanes) lane.changed.notify_all();
        if (nvlink_forward_notification_dispatch_) nvlink_forward_notification_dispatch_->changed.notify_all();
    }
    if (forwarding_event_pool_) forwarding_event_pool_->stop();
    if (forwarding_ping_pong_) forwarding_ping_pong_->changed.notify_all();
}

void Proxy::check_forwarding_error() const {
    std::lock_guard<std::mutex> lock(forwarding_mutex_);
    if (!forwarding_error_.empty()) {
        throw std::runtime_error("NVLink forwarding failed: " + forwarding_error_);
    }
}

std::size_t Proxy::verify_immediates(
    const PeerState& peer,
    const std::vector<ChunkDescriptor>& chunks,
    const std::vector<QPCompletionBaseline>& baselines,
    const IterationAssignment& assignment,
    uint64_t iteration) const {
    std::size_t errors = 0;
    for (const auto& chunk : chunks) {
        uint64_t observed_total = 0;
        uint64_t baseline_total = 0;
        for (std::size_t q = 0; q < peer.workers.size(); ++q) {
            observed_total += peer.workers[q]->received_immediate_count(chunk.chunk_index);
            baseline_total += baselines[q].immediate_counts[chunk.chunk_index];
        }
        const auto expected = baseline_total + 1;
        if (observed_total != expected) {
            ++errors;
            RDMA_PROXY_LOG_WARN("iteration=", iteration,
                                " peer=", peer.peer_rank,
                                " chunk=", chunk.chunk_index,
                                " local_send_qp=",
                                chunk.chunk_index < assignment.qp_by_chunk.size() ?
                                    assignment.qp_by_chunk[chunk.chunk_index] : -1,
                                " immediate_count=", observed_total,
                                " expected=", expected);
        }
    }
    return errors;
}

std::size_t Proxy::validate_received_data(uint64_t iteration) const {
    if (!config_.validate_data) return 0;
    std::size_t errors = 0;
    for (std::size_t peer_index = 0; peer_index < peers_.size(); ++peer_index) {
        const auto& peer = peers_[peer_index];
        const auto& buffers = cuda_buffers_.peer_buffers()[peer_index];
        const auto& chunks = peer.receive_chunks;
        std::string error;
        const int expected_source = config_.mock_mode ? config_.node_rank : buffers.peer_rank;
        const int expected_destination = config_.router_routing_enabled ? -1 :
            (config_.mock_mode ? buffers.peer_rank : config_.node_rank);
        const bool valid = effective_rdma_discontinuous_token_payload_enabled(config_) ?
            cuda_buffers_.validate_recv_pattern(
                buffers.peer_rank, expected_source, expected_destination, iteration, chunks, &error) :
            cuda_buffers_.validate_recv_pattern(
                buffers.peer_rank, expected_source, expected_destination, iteration, &error);
        if (!valid) {
            ++errors;
            RDMA_PROXY_LOG_ERROR("receive validation failed: ", error);
        }
    }
    return errors;
}

void Proxy::report_rdma_bandwidth_summary() {
    if (rdma_iteration_bandwidth_gbps_.empty()) return;

    double sum = 0.0;
    for (const auto bandwidth : rdma_iteration_bandwidth_gbps_) {
        sum += bandwidth;
    }

    const auto count = rdma_iteration_bandwidth_gbps_.size();
    const double average = sum / static_cast<double>(count);
    double variance = 0.0;
    for (const auto bandwidth : rdma_iteration_bandwidth_gbps_) {
        const auto delta = bandwidth - average;
        variance += delta * delta;
    }
    variance /= static_cast<double>(count);

    auto sorted = rdma_iteration_bandwidth_gbps_;
    std::sort(sorted.begin(), sorted.end());
    const double median = count % 2 == 0 ?
        (sorted[count / 2 - 1] + sorted[count / 2]) * 0.5 :
        sorted[count / 2];
    const auto forwarding_availability_calls = forwarding_batch_available_calls_.load();
    const auto forwarding_availability_total_ns = forwarding_batch_available_total_ns_.load();
    const auto forwarding_batches_issued = forwarding_batches_issued_.load();
    const double forwarding_availability_avg_us_per_call =
        forwarding_availability_calls > 0 ?
            static_cast<double>(forwarding_availability_total_ns) /
                static_cast<double>(forwarding_availability_calls) / 1000.0 :
            0.0;
    const double forwarding_availability_avg_us_per_batch =
        forwarding_batches_issued > 0 ?
            static_cast<double>(forwarding_availability_total_ns) /
                static_cast<double>(forwarding_batches_issued) / 1000.0 :
            0.0;

    std::ostringstream summary;
    summary << std::fixed << std::setprecision(3)
            << "rdma_bandwidth_summary"
            << " local_rank=" << config_.node_rank
            << " local_gpu=" << config_.local_gpu_index
            << (config_.router_backward_dispatch_enabled ? " dispatches=" : " iterations=") << count
            << " average_bandwidth_gbps=" << average
            << " min_bandwidth_gbps=" << sorted.front()
            << " max_bandwidth_gbps=" << sorted.back()
            << " median_bandwidth_gbps=" << median
            << " variance_gbps2=" << variance
            << " forwarding_batch_available_calls=" << forwarding_availability_calls
            << " forwarding_batches_issued=" << forwarding_batches_issued
            << " forwarding_batch_available_avg_us_per_call="
                << forwarding_availability_avg_us_per_call
            << " forwarding_batch_available_avg_us_per_batch="
                << forwarding_availability_avg_us_per_batch;

    rdma_bandwidth_summary_ = summary.str();
    if (config_.rdma_bandwidth_summary_dir.empty()) return;

    std::filesystem::path dir(config_.rdma_bandwidth_summary_dir);
    std::filesystem::create_directories(dir);
    const auto filename = "rdma_bandwidth_summary_rank_" +
        std::to_string(config_.node_rank) + "_gpu_" +
        std::to_string(config_.local_gpu_index) + ".txt";
    const auto path = dir / filename;
    const auto tmp_path = path.string() + ".tmp." + std::to_string(current_process_id());

    {
        std::ofstream out(tmp_path, std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to write RDMA bandwidth summary file: " + tmp_path);
        }
        out << rdma_bandwidth_summary_ << '\n';
        out.close();
        if (!out) {
            throw std::runtime_error("failed to flush RDMA bandwidth summary file: " + tmp_path);
        }
    }
    std::filesystem::rename(tmp_path, path);
    RDMA_PROXY_LOG_DEBUG("wrote RDMA bandwidth summary local_rank=", config_.node_rank,
                         " local_gpu=", config_.local_gpu_index,
                         " path=", path.string());
}

void Proxy::report_iteration(
    uint64_t iteration,
    std::chrono::steady_clock::time_point start,
    double seconds,
    std::size_t total_bytes,
    const std::vector<std::vector<QPCompletionBaseline>>& baselines,
    const std::vector<IterationAssignment>& assignments,
    std::size_t verification_errors,
    std::size_t validation_errors) {
    if (!config_.collect_statistics()) return;
    const double gbps = seconds > 0.0 ? (static_cast<double>(total_bytes) * 8.0 / seconds / 1.0e9) : 0.0;
    const double latency_us = seconds * 1.0e6;
    append_statistic(rdma_iteration_bandwidth_gbps_, gbps);

    // Print the measured bandwidth block after metadata timings at shutdown.
    std::ostringstream report;
    report << "iteration=" << route_iteration(iteration);
    if (config_.router_backward_dispatch_enabled)
        report << " dispatch=" << (is_backward_epoch(iteration) ? "backward" : "forward");
    report << " local_rank=" << config_.node_rank
           << " local_gpu=" << config_.local_gpu_index
           << " total_bytes=" << total_bytes
           << " elapsed_us=" << static_cast<uint64_t>(latency_us)
           << " bandwidth_gbps=" << std::fixed << std::setprecision(3) << gbps
           << " immediate_mismatches=" << verification_errors
           << " validation_errors=" << validation_errors;
    append_statistic(rdma_bandwidth_reports_, report.str());

    if (config_.log_marker_wait_reports) {
        for (std::size_t peer_index = 0; peer_index < peers_.size(); ++peer_index) {
            const auto& peer = peers_[peer_index];
            const auto& assignment = assignments[peer_index];
            auto send_payload_done_time = std::chrono::steady_clock::time_point{};
            auto recv_payload_done_time = std::chrono::steady_clock::time_point{};
            auto send_marker_done_time = std::chrono::steady_clock::time_point{};
            auto recv_marker_done_time = std::chrono::steady_clock::time_point{};
            std::size_t send_payload_completions = 0;
            std::size_t recv_payload_completions = 0;

            for (std::size_t q = 0; q < peer.workers.size(); ++q) {
                const auto& worker = peer.workers[q];
                const auto send_delta = worker->send_completions() - baselines[peer_index][q].sends;
                const auto recv_delta = worker->recv_completions() - baselines[peer_index][q].recvs;
                send_payload_completions += static_cast<std::size_t>(send_delta);
                recv_payload_completions += static_cast<std::size_t>(recv_delta);

                if (assignment.expected_send_completions_by_qp[q] > 0) {
                    send_payload_done_time = std::max(
                        send_payload_done_time, worker->latest_send_completion_time());
                }
                if (recv_delta > 0) {
                    recv_payload_done_time = std::max(
                        recv_payload_done_time, worker->latest_recv_completion_time());
                }
                if (worker->send_marker_completions() > baselines[peer_index][q].send_markers) {
                    send_marker_done_time = std::max(
                        send_marker_done_time, worker->latest_send_marker_time());
                }
                if (worker->recv_marker_completions() > baselines[peer_index][q].recv_markers) {
                    recv_marker_done_time = std::max(
                        recv_marker_done_time, worker->latest_recv_marker_time());
                }
            }

            RDMA_PROXY_LOG_INFO("marker_wait_report iteration=", iteration,
                                " local_rank=", config_.node_rank,
                                " local_gpu=", config_.local_gpu_index,
                                " peer=", peer.peer_rank,
                                " remote_rank=", peer.peer_rank,
                                " remote_gpu=", peer.remote_gpu_index,
                                " send_payload_completions=", send_payload_completions,
                                " recv_payload_completions=", recv_payload_completions,
                                " send_payload_done_elapsed_us=",
                                    elapsed_us_since(send_payload_done_time, start),
                                " send_marker_done_elapsed_us=",
                                    elapsed_us_since(send_marker_done_time, start),
                                " send_marker_wait_after_payload_us=",
                                    nonnegative_delta_us(send_payload_done_time, send_marker_done_time),
                                " recv_payload_done_elapsed_us=",
                                    elapsed_us_since(recv_payload_done_time, start),
                                " recv_marker_done_elapsed_us=",
                                    elapsed_us_since(recv_marker_done_time, start),
                                " recv_marker_wait_after_payload_us=",
                                    nonnegative_delta_us(recv_payload_done_time, recv_marker_done_time));
        }
    }

    if (config_.log_qp_reports) {
        for (std::size_t peer_index = 0; peer_index < peers_.size(); ++peer_index) {
            const auto& peer = peers_[peer_index];
            const auto& assignment = assignments[peer_index];
            for (std::size_t q = 0; q < peer.workers.size(); ++q) {
                const auto& worker = peer.workers[q];
                const auto local_qp = peer.qps[q]->local_info();
                const auto remote_qp = peer.qps[q]->remote_info();
                const auto send_payload_time =
                    assignment.expected_send_completions_by_qp[q] > 0 ?
                        worker->latest_send_completion_time() : std::chrono::steady_clock::time_point{};
                const auto recv_delta = worker->recv_completions() - baselines[peer_index][q].recvs;
                const auto recv_payload_time =
                    recv_delta > 0 ?
                        worker->latest_recv_completion_time() : std::chrono::steady_clock::time_point{};
                const auto send_marker_time = worker->latest_send_marker_time();
                const auto recv_marker_time = worker->latest_recv_marker_time();
                const auto send_payload_elapsed_us = elapsed_us_since(send_payload_time, start);
                const auto recv_payload_elapsed_us = elapsed_us_since(recv_payload_time, start);
                const auto send_marker_elapsed_us = elapsed_us_since(send_marker_time, start);
                const auto recv_marker_elapsed_us = elapsed_us_since(recv_marker_time, start);
                const auto marker_gap_us =
                    send_marker_elapsed_us >= 0 && recv_marker_elapsed_us >= 0 ?
                        recv_marker_elapsed_us - send_marker_elapsed_us :
                        0;
                const auto send_delta = worker->send_completions() - baselines[peer_index][q].sends;
                const auto send_marker_delta =
                    worker->send_marker_completions() - baselines[peer_index][q].send_markers;
                const auto recv_marker_delta =
                    worker->recv_marker_completions() - baselines[peer_index][q].recv_markers;
                const auto post_error_delta = worker->post_errors() - baselines[peer_index][q].post_errors;
                const auto cq_error_delta = worker->cq_errors() - baselines[peer_index][q].cq_errors;
                const auto unexpected_delta =
                    worker->unexpected_immediate_completions() - baselines[peer_index][q].unexpected_imms;
                const auto errors = post_error_delta + cq_error_delta + unexpected_delta;
                const double qp_gbps = seconds > 0.0 ?
                    (static_cast<double>(assignment.bytes_by_qp[q]) * 8.0 / seconds / 1.0e9) : 0.0;
                RDMA_PROXY_LOG_INFO("qp_report iteration=", iteration,
                                    " local_rank=", config_.node_rank,
                                    " local_gpu=", config_.local_gpu_index,
                                    " peer=", peer.peer_rank,
                                    " remote_rank=", peer.peer_rank,
                                    " remote_gpu=", peer.remote_gpu_index,
                                    " qp=", q,
                                    " local_qpn=", local_qp.qp_num,
                                    " remote_qpn=", remote_qp.qp_num,
                                    " local_lid=", local_qp.lid,
                                    " remote_lid=", remote_qp.lid,
                                    " local_psn=", local_qp.psn,
                                    " remote_psn=", remote_qp.psn,
                                    " bytes=", assignment.bytes_by_qp[q],
                                    " assigned_chunks=", assignment.chunks_by_qp[q],
                                    " elapsed_us=", static_cast<uint64_t>(latency_us),
                                    " send_payload_done_elapsed_us=", send_payload_elapsed_us,
                                    " send_marker_elapsed_us=", send_marker_elapsed_us,
                                    " send_marker_wait_after_payload_us=",
                                        nonnegative_delta_us(send_payload_time, send_marker_time),
                                    " recv_payload_done_elapsed_us=", recv_payload_elapsed_us,
                                    " recv_marker_elapsed_us=", recv_marker_elapsed_us,
                                    " recv_marker_wait_after_payload_us=",
                                        nonnegative_delta_us(recv_payload_time, recv_marker_time),
                                    " marker_gap_us=", marker_gap_us,
                                    " bandwidth_gbps=", std::fixed, std::setprecision(3), qp_gbps,
                                    " send_completions=", send_delta,
                                    " expected_data_send_completions=",
                                        assignment.expected_send_completions_by_qp[q],
                                    " recv_immediate_completions=", recv_delta,
                                    " send_marker_completions=", send_marker_delta,
                                    " recv_marker_completions=", recv_marker_delta,
                                    " post_errors=", post_error_delta,
                                    " cq_errors=", cq_error_delta,
                                    " unexpected_immediates=", unexpected_delta,
                                    " errors=", errors);
            }
        }
    }
}

}  // namespace rdma_proxy
