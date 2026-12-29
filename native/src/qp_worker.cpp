#include "qp_worker.hpp"
#include "iteration_trace.hpp"

#include "logging.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace rdma_proxy {
namespace {

constexpr uint64_t kMarkerWrIdBit = 1ULL << 63;

bool is_marker_wr_id(uint64_t wr_id) {
    return (wr_id & kMarkerWrIdBit) != 0;
}

}  // namespace

std::size_t IterationAssignment::assigned_chunks() const {
    std::size_t total = 0;
    for (const auto count : chunks_by_qp) total += count;
    return total;
}

void SendQueue::push(SendTask task) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) throw std::runtime_error("cannot push to closed send queue");
        queue_.push(task);
    }
    cv_.notify_one();
}

bool SendQueue::pop(SendTask& task, const std::atomic<bool>& stop) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return stop.load() || closed_ || !queue_.empty(); });
    if (queue_.empty()) return false;
    task = queue_.front();
    queue_.pop();
    return true;
}

void SendQueue::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    cv_.notify_all();
}

DynamicChunkDistributor::DynamicChunkDistributor(
    std::vector<ChunkDescriptor> chunks,
    int peer_rank,
    std::size_t qp_count,
    uintptr_t local_base,
    uint32_t local_lkey,
    uintptr_t remote_base,
    uint32_t remote_rkey, int64_t return_sequence)
    : chunks_(std::move(chunks)),
      peer_rank_(peer_rank),
      local_base_(local_base),
      local_lkey_(local_lkey),
      remote_base_(remote_base),
      remote_rkey_(remote_rkey), return_sequence_(return_sequence) {
    if (return_sequence >= kReturnSequenceLimit)
        throw std::runtime_error("RDMA return sequence overflow");
    assignment_.qp_by_chunk.assign(chunks_.size(), -1);
    assignment_.chunks_by_qp.assign(qp_count, 0);
    assignment_.bytes_by_qp.assign(qp_count, 0);
    assignment_.expected_send_completions_by_qp.assign(qp_count, 0);
}

void DynamicChunkDistributor::set_qp_memory(
    std::vector<std::pair<MemoryRegionInfo, MemoryRegionInfo>> memory) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (next_chunk_ != 0 || memory.size() != assignment_.chunks_by_qp.size())
        throw std::runtime_error("invalid per-QP memory configuration");
    qp_memory_ = std::move(memory);
}

bool DynamicChunkDistributor::next(int qp_index, SendTask& task) {
    if (qp_index < 0) throw std::runtime_error("invalid QP index");
    const auto q = static_cast<std::size_t>(qp_index);

    std::lock_guard<std::mutex> lock(mutex_);
    if (q >= assignment_.chunks_by_qp.size()) {
        throw std::runtime_error("QP index exceeds dynamic distributor size");
    }
    if (next_chunk_ >= chunks_.size()) return false;

    auto chunk = chunks_[next_chunk_++];
    chunk.qp_index = qp_index;
    if (chunk.chunk_index >= assignment_.qp_by_chunk.size()) {
        throw std::runtime_error("chunk index exceeds dynamic assignment size");
    }

    assignment_.qp_by_chunk[chunk.chunk_index] = qp_index;
    ++assignment_.chunks_by_qp[q];
    assignment_.bytes_by_qp[q] += chunk.length_bytes;
    ++assignment_.expected_send_completions_by_qp[q];

    task = SendTask{};
    task.wr_id = (static_cast<uint64_t>(peer_rank_) << 48) |
                 (static_cast<uint64_t>(q) << 32) |
                 static_cast<uint64_t>(chunk.chunk_index);
    if (task.wr_id == 0) task.wr_id = 1;
    task.chunk = chunk;
    task.local_base = local_base_;
    task.local_lkey = local_lkey_;
    task.remote_base = remote_base_;
    task.remote_rkey = remote_rkey_;
    if (!qp_memory_.empty()) {
        const auto& memory = qp_memory_[q];
        task.local_base = memory.first.addr;
        task.local_lkey = memory.first.lkey;
        task.remote_base = memory.second.addr;
        task.remote_rkey = memory.second.rkey;
    }
    task.signaled = true;
    task.return_sequence = return_sequence_;
    return true;
}

void DynamicChunkDistributor::make_marker(int qp_index, SendTask& task) const {
    if (qp_index < 0) throw std::runtime_error("invalid QP index");
    task = SendTask{};
    task.marker = true;
    task.wr_id = (static_cast<uint64_t>(peer_rank_) << 48) |
                 (static_cast<uint64_t>(static_cast<std::size_t>(qp_index)) << 32) |
                 0xffffffffULL;
    task.local_base = local_base_;
    task.local_lkey = local_lkey_;
    task.remote_base = remote_base_;
    task.remote_rkey = remote_rkey_;
    task.signaled = true;
    task.return_sequence = return_sequence_;
}

IterationAssignment DynamicChunkDistributor::assignment() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return assignment_;
}

std::size_t DynamicChunkDistributor::chunk_count() const {
    return chunks_.size();
}

void DynamicChunkDistributor::record_first_forward_post() {
    if (!first_post_recorded_.exchange(true, std::memory_order_relaxed))
        mark_iteration("rdma/first_forward_post", *trace_iteration_);
}

QPWorker::QPWorker(RdmaQueuePair& qp, int poll_batch_size, int max_in_flight_chunks, bool collect_statistics)
    : qp_(qp),
      poll_batch_size_(poll_batch_size),
      max_in_flight_chunks_(std::max(1, max_in_flight_chunks)),
      collect_statistics_(collect_statistics) {}

QPWorker::~QPWorker() {
    stop();
}

void QPWorker::start() {
    stop_.store(false);
    send_thread_ = std::thread(&QPWorker::send_loop, this);
    cq_thread_ = std::thread(&QPWorker::cq_loop, this);
}

void QPWorker::stop() {
    {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        stop_.store(true);
    }
    send_queue_.close();
    completion_cv_.notify_all();
    if (send_thread_.joinable()) send_thread_.join();
    if (cq_thread_.joinable()) cq_thread_.join();
}

void QPWorker::enqueue(SendTask task) {
    send_queue_.push(task);
}

void QPWorker::configure_return_protocol(uint64_t total_groups, uint64_t trace_groups_per_epoch) {
    if (!total_groups || total_groups >= kReturnSequenceLimit || return_total_groups_)
        throw std::runtime_error("invalid RDMA return protocol configuration");
    if (trace_groups_per_epoch) {
        const auto suffix = "/peer" + std::to_string(qp_.peer_rank()) + "/qp" + std::to_string(qp_.qp_index());
        return_send_trace_label_ = "meon/return_tail/send_cq" + suffix;
        return_recv_trace_label_ = "meon/return_tail/recv_cq" + suffix;
        trace_return_groups_per_epoch_ = trace_groups_per_epoch;
    }
    // The running CQ thread checks this atomic before accessing the immutable trace configuration.
    return_total_groups_ = total_groups;
}

void QPWorker::post_initial_receives(int recv_queue_depth) {
    for (int i = 0; i < recv_queue_depth; ++i) {
        qp_.post_receive(next_recv_wr_id_.fetch_add(1));
    }
}

void QPWorker::reserve_expected_chunks(std::size_t num_chunks) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    immediate_counts_.reserve(num_chunks);
}

void QPWorker::configure_expected_chunks(std::size_t num_chunks) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    immediate_counts_.assign(num_chunks, 0);
}

void QPWorker::bind_expected_chunks(std::size_t num_chunks) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (num_chunks > immediate_counts_.size())
        throw std::runtime_error("receive route exceeds the armed chunk capacity");
    if (std::any_of(immediate_counts_.begin() + num_chunks, immediate_counts_.end(),
                    [](uint64_t count) { return count != 0; }))
        throw std::runtime_error("early RDMA completion outside the installed receive route");
    immediate_counts_.resize(num_chunks);
}

void QPWorker::set_receive_immediate_callback(std::function<void(std::size_t)> callback) {
    receive_immediate_callback_ = std::move(callback);
}

uint64_t QPWorker::received_immediate_count(std::size_t chunk_index) const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (chunk_index >= immediate_counts_.size()) return 0;
    return immediate_counts_[chunk_index];
}

std::vector<uint64_t> QPWorker::received_immediate_counts() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return immediate_counts_;
}

std::chrono::steady_clock::time_point QPWorker::latest_send_completion_time() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return latest_send_completion_time_;
}

std::chrono::steady_clock::time_point QPWorker::latest_recv_completion_time() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return latest_recv_completion_time_;
}

std::chrono::steady_clock::time_point QPWorker::latest_send_marker_time() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return latest_send_marker_time_;
}

std::chrono::steady_clock::time_point QPWorker::latest_recv_marker_time() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return latest_recv_marker_time_;
}

std::string QPWorker::last_error() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return last_error_;
}

void QPWorker::send_loop() {
    while (!stop_.load()) {
        SendTask task;
        if (!send_queue_.pop(task, stop_)) {
            continue;
        }
        try {
            if (task.distributor) {
                run_dynamic_iteration(task.distributor);
            } else {
                post_task(task);
            }
        } catch (const std::exception& e) {
            post_errors_.fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                last_error_ = e.what();
            }
            RDMA_PROXY_LOG_ERROR("send worker peer=", qp_.peer_rank(), " qp=", qp_.qp_index(), " failed: ", e.what());
            {
                std::lock_guard<std::mutex> lock(completion_mutex_);
                stop_.store(true);
            }
            completion_cv_.notify_all();
        }
    }
}

void QPWorker::post_task(const SendTask& task) {
    if (task.marker) {
        qp_.post_send_with_immediate(
            task.wr_id | kMarkerWrIdBit | (task.return_sequence >= 0 ? kReturnWrIdBit : 0),
            task.return_sequence >= 0 ? kReturnImmediateBit | kReturnMarkerBit |
                static_cast<uint32_t>(task.return_sequence) : encode_marker_immediate());
    } else {
        qp_.post_write_with_immediate(
            task.wr_id | (task.return_sequence >= 0 ? kReturnWrIdBit : 0),
            task.chunk.source_token_indices.empty() ?
                task.local_base + task.chunk.src_offset_bytes : task.local_base,
            task.local_lkey,
            task.remote_base + task.chunk.dst_offset_bytes,
            task.remote_rkey,
            task.chunk.length_bytes,
            task.return_sequence >= 0 ? kReturnImmediateBit | static_cast<uint32_t>(task.return_sequence) : task.chunk.imm_data,
            task.signaled,
            task.chunk.source_token_indices, task.return_sequence >= 0);
    }
}

void QPWorker::run_dynamic_iteration(const std::shared_ptr<DynamicChunkDistributor>& distributor) {
    const auto max_in_flight = static_cast<std::size_t>(max_in_flight_chunks_);
    std::size_t in_flight = 0;
    const bool returning = distributor->is_return();
    auto completed_count = [&] { return returning ? return_sends_.load() : send_completions_.load(); };
    uint64_t observed_send_completions = completed_count();
    bool distributor_drained = false;
    bool trace_first_post = distributor->tracing_forward_post();

    auto retire_completed = [&] {
        const auto completed = completed_count();
        if (completed <= observed_send_completions) return;

        const auto delta = static_cast<std::size_t>(completed - observed_send_completions);
        in_flight = delta >= in_flight ? 0 : in_flight - delta;
        observed_send_completions = completed;
    };

    while (!stop_.load()) {
        retire_completed();

        while (!stop_.load() && !distributor_drained && in_flight < max_in_flight) {
            SendTask task;
            if (!distributor->next(qp_.qp_index(), task)) {
                distributor_drained = true;
                break;
            }
            post_task(task);
            if (trace_first_post) {
                distributor->record_first_forward_post();
                trace_first_post = false;
            }
            ++in_flight;
        }

        if (distributor_drained && in_flight == 0) break;
        if (!wait_for_send_completion(observed_send_completions, returning)) return;
    }

    SendTask marker;
    distributor->make_marker(qp_.qp_index(), marker);
    const auto marker_baseline = return_send_markers_.load();
    post_task(marker);
    if (returning) {
        // Bound SQ occupancy even for a long run of empty return groups.
        std::unique_lock<std::mutex> lock(completion_mutex_);
        completion_cv_.wait(lock, [&] {
            return stop_.load() || return_send_markers_.load() > marker_baseline ||
                   post_errors_.load() || cq_errors_.load();
        });
    }
}

bool QPWorker::wait_for_send_completion(uint64_t baseline, bool returning) {
    auto completed = [&] { return returning ? return_sends_.load() : send_completions_.load(); };
    std::unique_lock<std::mutex> lock(completion_mutex_);
    completion_cv_.wait(lock, [&] {
        return stop_.load() ||
               completed() > baseline ||
               post_errors_.load() != 0 ||
               cq_errors_.load() != 0;
    });
    return !stop_.load() && completed() > baseline;
}

void QPWorker::complete_return_marker(std::atomic<uint64_t>& count, const std::string& label) {
    if (trace_return_groups_per_epoch_) {
        // This CQ thread is the sole writer. Mark the last group before publishing completion to the coordinator.
        const auto sequence = count.load(std::memory_order_relaxed);
        if ((sequence + 1) % trace_return_groups_per_epoch_ == 0)
            mark_iteration(label.c_str(), sequence / trace_return_groups_per_epoch_);
    }
    count.fetch_add(1);
}

void QPWorker::cq_loop() {
    std::vector<Completion> completions;
    completions.reserve(static_cast<std::size_t>(poll_batch_size_));

    while (!stop_.load()) {
        try {
            completions.clear();
            const int n = qp_.poll(completions, poll_batch_size_);
            if (n == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            for (const auto& c : completions) {
                if (c.kind == CompletionKind::kSend) {
                    if (c.wr_id & kReturnWrIdBit) {
                        if (!return_total_groups_) throw std::runtime_error("unconfigured RDMA return send completion");
                        std::lock_guard<std::mutex> lock(completion_mutex_);
                        if (is_marker_wr_id(c.wr_id))
                            complete_return_marker(return_send_markers_, return_send_trace_label_);
                        else
                            return_sends_.fetch_add(1);
                        completion_cv_.notify_all();
                    } else if (is_marker_wr_id(c.wr_id)) {
                        send_marker_completions_.fetch_add(1);
                        if (collect_statistics_) {
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            latest_send_marker_time_ = std::chrono::steady_clock::now();
                        }
                        completion_cv_.notify_all();
                    } else {
                        {
                            // Publish under the waiter's mutex so the last
                            // completion cannot notify between its predicate
                            // check and sleep, stranding the following marker.
                            std::lock_guard<std::mutex> lock(completion_mutex_);
                            send_completions_.fetch_add(1);
                        }
                        if (collect_statistics_) {
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            latest_send_completion_time_ = std::chrono::steady_clock::now();
                        }
                        completion_cv_.notify_all();
                    }
                } else {
                    if (is_return_immediate(c.imm_data)) {
                        const auto sequence = c.imm_data & (kReturnSequenceLimit);
                        if (!return_total_groups_ || sequence >= return_total_groups_ ||
                            sequence != return_recv_markers_.load())
                            throw std::runtime_error("stale/out-of-order/unconfigured RDMA return immediate");
                        if (c.imm_data & kReturnMarkerBit)
                            complete_return_marker(return_recv_markers_, return_recv_trace_label_);
                    } else if (is_marker_immediate(c.imm_data)) {
                        recv_marker_completions_.fetch_add(1);
                        if (collect_statistics_) {
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            latest_recv_marker_time_ = std::chrono::steady_clock::now();
                        }
                        completion_cv_.notify_all();
                    } else {
                        recv_completions_.fetch_add(1);
                        const auto chunk_index = decode_immediate(c.imm_data);
                        bool valid_chunk = false;
                        {
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            if (collect_statistics_) latest_recv_completion_time_ = std::chrono::steady_clock::now();
                            if (chunk_index < immediate_counts_.size()) {
                                ++immediate_counts_[chunk_index];
                                valid_chunk = true;
                            } else {
                                unexpected_immediate_completions_.fetch_add(1);
                            }
                        }
                        if (valid_chunk && receive_immediate_callback_) {
                            receive_immediate_callback_(chunk_index);
                        }
                        RDMA_PROXY_LOG_DEBUG("recv imm completion peer=", qp_.peer_rank(),
                                             " qp=", qp_.qp_index(),
                                             " chunk=", chunk_index);
                    }
                    qp_.post_receive(next_recv_wr_id_.fetch_add(1));
                }
            }
        } catch (const std::exception& e) {
            cq_errors_.fetch_add(1);
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                last_error_ = e.what();
            }
            RDMA_PROXY_LOG_ERROR("CQ worker peer=", qp_.peer_rank(), " qp=", qp_.qp_index(), " failed: ", e.what());
            {
                std::lock_guard<std::mutex> lock(completion_mutex_);
                stop_.store(true);
            }
            completion_cv_.notify_all();
        }
    }
}

}  // namespace rdma_proxy
