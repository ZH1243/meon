#pragma once

#include "config.hpp"
#include "protocol.hpp"
#include "rdma_context.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rdma_proxy {

enum class CompletionKind {
    kSend,
    kRecvWithImmediate,
};

struct Completion {
    CompletionKind kind{CompletionKind::kSend};
    uint64_t wr_id{0};
    uint32_t imm_data{0};
    std::size_t byte_len{0};
};

class RdmaQueuePair {
public:
    RdmaQueuePair(RdmaContext& context, const ProxyConfig& config, int peer_rank, int qp_index);
    ~RdmaQueuePair();

    RdmaQueuePair(const RdmaQueuePair&) = delete;
    RdmaQueuePair& operator=(const RdmaQueuePair&) = delete;

    QPInfo local_info() const;
    QPInfo remote_info() const;
    void connect(const QPInfo& remote);
    void post_receive(uint64_t wr_id);
    void post_write_with_immediate(
        uint64_t wr_id,
        uintptr_t local_addr,
        uint32_t local_lkey,
        uintptr_t remote_addr,
        uint32_t remote_rkey,
        std::size_t length,
        uint32_t imm_data,
        bool signaled,
        const std::vector<std::size_t>& source_token_indices = {},
        bool contiguous = false);
    void post_send_with_immediate(uint64_t wr_id, uint32_t imm_data);
    int poll(std::vector<Completion>& completions, int max_entries);

    int peer_rank() const { return peer_rank_; }
    int qp_index() const { return qp_index_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RdmaContext& context_;
    ProxyConfig config_;
    int peer_rank_{-1};
    int qp_index_{-1};
};

struct TrainingBallot {
    uint64_t operation, generation;
    uint32_t call, failed;
};

// A single owner serializes exchanges. Any failed exchange closes the stream,
// since the peer may already have consumed part of that frame.
class IterationControlChannel {
public:
    ~IterationControlChannel();
    IterationControlChannel(const IterationControlChannel&) = delete;
    IterationControlChannel& operator=(const IterationControlChannel&) = delete;
    std::string exchange(const std::string& local_payload, uint64_t timeout_ms,
                         const std::atomic<bool>* cancelled = nullptr);
    TrainingBallot exchange_training_vote(const TrainingBallot& vote, uint64_t round, int rank, int peer,
                                          uint64_t timeout_ms, const std::atomic<bool>* cancelled);
    void close() noexcept;

private:
    friend class ConnectionManager;
    friend struct BenchmarkRoutingTestAccess;
    IterationControlChannel(int fd, bool client, int peer_rank);
    int fd_;
    bool client_;
    int peer_rank_;
};

class ConnectionManager {
public:
    explicit ConnectionManager(ProxyConfig config);

    PeerConnectionInfo exchange_peer_info(
        const PeerAddress& peer,
        const PeerConnectionInfo& local_info,
        uint64_t timeout_ms = 0) const;
    std::string exchange_control_message(
        const PeerAddress& peer,
        const std::string& local_payload,
        uint64_t timeout_ms) const;
    std::unique_ptr<IterationControlChannel> open_iteration_control(
        const PeerAddress& peer, uint64_t timeout_ms) const;
    void send_global_control_message(
        const PeerAddress& peer,
        const std::string& local_payload,
        uint64_t timeout_ms) const;
    std::vector<std::string> receive_global_control_messages(
        uint16_t local_listen_port,
        std::size_t expected_messages,
        std::size_t maximum_payload_bytes,
        uint64_t timeout_ms) const;

private:
    ProxyConfig config_;
};

}  // namespace rdma_proxy
