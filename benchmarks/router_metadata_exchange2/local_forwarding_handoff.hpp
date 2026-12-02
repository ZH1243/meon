#pragma once
#include "native_proxy.h"
#include "../../include/rdma_proxy_c_api.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>

namespace rme2 {
// One submission owns the target until a full wait or abort joins its work.
// The producer is the only writer between submit and completion.
struct LocalForwardingHandoff {
    RdmaProxyHandle* payload{};
    Rme2RequestLocalForwarding request{};
    Rme2PayloadLastError last_error{};

    void signal(const RdmaProxyBenchmarkLocalStaging& staging, std::mutex& mutex, std::condition_variable& changed) {
        if (request(payload, staging.epoch - 1, &staging) != 0) {
            // The payload error belongs to this worker's thread-local storage.
            const char* detail = last_error();
            throw std::runtime_error(std::string("benchmark local forwarding failed: ") +
                                     (detail && *detail ? detail : "unknown payload error"));
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            *this = {};
        }
        changed.notify_all();
    }

    // Route installation reads the descriptor written by the request. Metadata
    // waiters can already run while this short payload operation is in flight.
    void wait(std::unique_lock<std::mutex>& lock, std::condition_variable& changed,
              const std::atomic<bool>& stopping, const std::string& failure) const {
        changed.wait(lock, [&] { return !request || stopping.load() || !failure.empty(); });
        if (!failure.empty()) throw std::runtime_error(failure);
        if (stopping.load()) throw std::runtime_error("metadata forwarding cancelled");
    }
};
}  // namespace rme2
