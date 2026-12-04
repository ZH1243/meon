#include "local_forwarding_handoff.hpp"
#include <chrono>
#include <future>
#include <type_traits>

static_assert(std::is_same_v<Rme2RequestLocalForwarding, decltype(&rdma_proxy_start_benchmark_local_forwarding)>);
static_assert(std::is_same_v<Rme2PayloadLastError, decltype(&rdma_proxy_last_error)>);

struct RdmaProxyHandle {
    std::promise<void> entered, resume;
    RdmaProxyBenchmarkLocalStaging received{};
    uint64_t iteration{};
    int calls{};
    bool fail{};
};

namespace {
thread_local const char* payload_error = "";

int request(RdmaProxyHandle* payload, uint64_t iteration, const RdmaProxyBenchmarkLocalStaging* staging) {
    ++payload->calls;
    payload->iteration = iteration;
    payload->received = *staging;
    payload->entered.set_value();
    payload->resume.get_future().get();
    if (!payload->fail) return 0;
    payload_error = "injected payload failure";
    return -1;
}

void check(bool ok) {
    if (!ok) throw std::runtime_error("forwarding handoff contract failed");
}

void run_epoch(rme2::LocalForwardingHandoff& handoff, uint64_t epoch, bool fail, bool cancel) {
    RdmaProxyHandle target;
    target.fail = fail;
    handoff = {&target, request, [] { return payload_error; }};
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> stopping{false};
    std::string failure;
    uint8_t rows[3]{};
    const bool empty = epoch == 3;
    const RdmaProxyBenchmarkLocalStaging staged{sizeof(staged), epoch, empty ? 0u : 3u,
                                                empty ? nullptr : rows, &target};
    auto worker = std::async(std::launch::async, [&] {
        try {
            handoff.signal(staged, mutex, changed);
        } catch (const std::runtime_error& error) {
            std::lock_guard<std::mutex> lock(mutex);
            failure = error.what();
            changed.notify_all();
        }
    });
    target.entered.get_future().get();
    // Metadata waiters can acquire the exchange mutex while the payload is active.
    std::promise<void> collecting;
    auto installer = std::async(std::launch::async, [&]() -> std::string {
        std::unique_lock<std::mutex> lock(mutex);
        collecting.set_value();
        try {
            handoff.wait(lock, changed, stopping, failure);
        } catch (const std::runtime_error& error) {
            return error.what();
        }
        return {};
    });
    collecting.get_future().get();
    {
        std::lock_guard<std::mutex> lock(mutex);
        check(handoff.request == request);
        check(installer.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
        stopping.store(cancel);
    }
    if (cancel) {
        changed.notify_all();
        check(installer.get() == "metadata forwarding cancelled");
    }
    target.resume.set_value();
    worker.get();
    if (!cancel)
        check(installer.get() == (fail ? "benchmark local forwarding failed: injected payload failure" : ""));
    check(target.calls == 1 && target.iteration == epoch - 1 && target.received.epoch == epoch);
    check(target.received.rows == staged.rows && target.received.x4 == staged.x4 &&
          target.received.staging_event == staged.staging_event);
    check((handoff.request != nullptr) == fail);
}
}  // namespace

int main() {
    rme2::LocalForwardingHandoff handoff;
    run_epoch(handoff, 1, false, false);
    run_epoch(handoff, 2, false, false);
    run_epoch(handoff, 3, false, false);
    run_epoch(handoff, 4, false, true);
    run_epoch(handoff, 5, true, false);
}
