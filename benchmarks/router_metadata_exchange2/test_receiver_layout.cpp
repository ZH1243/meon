#include "receiver_layout.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <utility>
#include <vector>

static void check_source_layout(int tokens, bool weighted) {
    using namespace rme2::receiver;
    const auto bytes = source_snapshot_bytes(tokens, weighted);
    std::vector<int32_t> memory((bytes + 3) / 4);
    const auto out = source_snapshot(memory.data(), tokens, weighted);
    const auto start = reinterpret_cast<uintptr_t>(memory.data());
    const auto limit = start + bytes;
    std::vector<std::pair<uintptr_t, size_t>> regions{
        {reinterpret_cast<uintptr_t>(out.node_offsets), 3 * sizeof(int32_t)},
        {reinterpret_cast<uintptr_t>(out.x3), size_t(2 * tokens) * sizeof(int32_t)},
        {reinterpret_cast<uintptr_t>(out.x4), size_t(2 * tokens)},
        {reinterpret_cast<uintptr_t>(out.r), size_t(8 * tokens) * sizeof(int32_t)},
    };
    if ((out.weights != nullptr) != weighted || reinterpret_cast<uintptr_t>(out.weights) % alignof(float))
        throw std::runtime_error("source snapshot weight pointer disagrees with layout");
    if (weighted)
        regions.emplace_back(reinterpret_cast<uintptr_t>(out.weights), size_t(8 * tokens) * sizeof(float));
    std::sort(regions.begin(), regions.end());
    auto previous_end = start;
    for (const auto& [address, length] : regions) {
        if (address < previous_end || address > limit || length > limit - address)
            throw std::runtime_error("source snapshot fields overlap or exceed their allocation");
        previous_end = address + length;
    }
    if (reinterpret_cast<uintptr_t>(out.r) % alignof(int32_t))
        throw std::runtime_error("source snapshot expert IDs are not word aligned");
}

int main() {
    using namespace rme2;
    static_assert(sizeof(receiver::Flag) == 64 && alignof(receiver::Flag) == 64);
    static_assert(sizeof(receiver::Result) == 64);
    for (int tokens : {1, 33, 257, 20480}) {
        check_source_layout(tokens, false);
        check_source_layout(tokens, true);
    }
    if (!receiver::valid_source_offsets(0, 0, 0, 7) ||
        !receiver::valid_source_offsets(0, 0, 7, 7) ||
        !receiver::valid_source_offsets(0, 7, 7, 7) ||
        !receiver::valid_source_offsets(0, 7, 14, 7) ||
        receiver::valid_source_offsets(1, 2, 3, 7) ||
        receiver::valid_source_offsets(0, -1, 6, 7) ||
        receiver::valid_source_offsets(0, 6, 5, 7) ||
        receiver::valid_source_offsets(0, 8, 8, 7) ||
        receiver::valid_source_offsets(0, 6, 14, 7) ||
        receiver::valid_source_offsets(0, 0, std::numeric_limits<int>::max(), 7))
        throw std::runtime_error("invalid source snapshot slice bounds");
    for (int count : {0, 1, 3, 4, 9}) {
        int32_t header[two::header_words]{two::magic, two::score_version, 17, 0, 3, 9, 0};
        header[15] = count;
        const size_t bytes = 4 * two::header_words + count * 9;
        two::check_received(header, 12, 17, 3, 9, bytes, true, true);
        if (two::record_bytes(count, true, true) != bytes || two::stride(count, true, true) != (bytes + 3) / 4)
            throw std::runtime_error("invalid packed score slot record length");
    }
    for (int tokens : {1, 33, 257, 20480, 10000000}) {
        const int capacity = tokens * 8;
        for (bool weighted : {false, true}) {
            const auto wire_bytes = two::words(capacity, weighted) * 4;
            const auto start = receiver::flags_offset(capacity, weighted);
            if (start < wire_bytes || start % 64 || start - wire_bytes >= 64 ||
                receiver::allocation_bytes(capacity, weighted) != start + receiver::records * sizeof(receiver::Flag))
                throw std::runtime_error("flags overlap wire records or are misaligned");
            for (int node = 0; node < 2; ++node)
                for (int source = 0; source < 8; ++source) {
                    const auto local = two::record_offset(node * 8 + source, capacity, weighted) * 4;
                    const auto remote = two::record_offset((1 - node) * 8 + source, capacity, weighted) * 4;
                    const auto bytes = two::record_bytes(capacity, weighted);
                    if (!(local + bytes <= remote || remote + bytes <= local) ||
                        local + bytes > two::x3_x4_offset(capacity, weighted) * 4)
                        throw std::runtime_error("receiver record overlaps incoming RDMA or x3/x4");
                }
        }
    }
    std::cout << "receiver layout passed\n";
}
