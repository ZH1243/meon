#include "cuda_buffers.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rdma_proxy;

// Simulate the four-column kernel at each visible prefix. Expected routes
// below are computed from source arrivals, independently of either work table.
static void check_stream(int nodes, bool per_entry, bool delayed, bool halve_backward_tile) {
    ProxyConfig config;
    config.mock_mode = true;
    config.num_nodes = nodes;
    config.num_gpus_per_node = 8;
    const int sources = 8 * nodes;
    if (nodes > 1) config.peers.push_back({1, "localhost", 0});
    config.router_routing_enabled = true;
    config.nvlink_forwarding_enabled = true;
    config.nvlink_forward_completion_notifications_enabled = true;
    config.nvlink_forward_notification_flush_per_entry_enabled = per_entry;
    config.router_pooled_up_gemm_enabled = true;
    config.router_backward_dispatch_enabled = true;
    config.router_delayed_backward_enabled = delayed;
    config.router_num_experts = 2 * sources;
    config.router_top_k = 2;
    config.num_tokens = 11;
    config.token_dimension = 1;
    config.dtype = DataType::kFP32;
    config.expert_gemm_m_tile = 3;
    config.expert_gemm_n_tile = 256;
    config.expert_gemm_backward_n_tile = halve_backward_tile ? 128 : 0;
    config.expert_gemm_dimension = 1024;
    config.expert_gemm_max_swizzle_size = 2;
    const int groups = halve_backward_tile ? 2 : 1;
    CudaBuffers buffers(config);
    buffers.initialize();
    const int a = 1, b = sources / 2, c = sources - 1;
    for (int source = 0; source < sources; ++source) {
        RouterExpertMetadata m;
        m.destination_node_rank = m.destination_gpu_index = 0;
        m.source_node_rank = source / 8;
        m.source_gpu_index = source % 8;
        m.num_nodes = nodes;
        m.num_gpus_per_node = 8;
        m.num_experts = config.router_num_experts;
        m.experts_per_gpu = 2;
        m.first_global_expert = 0;
        m.num_tokens = config.num_tokens;
        m.expert_offsets = {0, 0, 0};
        if (source == a || source == b) {
            m.expert_offsets = {0, 2, 3};
            m.expert_token_indices = source == a ? std::vector<int32_t>{1, 4, 1}
                                                 : std::vector<int32_t>{0, 6, 6};
        } else if (source == c) {
            m.expert_offsets = {0, 1, 2};
            m.expert_token_indices = {3, 3};
        }
        buffers.install_expert_metadata(std::move(m));
    }
    const auto& pub = buffers.router_notification_publication_buffers();
    assert(pub.device_pooled_table.bytes == 6 * 4 * sizeof(int32_t));
    assert(pub.device_pooled_a_idx.bytes == sources * 3 * sizeof(int32_t));
    const auto* table = static_cast<const int32_t*>(pub.device_pooled_table.ptr);
    const auto* flat = static_cast<const int32_t*>(pub.device_pooled_a_idx.ptr);
    auto* pool = static_cast<float*>(buffers.input_pool().ptr);
    const auto* ready = static_cast<const int32_t*>(pub.device_ready_rows.ptr);
    const auto id = [&](int source, int row) { return source * 11 + row; };
    for (int iteration = 0; iteration < 2; ++iteration) {
        buffers.begin_router_notification_iteration(iteration);
        const auto index_uploads = pub.pooled_index_uploads;
        const auto table_uploads = pub.pooled_table_uploads;
        const auto submissions = pub.gather_metadata_submissions;
        const auto ready_writes = pub.ready_rows_publication_count;
        assert(*ready == 0);
        std::fill_n(pool, sources * 11, -1.0f);
        const auto notify = [&](int source, int start, int end) {
            const auto& slice = buffers.nvlink_receive_buffer_for_source(source / 8, source % 8).recv;
            auto* rows = static_cast<float*>(slice.ptr);
            for (int i = start; i < end; ++i) rows[i] = 1000 * iteration + id(source, i);
            buffers.process_router_notification_completion(source / 8, source % 8, iteration, start, end - start);
        };
        const std::vector<int32_t> first = iteration == 0
            ? std::vector<int32_t>{id(a, 1), id(a, 4), id(b, 0)}
            : std::vector<int32_t>{id(b, 0), id(b, 6), id(c, 3)};
        if (iteration == 0) {
            notify(a, 0, 11);
            notify(b, 0, 1);
        } else {
            notify(b, 0, 11);
            notify(c, 0, 11);
        }
        const auto check = [&](const std::vector<int32_t>& expected, int rows) {
            assert(*ready == rows);
            const std::array<std::array<int32_t, 4>, 6> descriptors{{
                {{0, 0, 3, 0}}, {{0, 0, 3, 2}}, {{0, 3, 5, 0}},
                {{0, 3, 5, 2}}, {{1, 5, 8, 0}}, {{1, 5, 8, 2}}
            }};
            for (int r = 0; r < rows; ++r) {
                const auto* row = table + r * 4;
                assert(std::equal(descriptors[r].begin(), descriptors[r].end(), row));
                for (int p = row[1]; p < row[2]; ++p) {
                    assert(flat[p] == expected[p]);
                    const auto weight = 1 + row[0] + row[3];
                    assert(pool[flat[p]] * weight == (1000 * iteration + expected[p]) * weight);
                }
            }
        };
        check(first, 2); // Remaining sources have not supplied their payloads.
        std::vector<int32_t> expected = first;
        if (iteration == 0) {
            notify(c, 0, 11);
            notify(b, 1, 11);
            expected.insert(expected.end(), {id(b, 6), id(c, 3)});
        } else {
            notify(a, 0, 11);
            expected.insert(expected.end(), {id(a, 1), id(a, 4)});
        }
        expected.insert(expected.end(), {id(a, 1), id(b, 6), id(c, 3)});
        check(expected, 6);
        // The last two adjacent M ranges share one upload in aggregated mode.
        assert(pub.pooled_index_uploads - index_uploads == (per_entry ? 3u : 2u));
        assert(pub.pooled_table_uploads - table_uploads == (per_entry ? 3u : 2u));
        assert(pub.gather_metadata_submissions - submissions == (per_entry ? 6u : 2u));
        assert(pub.ready_rows_publication_count - ready_writes == (per_entry ? 6u : 2u));
        CudaBuffers::SavedGather saved;
        if (delayed) {
            saved = buffers.save_backward_gather(iteration);
            assert(saved.groups == groups && saved.table.size() == 12 * groups && saved.indices == expected);
            assert(saved.required.size() == 3u * sources);
            assert(saved.required[a] == (iteration == 0 ? 5 : 0));
            assert(saved.required[b] == (iteration == 0 ? 1 : 7));
            assert(saved.required[c] == (iteration == 0 ? 0 : 4));
            assert(saved.required[2 * sources + a] == 2 && saved.required[2 * sources + b] == 7);
            check(expected, 6);
            // Refuse a vote, then overwrite both pinned slabs before retry.
            const auto attempted_rows = buffers.enqueue_backward_gather(iteration, &saved);
            assert(attempted_rows == 3 * groups);
            buffers.synchronize_router_notification_stream();
            buffers.discard_backward_gather(iteration);
            std::fill_n(static_cast<int32_t*>(pub.host_pooled_table.ptr), 24, -1);
            std::fill_n(static_cast<int32_t*>(pub.host_pooled_a_idx.ptr), 8, -1);
            assert(*ready == 0);
        }
        const auto replay_rows = buffers.enqueue_backward_gather(iteration, delayed ? &saved : nullptr);
        buffers.synchronize_router_notification_stream();
        assert(replay_rows == 3 * groups && *ready == 0);
        const auto complete = [&](int source, int start, int count) {
            buffers.ingest_backward_completion(source / 8, source % 8, iteration, start, count);
            buffers.publish_backward_gather(iteration);
        };
        // A visible M interval publishes all its backward N groups together.
        complete(c, 0, 11);
        assert(*ready == 0);
        complete(b, 0, 1);
        assert(*ready == 0);
        if (iteration == 0) {
            complete(a, 0, 11);
            assert(*ready == groups && table[0] == 0 && table[1] == 0 && table[2] == 3 && table[3] == 0);
            complete(b, 1, 10);
            assert(*ready == 3 * groups && std::equal(expected.begin(), expected.end(), flat));
            if (halve_backward_tile) {
                check(expected, 6);  // The same N bases now cover the narrower activation gradient.
            } else {
                assert(table[4] == 0 && table[5] == 3 && table[6] == 5 && table[7] == 0);
                assert(table[8] == 1 && table[9] == 5 && table[10] == 8 && table[11] == 0);
            }
            buffers.finish_backward_gather(iteration, false);
        } else {
            complete(b, 1, 10);
            assert(*ready == groups);
            buffers.finish_backward_gather(iteration, true);
            assert(*ready == 3 * groups && table[2] == 3 && table[4 * groups - 1] == 2 * (groups - 1));
            assert(std::all_of(table + 4 * groups, table + 12 * groups, [](int32_t d) { return d == 0; }));
            complete(a, 0, 11); // A late completion cannot resurrect cancelled descriptors.
        }
    }
}

static void expect_device_words(const GpuBuffer& buffer, std::initializer_list<int32_t> expected,
                                const char* description) {
    std::vector<int32_t> words(expected.size());
    const auto bytes = words.size() * sizeof(int32_t);
    if (bytes > buffer.bytes) throw std::runtime_error(description);
    if (buffer.is_mock_host_memory) {
        std::copy_n(static_cast<const int32_t*>(buffer.ptr), words.size(), words.data());
    } else {
#if RDMA_PROXY_HAVE_CUDA
        const auto status = cudaMemcpy(words.data(), buffer.ptr, bytes, cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
    }
    if (!std::equal(words.begin(), words.end(), expected.begin())) throw std::runtime_error(description);
}

static void check_disjoint_packed_ranges(bool mock) {
    ProxyConfig config;
    config.mock_mode = mock;
    config.router_routing_enabled = config.nvlink_forwarding_enabled = true;
    config.nvlink_forward_completion_notifications_enabled = config.router_pooled_up_gemm_enabled = true;
    config.router_backward_dispatch_enabled = true;
    config.nvlink_forward_notification_flag_update_mode = NvlinkForwardNotificationFlagUpdateMode::kMemcpy;
    config.num_nodes = config.num_gpus_per_node = 1;
    config.router_num_experts = config.router_top_k = 2;
    config.num_tokens = 8;
    config.expert_gemm_m_tile = 2;
    config.expert_gemm_dimension = config.expert_gemm_n_tile = 2;
    config.token_dimension = 1;
    CudaBuffers buffers(config);
    buffers.initialize();
    RouterExpertMetadata m;
    m.destination_node_rank = m.destination_gpu_index = m.source_node_rank = m.source_gpu_index = 0;
    m.num_nodes = m.num_gpus_per_node = 1;
    m.num_experts = m.experts_per_gpu = m.top_k = 2;
    m.first_global_expert = 0;
    m.num_tokens = 8;
    m.expert_offsets = {0, 4, 8};
    m.expert_token_indices = {0, 1, 6, 7, 0, 1, 2, 3};
    buffers.install_expert_metadata(std::move(m));
    const auto& pub = buffers.router_notification_publication_buffers();
    // Finish initialization on the default stream before comparing untouched device slots.
    synchronize_cuda_stream(nullptr, mock);
    std::fill_n(static_cast<int32_t*>(pub.host_pooled_a_idx.ptr), 8, -2);
    std::fill_n(static_cast<int32_t*>(pub.host_pooled_table.ptr), 16, -3);
    std::fill_n(static_cast<int32_t*>(pub.host_table.ptr), 16, -4);
    buffers.begin_router_notification_iteration(0);
    const auto reset_writes = pub.ready_rows_publication_count;
    buffers.ingest_router_notification_completion(0, 0, 0, 0, 4);
    if (pub.gather_metadata_submissions || pub.ready_rows_publication_count != reset_writes)
        throw std::runtime_error("ingestion published a partial round");
    buffers.schedule_router_notification_completions(0);
    buffers.schedule_router_notification_completions(0); // No further rows are ready.
    buffers.synchronize_router_notification_stream();
    expect_device_words(pub.device_ready_rows, {3}, "first ready prefix");
    expect_device_words(pub.device_pooled_a_idx, {0, 1, 0, 0, 0, 1, 2, 3}, "first index spans or untouched gap");
    expect_device_words(pub.device_pooled_table,
                        {0, 0, 2, 0,  1, 4, 6, 0,  1, 6, 8, 0,  0, 0, 0, 0}, "first pooled table");
    expect_device_words(pub.device_table,
                        {0, 0, 0, 2,  1, 0, 4, 6,  1, 0, 6, 8,  0, 0, 0, 0}, "first logical table");
    if (pub.gather_metadata_submissions != 1 || pub.ready_rows_publication_count != reset_writes + 1 ||
        pub.pooled_index_uploads != 2 || pub.pooled_table_uploads != 1)
        throw std::runtime_error("expected one four-range batch and one ready write");
    // The first DMA has retired. Poison its sources to catch a second submission
    // that accidentally includes ranges belonging to the first ready prefix.
    static_cast<int32_t*>(pub.host_pooled_a_idx.ptr)[0] = -2;
    static_cast<int32_t*>(pub.host_pooled_table.ptr)[0] = -3;
    static_cast<int32_t*>(pub.host_table.ptr)[0] = -4;
    buffers.process_router_notification_completion(0, 0, 0, 4, 4);
    buffers.synchronize_router_notification_stream();
    expect_device_words(pub.device_ready_rows, {4}, "final ready prefix");
    expect_device_words(pub.device_pooled_a_idx, {0, 1, 6, 7, 0, 1, 2, 3}, "final pooled indices");
    expect_device_words(pub.device_pooled_table,
                        {0, 0, 2, 0,  1, 4, 6, 0,  1, 6, 8, 0,  0, 2, 4, 0}, "final pooled table");
    expect_device_words(pub.device_table,
                        {0, 0, 0, 2,  1, 0, 4, 6,  1, 0, 6, 8,  0, 0, 2, 4}, "final logical table");
    if (pub.gather_metadata_submissions != 2 || pub.ready_rows_publication_count != reset_writes + 2 ||
        pub.pooled_index_uploads != 3 || pub.pooled_table_uploads != 2)
        throw std::runtime_error("expected one more batch and one more ready write");

    // Fail during the CPU scan, after restoring indices and resetting the
    // previous nonzero prefix, but before submitting the descriptor upload.
    CudaBuffers::SavedGather saved{{1, 0, 2, 0,  0, 2, 5, 0}, {4, 6, 3, 7}};
    bool rejected = false;
    try {
        buffers.enqueue_backward_gather(0, &saved);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    buffers.synchronize_router_notification_stream();
    if (!rejected) throw std::runtime_error("invalid saved M range accepted");
    expect_device_words(pub.device_pooled_a_idx, {4, 6, 3, 7}, "partial backward indices");
    expect_device_words(pub.device_ready_rows, {0}, "backward reset must precede descriptor scan");
    expect_device_words(pub.device_pooled_table, {0, 0, 2, 0}, "partial backward overwrote descriptors");

    saved.table[6] = 4;
    const auto rows = buffers.enqueue_backward_gather(0, &saved);
    buffers.synchronize_router_notification_stream();
    if (rows != 2) throw std::runtime_error("unexpected backward table size");
    expect_device_words(pub.device_pooled_table, {1, 0, 2, 0,  0, 2, 4, 0}, "restored backward descriptors");
    expect_device_words(pub.device_ready_rows, {0}, "backward published before dispatch");
    buffers.discard_backward_gather(0);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--cuda") {
#if RDMA_PROXY_HAVE_CUDA
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
        check_disjoint_packed_ranges(false);
        return 0;
#else
        return 77;
#endif
    }
    for (int nodes : {1, 2})
        for (bool per_entry : {false, true})
            for (bool delayed : {false, true})
                for (bool halve_tile : {false, true}) check_stream(nodes, per_entry, delayed, halve_tile);
    check_disjoint_packed_ranges(true);
}
