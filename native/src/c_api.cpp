#include "rdma_proxy_c_api.h"

#include "config.hpp"
#include "cpu_affinity.hpp"
#include "logging.hpp"
#include "proxy.hpp"
#include "score_gradients.hpp"

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if RDMA_PROXY_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

struct RdmaProxyHandle {
    explicit RdmaProxyHandle(rdma_proxy::ProxyConfig value)
        : config(std::move(value)), proxy(config) {}

    rdma_proxy::ProxyConfig config;
    rdma_proxy::Proxy proxy;
    bool initialized{false};
    bool shut_down{false};
    bool finished{false};
    uint64_t next_iteration{0};
};

namespace {

thread_local std::string last_error;

void clear_error() {
    last_error.clear();
}

rdma_proxy::DownWaveGeometry down_wave_geometry(const RdmaProxyDownWaveGeometry* geometry) {
    if (!geometry || geometry->struct_size != sizeof(*geometry))
        throw std::runtime_error("invalid down wave geometry descriptor");
    return {geometry->cluster_rows, geometry->num_groups, geometry->group_size, geometry->max_wave_work_ids};
}

int record_current_exception() noexcept {
    try {
        throw;
    } catch (const std::exception& e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown C++ exception";
    }
    return -1;
}

std::vector<char*> make_mutable_argv(
    int argc,
    const char* const* argv,
    std::vector<std::string>& storage) {
    if (argc < 0) {
        throw std::runtime_error("argc must be non-negative");
    }
    if (argc != 0 && argv == nullptr) {
        throw std::runtime_error("argv must be non-null when argc is nonzero");
    }

    storage.clear();
    storage.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::runtime_error("argv contains a null entry");
        }
        storage.emplace_back(argv[i]);
    }

    std::vector<char*> mutable_argv;
    mutable_argv.reserve(storage.size());
    for (auto& argument : storage) {
        mutable_argv.push_back(argument.data());
    }
    return mutable_argv;
}

void select_proxy_cuda_device(const RdmaProxyHandle& handle) {
#if RDMA_PROXY_HAVE_CUDA
    if (handle.config.mock_mode) return;
    const auto status = cudaSetDevice(handle.config.cuda_device_id);
    if (status != cudaSuccess) {
        throw std::runtime_error(
            "cudaSetDevice failed in proxy iteration coordinator: " +
            std::string(cudaGetErrorString(status)));
    }
#else
    (void)handle;
#endif
}

RdmaProxyDeviceBufferRequest make_c_device_buffer_request(
    const rdma_proxy::DeviceBufferAllocationRequest& request) {
    if (request.dimensions.size() > 2) {
        throw std::runtime_error(
            "external device-buffer request has more than two dimensions");
    }
    if (request.bytes > std::numeric_limits<uint64_t>::max()) {
        throw std::runtime_error("external device-buffer byte size exceeds C ABI range");
    }
    RdmaProxyDeviceBufferRequest result{};
    result.struct_size = sizeof(result);
    result.version = 1;
    result.kind = static_cast<int32_t>(request.kind);
    result.element_type = static_cast<int32_t>(request.element_type);
    result.peer_rank = request.peer_rank;
    result.source_node_rank = request.source_node_rank;
    result.source_gpu_index = request.source_gpu_index;
    result.dimension_count = static_cast<uint32_t>(request.dimensions.size());
    result.bytes = static_cast<uint64_t>(request.bytes);
    for (std::size_t index = 0; index < request.dimensions.size(); ++index) {
        if (request.dimensions[index] > std::numeric_limits<uint64_t>::max()) {
            throw std::runtime_error(
                "external device-buffer dimension exceeds C ABI range");
        }
        result.dimensions[index] =
            static_cast<uint64_t>(request.dimensions[index]);
    }
    return result;
}

}  // namespace

extern "C" int rdma_proxy_abi_version(void) {
    return 1;
}

extern "C" int rdma_proxy_get_down_wave_capacity(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry, uint64_t* capacity_words) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished || !capacity_words)
            throw std::runtime_error("invalid down wave capacity query");
        *capacity_words = handle->proxy.down_wave_capacity_words(down_wave_geometry(geometry));
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_down_wave_schedule(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry, uintptr_t device_slab,
    uint64_t capacity_words) {
    return rdma_proxy_configure_down_wave_schedule_with_dx(handle, geometry, 0, device_slab, capacity_words);
}

extern "C" int rdma_proxy_configure_down_wave_schedule_with_dx(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry, uint64_t dx_max_wave_work_ids,
    uintptr_t device_slab, uint64_t capacity_words) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->finished || handle->shut_down)
            throw std::runtime_error("invalid down wave configuration handle");
        select_proxy_cuda_device(*handle);
        auto config = down_wave_geometry(geometry);
        config.dx_max_wave_work_ids = dx_max_wave_work_ids;
        handle->proxy.configure_down_wave_schedule(config, device_slab, capacity_words);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_start_down_wave_schedule(
    RdmaProxyHandle* handle, uint64_t iteration, const uint64_t* counts, uint64_t num_experts,
    uint64_t* table_rows, uint64_t* prefix_entries) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->finished || handle->shut_down || !table_rows ||
            !prefix_entries || table_rows == prefix_entries)
            throw std::runtime_error("invalid down wave start arguments");
        const auto layout = handle->proxy.start_down_wave_schedule(iteration, counts, num_experts);
        *table_rows = layout.table_rows;
        *prefix_entries = layout.prefix_entries;
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_wait_down_wave_schedule(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("invalid down wave wait handle");
        select_proxy_cuda_device(*handle);
        handle->proxy.wait_down_wave_schedule(iteration, cuda_stream, timeout_ms);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_reserve_benchmark_compute(RdmaProxyHandle* handle, int32_t* reserved) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished || !reserved)
            throw std::runtime_error("benchmark compute reservation requires an initialized handle and output");
        select_proxy_cuda_device(*handle);
        *reserved = handle->proxy.reserve_benchmark_compute();
        return 0;
    } catch (...) { return record_current_exception(); }
}

static int reserve_threaded_cpu_scatter(
    RdmaProxyHandle* handle, int32_t address_columns, bool score_codes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished)
            throw std::runtime_error("threaded CPU scatter reservation requires an initialized proxy");
        if (address_columns != 1 && address_columns != 2)
            throw std::runtime_error("threaded CPU scatter reservation requires one or two address columns");
        select_proxy_cuda_device(*handle);
        handle->proxy.reserve_threaded_cpu_scatter(static_cast<std::size_t>(address_columns), score_codes);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_reserve_threaded_cpu_scatter(
    RdmaProxyHandle* handle, int32_t address_columns) {
    return reserve_threaded_cpu_scatter(handle, address_columns, false);
}

extern "C" int rdma_proxy_reserve_threaded_cpu_scatter_with_score_codes(
    RdmaProxyHandle* handle, int32_t address_columns) {
    return reserve_threaded_cpu_scatter(handle, address_columns, true);
}

extern "C" int rdma_proxy_configure_cpu_scatter(
    RdmaProxyHandle* handle, const RdmaProxyCpuScatterConfig* config) {
    clear_error();
    try {
        if (!handle || !config || !handle->initialized || handle->shut_down ||
            handle->finished || (handle->next_iteration != 0 && !handle->config.router_dynamic_routing_enabled))
            throw std::runtime_error("CPU scatter requires an idle handle during routing setup");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_cpu_scatter(*config);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_configure_cpu_route_weights(
    RdmaProxyHandle* handle, uintptr_t packed_weights, uint64_t routes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            (handle->next_iteration != 0 && !handle->config.router_dynamic_routing_enabled) || routes > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("CPU route weights require an idle handle during routing setup");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_cpu_route_weights(packed_weights, static_cast<std::size_t>(routes));
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_cpu_scatter_deferred(RdmaProxyHandle* handle, uint64_t bytes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            (handle->next_iteration != 0 && !handle->config.router_dynamic_routing_enabled) || bytes > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("deferred CPU scatter requires an idle handle during routing setup");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_cpu_scatter_deferred(static_cast<std::size_t>(bytes));
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_cpu_scatter_threaded(RdmaProxyHandle* handle, uint64_t bytes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            (handle->next_iteration != 0 && !handle->config.router_dynamic_routing_enabled) || bytes > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("threaded CPU scatter requires an idle handle during routing setup");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_cpu_scatter_threaded(static_cast<std::size_t>(bytes));
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_cpu_scatter_async(
    RdmaProxyHandle* handle, const RdmaProxyCpuScatterConfig* config, uintptr_t packed_weights,
    uint64_t slab_bytes) {
    clear_error();
    try {
        if (!handle || !config || !handle->initialized || handle->shut_down || handle->finished ||
            slab_bytes > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("invalid async CPU scatter configuration");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_cpu_scatter_async(*config, packed_weights, static_cast<std::size_t>(slab_bytes));
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_wait_cpu_scatter_ready(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("invalid deferred CPU scatter wait handle");
        select_proxy_cuda_device(*handle);
        handle->proxy.wait_cpu_scatter_ready(iteration, cuda_stream, timeout_ms);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_local_router_assignments(
    RdmaProxyHandle* handle, int32_t* experts, float* weights, uint64_t capacity,
    uint64_t* count, uint64_t* num_tokens, uint64_t* top_k) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !count ||
            !num_tokens || !top_k || ((experts == nullptr) != (weights == nullptr)) ||
            (!experts && capacity))
            throw std::runtime_error("invalid original router assignment query");
        handle->proxy.copy_original_router_assignments(experts, weights, capacity, *count, *num_tokens, *top_k);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" RdmaProxyHandle* rdma_proxy_create(
    int argc,
    const char* const* argv) {
    clear_error();
    try {
        std::vector<std::string> argument_storage;
        auto mutable_argv = make_mutable_argv(argc, argv, argument_storage);
        auto config = rdma_proxy::load_config(argc, mutable_argv.data());
        rdma_proxy::Logger::instance().set_level(
            rdma_proxy::log_level_from_string(config.log_level));
        rdma_proxy::apply_cpu_affinity(config);
        return new RdmaProxyHandle(std::move(config));
    } catch (...) {
        record_current_exception();
        return nullptr;
    }
}

extern "C" int rdma_proxy_set_device_buffer_allocator(
    RdmaProxyHandle* handle,
    RdmaProxyDeviceBufferAllocator allocator,
    void* context) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_set_device_buffer_allocator received a null handle";
        return -1;
    }
    if (handle->initialized) {
        last_error = "device-buffer allocator must be set before proxy initialization";
        return -1;
    }
    try {
        if (allocator == nullptr) {
            handle->proxy.set_external_device_buffer_allocator({});
        } else {
            handle->proxy.set_external_device_buffer_allocator(
                [allocator, context](
                    const rdma_proxy::DeviceBufferAllocationRequest& request) -> void* {
                    const auto c_request = make_c_device_buffer_request(request);
                    return reinterpret_cast<void*>(allocator(context, &c_request));
                });
        }
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_initialize(RdmaProxyHandle* handle) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_initialize received a null handle";
        return -1;
    }
    try {
        handle->proxy.initialize();
        handle->initialized = true;
        handle->shut_down = false;
        handle->finished = false;
        handle->next_iteration = 0;
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_configure_down_ready_trace(
    RdmaProxyHandle* handle, int32_t final_groups, uintptr_t* device_address) {
    clear_error();
    try {
        if (!handle || !device_address || !handle->initialized || handle->shut_down ||
            handle->next_iteration != 0 || handle->finished)
            throw std::runtime_error("invalid down-ready trace configuration request");
        *device_address = handle->proxy.configure_down_ready_trace(final_groups);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_read_down_ready_trace(
    RdmaProxyHandle* handle, uint64_t iteration, int32_t* groups,
    double* times_us, uint64_t capacity, uint64_t* count) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !groups || !times_us || !count)
            throw std::runtime_error("invalid down-ready trace read request");
        const auto observations = handle->proxy.read_down_ready_trace(iteration);
        if (capacity < observations.size()) throw std::runtime_error("down-ready trace capacity too small");
        for (std::size_t i = 0; i < observations.size(); ++i) {
            groups[i] = observations[i].first;
            times_us[i] = observations[i].second;
        }
        *count = observations.size();
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_return_copies(
    RdmaProxyHandle* handle, const RdmaProxyReturnCopy* copies, uint64_t count,
    const int64_t* rows, uint64_t row_count, uint64_t width, uint64_t tile,
    uint64_t group_tiles, uint64_t element_bytes, int32_t per_group, uintptr_t down_done) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down ||
            handle->next_iteration != 0 || handle->finished || (per_group != 0 && per_group != 1))
            throw std::runtime_error("invalid return-copy configuration request");
        handle->proxy.configure_return_copies(copies, count, rows, row_count, width,
                                             tile, group_tiles, element_bytes, per_group != 0, down_done);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_arm_return_copies(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("invalid return-copy arm request");
        handle->proxy.arm_return_copies(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_return_ready_prefix(
    RdmaProxyHandle* handle, uint64_t iteration, int32_t* prefix) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !prefix)
            throw std::runtime_error("invalid return-ready prefix request");
        *prefix = handle->proxy.return_ready_prefix(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_return_ready_publication(
    RdmaProxyHandle* handle, uintptr_t* host_address, uintptr_t* device_address) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !host_address || !device_address)
            throw std::runtime_error("invalid return-ready publication request");
        const auto addresses = handle->proxy.return_ready_publication_addresses();
        *host_address = addresses.first;
        *device_address = addresses.second;
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_run(RdmaProxyHandle* handle) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_run received a null handle";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "rdma_proxy_run requires an initialized proxy";
        return -1;
    }
    if (handle->next_iteration != 0 || handle->finished) {
        last_error = "rdma_proxy_run cannot follow per-iteration execution";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        handle->proxy.run();
        if (handle->config.num_iterations != 0) {
            handle->next_iteration = handle->config.num_iterations;
            handle->finished = true;
        }
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_dynamic_routing_enabled(RdmaProxyHandle* handle, int32_t* enabled) {
    clear_error();
    if (!handle || !enabled) {
        last_error = "invalid dynamic routing query";
        return -1;
    }
    *enabled = handle->config.router_dynamic_routing_enabled;
    return 0;
}

extern "C" int rdma_proxy_benchmark_metadata_enabled(RdmaProxyHandle* handle, int32_t* enabled) {
    clear_error();
    if (!handle || !enabled) {
        last_error = "invalid benchmark metadata query";
        return -1;
    }
    *enabled = handle->config.router_benchmark_metadata_enabled;
    return 0;
}

extern "C" int rdma_proxy_get_benchmark_routing_config(
    RdmaProxyHandle* handle, RdmaProxyBenchmarkConfig* output) {
    clear_error();
    if (!handle || handle->shut_down || !handle->config.router_benchmark_metadata_enabled ||
        !output || output->struct_size < sizeof(*output)) {
        last_error = "invalid benchmark routing configuration request";
        return -1;
    }
    const auto& config = handle->config;
    if (config.rdma_device_name.size() >= sizeof(output->rdma_device_name)) {
        last_error = "benchmark metadata RDMA device name exceeds ABI capacity";
        return -1;
    }
    RdmaProxyBenchmarkConfig result{};
    result.struct_size = sizeof(result);
    result.num_tokens = config.num_tokens;
    result.router_seed = config.router_seed;
    result.completion_timeout_ms = config.completion_timeout_ms;
    result.cuda_device_id = config.cuda_device_id;
    result.node_rank = config.node_rank;
    result.local_gpu_index = config.local_gpu_index;
    result.num_gpus_per_node = config.num_gpus_per_node;
    result.num_nodes = config.num_nodes;
    result.rdma_port = config.rdma_port;
    result.gid_index = config.gid_index;
    std::copy(config.rdma_device_name.begin(), config.rdma_device_name.end(), result.rdma_device_name);
    *output = result;
    return 0;
}

extern "C" int rdma_proxy_get_benchmark_routing_shape(
    RdmaProxyHandle* handle, int32_t* num_experts, int32_t* top_k) {
    clear_error();
    if (!handle || handle->shut_down || !handle->config.router_benchmark_metadata_enabled ||
        !num_experts || !top_k) {
        last_error = "invalid benchmark routing shape request";
        return -1;
    }
    *num_experts = handle->config.router_num_experts;
    *top_k = handle->config.router_top_k;
    return 0;
}

template <typename Install>
static int install_benchmark_routing(RdmaProxyHandle* handle, uint64_t iteration,
                                     const RdmaProxyBenchmarkRouting* routing, Install install) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
        !handle->config.router_benchmark_metadata_enabled || iteration != handle->next_iteration ||
        !routing || routing->struct_size < sizeof(*routing)) {
        last_error = "benchmark routing installation requires the next unfinished benchmark iteration and valid views";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        install(handle->proxy, *routing);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_install_benchmark_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing) {
    return install_benchmark_routing(handle, iteration, routing, [iteration](auto& proxy, const auto& route) {
        proxy.install_benchmark_routing(iteration, route);
    });
}

extern "C" int rdma_proxy_install_borrowed_benchmark_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing) {
    return install_benchmark_routing(handle, iteration, routing, [iteration](auto& proxy, const auto& route) {
        proxy.install_borrowed_benchmark_routing(iteration, route);
    });
}

extern "C" int rdma_proxy_install_borrowed_benchmark_host_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route) {
    if (!host_route) {
        last_error = "benchmark host routing installation requires a host route";
        return -1;
    }
    return install_benchmark_routing(handle, iteration, routing, [iteration, host_route](auto& proxy, const auto& route) {
        proxy.install_borrowed_benchmark_routing(iteration, route, host_route);
    });
}

extern "C" int rdma_proxy_install_borrowed_benchmark_route_views(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route) {
    if (!host_route) {
        last_error = "benchmark route view installation requires a host route";
        return -1;
    }
    return install_benchmark_routing(handle, iteration, routing, [iteration, host_route](auto& proxy, const auto& route) {
        proxy.install_borrowed_benchmark_route_views(iteration, route, *host_route);
    });
}

extern "C" uint32_t rdma_proxy_benchmark_device_weights_descriptor_size(void) {
    return sizeof(RdmaProxyBenchmarkDeviceWeights);
}

static int install_benchmark_device_indices(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices,
    rdma_proxy::BenchmarkInstall mode) {
    if (!host_route || !device_indices) {
        last_error = "benchmark device index installation requires host and device views";
        return -1;
    }
    return install_benchmark_routing(handle, iteration, routing,
        [iteration, host_route, device_indices, mode](auto& proxy, const auto& route) {
            proxy.install_borrowed_benchmark_route_views(iteration, route, *host_route, device_indices, mode);
        });
}

extern "C" int rdma_proxy_install_borrowed_benchmark_device_indices(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices) {
    return install_benchmark_device_indices(handle, iteration, routing, host_route, device_indices,
                                            rdma_proxy::BenchmarkInstall::Synchronous);
}

extern "C" int rdma_proxy_install_benchmark_device_indices_for_compute(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices) {
    return install_benchmark_device_indices(handle, iteration, routing, host_route, device_indices,
                                            rdma_proxy::BenchmarkInstall::ForCompute);
}

extern "C" int rdma_proxy_install_benchmark_before_staging(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices) {
    return install_benchmark_device_indices(handle, iteration, routing, host_route, device_indices,
                                            rdma_proxy::BenchmarkInstall::BeforeStaging);
}

extern "C" int rdma_proxy_start_benchmark_local_forwarding(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkLocalStaging* staging) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            iteration != handle->next_iteration || !staging)
            throw std::runtime_error("local forwarding requires the next unfinished benchmark iteration");
        handle->proxy.start_benchmark_local_forwarding(iteration, *staging);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_complete_benchmark_staging(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            iteration != handle->next_iteration)
            throw std::runtime_error("staging completion requires the next unfinished proxy iteration");
        select_proxy_cuda_device(*handle);
        handle->proxy.complete_benchmark_staging(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_retire_borrowed_benchmark_routing(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || !handle->config.router_benchmark_metadata_enabled) {
        last_error = "benchmark routing retirement requires an initialized benchmark proxy";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        handle->proxy.retire_borrowed_benchmark_routing(iteration);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_benchmark_metadata_reuse_available(RdmaProxyHandle* handle, int32_t* available) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || !available) {
        last_error = "metadata reuse capability requires an initialized proxy and an output";
        return -1;
    }
    *available = handle->proxy.benchmark_metadata_reuse_available();
    return 0;
}

template <typename Action>
static int benchmark_metadata_readiness(RdmaProxyHandle* handle, uint64_t iteration, Action action) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            iteration != handle->next_iteration)
            throw std::runtime_error("metadata reuse requires the next unfinished proxy iteration");
        (handle->proxy.*action)(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_exchange_benchmark_metadata_reuse(RdmaProxyHandle* handle, uint64_t iteration) {
    return benchmark_metadata_readiness(handle, iteration, &rdma_proxy::Proxy::exchange_benchmark_metadata_reuse);
}

extern "C" int rdma_proxy_exchange_benchmark_metadata_ready(RdmaProxyHandle* handle, uint64_t iteration) {
    return benchmark_metadata_readiness(handle, iteration, &rdma_proxy::Proxy::exchange_benchmark_metadata_ready);
}

extern "C" int rdma_proxy_check_benchmark_metadata_ready(RdmaProxyHandle* handle, uint64_t iteration) {
    return benchmark_metadata_readiness(handle, iteration, &rdma_proxy::Proxy::check_benchmark_metadata_ready);
}

extern "C" int rdma_proxy_prepare_routing(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
        !handle->config.router_dynamic_routing_enabled || iteration != handle->next_iteration) {
        last_error = "routing preparation requires the next unfinished dynamic iteration";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        handle->proxy.prepare_routing(iteration);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_routing_extents(
    RdmaProxyHandle* handle, uint64_t* indices_per_source, uint64_t* table_rows) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || !indices_per_source || !table_rows) {
        last_error = "invalid routing extent query";
        return -1;
    }
    try {
        const auto& p = handle->proxy.router_notification_publication_buffers();
        if (!p.a_idx_capacity) throw std::runtime_error("no gather metadata has been installed");
        *indices_per_source = p.a_idx_capacity;
        *table_rows = p.table_rows;
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_num_iterations(
    RdmaProxyHandle* handle,
    uint64_t* num_iterations) {
    clear_error();
    if (handle == nullptr || num_iterations == nullptr) {
        last_error = "rdma_proxy_get_num_iterations received a null argument";
        return -1;
    }
    *num_iterations = static_cast<uint64_t>(handle->config.num_iterations);
    return 0;
}

enum class IterationAction { Run, RunPayload, ForwardDone, BeginSaved, BeginUnsaved, RetireTrainingRoute,
                             ReleaseForward, ActivateSaved,
                             PrepareReceivers, AcceptReceivers, RejectReceivers, PrepareBackward, RunBackward,
                             StartBackwardReturns, FinishBackwardReturns, Complete, CompleteWithRetirement };

static int execute_iteration(RdmaProxyHandle* handle, uint64_t iteration, IterationAction action,
                             uint64_t* backward_rows = nullptr, uint64_t operation = 0) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_run_iteration received a null handle";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "rdma_proxy_run_iteration requires an initialized proxy";
        return -1;
    }
    if (handle->config.num_iterations == 0) {
        last_error = "per-iteration execution requires finite num_iterations";
        return -1;
    }
    if (handle->finished) {
        last_error = "proxy run is already finished";
        return -1;
    }
    const bool backward = action == IterationAction::PrepareBackward || action == IterationAction::RunBackward ||
        action == IterationAction::AcceptReceivers || action == IterationAction::RejectReceivers ||
        action == IterationAction::StartBackwardReturns || action == IterationAction::FinishBackwardReturns ||
        action == IterationAction::Complete;
    const bool selected = handle->config.router_delayed_backward_enabled && backward;
    if (action != IterationAction::ActivateSaved && action != IterationAction::PrepareReceivers &&
        (selected ? !handle->proxy.selected_backward(iteration) : iteration != handle->next_iteration)) {
        last_error = "proxy iterations must be submitted in increasing order";
        return -1;
    }
    try {
        // cudaSetDevice state is host-thread-local. Per-iteration embedding may
        // call this function from a coordinator thread other than the thread
        // that initialized the proxy, so select the configured device here.
        select_proxy_cuda_device(*handle);
        if (action == IterationAction::ActivateSaved) {
            handle->proxy.activate_saved_forward(iteration);
            return 0;
        }
        if (action == IterationAction::BeginSaved || action == IterationAction::BeginUnsaved) {
            handle->proxy.begin_training_forward(iteration, action == IterationAction::BeginSaved);
            return 0;
        }
        if (action == IterationAction::RetireTrainingRoute) {
            handle->proxy.retire_training_forward_routing(iteration);
            return 0;
        }
        if (action == IterationAction::ReleaseForward) {
            handle->proxy.release_forward(iteration);
            ++handle->next_iteration;
            return 0;
        }
        if (action == IterationAction::RunPayload) {
            handle->proxy.run_iteration_payload(iteration);
            return 0;
        }
        if (action == IterationAction::ForwardDone) {
            handle->proxy.complete_forward_step(iteration);
            return 0;
        }
        if (action == IterationAction::PrepareBackward || action == IterationAction::PrepareReceivers) {
            if (!backward_rows) throw std::runtime_error("missing backward table extent");
            *backward_rows = action == IterationAction::PrepareReceivers
                ? handle->proxy.prepare_backward_receivers(iteration, operation)
                : handle->proxy.prepare_backward_step(iteration);
            return 0;
        }
        if (action == IterationAction::AcceptReceivers || action == IterationAction::RejectReceivers) {
            handle->proxy.resolve_backward_receivers(iteration, action == IterationAction::AcceptReceivers);
            return 0;
        }
        if (action == IterationAction::RunBackward) {
            handle->proxy.run_backward_payload(iteration);
            return 0;
        }
        if (action == IterationAction::StartBackwardReturns) {
            handle->proxy.start_backward_returns(iteration);
            return 0;
        }
        if (action == IterationAction::FinishBackwardReturns) {
            handle->proxy.finish_backward_returns(iteration);
            return 0;
        }
        if (action == IterationAction::Complete || action == IterationAction::CompleteWithRetirement)
            handle->proxy.complete_iteration_step(iteration, action == IterationAction::CompleteWithRetirement);
        else
            handle->proxy.run_iteration_step(iteration);
        if (!selected) ++handle->next_iteration;
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_run_iteration(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::Run);
}

extern "C" int rdma_proxy_run_iteration_payload(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::RunPayload);
}

extern "C" int rdma_proxy_complete_forward(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::ForwardDone);
}

extern "C" int rdma_proxy_enable_epoch_receivers(RdmaProxyHandle* handle) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished)
            throw std::runtime_error("epoch receivers require an initialized proxy");
        handle->proxy.enable_epoch_receivers();
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_training_vote_available(RdmaProxyHandle* handle, int32_t* available) {
    clear_error();
    if (!handle || !handle->initialized || handle->shut_down || !available) {
        last_error = "training vote capability requires an initialized proxy and an output";
        return -1;
    }
    *available = handle->proxy.training_vote_available();
    return 0;
}

extern "C" int rdma_proxy_training_vote(RdmaProxyHandle* handle, uint32_t call, uint64_t operation,
                                        uint64_t generation, int32_t failed, int32_t* decision) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished || !decision ||
            (failed != 0 && failed != 1))
            throw std::runtime_error("invalid training vote arguments or inactive proxy");
        *decision = handle->proxy.training_vote(call, operation, generation, failed != 0);
        return 0;
    } catch (...) { return record_current_exception(); }
}
extern "C" int rdma_proxy_begin_training_forward(RdmaProxyHandle* handle, uint64_t iteration, int32_t save) {
    if (save != 0 && save != 1) {
        last_error = "save must be zero or one";
        return -1;
    }
    return execute_iteration(handle, iteration, save ? IterationAction::BeginSaved : IterationAction::BeginUnsaved);
}
extern "C" int rdma_proxy_retire_training_forward_routing(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::RetireTrainingRoute);
}

extern "C" int rdma_proxy_release_forward(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::ReleaseForward);
}
extern "C" int rdma_proxy_activate_saved_forward(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::ActivateSaved);
}
extern "C" int rdma_proxy_prepare_backward(RdmaProxyHandle* handle, uint64_t iteration, uint64_t* table_rows) {
    return execute_iteration(handle, iteration, IterationAction::PrepareBackward, table_rows);
}
extern "C" int rdma_proxy_prepare_backward_receivers(RdmaProxyHandle* handle, uint64_t iteration, uint64_t operation,
                                                      uint64_t* table_rows) {
    return execute_iteration(handle, iteration, IterationAction::PrepareReceivers, table_rows, operation);
}
extern "C" int rdma_proxy_resolve_backward_receivers(RdmaProxyHandle* handle, uint64_t iteration, int32_t accepted) {
    if (accepted != 0 && accepted != 1) {
        last_error = "accepted must be zero or one";
        return -1;
    }
    return execute_iteration(handle, iteration, accepted ? IterationAction::AcceptReceivers : IterationAction::RejectReceivers);
}
extern "C" int rdma_proxy_run_backward_payload(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::RunBackward);
}

extern "C" int rdma_proxy_launch_score_gradients(
    const RdmaProxyScoreGradients* gradients, uintptr_t cuda_stream) {
    clear_error();
    try {
        if (!gradients || gradients->struct_size != sizeof(*gradients))
            throw std::runtime_error("invalid score gradient descriptor");
        const auto& g = *gradients;
        if (!g.scores || (g.top_k != 4 && g.top_k != 8 && g.top_k != 16) ||
            !g.num_sources || g.num_sources > (g.top_k == 16 ? 4096u : 8192u) ||
            !g.capacity || g.capacity > UINT32_MAX || g.score_stride < g.capacity * g.top_k ||
            g.score_stride > SIZE_MAX / sizeof(float) / g.num_sources)
            throw std::runtime_error("invalid score gradient output layout");
        if (g.routes && (!g.codes || !g.scatter_addresses || !g.output_bases || !g.partials ||
                         g.routes > UINT32_MAX || (g.address_columns != 1 && g.address_columns != 2) ||
                         !g.tile_bytes || !g.partial_columns || g.partial_columns > SIZE_MAX / sizeof(float) / g.routes))
            throw std::runtime_error("invalid score gradient inputs");
#if RDMA_PROXY_HAVE_CUDA
        rdma_proxy::launch_score_gradients(g, cuda_stream);
        return 0;
#else
        throw std::runtime_error("score gradient launch requires CUDA");
#endif
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_start_backward_returns(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::StartBackwardReturns);
}
extern "C" int rdma_proxy_finish_backward_returns(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::FinishBackwardReturns);
}

extern "C" int rdma_proxy_complete_iteration(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::Complete);
}

extern "C" int rdma_proxy_complete_iteration_with_retirement(RdmaProxyHandle* handle, uint64_t iteration) {
    return execute_iteration(handle, iteration, IterationAction::CompleteWithRetirement);
}

extern "C" int rdma_proxy_local_iteration_done_enabled(RdmaProxyHandle* handle, int32_t* enabled) {
    clear_error();
    if (!handle || !enabled) {
        last_error = "invalid local iteration_done query";
        return -1;
    }
    *enabled = handle->proxy.local_iteration_done_enabled();
    return 0;
}

extern "C" int rdma_proxy_prepare_early_up(RdmaProxyHandle* handle, uint64_t iteration,
                                             uintptr_t stream, int32_t* armed) {
    clear_error();
    try {
        if (!handle || !armed || !stream || !handle->initialized || handle->shut_down ||
            handle->finished || iteration != handle->next_iteration)
            throw std::runtime_error("early up launch requires the current iteration and a compute stream");
        select_proxy_cuda_device(*handle);
        *armed = handle->proxy.prepare_early_up(iteration, stream);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_prepare_local_publication(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            iteration != handle->next_iteration)
            throw std::runtime_error("local publication requires the next unfinished proxy iteration");
        select_proxy_cuda_device(*handle);
        handle->proxy.prepare_local_publication(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_bind_native_local_publication(RdmaProxyHandle* handle, uintptr_t stream,
                                                         const RdmaProxyCpuScatterConfig* scatter, size_t bytes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished)
            throw std::runtime_error("native local-publication binding requires an initialized proxy");
        select_proxy_cuda_device(*handle);
        handle->proxy.bind_native_local_publication(stream, scatter, bytes);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_native_local_publication(RdmaProxyHandle* handle, uint64_t iteration, int32_t* state) {
    clear_error();
    try {
        if (!handle || !state || handle->shut_down || handle->finished || iteration != handle->next_iteration)
            throw std::runtime_error("native local-publication query requires the next unfinished iteration");
        *state = handle->proxy.native_local_publication_state(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_cancel_early_up(RdmaProxyHandle* handle, uint64_t iteration) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("early up cancellation requires an initialized proxy");
        select_proxy_cuda_device(*handle);
        handle->proxy.cancel_early_up(iteration);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_prepare_iteration(
    RdmaProxyHandle* handle,
    uint64_t iteration) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_prepare_iteration received a null handle";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "rdma_proxy_prepare_iteration requires an initialized proxy";
        return -1;
    }
    if (handle->config.num_iterations == 0) {
        last_error = "per-iteration execution requires finite num_iterations";
        return -1;
    }
    if (handle->finished || iteration != handle->next_iteration) {
        last_error = "only the next unfinished proxy iteration can be prepared";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        handle->proxy.prepare_iteration_step(iteration);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_record_computation_end(
    RdmaProxyHandle* handle,
    uint64_t iteration,
    uintptr_t cuda_stream) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_record_computation_end received a null handle";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "recording computation end requires an initialized proxy";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        handle->proxy.record_router_computation_end(
            iteration, cuda_stream);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_computation_elapsed_ms(
    RdmaProxyHandle* handle,
    uint64_t iteration,
    float* elapsed_ms) {
    clear_error();
    if (handle == nullptr || elapsed_ms == nullptr) {
        last_error = "rdma_proxy_get_computation_elapsed_ms received a null argument";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "querying computation time requires an initialized proxy";
        return -1;
    }
    try {
        select_proxy_cuda_device(*handle);
        *elapsed_ms = handle->proxy.router_computation_elapsed_ms(iteration);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_computation_num_tokens(
    RdmaProxyHandle* handle,
    uint64_t* num_tokens) {
    clear_error();
    if (handle == nullptr || num_tokens == nullptr) {
        last_error = "rdma_proxy_get_computation_num_tokens received a null argument";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "querying computation tokens requires an initialized proxy";
        return -1;
    }
    try {
        const auto count = handle->proxy.router_computation_num_tokens();
        if (count > std::numeric_limits<uint64_t>::max()) {
            throw std::runtime_error(
                "router computation token count exceeds C ABI range");
        }
        *num_tokens = static_cast<uint64_t>(count);
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_computation_expert_counts(
    RdmaProxyHandle* handle, uint64_t* counts, uint64_t capacity,
    uint64_t* num_experts) {
    clear_error();
    if (!handle || !num_experts || (!counts && capacity != 0)) {
        last_error = "invalid expert-count query arguments";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "querying expert counts requires an initialized proxy";
        return -1;
    }
    try {
        const auto state = handle->proxy.router_computation_scheduler_state();
        if (!state.initialized) throw std::runtime_error("router scheduler is not initialized");
        *num_experts = state.expert_total_tokens.size();
        if (!counts) return 0;
        if (capacity < *num_experts) throw std::runtime_error("expert-count capacity is too small");
        for (std::size_t i = 0; i < state.expert_total_tokens.size(); ++i) {
            counts[i] = state.expert_total_tokens[i];
        }
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_get_intra_node_source_masks(
    RdmaProxyHandle* handle, int32_t source_node, uint8_t* masks,
    uint64_t capacity, uint64_t* count) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !count ||
            (!masks && capacity)) throw std::runtime_error("invalid source-mask query");
        const auto values = handle->proxy.intra_node_source_masks(source_node);
        *count = values.size();
        if (!masks) return 0;
        if (capacity < values.size()) throw std::runtime_error("source-mask capacity too small");
        std::copy(values.begin(), values.end(), masks);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_build_intra_node_combine_rows(
    RdmaProxyHandle* handle, const int32_t* source_nodes, uint64_t num_nodes,
    uint64_t capacity, int32_t* rows, uint64_t row_elements, uint64_t* domain_counts) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished)
            throw std::runtime_error("combine row setup requires an initialized idle proxy");
        handle->proxy.build_intra_node_combine_rows(
            source_nodes, num_nodes, capacity, rows, row_elements, domain_counts);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_return_maps(
    RdmaProxyHandle* handle, const int32_t* nodes, uint64_t num_nodes, uint64_t capacity,
    uintptr_t device_slab, uint64_t words, int32_t include_inter) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            (include_inter != 0 && include_inter != 1))
            throw std::runtime_error("invalid return map configuration");
        select_proxy_cuda_device(*handle);
        handle->proxy.configure_return_maps(nodes, num_nodes, capacity, device_slab, words, include_inter != 0);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_start_return_maps(
    RdmaProxyHandle* handle, uint64_t iteration, uint64_t* intra_counts,
    uint64_t* outgoing_counts, uint64_t num_nodes) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished ||
            !intra_counts || !outgoing_counts || intra_counts == outgoing_counts)
            throw std::runtime_error("invalid return map start arguments");
        handle->proxy.start_return_maps(iteration, intra_counts, outgoing_counts, num_nodes);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_wait_return_maps(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("invalid return map wait handle");
        select_proxy_cuda_device(*handle);
        handle->proxy.wait_return_maps(iteration, cuda_stream, timeout_ms);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_outgoing_token_indices(
    RdmaProxyHandle* handle, int32_t destination_node, uint64_t* indices,
    uint64_t capacity, uint64_t* count, uint64_t* num_tokens) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !count ||
            !num_tokens || (!indices && capacity))
            throw std::runtime_error("invalid outgoing token-index query");
        handle->proxy.copy_outgoing_token_indices(destination_node, indices, capacity, *count, *num_tokens);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_build_inter_node_combine_rows(
    RdmaProxyHandle* handle, const int32_t* destination_nodes, uint64_t num_nodes,
    uint64_t num_tokens, int32_t* rows, uint64_t row_elements) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || handle->finished)
            throw std::runtime_error("combine row setup requires an initialized idle proxy");
        handle->proxy.build_inter_node_combine_rows(
            destination_nodes, num_nodes, num_tokens, rows, row_elements);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_get_rdma_return_receive_rows(
    RdmaProxyHandle* handle, int32_t peer, uint64_t* rows) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !rows)
            throw std::runtime_error("invalid RDMA return row query");
        *rows = handle->proxy.rdma_return_receive_rows(peer);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_enable_score_returns(RdmaProxyHandle* handle) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down)
            throw std::runtime_error("invalid score return setup");
        handle->proxy.enable_score_returns();
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_configure_rdma_returns(
    RdmaProxyHandle* handle, const RdmaProxyNetworkReturnBuffer* buffers, uint64_t count,
    uint64_t width, uint64_t tile_n, uint64_t group_tiles, uint64_t element_bytes,
    uint64_t chunk_bytes, uint64_t timeout_ms, uintptr_t* mapped_device_prefix) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !mapped_device_prefix)
            throw std::runtime_error("invalid RDMA return setup");
        *mapped_device_prefix = handle->proxy.configure_rdma_returns(
            buffers, count, width, tile_n, group_tiles, element_bytes, chunk_bytes, timeout_ms);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_enable_rdma_return_receive_publication(
    RdmaProxyHandle* handle, uintptr_t* host_address, uintptr_t* device_address) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !host_address || !device_address)
            throw std::runtime_error("invalid RDMA return receive publication request");
        const auto addresses = handle->proxy.enable_rdma_return_receive_publication();
        *host_address = addresses.first;
        *device_address = addresses.second;
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_check_rdma_return(
    RdmaProxyHandle* handle, int32_t peer, const char* sent_sha256, const char* received_sha256) {
    clear_error();
    try {
        if (!handle || !handle->initialized || handle->shut_down || !sent_sha256 || !received_sha256)
            throw std::runtime_error("invalid RDMA return check");
        handle->proxy.check_rdma_return(peer, sent_sha256, received_sha256);
        return 0;
    } catch (...) { return record_current_exception(); }
}

extern "C" int rdma_proxy_finish(RdmaProxyHandle* handle) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_finish received a null handle";
        return -1;
    }
    if (!handle->initialized || handle->shut_down) {
        last_error = "rdma_proxy_finish requires an initialized proxy";
        return -1;
    }
    if (handle->config.num_iterations == 0) {
        last_error = "per-iteration execution requires finite num_iterations";
        return -1;
    }
    if (handle->next_iteration != handle->config.num_iterations) {
        last_error = "cannot finish before all configured iterations complete";
        return -1;
    }
    if (handle->finished) return 0;
    try {
        handle->proxy.finish_run();
        handle->finished = true;
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" int rdma_proxy_shutdown(RdmaProxyHandle* handle) {
    clear_error();
    if (handle == nullptr) {
        last_error = "rdma_proxy_shutdown received a null handle";
        return -1;
    }
    try {
        handle->proxy.shutdown();
        handle->shut_down = true;
        return 0;
    } catch (...) {
        return record_current_exception();
    }
}

extern "C" void rdma_proxy_destroy(RdmaProxyHandle* handle) {
    delete handle;
}

extern "C" int rdma_proxy_run_argv(
    int argc,
    const char* const* argv) {
    clear_error();
    RdmaProxyHandle* handle = rdma_proxy_create(argc, argv);
    if (handle == nullptr) return -1;

    int status = rdma_proxy_initialize(handle);
    if (status == 0) status = rdma_proxy_run(handle);

    const std::string operation_error = last_error;
    const int shutdown_status = rdma_proxy_shutdown(handle);
    const std::string shutdown_error = last_error;
    rdma_proxy_destroy(handle);

    if (status != 0) {
        last_error = operation_error;
        return status;
    }
    if (shutdown_status != 0) {
        last_error = shutdown_error;
        return shutdown_status;
    }
    clear_error();
    return 0;
}

extern "C" const char* rdma_proxy_last_error(void) {
    return last_error.c_str();
}
