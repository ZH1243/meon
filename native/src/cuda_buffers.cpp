#include "cuda_buffers.hpp"
#include "benchmark_index_padding.hpp"
#include "iteration_trace.hpp"

#include "logging.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <condition_variable>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#if defined(__linux__) || defined(__APPLE__)
#include <pthread.h>
#endif

#if RDMA_PROXY_HAVE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include "expert_token_idx_standalone.hpp"
#endif

namespace rdma_proxy {
namespace {

#if RDMA_PROXY_HAVE_CUDA
cudaError_t memcpy_batch_async(
    void** dsts, void** srcs, std::size_t* sizes, std::size_t count,
    cudaMemcpyAttributes* attrs, std::size_t* attrs_idxs,
    std::size_t num_attrs, cudaStream_t stream) {
    // CUDA 13 removed the failIdx output parameter from the batch-copy API.
#if CUDART_VERSION >= 13000
    return cudaMemcpyBatchAsync(
        dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream);
#else
    std::size_t fail_idx = 0;
    return cudaMemcpyBatchAsync(
        dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, &fail_idx, stream);
#endif
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

void ensure_ready_event(void*& storage, const char* operation) {
    if (storage) return;
    cudaEvent_t event{};
    check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), operation);
    storage = event;
}

void check_cuda_driver(CUresult status, const char* what) {
    if (status == CUDA_SUCCESS) return;
    const char* name = nullptr;
    const char* description = nullptr;
    (void)cuGetErrorName(status, &name);
    (void)cuGetErrorString(status, &description);
    throw std::runtime_error(
        std::string(what) + ": " +
        (name ? name : "unknown CUDA driver error") +
        (description ? std::string(" (") + description + ")" : std::string{}));
}

#endif

// Submit the newly appended ranges as one stream operation. Earlier ranges
// can still belong to in-flight batches using the same argument storage.
void submit_copy_batch(CudaPreparedForwardBatch& batch, std::size_t first,
                       void* stream, bool mock_mode, const char* operation) {
    const auto count = batch.sizes.size() - first;
    if (count == 0) return;
    if (mock_mode) {
        for (auto i = first; i < batch.sizes.size(); ++i)
            std::memcpy(batch.dsts[i], batch.srcs[i], batch.sizes[i]);
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(memcpy_batch_async(batch.dsts.data() + first, batch.srcs.data() + first,
                                  batch.sizes.data() + first, count, &batch.attributes,
                                  &batch.attribute_index, batch.attribute_count,
                                  reinterpret_cast<cudaStream_t>(stream)), operation);
#else
    (void)stream;
    throw std::runtime_error(std::string(operation) + " requires CUDA support");
#endif
}

uint8_t test_pattern_byte(int source_rank, int destination_rank, int gpu_index, uint64_t iteration, std::size_t offset) {
    uint64_t x = static_cast<uint64_t>(offset);
    x ^= (iteration + 1) * 0x9e3779b97f4a7c15ULL;
    x ^= (static_cast<uint64_t>(source_rank + 1) << 48);
    x ^= (static_cast<uint64_t>(destination_rank + 1) << 32);
    x ^= (static_cast<uint64_t>(gpu_index + 1) << 16);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<uint8_t>(x & 0xffU);
}

std::vector<uint8_t> make_test_pattern(
    std::size_t bytes,
    int source_rank,
    int destination_rank,
    int gpu_index,
    uint64_t iteration) {
    std::vector<uint8_t> pattern(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        pattern[i] = test_pattern_byte(source_rank, destination_rank, gpu_index, iteration, i);
    }
    return pattern;
}

DeviceBufferElementType device_buffer_element_type(DataType dtype) {
    switch (dtype) {
        case DataType::kBF16: return DeviceBufferElementType::kBF16;
        case DataType::kFP16: return DeviceBufferElementType::kFP16;
        case DataType::kFP32: return DeviceBufferElementType::kFP32;
    }
    throw std::runtime_error("unsupported device-buffer data type");
}

DeviceBufferAllocationRequest token_buffer_request(
    DeviceBufferKind kind,
    const ProxyConfig& config,
    std::size_t bytes,
    int peer_rank = -1,
    int source_node_rank = -1,
    int source_gpu_index = -1) {
    DeviceBufferAllocationRequest request;
    request.kind = kind;
    request.element_type = device_buffer_element_type(config.dtype);
    request.peer_rank = peer_rank;
    request.source_node_rank = source_node_rank;
    request.source_gpu_index = source_gpu_index;
    request.bytes = bytes;
    const auto row_bytes = config.token_dimension * dtype_size(config.dtype);
    if (row_bytes == 0 || bytes % row_bytes != 0) {
        throw std::runtime_error("device token-buffer size is not row aligned");
    }
    request.dimensions = {bytes / row_bytes, config.token_dimension};
    return request;
}

// Match the decoder and saved-forward fallback in meon/score_gradients.py.
unsigned score_slot_bits(int top_k) {
    return top_k > 8 ? 4 : 3;
}

std::size_t dynamic_indices_per_source(const ProxyConfig& config, std::size_t local_experts) {
    const auto fanout = std::min<std::size_t>(config.router_top_k, local_experts);
    if (!fanout || config.num_tokens > std::numeric_limits<std::size_t>::max() / fanout)
        throw std::runtime_error("invalid dynamic routing index capacity");
    return config.num_tokens * fanout;
}

}  // namespace

ScatterSlabLayout scatter_slab_layout(std::size_t routes, std::size_t columns, bool weighted, bool score_codes) {
    const auto limit = std::numeric_limits<std::size_t>::max();
    if ((columns != 1 && columns != 2) || routes > limit / (columns * sizeof(int64_t)))
        throw std::runtime_error("invalid CPU scatter staging dimensions");
    const auto scatter_bytes = routes * columns * sizeof(int64_t);
    if (!weighted) {
        if (score_codes) throw std::runtime_error("packed score codes require weighted routing");
        return {scatter_bytes, scatter_bytes, 0, scatter_bytes};
    }
    const auto aligned = [limit](std::size_t bytes) {
        if (bytes > limit - 15) throw std::runtime_error("CPU scatter staging alignment overflows");
        return (bytes + 15) & ~std::size_t{15};
    };
    const auto weight_offset = aligned(scatter_bytes);
    if (routes > (limit - weight_offset) / sizeof(float))
        throw std::runtime_error("CPU scatter weight staging size overflows");
    const auto weight_end = weight_offset + routes * sizeof(float);
    if (!score_codes) return {scatter_bytes, weight_offset, 0, weight_end};
    const auto score_offset = aligned(weight_end);
    if (routes > (limit - score_offset) / sizeof(uint16_t))
        throw std::runtime_error("CPU scatter score code staging size overflows");
    return {scatter_bytes, weight_offset, score_offset, score_offset + routes * sizeof(uint16_t)};
}

#if RDMA_PROXY_HAVE_CUDA
void launch_copy_tokens_kernel(void* dst, const void* src, std::size_t bytes);
#endif

CudaBuffers::CudaBuffers(ProxyConfig config) : config_(std::move(config)) {}

void CudaBuffers::set_external_device_buffer_allocator(
    ExternalDeviceBufferAllocator allocator) {
    if (!buffers_.empty() || input_pool_.ptr || router_send_buffer_.ptr ||
        !nvlink_recv_buffers_.empty() ||
        router_notification_publication_buffers_.device_ready_rows.ptr) {
        throw std::runtime_error(
            "external device-buffer allocator must be set before initialization");
    }
    external_device_buffer_allocator_ = std::move(allocator);
}

CudaBuffers::~CudaBuffers() {
    return_maps_.reset();  // Join before the publication stream and pinned allocation are released.
    try { stop_down_wave_worker(); }
    catch (const std::exception& error) {
        RDMA_PROXY_LOG_WARN("down wave worker cleanup failed: ", error.what());
    }
    try { stop_cpu_scatter_worker(); }
    catch (const std::exception& error) {
        RDMA_PROXY_LOG_WARN("CPU scatter worker cleanup failed: ", error.what());
    }
    try { finish_borrowed_index_writes(); }
    catch (const std::exception& error) {
        RDMA_PROXY_LOG_WARN("borrowed index write cleanup failed: ", error.what());
    }
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode && router_notification_publication_stream_) {
        const auto set_device_status = cudaSetDevice(config_.cuda_device_id);
        if (set_device_status != cudaSuccess) {
            RDMA_PROXY_LOG_WARN(
                "cudaSetDevice failed before router publication cleanup: ",
                cudaGetErrorString(set_device_status));
        } else {
            const auto synchronize_status = cudaStreamSynchronize(
                reinterpret_cast<cudaStream_t>(
                    router_notification_publication_stream_));
            if (synchronize_status != cudaSuccess) {
                RDMA_PROXY_LOG_WARN(
                    "cudaStreamSynchronize failed during router publication cleanup: ",
                    cudaGetErrorString(synchronize_status));
            }
        }
    }
#endif
    if (!config_.mock_mode) {
#if RDMA_PROXY_HAVE_CUDA
        if (early_up_reset_event_) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(early_up_reset_event_));
        if (router_computation_start_event_) {
            const auto status = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(
                router_computation_start_event_));
            if (status != cudaSuccess) {
                RDMA_PROXY_LOG_WARN(
                    "cudaEventDestroy(start) failed during cleanup: ",
                    cudaGetErrorString(status));
            }
        }
        if (router_computation_end_event_) {
            const auto status = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(
                router_computation_end_event_));
            if (status != cudaSuccess) {
                RDMA_PROXY_LOG_WARN(
                    "cudaEventDestroy(end) failed during cleanup: ",
                    cudaGetErrorString(status));
            }
        }
#endif
    }
#if RDMA_PROXY_HAVE_CUDA
    if (down_wave_.event) {
        const auto status = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(down_wave_.event));
        if (status != cudaSuccess)
            RDMA_PROXY_LOG_WARN("cudaEventDestroy(down wave) failed: ", cudaGetErrorString(status));
    }
    if (!config_.mock_mode && cpu_scatter_ready_event_) {
        const auto status = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(cpu_scatter_ready_event_));
        if (status != cudaSuccess)
            RDMA_PROXY_LOG_WARN("cudaEventDestroy(CPU scatter ready) failed during cleanup: ",
                                cudaGetErrorString(status));
    }
#endif
    cpu_scatter_ready_event_ = nullptr;
    router_computation_start_event_ = nullptr;
    router_computation_end_event_ = nullptr;
    destroy_cuda_stream(
        router_notification_publication_stream_, config_.mock_mode);
    router_notification_publication_stream_ = nullptr;
    for (auto& entry : buffers_) {
        if (!config_.router_routing_enabled) free_buffer(entry.send);
        free_buffer(entry.recv);
    }
    free_buffer(router_send_buffer_);
    for (auto& entry : nvlink_recv_buffers_) {
        free_buffer(entry.recv);
        free_buffer(entry.expert_token_indices_device);
        free_buffer(entry.expert_route_weights_device);
    }
    // Unconfirmed peer imports can outlive a failed or partially initialized
    // proxy. Retain a native allocation until process exit in that case.
    if (input_pool_exported_) {
        RDMA_PROXY_LOG_WARN("retaining input pool bytes=", input_pool_.bytes,
                            " because peer CUDA IPC retirement was not confirmed");
    } else {
        free_buffer(input_pool_);
    }
    free_buffer(router_notification_publication_buffers_.device_table);
    free_buffer(router_notification_publication_buffers_.device_pooled_table);
    free_buffer(router_notification_publication_buffers_.device_pooled_a_idx);
    free_buffer(router_notification_publication_buffers_.device_ready_rows);
    free_pinned_buffer(router_notification_publication_buffers_.host_table);
    free_pinned_buffer(router_notification_publication_buffers_.host_pooled_table);
    free_pinned_buffer(router_notification_publication_buffers_.host_pooled_a_idx);
    free_pinned_buffer(router_notification_publication_buffers_.host_ready_rows);
    free_pinned_buffer(router_notification_ready_values_);
    free_pinned_buffer(cpu_scatter_staging_);
    free_pinned_buffer(cpu_route_weights_staging_);
    free_pinned_buffer(cpu_scatter_host_slab_);
    free_pinned_buffer(down_wave_.staging);
    free_pinned_buffer(return_map_staging_);
}

void CudaBuffers::initialize() {
    const auto bytes = token_buffer_bytes();
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        check_cuda(cudaSetDevice(config_.cuda_device_id), "cudaSetDevice");
    }
#else
    if (!config_.mock_mode) {
        throw std::runtime_error(
            "CUDA support was not built. Reconfigure with a CUDA compiler, or set mock_mode=true.");
    }
#endif

    buffers_.clear();
    buffers_.reserve(config_.peers.size());
    if (config_.router_pooled_up_gemm_enabled) {
        const auto sources = static_cast<std::size_t>(config_.num_nodes) * config_.num_gpus_per_node;
        const auto max_rows = static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) + 1;
        if (sources == 0 || config_.num_tokens > max_rows / sources)
            throw std::runtime_error("pooled input row indices exceed int32 range");
        const auto rows = sources * config_.num_tokens;
        if (rows == 0 || config_.token_dimension >
                std::numeric_limits<std::size_t>::max() / rows / dtype_size(config_.dtype))
            throw std::runtime_error("pooled input byte size is out of range");
        allocate_buffer(input_pool_,
            token_buffer_request(DeviceBufferKind::kInputPool, config_, sources * bytes));
    }
    if (config_.router_routing_enabled) {
        allocate_buffer(
            router_send_buffer_,
            token_buffer_request(DeviceBufferKind::kRdmaSend, config_, bytes));
        RDMA_PROXY_LOG_INFO("allocated shared router RDMA send buffer bytes=", bytes);
    }
    for (const auto& peer : config_.peers) {
        PeerGpuBuffers entry;
        entry.peer_rank = peer.node_rank;
        if (config_.router_routing_enabled) {
            entry.send = router_send_buffer_;
        } else {
            allocate_buffer(
                entry.send,
                token_buffer_request(
                    DeviceBufferKind::kRdmaSend, config_, bytes, peer.node_rank));
        }
        allocate_receive_buffer(
            entry.recv,
            token_buffer_request(
                DeviceBufferKind::kRdmaReceive, config_, bytes, peer.node_rank),
            peer.node_rank, config_.local_gpu_index);
        buffers_.push_back(entry);
        RDMA_PROXY_LOG_INFO("allocated GPU buffers for peer ", peer.node_rank, " bytes=", bytes);
    }

    nvlink_recv_buffers_.clear();
    if (config_.nvlink_forwarding_enabled) {
        const auto forwarding_bytes = nvlink_receive_buffer_bytes();
        if (config_.router_routing_enabled) {
            const auto global_gpu_count = static_cast<std::size_t>(config_.num_nodes) *
                static_cast<std::size_t>(config_.num_gpus_per_node);
            nvlink_recv_buffers_.reserve(global_gpu_count);
            for (int source_node = 0; source_node < config_.num_nodes; ++source_node) {
                for (int source_gpu = 0; source_gpu < config_.num_gpus_per_node; ++source_gpu) {
                    NvlinkReceiveBuffer entry;
                    entry.source_node_rank = source_node;
                    entry.source_gpu_index = source_gpu;
                    const auto request = token_buffer_request(
                        DeviceBufferKind::kNvlinkReceive,
                        config_,
                        forwarding_bytes,
                        -1,
                        source_node,
                        source_gpu);
                    if (source_node != config_.node_rank &&
                        source_gpu == config_.local_gpu_index) {
                        alias_buffer(
                            entry.recv,
                            buffers_for_peer(source_node).recv,
                            request);
                        RDMA_PROXY_LOG_INFO(
                            "aliased router direct-RDMA input local_gpu=",
                            config_.local_gpu_index,
                            " source_node=", source_node,
                            " source_gpu=", source_gpu,
                            " bytes=", forwarding_bytes);
                    } else {
                        allocate_receive_buffer(entry.recv, request, source_node, source_gpu);
                    }
                    nvlink_recv_buffers_.push_back(entry);
                    RDMA_PROXY_LOG_INFO(
                        "allocated router NVLink receive buffer local_gpu=", config_.local_gpu_index,
                        " source_node=", source_node,
                        " source_gpu=", source_gpu,
                        " bytes=", forwarding_bytes);
                }
            }
        } else {
            nvlink_recv_buffers_.reserve(static_cast<std::size_t>(config_.num_gpus_per_node - 1));
            for (int source_gpu = 0; source_gpu < config_.num_gpus_per_node; ++source_gpu) {
                if (source_gpu == config_.local_gpu_index) continue;
                NvlinkReceiveBuffer entry;
                entry.source_gpu_index = source_gpu;
                allocate_buffer(
                    entry.recv,
                    token_buffer_request(
                        DeviceBufferKind::kNvlinkReceive,
                        config_,
                        forwarding_bytes,
                        -1,
                        -1,
                        source_gpu));
                nvlink_recv_buffers_.push_back(entry);
                RDMA_PROXY_LOG_INFO("allocated NVLink receive buffer local_gpu=", config_.local_gpu_index,
                                    " source_gpu=", source_gpu,
                                    " bytes=", forwarding_bytes);
            }
        }
    }

    if (config_.router_routing_enabled &&
        config_.nvlink_forward_completion_notifications_enabled) {
        auto& publication = router_notification_publication_buffers_;
        allocate_pinned_buffer(publication.host_ready_rows, sizeof(int32_t));
        allocate_buffer(
            publication.device_ready_rows,
            DeviceBufferAllocationRequest{
                DeviceBufferKind::kGatherReadyRows,
                DeviceBufferElementType::kInt32,
                -1,
                -1,
                -1,
                sizeof(int32_t),
                {1}});
        router_notification_publication_stream_ = create_cuda_stream(
            config_.cuda_device_id,
            /*nonblocking=*/true,
            config_.mock_mode);
#if RDMA_PROXY_HAVE_CUDA
        if (!config_.mock_mode && config_.collect_statistics()) {
            cudaEvent_t start_event = nullptr;
            cudaEvent_t end_event = nullptr;
            check_cuda(cudaEventCreate(&start_event),
                       "cudaEventCreate QuACK computation start");
            router_computation_start_event_ = start_event;
            check_cuda(cudaEventCreate(&end_event),
                       "cudaEventCreate QuACK computation end");
            router_computation_end_event_ = end_event;
        }
#endif
        RDMA_PROXY_LOG_INFO(
            "allocated QuACK gather ready-row flag bytes=", sizeof(int32_t),
            "; table and A_idx allocation waits for all expert metadata");
    }
}

void CudaBuffers::copy_tokens_to_send_buffer(int peer_rank, const void* src_device_or_host, std::size_t bytes) {
    auto& peer = buffers_for_peer(peer_rank);
    if (bytes > peer.send.bytes) {
        throw std::runtime_error("copy exceeds send buffer size");
    }
    launch_copy_tokens(peer.send.ptr, src_device_or_host, bytes, config_.mock_mode);
}

void CudaBuffers::fill_test_pattern(int peer_rank, int source_rank, int destination_rank, uint64_t iteration) {
    auto& peer = buffers_for_peer(peer_rank);
    const auto pattern = make_test_pattern(peer.send.bytes, source_rank, destination_rank, config_.local_gpu_index, iteration);
    if (config_.mock_mode) {
        std::memcpy(peer.send.ptr, pattern.data(), pattern.size());
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaMemcpy(peer.send.ptr, pattern.data(), pattern.size(), cudaMemcpyHostToDevice), "cudaMemcpy H2D test pattern");
#else
    throw std::runtime_error("CUDA test-pattern fill requested but CUDA support was not built");
#endif
}

void CudaBuffers::fill_router_test_pattern(int source_rank, uint64_t iteration) {
    if (!config_.router_routing_enabled || !router_send_buffer_.ptr) {
        throw std::runtime_error("router send buffer is not initialized");
    }
    const auto pattern = make_test_pattern(
        router_send_buffer_.bytes, source_rank, -1, config_.local_gpu_index, iteration);
    if (config_.mock_mode) {
        std::memcpy(router_send_buffer_.ptr, pattern.data(), pattern.size());
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaMemcpy(
        router_send_buffer_.ptr, pattern.data(), pattern.size(), cudaMemcpyHostToDevice),
        "cudaMemcpy H2D router test pattern");
#else
    throw std::runtime_error("CUDA router test-pattern fill requested but CUDA support was not built");
#endif
}

bool CudaBuffers::validate_recv_pattern(
    int peer_rank,
    int source_rank,
    int destination_rank,
    uint64_t iteration,
    std::string* error) const {
    const auto& peer = buffers_for_peer(peer_rank);
    std::vector<uint8_t> actual(peer.recv.bytes);
    if (config_.mock_mode) {
        std::memcpy(actual.data(), peer.recv.ptr, actual.size());
    } else {
#if RDMA_PROXY_HAVE_CUDA
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize before validation");
        check_cuda(cudaMemcpy(actual.data(), peer.recv.ptr, actual.size(), cudaMemcpyDeviceToHost),
                   "cudaMemcpy D2H recv validation");
#else
        throw std::runtime_error("CUDA receive validation requested but CUDA support was not built");
#endif
    }

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto expected = test_pattern_byte(source_rank, destination_rank, config_.local_gpu_index, iteration, i);
        if (actual[i] != expected) {
            if (error) {
                std::ostringstream out;
                out << "peer=" << peer_rank
                    << " offset=" << i
                    << " expected=0x" << std::hex << static_cast<unsigned>(expected)
                    << " actual=0x" << static_cast<unsigned>(actual[i]);
                *error = out.str();
            }
            return false;
        }
    }
    return true;
}

bool CudaBuffers::validate_recv_pattern(
    int peer_rank,
    int source_rank,
    int destination_rank,
    uint64_t iteration,
    const std::vector<ChunkDescriptor>& chunks,
    std::string* error) const {
    const auto& peer = buffers_for_peer(peer_rank);
    std::vector<uint8_t> actual(peer.recv.bytes);
    if (config_.mock_mode) {
        std::memcpy(actual.data(), peer.recv.ptr, actual.size());
    } else {
#if RDMA_PROXY_HAVE_CUDA
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize before validation");
        check_cuda(cudaMemcpy(actual.data(), peer.recv.ptr, actual.size(), cudaMemcpyDeviceToHost),
                   "cudaMemcpy D2H recv validation");
#else
        throw std::runtime_error("CUDA receive validation requested but CUDA support was not built");
#endif
    }

    const auto token_bytes = config_.token_dimension * dtype_size(config_.dtype);
    for (const auto& chunk : chunks) {
        if (chunk.source_token_indices.empty()) {
            throw std::runtime_error("discontinuous receive validation requires chunk token indices");
        }
        for (std::size_t ordinal = 0; ordinal < chunk.source_token_indices.size(); ++ordinal) {
            const auto source_token = chunk.source_token_indices[ordinal];
            const auto dst_offset = chunk.dst_offset_bytes + ordinal * token_bytes;
            const auto src_offset = source_token * token_bytes;
            if (dst_offset + token_bytes > actual.size()) {
                throw std::runtime_error("discontinuous receive validation chunk exceeds receive buffer");
            }
            for (std::size_t byte = 0; byte < token_bytes; ++byte) {
                const auto offset = dst_offset + byte;
                const auto expected = test_pattern_byte(
                    source_rank, destination_rank, config_.local_gpu_index, iteration, src_offset + byte);
                if (actual[offset] != expected) {
                    if (error) {
                        std::ostringstream out;
                        out << "peer=" << peer_rank
                            << " offset=" << offset
                            << " source_token=" << source_token
                            << " expected=0x" << std::hex << static_cast<unsigned>(expected)
                            << " actual=0x" << static_cast<unsigned>(actual[offset]);
                        *error = out.str();
                    }
                    return false;
                }
            }
        }
    }
    return true;
}

PeerGpuBuffers& CudaBuffers::buffers_for_peer(int peer_rank) {
    auto it = std::find_if(buffers_.begin(), buffers_.end(), [&](const auto& entry) {
        return entry.peer_rank == peer_rank;
    });
    if (it == buffers_.end()) throw std::runtime_error("unknown peer rank");
    return *it;
}

const PeerGpuBuffers& CudaBuffers::buffers_for_peer(int peer_rank) const {
    auto it = std::find_if(buffers_.begin(), buffers_.end(), [&](const auto& entry) {
        return entry.peer_rank == peer_rank;
    });
    if (it == buffers_.end()) throw std::runtime_error("unknown peer rank");
    return *it;
}

const NvlinkReceiveBuffer& CudaBuffers::nvlink_receive_buffer_for_source(
    int source_node_rank,
    int source_gpu_index) const {
    auto it = std::find_if(nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(), [&](const auto& entry) {
        return entry.source_node_rank == source_node_rank &&
            entry.source_gpu_index == source_gpu_index;
    });
    if (it == nvlink_recv_buffers_.end()) {
        throw std::runtime_error("unknown NVLink source node/GPU");
    }
    return *it;
}

void CudaBuffers::stage_local_router_input(
    const std::vector<std::size_t>& source_token_indices,
    const int32_t* device_source_token_indices, void* staging_stream) {
    if (!config_.router_local_input_staging_enabled ||
        !config_.router_routing_enabled || !config_.nvlink_forwarding_enabled) {
        throw std::runtime_error("local router input staging is not enabled");
    }
    auto it = std::find_if(
        nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
        [&](const NvlinkReceiveBuffer& entry) {
            return entry.source_node_rank == config_.node_rank &&
                entry.source_gpu_index == config_.local_gpu_index;
        });
    if (it == nvlink_recv_buffers_.end() || !it->recv.ptr || !router_send_buffer_.ptr) {
        throw std::runtime_error("local router staging buffers are not initialized");
    }
    const auto row_bytes = config_.token_dimension * dtype_size(config_.dtype);
    if (source_token_indices.size() > config_.num_tokens ||
        source_token_indices.size() * row_bytes > it->recv.bytes ||
        std::any_of(
            source_token_indices.begin(), source_token_indices.end(),
            [&](std::size_t index) { return index >= config_.num_tokens; })) {
        throw std::runtime_error("local router x3 exceeds the staging buffer");
    }
    if (config_.mock_mode) {
        for (std::size_t row = 0; row < source_token_indices.size(); ++row) {
            std::memcpy(
                static_cast<uint8_t*>(it->recv.ptr) + row * row_bytes,
                static_cast<const uint8_t*>(router_send_buffer_.ptr) +
                    source_token_indices[row] * row_bytes,
                row_bytes);
        }
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    if (!device_source_token_indices) {
        throw std::runtime_error("local router device x3 is not initialized");
    }
    if (source_token_indices.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("local router x3 row count exceeds CUDA launch range");
    }
    gather_token_rows_cuda_raw(
        it->recv.ptr,
        router_send_buffer_.ptr,
        device_source_token_indices,
        static_cast<int>(source_token_indices.size()),
        row_bytes,
        staging_stream);
    // A supplied stream belongs to the iteration worker, which joins it before
    // releasing the new route. The synchronous setup caller uses stream zero.
    if (!staging_stream) check_cuda(cudaStreamSynchronize(nullptr), "wait for local router staging");
#else
    (void)device_source_token_indices;
    (void)staging_stream;
    throw std::runtime_error("local router input staging requested without CUDA support");
#endif
}

void CudaBuffers::validate_expert_metadata(const RouterExpertMetadata& metadata, bool validate_indices) const {
    if (!config_.router_routing_enabled || !config_.nvlink_forwarding_enabled) {
        throw std::runtime_error(
            "expert metadata requires combined router/NVLink mode");
    }
    if (metadata.destination_node_rank != config_.node_rank ||
        metadata.destination_gpu_index != config_.local_gpu_index) {
        throw std::runtime_error("expert metadata destination does not match this proxy");
    }
    const int expected_experts_per_gpu = config_.router_num_experts /
        (config_.num_nodes * config_.num_gpus_per_node);
    const int expected_first_expert =
        (config_.node_rank * config_.num_gpus_per_node + config_.local_gpu_index) *
        expected_experts_per_gpu;
    if (metadata.num_nodes != config_.num_nodes ||
        metadata.num_gpus_per_node != config_.num_gpus_per_node ||
        metadata.num_experts != config_.router_num_experts ||
        metadata.experts_per_gpu != expected_experts_per_gpu ||
        metadata.first_global_expert != expected_first_expert ||
        metadata.num_tokens != config_.num_tokens) {
        throw std::runtime_error("expert metadata dimensions do not match this proxy");
    }
    const auto offsets = metadata.offsets_view();
    const auto indices = metadata.indices_view();
    if (offsets.size() !=
            static_cast<std::size_t>(expected_experts_per_gpu + 1) ||
        offsets.front() != 0 || offsets.back() < 0 ||
        static_cast<std::size_t>(offsets.back()) != indices.size() ||
        !std::is_sorted(offsets.begin(), offsets.end())) {
        throw std::runtime_error("expert metadata offsets are invalid");
    }
    if (indices.size() && !indices.data())
        throw std::runtime_error("expert metadata is missing its token indices");
    if (cpu_scatter_score_codes_enabled() && metadata.score_slots_view().size() != indices.size())
        throw std::runtime_error("expert score slots must match the live indices");
    if (validate_indices) {
        for (const int32_t index : indices) {
            if (index < 0 || static_cast<std::size_t>(index) >= config_.num_tokens)
                throw std::runtime_error("expert metadata contains an invalid token index");
        }
    }
    if ((metadata.top_k != 0 && metadata.top_k != config_.router_top_k) ||
        (metadata.weighted_contributions && metadata.top_k != config_.router_top_k) ||
        metadata.weighted_contributions != config_.router_weighted_contributions_enabled ||
        metadata.weights_view().size() !=
            (metadata.weighted_contributions ? indices.size() : 0))
        throw std::runtime_error("expert metadata weighted configuration or length mismatch");
    if (validate_indices) {
        for (float weight : metadata.weights_view())
            if (!std::isfinite(weight) || weight < 0.0f)
                throw std::runtime_error("expert metadata weights must be finite and nonnegative");
        for (int expert = 0; expert < expected_experts_per_gpu; ++expert) {
            const auto begin = offsets[expert];
            const auto end = offsets[expert + 1];
            if (begin != end && !std::is_sorted(indices.begin() + begin, indices.begin() + end))
                throw std::runtime_error("expert metadata token indices are not monotonic within an expert list");
        }
    }
    if (metadata.source_node_rank < 0 ||
        metadata.source_node_rank >= config_.num_nodes ||
        metadata.source_gpu_index < 0 ||
        metadata.source_gpu_index >= config_.num_gpus_per_node) {
        throw std::runtime_error("expert metadata source is out of range");
    }
}

void CudaBuffers::assign_expert_metadata(NvlinkReceiveBuffer& buffer, RouterExpertMetadata metadata) {
    const auto experts = static_cast<std::size_t>(metadata.experts_per_gpu);
    buffer.expert_metadata = std::move(metadata);
    buffer.expert_metadata_ready = true;
    buffer.expert_token_head_state = RouterExpertTokenHeadState{};
    buffer.expert_token_head_state.expert_token_heads.assign(experts, 0);
    buffer.expert_token_head_state.expert_token_tails.assign(experts, 0);
}

void CudaBuffers::install_expert_metadata(RouterExpertMetadata metadata) {
    validate_expert_metadata(metadata, true);
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto it = std::find_if(
        nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
        [&](const auto& entry) {
            return entry.source_node_rank == metadata.source_node_rank &&
                entry.source_gpu_index == metadata.source_gpu_index;
        });
    if (it == nvlink_recv_buffers_.end()) {
        throw std::runtime_error("missing source-specific NVLink receive buffer");
    }
    if (it->expert_metadata_ready) {
        throw std::runtime_error("duplicate expert metadata for source GPU");
    }
    assign_expert_metadata(*it, std::move(metadata));

    if (config_.nvlink_forward_completion_notifications_enabled &&
        std::all_of(
            nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
            [](const NvlinkReceiveBuffer& entry) {
                return entry.expert_metadata_ready;
            })) {
        initialize_router_computation_scheduler_locked();
    }
}

void CudaBuffers::install_iteration_expert_metadata(
    std::vector<RouterExpertMetadata> tables, uint64_t iteration,
    const RdmaProxyBenchmarkDeviceIndices* device_indices, bool trace_install) {
    if (!config_.router_dynamic_routing_enabled || iteration != metadata_generations_installed_ ||
        tables.size() != nvlink_recv_buffers_.size())
        throw std::runtime_error("invalid routing generation or number of sources");

    // Validate the entire exchange before replacing any live source. The buffer
    // allocation order is global source rank, independent of message arrival.
    std::vector<bool> seen(tables.size(), false);
    const bool validate_indices = !config_.router_benchmark_metadata_enabled ||
                                  config_.router_benchmark_metadata_validation_enabled;
    for (const auto& table : tables) {
        validate_expert_metadata(table, validate_indices);
        const auto slot = static_cast<std::size_t>(table.source_node_rank) *
            config_.num_gpus_per_node + table.source_gpu_index;
        if (seen.at(slot)) throw std::runtime_error("duplicate source in routing generation");
        seen[slot] = true;
    }

    ScopedPreparedRange expert_lock_wait(trace_install, "router/route_install/expert_lock_wait", iteration);
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    expert_lock_wait.end();
    if (config_.nvlink_forward_completion_notifications_enabled) check_early_up_cancelled();
    if (iteration_publication_active_) retire_iteration_publication_locked(iteration, trace_install);
    iteration_publication_active_ = true;  // Partial installations must also retire on teardown.
    for (auto& table : tables) {
        const auto slot = static_cast<std::size_t>(table.source_node_rank) *
            config_.num_gpus_per_node + table.source_gpu_index;
        assign_expert_metadata(nvlink_recv_buffers_[slot], std::move(table));
    }
    if (config_.nvlink_forward_completion_notifications_enabled)
        initialize_router_computation_scheduler_locked(device_indices);
    ++metadata_generations_installed_;
}

void CudaBuffers::retire_iteration_publication_locked(uint64_t iteration, bool trace_install) {
    if (config_.nvlink_forward_completion_notifications_enabled) {
        early_up_iteration_.reset();
        {
            ScopedPreparedRange down_wait(trace_install && down_wave_.device,
                                          "router/route_install/down_worker_wait", iteration);
            quiesce_down_wave_worker();
        }
        if (cpu_scatter_threaded_ && cpu_scatter_worker_thread_.joinable()) {
            ScopedPreparedRange scatter_wait(trace_install, "router/route_install/scatter_worker_wait", iteration);
            quiesce_cpu_scatter_worker();
        }
        if (cpu_scatter_threaded_ || down_wave_.device)
            select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        // Retire descriptor and scatter DMA before replacing the old route.
        synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
    }
    clear_iteration_cpu_scatter();
    iteration_publication_active_ = false;
}

void CudaBuffers::retire_borrowed_expert_metadata() {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (iteration_publication_active_)
        retire_iteration_publication_locked(router_computation_scheduler_state_.iteration, false);
    // A failed installation can leave index copies or the tail-clear kernel in
    // flight. Fence those writes before the exchange can recycle its slots.
    finish_borrowed_index_writes();
    for (auto& buffer : nvlink_recv_buffers_) {
        if (buffer.expert_metadata.has_borrowed_expert_lists()) {
            buffer.expert_metadata_ready = false;
            buffer.expert_metadata = RouterExpertMetadata{};
        }
    }
}

void CudaBuffers::finish_borrowed_index_writes() {
    if (!borrowed_index_writes_pending_) return;
#if RDMA_PROXY_HAVE_CUDA
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    check_cuda(cudaStreamSynchronize(cudaStreamLegacy), "complete borrowed routing index copies and padding");
    borrowed_index_writes_pending_ = false;
#endif
}

void CudaBuffers::clear_iteration_cpu_scatter() {
    cpu_scatter_threaded_ = false;
    cpu_scatter_device_ = 0;
    cpu_route_weights_device_ = 0;
    cpu_scatter_active_bytes_ = 0;
    cpu_scatter_weight_offset_ = 0;
    cpu_scatter_score_code_offset_ = 0;
    cpu_scatter_routes_ = 0;
    cpu_scatter_staged_rows_ = 0;
    cpu_scatter_submitted_ = false;
    cpu_scatter_lookup_.clear();
    free_pinned_buffer(cpu_scatter_staging_);
    free_pinned_buffer(cpu_route_weights_staging_);
    if (!cpu_scatter_reserved_columns_) free_pinned_buffer(cpu_scatter_host_slab_);
}

RouterExpertTokenHeadState CudaBuffers::expert_token_head_state_for_source(
    int source_node_rank,
    int source_gpu_index) const {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const auto it = std::find_if(
        nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
        [&](const auto& entry) {
            return entry.source_node_rank == source_node_rank &&
                entry.source_gpu_index == source_gpu_index;
        });
    if (it == nvlink_recv_buffers_.end()) {
        throw std::runtime_error("unknown NVLink source node/GPU");
    }
    if (!it->expert_metadata_ready) {
        throw std::runtime_error("router expert metadata is not ready for source GPU");
    }
    return it->expert_token_head_state;
}

RouterComputationSchedulerState
CudaBuffers::router_computation_scheduler_state() const {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    return router_computation_scheduler_state_;
}

bool CudaBuffers::is_router_computation_input(
    const NvlinkReceiveBuffer& buffer) const {
    if (!config_.router_computation_forwarded_inputs_only) return true;
    return buffer.source_node_rank >= 0 &&
        (buffer.source_node_rank != config_.node_rank ||
         config_.router_local_input_staging_enabled) &&
        buffer.source_gpu_index >= 0;
}

void CudaBuffers::reserve_benchmark_compute() {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (!config_.router_dynamic_routing_enabled || metadata_generations_installed_)
        throw std::runtime_error("reserve benchmark compute storage before the first route");
    initialize_router_computation_scheduler_locked(nullptr, true);
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) ensure_ready_event(early_up_reset_event_, "create early up reset event");
#endif
}

void CudaBuffers::initialize_router_computation_scheduler_locked(const RdmaProxyBenchmarkDeviceIndices* device_indices,
                                                               bool reserve_only) {
    if (router_computation_scheduler_state_.initialized && !config_.router_dynamic_routing_enabled) {
        throw std::runtime_error("router computation scheduler is already initialized");
    }
    if (config_.expert_gemm_m_tile == 0 || config_.expert_gemm_n_tile == 0 ||
        config_.expert_gemm_dimension == 0 || config_.expert_gemm_cluster_m == 0 ||
        config_.expert_gemm_max_swizzle_size == 0) {
        throw std::runtime_error("invalid expert GEMM tile configuration");
    }
    const auto m_cluster_tokens = expert_gemm_cluster_rows(config_);
    const auto clusters_n = config_.expert_gemm_dimension / config_.expert_gemm_n_tile +
        (config_.expert_gemm_dimension % config_.expert_gemm_n_tile != 0 ? 1 : 0);
    if (clusters_n >
        static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("QuACK gather-table cid_n_base exceeds int32 range");
    }
    const auto group_size =
        std::min(config_.expert_gemm_max_swizzle_size, clusters_n);
    if (group_size == 0 || clusters_n % group_size != 0) {
        throw std::runtime_error(
            "expert GEMM N clusters are not divisible by the QuACK swizzle group size");
    }
    const auto n_groups_per_m_cluster = clusters_n / group_size;

    const auto experts_per_gpu = static_cast<std::size_t>(
        config_.router_num_experts /
        (config_.num_nodes * config_.num_gpus_per_node));
    auto& state = router_computation_scheduler_state_;
    state = RouterComputationSchedulerState{};
    state.expert_total_tokens.assign(experts_per_gpu, 0);
    state.expert_num_ready_tokens.assign(experts_per_gpu, 0);
    state.expert_num_notified_batches.assign(experts_per_gpu, 0);
    state.expert_total_batches.assign(experts_per_gpu, 0);

    router_computation_buffer_indices_.clear();
    for (std::size_t index = 0; index < nvlink_recv_buffers_.size(); ++index) {
        if (is_router_computation_input(nvlink_recv_buffers_[index])) {
            router_computation_buffer_indices_.push_back(index);
        }
    }
    if (router_computation_buffer_indices_.empty()) {
        throw std::runtime_error("QuACK gather scheduler has no active input buffers");
    }

    std::size_t a_idx_capacity = 0;
    for (const auto buffer_index : router_computation_buffer_indices_) {
        const auto& buffer = nvlink_recv_buffers_[buffer_index];
        if (reserve_only) continue;
        if (!buffer.expert_metadata_ready) {
            throw std::runtime_error(
                "cannot initialize router computation scheduler before metadata exchange completes");
        }
        const auto offsets = buffer.expert_metadata.offsets_view();
        for (std::size_t expert = 0; expert < experts_per_gpu; ++expert) {
            const auto count = static_cast<std::size_t>(
                offsets[expert + 1] - offsets[expert]);
            auto& total = state.expert_total_tokens[expert];
            if (count > std::numeric_limits<std::size_t>::max() - total) {
                throw std::runtime_error("local expert token total overflows size_t");
            }
            total += count;
        }
        a_idx_capacity = std::max(
            a_idx_capacity, buffer.expert_metadata.indices_view().size());
    }

    // QuACK requires every A_idx_j tensor to have the same shape. Keep each
    // meaningful expert-major index list in the prefix and zero-pad the rest.
    // A one-element allocation also gives empty-input configurations a stable
    // pointer/shape, although no gather-table row references that padding.
    a_idx_capacity = std::max<std::size_t>(a_idx_capacity, 1);
    if (a_idx_capacity > std::numeric_limits<std::size_t>::max() / sizeof(int32_t)) {
        throw std::runtime_error("QuACK A_idx allocation size overflows size_t");
    }
    const auto receive_buffer_count = router_computation_buffer_indices_.size();
    const auto storage_indices = config_.router_dynamic_routing_enabled
        ? dynamic_indices_per_source(config_, experts_per_gpu)
        : a_idx_capacity;
    if (storage_indices < a_idx_capacity ||
        storage_indices > std::numeric_limits<std::size_t>::max() / receive_buffer_count ||
        (config_.router_pooled_up_gemm_enabled &&
         storage_indices > std::numeric_limits<int32_t>::max() / receive_buffer_count))
        throw std::runtime_error("routing index capacity exceeds the supported range");
    BenchmarkIndexPadding padding{};
    const uintptr_t* device_weights = nullptr;
    uint32_t max_padding = 0;
    if (device_indices) {
        if (receive_buffer_count != device_indices->num_sources || receive_buffer_count > BenchmarkIndexPadding::sources ||
            a_idx_capacity > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("benchmark device indices require one list per source with a uint32 extent");
        padding.common_count = static_cast<uint32_t>(a_idx_capacity);
        if (config_.router_weighted_contributions_enabled &&
            device_indices->struct_size >= sizeof(RdmaProxyBenchmarkDeviceWeights))
            device_weights = reinterpret_cast<const RdmaProxyBenchmarkDeviceWeights*>(device_indices)->weights;
    }
    for (const auto buffer_index : router_computation_buffer_indices_) {
        auto& buffer = nvlink_recv_buffers_[buffer_index];
        const auto indices = buffer.expert_metadata.indices_view();
        buffer.expert_token_index_count = indices.size();
        // Padding is visible to callers, so clear the logical prefix up to the
        // common length even when this source shrank since the prior generation.
        const auto upload = [&](GpuBuffer& device, const auto& values, DeviceBufferKind kind,
                                DeviceBufferElementType type) {
            using Value = typename std::decay_t<decltype(values)>::value_type;
            if (!device.ptr)
                allocate_buffer(device, DeviceBufferAllocationRequest{
                    kind, type, -1, buffer.source_node_rank, buffer.source_gpu_index,
                    storage_indices * sizeof(Value), {storage_indices}});
            // The exchange owns direct slots. Reservation only binds their addresses.
            if (reserve_only) return;
            const bool index = kind == DeviceBufferKind::kRouterAIdx;
            const auto* slots = index && device_indices ? device_indices->indices : device_weights;
            if (slots) {
                const auto source = buffer.source_node_rank * config_.num_gpus_per_node + buffer.source_gpu_index;
                if (!device.is_externally_owned || reinterpret_cast<uintptr_t>(device.ptr) != slots[source] ||
                    device.bytes < storage_indices * sizeof(Value))
                    throw std::runtime_error(index ? "benchmark device index slot disagrees with this source's A_idx allocation"
                                                   : "benchmark device weight slot disagrees with this source's weight allocation");
                if (index) {
                    padding.indices[source] = static_cast<int32_t*>(device.ptr);
                    padding.counts[source] = static_cast<uint32_t>(values.size());
                    max_padding = std::max(max_padding, padding.common_count - padding.counts[source]);
                } else {
                    padding.weights[source] = static_cast<float*>(device.ptr);
                }
                return;
            }
            if (buffer.expert_metadata.has_borrowed_expert_lists()) {
                // The benchmark exposes only its valid prefix. Never read its
                // unused host capacity, even when another source is longer.
                const auto live_bytes = values.size() * sizeof(Value);
                const auto tail_bytes = (a_idx_capacity - values.size()) * sizeof(Value);
                auto* tail = static_cast<unsigned char*>(device.ptr) + live_bytes;
                if (config_.mock_mode) {
                    if (live_bytes) std::memcpy(device.ptr, values.data(), live_bytes);
                    if (tail_bytes) std::memset(tail, 0, tail_bytes);
                } else {
#if RDMA_PROXY_HAVE_CUDA
                    // Use the explicit device default stream so even shutdown
                    // from a different host thread can fence a partial upload.
                    borrowed_index_writes_pending_ = true;
                    if (live_bytes)
                        check_cuda(cudaMemcpyAsync(device.ptr, values.data(), live_bytes,
                                                   cudaMemcpyHostToDevice, cudaStreamLegacy),
                                   "upload borrowed QuACK routing list");
                    if (tail_bytes)
                        check_cuda(cudaMemsetAsync(tail, 0, tail_bytes, cudaStreamLegacy),
                                   "clear QuACK routing list padding");
#endif
                }
                return;
            }
            std::vector<Value> padded(a_idx_capacity);
            if (values.size()) std::copy(values.begin(), values.end(), padded.begin());
            if (config_.mock_mode) {
                std::memcpy(device.ptr, padded.data(), padded.size() * sizeof(Value));
            } else {
#if RDMA_PROXY_HAVE_CUDA
                check_cuda(cudaMemcpy(device.ptr, padded.data(), padded.size() * sizeof(Value),
                                      cudaMemcpyHostToDevice), "upload QuACK routing list");
#endif
            }
        };
        upload(buffer.expert_token_indices_device, indices,
               DeviceBufferKind::kRouterAIdx, DeviceBufferElementType::kInt32);
        if (config_.router_weighted_contributions_enabled)
            upload(buffer.expert_route_weights_device, buffer.expert_metadata.weights_view(),
                   DeviceBufferKind::kRouterRouteWeights, DeviceBufferElementType::kFP32);
    }
    // Verify all aliases before touching any slot. The NIC/IPC producer has
    // already written the live prefix; only stale logical padding is writable.
    if (max_padding && config_.mock_mode) {
        for (uint32_t source = 0; source < receive_buffer_count; ++source) {
            std::fill(padding.indices[source] + padding.counts[source],
                      padding.indices[source] + padding.common_count, 0);
            if (padding.weights[source])
                std::fill(padding.weights[source] + padding.counts[source],
                          padding.weights[source] + padding.common_count, 0.0f);
        }
    }
#if RDMA_PROXY_HAVE_CUDA
    if (max_padding && !config_.mock_mode) {
        borrowed_index_writes_pending_ = true;
        clear_benchmark_index_padding(padding, max_padding);
    }
    if (borrowed_index_writes_pending_)
        finish_borrowed_index_writes();
    else if (!reserve_only && !device_indices && config_.router_dynamic_routing_enabled && !config_.mock_mode)
        check_cuda(cudaStreamSynchronize(nullptr), "complete routing index uploads before compute");
#endif
    std::size_t total_batches = 0;
    for (std::size_t expert = 0; expert < experts_per_gpu; ++expert) {
        const auto tokens = state.expert_total_tokens[expert];
        const auto batches = tokens / m_cluster_tokens +
            (tokens % m_cluster_tokens != 0 ? 1 : 0);
        state.expert_total_batches[expert] = batches;
        if (batches > std::numeric_limits<std::size_t>::max() - total_batches) {
            throw std::runtime_error("router computation batch count overflows size_t");
        }
        total_batches += batches;
    }

    auto& publication = router_notification_publication_buffers_;
    if (receive_buffer_count >
        (std::numeric_limits<std::size_t>::max() - 2) / 2) {
        throw std::runtime_error("QuACK gather-table width overflows size_t");
    }
    publication.table_width = 2 + 2 * receive_buffer_count;
    if (publication.table_width >
        std::numeric_limits<std::size_t>::max() / sizeof(int32_t)) {
        throw std::runtime_error("QuACK gather-table row size overflows size_t");
    }
    publication.table_row_bytes = publication.table_width * sizeof(int32_t);
    if (total_batches != 0 &&
        n_groups_per_m_cluster >
            std::numeric_limits<std::size_t>::max() / total_batches) {
        throw std::runtime_error("QuACK gather-table row count overflows size_t");
    }
    publication.table_rows = total_batches * n_groups_per_m_cluster;
    // Flush-only mode is explicitly defined to publish the first row even if
    // this GPU happens to receive no expert tokens.
    if (publication.table_rows == 0 &&
        config_.nvlink_forward_notification_flush_only_enabled) {
        publication.table_rows = 1;
    }
    publication.num_input_buffers = receive_buffer_count;
    publication.a_idx_capacity = reserve_only ? 0 : a_idx_capacity;
    publication.n_groups_per_m_cluster = n_groups_per_m_cluster;
    publication.group_size = static_cast<int32_t>(group_size);
    // Each expert can receive at most one assignment per source token. Bound
    // the sum of rounded-up M-clusters, including one partial batch per expert.
    std::size_t storage_rows = publication.table_rows;
    if (config_.router_dynamic_routing_enabled) {
        const auto max_assignments = storage_indices * receive_buffer_count;
        const auto max_batches = max_assignments / m_cluster_tokens + experts_per_gpu;
        if (max_batches > std::numeric_limits<int32_t>::max() / n_groups_per_m_cluster)
            throw std::runtime_error("dynamic gather capacity exceeds int32 range");
        storage_rows = max_batches * n_groups_per_m_cluster;
    }
    if (storage_rows < publication.table_rows || storage_rows > std::numeric_limits<int32_t>::max() ||
        (storage_rows && publication.table_row_bytes > std::numeric_limits<std::size_t>::max() / storage_rows))
        throw std::runtime_error("QuACK gather-table allocation size exceeds the supported range");
    const auto table_bytes = storage_rows * publication.table_row_bytes;
    if (table_bytes && !publication.device_table.ptr) {
        allocate_pinned_buffer(publication.host_table, table_bytes);
        allocate_buffer(
            publication.device_table,
            DeviceBufferAllocationRequest{
                DeviceBufferKind::kGatherTable,
                DeviceBufferElementType::kInt32,
                -1,
                -1,
                -1,
                table_bytes,
                {storage_rows, publication.table_width}});
    }
    if (config_.router_pooled_up_gemm_enabled && !publication.device_pooled_a_idx.ptr) {
        // At most one index span and two table spans per M batch across all flushes.
        pooled_publication_copies_.reserve(3 * (storage_rows / n_groups_per_m_cluster));
        // QuACK's fused entry point derives output capacity from A_idx.numel().
        // Keep the same padded capacity as the multi-buffer launch while only
        // staging and transferring the meaningful ranges.
        const auto capacity = storage_indices * receive_buffer_count;
        allocate_buffer(publication.device_pooled_a_idx, DeviceBufferAllocationRequest{
            DeviceBufferKind::kPooledAIdx, DeviceBufferElementType::kInt32, -1, -1, -1,
            capacity * sizeof(int32_t), {capacity}});
        std::size_t routes = 0;
        for (const auto count : state.expert_total_tokens) routes += count;
        if (config_.router_dynamic_routing_enabled) routes = capacity;
        if (routes != 0) {
            allocate_pinned_buffer(publication.host_pooled_a_idx, routes * sizeof(int32_t));
            const auto bytes = storage_rows * 4 * sizeof(int32_t);
            allocate_pinned_buffer(publication.host_pooled_table, bytes);
            allocate_buffer(publication.device_pooled_table, DeviceBufferAllocationRequest{
                DeviceBufferKind::kPooledGatherTable, DeviceBufferElementType::kInt32, -1, -1, -1,
                bytes, {storage_rows, 4}});
        }
    }
    if (!router_notification_ready_values_.ptr && config_.nvlink_forward_notification_flag_update_mode ==
        NvlinkForwardNotificationFlagUpdateMode::kMemcpy) {
        const auto ready_value_count = storage_rows + 1;
        allocate_pinned_buffer(
            router_notification_ready_values_,
            ready_value_count * sizeof(int32_t));
        auto* ready_values = static_cast<int32_t*>(
            router_notification_ready_values_.ptr);
        for (std::size_t ready_rows = 0;
             ready_rows < ready_value_count;
             ++ready_rows) {
            ready_values[ready_rows] = static_cast<int32_t>(ready_rows);
        }
    }
    if (reserve_only) return;
    state.initialized = true;
    RDMA_PROXY_LOG_INFO(
        "initialized QuACK gather-table scheduler local_experts=",
        experts_per_gpu,
        " receive_buffers=", receive_buffer_count,
        " device_capacity=", config_.expert_gemm_device_capacity,
        " mma_m_tile=", config_.expert_gemm_m_tile,
        " cta_m_tile=", expert_gemm_cta_m_tile(config_),
        " cluster_rows=", m_cluster_tokens,
        " m_clusters=", total_batches,
        " n_groups_per_m_cluster=", n_groups_per_m_cluster,
        " group_size=", publication.group_size,
        " table_rows=", publication.table_rows,
        " table_width=", publication.table_width,
        " table_bytes=", table_bytes,
        " a_idx_capacity=", a_idx_capacity);
}

std::size_t CudaBuffers::dynamic_computation_route_capacity() const {
    // Receive slots exist before generation zero, even if its route has no work.
    const auto sources = static_cast<std::size_t>(std::count_if(
        nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
        [this](const auto& buffer) { return is_router_computation_input(buffer); }));
    if (!sources || !config_.router_dynamic_routing_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled ||
        config_.nvlink_forward_notification_flush_only_enabled)
        throw std::runtime_error("metadata reservation requires dynamic routed inputs");
    const auto local_experts = config_.router_num_experts / nvlink_recv_buffers_.size();
    const auto per_source = dynamic_indices_per_source(config_, local_experts);
    if (!per_source || per_source > std::numeric_limits<std::size_t>::max() / sources)
        throw std::runtime_error("dynamic computation route capacity is out of range");
    return per_source * sources;
}

void CudaBuffers::reserve_threaded_cpu_scatter_locked(std::size_t address_columns, bool score_codes) {
    if (address_columns != 1 && address_columns != 2)
        throw std::runtime_error("threaded CPU scatter requires one or two address columns");
    if (address_columns <= cpu_scatter_reserved_columns_ && (!score_codes || cpu_scatter_reserved_score_codes_))
        return;
    address_columns = std::max(address_columns, cpu_scatter_reserved_columns_);
    score_codes = score_codes || cpu_scatter_reserved_score_codes_;
    if (score_codes && (config_.router_top_k < 1 || config_.router_top_k > 16 ||
                        nvlink_recv_buffers_.size() > (1u << (16 - score_slot_bits(config_.router_top_k)))))
        throw std::runtime_error("source or slot count exceeds packed uint16 score code");
    const auto layout = scatter_slab_layout(dynamic_computation_route_capacity(), address_columns,
                                            config_.router_weighted_contributions_enabled, score_codes);
    reserve_cpu_scatter_slab_locked(layout.total_bytes);
    cpu_scatter_reserved_columns_ = address_columns;
    cpu_scatter_reserved_score_codes_ = score_codes;
}

void CudaBuffers::reserve_cpu_scatter_slab_locked(std::size_t capacity) {
    if (cpu_scatter_host_slab_.bytes >= capacity) return;
    CpuPinnedBuffer replacement;
    allocate_pinned_buffer(replacement, capacity);
    std::swap(replacement, cpu_scatter_host_slab_);
    free_pinned_buffer(replacement);
}

void CudaBuffers::reserve_threaded_cpu_scatter(std::size_t address_columns, bool score_codes) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (metadata_generations_installed_)
        throw std::runtime_error("reserve threaded CPU scatter before routing installation");
    reserve_threaded_cpu_scatter_locked(address_columns, score_codes);
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) ensure_ready_event(cpu_scatter_ready_event_, "cudaEventCreate CPU scatter ready");
#endif
    start_cpu_scatter_worker(/*warm_upload=*/true);
}

CudaBuffers::CpuScatterLookupJob CudaBuffers::make_cpu_scatter_lookup_job(
    const RdmaProxyCpuScatterConfig& c) const {
    if (c.struct_size != sizeof(c) || cpu_scatter_device_ ||
        !router_computation_scheduler_state_.initialized ||
        router_computation_scheduler_state_.iteration_initialized ||
        !config_.nvlink_forward_completion_notifications_enabled ||
        config_.nvlink_forward_notification_flush_only_enabled)
        throw std::runtime_error("CPU scatter requires an unstarted notification scheduler");
    if (c.num_sources != router_computation_buffer_indices_.size() ||
        c.capacity != config_.num_tokens || c.width != config_.token_dimension ||
        c.element_bytes != dtype_size(config_.dtype) ||
        !c.source_pairs || !c.output_bases || !c.counts ||
        !c.scatter_addresses || c.scatter_addresses % alignof(int64_t) ||
        (c.tile_n && (c.tile_n > c.width || c.width % c.tile_n)))
        throw std::runtime_error("invalid CPU scatter shape, layout, or pointers");
    const std::size_t columns = c.tile_n ? 2 : 1;
    std::size_t routes = 0;
    for (auto index : router_computation_buffer_indices_)
        routes += nvlink_recv_buffers_[index].expert_metadata.indices_view().size();
    if (c.routes != routes || !routes ||
        routes > std::numeric_limits<std::size_t>::max() / (columns * sizeof(int64_t)) ||
        c.capacity > std::numeric_limits<std::size_t>::max() / c.num_sources)
        throw std::runtime_error("invalid CPU scatter route count");

    for (std::size_t j = 0; j < c.num_sources; ++j) {
        const auto& source = nvlink_recv_buffers_[router_computation_buffer_indices_[j]];
        if (c.source_pairs[2*j] != source.source_node_rank ||
            c.source_pairs[2*j+1] != source.source_gpu_index || !c.output_bases[j])
            throw std::runtime_error("CPU scatter source order differs from gather order");
        if (c.output_bases[j] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
            c.capacity > (std::numeric_limits<int64_t>::max() - c.output_bases[j]) /
                             (c.width * c.element_bytes))
            throw std::runtime_error("CPU scatter output address overflow");
    }
    return {c.capacity, c.width, c.tile_n, c.element_bytes,
            {c.output_bases, c.output_bases + c.num_sources}, c.counts, c.output_to_input};
}

void CudaBuffers::build_cpu_scatter_lookup(const CpuScatterLookupJob& c) {
    const std::size_t columns = c.tile_n ? 2 : 1;
    std::vector<std::vector<int64_t>> lookup(c.output_bases.size());
    for (std::size_t j = 0; j < lookup.size(); ++j) {
        const auto& source = nvlink_recv_buffers_[router_computation_buffer_indices_[j]];
        const auto indices = source.expert_metadata.indices_view();
        std::vector<int64_t> compact(c.capacity, -1);
        for (auto row : indices) {
            if (row < 0 || static_cast<uint64_t>(row) >= c.capacity)
                throw std::runtime_error("CPU scatter input row out of bounds");
            compact[row] = 0;
        }
        auto* inverse = c.output_to_input ? c.output_to_input + j*c.capacity : nullptr;
        int64_t count = 0;
        for (std::size_t row = 0; row < c.capacity; ++row) {
            if (compact[row] == 0) {
                compact[row] = count;
                if (inverse) inverse[count] = static_cast<int64_t>(row);
                ++count;
            }
        }
        if (inverse) std::fill(inverse + count, inverse + c.capacity, -1);
        c.counts[j] = count;
        const auto row_bytes = (c.tile_n ? c.tile_n : c.width) * c.element_bytes;
        lookup[j].resize(indices.size() * columns);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            lookup[j][i*columns] = static_cast<int64_t>(
                c.output_bases[j] + compact[indices[i]] * row_bytes);
            if (c.tile_n) lookup[j][i*columns+1] = count * row_bytes;
        }
    }
    cpu_scatter_lookup_ = std::move(lookup);
}

void CudaBuffers::configure_cpu_scatter(const RdmaProxyCpuScatterConfig& c) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (c.struct_size != sizeof(c) || !c.output_to_input)
        throw std::runtime_error("CPU scatter requires host output-to-input storage");
    build_cpu_scatter_lookup(make_cpu_scatter_lookup_job(c));
    cpu_scatter_columns_ = c.tile_n ? 2 : 1;
    cpu_scatter_routes_ = c.routes;
    cpu_scatter_device_ = c.scatter_addresses;
}

void CudaBuffers::configure_cpu_scatter_async(const RdmaProxyCpuScatterConfig& c,
                                              uintptr_t packed_weights, std::size_t bytes, uint64_t iteration) {
    const bool trace = config_.router_benchmark_staging_release_nvtx_enabled;
    ScopedPreparedRange expert_wait(trace, "router/scatter_setup/expert_lock_wait", iteration);
    std::lock_guard<std::mutex> scheduler_lock(expert_token_heads_mutex_);
    expert_wait.end();

    ScopedPreparedRange lookup(trace, "router/scatter_setup/lookup_job", iteration);
    if (!config_.router_dynamic_routing_enabled || !metadata_generations_installed_ ||
        (packed_weights != 0) != config_.router_weighted_contributions_enabled)
        throw std::runtime_error("asynchronous CPU scatter requires an installed dynamic route and matching weights");
    auto job = make_cpu_scatter_lookup_job(c);
    cpu_scatter_columns_ = c.tile_n ? 2 : 1;
    cpu_scatter_routes_ = c.routes;
    cpu_scatter_device_ = c.scatter_addresses;
    cpu_route_weights_device_ = packed_weights;
    lookup.end();
    try {
        {
            ScopedPreparedRange slab(trace, "router/scatter_setup/slab_setup", iteration);
            configure_cpu_scatter_threaded_locked(bytes);
        }
        ScopedPreparedRange worker_wait(trace, "router/scatter_setup/worker_lock_wait", iteration);
        std::lock_guard<std::mutex> worker_lock(cpu_scatter_worker_mutex_);
        worker_wait.end();
        ScopedPreparedRange enqueue(trace, "router/scatter_setup/enqueue_and_notify", iteration);
        if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
        if (cpu_scatter_worker_stop_) throw std::runtime_error("CPU scatter worker is stopped");
        cpu_scatter_pending_lookup_.emplace(std::move(job));
        cpu_scatter_worker_cv_.notify_all();
    } catch (...) {
        clear_iteration_cpu_scatter();
        throw;
    }
}

void CudaBuffers::configure_cpu_route_weights(uintptr_t packed_weights, std::size_t routes) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (!config_.router_weighted_contributions_enabled || !cpu_scatter_device_ ||
        cpu_route_weights_device_ || cpu_scatter_active_bytes_ ||
        router_computation_scheduler_state_.iteration_initialized ||
        !packed_weights || packed_weights % alignof(float) ||
        routes != cpu_scatter_routes_ ||
        routes > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::runtime_error("invalid CPU route-weight setup; configure scatter before weights");
    cpu_route_weights_device_ = packed_weights;
}

void CudaBuffers::configure_cpu_scatter_deferred(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    configure_cpu_scatter_slab_locked(bytes, false);
}

void CudaBuffers::configure_cpu_scatter_threaded(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    configure_cpu_scatter_threaded_locked(bytes);
}

void CudaBuffers::configure_cpu_scatter_threaded_locked(std::size_t bytes) {
    const auto& publication = router_notification_publication_buffers_;
    const auto groups = publication.n_groups_per_m_cluster;
    if (!cpu_scatter_routes_ || !groups || !publication.table_rows ||
        publication.table_rows % groups ||
        publication.table_width != 2 + 2 * router_computation_buffer_indices_.size() ||
        publication.table_row_bytes != publication.table_width * sizeof(int32_t) ||
        !publication.host_table.ptr)
        throw std::runtime_error("threaded CPU scatter requires nonempty complete gather geometry");
    configure_cpu_scatter_slab_locked(bytes, true);
    try {
        start_cpu_scatter_worker(/*warm_upload=*/false);
    } catch (...) {
        cpu_scatter_active_bytes_ = 0;
        cpu_scatter_score_code_offset_ = 0;
        throw;
    }
    cpu_scatter_threaded_ = true;
}

void CudaBuffers::configure_cpu_scatter_slab_locked(std::size_t bytes, bool threaded) {
    if (!cpu_scatter_device_ || cpu_scatter_active_bytes_ ||
        router_computation_scheduler_state_.iteration_initialized ||
        cpu_scatter_device_ % 16 ||
        (config_.router_weighted_contributions_enabled && !cpu_route_weights_device_))
        throw std::runtime_error("deferred CPU scatter requires aligned configured storage before iteration zero");
    const auto layout = scatter_slab_layout(cpu_scatter_routes_, cpu_scatter_columns_,
                                            cpu_route_weights_device_ != 0, threaded && cpu_scatter_score_codes_enabled());
    if (cpu_scatter_device_ > std::numeric_limits<uintptr_t>::max() - bytes ||
        bytes != layout.total_bytes ||
        (cpu_route_weights_device_ && cpu_route_weights_device_ != cpu_scatter_device_ + layout.weight_offset))
        throw std::runtime_error("deferred CPU scatter requires exact contiguous scatter/weight slab");
    if (threaded && config_.router_dynamic_routing_enabled) {
        reserve_threaded_cpu_scatter_locked(cpu_scatter_columns_, cpu_scatter_reserved_score_codes_);
        if (bytes > cpu_scatter_host_slab_.bytes)
            throw std::runtime_error("threaded CPU scatter payload exceeds reserved capacity");
    } else {
        reserve_cpu_scatter_slab_locked(bytes);
    }
    // Packing overwrites every live address, weight and score code. Only padding can
    // still contain data from an older, differently sized generation.
    if (layout.weight_offset > layout.scatter_bytes) {
        auto* slab = static_cast<uint8_t*>(cpu_scatter_host_slab_.ptr);
        std::memset(slab + layout.scatter_bytes, 0, layout.weight_offset - layout.scatter_bytes);
    }
    if (layout.score_code_offset) {
        const auto weight_end = layout.weight_offset + cpu_scatter_routes_ * sizeof(float);
        std::memset(static_cast<uint8_t*>(cpu_scatter_host_slab_.ptr) + weight_end, 0,
                    layout.score_code_offset - weight_end);
    }
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) ensure_ready_event(cpu_scatter_ready_event_, "cudaEventCreate CPU scatter ready");
#endif
    cpu_scatter_weight_offset_ = layout.weight_offset;
    cpu_scatter_score_code_offset_ = layout.score_code_offset;
    cpu_scatter_active_bytes_ = bytes;
}

void CudaBuffers::wait_cpu_scatter_ready(
    uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    if (cpu_scatter_threaded_) {
        wait_threaded_cpu_scatter_ready(iteration, cuda_stream, timeout_ms);
        return;
    }
    std::unique_lock<std::mutex> lock(expert_token_heads_mutex_);
    const auto& scheduler = router_computation_scheduler_state_;
    const auto max_wait = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::time_point::max() - std::chrono::steady_clock::now()).count();
    if (!cpu_scatter_active_bytes_ || !cuda_stream || !timeout_ms ||
        timeout_ms > static_cast<uint64_t>(max_wait) ||
        !scheduler.iteration_initialized || scheduler.iteration != iteration)
        throw std::runtime_error("invalid deferred CPU scatter wait mode, stream, timeout, or iteration");
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        check_cuda(cudaSetDevice(config_.cuda_device_id), "cudaSetDevice CPU scatter waiter");
        unsigned flags = 0;
        check_cuda(cudaStreamGetFlags(reinterpret_cast<cudaStream_t>(cuda_stream), &flags),
                   "cudaStreamGetFlags CPU scatter waiter");
    }
#endif
    if (!cpu_scatter_ready_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
            return scheduler.iteration != iteration || cpu_scatter_submitted_;
        }))
        throw std::runtime_error("timed out waiting for deferred CPU scatter submission iteration=" +
            std::to_string(iteration) + " staged_rows=" + std::to_string(cpu_scatter_staged_rows_) +
            "/" + std::to_string(cpu_scatter_routes_) + " published_rows=" +
            std::to_string(scheduler.published_rows) + "/" +
            std::to_string(router_notification_publication_buffers_.table_rows));
    if (scheduler.iteration != iteration)
        throw std::runtime_error("CPU scatter iteration changed during wait");
    // An event wait submitted before its first record would be a CUDA no-op.
    // Keep the scheduler mutex through submission to prevent a new recording.
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode)
        check_cuda(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(cuda_stream),
            reinterpret_cast<cudaEvent_t>(cpu_scatter_ready_event_), 0),
            "cudaStreamWaitEvent CPU scatter ready");
#endif
}

void CudaBuffers::publish_deferred_cpu_scatter_locked() {
    if (cpu_scatter_threaded_) {
        commit_cpu_scatter_prefix_locked();
        return;
    }
    if (!cpu_scatter_active_bytes_ || cpu_scatter_submitted_) return;
    const auto& scheduler = router_computation_scheduler_state_;
    auto& publication = router_notification_publication_buffers_;
    if (!scheduler.iteration_initialized || scheduler.published_rows != publication.table_rows) return;
    // Called after the FINAL gather table and ready-prefix writes were enqueued.
    // Reconstruct packed rows from that immutable host table instead of doing
    // scatter work between gather submissions on the notification thread.
    const auto groups = publication.n_groups_per_m_cluster;
    if (!groups || publication.table_rows % groups ||
        publication.table_width != 2 + 2 * cpu_scatter_lookup_.size() ||
        publication.table_row_bytes != publication.table_width * sizeof(int32_t) ||
        !publication.host_table.ptr || cpu_scatter_staged_rows_ != 0)
        throw std::runtime_error("invalid completed gather table for deferred CPU scatter packing");
    publication.cpu_scatter_pack_ready_publication_count = publication.ready_rows_publication_count;
    const auto* table = static_cast<const int32_t*>(publication.host_table.ptr);
    for (std::size_t row = 0; row < publication.table_rows; row += groups) {
        const auto* descriptor = table + row * publication.table_width;
        if (descriptor[1] != 0)
            throw std::runtime_error("deferred CPU scatter expected first N group of each M batch");
        // All N groups for an M batch repeat these source/list positions. The
        // packed base is sum(start_j), independent of descriptor arrival order.
        prepare_cpu_scatter_batch(descriptor + 2);
    }
    if (cpu_scatter_staged_rows_ != cpu_scatter_routes_)
        throw std::runtime_error("completed gather table has incomplete CPU scatter staging");
    upload_cpu_scatter_slab();
    cpu_scatter_submitted_ = true;
    cpu_scatter_ready_cv_.notify_all();
}

void CudaBuffers::upload_cpu_scatter_slab() {
    if (config_.mock_mode) {
        std::memcpy(reinterpret_cast<void*>(cpu_scatter_device_), cpu_scatter_host_slab_.ptr,
                    cpu_scatter_active_bytes_);
    } else {
#if RDMA_PROXY_HAVE_CUDA
        const auto stream = reinterpret_cast<cudaStream_t>(router_notification_publication_stream_);
        check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(cpu_scatter_device_),
            cpu_scatter_host_slab_.ptr, cpu_scatter_active_bytes_,
            cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync H2D deferred CPU scatter slab");
        check_cuda(cudaEventRecord(reinterpret_cast<cudaEvent_t>(cpu_scatter_ready_event_), stream),
                   "cudaEventRecord CPU scatter ready");
#endif
    }
    auto& publication = router_notification_publication_buffers_;
    ++publication.cpu_scatter_copy_count;
    publication.cpu_scatter_copy_bytes += cpu_scatter_active_bytes_;
}

std::pair<std::size_t, std::size_t> CudaBuffers::pack_cpu_scatter_batch(const int32_t* ranges) {
    std::size_t base = 0, count = 0;
    for (std::size_t j = 0; j < cpu_scatter_lookup_.size(); ++j) {
        const auto start = ranges[2*j], end = ranges[2*j+1];
        if (start < 0 || end < start || static_cast<std::size_t>(end) >
                cpu_scatter_lookup_[j].size() / cpu_scatter_columns_)
            throw std::runtime_error("CPU scatter range out of bounds");
        base += start;
        count += end - start;
    }
    if (base > cpu_scatter_routes_ || count > cpu_scatter_routes_ - base)
        throw std::runtime_error("CPU scatter packed output out of bounds");
    void* staging = cpu_scatter_active_bytes_ ?
        cpu_scatter_host_slab_.ptr : cpu_scatter_staging_.ptr;
    auto* address_cursor = static_cast<int64_t*>(staging) + base * cpu_scatter_columns_;
    float* weight_cursor = nullptr;
    if (cpu_route_weights_device_) {
        void* weight_staging = cpu_scatter_active_bytes_ ?
            static_cast<void*>(static_cast<uint8_t*>(staging) + cpu_scatter_weight_offset_) :
            cpu_route_weights_staging_.ptr;
        weight_cursor = static_cast<float*>(weight_staging) + base;
    }
    auto* score_cursor = cpu_scatter_score_code_offset_ ?
        reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(staging) + cpu_scatter_score_code_offset_) + base : nullptr;
    for (std::size_t j = 0; j < cpu_scatter_lookup_.size(); ++j) {
        const auto first = ranges[2*j], end = ranges[2*j+1];
        if (first == end) continue;
        const auto& lookup = cpu_scatter_lookup_[j];
        address_cursor = std::copy(lookup.begin() + first * cpu_scatter_columns_,
                                   lookup.begin() + end * cpu_scatter_columns_, address_cursor);
        if (weight_cursor) {
            const auto& metadata = nvlink_recv_buffers_[router_computation_buffer_indices_[j]].expert_metadata;
            const auto weights = metadata.weights_view();
            weight_cursor = std::copy(weights.begin() + first, weights.begin() + end, weight_cursor);
            if (score_cursor) {
                // make_cpu_scatter_lookup_job checked j against source_pairs and output_bases.
                const auto slots = metadata.score_slots_view();
                for (auto i = first; i < end; ++i) {
                    if (slots[i] >= config_.router_top_k) throw std::runtime_error("invalid original top-k slot");
                    *score_cursor++ = static_cast<uint16_t>((j << score_slot_bits(config_.router_top_k)) | slots[i]);
                }
            }
        }
    }
    return {base, count};
}

void CudaBuffers::prepare_cpu_scatter_batch(const int32_t* ranges) {
    const auto [base, count] = pack_cpu_scatter_batch(ranges);
    router_notification_publication_buffers_.cpu_scatter_packed_rows += count;
    if (cpu_scatter_active_bytes_) {
        if (count > cpu_scatter_routes_ - cpu_scatter_staged_rows_)
            throw std::runtime_error("deferred CPU scatter staged row count exceeds capacity");
        cpu_scatter_staged_rows_ += count;
        return;
    }
    // Every packed row is assigned once per iteration. Staging stays immutable
    // until the publication stream is synchronized at the next iteration reset.
    const auto row_bytes = cpu_scatter_columns_ * sizeof(int64_t);
    auto* destination = static_cast<int64_t*>(cpu_scatter_staging_.ptr) + base * cpu_scatter_columns_;
    auto* weight_destination = cpu_route_weights_device_ ?
        static_cast<float*>(cpu_route_weights_staging_.ptr) + base : nullptr;
    auto* device = reinterpret_cast<uint8_t*>(cpu_scatter_device_) + base * row_bytes;
    if (config_.mock_mode) {
        std::memcpy(device, destination, count * row_bytes);
        if (weight_destination)
            std::memcpy(reinterpret_cast<float*>(cpu_route_weights_device_) + base,
                        weight_destination, count * sizeof(float));
        auto& publication = router_notification_publication_buffers_;
        publication.cpu_scatter_copy_count += weight_destination ? 2 : 1;
        publication.cpu_scatter_copy_bytes += count * (row_bytes + (weight_destination ? sizeof(float) : 0));
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaMemcpyAsync(device, destination, count * row_bytes,
        cudaMemcpyHostToDevice,
        reinterpret_cast<cudaStream_t>(router_notification_publication_stream_)),
        "cudaMemcpyAsync H2D CPU scatter batch");
    if (weight_destination)
        check_cuda(cudaMemcpyAsync(reinterpret_cast<float*>(cpu_route_weights_device_) + base,
            weight_destination, count * sizeof(float), cudaMemcpyHostToDevice,
            reinterpret_cast<cudaStream_t>(router_notification_publication_stream_)),
            "cudaMemcpyAsync H2D CPU route-weight batch");
    auto& publication = router_notification_publication_buffers_;
    publication.cpu_scatter_copy_count += weight_destination ? 2 : 1;
    publication.cpu_scatter_copy_bytes += count * (row_bytes + (weight_destination ? sizeof(float) : 0));
#endif
}

void CudaBuffers::commit_cpu_scatter_prefix_locked() {
    // The caller has already enqueued this prefix's table and ready writes.
    // The state mutex provides release/acquire visibility of immutable host rows.
    std::lock_guard<std::mutex> lock(cpu_scatter_worker_mutex_);
    if (cpu_scatter_worker_stop_)
        throw std::runtime_error("CPU scatter worker is stopped");
    const auto& scheduler = router_computation_scheduler_state_;
    const auto& publication = router_notification_publication_buffers_;
    if (!cpu_scatter_worker_epoch_valid_ || cpu_scatter_worker_cancelled_ ||
        cpu_scatter_worker_epoch_ != scheduler.iteration)
        throw std::runtime_error("CPU scatter worker publication epoch mismatch");
    const auto ready_rows = static_cast<std::size_t>(
        *static_cast<const int32_t*>(publication.host_ready_rows.ptr));
    if (ready_rows < cpu_scatter_worker_committed_rows_ || ready_rows > publication.table_rows)
        throw std::runtime_error("CPU scatter worker committed prefix is invalid");
    cpu_scatter_worker_committed_rows_ = ready_rows;
    cpu_scatter_worker_ready_publication_count_ = publication.ready_rows_publication_count;
    cpu_scatter_worker_cv_.notify_all();
}

void CudaBuffers::warm_cpu_scatter_upload() {
    ScopedPreparedRange warmup(true, "meon/setup/cpu_scatter_upload");
    CudaForwardEvent copied(config_.mock_mode);
    const auto record_and_wait = [&] {
        if (cpu_scatter_warmup_test_hook_) cpu_scatter_warmup_test_hook_();
        copied.record(router_notification_publication_stream_);
        copied.synchronize();
    };
    if (config_.mock_mode) {
        record_and_wait();
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    // Reservation holds the scheduler lock until this worker reports ready.
    // Sample its pinned slab with a bounded bulk copy on the live upload stream.
    const auto bytes = std::min<std::size_t>(cpu_scatter_host_slab_.bytes, 64 * 1024);
    const auto stream = reinterpret_cast<cudaStream_t>(router_notification_publication_stream_);
    void* scratch = nullptr;
    check_cuda(cudaMalloc(&scratch, bytes), "cudaMalloc CPU scatter warmup destination");
    std::unique_ptr<void, decltype(&cudaFree)> destination(scratch, cudaFree);
    try {
        check_cuda(cudaMemcpyAsync(destination.get(), cpu_scatter_host_slab_.ptr, bytes,
                                   cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync H2D CPU scatter warmup");
        record_and_wait();
    } catch (...) {
        // The copy may be in flight even if recording its completion failed.
        (void)cudaStreamSynchronize(stream);
        throw;
    }
#endif
}

void CudaBuffers::start_cpu_scatter_worker(bool warm_upload) {
    std::unique_lock<std::mutex> lock(cpu_scatter_worker_mutex_);
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
    if (cpu_scatter_worker_stop_) throw std::runtime_error("CPU scatter worker is stopped");
    if (cpu_scatter_worker_thread_.joinable()) return;
    cpu_scatter_worker_thread_ = std::thread(&CudaBuffers::cpu_scatter_worker_loop, this, warm_upload);
    cpu_scatter_worker_cv_.wait(lock, [&] { return cpu_scatter_worker_ready_ || cpu_scatter_worker_error_; });
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
    if (cpu_scatter_worker_stop_) throw std::runtime_error("CPU scatter worker stopped during startup");
}

void CudaBuffers::cpu_scatter_worker_loop(bool warm_upload) noexcept {
    try {
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "rdma-scatter");
#elif defined(__APPLE__)
        pthread_setname_np("rdma-scatter");
#endif
        select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        if (warm_upload) warm_cpu_scatter_upload();
        auto& publication = router_notification_publication_buffers_;
        std::unique_lock<std::mutex> lock(cpu_scatter_worker_mutex_);
        cpu_scatter_worker_ready_ = true;
        cpu_scatter_worker_cv_.notify_all();
        for (;;) {
            cpu_scatter_worker_cv_.wait(lock, [&] {
                return cpu_scatter_worker_stop_ || cpu_scatter_pending_lookup_ ||
                    (cpu_scatter_worker_epoch_valid_ && !cpu_scatter_worker_cancelled_ &&
                     !cpu_scatter_worker_submitted_ &&
                     cpu_scatter_worker_committed_rows_ - cpu_scatter_worker_consumed_rows_ >=
                         publication.n_groups_per_m_cluster);
            });
            if (cpu_scatter_worker_stop_) return;
            if (cpu_scatter_pending_lookup_) {
                auto job = std::move(*cpu_scatter_pending_lookup_);
                cpu_scatter_pending_lookup_.reset();
                cpu_scatter_worker_busy_ = true;
                lock.unlock();
                if (cpu_scatter_lookup_test_hook_) cpu_scatter_lookup_test_hook_();
                build_cpu_scatter_lookup(job);
                lock.lock();
                cpu_scatter_worker_busy_ = false;
                cpu_scatter_worker_cv_.notify_all();
                // Gather commits may have arrived while the lookup was being built.
                continue;
            }
            // Configuration validates the geometry before each threaded epoch is armed.
            const auto groups = publication.n_groups_per_m_cluster;
            const auto epoch = cpu_scatter_worker_epoch_;
            const auto row = cpu_scatter_worker_consumed_rows_;
            const auto ready_count = cpu_scatter_worker_ready_publication_count_;
            cpu_scatter_worker_busy_ = true;
            lock.unlock();
            // Neither scheduler nor worker-state locks are held during packing.
            // Reset/shutdown cannot touch host rows or the slab while busy=true.
            if (cpu_scatter_pack_test_hook_) cpu_scatter_pack_test_hook_();
            const auto* descriptor = static_cast<const int32_t*>(publication.host_table.ptr) +
                row * publication.table_width;
            if (descriptor[1] != 0)
                throw std::runtime_error("threaded CPU scatter expected first N group of each M batch");
            const auto packed = pack_cpu_scatter_batch(descriptor + 2);
            publication.cpu_scatter_packed_rows.fetch_add(packed.second, std::memory_order_relaxed);
            publication.cpu_scatter_pack_ready_publication_count.store(ready_count, std::memory_order_relaxed);
            lock.lock();
            if (cpu_scatter_worker_stop_ || cpu_scatter_worker_cancelled_ ||
                cpu_scatter_worker_epoch_ != epoch) {
                cpu_scatter_worker_busy_ = false;
                cpu_scatter_worker_cv_.notify_all();
                continue;
            }
            if (packed.second > cpu_scatter_routes_ - cpu_scatter_worker_staged_rows_)
                throw std::runtime_error("threaded CPU scatter staged row count exceeds capacity");
            cpu_scatter_worker_staged_rows_ += packed.second;
            cpu_scatter_worker_consumed_rows_ += groups;
            if (cpu_scatter_worker_consumed_rows_ == publication.table_rows &&
                cpu_scatter_worker_committed_rows_ == publication.table_rows) {
                if (cpu_scatter_worker_staged_rows_ != cpu_scatter_routes_)
                    throw std::runtime_error("completed gather table has incomplete threaded CPU scatter staging");
                // Final ready submission happened before the producer's prefix
                // commit. Retain the busy lease through copy/event submission.
                lock.unlock();
                upload_cpu_scatter_slab();
                lock.lock();
                if (!cpu_scatter_worker_stop_ && !cpu_scatter_worker_cancelled_ &&
                    cpu_scatter_worker_epoch_ == epoch) {
                    cpu_scatter_worker_submitted_ = true;
                    cpu_scatter_worker_ready_cv_.notify_all();
                }
            }
            cpu_scatter_worker_busy_ = false;
            cpu_scatter_worker_cv_.notify_all();
        }
    } catch (...) {
        // Any failing lookup, pack or CUDA submission wakes consumers. Keep
        // the up publisher running independently until its final ready write.
        std::lock_guard<std::mutex> lock(cpu_scatter_worker_mutex_);
        cpu_scatter_worker_error_ = std::current_exception();
        down_metadata_failed_.store(true, std::memory_order_release);
        cpu_scatter_worker_busy_ = false;
        cpu_scatter_worker_cv_.notify_all();
        cpu_scatter_worker_ready_cv_.notify_all();
    }
}

void CudaBuffers::wait_threaded_cpu_scatter_ready(
    uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    std::unique_lock<std::mutex> lock(cpu_scatter_worker_mutex_);
    const auto max_wait = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::time_point::max() - std::chrono::steady_clock::now()).count();
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
    if (!cuda_stream || !timeout_ms || timeout_ms > static_cast<uint64_t>(max_wait) ||
        !cpu_scatter_worker_epoch_valid_ || cpu_scatter_worker_epoch_ != iteration ||
        cpu_scatter_worker_cancelled_ || cpu_scatter_worker_stop_)
        throw std::runtime_error("invalid threaded CPU scatter wait stream, timeout, or epoch");
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        check_cuda(cudaSetDevice(config_.cuda_device_id), "cudaSetDevice CPU scatter waiter");
        unsigned flags = 0;
        check_cuda(cudaStreamGetFlags(reinterpret_cast<cudaStream_t>(cuda_stream), &flags),
                   "cudaStreamGetFlags CPU scatter waiter");
    }
#endif
    if (!cpu_scatter_worker_ready_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
            return cpu_scatter_worker_error_ || cpu_scatter_worker_stop_ ||
                cpu_scatter_worker_cancelled_ || cpu_scatter_worker_epoch_ != iteration ||
                cpu_scatter_worker_submitted_;
        }))
        throw std::runtime_error("timed out waiting for threaded CPU scatter submission iteration=" +
            std::to_string(iteration) + " staged_rows=" + std::to_string(cpu_scatter_worker_staged_rows_) +
            "/" + std::to_string(cpu_scatter_routes_) + " committed_rows=" +
            std::to_string(cpu_scatter_worker_committed_rows_) + "/" +
            std::to_string(router_notification_publication_buffers_.table_rows));
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
    if (cpu_scatter_worker_stop_ || cpu_scatter_worker_cancelled_ ||
        cpu_scatter_worker_epoch_ != iteration || !cpu_scatter_worker_submitted_)
        throw std::runtime_error("CPU scatter worker stopped or epoch changed during wait");
    // Hold state only through the short wait submission: the current event has
    // already been recorded, and reset cannot re-record it until this returns.
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode)
        check_cuda(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(cuda_stream),
            reinterpret_cast<cudaEvent_t>(cpu_scatter_ready_event_), 0),
            "cudaStreamWaitEvent threaded CPU scatter ready");
#endif
}

void CudaBuffers::quiesce_cpu_scatter_worker() {
    std::unique_lock<std::mutex> lock(cpu_scatter_worker_mutex_);
    cpu_scatter_pending_lookup_.reset();  // A route may retire before begin_iteration.
    if (cpu_scatter_worker_epoch_valid_) {
        // Invalidate the route before waiting so the worker cannot take another
        // descriptor and old readiness waiters cannot accept the next event.
        cpu_scatter_worker_epoch_valid_ = false;
        cpu_scatter_worker_cancelled_ = true;
        cpu_scatter_worker_cv_.notify_all();
        cpu_scatter_worker_ready_cv_.notify_all();
    }
    if (!cpu_scatter_worker_cv_.wait_for(lock, std::chrono::milliseconds(config_.completion_timeout_ms),
            [&] { return !cpu_scatter_worker_busy_; }))
        throw std::runtime_error("timed out quiescing CPU scatter worker");
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
    if (cpu_scatter_worker_stop_) throw std::runtime_error("CPU scatter worker is stopped");
}

void CudaBuffers::stop_cpu_scatter_worker() {
    {
        std::lock_guard<std::mutex> lock(cpu_scatter_worker_mutex_);
        // Startup installs the thread handle under this lock. A reserved worker
        // can already be running its setup upload before a route is configured.
        if (!cpu_scatter_worker_thread_.joinable() && !cpu_scatter_threaded_) return;
        cpu_scatter_worker_stop_ = true;
        cpu_scatter_worker_cancelled_ = true;
        cpu_scatter_pending_lookup_.reset();
        cpu_scatter_worker_cv_.notify_all();
        cpu_scatter_worker_ready_cv_.notify_all();
    }
    if (cpu_scatter_worker_thread_.joinable()) cpu_scatter_worker_thread_.join();
    // No producer may submit after join; retire all DMA reads before borrowed
    // device allocations may be released at Proxy::shutdown return.
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
}

void CudaBuffers::configure_down_wave_schedule(
    uintptr_t device_slab, std::size_t capacity_words, const DownWaveGeometry& geometry) {
    std::lock_guard<std::mutex> scheduler_lock(expert_token_heads_mutex_);
    auto& w = down_wave_;
    std::lock_guard<std::mutex> lock(w.mutex);
    if (w.device || w.stop || !router_notification_publication_buffers_.host_ready_rows.ptr ||
        !config_.router_dynamic_routing_enabled || config_.nvlink_forward_notification_flush_only_enabled)
        throw std::runtime_error("down wave reservation requires an initialized dynamic notification publisher");
    if (!device_slab || device_slab % alignof(int32_t) || !capacity_words ||
        capacity_words > std::numeric_limits<std::size_t>::max() / sizeof(int32_t))
        throw std::runtime_error("invalid down wave device slab address or size");
    down_wave_layout(geometry, {});  // Validate geometry before acquiring resources.
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    try {
        allocate_pinned_buffer(w.staging, capacity_words * sizeof(int32_t));
#if RDMA_PROXY_HAVE_CUDA
        if (!config_.mock_mode) {
            cudaEvent_t event = nullptr;
            check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create down wave ready event");
            w.event = event;
        }
#endif
        w.geometry = geometry;
        w.thread = std::thread(&CudaBuffers::down_wave_worker_loop, this);
        w.device = device_slab;
    } catch (...) {
#if RDMA_PROXY_HAVE_CUDA
        if (w.event) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(w.event));
#endif
        w.event = nullptr;
        free_pinned_buffer(w.staging);
        throw;
    }
}

DownWaveLayout CudaBuffers::start_down_wave_schedule(
    uint64_t iteration, const std::vector<std::size_t>& counts) {
    std::lock_guard<std::mutex> scheduler_lock(expert_token_heads_mutex_);
    const auto& scheduler = router_computation_scheduler_state_;
    auto& w = down_wave_;
    std::lock_guard<std::mutex> lock(w.mutex);
    if (w.error) std::rethrow_exception(w.error);
    if (!w.device || w.stop || w.phase != WavePhase::idle || (w.started && iteration <= w.iteration) ||
        !metadata_generations_installed_ ||
        iteration != metadata_generations_installed_ - 1 || !scheduler.initialized ||
        counts != scheduler.expert_total_tokens)
        throw std::runtime_error("invalid down wave reservation, iteration, or per-expert counts");
    const auto layout = down_wave_layout(w.geometry, counts);
    if (layout.bytes > w.staging.bytes)
        throw std::runtime_error("down wave schedule exceeds reserved slab capacity");
    w.counts = counts;
    w.layout = layout;
    w.iteration = iteration;
    w.started = true;
    w.final_gather = scheduler.iteration_initialized && scheduler.iteration == iteration &&
                     scheduler.final_ready_submitted;
    w.phase = WavePhase::build;
    w.changed.notify_all();
    return layout;
}

void CudaBuffers::configure_return_maps(
    std::size_t nodes, bool include_inter, uintptr_t device_slab, std::size_t words) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const auto intra = intra_return_map_words(nodes, config_.num_tokens, config_.num_gpus_per_node);
    const auto inter = include_inter ? inter_return_map_words(nodes, config_.num_tokens) : 0;
    if (return_maps_ || !config_.router_dynamic_routing_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled ||
        config_.nvlink_forward_notification_flush_only_enabled ||
        !device_slab || device_slab % alignof(int32_t) ||
        words > std::numeric_limits<std::size_t>::max() / sizeof(int32_t) ||
        words < intra || words - intra != inter)
        throw std::runtime_error("invalid packed return map reservation or publication mode");
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    try {
        allocate_pinned_buffer(return_map_staging_, words * sizeof(int32_t));
        return_maps_ = std::make_unique<ReturnMapWorker>(nodes, config_.num_tokens, config_.num_gpus_per_node,
            config_.local_gpu_index, include_inter, static_cast<int32_t*>(return_map_staging_.ptr),
            device_slab, words, config_.cuda_device_id, config_.mock_mode, router_notification_publication_stream_,
            down_metadata_failed_);
    } catch (...) {
        free_pinned_buffer(return_map_staging_);
        throw;
    }
}

void CudaBuffers::start_return_maps(uint64_t iteration, ReturnMapRoute route) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (!return_maps_ || !metadata_generations_installed_ || iteration != metadata_generations_installed_ - 1)
        throw std::runtime_error("return map start requires a reserved slab and the installed iteration");
    const auto& s = router_computation_scheduler_state_;
    return_maps_->start(iteration, std::move(route), s.iteration_initialized && s.iteration == iteration &&
                        s.final_ready_submitted);
}

void CudaBuffers::wait_return_maps(uint64_t iteration, uintptr_t consumer_stream, uint64_t timeout_ms) {
    if (!return_maps_) throw std::runtime_error("return map upload was not configured");
    return_maps_->wait(iteration, consumer_stream, timeout_ms);
}

void CudaBuffers::retire_return_maps() {
    if (return_maps_) return_maps_->retire();
}

void CudaBuffers::check_down_metadata_error() const {
    if (!down_metadata_failed_.load(std::memory_order_acquire)) return;
    if (return_maps_) return_maps_->rethrow_error();
    std::lock_guard<std::mutex> lock(cpu_scatter_worker_mutex_);
    if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
}

void CudaBuffers::stop_return_map_worker() {
    if (return_maps_) return_maps_->stop();
}

void CudaBuffers::commit_final_gather_locked() {
    if (config_.nvlink_forward_notification_flush_only_enabled) return;
    auto& scheduler = router_computation_scheduler_state_;
    if (!scheduler.iteration_initialized || scheduler.final_ready_submitted) return;
    // Called only after the final descriptor and ready write have been submitted
    // on the publication stream. A late schedule submission sees the same latch.
    scheduler.final_ready_submitted = true;
    if (return_maps_) return_maps_->final_gather(scheduler.iteration);
    auto& w = down_wave_;
    if (!w.device) return;
    std::lock_guard<std::mutex> lock(w.mutex);
    if (w.phase != WavePhase::idle && w.iteration == scheduler.iteration) {
        w.final_gather = true;
        w.changed.notify_all();
    }
}

void CudaBuffers::down_wave_worker_loop() noexcept {
    auto& w = down_wave_;
    try {
#if defined(__linux__)
        pthread_setname_np(pthread_self(), "rdma-down-wave");
#elif defined(__APPLE__)
        pthread_setname_np("rdma-down-wave");
#endif
        select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
        std::unique_lock<std::mutex> lock(w.mutex);
        for (;;) {
            w.changed.wait(lock, [&] {
                return w.stop || w.phase == WavePhase::build ||
                       (w.phase == WavePhase::packed && w.final_gather);
            });
            if (w.stop) return;
            const bool build = w.phase == WavePhase::build;
            w.busy = true;
            lock.unlock();
            if (build) {
                build_down_wave_schedule(w.geometry, w.counts, static_cast<int32_t*>(w.staging.ptr),
                                         w.staging.bytes);
            } else if (config_.mock_mode) {
                if (w.layout.bytes)
                    std::memcpy(reinterpret_cast<void*>(w.device), w.staging.ptr, w.layout.bytes);
            } else {
#if RDMA_PROXY_HAVE_CUDA
                auto stream = reinterpret_cast<cudaStream_t>(router_notification_publication_stream_);
                if (w.layout.bytes)
                    check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(w.device), w.staging.ptr,
                        w.layout.bytes, cudaMemcpyHostToDevice, stream), "upload packed down wave schedule");
                check_cuda(cudaEventRecord(reinterpret_cast<cudaEvent_t>(w.event), stream),
                           "record down wave ready event");
#endif
            }
            lock.lock();
            if (!build && w.layout.bytes) {
                ++router_notification_publication_buffers_.down_wave_copy_count;
                router_notification_publication_buffers_.down_wave_copy_bytes += w.layout.bytes;
            }
            // Retirement can invalidate the epoch while packing or submitting.
            // Its caller drains this section and fences DMA before slab reuse.
            if (w.phase != WavePhase::idle)
                w.phase = build ? WavePhase::packed : WavePhase::submitted;
            w.busy = false;
            w.changed.notify_all();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(w.mutex);
        w.error = std::current_exception();
        w.busy = false;
        w.changed.notify_all();
    }
}

void CudaBuffers::wait_down_wave_schedule(uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms) {
    auto& w = down_wave_;
    std::unique_lock<std::mutex> lock(w.mutex);
    const auto current = [&] { return !w.stop && w.phase != WavePhase::idle && w.iteration == iteration; };
    if (w.error) std::rethrow_exception(w.error);
    const auto max_wait = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::time_point::max() - std::chrono::steady_clock::now()).count();
    if (!current() || !cuda_stream || !timeout_ms || timeout_ms > static_cast<uint64_t>(max_wait))
        throw std::runtime_error("invalid down wave wait stream, timeout, or iteration");
    if (!w.changed.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
            return w.error || !current() || w.phase == WavePhase::submitted;
        }))
        throw std::runtime_error("timed out waiting for down wave submission iteration=" + std::to_string(iteration));
    if (w.error) std::rethrow_exception(w.error);
    if (!current()) throw std::runtime_error("down wave iteration retired during wait");
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        select_cuda_device_for_thread(config_.cuda_device_id, false);
        // Recording has returned for this epoch. Keep the mutex through enqueue
        // so retirement cannot re-record this event for another iteration.
        check_cuda(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(cuda_stream),
            reinterpret_cast<cudaEvent_t>(w.event), 0), "wait for down wave schedule");
    }
#endif
}

void CudaBuffers::quiesce_down_wave_worker() {
    auto& w = down_wave_;
    if (!w.device) return;
    std::unique_lock<std::mutex> lock(w.mutex);
    w.phase = WavePhase::idle;
    w.changed.notify_all();
    w.changed.wait(lock, [&] { return !w.busy; });
    if (w.error && !w.stop) std::rethrow_exception(w.error);
}

void CudaBuffers::stop_down_wave_worker() {
    auto& w = down_wave_;
    if (!w.device) return;
    {
        std::lock_guard<std::mutex> lock(w.mutex);
        w.stop = true;
        w.phase = WavePhase::idle;
        w.changed.notify_all();
    }
    if (w.thread.joinable()) w.thread.join();
    select_cuda_device_for_thread(config_.cuda_device_id, config_.mock_mode);
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
}

void CudaBuffers::reset_router_computation_iteration_locked(uint64_t iteration) {
    auto& scheduler = router_computation_scheduler_state_;
    if (!scheduler.initialized) {
        throw std::runtime_error("router computation scheduler is not initialized");
    }
    check_early_up_cancelled();
    if (cpu_scatter_device_ && config_.router_weighted_contributions_enabled &&
        !cpu_route_weights_device_)
        throw std::runtime_error("weighted CPU scatter requires packed route-weight storage");
    // The caller has now selected a publication policy. Only per-batch
    // publication needs separate pinned source buffers.
    if (cpu_scatter_device_ && !cpu_scatter_active_bytes_) {
        if (!cpu_scatter_staging_.ptr)
            allocate_pinned_buffer(cpu_scatter_staging_,
                                   cpu_scatter_routes_ * cpu_scatter_columns_ * sizeof(int64_t));
        if (cpu_route_weights_device_ && !cpu_route_weights_staging_.ptr)
            allocate_pinned_buffer(cpu_route_weights_staging_, cpu_scatter_routes_ * sizeof(float));
    }
    const bool reset_existing_iteration = scheduler.iteration_initialized;
    if (reset_existing_iteration) {
        // Dynamic route installation already retired the old worker. On first
        // begin for a new route, let its CPU lookup overlap the gather reset.
        if (cpu_scatter_threaded_) quiesce_cpu_scatter_worker();
        // A new arrival order can reuse every descriptor and packed index
        // slot differently. Retire all H2D reads before reusing pinned storage.
        synchronize_cuda_stream(
            router_notification_publication_stream_, config_.mock_mode);
    }
    for (auto& buffer : nvlink_recv_buffers_) {
        auto& progress = buffer.expert_token_head_state;
        progress.iteration_initialized = false;
        progress.iteration = iteration;
        progress.received_token_frontier = 0;
        std::fill(progress.expert_token_heads.begin(),
                  progress.expert_token_heads.end(), std::size_t{0});
        std::fill(progress.expert_token_tails.begin(),
                  progress.expert_token_tails.end(), std::size_t{0});
    }
    std::fill(scheduler.expert_num_ready_tokens.begin(),
              scheduler.expert_num_ready_tokens.end(), std::size_t{0});
    std::fill(scheduler.expert_num_notified_batches.begin(),
              scheduler.expert_num_notified_batches.end(), std::size_t{0});
    scheduler.iteration_initialized = true;
    scheduler.iteration = iteration;
    scheduler.final_ready_submitted = false;
    scheduler.published_batches = 0;
    scheduler.published_rows = 0;
    remote_prefix_trace_ = config_.router_benchmark_metadata_enabled && config_.nvlink_forward_prepared_nvtx_enabled ?
        RemotePrefixTrace::WaitingForRows : RemotePrefixTrace::Off;
    scheduler.scheduling_passes = 0;
    cpu_scatter_staged_rows_ = 0;
    cpu_scatter_submitted_ = false;
    cpu_scatter_ready_cv_.notify_all();

    if (config_.collect_statistics()) {
        std::lock_guard<std::mutex> timing_lock(
            router_computation_timing_mutex_);
        router_computation_timing_initialized_ = true;
        router_computation_timing_iteration_ = iteration;
        router_computation_start_recorded_ = false;
        router_computation_end_recorded_ = false;
    }

    auto& publication = router_notification_publication_buffers_;
    pooled_publication_copies_.clear();
    // The scheduler overwrites every descriptor field before publishing its row.
    // Flush-only bypasses the scheduler and copies row zero on each notification.
    if (config_.nvlink_forward_notification_flush_only_enabled) {
        std::memset(publication.host_table.ptr, 0, publication.table_row_bytes);
    }
    *static_cast<int32_t*>(publication.host_ready_rows.ptr) = 0;
    if (cpu_scatter_threaded_) {
        std::lock_guard<std::mutex> lock(cpu_scatter_worker_mutex_);
        cpu_scatter_worker_epoch_ = iteration;
        cpu_scatter_worker_committed_rows_ = 0;
        cpu_scatter_worker_consumed_rows_ = 0;
        cpu_scatter_worker_staged_rows_ = 0;
        cpu_scatter_worker_submitted_ = false;
        cpu_scatter_worker_cancelled_ = false;
        cpu_scatter_worker_epoch_valid_ = true;
        cpu_scatter_worker_cv_.notify_all();
        cpu_scatter_worker_ready_cv_.notify_all();
    }
    // Publish zero before any row for this iteration. A QuACK persistent
    // scheduler must never observe the previous iteration's ready prefix.
    // An empty destination publishes no descriptors. Its compute timing must
    // still have a start event, and the proxy must continue servicing peers.
    if (config_.router_dynamic_routing_enabled && publication.table_rows == 0)
        record_router_computation_start();
    if (early_up_iteration_ != iteration)
        flush_router_notification_publication_range(0, 0);
}

bool CudaBuffers::prepare_early_up(uint64_t iteration, uintptr_t compute_stream) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& publication = router_notification_publication_buffers_;
    if (early_up_iteration_ || !compute_stream || router_computation_scheduler_state_.iteration_initialized ||
        iteration + 1 != metadata_generations_installed_)
        throw std::runtime_error("invalid or repeated early up reset");
    if (!publication.table_rows) return false;
    // Installation joined the previous publication stream. Current descriptors
    // can follow this reset once the gather scheduler starts for this route.
    *static_cast<int32_t*>(publication.host_ready_rows.ptr) = 0;
    write_gather_ready_rows(0);
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        ensure_ready_event(early_up_reset_event_, "create early up reset event");
        const auto event = reinterpret_cast<cudaEvent_t>(early_up_reset_event_);
        check_cuda(cudaEventRecord(event, reinterpret_cast<cudaStream_t>(router_notification_publication_stream_)),
                   "record early up reset");
        check_cuda(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(compute_stream), event, 0),
                   "order up launch after gather reset");
    }
#endif
    early_up_iteration_ = iteration;
    early_up_visible_rows_ = 0;
    ++publication.ready_rows_publication_count;
    return true;
}

void CudaBuffers::check_early_up_cancelled() const {
    if (early_up_cancelled_.load(std::memory_order_relaxed))
        throw std::runtime_error("early up launch cancelled");
}

void CudaBuffers::cancel_early_up(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (early_up_iteration_ != iteration) throw std::runtime_error("no matching early up launch to cancel");
    early_up_cancelled_ = true;  // Exclude further descriptor submissions, including a delayed local notification.
    auto& p = router_notification_publication_buffers_;
    if (cpu_scatter_threaded_) {
        std::lock_guard<std::mutex> worker_lock(cpu_scatter_worker_mutex_);
        cpu_scatter_worker_cancelled_ = true;
        cpu_scatter_worker_ready_cv_.notify_all();
    }
    if (early_up_visible_rows_ == p.table_rows) return;
    // A failed submission may have copied descriptors before failing to
    // publish their prefix. Drain that DMA before touching its pinned source.
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
    // Both descriptor formats encode expert zero and an empty M range with
    // all zeros. No cancelled row reads indices or writes output. The pooled
    // kernel polls the same prefix, so complete both uploads before releasing it.
    const auto clear_suffix = [&](CpuPinnedBuffer& host, GpuBuffer& device, std::size_t row_bytes) {
        const auto offset = early_up_visible_rows_ * row_bytes;
        const auto bytes = (p.table_rows - early_up_visible_rows_) * row_bytes;
        std::memset(static_cast<uint8_t*>(host.ptr) + offset, 0, bytes);
        upload_publication_range(host, device, offset, bytes);
    };
    clear_suffix(p.host_table, p.device_table, p.table_row_bytes);
    if (config_.router_pooled_up_gemm_enabled)
        clear_suffix(p.host_pooled_table, p.device_pooled_table, 4 * sizeof(int32_t));
    write_gather_ready_rows(static_cast<int32_t>(p.table_rows));
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
    early_up_visible_rows_ = p.table_rows;
}

void CudaBuffers::begin_router_notification_iteration(uint64_t iteration, bool require_early_up) {
    if (!config_.router_routing_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled) {
        return;
    }
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& scheduler = router_computation_scheduler_state_;
    if (!scheduler.initialized) {
        throw std::runtime_error("router computation scheduler is not initialized");
    }
    if (require_early_up && early_up_iteration_ != iteration)
        throw std::runtime_error("local publication requires an armed early up launch");
    if (scheduler.iteration_initialized && iteration < scheduler.iteration) {
        throw std::runtime_error("cannot begin a stale router notification iteration");
    }
    if (!scheduler.iteration_initialized || iteration > scheduler.iteration) {
        reset_router_computation_iteration_locked(iteration);
    }
}

void CudaBuffers::synchronize_router_notification_publication() {
    if (!config_.router_routing_enabled ||
        !config_.nvlink_forward_completion_notifications_enabled) {
        return;
    }
    if (cpu_scatter_threaded_) {
        std::unique_lock<std::mutex> lock(cpu_scatter_worker_mutex_);
        if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
        const auto groups = router_notification_publication_buffers_.n_groups_per_m_cluster;
        if (!groups) throw std::runtime_error("invalid threaded CPU scatter group count");
        const auto target = cpu_scatter_worker_committed_rows_ / groups * groups;
        const auto epoch = cpu_scatter_worker_epoch_;
        if (!cpu_scatter_worker_cv_.wait_for(lock, std::chrono::milliseconds(config_.completion_timeout_ms), [&] {
                return cpu_scatter_worker_error_ || cpu_scatter_worker_stop_ ||
                    cpu_scatter_worker_cancelled_ || cpu_scatter_worker_epoch_ != epoch ||
                    (cpu_scatter_worker_consumed_rows_ >= target &&
                     (target != router_notification_publication_buffers_.table_rows || cpu_scatter_worker_submitted_));
            }))
            throw std::runtime_error("timed out draining committed CPU scatter worker prefix");
        if (cpu_scatter_worker_error_) std::rethrow_exception(cpu_scatter_worker_error_);
        if (cpu_scatter_worker_stop_ || cpu_scatter_worker_cancelled_ || cpu_scatter_worker_epoch_ != epoch)
            throw std::runtime_error("CPU scatter worker stopped or epoch changed during synchronization");
    }
    synchronize_router_notification_stream();
}

void CudaBuffers::synchronize_router_notification_stream() {
    if (config_.router_routing_enabled && config_.nvlink_forward_completion_notifications_enabled)
        synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
}

void CudaBuffers::record_router_computation_end(
    uint64_t iteration,
    uintptr_t cuda_stream) {
    std::lock_guard<std::mutex> lock(router_computation_timing_mutex_);
    if (!router_computation_timing_initialized_ ||
        router_computation_timing_iteration_ != iteration) {
        throw std::runtime_error(
            "router computation timing iteration is not prepared");
    }
    if (router_computation_end_recorded_) {
        throw std::runtime_error(
            "router computation end event is already recorded");
    }
    if (config_.mock_mode) {
        router_computation_end_recorded_ = true;
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    if (!router_computation_end_event_ || cuda_stream == 0) {
        throw std::runtime_error(
            "router computation end event or CUDA stream is invalid");
    }
    check_cuda(
        cudaEventRecord(
            reinterpret_cast<cudaEvent_t>(router_computation_end_event_),
            reinterpret_cast<cudaStream_t>(cuda_stream)),
        "cudaEventRecord QuACK computation end");
    router_computation_end_recorded_ = true;
#else
    (void)cuda_stream;
    throw std::runtime_error(
        "router computation timing requested without CUDA support");
#endif
}

float CudaBuffers::router_computation_elapsed_ms(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(router_computation_timing_mutex_);
    if (!router_computation_timing_initialized_ ||
        router_computation_timing_iteration_ != iteration ||
        !router_computation_start_recorded_ ||
        !router_computation_end_recorded_) {
        throw std::runtime_error(
            "router computation timing events are incomplete");
    }
    if (config_.mock_mode) {
        throw std::runtime_error(
            "GPU computation elapsed time is unavailable in mock mode");
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(
        cudaEventSynchronize(
            reinterpret_cast<cudaEvent_t>(router_computation_end_event_)),
        "cudaEventSynchronize QuACK computation end");
    float elapsed_ms = 0.0F;
    check_cuda(
        cudaEventElapsedTime(
            &elapsed_ms,
            reinterpret_cast<cudaEvent_t>(router_computation_start_event_),
            reinterpret_cast<cudaEvent_t>(router_computation_end_event_)),
        "cudaEventElapsedTime QuACK computation");
    return elapsed_ms;
#else
    throw std::runtime_error(
        "router computation timing requested without CUDA support");
#endif
}

std::size_t CudaBuffers::router_computation_num_tokens() const {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    if (!router_computation_scheduler_state_.initialized) {
        throw std::runtime_error(
            "router computation scheduler is not initialized");
    }
    std::size_t total = 0;
    for (const auto count :
         router_computation_scheduler_state_.expert_total_tokens) {
        if (count > std::numeric_limits<std::size_t>::max() - total) {
            throw std::runtime_error("router computation token total overflows size_t");
        }
        total += count;
    }
    return total;
}

void CudaBuffers::update_expert_token_heads_locked(
    NvlinkReceiveBuffer& buffer,
    uint64_t iteration,
    std::size_t start_token,
    std::size_t num_tokens,
    bool flush_ready_entries_per_entry) {
    auto& scheduler = router_computation_scheduler_state_;
    if (!scheduler.iteration_initialized || iteration > scheduler.iteration) {
        if (start_token != 0) {
            throw std::runtime_error(
                "first NVLink notification for an iteration does not start at token zero");
        }
        reset_router_computation_iteration_locked(iteration);
    } else if (iteration < scheduler.iteration) {
        throw std::runtime_error("received stale NVLink forwarding notification");
    }

    auto& progress = buffer.expert_token_head_state;
    const auto& metadata = buffer.expert_metadata;
    if (!progress.iteration_initialized) {
        if (start_token != 0) {
            throw std::runtime_error(
                "first NVLink notification for a source buffer does not start at token zero");
        }
        progress.iteration_initialized = true;
        progress.iteration = iteration;
    } else if (progress.iteration != iteration) {
        throw std::runtime_error("NVLink source-buffer iteration state mismatch");
    }
    if (start_token != progress.received_token_frontier) {
        throw std::runtime_error(
            "NVLink forwarding notifications are not contiguous for source buffer");
    }

    const auto received_end = start_token + num_tokens;
    const auto offsets = metadata.offsets_view();
    const auto indices = metadata.indices_view();
    if (progress.expert_token_heads.size() !=
            static_cast<std::size_t>(metadata.experts_per_gpu) ||
        progress.expert_token_tails.size() !=
            static_cast<std::size_t>(metadata.experts_per_gpu)) {
        throw std::runtime_error("expert token progress count does not match metadata");
    }
    for (int expert = 0; expert < metadata.experts_per_gpu; ++expert) {
        const auto expert_index = static_cast<std::size_t>(expert);
        const auto list_begin = static_cast<std::size_t>(
            offsets[expert_index]);
        const auto list_end = static_cast<std::size_t>(
            offsets[expert_index + 1]);
        auto& head = progress.expert_token_heads[expert_index];
        const auto old_head = head;
        while (list_begin + head < list_end &&
               static_cast<std::size_t>(
                   indices[list_begin + head]) < received_end) {
            ++head;
        }
        scheduler.expert_num_ready_tokens[expert_index] += head - old_head;
        // Keep the original per-notification/per-entry baseline: an expert
        // can publish before this notification advances the next expert Head.
        // Aggregated ingestion always disables this path.
        if (flush_ready_entries_per_entry) {
            schedule_ready_computation_batches_for_expert_locked(
                expert_index, /*flush_per_entry=*/true);
        }
    }
    progress.received_token_frontier = received_end;
}

void CudaBuffers::update_expert_token_heads(
    int source_node_rank,
    int source_gpu_index,
    uint64_t iteration,
    std::size_t start_token,
    std::size_t num_tokens) {
    ingest_router_notification_completion(
        source_node_rank, source_gpu_index, iteration, start_token, num_tokens);
}

void CudaBuffers::ingest_router_notification_completion(
    int source_node_rank,
    int source_gpu_index,
    uint64_t iteration,
    std::size_t start_token,
    std::size_t num_tokens) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    ingest_router_notification_completion_locked(
        source_node_rank, source_gpu_index, iteration, start_token, num_tokens);
}

void CudaBuffers::ingest_router_notification_completion_locked(
    int source_node_rank,
    int source_gpu_index,
    uint64_t iteration,
    std::size_t start_token,
    std::size_t num_tokens,
    bool flush_ready_entries_per_entry) {
    // Copies released before cancellation can still deliver completion records.
    // Drain those records while preserving the table that released the polling kernel.
    if (early_up_cancelled_.load(std::memory_order_relaxed) && early_up_iteration_ == iteration) return;
    if (!config_.router_routing_enabled || !config_.nvlink_forwarding_enabled) {
        throw std::runtime_error(
            "expert token heads require combined router/NVLink mode");
    }
    if (start_token > config_.num_tokens ||
        num_tokens > config_.num_tokens - start_token) {
        throw std::runtime_error("received NVLink token range exceeds buffer capacity");
    }

    auto it = std::find_if(
        nvlink_recv_buffers_.begin(), nvlink_recv_buffers_.end(),
        [&](const auto& entry) {
            return entry.source_node_rank == source_node_rank &&
                entry.source_gpu_index == source_gpu_index;
        });
    if (it == nvlink_recv_buffers_.end()) {
        throw std::runtime_error("unknown NVLink source node/GPU");
    }
    if (!it->expert_metadata_ready) {
        throw std::runtime_error("router expert metadata is not ready for source GPU");
    }
    if (!is_router_computation_input(*it)) {
        throw std::runtime_error(
            "received a completion for a source buffer excluded from QuACK inputs");
    }
    update_expert_token_heads_locked(
        *it, iteration, start_token, num_tokens, flush_ready_entries_per_entry);
}

// The scheduler has selected the batch using only visible receive rows. Its
// packed interval is unique within the iteration (including across experts),
// so DMA can read this pinned span while later selections fill other spans.
void CudaBuffers::stage_pooled_batch(std::size_t expert, const std::vector<int32_t>& ranges,
                                     std::size_t batch_tokens, std::size_t first_row) {
    auto& publication = router_notification_publication_buffers_;
    std::size_t packed_begin = 0;
    for (std::size_t j = 0; j < router_computation_buffer_indices_.size(); ++j)
        packed_begin += ranges[2 * j]; // Empty ranges can have nonzero starts.
    auto* flat = static_cast<int32_t*>(publication.host_pooled_a_idx.ptr) + packed_begin;
    for (std::size_t j = 0; j < router_computation_buffer_indices_.size(); ++j) {
        const auto& buffer = nvlink_recv_buffers_[router_computation_buffer_indices_[j]];
        const auto base = input_pool_row_base(buffer.source_node_rank, buffer.source_gpu_index);
        const auto indices = buffer.expert_metadata.indices_view();
        for (auto pos = ranges[2 * j]; pos < ranges[2 * j + 1]; ++pos)
            *flat++ = static_cast<int32_t>(base + indices[pos]);
    }
    const auto groups = publication.n_groups_per_m_cluster;
    auto* row = static_cast<int32_t*>(publication.host_pooled_table.ptr) + 4 * first_row;
    for (std::size_t g = 0; g < groups; ++g, row += 4) {
        row[0] = static_cast<int32_t>(expert);
        row[1] = static_cast<int32_t>(packed_begin);
        row[2] = static_cast<int32_t>(packed_begin + batch_tokens);
        row[3] = static_cast<int32_t>(g) * publication.group_size;
    }
}

void CudaBuffers::upload_pooled_publication(std::size_t first_row, std::size_t logical_rows,
                                           std::size_t pooled_rows) {
    auto& publication = router_notification_publication_buffers_;
    const auto groups = publication.n_groups_per_m_cluster;
    const auto* table = static_cast<const int32_t*>(publication.host_pooled_table.ptr);
    const auto stop = first_row + pooled_rows;
    auto& copies = pooled_publication_copies_;
    const auto first_copy = copies.sizes.size();
    const auto append = [&](const CpuPinnedBuffer& host, const GpuBuffer& device,
                            std::size_t offset, std::size_t bytes) {
        copies.append(static_cast<uint8_t*>(device.ptr) + offset,
                      static_cast<const uint8_t*>(host.ptr) + offset, bytes);
    };
    if (first_row == 0) record_router_computation_start();

    // N groups repeat one packed M range. Join touching, initialized ranges
    // in this publication only. Other experts may have unpublished gaps.
    for (auto r = first_row; r < stop;) {
        const auto begin = table[4 * r + 1];
        auto end = table[4 * r + 2];
        r += groups;
        while (r < stop && table[4 * r + 1] == end) {
            end = table[4 * r + 2];
            r += groups;
        }
        append(publication.host_pooled_a_idx, publication.device_pooled_a_idx,
               begin * sizeof(int32_t), (end - begin) * sizeof(int32_t));
    }
    const auto index_spans = copies.sizes.size() - first_copy;
    append(publication.host_pooled_table, publication.device_pooled_table,
           first_row * 4 * sizeof(int32_t), pooled_rows * 4 * sizeof(int32_t));
    append(publication.host_table, publication.device_table, first_row * publication.table_row_bytes,
           logical_rows * publication.table_row_bytes);
    submit_copy_batch(copies, first_copy, router_notification_publication_stream_, config_.mock_mode,
                      "cudaMemcpyBatchAsync H2D QuACK gather metadata");
    ++publication.gather_metadata_submissions;
    publication.pooled_index_uploads += index_spans;
    ++publication.pooled_table_uploads;
}

std::size_t
CudaBuffers::schedule_ready_computation_batches_for_expert_locked(
    std::size_t expert,
    bool flush_per_entry) {
    auto& scheduler = router_computation_scheduler_state_;
    auto& publication = router_notification_publication_buffers_;
    if (!scheduler.initialized || !scheduler.iteration_initialized) {
        throw std::runtime_error("router computation scheduler iteration is not initialized");
    }
    if (expert >= scheduler.expert_total_tokens.size()) {
        throw std::runtime_error("router computation expert index is out of range");
    }
    const auto first_new_row = scheduler.published_rows;
    const auto m_cluster_tokens = expert_gemm_cluster_rows(config_);
    while (scheduler.expert_num_notified_batches[expert] <
           scheduler.expert_total_batches[expert]) {
        const auto next_expert_batch =
            scheduler.expert_num_notified_batches[expert];
        const bool is_last = next_expert_batch + 1 ==
            scheduler.expert_total_batches[expert];
        const auto batch_tokens = is_last
            ? scheduler.expert_total_tokens[expert] -
                next_expert_batch * m_cluster_tokens
            : m_cluster_tokens;
        if (scheduler.expert_num_ready_tokens[expert] < batch_tokens) {
            break;
        }
        if (scheduler.published_rows > publication.table_rows ||
            publication.n_groups_per_m_cluster >
                publication.table_rows - scheduler.published_rows) {
            throw std::runtime_error("QuACK gather-table capacity exceeded");
        }

        std::size_t remaining = batch_tokens;
        std::vector<int32_t> ranges(
            2 * router_computation_buffer_indices_.size(), 0);
        for (std::size_t buffer_index = 0;
             buffer_index < router_computation_buffer_indices_.size();
             ++buffer_index) {
            auto& buffer = nvlink_recv_buffers_[
                router_computation_buffer_indices_[buffer_index]];
            auto& progress = buffer.expert_token_head_state;
            const auto head = progress.expert_token_heads[expert];
            auto& tail = progress.expert_token_tails[expert];
            if (tail > head) {
                throw std::runtime_error("expert token Tail exceeds Head");
            }
            const auto available = head - tail;
            const auto selected = std::min(available, remaining);
            if (remote_prefix_trace_ == RemotePrefixTrace::WaitingForRows && selected &&
                buffer.source_node_rank != config_.node_rank)
                remote_prefix_trace_ = RemotePrefixTrace::ReadyToPublish;
            const auto expert_offset = static_cast<std::size_t>(
                buffer.expert_metadata.offsets_view()[expert]);
            if (tail > std::numeric_limits<std::size_t>::max() - expert_offset) {
                throw std::runtime_error(
                    "QuACK gather-table route range overflows size_t");
            }
            const auto start = expert_offset + tail;
            if (selected > std::numeric_limits<std::size_t>::max() - start ||
                start + selected > static_cast<std::size_t>(
                    std::numeric_limits<int32_t>::max())) {
                throw std::runtime_error(
                    "QuACK gather-table route range exceeds int32 ABI");
            }
            ranges[2 * buffer_index] = static_cast<int32_t>(start);
            ranges[2 * buffer_index + 1] = static_cast<int32_t>(start + selected);
            tail += selected;
            remaining -= selected;
        }
        if (remaining != 0) {
            throw std::runtime_error(
                "num_ready_tokens is inconsistent with expert Head/Tail state");
        }

        // Only the per-batch policy prepares/uploads scatter metadata here.
        // Deferred mode packs after the final publication; threaded mode packs
        // committed host-table prefixes on its worker outside this hot path.
        if (cpu_scatter_device_ && !cpu_scatter_active_bytes_)
            prepare_cpu_scatter_batch(ranges.data());
        if (config_.router_pooled_up_gemm_enabled) {
            stage_pooled_batch(expert, ranges, batch_tokens, scheduler.published_rows);
        }

        for (std::size_t n_group = 0;
             n_group < publication.n_groups_per_m_cluster; ++n_group) {
            const auto table_row = scheduler.published_rows;
            auto* row = reinterpret_cast<int32_t*>(
                static_cast<uint8_t*>(publication.host_table.ptr) +
                table_row * publication.table_row_bytes);
            row[0] = static_cast<int32_t>(expert);
            row[1] = static_cast<int32_t>(n_group) * publication.group_size;
            std::copy(ranges.begin(), ranges.end(), row + 2);
            ++scheduler.published_rows;
            *static_cast<int32_t*>(publication.host_ready_rows.ptr) =
                static_cast<int32_t>(scheduler.published_rows);
            if (flush_per_entry) {
                // The first N group publishes the pooled operands for this whole M batch.
                const auto pooled_rows = n_group == 0 ? publication.n_groups_per_m_cluster : 0;
                flush_router_notification_publication_range(table_row, 1, pooled_rows);
            }
        }
        scheduler.expert_num_ready_tokens[expert] -= batch_tokens;
        ++scheduler.expert_num_notified_batches[expert];
        ++scheduler.published_batches;
    }

    return scheduler.published_rows - first_new_row;
}

std::size_t CudaBuffers::schedule_ready_computation_batches_locked(bool flush_per_entry) {
    auto& scheduler = router_computation_scheduler_state_;
    ++scheduler.scheduling_passes;
    const auto first_new_row = scheduler.published_rows;
    for (std::size_t expert = 0;
         expert < scheduler.expert_total_tokens.size(); ++expert) {
        schedule_ready_computation_batches_for_expert_locked(
            expert, flush_per_entry);
    }
    return scheduler.published_rows - first_new_row;
}

void CudaBuffers::process_router_notification_completion(
    int source_node_rank,
    int source_gpu_index,
    uint64_t iteration,
    std::size_t start_token,
    std::size_t num_tokens) {
    if (config_.nvlink_forward_notification_flush_only_enabled) {
        flush_router_notification_publication_range(0, 1);
        return;
    }
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const bool flush_per_entry =
        config_.nvlink_forward_notification_flush_per_entry_enabled;
    ingest_router_notification_completion_locked(
        source_node_rank, source_gpu_index, iteration, start_token, num_tokens,
        flush_per_entry);
    if (flush_per_entry) {
        ++router_computation_scheduler_state_.scheduling_passes;
        return;
    }
    schedule_router_notification_completions_locked();
}

void CudaBuffers::schedule_router_notification_completions(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const auto& scheduler = router_computation_scheduler_state_;
    if (!scheduler.iteration_initialized || scheduler.iteration != iteration)
        throw std::runtime_error("router scheduling collection iteration mismatch");
    schedule_router_notification_completions_locked();
}

void CudaBuffers::schedule_router_notification_completions_locked() {
    // Cancellation may occur between ingesting a complete round and scheduling it.
    if (early_up_cancelled_.load(std::memory_order_relaxed)) return;
    const auto first_new_row =
        router_computation_scheduler_state_.published_rows;
    const bool flush_per_entry =
        config_.nvlink_forward_notification_flush_per_entry_enabled;
    const auto new_rows = schedule_ready_computation_batches_locked(flush_per_entry);
    if (new_rows != 0 && !flush_per_entry) {
        flush_router_notification_publication_range(first_new_row, new_rows, new_rows);
    }
}

RouterNotificationSchedulingDiagnostics
CudaBuffers::router_notification_scheduling_diagnostics() const {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const auto& scheduler = router_computation_scheduler_state_;
    const auto& publication = router_notification_publication_buffers_;
    RouterNotificationSchedulingDiagnostics result;
    result.scheduling_passes = scheduler.scheduling_passes;
    result.table_flush_count = publication.table_flush_count;
    result.ready_rows_publication_count = publication.ready_rows_publication_count;
    result.gather_metadata_submissions = publication.gather_metadata_submissions;
    result.pooled_index_uploads = publication.pooled_index_uploads;
    result.pooled_table_uploads = publication.pooled_table_uploads;
    const auto groups = publication.n_groups_per_m_cluster;
    if (!groups || !publication.host_table.ptr) return result;
    const auto* table = static_cast<const int32_t*>(publication.host_table.ptr);
    int32_t previous_expert = -1;
    std::size_t run = 0;
    for (std::size_t row = 0; row < scheduler.published_rows; row += groups) {
        const auto expert = table[row * publication.table_width];
        ++result.m_clusters;
        if (expert == previous_expert) ++run;
        else {
            previous_expert = expert;
            run = 1;
            ++result.expert_runs;
        }
        result.max_consecutive_m_clusters = std::max(result.max_consecutive_m_clusters, run);
    }
    return result;
}

void CudaBuffers::flush_router_notification_publication() {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    flush_router_notification_publication_range(
        0, router_notification_publication_buffers_.table_rows);
}

void CudaBuffers::record_router_computation_start() {
    if (!config_.collect_statistics()) return;
    std::lock_guard<std::mutex> lock(router_computation_timing_mutex_);
    if (router_computation_start_recorded_) return;
    if (!router_computation_timing_initialized_) {
        if (config_.mock_mode) return;  // Host tests also flush before iteration zero.
        throw std::runtime_error("router computation timing iteration is not initialized");
    }
#if RDMA_PROXY_HAVE_CUDA
    if (!config_.mock_mode) {
        check_cuda(cudaEventRecord(reinterpret_cast<cudaEvent_t>(router_computation_start_event_),
                                   reinterpret_cast<cudaStream_t>(router_notification_publication_stream_)),
                   "cudaEventRecord QuACK computation start");
    }
#endif
    router_computation_start_recorded_ = true;
}

void CudaBuffers::upload_publication_range(const CpuPinnedBuffer& host, GpuBuffer& device,
                                           std::size_t offset, std::size_t bytes) {
    auto* dst = static_cast<uint8_t*>(device.ptr) + offset;
    const auto* src = static_cast<const uint8_t*>(host.ptr) + offset;
    if (config_.mock_mode) {
        std::memcpy(dst, src, bytes);
    } else {
#if RDMA_PROXY_HAVE_CUDA
        check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice,
                                   reinterpret_cast<cudaStream_t>(router_notification_publication_stream_)),
                   "cudaMemcpyAsync H2D QuACK publication range");
#endif
    }
    ++router_notification_publication_buffers_.gather_metadata_submissions;
}

void CudaBuffers::flush_router_notification_publication_range(
    std::size_t first_row, std::size_t logical_rows, std::size_t pooled_rows) {
    auto& publication = router_notification_publication_buffers_;
    if (!publication.host_ready_rows.ptr || !publication.device_ready_rows.ptr ||
        publication.host_ready_rows.bytes != sizeof(int32_t) ||
        publication.device_ready_rows.bytes != sizeof(int32_t)) {
        throw std::runtime_error(
            "router notification publication buffers are not initialized");
    }
    if (first_row > publication.table_rows ||
        std::max(logical_rows, pooled_rows) > publication.table_rows - first_row ||
        publication.host_table.bytes != publication.device_table.bytes ||
        (logical_rows != 0 &&
         (!publication.host_table.ptr || !publication.device_table.ptr))) {
        throw std::runtime_error("QuACK gather-table flush range is invalid");
    }
    if (!config_.mock_mode && !router_notification_publication_stream_) {
        throw std::runtime_error("router notification publication stream is not initialized");
    }

    const auto ready_rows = *static_cast<const int32_t*>(
        publication.host_ready_rows.ptr);
    if (ready_rows < 0 ||
        static_cast<std::size_t>(ready_rows) > publication.table_rows) {
        throw std::runtime_error(
            "QuACK ready-row publication value is outside the table range");
    }
    check_early_up_cancelled();
    if (config_.router_pooled_up_gemm_enabled && pooled_rows != 0) {
        upload_pooled_publication(first_row, logical_rows, pooled_rows);
    } else if (logical_rows != 0) {
        if (!config_.router_pooled_up_gemm_enabled) record_router_computation_start();
        upload_publication_range(publication.host_table, publication.device_table,
                                 first_row * publication.table_row_bytes, logical_rows * publication.table_row_bytes);
    }
    // Ranges within the metadata batch are independent. Publish readiness as
    // the next operation on this stream, after all their writes are visible.
    write_gather_ready_rows(ready_rows);
    if (remote_prefix_trace_ == RemotePrefixTrace::ReadyToPublish) {
        mark_iteration("router/first_remote_ready_prefix", router_computation_scheduler_state_.iteration);
        remote_prefix_trace_ = RemotePrefixTrace::Off;
    }
    if (early_up_iteration_) early_up_visible_rows_ = ready_rows;
    if (logical_rows != 0) ++publication.table_flush_count;
    ++publication.ready_rows_publication_count;
    if (static_cast<std::size_t>(ready_rows) == publication.table_rows)
        commit_final_gather_locked();
    publish_deferred_cpu_scatter_locked();
}

CudaBuffers::SavedGather CudaBuffers::save_backward_gather(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    const auto& p = router_notification_publication_buffers_;
    const auto& forward = router_computation_scheduler_state_;
    if (!forward.iteration_initialized || forward.iteration != iteration || forward.published_rows != p.table_rows)
        throw std::runtime_error("saving a gather requires the completed forward");
    SavedGather saved;
    if (p.table_rows) {
        const auto routes = std::accumulate(forward.expert_total_tokens.begin(), forward.expert_total_tokens.end(),
                                            std::size_t{0});
        const auto* table = static_cast<const int32_t*>(p.host_pooled_table.ptr);
        const auto* indices = static_cast<const int32_t*>(p.host_pooled_a_idx.ptr);
        saved.table.assign(table, table + p.table_rows * 4);
        saved.indices.assign(indices, indices + routes);
    }
    saved.groups = build_backward_table(saved.table.data(), p.table_rows, saved.indices.data(),
                                        saved.indices.size(), saved.required);
    saved.table.resize(p.table_rows / p.n_groups_per_m_cluster * saved.groups * 4);
    return saved;
}

std::size_t CudaBuffers::build_backward_table(int32_t* table, std::size_t table_rows, const int32_t* indices,
                                              std::size_t index_count, std::vector<std::size_t>& required) const {
    const auto& p = router_notification_publication_buffers_;
    const auto width = config_.expert_gemm_dimension / 2;
    const auto tile_n = config_.expert_gemm_backward_n_tile
        ? config_.expert_gemm_backward_n_tile : config_.expert_gemm_n_tile;
    const auto n_tiles = width / tile_n + (width % tile_n != 0);
    const auto swizzle = std::min(n_tiles, config_.expert_gemm_max_swizzle_size);
    if (!swizzle || n_tiles % swizzle || !p.n_groups_per_m_cluster ||
        table_rows % p.n_groups_per_m_cluster)
        throw std::runtime_error("incompatible backward gather N geometry");
    const auto groups = n_tiles / swizzle;
    if (groups > p.n_groups_per_m_cluster)
        throw std::runtime_error("backward gather exceeds forward descriptor capacity");
    const auto tiles = table_rows / p.n_groups_per_m_cluster;
    const auto sources = static_cast<std::size_t>(config_.num_nodes * config_.num_gpus_per_node);
    required.assign(tiles * sources, 0);
    for (std::size_t tile = 0; tile < tiles; ++tile) {
        const auto* row = table + 4 * tile * p.n_groups_per_m_cluster;
        const auto expert = row[0], begin = row[1], end = row[2];
        if (begin < 0 || end < begin || static_cast<std::size_t>(end) > index_count)
            throw std::runtime_error("invalid forward packed range for backward");
        // Pooled rows from a source are contiguous within a tile. Decode the
        // physical slice once per run, retaining the maximum even on repeats.
        for (auto pos = begin; pos < end;) {
            const auto source = static_cast<std::size_t>(indices[pos]) / config_.num_tokens;
            if (source >= sources) throw std::runtime_error("invalid forward pooled index for backward");
            const auto base = source * config_.num_tokens;
            auto& limit = required[tile * sources + source];
            do {
                limit = std::max(limit, indices[pos] - base + 1);
                ++pos;
            } while (pos < end && static_cast<std::size_t>(indices[pos]) - base < config_.num_tokens);
        }
        // Compression is safe in place because backward has at most as many N groups.
        for (std::size_t g = 0; g < groups; ++g) {
            auto* dest = table + 4 * (tile * groups + g);
            dest[0] = expert;
            dest[1] = begin;
            dest[2] = end;
            dest[3] = static_cast<int32_t>(g * swizzle);
        }
    }
    return groups;
}

std::size_t CudaBuffers::enqueue_backward_gather(uint64_t iteration, const SavedGather* saved) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& p = router_notification_publication_buffers_;
    auto& replay = backward_gather_;
    const auto& forward = router_computation_scheduler_state_;
    if (!config_.router_backward_dispatch_enabled || replay.iteration || (!saved && (!forward.iteration_initialized ||
        forward.iteration != iteration || forward.published_rows != p.table_rows)))
        throw std::runtime_error("backward gather requires a completed forward gather for this route");
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
    const auto sources = static_cast<std::size_t>(config_.num_nodes * config_.num_gpus_per_node);
    const auto table_rows = saved ? saved->table.size() / 4 : p.table_rows;
    if (saved && (saved->table.size() % 4 ||
                  saved->table.size() > p.host_pooled_table.bytes / sizeof(int32_t) ||
                  saved->indices.size() > p.host_pooled_a_idx.bytes / sizeof(int32_t)))
        throw std::runtime_error("saved gather exceeds registered storage");
    auto* table = static_cast<int32_t*>(p.host_pooled_table.ptr);
    auto* indices = static_cast<int32_t*>(p.host_pooled_a_idx.ptr);
    if (saved && table_rows) {
        std::copy(saved->indices.begin(), saved->indices.end(), indices);
        upload_publication_range(p.host_pooled_a_idx, p.device_pooled_a_idx, 0, saved->indices.size() * sizeof(int32_t));
        std::copy(saved->table.begin(), saved->table.end(), table);
    }
    write_gather_ready_rows(0);
    replay.frontiers.assign(sources, 0);
    replay.published_tiles = 0;
    if (saved && saved->groups) {
        if (saved->groups > p.n_groups_per_m_cluster || table_rows % saved->groups ||
            saved->required.size() != table_rows / saved->groups * sources)
            throw std::runtime_error("incompatible saved backward gather geometry");
        replay.groups = saved->groups;
        replay.required = saved->required;
    } else {
        const auto count = saved ? saved->indices.size() : p.host_pooled_a_idx.bytes / sizeof(int32_t);
        replay.groups = build_backward_table(table, table_rows, indices, count, replay.required);
    }
    const auto rows = replay.required.size() / sources * replay.groups;
    if (rows) upload_publication_range(p.host_pooled_table, p.device_pooled_table, 0, rows * 4 * sizeof(int32_t));
    replay.iteration = iteration;
    replay.cancelled_iteration.reset();
    return rows;
}

void CudaBuffers::ingest_backward_completion(int node, int gpu, uint64_t iteration,
                                             std::size_t start, std::size_t count) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& replay = backward_gather_;
    if (replay.cancelled_iteration == iteration) return;
    if (replay.iteration != iteration || node < 0 || node >= config_.num_nodes ||
        gpu < 0 || gpu >= config_.num_gpus_per_node || start > config_.num_tokens ||
        count > config_.num_tokens - start)
        throw std::runtime_error("invalid backward dispatch completion");
    auto& frontier = replay.frontiers[node * config_.num_gpus_per_node + gpu];
    if (frontier != start) throw std::runtime_error("non-contiguous backward dispatch completion");
    frontier += count;
}

void CudaBuffers::publish_backward_gather(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& replay = backward_gather_;
    if (replay.cancelled_iteration == iteration) return;
    if (replay.iteration != iteration) throw std::runtime_error("stale backward gather publication");
    const auto sources = replay.frontiers.size();
    auto ready = replay.published_tiles;
    while (ready < replay.required.size() / sources) {
        const auto* limits = replay.required.data() + ready * sources;
        if (!std::equal(limits, limits + sources, replay.frontiers.begin(), std::less_equal<std::size_t>{})) break;
        ++ready;
    }
    if (ready != replay.published_tiles) {
        write_gather_ready_rows(static_cast<int32_t>(ready * replay.groups));
        replay.published_tiles = ready;
    }
}

void CudaBuffers::discard_backward_gather(uint64_t iteration) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& replay = backward_gather_;
    if (replay.iteration != iteration || replay.published_tiles)
        throw std::runtime_error("expected an unconsumed backward gather");
    // Preparation joined the descriptor upload. No polling CTA was launched
    // for a rejected call, so leave the device prefix at zero.
    replay.iteration.reset();
}

void CudaBuffers::finish_backward_gather(uint64_t iteration, bool cancel) {
    std::lock_guard<std::mutex> lock(expert_token_heads_mutex_);
    auto& replay = backward_gather_;
    if (replay.iteration != iteration) throw std::runtime_error("no matching backward gather to finish");
    const auto tiles = replay.required.size() / replay.frontiers.size();
    if (cancel) {
        // Polling CTAs must be able to retire without reading unfinished payloads.
        replay.cancelled_iteration = iteration;
        if (tiles > replay.published_tiles) {
            auto& p = router_notification_publication_buffers_;
            const auto scale = replay.groups * 4 * sizeof(int32_t);
            const auto offset = replay.published_tiles * scale;
            const auto bytes = (tiles - replay.published_tiles) * scale;
            std::memset(static_cast<uint8_t*>(p.host_pooled_table.ptr) + offset, 0, bytes);
            upload_publication_range(p.host_pooled_table, p.device_pooled_table, offset, bytes);
            write_gather_ready_rows(static_cast<int32_t>(tiles * replay.groups));
        }
    } else if (tiles != replay.published_tiles) {
        throw std::runtime_error("backward dispatch ended with unpublished gradient rows");
    }
    synchronize_cuda_stream(router_notification_publication_stream_, config_.mock_mode);
    replay.iteration.reset();
}

void CudaBuffers::write_gather_ready_rows(int32_t ready_rows) {
    auto& publication = router_notification_publication_buffers_;
    const void* ready_rows_memcpy_source = &ready_rows;  // Host-backed mock; CUDA copies use pinned slots below.
    if (config_.nvlink_forward_notification_flag_update_mode ==
        NvlinkForwardNotificationFlagUpdateMode::kMemcpy) {
        if (!router_notification_ready_values_.ptr || ready_rows < 0 ||
            static_cast<std::size_t>(ready_rows) >= router_notification_ready_values_.bytes / sizeof(int32_t)) {
            throw std::runtime_error(
                "NVLink notification memcpy flag staging is not initialized");
        }
        ready_rows_memcpy_source =
            static_cast<const int32_t*>(
                router_notification_ready_values_.ptr) + ready_rows;
    }

    if (config_.mock_mode) {
        std::memcpy(
            publication.device_ready_rows.ptr,
            ready_rows_memcpy_source,
            publication.host_ready_rows.bytes);
    } else {
#if RDMA_PROXY_HAVE_CUDA
        auto stream = reinterpret_cast<cudaStream_t>(
            router_notification_publication_stream_);
        if (config_.nvlink_forward_notification_flag_update_mode ==
            NvlinkForwardNotificationFlagUpdateMode::kMemcpy) {
            check_cuda(cudaMemcpyAsync(
                publication.device_ready_rows.ptr,
                ready_rows_memcpy_source,
                sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream),
                "cudaMemcpyAsync H2D QuACK gather ready rows");
        } else {
            // A stream memory write is host-asynchronous, writes the aligned flag
            // as one 32-bit value, and (without NO_MEMORY_BARRIER) performs a
            // system-wide fence after the preceding table copy and before
            // publishing ready rows.
            check_cuda_driver(cuStreamWriteValue32(
                reinterpret_cast<CUstream>(stream),
                reinterpret_cast<CUdeviceptr>(publication.device_ready_rows.ptr),
                static_cast<cuuint32_t>(ready_rows),
                CU_STREAM_WRITE_VALUE_DEFAULT),
                "cuStreamWriteValue32 QuACK gather ready rows");
        }
#else
        throw std::runtime_error(
            "CUDA router notification publication requested but CUDA support was not built");
#endif
    }
}

std::size_t CudaBuffers::token_buffer_bytes() const {
    return config_.num_tokens * config_.token_dimension * dtype_size(config_.dtype);
}

std::size_t CudaBuffers::nvlink_receive_buffer_bytes() const {
    if (config_.router_routing_enabled) {
        return token_buffer_bytes();
    }
    return token_buffer_bytes() * config_.peers.size();
}

void CudaBuffers::allocate_buffer(
    GpuBuffer& buffer,
    const DeviceBufferAllocationRequest& request) {
    if (request.bytes == 0) {
        throw std::runtime_error("cannot allocate a zero-byte device buffer");
    }
    buffer.bytes = request.bytes;
    buffer.is_mock_host_memory = config_.mock_mode;
    if (external_device_buffer_allocator_) {
        buffer.ptr = external_device_buffer_allocator_(request);
        if (!buffer.ptr) {
            buffer.bytes = 0;
            throw std::runtime_error("external device-buffer allocator returned a null pointer");
        }
        buffer.is_externally_owned = true;
        RDMA_PROXY_LOG_INFO(
            "borrowed externally allocated device buffer kind=",
            static_cast<int>(request.kind),
            " bytes=", request.bytes,
            " peer=", request.peer_rank,
            " source_node=", request.source_node_rank,
            " source_gpu=", request.source_gpu_index);
        return;
    }
    if (config_.mock_mode) {
        buffer.ptr = ::operator new(request.bytes);
        std::memset(buffer.ptr, 0, request.bytes);
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaMalloc(&buffer.ptr, request.bytes), "cudaMalloc");
    check_cuda(cudaMemset(buffer.ptr, 0, request.bytes), "cudaMemset");
#else
    throw std::runtime_error("CUDA allocation requested but CUDA support was not built");
#endif
}

std::size_t CudaBuffers::input_pool_row_base(int source_node, int source_gpu) const {
    return (static_cast<std::size_t>(source_node) * config_.num_gpus_per_node + source_gpu) *
        config_.num_tokens;
}

void CudaBuffers::allocate_receive_buffer(
    GpuBuffer& buffer,
    const DeviceBufferAllocationRequest& request,
    int source_node,
    int source_gpu) {
    if (!input_pool_.ptr) {
        allocate_buffer(buffer, request);
        return;
    }
    if (source_node < 0 || source_node >= config_.num_nodes ||
        source_gpu < 0 || source_gpu >= config_.num_gpus_per_node) {
        throw std::runtime_error("pooled receive source is outside the configured topology");
    }
    auto slice = input_pool_;
    const auto offset = input_pool_row_base(source_node, source_gpu) *
        config_.token_dimension * dtype_size(config_.dtype);
    slice.ptr = static_cast<uint8_t*>(input_pool_.ptr) + offset;
    slice.bytes = request.bytes;
    // The embedding allocator also exposes this view under its logical key.
    alias_buffer(buffer, slice, request);
}

void CudaBuffers::alias_buffer(
    GpuBuffer& buffer,
    const GpuBuffer& source,
    const DeviceBufferAllocationRequest& request) {
    if (!source.ptr || source.bytes != request.bytes) {
        throw std::runtime_error(
            "device-buffer alias source is missing or has the wrong size");
    }
    if (external_device_buffer_allocator_) {
        void* exposed_ptr = external_device_buffer_allocator_(request);
        if (!exposed_ptr) {
            throw std::runtime_error(
                "external device-buffer allocator rejected an alias request");
        }
        if (exposed_ptr != source.ptr) {
            throw std::runtime_error(
                "external device-buffer allocator returned the wrong pointer for a receive alias");
        }
    }
    buffer = source;
    buffer.is_alias = true;
}

void CudaBuffers::free_buffer(GpuBuffer& buffer) {
    if (!buffer.ptr) return;
    if (buffer.is_alias) {
        buffer = GpuBuffer{};
        return;
    }
    if (buffer.is_externally_owned) {
        buffer = GpuBuffer{};
        return;
    }
    if (buffer.is_mock_host_memory) {
        ::operator delete(buffer.ptr);
    } else {
#if RDMA_PROXY_HAVE_CUDA
        const auto status = cudaFree(buffer.ptr);
        if (status != cudaSuccess) {
            RDMA_PROXY_LOG_WARN("cudaFree failed during cleanup: ", cudaGetErrorString(status));
        }
#endif
    }
    buffer = GpuBuffer{};
}

void CudaBuffers::allocate_pinned_buffer(
    CpuPinnedBuffer& buffer,
    std::size_t bytes) {
    buffer.bytes = bytes;
    buffer.is_mock_host_memory = config_.mock_mode;
    if (config_.mock_mode) {
        buffer.ptr = ::operator new(bytes);
        std::memset(buffer.ptr, 0, bytes);
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaMallocHost(&buffer.ptr, bytes), "cudaMallocHost");
    std::memset(buffer.ptr, 0, bytes);
#else
    throw std::runtime_error(
        "CUDA pinned allocation requested but CUDA support was not built");
#endif
}

void CudaBuffers::free_pinned_buffer(CpuPinnedBuffer& buffer) {
    if (!buffer.ptr) return;
    if (buffer.is_mock_host_memory) {
        ::operator delete(buffer.ptr);
    } else {
#if RDMA_PROXY_HAVE_CUDA
        const auto status = cudaFreeHost(buffer.ptr);
        if (status != cudaSuccess) {
            RDMA_PROXY_LOG_WARN(
                "cudaFreeHost failed during cleanup: ",
                cudaGetErrorString(status));
        }
#endif
    }
    buffer.ptr = nullptr;
    buffer.bytes = 0;
}

void launch_copy_tokens(void* dst, const void* src, std::size_t bytes, bool mock_mode) {
    if (mock_mode) {
        std::memcpy(dst, src, bytes);
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    launch_copy_tokens_kernel(dst, src, bytes);
#else
    (void)dst;
    (void)src;
    (void)bytes;
    throw std::runtime_error("CUDA copy requested but CUDA support was not built");
#endif
}

void* create_cuda_stream(int cuda_device_id, bool nonblocking, bool mock_mode) {
    if (mock_mode) return nullptr;
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaSetDevice(cuda_device_id), "cudaSetDevice before stream create");
    cudaStream_t stream = nullptr;
    const unsigned flags = nonblocking ? cudaStreamNonBlocking : cudaStreamDefault;
    check_cuda(cudaStreamCreateWithFlags(&stream, flags), "cudaStreamCreateWithFlags");
    return reinterpret_cast<void*>(stream);
#else
    (void)cuda_device_id;
    (void)nonblocking;
    throw std::runtime_error("CUDA stream requested but CUDA support was not built");
#endif
}

void select_cuda_device_for_thread(int cuda_device_id, bool mock_mode) {
    if (mock_mode) return;
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaSetDevice(cuda_device_id), "cudaSetDevice for proxy worker thread");
#else
    (void)cuda_device_id;
    throw std::runtime_error("CUDA device selection requested without CUDA support");
#endif
}

bool gpudirect_rdma_writes_need_owner_flush(int cuda_device_id, bool mock_mode) {
    if (mock_mode) return false;
#if RDMA_PROXY_HAVE_CUDA
    select_cuda_device_for_thread(cuda_device_id, mock_mode);
    CUdevice device;
    check_cuda_driver(cuDeviceGet(&device, cuda_device_id), "cuDeviceGet RDMA ordering");
    int ordering = 0;
    check_cuda_driver(
        cuDeviceGetAttribute(
            &ordering, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, device),
        "cuDeviceGetAttribute GPUDirect RDMA writes ordering");
    // CUDA defines these scopes numerically: native ordering covering the
    // requested scope makes cuFlushGPUDirectRDMAWrites a removable no-op.
    const bool required =
        ordering < static_cast<int>(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER);
    RDMA_PROXY_LOG_INFO("GPUDirect RDMA ordering cuda_device=", cuda_device_id,
                        " ordering=", ordering,
                        " owner_flush_required=", required ? "true" : "false");
    return required;
#else
    (void)cuda_device_id;
    throw std::runtime_error("GPUDirect RDMA ordering query requested without CUDA support");
#endif
}

void flush_gpudirect_rdma_writes(int cuda_device_id, bool mock_mode) {
    if (mock_mode) return;
#if RDMA_PROXY_HAVE_CUDA
    select_cuda_device_for_thread(cuda_device_id, mock_mode);
    const auto range_name =
        "RDMA proxy: cuFlushGPUDirectRDMAWrites(TO_OWNER), cuda_device=" +
        std::to_string(cuda_device_id);
    nvtxRangePushA(range_name.c_str());
    const auto status = cuFlushGPUDirectRDMAWrites(
        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
        CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER);
    nvtxRangePop();
    check_cuda_driver(
        status, "cuFlushGPUDirectRDMAWrites direct input visibility");
#else
    (void)cuda_device_id;
    throw std::runtime_error("GPUDirect RDMA visibility flush requested without CUDA support");
#endif
}

void destroy_cuda_stream(void* stream, bool mock_mode) {
    if (mock_mode || !stream) return;
#if RDMA_PROXY_HAVE_CUDA
    const auto status = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        RDMA_PROXY_LOG_WARN("cudaStreamDestroy failed during cleanup: ", cudaGetErrorString(status));
    }
#else
    (void)stream;
#endif
}

bool query_cuda_stream(void* stream, bool mock_mode) {
    if (mock_mode) return true; // Mock copies execute synchronously on the CPU.
#if RDMA_PROXY_HAVE_CUDA
    const auto status = cudaStreamQuery(reinterpret_cast<cudaStream_t>(stream));
    if (status == cudaErrorNotReady) return false;
    check_cuda(status, "cudaStreamQuery forwarding");
    return true;
#else
    (void)stream;
    throw std::runtime_error("CUDA stream query requested but CUDA support was not built");
#endif
}

bool query_recorded_cuda_event(void* event, bool mock_mode) {
    if (mock_mode) return true;
#if RDMA_PROXY_HAVE_CUDA
    const auto status = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (status == cudaErrorNotReady) return false;
    check_cuda(status, "cudaEventQuery benchmark staging");
    return true;
#else
    (void)event;
    throw std::runtime_error("CUDA event query requested but CUDA support was not built");
#endif
}

void synchronize_cuda_stream(void* stream, bool mock_mode) {
    if (mock_mode) return;
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)), "cudaStreamSynchronize");
#else
    (void)stream;
    throw std::runtime_error("CUDA stream synchronization requested but CUDA support was not built");
#endif
}

CudaForwardEvent::CudaForwardEvent(bool mock_mode) : mock_mode_(mock_mode) {
    if (mock_mode_) return;
#if RDMA_PROXY_HAVE_CUDA
    cudaEvent_t event = nullptr;
    check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate forwarding");
    event_ = reinterpret_cast<void*>(event);
#else
    throw std::runtime_error("CUDA forwarding event requested without CUDA support");
#endif
}

CudaForwardEvent::~CudaForwardEvent() {
#if RDMA_PROXY_HAVE_CUDA
    if (event_) {
        const auto status = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event_));
        if (status != cudaSuccess) {
            RDMA_PROXY_LOG_WARN("cudaEventDestroy forwarding: ", cudaGetErrorString(status));
        }
    }
#endif
}

void CudaForwardEvent::record(void* stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (recorded_) throw std::runtime_error("forwarding event was already recorded");
    recorded_ = true;
    failed_ = true;
#if RDMA_PROXY_HAVE_CUDA
    if (!mock_mode_) {
        check_cuda(cudaEventRecord(reinterpret_cast<cudaEvent_t>(event_),
                                   reinterpret_cast<cudaStream_t>(stream)),
                   "cudaEventRecord forwarding");
    }
#else
    (void)stream;
#endif
    failed_ = false;
}

bool CudaForwardEvent::ready() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!recorded_) throw std::runtime_error("forwarding event queried before recording");
    if (failed_) throw std::runtime_error("forwarding event previously failed");
#if RDMA_PROXY_HAVE_CUDA
    if (!mock_mode_) {
        const auto status = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event_));
        if (status == cudaErrorNotReady) return false;
        if (status != cudaSuccess) failed_ = true;
        check_cuda(status, "cudaEventQuery forwarding");
    }
#endif
    completed_ = true;
    return true;
}

void CudaForwardEvent::synchronize() const {
    // Serialize the two consumers' bookkeeping. Never re-record a live lease.
    std::lock_guard<std::mutex> lock(mutex_);
    if (!recorded_) throw std::runtime_error("forwarding event synchronized before recording");
    if (failed_) throw std::runtime_error("forwarding event previously failed");
    if (completed_) return;
#if RDMA_PROXY_HAVE_CUDA
    if (!mock_mode_) {
        const auto status = cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event_));
        if (status != cudaSuccess) failed_ = true;
        check_cuda(status, "cudaEventSynchronize forwarding");
    }
#endif
    completed_ = true;
}

bool CudaForwardEvent::recyclable() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !failed_ && (!recorded_ || completed_);
}

void CudaForwardEvent::reset_for_acquisition() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_ || (recorded_ && !completed_)) {
        throw std::runtime_error("unsafe forwarding event reuse");
    }
    recorded_ = completed_ = failed_ = false;
}

struct CudaForwardEventPool::State {
    int device;
    bool mock;
    bool stopped{false};
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::unique_ptr<CudaForwardEvent>> events;
    std::vector<CudaForwardEvent*> free;
    State(int device_id, bool mock_mode) : device(device_id), mock(mock_mode) {}
    ~State() {
        try { select_cuda_device_for_thread(device, mock); }
        catch (const std::exception& error) {
            RDMA_PROXY_LOG_WARN("selecting CUDA device for event pool cleanup: ", error.what());
        }
        events.clear();
    }
};

CudaForwardEventPool::CudaForwardEventPool(
    std::size_t capacity, int cuda_device_id, bool mock_mode)
    : state_(std::make_shared<State>(cuda_device_id, mock_mode)) {
    if (capacity == 0) throw std::runtime_error("forwarding event pool capacity must be positive");
    select_cuda_device_for_thread(cuda_device_id, mock_mode);
    state_->events.reserve(capacity);
    state_->free.reserve(capacity);
    for (std::size_t i = 0; i < capacity; ++i) {
        state_->events.emplace_back(new CudaForwardEvent(mock_mode));
        state_->free.push_back(state_->events.back().get());
    }
}

std::vector<std::shared_ptr<CudaForwardEvent>> CudaForwardEventPool::acquire_batch(
    std::size_t count, std::chrono::milliseconds timeout) {
    const auto state = state_;
    if (count > state->events.size()) throw std::runtime_error("forwarding event reservation exceeds pool capacity");
    std::vector<CudaForwardEvent*> reserved;
    std::vector<std::shared_ptr<CudaForwardEvent>> leases;
    reserved.reserve(count);
    leases.reserve(count);
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        if (!state->changed.wait_for(lock, timeout, [&] {
                return state->stopped || state->free.size() >= count;
            })) throw std::runtime_error("timed out waiting for forwarding event pool capacity");
        if (state->stopped) throw std::runtime_error("forwarding event pool stopped");
        for (std::size_t i = 0; i < count; ++i) {
            reserved.push_back(state->free.back());
            state->free.pop_back();
        }
    }
    auto release = [state](CudaForwardEvent* event) {
        // Unknown/failed recordings are quarantined until pool destruction.
        if (!event->recyclable()) return;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->free.push_back(event);
        }
        state->changed.notify_all();
    };
    std::size_t next = 0;
    try {
        while (next < reserved.size()) {
            auto* event = reserved[next];
            event->reset_for_acquisition();
            ++next; // shared_ptr invokes release even if control-block allocation fails.
            leases.emplace_back(event, release);
        }
    } catch (...) {
        while (next < reserved.size()) release(reserved[next++]);
        throw;
    }
    return leases;
}

void CudaForwardEventPool::stop() {
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->stopped = true;
    }
    state_->changed.notify_all();
}

void enable_cuda_peer_access(int cuda_device_id, int peer_cuda_device_id, bool mock_mode) {
    if (mock_mode || cuda_device_id == peer_cuda_device_id) return;
#if RDMA_PROXY_HAVE_CUDA
    check_cuda(cudaSetDevice(cuda_device_id), "cudaSetDevice before peer access enable");
    int can_access = 0;
    check_cuda(cudaDeviceCanAccessPeer(&can_access, cuda_device_id, peer_cuda_device_id), "cudaDeviceCanAccessPeer");
    if (!can_access) {
        throw std::runtime_error("CUDA device " + std::to_string(cuda_device_id) +
                                 " cannot access peer CUDA device " + std::to_string(peer_cuda_device_id));
    }
    const auto status = cudaDeviceEnablePeerAccess(peer_cuda_device_id, 0);
    if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) {
        throw std::runtime_error(std::string("cudaDeviceEnablePeerAccess: ") + cudaGetErrorString(status));
    }
    if (status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    }
#else
    (void)cuda_device_id;
    (void)peer_cuda_device_id;
    throw std::runtime_error("CUDA peer access requested but CUDA support was not built");
#endif
}

std::shared_ptr<void> allocate_cuda_forward_padding(int device, std::size_t bytes, bool mock_mode) {
    if (mock_mode) return std::shared_ptr<void>(new uint8_t[bytes]{}, std::default_delete<uint8_t[]>());
#if RDMA_PROXY_HAVE_CUDA
    // Access to these peers is already enabled for the sending device. Each
    // allocation belongs to this process, so no peer can outlive its owner.
    int previous;
    check_cuda(cudaGetDevice(&previous), "cudaGetDevice before padding allocation");
    check_cuda(cudaSetDevice(device), "cudaSetDevice for padding allocation");
    void* ptr = nullptr;
    auto status = cudaMalloc(&ptr, bytes);
    if (status == cudaSuccess) status = cudaMemset(ptr, 0, bytes);
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess && ptr) cudaFree(ptr);
    const auto restored = cudaSetDevice(previous);
    check_cuda(status, "initialize forwarding padding");
    std::shared_ptr<void> storage(ptr, [device](void* allocation) {
        int current = -1;
        cudaGetDevice(&current);
        const auto selected = cudaSetDevice(device);
        const auto freed = selected == cudaSuccess ? cudaFree(allocation) : selected;
        if (freed != cudaSuccess)
            RDMA_PROXY_LOG_WARN("free forwarding padding: ", cudaGetErrorString(freed));
        if (current >= 0 && current != device) cudaSetDevice(current);
    });
    check_cuda(restored, "restore device after padding allocation");
    return storage;
#else
    (void)device;
    throw std::runtime_error("CUDA forwarding padding requested without CUDA support");
#endif
}

void CudaPreparedForwardBatch::reserve(std::size_t capacity) {
    dsts.reserve(capacity);
    srcs.reserve(capacity);
    sizes.reserve(capacity);
#if RDMA_PROXY_HAVE_CUDA
    attributes = {};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#endif
    attribute_index = 0;
    attribute_count = 1;
}

void CudaPreparedForwardBatch::clear() {
    dsts.clear();
    srcs.clear();
    sizes.clear();
}

void CudaPreparedForwardBatch::append(void* dst, const void* src, std::size_t bytes) {
    if (!dst || !src || bytes == 0) {
        throw std::runtime_error("invalid prepared NVLink copy");
    }
    dsts.push_back(dst);
    srcs.push_back(const_cast<void*>(src));
    sizes.push_back(bytes);
}

void launch_cuda_prepared_forward_batch_async(
    CudaPreparedForwardBatch& batch, void* stream, bool mock_mode) {
    submit_copy_batch(batch, 0, stream, mock_mode, "cudaMemcpyBatchAsync prepared forwarding");
}

void launch_cuda_forward_copy_batch_async(
    const CudaForwardCopy& copy,
    void* stream,
    bool use_batch_api,
    bool mock_mode) {
    if (!copy.dst || !copy.src) throw std::runtime_error("NVLink forwarding copy has null pointer");
    if (copy.bytes == 0) throw std::runtime_error("NVLink forwarding copy has zero size");
    if (mock_mode) {
        std::memcpy(copy.dst, copy.src, copy.bytes);
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (use_batch_api) {
        void* dsts[] = {copy.dst};
        void* srcs[] = {const_cast<void*>(copy.src)};
        std::size_t sizes[] = {copy.bytes};
        cudaMemcpyAttributes attrs{};
        attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        std::size_t attrs_idxs[] = {0};
        check_cuda(memcpy_batch_async(dsts, srcs, sizes, 1, &attrs, attrs_idxs, 1, cuda_stream),
                   "cudaMemcpyBatchAsync");
    } else {
        check_cuda(cudaMemcpyAsync(copy.dst, copy.src, copy.bytes, cudaMemcpyDeviceToDevice, cuda_stream),
                   "cudaMemcpyAsync D2D forwarding");
    }
#else
    (void)copy;
    (void)stream;
    (void)use_batch_api;
    throw std::runtime_error("CUDA forwarding copy requested but CUDA support was not built");
#endif
}

void launch_cuda_forward_copy_batch_async(
    const std::vector<CudaForwardCopy>& copies,
    void* stream,
    bool use_batch_api,
    bool mock_mode) {
    if (copies.empty()) return;
    for (const auto& copy : copies) {
        if (!copy.dst || !copy.src) throw std::runtime_error("NVLink forwarding copy has null pointer");
        if (copy.bytes == 0) throw std::runtime_error("NVLink forwarding copy has zero size");
    }
    if (mock_mode) {
        for (const auto& copy : copies) {
            std::memcpy(copy.dst, copy.src, copy.bytes);
        }
        return;
    }
#if RDMA_PROXY_HAVE_CUDA
    auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (use_batch_api) {
        std::vector<void*> dsts;
        std::vector<void*> srcs;
        std::vector<std::size_t> sizes;
        dsts.reserve(copies.size());
        srcs.reserve(copies.size());
        sizes.reserve(copies.size());
        for (const auto& copy : copies) {
            dsts.push_back(copy.dst);
            srcs.push_back(const_cast<void*>(copy.src));
            sizes.push_back(copy.bytes);
        }
        cudaMemcpyAttributes attrs{};
        attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        std::vector<std::size_t> attrs_idxs(copies.size(), 0);
        check_cuda(memcpy_batch_async(
                       dsts.data(),
                       srcs.data(),
                       sizes.data(),
                       copies.size(),
                       &attrs,
                       attrs_idxs.data(),
                       1,
                       cuda_stream),
                   "cudaMemcpyBatchAsync");
    } else {
        for (const auto& copy : copies) {
            check_cuda(cudaMemcpyAsync(copy.dst, copy.src, copy.bytes, cudaMemcpyDeviceToDevice, cuda_stream),
                       "cudaMemcpyAsync D2D forwarding");
        }
    }
#else
    (void)copies;
    (void)stream;
    (void)use_batch_api;
    throw std::runtime_error("CUDA forwarding copy requested but CUDA support was not built");
#endif
}

CudaIpcMemoryHandle export_cuda_ipc_memory_handle(void* ptr, bool mock_mode) {
    if (!ptr) throw std::runtime_error("cannot export null CUDA IPC pointer");
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    if (mock_mode) {
        out << std::setw(sizeof(uintptr_t) * 2) << reinterpret_cast<uintptr_t>(ptr);
        return CudaIpcMemoryHandle{out.str(), 0};
    }
#if RDMA_PROXY_HAVE_CUDA
    CUdeviceptr allocation_base = 0;
    std::size_t allocation_bytes = 0;
    check_cuda_driver(
        cuMemGetAddressRange(
            &allocation_base,
            &allocation_bytes,
            reinterpret_cast<CUdeviceptr>(ptr)),
        "cuMemGetAddressRange");
    const auto pointer_value = reinterpret_cast<uintptr_t>(ptr);
    const auto base_value = static_cast<uintptr_t>(allocation_base);
    if (pointer_value < base_value ||
        pointer_value - base_value >= allocation_bytes) {
        throw std::runtime_error("CUDA IPC pointer is outside its allocation range");
    }
    cudaIpcMemHandle_t handle{};
    check_cuda(
        cudaIpcGetMemHandle(
            &handle, reinterpret_cast<void*>(allocation_base)),
        "cudaIpcGetMemHandle");
    const auto* bytes = reinterpret_cast<const unsigned char*>(&handle);
    for (std::size_t i = 0; i < sizeof(handle); ++i) {
        out << std::setw(2) << static_cast<unsigned>(bytes[i]);
    }
    return CudaIpcMemoryHandle{out.str(), pointer_value - base_value};
#else
    throw std::runtime_error("CUDA IPC export requested but CUDA support was not built");
#endif
}

void* open_cuda_ipc_memory_handle(const std::string& handle_hex, uint64_t mock_addr, bool mock_mode) {
    if (mock_mode) {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(mock_addr));
    }
#if RDMA_PROXY_HAVE_CUDA
    cudaIpcMemHandle_t handle{};
    if (handle_hex.size() != sizeof(handle) * 2) {
        throw std::runtime_error("invalid CUDA IPC handle length");
    }
    auto* bytes = reinterpret_cast<unsigned char*>(&handle);
    for (std::size_t i = 0; i < sizeof(handle); ++i) {
        const auto byte_text = handle_hex.substr(i * 2, 2);
        bytes[i] = static_cast<unsigned char>(std::stoul(byte_text, nullptr, 16));
    }
    void* ptr = nullptr;
    check_cuda(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
    return ptr;
#else
    (void)handle_hex;
    (void)mock_addr;
    throw std::runtime_error("CUDA IPC open requested but CUDA support was not built");
#endif
}

bool close_cuda_ipc_memory_handle(void* ptr, bool mock_mode) {
    if (mock_mode || !ptr) return true;
#if RDMA_PROXY_HAVE_CUDA
    const auto status = cudaIpcCloseMemHandle(ptr);
    if (status != cudaSuccess) {
        RDMA_PROXY_LOG_WARN("cudaIpcCloseMemHandle failed during cleanup: ", cudaGetErrorString(status));
        return false;
    }
#else
    (void)ptr;
#endif
    return true;
}

}  // namespace rdma_proxy
