#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define RDMA_PROXY_C_API __declspec(dllexport)
#elif defined(__GNUC__)
#define RDMA_PROXY_C_API __attribute__((visibility("default")))
#else
#define RDMA_PROXY_C_API
#endif

/* Optional CPU scatter setup. Fixed routing binds this once before iteration zero.
 * Dynamic routing binds this after prepare_routing and before prepare_iteration
 * for each nonempty generation. Previous device reads must already have retired.
 * source_pairs is host int32[num_sources,2] in gather input order; output_bases
 * is host uint64[num_sources]. Host outputs are counts[num_sources] and
 * output_to_input[num_sources,capacity] (-1 in unused tails). All host arrays
 * are used synchronously. scatter_addresses is borrowed CUDA int64[routes,2]
 * for tile_n > 0, or int64[routes] for row-major; retain it and output buffers
 * through their last native use (shutdown for static routing, next successful
 * routing preparation for dynamic routing).
 */
typedef struct RdmaProxyCpuScatterConfig {
    uint64_t struct_size;
    uint64_t num_sources, routes, capacity, width, tile_n, element_bytes;
    uintptr_t scatter_addresses;
    const int32_t* source_pairs;
    const uint64_t* output_bases;
    int64_t* counts;
    int64_t* output_to_input;
} RdmaProxyCpuScatterConfig;

/*
 * Stable C ABI for embedding the C++ proxy in another process (for example,
 * a Python worker using ctypes). The handle is intentionally opaque so C++
 * types and standard-library objects never cross the shared-library boundary.
 */
typedef struct RdmaProxyHandle RdmaProxyHandle;

/* Optional expert-wave schedule for dynamic routing with gather-ready publication.
 * Geometry matches the down kernel: M rows per cluster, N column groups, work
 * IDs per group, and maximum resident cluster count (including the SM budget).
 * During startup, query the capacity in int32 words, then configure once on an
 * idle handle with generation zero installed. The caller owns the contiguous
 * device allocation through shutdown. The proxy owns the pinned staging slab. */
typedef struct RdmaProxyDownWaveGeometry {
    uint64_t struct_size, cluster_rows, num_groups, group_size, max_wave_work_ids;
} RdmaProxyDownWaveGeometry;
RDMA_PROXY_C_API int rdma_proxy_get_down_wave_capacity(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry, uint64_t* capacity_words);
RDMA_PROXY_C_API int rdma_proxy_configure_down_wave_schedule(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry, uintptr_t device_slab,
    uint64_t capacity_words);
/* Optional paired upload for dX with the same row/column geometry. Zero
 * dx_max_wave_work_ids selects the original single schedule. Otherwise query
 * capacity for each geometry and round the first word count up to a multiple
 * of four before adding the second. Start returns the forward lengths. The dX
 * table starts after the live forward payload rounded up to four words, with
 * the same row count and ceil(table_rows * group_size / dx_max_wave_work_ids)
 * prefix entries. The same wait covers both schedules. */
RDMA_PROXY_C_API int rdma_proxy_configure_down_wave_schedule_with_dx(
    RdmaProxyHandle* handle, const RdmaProxyDownWaveGeometry* geometry,
    uint64_t dx_max_wave_work_ids, uintptr_t device_slab, uint64_t capacity_words);
/* Start after installing this route and before prepare_iteration. The call
 * copies the counts synchronously. The allocation contains int32[table_rows,4] followed
 * immediately by int32[prefix_entries]. Empty routes return two zero lengths.
 * After the final up-gather publication is enqueued, the native worker submits
 * one H2D transfer of the live payload and records this generation's event. */
RDMA_PROXY_C_API int rdma_proxy_start_down_wave_schedule(
    RdmaProxyHandle* handle, uint64_t iteration, const uint64_t* counts, uint64_t num_experts,
    uint64_t* table_rows, uint64_t* prefix_entries);
/* Wait on the host for this iteration's event record (timeout_ms > 0), then
 * enqueue a wait on the nonzero consumer stream. Keep the publisher running.
 * Join all device readers before replacing the route or releasing the slab. */
RDMA_PROXY_C_API int rdma_proxy_wait_down_wave_schedule(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms);

/* Optional startup reservation for threaded CPU scatter with dynamic routing.
 * Call on an initialized handle before preparing or installing generation zero.
 * address_columns is 1 for row-major output and 2 for N-tile-major output.
 * The first reservation starts the scatter worker and waits for its private
 * setup upload to complete. The proxy owns the pinned storage and readiness
 * event through shutdown. Each nonempty generation binds its current scatter
 * destinations, weights and publication policy. */
RDMA_PROXY_C_API int rdma_proxy_reserve_threaded_cpu_scatter(
    RdmaProxyHandle* handle, int32_t address_columns);
/* Opt in before route zero to packed dS metadata for threaded scatter.
 * Supply RdmaProxyBenchmarkScoreRouting for each route. The threaded device
 * slab has an additional uint16_t[routes] at the next 16-byte boundary after
 * the FP32 weights. Word i is (source_index << bits) | original_topk_slot
 * (bits = 4 for top-16, 3 for top-4 and top-8) in
 * packed GEMM row order. source_index indexes source_pairs and output_bases.
 * The same scatter-ready event covers the whole slab. Retain the device slab
 * through the final backward reader before replacing the route or shutting down. */
RDMA_PROXY_C_API int rdma_proxy_reserve_threaded_cpu_scatter_with_score_codes(
    RdmaProxyHandle* handle, int32_t address_columns);

/* After binding the benchmark allocator's device slots and before route zero,
 * reserve persistent gather storage, dispatch scratch and the up reset event.
 * On the prepared local forwarding path, also wait for the NVLink submitter
 * to query a completed private event. Sets reserved to 1 on supported paths,
 * 0 otherwise. No route, ready prefix, or transport epoch is published. */
RDMA_PROXY_C_API int rdma_proxy_reserve_benchmark_compute(RdmaProxyHandle* handle, int32_t* reserved);

RDMA_PROXY_C_API int rdma_proxy_configure_cpu_scatter(
    RdmaProxyHandle* handle, const RdmaProxyCpuScatterConfig* config);

/* Optional weighted CPU scatter setup: call after configure_cpu_scatter and
 * before prepare_iteration. Borrow FP32[routes] for the same lifetime as scatter_addresses.
 * Each selected range is copied once before its gather readiness publication,
 * unless deferred publication is configured below. */
RDMA_PROXY_C_API int rdma_proxy_configure_cpu_route_weights(
    RdmaProxyHandle* handle, uintptr_t packed_weights, uint64_t routes);

/* Opt-in one-copy CPU metadata publication. Call after scatter and optional
 * weights setup, before prepare_iteration. scatter_addresses begins a 16-byte
 * aligned borrowed allocation. Its exact size is routes*columns*8 unweighted;
 * weighted storage places FP32[routes] at round_up(scatter_bytes,16), and bytes
 * includes that weight array. The whole allocation shares the scatter_addresses lifetime.
 * After final gather-ready publication is enqueued, CPU staging is reconstructed
 * from the completed host gather table, once per M batch. One slab H2D copy and
 * event record then follow on the publication stream.
 * The existing per-batch behavior remains default unless this API is called. */
RDMA_PROXY_C_API int rdma_proxy_configure_cpu_scatter_deferred(
    RdmaProxyHandle* handle, uint64_t bytes);
/* Alternative opt-in policy with the same contiguous slab layout. One persistent
 * native CPU worker consumes committed host gather prefixes while notification
 * publication continues. It packs each complete M-batch descriptor once, outside
 * notification locks; one slab H2D/event follows final gather submission and all
 * packing. Configure exactly one of deferred/threaded before prepare_iteration.
 * Native shutdown joins the worker and retires its DMA before returning. */
RDMA_PROXY_C_API int rdma_proxy_configure_cpu_scatter_threaded(
    RdmaProxyHandle* handle, uint64_t bytes);
/* Combined threaded configuration for a freshly installed nonempty dynamic route.
 * The worker builds the compact address lookup and then packs published gather rows.
 * The call consumes source_pairs and output_bases synchronously. counts and the
 * optional output_to_input are writable HOST buffers borrowed until a successful
 * wait_cpu_scatter_ready for this epoch, route retirement, or shutdown. Read them
 * only after that synchronization. Device destinations follow the threaded slab
 * layout above. Pass packed_weights=0 for an unweighted route. */
RDMA_PROXY_C_API int rdma_proxy_configure_cpu_scatter_async(
    RdmaProxyHandle* handle, const RdmaProxyCpuScatterConfig* config,
    uintptr_t packed_weights, uint64_t slab_bytes);
/* Host-wait, bounded by timeout_ms > 0, until this prepared iteration's event
 * RECORD is submitted, then enqueue cudaStreamWaitEvent on a nonzero caller
 * stream. Supports deferred and threaded modes; worker errors are reported.
 * This does not synchronize the GPU. Call before down GEMM submission;
 * another host thread must continue driving notification/communication work.
 * Join compute consumers before preparing the next iteration or shutting down. */
RDMA_PROXY_C_API int rdma_proxy_wait_cpu_scatter_ready(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms);

/* Reserve once after installing a dynamic route or after a successful pre-route
 * benchmark compute reservation. nodes lists N source/destination
 * nodes in combine order, G is the number of local GPUs, C is num_tokens.
 * device_slab is borrowed until shutdown. Its int32 layout is the intra-node
 * rows [N*G, N*C+2], then inter-node rows [N, C+2] if include_inter is 1.
 * words is the exact combined element count. The worker owns pinned staging. */
RDMA_PROXY_C_API int rdma_proxy_configure_return_maps(
    RdmaProxyHandle* handle, const int32_t* nodes, uint64_t num_nodes,
    uint64_t capacity, uintptr_t device_slab, uint64_t words, int32_t include_inter);
/* Call once for an installed route before prepare_iteration, even when this GPU
 * has zero expert work. The two host outputs (num_nodes each, in nodes order)
 * are filled synchronously from installed route extents. The worker builds
 * the maps in parallel and uploads them after final up-gather submission. */
RDMA_PROXY_C_API int rdma_proxy_start_return_maps(
    RdmaProxyHandle* handle, uint64_t iteration, uint64_t* intra_counts,
    uint64_t* outgoing_counts, uint64_t num_nodes);
/* Wait for the current generation's event record, then order the nonzero
 * consumer stream after its upload. Host wait is bounded by timeout_ms > 0.
 * Preserve the combine's data readiness waits. Join GPU readers before the
 * next route installation or shutdown. */
RDMA_PROXY_C_API int rdma_proxy_wait_return_maps(
    RdmaProxyHandle* handle, uint64_t iteration, uintptr_t cuda_stream, uint64_t timeout_ms);

/* Original source [num_tokens,top_k] assignments, before destination row mapping.
 * Query with both arrays NULL and capacity=0; otherwise copy both host arrays.
 * Weights are normalized FP32 when enabled, exactly one when disabled.
 * These assignments refer to the installed routing generation and allow
 * references independent of gather/scatter packing. */
RDMA_PROXY_C_API int rdma_proxy_get_local_router_assignments(
    RdmaProxyHandle* handle, int32_t* experts, float* weights, uint64_t capacity,
    uint64_t* count, uint64_t* num_tokens, uint64_t* top_k);

/* Device-buffer kinds requested through RdmaProxyDeviceBufferAllocator. */
typedef enum RdmaProxyDeviceBufferKind {
    RDMA_PROXY_DEVICE_BUFFER_RDMA_SEND = 1,
    RDMA_PROXY_DEVICE_BUFFER_RDMA_RECEIVE = 2,
    RDMA_PROXY_DEVICE_BUFFER_NVLINK_RECEIVE = 3,
    RDMA_PROXY_DEVICE_BUFFER_ROUTER_A_IDX = 4,
    RDMA_PROXY_DEVICE_BUFFER_GATHER_TABLE = 5,
    RDMA_PROXY_DEVICE_BUFFER_GATHER_READY_ROWS = 6,
    RDMA_PROXY_DEVICE_BUFFER_ROUTER_ROUTE_WEIGHTS = 7,
    RDMA_PROXY_DEVICE_BUFFER_INPUT_POOL = 8,
    RDMA_PROXY_DEVICE_BUFFER_POOLED_A_IDX = 9,
    RDMA_PROXY_DEVICE_BUFFER_POOLED_GATHER_TABLE = 10,
} RdmaProxyDeviceBufferKind;

typedef enum RdmaProxyDeviceBufferElementType {
    RDMA_PROXY_DEVICE_BUFFER_BF16 = 1,
    RDMA_PROXY_DEVICE_BUFFER_FP16 = 2,
    RDMA_PROXY_DEVICE_BUFFER_FP32 = 3,
    RDMA_PROXY_DEVICE_BUFFER_INT32 = 4,
} RdmaProxyDeviceBufferElementType;

/*
 * Allocation request passed to an embedding runtime. dimensions contains up
 * to two logical tensor dimensions; bytes is always the required allocation
 * size. Negative peer/source identifiers mean "not applicable". A router
 * NVLINK_RECEIVE request whose remote source GPU equals this proxy's local GPU
 * is a logical alias request: the allocator must return the pointer previously
 * supplied for that source node's RDMA_RECEIVE request.
 * In pooled up-GEMM mode the first INPUT_POOL request is [global GPUs *
 * num_tokens, token_dimension]. All NVLINK_RECEIVE requests are views into
 * this pool, starting at row (source_node_rank * num_gpus_per_node +
 * source_gpu_index) * num_tokens. RDMA_RECEIVE requests use peer_rank and
 * the local GPU index for these source coordinates. Keep the pool alive
 * through transport teardown. If shutdown cannot confirm peer IPC closure,
 * retain the exported pool for the process lifetime. POOLED_A_IDX and
 * POOLED_GATHER_TABLE supply the packed indices and four-column up-GEMM
 * descriptors, respectively.
 */
typedef struct RdmaProxyDeviceBufferRequest {
    uint32_t struct_size;
    uint32_t version;
    int32_t kind;
    int32_t element_type;
    int32_t peer_rank;
    int32_t source_node_rank;
    int32_t source_gpu_index;
    uint32_t dimension_count;
    uint64_t bytes;
    uint64_t dimensions[2];
} RdmaProxyDeviceBufferRequest;

/* Return a device pointer as uintptr_t, or zero to reject the request. */
typedef uintptr_t (*RdmaProxyDeviceBufferAllocator)(
    void* context,
    const RdmaProxyDeviceBufferRequest* request);

/* Increment this value only when the exported ABI changes incompatibly. */
RDMA_PROXY_C_API int rdma_proxy_abi_version(void);

/*
 * Create a proxy from the same argv accepted by the rdma_cpu_proxy executable.
 * The argv strings are copied before this function returns.
 * Returns NULL on failure; retrieve the diagnostic with rdma_proxy_last_error.
 */
RDMA_PROXY_C_API RdmaProxyHandle* rdma_proxy_create(
    int argc,
    const char* const* argv);

/*
 * Install an allocator before rdma_proxy_initialize(). The proxy borrows all
 * returned buffers and never frees them; the embedding runtime must keep them
 * alive until after rdma_proxy_shutdown()/rdma_proxy_destroy(). Passing NULL
 * restores the proxy's normal internal CUDA allocation behavior.
 */
RDMA_PROXY_C_API int rdma_proxy_set_device_buffer_allocator(
    RdmaProxyHandle* handle,
    RdmaProxyDeviceBufferAllocator allocator,
    void* context);

RDMA_PROXY_C_API int rdma_proxy_initialize(RdmaProxyHandle* handle);
RDMA_PROXY_C_API int rdma_proxy_run(RdmaProxyHandle* handle);

/* Optional per-iteration routing. After every reader of the previous iteration
 * has finished, prepare_routing commits the next routing tables and local
 * input staging. Repeated preparation of the same pending iteration is a no-op.
 * prepare_iteration also does this when the caller does not need to bind compute
 * views first. Use the current logical extents for QuACK launches; the device
 * allocator supplies stable, capacity-sized backing allocations. */
RDMA_PROXY_C_API int rdma_proxy_dynamic_routing_enabled(RdmaProxyHandle* handle, int32_t* enabled);
RDMA_PROXY_C_API int rdma_proxy_prepare_routing(RdmaProxyHandle* handle, uint64_t iteration);

/* Optional benchmark exchange provider. Set struct_size before either call.
 * Source views are in global source-rank order, offsets has local_experts + 1
 * entries, and count is the compact index count. Each index must address a
 * valid input row, with nondecreasing indices within each expert. With
 * router_benchmark_metadata_validation_enabled=false the caller guarantees
 * this ordering and range, valid expert IDs, and valid, ordered x3/x4 slices.
 * remote_x3/x4 describes the same-local-GPU peer's incoming payload (one
 * destination mask per token). On one node pass 8 sources, remote_count=0
 * and NULL remote pointers. Only the first num_sources entries of each
 * fixed-size weight/slot pointer array are used.
 * The four device arrays belong to this rank's completed metadata graph.
 * Complete exchange and local input staging before install. Install once per
 * retired epoch's successor, including epoch zero, before preparing or
 * launching compute. The install functions below specify pointer lifetimes. */
typedef struct RdmaProxyBenchmarkSource {
    const int32_t* offsets;
    const int32_t* indices;
    uint64_t count;
} RdmaProxyBenchmarkSource;

typedef struct RdmaProxyBenchmarkRouting {
    uint64_t struct_size;
    int32_t num_sources;
    const RdmaProxyBenchmarkSource* sources;
    const int32_t* remote_x3;
    const uint8_t* remote_x4;
    uint64_t remote_count;
    uintptr_t device_r, device_node_offsets, device_x3, device_x4;
} RdmaProxyBenchmarkRouting;

/* Required extension when router_weighted_contributions_enabled is set.
 * Set routing.struct_size to sizeof(RdmaProxyBenchmarkWeightedRouting) and
 * pass &routing to the same installers. This descriptor references host FP32 weights. Each
 * source_weights[i] has sources[i].count entries in expert-list order (NULL is
 * allowed for an empty list). local_weights has num_tokens * top_k entries in
 * the original local token/slot order. Their lifetimes match the corresponding
 * incoming lists and outgoing assignments for the selected installer. */
typedef struct RdmaProxyBenchmarkWeightedRouting {
    RdmaProxyBenchmarkRouting routing;
    const float* source_weights[16];
    const float* local_weights;
} RdmaProxyBenchmarkWeightedRouting;

/* Optional extension of the weighted handoff. Set routing.struct_size
 * to sizeof(RdmaProxyBenchmarkScoreRouting). Each source_slots[i] points to
 * sources[i].count original uint8 top-k slots in the same list order as its
 * weights and indices. NULL is valid for an empty source. The installer's
 * copy or borrow contract for incoming expert lists covers these slots too. */
typedef struct RdmaProxyBenchmarkScoreRouting {
    RdmaProxyBenchmarkWeightedRouting weighted;
    const uint8_t* source_slots[16];
} RdmaProxyBenchmarkScoreRouting;

/* Current source GPU's outgoing route, in host memory. Counts are in elements.
 * node_offsets has num_nodes + 1 entries and ends at packed_count. x3 and x4
 * each contain packed_count entries. r contains num_tokens * top_k expert IDs. */
typedef struct RdmaProxyBenchmarkHostRoute {
    uint64_t struct_size, node_offset_count, packed_count, assignment_count;
    const int32_t* node_offsets;
    const int32_t* x3;
    const uint8_t* x4;
    const int32_t* r;
} RdmaProxyBenchmarkHostRoute;

typedef struct RdmaProxyBenchmarkLocalStaging {
    uint64_t struct_size, epoch, rows;
    const uint8_t* x4;   /* Local-node slice in packed staging-row order. */
    void* staging_event; /* Source GPU event recorded after this epoch's gather. */
} RdmaProxyBenchmarkLocalStaging;

/* One destination GPU's writable exchange slots, in global source-rank order.
 * indices points to num_sources device addresses (each starts at the first
 * int32 index, after any record header). Capacity is in int32 elements. */
typedef struct RdmaProxyBenchmarkDeviceIndices {
    uint32_t struct_size, num_sources;
    uint64_t capacity_per_source;
    const uintptr_t* indices;
} RdmaProxyBenchmarkDeviceIndices;

/* Optional extension for weighted benchmark routes. Pass &device_indices
 * with struct_size set to sizeof(RdmaProxyBenchmarkDeviceWeights) to any
 * direct-index installer. weights points to num_sources writable device FP32
 * addresses in global source order. All index and weight slots are disjoint,
 * have the same element capacity and stay at fixed addresses through shutdown.
 * Publish each live weight prefix with its indices before installation.
 * The allocator must return these slots for ROUTER_ROUTE_WEIGHTS. The host
 * weight views retain their normal CPU scatter and retirement contract. */
typedef struct RdmaProxyBenchmarkDeviceWeights {
    RdmaProxyBenchmarkDeviceIndices device_indices;
    const uintptr_t* weights;
} RdmaProxyBenchmarkDeviceWeights;

/* Size of the device weight descriptor accepted by the direct installers.
 * Older libraries without this symbol support the base index descriptor. */
RDMA_PROXY_C_API uint32_t rdma_proxy_benchmark_device_weights_descriptor_size(void);

typedef struct RdmaProxyBenchmarkConfig {
    uint64_t struct_size, num_tokens, router_seed, completion_timeout_ms;
    int32_t cuda_device_id, node_rank, local_gpu_index, num_gpus_per_node, num_nodes;
    int32_t rdma_port, gid_index;
    char rdma_device_name[128];
} RdmaProxyBenchmarkConfig;

RDMA_PROXY_C_API int rdma_proxy_benchmark_metadata_enabled(RdmaProxyHandle* handle, int32_t* enabled);
RDMA_PROXY_C_API int rdma_proxy_get_benchmark_routing_config(
    RdmaProxyHandle* handle, RdmaProxyBenchmarkConfig* config);
/* Query separately to preserve the original RdmaProxyBenchmarkConfig layout. */
RDMA_PROXY_C_API int rdma_proxy_get_benchmark_routing_shape(
    RdmaProxyHandle* handle, int32_t* num_experts, int32_t* top_k);
/* All input pointers are borrowed only for this synchronous call. */
RDMA_PROXY_C_API int rdma_proxy_install_benchmark_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing);
/* Supply pinned host lists for direct GPU uploads on CUDA backends.
 * Keep the source offsets, indices and optional source_weights readable and
 * immutable until successful retirement or successful payload proxy shutdown,
 * including after a partial installation failure. All other inputs, including the sources descriptor
 * array, are borrowed only during this call.
 * Serialize benchmark routing control calls on each handle. */
RDMA_PROXY_C_API int rdma_proxy_install_borrowed_benchmark_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing);
/* Same borrow and retirement contract for the incoming expert lists. The
 * outgoing host route is read only during this synchronous call. Set both
 * descriptors' struct_size fields. routing's four device addresses are ignored. */
RDMA_PROXY_C_API int rdma_proxy_install_borrowed_benchmark_host_routing(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route);
/* Borrow both the incoming expert lists and this rank's outgoing node_offsets,
 * x3, x4, r and optional local_weights. Keep them readable and immutable until
 * successful retirement or successful shutdown, including after a partial
 * installation failure. The descriptors and remote_x3/x4 need only survive this call.
 * Serialize queries and control calls with retirement, installation and shutdown.
 * Retiring this installation ends access to the outgoing route and assignments
 * until the next successful install. The host-route installer above retains
 * its call-duration lifetime for the outgoing arrays. */
RDMA_PROXY_C_API int rdma_proxy_install_borrowed_benchmark_route_views(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route);
/* Same host-view lifetime as install_borrowed_benchmark_route_views. For each
 * source, already publish routing->sources[i].count int32 indices (identical
 * to the host list) in the corresponding device slot. Complete incoming DMA
 * and establish owner-GPU visibility before calling. The external allocator
 * must return these exact disjoint slots for ROUTER_A_IDX and keep their
 * addresses stable until successful shutdown. The installer zeros the tails
 * up to the current common length. Retire all CPU/GPU readers on every rank
 * before reusing any slot. The optional RdmaProxyBenchmarkDeviceWeights adds
 * the same contract for FP32 weights. The device descriptor and address arrays
 * need only survive this call. */
RDMA_PROXY_C_API int rdma_proxy_install_borrowed_benchmark_device_indices(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices);
/* Concurrent-compute version with the same buffer ownership and visibility
 * requirements. The local staging gather must also have completed. The live
 * compute extents and route views are available when the call returns. On a
 * refreshed route with early local readiness, prepare_iteration can release
 * this GPU's own gather rows. With a native local-publication binding, installation
 * can request those rows before returning. Prepared local staging can also
 * forward to other GPUs once every receiver on this node has armed the generation.
 * With router_benchmark_early_forward_rdma_enabled and prepared staging/RDMA
 * overlap, installation can start forward writes from the registered original
 * send buffer. Its contents must be ready before install and remain valid
 * through payload completion. Drive run_iteration to retire the transfer and
 * publish rows from remote sources. */
RDMA_PROXY_C_API int rdma_proxy_install_benchmark_device_indices_for_compute(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices);
/* Optional two-phase version for a bound direct compute route. For iteration
 * zero, reserve_benchmark_compute must have succeeded on every rank first.
 * Install after metadata and device indices are visible, even while the staging
 * graph is running. The same borrowed buffer and RDMA source lifetimes apply. Extents can be
 * queried immediately. The matching completion call requires a successful
 * staging wait. It enables local publication and forwarding using the bound
 * stream and scatter slab. Complete empty routes too, before payload preparation.
 * Serialize both calls and check their return values before launching compute. */
RDMA_PROXY_C_API int rdma_proxy_install_benchmark_before_staging(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkRouting* routing,
    const RdmaProxyBenchmarkHostRoute* host_route, const RdmaProxyBenchmarkDeviceIndices* device_indices);
/* Optional handoff before collecting the full route on a bound direct compute
 * path. On the first route, all ranks must finish reservation and warmup. On
 * later routes retire the prior readers on all ranks first. For
 * prepared local forwarding with complete-round scheduling, this releases
 * the copy producer. The submitter observes staging_event and participates in
 * the configured batch-start handshake. Other scheduling modes use their usual
 * release. Supply epoch = iteration + 1 and the same immutable local x4 slice
 * later passed to install_benchmark_before_staging. Keep x4 and the current
 * event recording alive through retirement or confirmed shutdown. Serialize
 * the calls and tear down a partially submitted generation on failure. When
 * rme2_submit_with_local_forwarding owns the request, collect its batched route
 * views or full wait before installation, and join it before destroying handle. */
RDMA_PROXY_C_API int rdma_proxy_start_benchmark_local_forwarding(
    RdmaProxyHandle* handle, uint64_t iteration, const RdmaProxyBenchmarkLocalStaging* staging);
RDMA_PROXY_C_API int rdma_proxy_complete_benchmark_staging(RdmaProxyHandle* handle, uint64_t iteration);
/* Call after run_iteration and any external consumers of this iteration have
 * completed. Drains the remaining native readers. Every rank must retire
 * before the next exchange can overwrite the records. */
RDMA_PROXY_C_API int rdma_proxy_retire_borrowed_benchmark_routing(RdmaProxyHandle* handle, uint64_t iteration);
/* Query after initialization. To use the peer exchange, agree on support across
 * all 16 ranks and capture the metadata graph with its local launch barrier.
 * After retiring iteration i-1, exchange the marker for i (i > 0) exactly once
 * before submitting the graph. The call confirms the same-index peer's arrival.
 * The launch barrier must precede any writes to the reused records. Serialize
 * with payload iteration control and shutdown. A wire error requires teardown. */
RDMA_PROXY_C_API int rdma_proxy_benchmark_metadata_reuse_available(RdmaProxyHandle* handle, int32_t* available);
RDMA_PROXY_C_API int rdma_proxy_exchange_benchmark_metadata_reuse(RdmaProxyHandle* handle, uint64_t iteration);
/* Same peer marker and local graph launch barrier as above. Also accepts
 * iteration 0 after all ranks reserve compute and finish startup. For every
 * iteration, call once after route generation and before submitting any
 * staging or graph work. Retire the route after its last forward, backward
 * and external readers complete, before any rank can reuse its storage. */
RDMA_PROXY_C_API int rdma_proxy_exchange_benchmark_metadata_ready(RdmaProxyHandle* handle, uint64_t iteration);
/* Local, read-only readiness check after retiring this rank's previous readers.
 * With collective admission include any failure in the all-rank forward vote.
 * Only unanimous success permits submission without the peer marker or local
 * launch barrier. A rejected vote consumes no iteration. Fixed-order callers
 * instead rely on setup or retirement before the previous completion and must
 * abort on local failure. Agree on the protocol before graph capture. */
RDMA_PROXY_C_API int rdma_proxy_check_benchmark_metadata_ready(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_get_routing_extents(
    RdmaProxyHandle* handle, uint64_t* indices_per_source, uint64_t* table_rows);

/* On a refreshed, nonempty Hopper route with split publication (multi-buffer
 * or pooled), reset the gather prefix and enqueue a wait on compute_stream.
 * Set armed to 1 on success or 0 when ordinary prepare_iteration is required. Call once after
 * install and before scatter configuration/prepare. The embedder must have
 * retired the previous GPU readers. On failure after arming, cancel before
 * joining the polling kernel. A cancelled iteration is only valid for teardown. */
RDMA_PROXY_C_API int rdma_proxy_prepare_early_up(RdmaProxyHandle* handle, uint64_t iteration,
    uintptr_t compute_stream, int32_t* armed);
/* Optional after armed=1 and registration of this route's scatter destinations.
 * Starts the gather scheduler and requests local publication. With prepared
 * local staging, this also arms this GPU for same-node forwarding. May overlap
 * GPU launch. Return maps may start afterwards. Call prepare_iteration/run_iteration
 * to prepare returns and advance RDMA transport. Serialize these host control
 * calls. Repeating this request before full preparation is idempotent. */
RDMA_PROXY_C_API int rdma_proxy_prepare_local_publication(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_cancel_early_up(RdmaProxyHandle* handle, uint64_t iteration);

/* Opt into local publication from refreshed direct benchmark route installation.
 * Bind after initialization, before the next install, on an idle handle. A null
 * scatter config with zero bytes selects up-only execution. Otherwise pass the
 * full aligned slab address in scatter_addresses and its allocation size. The
 * installed route supplies routes. Source pairs/output bases are copied. Keep
 * the stream, slab, counts, inverse and underlying output buffers alive through
 * GPU/native retirement. Replace the binding only after retirement or when an
 * installed route reports NEEDS_STORAGE. Rebinding that route retries publication.
 * Serialize binding, installation and status queries on the embedding thread. */
RDMA_PROXY_C_API int rdma_proxy_bind_native_local_publication(
    RdmaProxyHandle* handle, uintptr_t compute_stream, const RdmaProxyCpuScatterConfig* scatter,
    size_t slab_bytes);
enum {
    RDMA_PROXY_LOCAL_INACTIVE = 0,
    RDMA_PROXY_LOCAL_REQUESTED = 1,
    RDMA_PROXY_LOCAL_NEEDS_STORAGE = 2,
    RDMA_PROXY_LOCAL_UNBOUND = 3
};
/* Before allocating storage, query iteration zero. UNBOUND indicates an eligible
 * configuration. Once bound, INACTIVE indicates a synchronous or empty route.
 * REQUESTED includes the current prefix reset and wait on the bound compute
 * stream. Do not repeat prepare_early_up, scatter configuration or local request.
 * Cancel before joining a polling kernel after a failure. */
RDMA_PROXY_C_API int rdma_proxy_get_native_local_publication(
    RdmaProxyHandle* handle, uint64_t iteration, int32_t* state);

/* Finite-run iteration control for embedding runtimes that own the main loop.
 * In the embedded MoE API this returns the configured per-rank num_forward_calls. */
RDMA_PROXY_C_API int rdma_proxy_get_num_iterations(
    RdmaProxyHandle* handle,
    uint64_t* num_iterations);
/*
 * Prepare the gather and return state for one iteration. The gather prefix
 * reset is visible on the configured GPU before return. If local publication
 * already started, preserve its published prefix. An embedding runtime can
 * launch a readiness-gated kernel and drive rdma_proxy_run_iteration from
 * another host thread.
 */
RDMA_PROXY_C_API int rdma_proxy_prepare_iteration(
    RdmaProxyHandle* handle,
    uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_run_iteration(
    RdmaProxyHandle* handle,
    uint64_t iteration);

/* Two-phase alternative to run_iteration for an external final consumer.
 * run_iteration_payload returns after transport, reverse-RDMA markers and any
 * required receive visibility flush. It keeps the iteration prepared and its
 * buffers live. After joining the consumer's GPU work, call complete_iteration
 * on the same generation to enter iteration_done and advance the handle.
 * Serialize the two calls. A failed consumer requires teardown without sending
 * iteration_done. Do not mix the one- and two-phase calls for an iteration. */
RDMA_PROXY_C_API int rdma_proxy_run_iteration_payload(RdmaProxyHandle* handle, uint64_t iteration);
/* With router_backward_dispatch_enabled, join forward GPU consumers and call
 * complete_forward. Keep the route installed. After staging the local output
 * gradients, prepare_backward resets readiness and joins all proxies at
 * backward_start. Run the backward payload concurrently with the pooled
 * gradient GEMM. Join both before complete_iteration or buffer reuse. */
RDMA_PROXY_C_API int rdma_proxy_complete_forward(RdmaProxyHandle* handle, uint64_t iteration);
/* Optional training control v1. Negotiate availability on ALL ranks at setup.
 * One node uses the shared vote slots alone. Two nodes also exchange the
 * ballot with the same-index remote GPU before publishing the local slot.
 * Forward-only sessions can request the same vote storage with router_call_agreement_enabled.
 * Use FORWARD and CLOSE for call admission, then complete_iteration after forward GPU consumers.
 * Saved-forward and backward requests in this mode are reported through DIAGNOSE.
 * Enter one vote per attempted API call, including rejected calls and close,
 * except for fixed-order forwards and scheduled backwards with epoch receivers.
 * operation counts accepted API calls. generation names the forward or saved
 * context. FINISH_SAVED joins forward_done after the last CUDA reader, even
 * when saving failed; it uses the native transport epoch instead of operation.
 * A zero return reports a collective decision in decision. DIAGNOSE requests
 * collective error reporting; a failed save requires teardown. A negative
 * return indicates a broken protocol/transport and requires teardown. */
enum RdmaProxyTrainingCall {
    RDMA_PROXY_TRAINING_FORWARD = 1, RDMA_PROXY_TRAINING_SAVED_FORWARD = 2,
    RDMA_PROXY_TRAINING_BACKWARD = 3, RDMA_PROXY_TRAINING_CLOSE = 4,
    RDMA_PROXY_TRAINING_FINISH_SAVED = 5
};
enum RdmaProxyTrainingDecision {
    RDMA_PROXY_TRAINING_PROCEED = 0, RDMA_PROXY_TRAINING_CLOSE_ALL = 1,
    RDMA_PROXY_TRAINING_DIAGNOSE = 2
};
RDMA_PROXY_C_API int rdma_proxy_training_vote_available(RdmaProxyHandle* handle, int32_t* available);
/* Optional for prepared, complete-round benchmark sessions. Call once on all
 * ranks after reserving compute, then collectively confirm success before route
 * zero. Retain every forward_done and iteration_done. Payloads skip the start
 * handshake. All callers must guarantee the same valid sequence of operations
 * and saved IDs. For delayed backward, prepare receivers, join local staging,
 * resolve with accepted=1 and dispatch without a vote. Errors are terminal. */
RDMA_PROXY_C_API int rdma_proxy_enable_epoch_receivers(RdmaProxyHandle* handle);
RDMA_PROXY_C_API int rdma_proxy_training_vote(RdmaProxyHandle* handle, uint32_t call, uint64_t operation,
                                              uint64_t generation, int32_t failed, int32_t* decision);
/* With router_delayed_backward_enabled, call begin_training_forward before
 * installing the route. Use save=1 to retain the live host route and committed
 * pooled gather. After all GPU readers join and complete_forward returns, call
 * release_forward to release the payload buffers and advance the forward count.
 * Retire borrowed exchange views before selecting a context. All ranks select
 * the same forward number, then use that number for every backward phase through
 * complete_iteration. Each dispatch and return uses a fresh transport epoch. */
RDMA_PROXY_C_API int rdma_proxy_begin_training_forward(RdmaProxyHandle* handle, uint64_t iteration, int32_t save);
/* Optional fixed-order delayed training. All ranks must agree at setup on
 * the same valid calls, save flags and IDs. After run_iteration_payload and
 * all external readers (including capture), call once before FINISH_SAVED
 * or complete_forward. Locally preserves the backward route if requested
 * and retires borrowed exchange storage. Still join forward_done and call
 * release_forward before the next operation. A failure requires teardown. */
RDMA_PROXY_C_API int rdma_proxy_retire_training_forward_routing(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_release_forward(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_activate_saved_forward(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_prepare_backward(RdmaProxyHandle* handle, uint64_t iteration, uint64_t* table_rows);
/* Optional delayed-training alternative to activate_saved_forward + prepare_backward.
 * Negotiate on all ranks. Prepare selects the saved ID and arms local receives
 * without a barrier or dispatch. operation is the accepted call count. Only
 * vote success after preparation. Unless epoch receivers were enabled as
 * described above, collectively agree on BACKWARD, operation
 * and iteration (training_vote or equivalent). Resolve each successful
 * preparation once, with accepted=0 on rejection or close to retain the saved
 * context, or accepted=1 after unanimous success and local gradient staging.
 * With epoch receivers, acceptance can immediately start local NVLink copies.
 * Keep staged gradients and receive storage live through payload completion
 * or shutdown. Only after acceptance launch the GEMM and run_backward_payload
 * once, which starts outbound RDMA and joins forwarding. Tear down on a broken
 * collective. Neither of these calls performs inter-rank synchronization. */
RDMA_PROXY_C_API int rdma_proxy_prepare_backward_receivers(
    RdmaProxyHandle* handle, uint64_t iteration, uint64_t operation, uint64_t* table_rows);
RDMA_PROXY_C_API int rdma_proxy_resolve_backward_receivers(RdmaProxyHandle* handle, uint64_t iteration, int32_t accepted);
RDMA_PROXY_C_API int rdma_proxy_run_backward_payload(RdmaProxyHandle* handle, uint64_t iteration);

/* Optional, rank-local CUDA operation after activation backward. All pointers
 * refer to the current device. The caller retains the arrays through stream
 * completion, including on a partial launch failure. The descriptor is copied.
 * Scores start after each source's dX payload. score_stride counts FP32 elements
 * between sources, including the intervening payload. Only the score rows are
 * cleared. For zero routes the four input pointers may be null.
 *
 * Each packed route has one unique (source, compact row, original slot).
 * Codes use the forward scatter encoding. Column zero of scatter_addresses
 * gives the first tile's byte address, relative to output_bases[source]. */
typedef struct RdmaProxyScoreGradients {
    uint64_t struct_size;
    uint64_t routes, num_sources, capacity, top_k, score_stride;
    uint64_t address_columns, tile_bytes, partial_columns;
    const uint16_t* codes;
    const uint64_t* scatter_addresses;
    const uint64_t* output_bases;
    const float* partials; /* contiguous [routes, partial_columns] */
    float* scores;         /* [num_sources, capacity, top_k], contiguous per source */
} RdmaProxyScoreGradients;
RDMA_PROXY_C_API int rdma_proxy_launch_score_gradients(
    const RdmaProxyScoreGradients* gradients, uintptr_t cuda_stream);

/* With router_backward_combine_enabled, start a second per-group return on the
 * current route after run_backward_payload. All forward readers must have joined
 * and the additive scatter destinations must be zero. Start resets and arms
 * the registered prefixes before the embedder launches the input-gradient GEMM
 * and local combine. Finish progresses reverse RDMA and joins NVLink returns
 * and GPU-visible writes. Join token-order combine and any readers before
 * complete_iteration. All arguments use the logical iteration number. */
RDMA_PROXY_C_API int rdma_proxy_start_backward_returns(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_finish_backward_returns(RdmaProxyHandle* handle, uint64_t iteration);
RDMA_PROXY_C_API int rdma_proxy_complete_iteration(RdmaProxyHandle* handle, uint64_t iteration);
/* Optional forward-only alternative to complete_iteration followed by
 * retire_borrowed_benchmark_routing. All ranks must select this protocol at
 * setup and follow the same call order. After run_iteration_payload, join all
 * external readers before calling. Drains this rank's borrowed route before
 * publishing iteration_done. Success advances the handle and permits the next
 * metadata exchange without a separate reuse barrier. On failure, tear down
 * without reusing the buffers. */
RDMA_PROXY_C_API int rdma_proxy_complete_iteration_with_retirement(RdmaProxyHandle* handle, uint64_t iteration);
/* Report whether iteration_done includes a barrier across this node's local ranks. */
RDMA_PROXY_C_API int rdma_proxy_local_iteration_done_enabled(RdmaProxyHandle* handle, int32_t* enabled);

/* GPU-event timing for readiness-gated computation launched by the embedder. */
RDMA_PROXY_C_API int rdma_proxy_record_computation_end(
    RdmaProxyHandle* handle,
    uint64_t iteration,
    uintptr_t cuda_stream);
RDMA_PROXY_C_API int rdma_proxy_get_computation_elapsed_ms(
    RdmaProxyHandle* handle,
    uint64_t iteration,
    float* elapsed_ms);
RDMA_PROXY_C_API int rdma_proxy_get_computation_num_tokens(
    RdmaProxyHandle* handle,
    uint64_t* num_tokens);
/* Query length with counts=NULL, capacity=0; otherwise copy all local expert
 * counts in scheduler expert order. Counts exclude A_idx capacity padding. */
RDMA_PROXY_C_API int rdma_proxy_get_computation_expert_counts(
    RdmaProxyHandle* handle, uint64_t* counts, uint64_t capacity,
    uint64_t* num_experts);
/* Installed routing masks in this GPU's full staging (local source_node) or RDMA
 * receive (remote source_node) row order. Bit g means computing GPU g uses row.
 * Query length with masks=NULL, capacity=0; populated rows exclude capacity tails.
 * For dynamic routing, query after installing the desired generation. */
RDMA_PROXY_C_API int rdma_proxy_get_intra_node_source_masks(
    RdmaProxyHandle* handle, int32_t source_node, uint8_t* masks,
    uint64_t capacity, uint64_t* count);
/* Build the combine kernel's row table on the calling CPU thread after dynamic
 * routing installation and before preparing that payload iteration. source_nodes
 * lists distinct source-node IDs in kernel domain order; capacity is num_tokens.
 * rows is contiguous host int32[num_nodes * gpus_per_node][num_nodes * capacity + 2].
 * row_elements must equal the number of int32 elements in that shape.
 * Row (domain, gpu) maps input slots to compact row ordinals, with -1 for absent
 * contributions, unused capacity and other domains. Its final two elements give
 * this GPU's compact row count and this domain's live row count, respectively.
 * domain_counts receives num_nodes live row counts in source_nodes order.
 * Arrays must not overlap. All pointers are borrowed only for this synchronous call. */
RDMA_PROXY_C_API int rdma_proxy_build_intra_node_combine_rows(
    RdmaProxyHandle* handle, const int32_t* source_nodes, uint64_t num_nodes,
    uint64_t capacity, int32_t* rows, uint64_t row_elements, uint64_t* domain_counts);
RDMA_PROXY_C_API int rdma_proxy_finish(RdmaProxyHandle* handle);

/* This source GPU's original token IDs in outgoing x3 order for a destination
 * node, including the local staging domain. Query with indices=NULL, capacity=0.
 * num_tokens is the full original input size, including tokens absent from x3.
 * Routing is immutable after initialization in this benchmark. */
RDMA_PROXY_C_API int rdma_proxy_get_outgoing_token_indices(
    RdmaProxyHandle* handle, int32_t destination_node, uint64_t* indices,
    uint64_t capacity, uint64_t* count, uint64_t* num_tokens);
/* Build the final combine kernel's original-token row table after installing a
 * dynamic route and before preparing its payload iteration. destination_nodes
 * lists distinct node IDs in kernel input order. num_tokens is the configured
 * source token count. rows is contiguous host int32[num_nodes][num_tokens + 2],
 * with row_elements equal to the total number of int32 elements. Row d maps
 * each original token to its ordinal in outgoing x3 for destination_nodes[d],
 * or -1 if absent. Its final two elements are the x3 length and zero.
 * Arrays must not overlap. All pointers are borrowed only for this synchronous call. */
RDMA_PROXY_C_API int rdma_proxy_build_inter_node_combine_rows(
    RdmaProxyHandle* handle, const int32_t* destination_nodes, uint64_t num_nodes,
    uint64_t num_tokens, int32_t* rows, uint64_t row_elements);

/* Reverse RDMA: caller owns the stable tiled source/destination GPU storage.
 * Empty buffers still supply a non-null one-element allocation for registration.
 * Setup is collective among same-index GPUs across nodes, before iterations.
 * Source rows are incoming remote x3 rows; destination rows are outgoing x3 rows.
 * Layout is [width/tile_n, rows, tile_n], packed independently per peer.
 * The returned device address aliases a native-owned mapped pinned int32 flag.
 * After all CTA stores for groups [0,N), GPU must system-release store N there.
 * prepare_iteration resets it; run_iteration waits for all outgoing and incoming
 * return group markers, including GPUDirect receive visibility, before returning.
 * Keep GPU storage alive until shutdown. Join all GPU writers before shutdown.
 * Existing QP workers send returns after their current forward task finishes.
 */
typedef struct RdmaProxyNetworkReturnBuffer {
    int32_t peer;
    uintptr_t source;
    uintptr_t destination;
    uint64_t source_rows;
    uint64_t destination_rows;
} RdmaProxyNetworkReturnBuffer;
RDMA_PROXY_C_API int rdma_proxy_get_rdma_return_receive_rows(
    RdmaProxyHandle* handle, int32_t peer, uint64_t* rows);
/* Opt in before configuring return copies/MRs. Each backing allocation then
 * includes a trailing [token_capacity, top_k] FP32 backward score buffer. */
RDMA_PROXY_C_API int rdma_proxy_enable_score_returns(RdmaProxyHandle* handle);

/* In dynamic mode both descriptor row fields are the registered capacity
 * (num_tokens); buffer addresses stay fixed. Current routing supplies the
 * valid send/receive lengths and the packed tile strides per iteration. */
RDMA_PROXY_C_API int rdma_proxy_configure_rdma_returns(
    RdmaProxyHandle* handle, const RdmaProxyNetworkReturnBuffer* buffers, uint64_t count,
    uint64_t width, uint64_t tile_n, uint64_t group_tiles, uint64_t element_bytes,
    uint64_t chunk_bytes, uint64_t timeout_ms, uintptr_t* mapped_device_prefix);
/* Optional local consumer, enabled after configuring RDMA returns and before iteration zero.
 * Both borrowed int32 addresses live until shutdown. The pinned host value counts groups
 * queued for publication. A system acquire of the separate HBM value N permits reading
 * groups [0,N) from every remote peer, with GPUDirect visibility to the owning GPU.
 * Each return epoch resets both to zero. Enqueue the consumer after recording this epoch's
 * local combine event, wait on that event in the consumer stream, and provide cancellation
 * if transport fails. Join the consumer before buffer reuse, epoch reset or shutdown. */
RDMA_PROXY_C_API int rdma_proxy_enable_rdma_return_receive_publication(
    RdmaProxyHandle* handle, uintptr_t* host_address, uintptr_t* device_address);
/* Optional post-iteration SHA256 transport check; same-index peers call in rank order. */
RDMA_PROXY_C_API int rdma_proxy_check_rdma_return(
    RdmaProxyHandle* handle, int32_t peer, const char* sent_sha256, const char* received_sha256);

/* Configure once after initialization, before the first prepare_iteration.
 * The proxy owns the mapped flag. Finish GPU writes before shutdown/destroy.
 * prepare_iteration resets/arms it; the notification receiver polls it.
 * Times are CPU detection microseconds since iteration preparation, including
 * up computation and host launch/compilation delays, not GPU timestamps.
 * read waits for the final prefix; capacity must hold up to final_groups entries.
 * With backward combine enabled, read this forward trace before start_backward_returns.
 */
RDMA_PROXY_C_API int rdma_proxy_configure_down_ready_trace(
    RdmaProxyHandle* handle, int32_t final_groups, uintptr_t* device_address);
RDMA_PROXY_C_API int rdma_proxy_read_down_ready_trace(
    RdmaProxyHandle* handle, uint64_t iteration, int32_t* groups,
    double* times_us, uint64_t capacity, uint64_t* count);

typedef struct RdmaProxyReturnCopy {
    uintptr_t source;
    uintptr_t destination;
    uint64_t capacity_bytes; /* Minimum of source and destination capacities. */
    uint64_t row_index;      /* Index into host_valid_rows. */
    int32_t peer;            /* Same-node destination GPU index; batches group by peer. */
} RdmaProxyReturnCopy;

/* Configure after down-ready trace, before the first iteration. Pointers/events
 * are borrowed until shutdown. host_valid_rows must be pinned host int64 storage,
 * updated on the compute stream BEFORE down GEMM. tile_n=0 means row-major.
 * All destination buffers use the same packed layout/count as their sources.
 * read_down_ready_trace additionally waits for outgoing returns when configured;
 * the embedder must also coordinate incoming completion across local ranks.
 */
RDMA_PROXY_C_API int rdma_proxy_configure_return_copies(
    RdmaProxyHandle* handle, const RdmaProxyReturnCopy* copies, uint64_t count,
    const int64_t* host_valid_rows, uint64_t row_count, uint64_t width,
    uint64_t tile_n, uint64_t group_tiles, uint64_t element_bytes,
    int32_t per_group, uintptr_t down_done_event);
/* Call after recording this iteration's down_done_event, never before. */
RDMA_PROXY_C_API int rdma_proxy_arm_return_copies(RdmaProxyHandle* handle, uint64_t iteration);

/* CPU DRAM readiness snapshot, enabled by nvlink_return_completion_notifications_enabled.
 * prefix=N means groups [0,N) arrived from every other local GPU and this
 * GPU's retained outputs are ready for those groups. No final
 * reduction or reverse RDMA is implied. Query during the matching forward return.
 * With the feature enabled, read_down_ready_trace also waits for incoming
 * notifications to be consumed and outgoing notifications to be dispatched
 * and consumed by their destinations.
 */
RDMA_PROXY_C_API int rdma_proxy_get_return_ready_prefix(
    RdmaProxyHandle* handle, uint64_t iteration, int32_t* prefix);

/* Available after configure_down_ready_trace with
 * nvlink_return_ready_gpu_publication_enabled=true. Borrowed int32 flags:
 * host_address is pinned CPU memory, device_address is separate GPU HBM.
 * Host reads must be atomic/acquire; GPU consumers must use a suitable
 * acquire polling protocol. Neither address may be modified by the embedder.
 * The host value denotes enqueued publication; the device update is async.
 * prepare_iteration resets both flags to zero and completes the GPU reset
 * before returning; read_down_ready_trace waits for final GPU publication.
 * Finish all GPU consumers before the next preparation or shutdown. Both
 * addresses remain stable until shutdown, when their allocations are freed.
 */
RDMA_PROXY_C_API int rdma_proxy_get_return_ready_publication(
    RdmaProxyHandle* handle, uintptr_t* host_address, uintptr_t* device_address);

RDMA_PROXY_C_API int rdma_proxy_shutdown(RdmaProxyHandle* handle);
RDMA_PROXY_C_API void rdma_proxy_destroy(RdmaProxyHandle* handle);

/* Convenience entry point equivalent to create/initialize/run/shutdown/destroy. */
RDMA_PROXY_C_API int rdma_proxy_run_argv(
    int argc,
    const char* const* argv);

/*
 * Returns the most recent error for the calling thread. The pointer remains
 * valid until the next C API call on that thread.
 */
RDMA_PROXY_C_API const char* rdma_proxy_last_error(void);

#ifdef __cplusplus
}
#endif
