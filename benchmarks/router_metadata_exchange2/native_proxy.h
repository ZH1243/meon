#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 15; Linux CUDA only. All functions except destroy/error return 0 on success.
 * create/connect/submit/wait/view must be called serially by one host thread.
 * submit queues work; the owned native thread handles readback and installation.
 * Pointers returned by view are borrowed until the next submit or destroy.
 */
typedef struct Rme2Proxy Rme2Proxy;
typedef struct {
    double metadata_launch_barrier_ms;
    double metadata_gpu_ms;
    double metadata_completion_wait_ms;
    double metadata_barrier_wait_ms;
    double exchange_gpu_ms;
    double sender_completion_wait_ms;
    double peer_completion_wait_ms;
    double headers_d2h_ms;
    double payload_d2h_ms;
    double payload_checks_ms;
    double payload_submit_ms;
    double payload_event_record_ms;
    double payload_completion_ms;
    double payload_other_ms;
    double install_ms;
    double native_ms;
    double rdma_post_ms;
    double rdma_poll_ms;
    double rdma_post_recv_ms;
    double rdma_work_complete_ms;
    double local_staging_gpu_ms;
    double local_staging_wait_ms;
    double staging_before_d2h_wait_ms;
    /* Receiver span includes GPU arrival polling and all host stores.
     * wait is the CPU residual after the all-producer gate, before RDMA post. */
    double receiver_gpu_ms;
    double receiver_wait_ms;
    uint64_t received_index_bytes;
    uint64_t peer_received_index_bytes;
    uint64_t header_bytes;
    uint64_t rdma_sent_bytes;
    uint64_t rdma_received_bytes;
    /* x3/x4 payload only (5 bytes/token); RDMA totals above include its header. */
    uint64_t x3_x4_sent_bytes;
    uint64_t x3_x4_received_bytes;
    uint64_t receiver_copy_bytes; /* Exchange directory + eight local records; excludes optional source snapshot. */
    uint64_t payload_copy_bytes;  /* Two-node indices submitted through CUDA D2H APIs. */
} Rme2Stats;
int rme2_abi_version(void);
int rme2_set_batch_payload_copy(Rme2Proxy*, int enabled);
/* Configure before IPC connect/capture for route records. Receiver copies the
 * directory and all eight local records (including self) to mapped host memory.
 * No CPU-submitted D2H; gather always waits on receiver completion on the GPU.
 * Rejects staging-before-D2H ordering. */
int rme2_set_receiver_kernel(Rme2Proxy*, int enabled);
/* Setup-only, after enabling receiver and before connect/capture. Wait on the
 * exchange START event instead of its END event, permitting same-GPU overlap.
 * Concurrent execution is opportunistic; per-record readiness and bounded
 * polling remain required. Default is disabled. */
int rme2_set_receiver_overlap_exchange(Rme2Proxy*, int enabled);
/* Setup-only: gate all local header/payload D2H on local staging completion.
 * Requires a staging graph before submit; exchange publication is unchanged. */
int rme2_set_d2h_after_local_staging(Rme2Proxy*, int enabled);
/* Setup-only: defer gather launch until all local payload D2H completes.
 * Redundant in receiver mode, which always orders gather after the receiver.
 * Mutually exclusive with d2h_after_local_staging; requires a staging graph. */
int rme2_set_local_staging_after_d2h(Rme2Proxy*, int enabled);
/* Two-node setup, after connect and before any capture/submit. Enables skipping
 * x3/x4 payload packing in exchange and returns a borrowed GPU payload pointer
 * with capacity 5*T bytes (header excluded), valid until destroy. Caller must
 * write int32[N] followed by uint8[N] each iteration on the metadata stream,
 * N = remote node slice length, and system-fence stores before completion.
 * Never overwrite until all consumers/sends from the prior iteration finish. */
int rme2_enable_direct_x3_x4(Rme2Proxy*, void** payload, uint64_t* bytes);
/* Optional receiver integration, after connect and before capture or
 * the first submission. device_r points to this GPU's contiguous int32[T,top_k]
 * route table; retain its address until disconnect/destroy and regenerate it
 * only between iterations. The receiver copies it and the submitted local
 * node_offsets/x3/x4 into reusable mapped host storage. */
int rme2_enable_source_snapshot(Rme2Proxy*, const int32_t* device_r);
/* Optional device views. Enable before connecting IPC and any RDMA peers.
 * Local index values alias the completed IPC records. Each remote
 * record also writes its index payload into separate registered GPU storage.
 * rdma_sent_bytes / rdma_received_bytes include both writes in this mode. */
int rme2_enable_device_indices(Rme2Proxy*);
/* Select on every rank before RDMA setup, in place of enable_device_indices.
 * Requires the weighted receiver. The full and metadata waits cover
 * both GPU lists and the pinned host records for the submitted epoch. */
int rme2_enable_device_indices_and_weights(Rme2Proxy*);
/* After connection, returns a stable int32 GPU pointer, capacity in elements.
 * After a successful full or metadata wait, the same epoch's route views give
 * the valid prefix for each source. Caller may then zero its private padding.
 * Drain all consumers on all ranks before another submit or disconnect/destroy.
 * The proxy owns the storage. */
int rme2_device_indices(Rme2Proxy*, int source, void** indices, int* capacity);
/* Corresponding stable FP32 slot for a local or remote global source rank.
 * Same capacity, visibility and retirement contract as rme2_device_indices. */
int rme2_device_weights(Rme2Proxy*, int source, void** weights, int* capacity);
const char* rme2_error(void);
/* Routed variant for one or two nodes. On one node enable the receiver
 * kernel before connect. Supply both weight pointers or neither. Slots require
 * weights. All three buffers contain tokens * top_k entries. */
int rme2_create_with_geometry(int rank, int device, int tokens, const char* name, double timeout,
        int validate, int core, int progressive, int barrier, int nodes, int node,
        int num_experts, int top_k, const float* local_weights, const float* expert_weights,
        const uint8_t* slots, Rme2Proxy** out);
int rme2_create(int rank, int device, int tokens, const char* shm_name,
                double timeout_seconds, int validate_indices, int cpu_core,
                int per_source_readback, int metadata_barrier, int nodes, int node, Rme2Proxy** out);
/* Two-node weighted record format. All participating ranks must select this
 * mode together. Supply distinct, contiguous device FP32 arrays with tokens*8
 * elements in original token/slot order and packed expert-list order. Both
 * addresses stay fixed until destroy. Produce them on the metadata stream
 * before the exchange, and retire the previous epoch before reuse. */
int rme2_create_weighted(int rank, int device, int tokens, const char* shm_name,
                double timeout_seconds, int validate_indices, int cpu_core,
                int per_source_readback, int metadata_barrier, int nodes, int node,
                const float* local_weights, const float* expert_weights, Rme2Proxy** out);
int rme2_create_with_score_slots(int rank, int device, int tokens, const char* shm_name,
                double timeout_seconds, int validate_indices, int cpu_core,
                int per_source_readback, int metadata_barrier, int nodes, int node,
                const float* local_weights, const float* expert_weights, const uint8_t* slots, Rme2Proxy** out);
/* Two-node setup only, before connect/capture/submit. Descriptor is NUL-terminated.
 * init registers relay-owned HBM and final pinned host records once. */
int rme2_rdma_init(Rme2Proxy*, const char* device, int port, int gid,
                   char* descriptor, int descriptor_capacity);
int rme2_rdma_connect(Rme2Proxy*, const char* descriptor);
int rme2_export(Rme2Proxy*, void* handle64);
int rme2_connect(Rme2Proxy*, const void* handles_8_by_64);
int rme2_unlink(Rme2Proxy*);
/* Collectively disconnect, barrier, then destroy: imported mappings must close
 * before any owner frees its IPC arena. */
int rme2_disconnect(Rme2Proxy*);
/* Failure path for embedded owners. Wake/stop the CPU worker and signal the
 * local peers. Does not destroy allocations or close IPC mappings: those can
 * still be referenced by other GPUs after an interrupted collective. */
int rme2_abort(Rme2Proxy*);
/* Setup-only capture on a nondefault stream. The proxy owns the executable;
 * caller owns all captured tensors and must keep them and submission streams
 * alive through final wait/disconnect/destroy. Capture must contain only metadata.
 * After capture, submit schedules metadata, exchange and optional staging on
 * the native worker.
 */
int rme2_capture_begin(Rme2Proxy*, void* cuda_stream);
int rme2_capture_end(Rme2Proxy*, int launch_barrier);
/* Optional setup-only capture of the local token-row gather, separate from
 * metadata capture. Works with Python eager/graph and native metadata launch.
 * By default submit enqueues this graph AFTER the exchange completion event on the same
 * stream. By default CPU readback/RDMA waits only for exchange; the optional
 * d2h_after_local_staging mode gates readback on staging too. Conversely,
 * local_staging_after_d2h defers graph launch until all local D2H completes.
 * Receiver mode always gates staging on receiver completion, on the GPU.
 * wait drains staging in every mode.
 * Caller keeps captured tensors alive through disconnect/destroy. */
int rme2_staging_capture_begin(Rme2Proxy*, void* cuda_stream);
int rme2_staging_capture_end(Rme2Proxy*);
/* Route records require node_offsets/x3/x4. Only the standalone single-node
 * index format ignores them.
 * All input buffers must remain alive and unchanged until wait completes. */
int rme2_submit(Rme2Proxy*, uint64_t iteration, const int32_t* offsets,
                const int32_t* indices, const int32_t* node_offsets,
                const int32_t* x3, const uint8_t* x4, void* cuda_stream);
struct RdmaProxyHandle;
struct RdmaProxyBenchmarkLocalStaging;
typedef int (*Rme2RequestLocalForwarding)(struct RdmaProxyHandle*, uint64_t,
                                          const struct RdmaProxyBenchmarkLocalStaging*);
typedef const char* (*Rme2PayloadLastError)(void);
/* Optional ABI 15 capability. The first epoch can use the same callback after
 * all ranks reserve their payload resources and agree they are ready. */
int rme2_supports_initial_local_forwarding(void);
/* Optional ABI 15 submission for one split epoch. Retire any
 * preceding payload on every rank first. After publishing metadata, the worker
 * calls the native payload request once with epoch - 1 and the recorded staging
 * event. wait_metadata can return independently. A successful benchmark_route_views
 * or full wait confirms the request finished. Serialize other payload handle calls
 * with the request. On failure abort/join the exchange before payload teardown,
 * retaining both libraries, the handle and borrowed storage until readers retire. */
int rme2_submit_with_local_forwarding(Rme2Proxy*, uint64_t iteration, const int32_t* offsets,
                const int32_t* indices, const int32_t* node_offsets,
                const int32_t* x3, const uint8_t* x4, void* cuda_stream,
                struct RdmaProxyHandle* payload, Rme2RequestLocalForwarding request, Rme2PayloadLastError last_error);
int rme2_wait(Rme2Proxy*, Rme2Stats*);
/* Optional wait for the submitted 1-based epoch with a captured
 * staging graph and source snapshot. Opens source_snapshot_view and
 * benchmark_route_views once the host records and owner-GPU indices are visible.
 * Staging can still be writing its destinations. With this wait alone, a
 * successful full rme2_wait is required before consuming those destinations,
 * resubmitting or disconnecting. */
int rme2_wait_metadata(Rme2Proxy*, uint64_t iteration);
/* Same wait, also returning this node's packed x4 slice and the event already
 * recorded after this epoch's staging graph. Initialize struct_size. Readers
 * may consume staged bytes after the event completes. Retire users of the
 * slice and event before the next submit or destroy and collect the full wait. */
int rme2_wait_metadata_local_staging(Rme2Proxy*, uint64_t iteration, struct RdmaProxyBenchmarkLocalStaging*);
/* Optional before the first submit. Mark host metadata publication and entry
 * and successful return of either metadata wait in NVTX. Payloads use the
 * zero-based Meon iteration (the exchange epoch minus one). */
int rme2_enable_metadata_handoff_trace(Rme2Proxy*);
int rme2_view(Rme2Proxy*, int source, const int32_t** offsets,
              const int32_t** indices, int* count);
/* Two-node only: remote same-index source's slice for this node, borrowed
 * through the next submit/destroy, available only after successful wait. */
int rme2_x3_x4_view(Rme2Proxy*, const int32_t** x3, const uint8_t** x4, int* count);
/* This local source's outgoing route after a successful full or metadata wait for the given
 * 1-based iteration. node_offsets has nodes+1 entries. x3/x4 each have
 * node_offsets[nodes] valid entries and R has T*top_k. All four are read-only and
 * borrowed through the next submit or destroy. */
int rme2_source_snapshot_view(Rme2Proxy*, uint64_t iteration, const int32_t** node_offsets,
                              const int32_t** x3, const uint8_t** x4, const int32_t** r);
/* Optional meon handoff using the descriptors in include/rdma_proxy_c_api.h.
 * Enable the source snapshot and call rme2_wait_metadata or rme2_wait successfully
 * for this 1-based iteration.
 * Supply storage for at least nodes*8 sources and initialize both struct_size fields.
 * In weighted mode pass the base member of RdmaProxyBenchmarkWeightedRouting
 * with its full size to receive the pinned incoming and original FP32 weights.
 * On success routing->sources points to the supplied array, in global-rank order.
 * The exchange owns the pointed-to data until the next submit or destroy.
 * On error all caller-owned outputs retain their previous values. */
struct RdmaProxyBenchmarkSource;
struct RdmaProxyBenchmarkRouting;
struct RdmaProxyBenchmarkHostRoute;
int rme2_benchmark_route_views(Rme2Proxy*, uint64_t iteration,
                               struct RdmaProxyBenchmarkSource* sources, int source_capacity,
                               struct RdmaProxyBenchmarkRouting* routing,
                               struct RdmaProxyBenchmarkHostRoute* host_route);
/* Same handoff and lifetime, for proxies created with score slots. Pass the
 * routing base of a full-sized RdmaProxyBenchmarkScoreRouting to receive the
 * pinned uint8 slot views from the live v4 records. */
int rme2_benchmark_score_route_views(Rme2Proxy*, uint64_t iteration,
                                    struct RdmaProxyBenchmarkSource* sources, int source_capacity,
                                    struct RdmaProxyBenchmarkRouting* routing,
                                    struct RdmaProxyBenchmarkHostRoute* host_route);
void rme2_destroy(Rme2Proxy*);
#ifdef __cplusplus
}
#endif
