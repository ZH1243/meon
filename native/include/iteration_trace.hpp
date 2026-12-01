#pragma once

#include <cstdint>
#if RDMA_PROXY_HAVE_CUDA
#include <nvtx3/nvToolsExt.h>
#endif

namespace rdma_proxy {

#if RDMA_PROXY_HAVE_CUDA
inline nvtxEventAttributes_t iteration_event_attributes(const char* label, uint64_t iteration) {
    nvtxEventAttributes_t event{};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = label;
    event.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    event.payload.ullValue = iteration;
    return event;
}
#endif

inline void mark_iteration(const char* label, uint64_t iteration) {
#if RDMA_PROXY_HAVE_CUDA
    const auto event = iteration_event_attributes(label, iteration);
    nvtxMarkEx(&event);
#else
    (void)label;
    (void)iteration;
#endif
}

}  // namespace rdma_proxy
