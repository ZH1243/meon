#pragma once
#include "metadata_qp.hpp"
#include "two_node_layout.hpp"
#include <memory>
#include <sstream>

namespace rme2 {
struct MetadataEndpoint {
    rdma_proxy::PeerConnectionInfo host;
    rdma_proxy::MemoryRegionInfo indices{};
    bool direct_weights = false;

    std::string serialize() const {
        const auto legacy = rdma_proxy::serialize_peer_info(host);
        if (!indices.addr) return legacy;
        std::ostringstream out;
        out << (direct_weights ? "rme2_device_indices_weights_v1 " : "rme2_device_indices_v1 ")
            << indices.addr << ' ' << indices.rkey
            << ' ' << indices.length << '\n' << legacy;
        return out.str();
    }

    static MetadataEndpoint parse(const std::string& descriptor, size_t expected_device_bytes, bool direct_weights = false) {
        MetadataEndpoint endpoint;
        if (!expected_device_bytes) {
            // The legacy parser rejects the non-numeric direct-mode prefix.
            endpoint.host = rdma_proxy::deserialize_peer_info(descriptor);
            return endpoint;
        }
        const auto newline = descriptor.find('\n');
        const auto fields = descriptor.substr(0, newline);
        std::istringstream header(fields);
        auto& mr = endpoint.indices;
        std::string version, extra;
        if (newline == std::string::npos || fields.find('-') != std::string::npos
            || !(header >> version >> mr.addr >> mr.rkey >> mr.length)
            || version != (direct_weights ? "rme2_device_indices_weights_v1" : "rme2_device_indices_v1")
            || (header >> extra) || !mr.addr
            || mr.addr % alignof(int32_t) || mr.length != expected_device_bytes
            || mr.addr > std::numeric_limits<uint64_t>::max() - mr.length)
            throw std::runtime_error("invalid or incompatible RDMA device index descriptor");
        endpoint.host = rdma_proxy::deserialize_peer_info(descriptor.substr(newline + 1));
        endpoint.direct_weights = direct_weights;
        const auto& host_mr = endpoint.host.recv_buffer;
        if (host_mr.addr > std::numeric_limits<uint64_t>::max() - host_mr.length ||
            (mr.addr < host_mr.addr + host_mr.length && host_mr.addr < mr.addr + mr.length))
            throw std::runtime_error("overlapping or invalid RDMA receive regions");
        return endpoint;
    }
};

inline std::array<MetadataQp::WritePrefix, 2> device_route_writes(uint64_t send_arena,
        const rdma_proxy::MemoryRegionInfo& receive_slots, int node, int source, int capacity, int count,
        bool weighted, bool direct_weights, bool slots = false, two::Geometry geometry = {}) {
    if (!receive_slots.addr || !count) return {};
    const auto record = two::record_offset((1 - node) * gpus + source, capacity, weighted, slots, geometry);
    const auto values = (record + geometry.expert_words()) * sizeof(int32_t);
    const auto destination = two::remote_indices_offset(source, capacity) * sizeof(int32_t);
    const auto bytes = uint32_t(size_t(count) * sizeof(int32_t));
    std::array<MetadataQp::WritePrefix, 2> writes{};
    writes[0] = {send_arena + values, receive_slots.addr + destination, receive_slots.rkey, bytes};
    if (direct_weights) {
        const auto weights = two::device_weights_offset(source, capacity, false) * sizeof(float);
        writes[1] = {send_arena + values + bytes, receive_slots.addr + weights, receive_slots.rkey, bytes};
    }
    return writes;
}

// Control descriptors travel through Gloo during setup only. No TCP metadata
// payload or host-staged send buffer is used by this transport.
struct MetadataRdma {
    std::unique_ptr<rdma_proxy::RdmaContext> context;
    std::unique_ptr<MetadataQp> qp;
    rdma_proxy::MemoryRegionInfo send_mr{}, receive_mr{}, remote{};
    rdma_proxy::MemoryRegionInfo device_mr{}, peer_device_mr{};
    std::vector<rdma_proxy::Completion> completions;
    two::Geometry geometry;
    int node, gpu, capacity;
    bool weighted, direct_weights, slots;
    bool connected = false;

    MetadataRdma(int n, int g, int cap, const char* device, int port, int gid,
                 void* hbm, void* dram, void* device_slots, bool with_weights, bool mirror_weights, bool with_slots = false,
                 two::Geometry shape = {})
        : geometry(shape), node(n), gpu(g), capacity(cap), weighted(with_weights), direct_weights(mirror_weights), slots(with_slots) {
        rdma_proxy::ProxyConfig config;
        config.node_rank = node; config.num_nodes = 2; config.local_gpu_index = gpu;
        config.rdma_device_name = device; config.rdma_port = port; config.gid_index = gid;
        // Eight sources can each need two GPU writes and one host record,
        // followed by one x3/x4 record (25 outstanding send WRs).
        config.send_queue_depth = 32; config.recv_queue_depth = 32; config.cq_depth = 64;
        context = std::make_unique<rdma_proxy::RdmaContext>(config);
        context->initialize();
        const auto bytes = two::words(capacity, weighted, slots, geometry) * sizeof(int32_t);
        send_mr = context->register_memory(hbm, bytes, "metadata relay HBM");
        receive_mr = context->register_memory(dram, bytes, "metadata receive DRAM");
        if (device_slots)
            device_mr = context->register_memory(device_slots,
                two::remote_slot_bytes(capacity, direct_weights), "metadata receive routing HBM");
        qp = std::make_unique<MetadataQp>(*context, config);
        completions.reserve(16);
    }
    std::string descriptor() const {
        rdma_proxy::PeerConnectionInfo info;
        info.node_rank = node; info.gpu_index = gpu; info.recv_buffer = receive_mr;
        info.qps.push_back(qp->local_info());
        return MetadataEndpoint{info, device_mr, direct_weights}.serialize();
    }
    void connect(const std::string& descriptor) {
        if (connected) throw std::runtime_error("RDMA already connected");
        const auto endpoint = MetadataEndpoint::parse(descriptor, device_mr.length, direct_weights);
        const auto& info = endpoint.host;
        if (info.node_rank != 1 - node || info.gpu_index != gpu || info.qps.size() != 1 ||
            !info.recv_buffer.addr || info.recv_buffer.length != receive_mr.length)
            throw std::runtime_error("RDMA peer topology/arena mismatch");
        remote = info.recv_buffer;
        peer_device_mr = endpoint.indices;
        qp->connect(info.qps.front());
        for (int s = 0; s < two::messages; ++s) qp->post_receive(1);
        connected = true;
    }
    void post(uint64_t iteration, int source, int count) {
        const size_t from = two::record_offset((1 - node) * 8 + source, capacity, weighted, slots, geometry) * 4;
        const size_t to = two::record_offset(node * 8 + source, capacity, weighted, slots, geometry) * 4;
        const auto prefixes = device_route_writes(send_mr.addr, peer_device_mr, node, source, capacity, count,
                                                 weighted, direct_weights, slots, geometry);
        qp->post(two::send_id(iteration, source), send_mr.addr + from, send_mr.lkey,
                 remote.addr + to, remote.rkey, uint32_t(two::record_bytes(count, weighted, slots, geometry)), uint32_t(source), prefixes);
    }
    void post_x3_x4(uint64_t iteration, int count) {
        const size_t offset = two::x3_x4_offset(capacity, weighted, slots, geometry) * sizeof(int32_t);
        qp->post(two::send_id(iteration, two::x3_x4_tag), send_mr.addr + offset,
            send_mr.lkey, remote.addr + offset, remote.rkey,
            uint32_t(two::x3_x4_bytes(count)), two::x3_x4_tag);
    }
    // Destroy QP before deregistering its memory; caller destroys transport
    // before freeing either CUDA allocation, including on failure.
    ~MetadataRdma() { qp.reset(); context.reset(); }
};
}
