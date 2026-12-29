#!/usr/bin/env bash
gemm_arch="${RDMA_PROXY_GEMM_ARCH:-auto}"
case "${gemm_arch}" in
    auto|hopper) default_build=build-hopper ;;
    blackwell)
        default_build=build-blackwell
        : "${MASTER_ADDR:?Set MASTER_ADDR to node 0's rendezvous address}"
        : "${PEER_HOST:?Set PEER_HOST to the other node's proxy address}"
        : "${RDMA_GID_INDEX:?Set RDMA_GID_INDEX for this fabric (-1 for no global addressing)}"
        ;;
    *) echo "RDMA_PROXY_GEMM_ARCH must be auto, hopper, or blackwell" >&2; exit 2 ;;
esac
build_dir="${RDMA_PROXY_BUILD_DIR:-${project_dir}/${default_build}}"
torchrun_bin="${TORCHRUN_BIN:-torchrun}"
master_addr="${MASTER_ADDR:-28.59.80.49}"
master_port="${MASTER_PORT:-29500}"
site_args=("--gemm-arch=${gemm_arch}")
default_nproc=8
if [[ -n "${CUDA_DEVICE_MAP:-}" ]]; then
    IFS=',' read -r -a cuda_devices <<< "${CUDA_DEVICE_MAP}"
    default_nproc=${#cuda_devices[@]}
    site_args+=("--cuda-device-map=${CUDA_DEVICE_MAP}")
fi
nproc_per_node="${NPROC_PER_NODE:-${default_nproc}}"
if [[ -n "${RDMA_DEVICE_MAP:-}" ]]; then site_args+=("--rdma-device-map=${RDMA_DEVICE_MAP}"); fi
if [[ -n "${PEER_HOST:-}" ]]; then site_args+=("--peer_host=${PEER_HOST}"); fi
if [[ -n "${RDMA_GID_INDEX:-}" ]]; then site_args+=("--gid_index=${RDMA_GID_INDEX}"); fi
if [[ -n "${RDMA_PORT:-}" ]]; then site_args+=("--rdma_port=${RDMA_PORT}"); fi

two_node_args=()
while IFS= read -r arg; do
    two_node_args+=("${arg}")
done < "${project_dir}/config/two_node_torchrun.args"
