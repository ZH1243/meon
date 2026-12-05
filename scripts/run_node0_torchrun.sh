#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "${script_dir}/.." && pwd)"
source "${script_dir}/torchrun_common.sh"

"${torchrun_bin}" \
    --nnodes=2 \
    --nproc_per_node="${nproc_per_node}" \
    --node_rank=0 \
    --master_addr="${master_addr}" \
    --master_port="${master_port}" \
    --max_restarts=0 \
    "${project_dir}/python/rdma_proxy_worker.py" \
    --library="${build_dir}/librdma_cpu_proxy.so" \
    --cuda-device-map="${cuda_device_map}" \
    --rdma-device-map="${rdma_device_map}" \
    --listen-port-base=18515 \
    --config "${RDMA_PROXY_CONFIG:-${project_dir}/config/node0_config.json}" \
    --node_rank=0 \
    "${two_node_args[@]}" \
    "${site_args[@]}" \
    "$@"
