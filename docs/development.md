# Development and validation

Run these blocks in Bash from the root of the meon checkout unless a block specifies another directory. CPU tests exercise routing, protocols and lifecycle logic. Establish GPU numerical correctness on each target architecture before comparing latency.

## Blackwell CUDA 13.0 quick start

This example uses an existing CUDA 13.0 Conda environment, eight visible GPUs per node, and two NICs per GPU. Activate that environment on each participating host, then run the shared setup below in each shell. Adjust the checkout paths and NIC names if they differ between hosts. For a new environment, follow the [CUDA 13 installation recipe](runtime.md#cuda-13-alternative).

```bash
export PROXY_ROOT=/sjtu-aisys-workspace/meon
export QUACK_ROOT=/sjtu-aisys-workspace/quack_for_communication_overlap
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export RDMA_PROXY_BUILD_DIR="$PROXY_ROOT/build-blackwell-cu130"
export QUACK_CACHE_DIR="$CONDA_PREFIX/var/cache/quack"  # optional

export RDMA_PROXY_GEMM_ARCH=blackwell
export CUDA_DEVICE_MAP="0,1,2,3,4,5,6,7"
export RDMA_DEVICE_MAP="mlx5_000+mlx5_001,mlx5_002+mlx5_003,mlx5_004+mlx5_005,mlx5_006+mlx5_007,mlx5_008+mlx5_009,mlx5_010+mlx5_011,mlx5_012+mlx5_013,mlx5_014+mlx5_015"
export RDMA_GID_INDEX=3
export RDMA_PORT=1
cd "$PROXY_ROOT"
```

Build once per build directory. CMake uses the CUDA toolkit and architecture 100 to compile the native library. The launchers use `RDMA_PROXY_BUILD_DIR` to find that library. The GPU map, NIC map, GID and peer addresses take effect at launch.

```bash
cmake -S "$PROXY_ROOT" -B "$RDMA_PROXY_BUILD_DIR" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CUDA_ARCHITECTURES=100 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON
cmake --build "$RDMA_PROXY_BUILD_DIR" -j4
```

**Single-node test.** Run on either host. Rendezvous uses loopback. The proxy skips NIC initialization when there are no peers. This checks projections and the enabled return/combine stages over three iterations.

```bash
MASTER_ADDR=127.0.0.1 bash scripts/run_single_node_torchrun.sh \
  --num_tokens=1024 --num_iterations=3 --check-projections
```

### Weighted single-node test on Blackwell

After the CUDA 13.0 setup and build above, run this on one eight-GPU Blackwell host. Each GPU supplies 20,480 tokens of width 7,168. The up and down GEMMs use 256 × 512 tiles, and the four `--down-bulk-*` options tune the additive `bulk_rows_reduce` store. The worker selects the Blackwell down kernel with ping-pong disabled.

```bash
RDMA_PROXY_GEMM_ARCH=blackwell MASTER_ADDR=127.0.0.1 \
  bash scripts/run_single_node_torchrun.sh \
    --num_iterations=3 --num_tokens=20480 --token_dimension=7168 \
    --nvlink_forward_prepared_batch_chunks=64 \
    --grouped-gemm-m-tile=256 --grouped-gemm-n-tile=512 \
    --grouped-gemm-output-dimension=1536 --grouped-gemm-max-swizzle-size=1 \
    --down-tile-m=256 --down-tile-n=512 --down-cluster-m=2 --down-max-swizzle-size=2 \
    --down-bulk-smem-padding=16 --down-bulk-smem-cols=128 \
    --down-bulk-smem-buffers=1 --down-bulk-store-warps=4 \
    --down-sm-count=140 --intra-node-combine-ctas=6 --intra-node-combine-relax-sm-guard \
    --weighted-contributions --cpu-scatter-preparation --cpu-scatter-publication=threaded \
    --router_local_input_early_ready_enabled=true \
    --nvlink_forward_notification_scheduling_mode=complete_round \
    --down-output-reset=end-of-iteration --nvlink_return_local_batch_sync_enabled=true \
    --completion_timeout_ms=600000 --return-token-timeout=600 --check-projections
```

The relaxed guard requires at least **146 visible SMs per GPU** for the down budget of 140 and six combine CTAs. The launcher checks returns and combine results. The added `--check-projections` compares the up and down results with numerical references on all three iterations. [Parameter descriptions](features.md#reading-a-single-node-command)

### Two-node test on Blackwell

Start the following commands concurrently, one in each host's prepared shell. This example assumes node 0 uses `10.51.1.3` for both torchrun rendezvous and proxy traffic. Both ranks use the same `MASTER_ADDR` and `MASTER_PORT`. Each rank sets `PEER_HOST` to the other host's reachable proxy address.

On **node 0**, replace `<node-1-proxy-IP>` with node 1's address.

```bash
export MASTER_ADDR=10.51.1.3 MASTER_PORT=29500 PEER_HOST="<node-1-proxy-IP>"
bash scripts/run_node0_torchrun.sh --num_tokens=1024 --num_iterations=3 --check-projections
```

On **node 1**, the peer is node 0.

```bash
export MASTER_ADDR=10.51.1.3 MASTER_PORT=29500 PEER_HOST=10.51.1.3
bash scripts/run_node1_torchrun.sh --num_tokens=1024 --num_iterations=3 --check-projections
```

Check that each launcher exits successfully and every worker reports `Projection numerical checks passed: iteration=2`. The two-node profile also prints `RDMA return transport check: PASSED`.

## Hopper H100 quick start

Activate the Hopper Conda environment on each participating host and start in the meon checkout. This example uses CUDA 12.9 with matching CUDA-enabled PyTorch and the external QuACK checkout alongside meon. For two nodes the worker [automatically selects one active NIC per GPU](features.md#automatic-device-maps). Check the port and GID on each host with `ibv_devinfo`. To use an explicit mapping instead, replace the `unset` line with the local overrides.

```bash
export PROXY_ROOT="$PWD"
export QUACK_ROOT="$(dirname "$PROXY_ROOT")/quack_for_communication_overlap"
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export QUACK_CACHE_DIR="$CONDA_PREFIX/var/cache/quack"  # optional
export RDMA_PROXY_BUILD_DIR="$PROXY_ROOT/build-hopper"
export RDMA_PROXY_GEMM_ARCH=hopper
unset CUDA_DEVICE_MAP RDMA_DEVICE_MAP
export RDMA_GID_INDEX=3
export RDMA_PORT=1
```

**Build for SM90.** Build once per build directory and keep `RDMA_PROXY_BUILD_DIR` exported for the launchers. If your Hopper environment already uses CUDA 13.0 and cu130 PyTorch, set `CUDA_HOME=/usr/local/cuda-13.0` before exporting `PATH` above and choose a fresh directory such as `$PROXY_ROOT/build-hopper-cu130`. The H100 build target stays `90` with either toolkit.

```bash
cmake -S "$PROXY_ROOT" -B "$RDMA_PROXY_BUILD_DIR" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON
cmake --build "$RDMA_PROXY_BUILD_DIR" -j4
```

**Single node.** Run on either host. The launcher uses loopback rendezvous. It ignores `PEER_HOST` and requires no NIC.

```bash
MASTER_ADDR=127.0.0.1 bash scripts/run_single_node_torchrun.sh \
  --num_tokens=1024 --num_iterations=3 --check-projections
```

### Checking automatic device maps

On each host, update the Python installation and use the normal [two-node settings](python-library.md#run-the-example-on-both-nodes) for `NODE_RANK`, `MASTER_ADDR`, `PEER_HOST`, port and GID. No native rebuild is needed just for discovery. Run concurrently on both hosts:

```bash
python -m pip install -e .
unset CUDA_DEVICE_MAP RDMA_DEVICE_MAP
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="${NODE_RANK:?}" \
  --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}" \
  examples/run_forward4.py --forward-sleep-ms=2.0
```

Compare each host's `meon auto device map` line with `nvidia-smi topo -m` and `rdma link show`. The host regression replays an eight-GPU, 26-NIC topology and checks all 16 native metadata configurations. With CUDA ordinals in PCI order it selected `mlx5_bond_` suffixes `1,2,4,3,8,7,5,6` on both nodes, all `PIX`. Host checks used macOS 15.6.1 arm64, Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock build without CUDA or verbs. Live GPU discovery and the two-node forward run remain hardware checks.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -p test_device_map.py -v
OMP_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Weighted single-node test on Hopper

After the SM90 build and environment setup above, run this from the meon root on one eight-GPU Hopper host. It uses 20,480 tokens per GPU, 7,168 features per token and a SwiGLU output width of 1,536. The command makes the Hopper geometry and ping-pong choice explicit and checks projection results on each of three iterations.

```bash
RDMA_PROXY_GEMM_ARCH=hopper MASTER_ADDR=127.0.0.1 \
  bash scripts/run_single_node_torchrun.sh \
    --num_iterations=3 --num_tokens=20480 --token_dimension=7168 \
    --nvlink_forward_prepared_batch_chunks=64 \
    --grouped-gemm-m-tile=128 --grouped-gemm-n-tile=128 \
    --grouped-gemm-output-dimension=1536 --grouped-gemm-max-swizzle-size=1 \
    --down-tile-m=128 --down-tile-n=128 --down-cluster-m=1 \
    --down-max-swizzle-size=2 --down-sm-count=74 --down-pingpong \
    --intra-node-combine-ctas=6 --weighted-contributions \
    --cpu-scatter-preparation --cpu-scatter-publication=threaded \
    --router_local_input_early_ready_enabled=true \
    --nvlink_forward_notification_scheduling_mode=complete_round \
    --down-output-reset=end-of-iteration --nvlink_return_local_batch_sync_enabled=true \
    --completion_timeout_ms=600000 --return-token-timeout=600 --check-projections
```

The launcher enables expert waves, the wave barrier, readiness publication and the additive `bulk_rows_reduce` epilogue. Expert waves alone determine the order of work. Enabling the wave barrier on Hopper requires ping-pong, and the worker selects it automatically if you omit `--down-pingpong`. QuACK rejects the four Blackwell shared-memory and store-warp tuning flags on Hopper. With 74 down SMs, down cluster M=1 and six combine CTAs, the standard guard requires at least 80 visible SMs. [Parameter descriptions](features.md#reading-a-single-node-command)

### Per-iteration routing

Build the native library from the same checkout on both hosts and use the matching Python worker. In the two-node profile, one persistent C++ metadata worker per GPU generates a fresh top-k table, exchanges per-source records and stages the input into the runtime's local receive slice. Each same-index GPU pair has one additional bidirectional RC connection for metadata, separate from the configured payload QPs. The single-node path uses local CUDA IPC. The feature is off by default.

Run these commands concurrently from the repository root on the corresponding Hopper hosts, with the environment and network settings in the two-node quick start. A small workload and projection checks exercise changed routes through both projections, return and combine.

```bash
# Node 0
bash scripts/run_node0_torchrun.sh --router_dynamic_routing_enabled=true --num_iterations=5 --num_tokens=1024 --check-projections

# Node 1
bash scripts/run_node1_torchrun.sh --router_dynamic_routing_enabled=true --num_iterations=5 --num_tokens=1024 --check-projections
```

Single-node coverage uses `bash scripts/run_single_node_torchrun.sh --router_dynamic_routing_enabled=true --num_iterations=5 --num_tokens=1024 --check-projections`. Add `--weighted-contributions` on all participating ranks for FP32 route-weight coverage. For a workload comparison use the same shape and configuration on both runs, then toggle the routing flag. Changing just an iteration count or seed in a fixed-routing run does not exercise metadata replacement.

The source seed for zero-based iteration `i` is `router_seed + 0x9e3779b97f4a7c15 * (i * world_size + global_source_rank)`, modulo 2^64. Runtime setup owns the metadata arenas and peer connections. The metadata worker launches the local gather on a separate CUDA stream so it can overlap exchange. It waits for both before releasing the payload phase. The current source lists, inbound masks and valid lengths feed that iteration’s consumers. Forwarding publishes GEMM descriptors as payloads become visible. The standalone exchange benchmark ends before installing the runtime's forward plan, GEMM views and return mappings, so its end-to-end time has a different endpoint.

The torchrun worker also accepts `--dynamic-routing`. At the end of a concurrent run, each rank prints `routing node=… gpu=… iteration=… elapsed_us=…`. This is host wall time from entry to return of `rdma_proxy_prepare_routing`, including generation, exchange, staging and native installation. Python then binds the new compute views. Iteration zero includes first-use allocation of route and scheduler storage. The separate `pipeline iteration … elapsed_ms=…` line includes payload and compute. With `--dynamic-routing` alone, the runtime uses the shared raw CUDA routing kernels and its native metadata worker.

The CPU tests for up-output capacity exercise growth, live views and retrying
an allocation under memory pressure. Host verification used a Debug build on
an Apple M1 Max with CPU PyTorch 1.13.1.

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
ctest --test-dir build/mock -R '^test_(dynamic_gather|pooled_gather|gemm_geometry)$' --output-on-failure
```

For the H800 timing check, rerun the same two-node dynamic routing workload.
On each GPU, compare the steady-state interval from the final routing-index
upload to the kernel that zeros the combine row counts. Look for a
`cudaMalloc` when the required up-output rows exceed the reserved capacity.
In a host replay of H800 report 45, the 25% reserve covered all 32 steady
routes on node 0. GPU 0's initial capacity was 5,199 rows per source, above
the 4,261 needed in iteration 2. On the two H800 nodes, compare staging-gather
end to up-kernel start and check for allocation inside `meon/up/bind_routing`.

To check threaded CPU scatter staging on the host, run these commands from the meon root.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock --target test_cpu_scatter -j4
ctest --test-dir build/mock -R '^test_cpu_scatter$' --output-on-failure
python -m unittest discover -s tests/python -p test_cpu_scatter_publication.py -v
```

The dynamic scatter test counts distinct worker threads that pack a batch across routing changes. It covers a growing route, an empty route, switching to per-batch publication and back, and replacing a route while its worker is still packing. On an Apple M1 Max with Apple Clang 14, the Debug host test passed ten consecutive runs under ThreadSanitizer. To repeat it, use a separate build directory.

```bash
cmake -S . -B build/mock-tsan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build/mock-tsan --target test_cpu_scatter -j4
TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/mock-tsan \
  -R '^test_cpu_scatter$' --repeat until-fail:10 --output-on-failure
```

On Hopper, run `ctest --test-dir "$RDMA_PROXY_BUILD_DIR" -R '^test_cpu_scatter_cuda$' --output-on-failure` after building the CUDA tests. Rebuild the shared library on both hosts and repeat the dynamic numerical check above with `--cpu-scatter-preparation --cpu-scatter-publication=threaded`. In Nsight Systems, follow the scatter metadata H2D back to its CUDA API call. Each rank should show one `rdma-scatter` thread issuing that upload across all nonempty iterations. Look for the pinned scatter allocation during setup and one upload per nonempty iteration, sized by that iteration's route count. To measure the effect on latency in the benchmark metadata run, compare steady-state `install_us` and the interval from the end of the local staging gather to the start of up-GEMM at the same workload. [Scatter staging and upload sizes](runtime.md#optional-cpu-scatter-preparation)

To verify direct binding of threaded scatter addresses, use the updated
`prepare_grouped_inputs` from `QUACK_ROOT` on both nodes and compare dynamic
iterations after warmup. In the before/after profiles, check that the
device-to-device copy of the provisional address table disappears during
down-input setup and that the helper still uploads the final table before
down-GEMM. For N-tile-major output, the provisional copy was 16 bytes per
expert assignment. Compare the down-input setup interval at the same token
count, and run the weighted projection check above to verify the packed weights.

The host checks for this change used an Apple M1 Max, macOS 15.6.1, CPU
PyTorch 1.13.1 and the Debug native build. From the meon checkout:

```bash
cmake --build build/mock --target test_cpu_scatter -j4
ctest --test-dir build/mock -R '^test_cpu_scatter$' --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
(cd "$QUACK_ROOT" && PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /Users/zhuhao/opt/anaconda3/bin/python3 -B -m pytest -q -p no:cacheprovider --noconftest tests/test_wave_ready_prefix.py)
```

The QuACK numerical and CUDA graph replay check on Hopper is
`python -m pytest -q tests/test_gemm_gather_table.py -k wave_ready_publication_tail_and_replay`
from `QUACK_ROOT`. It and the two-node timing comparison require a CUDA host.

For the dynamic intra-node combine table, `test_c_api` compares the native output
with the mask query, and `test_benchmark_routing` covers incoming remote masks
and shrinking and empty domains. The Python regression in `test_dynamic_routing.py`
checks table and buffer reuse across generations. On the two Hopper hosts, use the
matching updated worker and Release shared library. Run the dynamic numerical check
above with `--check-intra-node-combine --benchmark-metadata-exchange` on both nodes.
For the timing run, use `--no-check-intra-node-combine`. With 20,480 tokens and
eight GPUs per node, look for one 2,621,568-byte host-to-device copy per rank and
iteration for this table. [Table layout](runtime.md#intra-node-combine-concurrent-with-down-gemm)

For the dynamic **inter-node** combine table, the same native tests check each
original token's packed row, including a route where the outgoing and incoming
remote token IDs differ. `test_inter_node_combine.py` checks host and device
buffer reuse, a single copy per generation, and the independent numerical
reference. Run it on Hopper with
`RDMA_PROXY_TEST_CUDA=1 python -m unittest discover -s tests/python -p test_inter_node_combine.py -v`.
On both H800 hosts, rebuild the shared library in the launcher's build directory.
Use `--dynamic-routing --benchmark-metadata-exchange --check-inter-node-combine`
for a numerical run. The setup log should show `row_builder=native`. With
`--no-check-inter-node-combine` in the timing run, look for one 163,856-byte
host-to-device upload per rank per iteration at 20,480 tokens and two nodes.
The earlier path followed that upload with a device-to-device copy of the same size.
[Table layout](runtime.md#inter-node-combine-in-original-token-order)

On an Apple M1 Max with CPU PyTorch 1.13.1 set to one thread, the median
`InterNodeCombine.refresh_routes` time fell from 6.20 ms at `f4103bd` to
0.062 ms with the native builder. The paired replay used 120 fresh mock routes
after three warmups, two nodes, eight GPUs per node, 20,480 tokens per GPU,
128 experts and top-8 routing. It alternated the execution order of the two
implementations on each installed route and compared every table entry. The
timings include the Python call and the copy into a CPU destination tensor.
GPU upload time and the gather-to-up-GEMM gap require a two-node hardware run.

**Validation.** On macOS 15.6.1 arm64 with Apple Clang 14, CPU-only PyTorch 1.13.1 and a Debug build, the runtime native suite passed 44 tests with four CUDA tests skipped. The Python suite passed 86 tests with eight skipped. The shared metadata checks passed all four tests. The CPU exchange benchmark passed its native codec test and all 38 Python tests. The GPU exchange benchmark passed its ten host tests. The exact host commands are in [Mac or CPU-only development](#mac-or-cpu-only-development). CUDA compilation, the numerical checks with QuACK, and two-node GPU/RDMA transport and timing still require the Hopper hosts. The production record-layout test runs with `ctest --test-dir "$RDMA_PROXY_BUILD_DIR" -R test_iteration_metadata_cuda --output-on-failure` on a CUDA host. Run the dynamic combine tests there with `RDMA_PROXY_TEST_CUDA=1 python -m unittest discover -s tests/python -p test_dynamic_routing.py -v`.

### Routing shape checks

These checks run on a CPU host. The Python suite uses `MEON_TEST_PROXY_LIBRARY` to resolve the H800 profiles, create native handles for each rank in worlds of 8 and 16, and query the effective routing shape for forward-only and training sessions. This covers 432 configurations. It does not initialize the GPU transport.

The local test environment was an Apple M1 Max running macOS 15.6.1 arm64, Python 3.9.12 and PyTorch 1.13.1. Use the corresponding Python and shared-library paths on your machine. On Linux the library suffix is `.so` and the loopback interface is usually `lo`.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure

export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
export MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib"
"$py" -B -m unittest discover -s tests/python -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
git diff --check
```

### Single-node H800 validation

Run the [CPU routing checks](#routing-shape-checks) above. For the eight-rank cases, use this block in place of the two-rank torchrun command.

```bash
PYTHONPATH=tests/python "$py" -B -m unittest -q test_delayed_backward
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

The Apple M1 Max CPU run passed 49 native tests (8 skipped), 11 exchange host tests, 321 Python tests (20 skipped) and 5 metadata tests. The native mock exercised eight local proxies through two three-layer steps, including empty expert ranks, saved-route replay and local completion. Both Gloo tests passed separately and together on all eight ranks. The first combined run stalled during process group initialization. The tests now use separate store prefixes to avoid reusing PyTorch 1.13 barrier keys. They compare the sharded three-layer reference with a single PyTorch autograd graph and exercise collective admission, retry and close with simulated transport.

CUDA compilation, actual GPU transport, QuACK execution and profiling remain unverified on this host. On an eight-GPU Hopper host, rebuild both libraries, run the [H800 examples](python-library.md#single-node-h800) with `--check` first, then collect unchecked timing and memory reports. Inspect `--trace-up-launch` for local completion, pending joins and final drain.

The following checks require Hopper hardware. The first command checks the CuTe metadata against the independent CPU and CUDA references. Its extended suite checks the packed original slots and weights for all nine shapes on both topologies. The receiver test uses eight local GPUs and checks both completion orderings, payload guards, empty routes and timeouts.

```bash
python metadata/benchmark_metadata_cute.py --num-experts 256 --top-k 16 --tokens 257 --compare-cuda --check-suite
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-gpu -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build/rme2-gpu --target test_receiver_kernel -j4
ctest --test-dir build/rme2-gpu -R receiver_kernel_cuda --output-on-failure
```

On two hosts, rebuild the [benchmark metadata backend](#benchmark-metadata-backend) and run the [forward and training checks](python-library.md#expert-count-and-top-k) with matching routing shapes.

### Benchmark metadata backend

From the meon root, build on each host using the Hopper environment above. For one node, set `-DRDMA_PROXY_REQUIRE_VERBS=OFF` if verbs is unavailable. The Linux CUDA build produces `librouter_metadata_exchange2.so` alongside `librdma_cpu_proxy.so`. The worker imports CuTe DSL and CUDA Python from the same environment used for the GPU exchange benchmark. An alternate build of the matching benchmark library can be selected with `MEON_BENCHMARK_METADATA_LIBRARY`.

```bash
cmake -S . -B build-hopper -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON
cmake --build build-hopper --target rdma_cpu_proxy_shared -j4
```

Use `--benchmark-metadata-exchange` on all ranks. The receiver requires one or two nodes with eight visible, peer-accessible GPUs and native P2P atomics per host, with CUDA ordinal equal to local rank. The meon launchers default to 128 experts and top-8. The [single-node H800 path](python-library.md#single-node-h800) uses local IPC. Two-node transport also uses a NIC for each GPU. [Run all nine supported routing shapes](python-library.md#expert-count-and-top-k) with the same settings on both hosts. Unit weights are the default. Add `--weighted-contributions` on both nodes to exchange the source's normalized FP32 weight for each expert assignment. Each same-index pair across hosts opens one metadata RC QP on its primary NIC during setup. A persistent C++ worker per GPU drives the benchmark exchange. Gloo coordinates setup and clean teardown. With prepared compute and compatible peers, every measured exchange uses the payload proxies’ persistent TCP connections for cross-node buffer readiness, starting at iteration 0. The expert records and remote x3/x4 travel over the benchmark's GPU IPC and RDMA paths.

First run a small numerical check, starting the two commands concurrently in the corresponding host shells.

```bash
# Node 0
bash scripts/run_node0_torchrun.sh --benchmark-metadata-exchange --num_tokens=1024 --num_iterations=3 --check-projections
# Node 1
bash scripts/run_node1_torchrun.sh --benchmark-metadata-exchange --num_tokens=1024 --num_iterations=3 --check-projections
```

To check weighted routes with pooled up-GEMM and threaded scatter on Hopper, define this array on both hosts and run the matching launcher on each. Three iterations exercise route replacement and buffer reuse. The launchers enable the local and remote return and combine checks. Keep those defaults and metadata validation enabled for this run.

```bash
args=(--benchmark-metadata-exchange --weighted-contributions --num_tokens=1024 --num_iterations=3
      --pooled-up-gemm --prepared-up-gemm --up-gemm-bind-thread=submission
      --cpu-scatter-preparation --cpu-scatter-publication=threaded
      --router_local_input_early_ready_enabled=true --nvlink_forward_notification_scheduling_mode=complete_round
      --down-output-reset=end-of-iteration --nvlink_return_local_batch_sync_enabled=true --check-projections)
# Node 0
bash scripts/run_node0_torchrun.sh "${args[@]}"
# Node 1
bash scripts/run_node1_torchrun.sh "${args[@]}"
```

For the weight packing check on one Hopper GPU, run `python benchmarks/router_metadata_exchange2/check_direct_x3_x4_gpu.py` from the meon root. It compares generated FP32 values and expert-list rows to independent references across graph replays. The exchange's eight-GPU `receiver_kernel_cuda` test checks live weights in the local GPU slots, their capacity guards, weighted host records and original assignment snapshots. The two-host run above checks the GPUDirect weight slots against the weights packed by threaded CPU scatter and exercises projections and combines. [Receiver build and checks](../benchmarks/router_metadata_exchange2/README.md#receiver-kernel-d2h-two-nodes-opt-in)

After rebuilding both libraries on both hosts, look for `route_weight_storage=exchange_device` in the benchmark metadata timing line. A rank running an older weighted library makes all ranks use `route_weight_storage=host_upload`. With direct weights, an Nsight Systems trace should show a single `clear_index_tails_kernel` when padding is needed. The 16 per-source weight H2D copies and their individual tail memsets disappear. Threaded CPU scatter still uploads its packed addresses and GEMM-ordered weights in a separate H2D transfer. At 8,192 tokens, each GPU has 16 FP32 slots of 65,536 elements each. The eight remote slots use 2 MiB of registered GPU memory, and the eight local slots use another 2 MiB. The NIC writes four additional bytes per live remote assignment.

Verification of direct GPU weights used an Apple M1 Max on macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and Debug native builds. The native suite passed 47 tests with seven GPU skips. The worker suite passed 144 tests with eight skips. All ten GPU exchange host tests, the CPU exchange codec and its 38 Python tests, and all four shared metadata tests passed. The mock checked that direct installation preserved live weights, cleared only the logical padding and rejected swapped source slots. It also checked packed scatter weights and buffer retirement across route changes. Both launchers accepted the weighted configuration with 8,192 tokens and a token dimension of 7,168 for all 16 ranks. Native handle creation used `--cpu_affinity=none` on macOS. CUDA compilation, the eight-GPU receiver, two-host numerical results and the Nsight trace still require the Hopper machines.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:3 --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 \
    /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -v
```

For the 10,240-token experiment, use the following arguments on both hosts. The payload, up/down GEMMs and return/combine stages still execute. The four switches disable the launcher's downstream numerical checks for the timing run.

```bash
args=(--benchmark-metadata-exchange --num_tokens=10240 --num_iterations=220
      --no-check-return-token-results --no-check-intra-node-combine
      --no-check-rdma-return-token-results --no-check-inter-node-combine)
# Node 0
bash scripts/run_node0_torchrun.sh "${args[@]}"
# Node 1, with the same args array
bash scripts/run_node1_torchrun.sh "${args[@]}"
```

Each iteration generates fresh affine R using meon's per-rank seed sequence. The backend runs the benchmark's captured metadata graph with its native launch barrier, direct x3/x4 output, overlapping receiver and local staging after the receiver. The gather writes directly into meon's own input slice. With matching exchange and payload libraries, each local `A_idx` points into its source's record in the destination GPU's exchange buffer. The NIC writes the eight remote index prefixes to registered GPU slots in addition to delivering their host records. Each slot keeps the original global source identity. The CPU borrows the 16 pinned lists for validation, scheduling and scatter preparation. After exchange completion, meon clears any padding through the common logical length in one GPU kernel and rebuilds the forwarding plan. Python binds the current compute views before up-GEMM submission. Older library combinations use the per-source H2D upload path.

On the prepared path, each rank retires its own route after its last GPU and native readers finish. When its next route is generated, it exchanges a `metadata_reuse` marker with its same-index peer and submits the exchange to its local metadata worker. Iteration 0 uses the same marker after all 16 ranks have completed startup. That worker publishes the new sequence in shared memory and waits for all eight local arrivals before launching the graph. At that point every local rank and every corresponding remote rank has released the previous buffers. At the end of the run the worker shuts down the payload proxy before freeing the benchmark's storage.

For an A/B timing run with the benchmark's generated routes, build the updated `rdma_cpu_proxy_shared` on both hosts. Run the same seed and launch arguments twice, adding `--no-benchmark-metadata-validation` to both node commands for the second run. The default checks every outgoing expert ID, checks each x3/x4 slice for duplicates, valid masks and row ordering, and checks every incoming `A_idx` for bounds and ordering within its expert. For weighted routes, it also checks original and incoming weights for finite, nonnegative values. The switch skips those installation scans. The benchmark producer must supply valid values and sorted per-expert lists because QuACK reads the indices and the CPU uses their order to decide which rows are ready.

Both modes check x3 token bounds before those IDs can become RDMA addresses. They also check source identities, pointers, offsets and storage capacities, observe exchange completion, and construct receive chunks and forwarding tables. The four `--no-check-*` result switches are independent. For a numerical comparison, run the small two-node `--check-projections` example above in both modes. For a profile comparison, examine steady `install_us`, local gather end to the first index operation, and local gather end to up-GEMM start.

Look for `a_idx_storage=exchange_device` on the per-rank timing line to confirm that the incoming indices use the direct GPU path. If any rank's libraries lack the required interfaces, the worker selects `a_idx_storage=host_upload` across the group. The separate fields `source_route=receiver source_route_storage=borrowed` describe this GPU's outgoing route. The receiver writes its outgoing node offsets, x3, x4 and top-k R into pinned memory before the local staging gather. Meon borrows x3, x4 and R for the iteration and, by default, checks the routing values there. Older payload builds that support only the call-duration host handoff report `source_route=receiver source_route_storage=copied` with the updated worker. If the receiver handoff is unavailable, the worker reports `source_route=device_readback` and reads the arrays from the GPU during installation.

| Per-rank field | Host wall interval |
| --- | --- |
| `routing … elapsed_us` | Entry to benchmark preparation through local installation, or through the staging release call when `metadata_before_staging=1`. Includes generation, alignment and exchange, plus pre-exchange retirement when using the older startup protocol. |
| `exchange_staging_us` | Submission through return from the full wait, including the local graph launch barrier, the seven kernels, GPU exchange, RDMA and local gather. With a split wait, this can also include intervening host installation. With direct GPU indices, the exchange includes the remote index mirrors and their GPU visibility. Pass `--device-indices` to the standalone two-node benchmark to include those writes there. |
| `exchange_metadata_us` | Submission through return from the metadata wait, including the local graph launch barrier. Present on iterations using the split wait. |
| `install_us` | Return from the metadata or full wait through completion of route installation. On the split path the prefix reset, scatter registration and local-ready request follow the full staging wait. Older native publication paths perform them inside the installer when the slab fits. With early forward RDMA enabled, installation queues transport preparation on its own worker. |
| `view_collection_us` | Portion of `install_us` until the descriptors are ready to pass to the payload installer. `route_view_mode=batched` uses one exchange call for all views. `per_source` uses the individual getters. With `--trace-up-launch`, the host NVTX range is `meon/metadata/collect_route_views`. |
| `retire_us` | Local time to release the previous borrowed route before the exchange. Zero on the prepared path, which reports retirement at the end of the owning iteration. |
| `tail_retire_us` | Prepared path only. Time to join the GPU and release this iteration’s native readers after forward, optional backward and final replay. Included in the pipeline time, outside the reported routing preparation. |
| `r_ready_to_up_submit_us` | Fresh R completed through host return from up-GEMM submission, including rank alignment before exchange, installation and compute setup. Available for compute iterations that submit work. Use a GPU trace to measure the actual kernel start. |
| `generation_us` | Route generation through stream synchronization. |
| `reuse_barrier_us` | Time before submission spent in the same-index TCP exchange (`reuse_barrier=peer_tcp`) or the world Gloo barrier (`reuse_barrier=gloo`). Zero for `reuse_barrier=call_agreement`, where Python has already admitted the forward collectively. |
| `metadata_launch_barrier_us` | Time the native exchange worker spends publishing its sequence and waiting for the other seven ranks on its node before graph launch. Included in `exchange_metadata_us` and `exchange_staging_us`. Zero when call agreement permits independent launches. |
| `release_barrier_us` | Reports zero for compatibility with existing log readers. Older workers measured the post-install Gloo barrier here. |

To compare with the standalone timing table, discard meon iterations 0–19. For each of the remaining 200 iterations take the largest `exchange_staging_us` across all 16 ranks, then compute median and p95 over those 200 samples. Shape, token width, GPU/NIC placement, and rank skew affect the measured values. Inspect `install_us` and `r_ready_to_up_submit_us` when investigating the generator-to-GEMM gap. On the eager startup path the first iteration also includes compute setup.

Use the same Python worker and benchmark backend on all 16 ranks so their Gloo collectives occur in the same order. For comparison with H800 profile 13, update both hosts and repeat the same launch with `--no-benchmark-metadata-validation`. Compare the steady-state intervals from the end of `clear_index_tails_kernel` to the first combine-row fill and from local gather completion to up-GEMM start. Also compare the time to the first gather-table ready-row publication. Ranks arriving early can spend some of their time waiting at native payload startup.

For a comparison with H800 profile 14, rebuild `rdma_cpu_proxy_shared` on both hosts and repeat that launch with the same arguments. Confirm `iteration_control=persistent_tcp` for all eight peer pairs. Use the `phase=iteration_start` logs from both nodes to compare `peer_wait_us` and `local_wait_us` per GPU and iteration. In Nsight Systems, measure up-GEMM start to the first gather-table ready-row publication on the same GPU, excluding warmup. That interval also includes work outside the native barrier.

The Debug native test `test_iteration_control` runs over IPv6 loopback without GPUs or verbs. It exercises repeated start/done markers, arrival skew in both directions, mixed-version peers, interrupted exchanges, mismatched markers and one-shot control traffic on the same port.

Local verification used an Apple M1 Max running macOS 15.6.1 with CUDA and verbs disabled.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_iteration_control$' --repeat until-fail:10 --output-on-failure
```

The two-node launchers enable the QuACK down gather table, expert waves and ready publication. Rebuild the meon shared library and set `QUACK_ROOT` to the updated checkout on both hosts. For the profile 15 arguments, look for `Native down-wave schedule reserved` during initialization. With an older native library or QuACK helper, the worker uses the previous schedule path.

For iterations 1–4, identify the final up-table ready-row publication on the native publication stream and the subsequent packed down-schedule H2D. The CPU scatter upload has a separate event and can also appear on that stream. For the example counts below the schedule transfer is 385,936 bytes. Compare local staging gather completion to up-GEMM start (profile 15 median **6.68 ms**), gather completion to the first ready-row publication (**7.30 ms**), and full iteration time (**61.26 ms**). Also check whether any remaining setup extends past up completion. A two-node Hopper run is needed to measure the change.

For comparison with report 17, rebuild the shared library and install the updated meon worker on both hosts. Use the same threaded scatter and dynamic routing flags. Check for `Native return maps reserved` on each participating rank. For iterations 1–4 of the 20,480-token two-node configuration, the publication stream should show one **2,785,424-byte** return-map H2D after the last up-gather ready write. Identify it separately from the down-wave and scatter uploads on that stream. Report 17’s median local gather completion to up-GEMM start was **5.24 ms**, its up-to-down handoff **21.1 µs**, and its complete iteration **59.60 ms**. Also compare when the first combine actually starts. Run a smaller two-node comparison with projection and combine checks enabled before collecting the timing run.

The Python worker resolves fixed QuACK down-GEMM options once per run. Each refreshed route gets a private copy with its current row count, and each nonempty route is validated before use. To measure the effect, repeat the report 18 launch with the updated worker on both Hopper nodes. Across the eight Node 0 GPUs in iterations 1–4, report 18’s median local-gather-end to up-GEMM-start interval was **2.15 ms**. The **~1.04 ms** host interval from route installation to entry into `cudaDeviceSynchronize` included runner construction, tensor binding and worker handoffs. [Down projection runner](../python/rdma_proxy_worker.py)

The CPU regression covers empty routes, changing row counts and isolation of QuACK’s per-iteration arguments. On an Apple M1 Max with macOS 15.6.1 and CPU PyTorch 1.13.1, `OMP_NUM_THREADS=1 PYTHONPATH=tests/python python -B -m unittest -v test_cpu_scatter_publication` passed all 12 tests.

To compare with report 19, rebuild `rdma_cpu_proxy_shared` and update the worker on both Hopper nodes. Add `--router_local_input_early_ready_enabled=true` to both commands in the small two-node numerical run above, with projection and return/combine checks enabled. Then repeat the original timing command and confirm `a_idx_storage=exchange_device`. For iterations 1–4 compare local staging gather end to the first positive ready-row publication, up-GEMM start, and full iteration time. Report 19's median gather-to-up-GEMM interval on Node 0 was 1.56 ms. For an attribution run, enable `--nvlink_forward_prepared_nvtx_enabled=true` and inspect `router/local_input_early_ready` on the notification receiver and `router/prepare_peer_transport` on the coordinator. An expert with too few ready local rows waits for another source.

For comparison with H800 report 20, rebuild the shared library and update the Python
worker on both nodes. Use the same launch arguments. Confirm `early_up_launch=1`
in each nonempty steady iteration's `benchmark_metadata` line. This path requires
Hopper up-GEMM, direct benchmark indices and early local readiness. Both
multi-buffer and pooled gathers support this path.
When running down and combine, it also requires deferred QuACK down setup,
native threaded scatter and wave scheduling, and asynchronous combine maps.
Empty routes, iteration zero, older libraries and synchronous CUDA launches (`CUDA_LAUNCH_BLOCKING=1`) use the ordinary launch path.

On node 0, match each GPU's local staging graph end to its up-GEMM start and
first positive ready-prefix publication. Report 20 medians across 32 observations
(iterations 1–4, eight GPUs) were **1.379 ms** to kernel start and **0.924 ms**
to first publication. Also compare full iteration time. The timing line measures
host submission and cannot establish the first useful GPU tile time.
Before collecting timings, run the same path on both hosts with 1,024 tokens
and at least three iterations, enable `--check-projections` and retain the
launcher's return and combine checks.

Host verification used an Apple M1 Max, macOS 15.6.1, CPU PyTorch 1.13.1 and
Python 3.9.12. The two-node H800 numerical run and performance comparison are
outstanding. The CUDA reset-event regression runs in
`test_borrowed_routing_upload_cuda`. The Hopper composition suite exercises
the empty-range cancellation descriptors with QuACK.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

For comparison with H800 report 21, rebuild the shared library and update the
Python worker on both nodes. The same launch flags select concurrent local
publication. Check for `concurrent_local_publication=1` on each nonempty steady
iteration. Run the small numerical check above, then repeat the 20,480-token
profile. Across node 0's eight GPUs in iterations 1–4, report 21's median
gather-end to first positive ready-prefix update was **1.212 ms**, gather-end
to up-kernel start was **0.742 ms**, and full iteration time was **56.29 ms**.
Measure all three intervals to distinguish earlier usable work from earlier
kernel residency. For an attribution trace, enable
`--nvlink_forward_prepared_nvtx_enabled=true` and inspect
`router/local_input_early_ready` on the notification receiver.
An expert with insufficient local rows will still need peer
input before its first batch can publish.

Host checks for concurrent publication used the Debug mock build, Python
3.9.12 and CPU PyTorch 1.13.1 on an Apple M1 Max running macOS 15.6.1.
The native regression waits for a positive local prefix before starting return
maps or preparing peer payloads. The Python regression holds the QuACK submit
call open while the coordinator requests publication and exercises cancellation
on both threads. Two-node H800 numerical results and timings remain outstanding.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:10 --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_benchmark_routing_worker
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
```

Local verification of this change used an Apple M1 Max, macOS 15.6.1 and CPU PyTorch 1.13.1. The Debug native regressions cover a delayed rank, an empty local source, multiple epochs and shutdown after preparation. The two-node Hopper numerical and timing checks above require CUDA, NVLink and RDMA.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:10 --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

The async scatter and return-map change passed 47 native tests and 102 Python tests on an Apple M1 Max with macOS 15.6.1 and CPU PyTorch 1.13.1. Six native tests and eight Python tests were skipped. The two-node Hopper numerical and timing runs remain outstanding. Reproduce the local checks from the meon checkout.

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^(test_down_wave_schedule|test_cpu_scatter)$' --repeat until-fail:10 --output-on-failure
ctest --test-dir build/mock -R '^(test_async_return_maps|test_cpu_scatter|test_rdma_returns|test_c_api|test_benchmark_routing)$' --repeat until-fail:5 --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
(cd ../quack_for_communication_overlap && PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m pytest --noconftest -q tests/test_wave_ready_prefix.py -p no:cacheprovider)
```

The native lifecycle regression also passed with ThreadSanitizer on this host. The builder regression passed with AddressSanitizer and UndefinedBehaviorSanitizer.

```bash
cmake -S . -B /private/tmp/meon-down-wave-thread-sanitizer -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS=-fsanitize=thread
cmake --build /private/tmp/meon-down-wave-thread-sanitizer --target test_cpu_scatter -j6
ctest --test-dir /private/tmp/meon-down-wave-thread-sanitizer -R '^test_cpu_scatter$' --output-on-failure
cmake -S . -B build/return-maps-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS=-fsanitize=thread
cmake --build build/return-maps-tsan --target test_async_return_maps test_cpu_scatter test_benchmark_routing test_c_api test_rdma_returns -j4
ctest --test-dir build/return-maps-tsan -R '^(test_async_return_maps|test_cpu_scatter|test_rdma_returns|test_c_api|test_benchmark_routing)$' --output-on-failure
c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -g -O1 -fsanitize=undefined,address -fno-omit-frame-pointer -I native/include native/src/down_wave_schedule.cpp tests/native/test_down_wave_schedule.cpp -o /private/tmp/meon_down_wave_asan
/private/tmp/meon_down_wave_asan
```

On a single Hopper GPU with `QUACK_ROOT` set and the CUDA Debug build available, these regressions exercise packed-slab reuse, GPU event ordering, weighted down output and final combine.

```bash
ctest --test-dir "${RDMA_PROXY_BUILD_DIR:-build-hopper}" -R '^(test_async_return_maps|test_cpu_scatter)_cuda$' --output-on-failure
PYTHONPATH=tests/python python -m unittest -v \
  test_worker_composition.CompositionCudaTests.test_hopper_reuses_packed_down_wave_schedule
```

These commands check the schedule on CPU and time construction for node 0, GPU 0 of the 20,480-token H800 run.

```bash
cd "$QUACK_ROOT"
python -m pytest --noconftest -q tests/test_wave_ready_prefix.py
python -m timeit -n 100 -r 5 \
  -s 'import torch; torch.set_num_threads(1); from run.wave_ready import build_expert_wave_schedule' \
  -s 'counts = [20394, 20430, 20592, 20392, 20444, 20405, 20549, 20491]' \
  'build_expert_wave_schedule(counts, cluster_rows=192, num_groups=28, group_size=2, wave_work_ids=124)'
```

On macOS 15.6.1 arm64 with Python 3.9.12 and CPU PyTorch 1.13.1, a one-thread replay alternated the original QuACK builder at `05e4efc` with the packed builder for 100 measured calls each. Mean host construction time was 20.03 ms and 0.96 ms, respectively. All 24,024 descriptors and 388 ready-prefix values matched. A new two-node H800 profile is needed to measure the resulting change in gather-to-up-GEMM latency.

Host coverage includes a three-epoch, eight-rank mock handoff that checks empty expert lists, distinct local and remote masks, payload destinations, and reuse of staging and metadata buffers. Both launchers passed a 10,240-token worker dry run. The two-node numerical check above, CUDA graph replay, GPUDirect registration and the 300–400 µs timing target still need a hardware run.

The shared expert-list handoff was checked on an arm64 Mac running macOS 15.6.1 with Debug native builds and CPU PyTorch. The mock regression checks pointer identity, rejection of early reuse, final shutdown, and zero padding when the valid list shrinks from four rows to two and then zero. The worker tests cover retirement before the reuse barrier and interrupted shutdown. The host checks used these commands from the meon root.

```bash
cmake --build build/mock -j4 && ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python
cmake --build build/exchange-host -j4 && ctest --test-dir build/exchange-host --output-on-failure
cmake --build build/exchange-cpu -j4 && ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 \
  /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s metadata -p test_metadata_cute.py
```

The single-GPU check below exercises pinned-memory uploads and reads the result on an independent CUDA stream. The two-node H800 run above is needed to measure the change in `install_us`, `retire_us`, and the interval from local gather completion to up-GEMM.

```bash
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared test_dynamic_gather -j4
ctest --test-dir "$RDMA_PROXY_BUILD_DIR" -R '^test_borrowed_routing_upload_cuda$' --output-on-failure
```

The outgoing route handoff was checked on macOS 15.6.1 arm64 with the Debug native and CPU Python suites above. The eight-rank mock checks that the borrowed arrays alias the receiver's storage, forwarding and return rows follow the current iteration, and the assignment query returns the original top-8 choices and unit weights. It exercises reuse after retirement, rejected queries for a retired route, and shutdown after a partial install. The older host installer still permits immediate reuse after its call. The two lifetime-sensitive native tests also ran under UBSan.

```bash
cmake -S . -B /private/tmp/meon-iteration-route-views-ubsan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=undefined -fno-sanitize-recover=all'
cmake --build /private/tmp/meon-iteration-route-views-ubsan --target test_benchmark_routing test_c_api -j4
ctest --test-dir /private/tmp/meon-iteration-route-views-ubsan -R '^test_(benchmark_routing|c_api)$' --output-on-failure
```

The following CUDA regression runs on one host with eight peer-accessible GPUs. It compares the receiver's mapped output against all four source arrays as soon as the receiver event completes.

```bash
cmake -S "$PROXY_ROOT/benchmarks/router_metadata_exchange2" -B "$RDMA_PROXY_BUILD_DIR/receiver-tests" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build "$RDMA_PROXY_BUILD_DIR/receiver-tests" --target test_receiver_kernel -j4
ctest --test-dir "$RDMA_PROXY_BUILD_DIR/receiver-tests" -R '^receiver_kernel_cuda$' --output-on-failure
```

For the two-node H800 profile, rebuild `rdma_cpu_proxy_shared` on both hosts and run the same launch arguments as profile 11. First run the small two-node projection check above, then compare steady-state `exchange_staging_us`, `install_us` and the interval from local gather completion to up-GEMM. In the direct path the GPU trace shows at most one `clear_index_tails_kernel` in place of the 16 H2Ds and their padding memsets. Each rank receives one extra RDMA write per nonempty remote list, carrying its live indices. With the default settings, route validation precedes padding and compute.

To check the device and host lists independently against generated routes, run this GPU exchange suite concurrently on the two nodes with `NODE_RANK=0` or `1` and `RME2_LIBRARY` pointing at the rebuilt exchange library. Its cycling routes exercise empty lists, skew and changing lengths.

```bash
bash benchmarks/router_metadata_exchange2/run_two_node_gpu_checks.sh "$NODE_RANK" \
  --native-metadata-launch --receiver-kernel --receiver-overlap-exchange --device-indices
```

The direct-index change was checked on macOS 15.6.1 arm64 with Debug native builds, Python 3.9.12 and CPU PyTorch 1.13.1. The host suites above passed 44 native tests, 96 Python tests and all 10 exchange host tests. Five native and eight Python tests skipped. They check both relay directions, source identity, live-prefix preservation, zero padding on empty and shrinking routes, and retirement after a failed install. The CPU exchange suite and CuTe reference tests also passed. The following commands also checked the two native lifecycle tests under UBSan.

```bash
cmake -S . -B /private/tmp/meon-direct-indices-ubsan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=undefined -fno-sanitize-recover=all'
cmake --build /private/tmp/meon-direct-indices-ubsan --target test_benchmark_routing test_c_api -j4
ctest --test-dir /private/tmp/meon-direct-indices-ubsan -R '^test_(benchmark_routing|c_api)$' --output-on-failure
```

The validation switch was tested on an Apple M1 Max with macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The eight-rank mock exercises both validation settings across routing generations and checks forwarding, return rows, and acceptance or rejection of individual malformed fields. The ordinary dynamic-routing test checks that an unsorted expert list is rejected even when benchmark validation is disabled.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python
ctest --test-dir build/exchange-host --output-on-failure
```

The post-install barrier removal passed the same host suites on the M1 Max. The eight-rank mock delayed one install until another rank reached native preparation, then checked the iteration's forwarding and returned rows. It also passed five consecutive runs with `ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:5 --output-on-failure`.

The CUDA build, two-node numerical and transport checks, and Nsight timing comparison require the Hopper hosts.

#### Comparing first-batch publication with H800 reports 22 and 23

Update `python/rdma_proxy_worker.py` on both nodes and repeat the report 22
command. For each successful steady iteration with `concurrent_local_publication=1`,
the worker prints one `local_publication_timing` line in the end-of-run summary.
Each value is host wall time in microseconds from the same rank's monotonic clock.

| Field | Interval |
| --- | --- |
| `r_ready_to_submit_us` | Benchmark R readiness through main-thread submission of the coordinator task. Shares the origin of `r_ready_to_up_submit_us`. |
| `handoff_us` | Executor submission through entry into coordinator preparation. On the native path this includes time the task spends waiting for the exchange and for Python to bind the route. |
| `bound_to_handoff_us` | Release of the coordinator after binding the current route through entry into its preparation callable. Reported for nonempty steady routes using native local publication. |
| `setup_context_us` | Coordinator entry through selection of its CUDA device and setup stream. |
| `expert_counts_us` | Reading current expert counts and computing the routed token total. |
| `scatter_register_us` | Configuring the current scatter destinations and starting native lookup. |
| `submit_to_request_us` | Total from executor submission to entry into the native local-publication call. Includes all preceding phases starting at handoff. |
| `request_call_us` | Wall time inside that native call, which prepares gather inputs and posts the local-ready request. The receiver publishes eligible descriptors asynchronously. |
| `down_wave_start_us` | After the request returns, starting the asynchronous down-wave job and binding its returned views. |
| `down_runner_us` | Constructing the refreshed down projection runner with the registered scatter views. |

For iterations 1–4, compare `handoff_us` with the individual setup phases on
the same GPU. Optional phases appear only when executed. The timings include
time a thread spends descheduled within each interval. Use the GPU timeline
to measure gather-end to first positive ready prefix (report 22 median
**1.323 ms** across node 0's 32 samples). The worker collects host timestamps
without adding CUDA synchronization or printing during submission.

In report 23 the down-wave start and runner construction preceded the request
and took a combined **189 µs** median. With the updated worker those fields
follow `request_call_us`. Compare `submit_to_request_us` with **656 µs** and
GPU gather-end to first positive ready prefix with **1.217 ms**. Check full
worker iteration time as well (report 23 median **56.74 ms**). Use the same
eight node 0 GPUs and iterations 1–4. Before the timing capture, run the small
two-node numerical check above with projection and return/combine checks enabled.

Host verification used the Debug mock build on an Apple M1 Max with macOS
15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The two-node H800 numerical and
timing checks for this reordering are outstanding.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_benchmark_routing_worker test_cpu_scatter_publication
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Comparing native local publication with H800 report 24

Rebuild `rdma_cpu_proxy_shared` and update the Python worker on both nodes. The report 24 launch arguments select the new path. First run the small two-node numerical check above with projection and return/combine checks enabled. Then capture the 20,480-token workload.

- Look for `native_local_publication=1` on each nonempty steady iteration. C++ has posted the local-ready request by the time the coordinator starts down and transport preparation. `scatter_views_us` measures the coordinator binding the already registered scatter views. The two Python request timing fields apply only to the older coordinator path.
- `native_local_publication_growth=1` identifies an iteration in which the live scatter rows exceeded the reserved device slab. Native installation deferred the request until the main thread grew and rebound that storage.
- Across node 0’s eight GPUs for iterations 1–4, compare staging-gather end to the first **positive** ready-prefix update, staging-gather end to up-GEMM kernel start, and full worker iteration time. Report 24 medians were 1.047 ms, 0.732 ms and 56.82 ms respectively. The first interval measures when the kernel can consume its first descriptors. A kernel can already be resident while it waits for those descriptors.

Host verification used the arm64 macOS 15.6.1 Debug mock build, Python 3.9.12 and CPU PyTorch 1.13.1. The native routing test exercises a delayed peer, a too-small scatter slab and cancellation with a partially published prefix. The worker tests cover growth, reuse, empty iterations and up-only cancellation. Two-node H800 numerical and timing checks require the target hosts.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:5 --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_benchmark_routing_worker test_cpu_scatter_publication
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
```

#### Comparing local completion waits with H800 report 25

Update `python/rdma_proxy_worker.py` and `python/rdma_return_exchange.py` on both nodes. Use the same QuACK checkout and launch arguments. When an iteration needs a Python completion gather, the return-copy startup line reports `local_completion=fifo` if all workers on that node support wakeup notifications. A worker without FIFO support selects shared-record polling for the node.

Run the small numerical check with projection and return/combine validation enabled, then repeat the report 25 profile. Each `local_completion` summary line records host time spent in the return-count gather (`return_done_us`) and, when enabled, the reader-completion gather (`combine_done_us`). Compare these for iteration *i* with route-generator finish-time spread and `reuse_barrier_us` in iteration *i + 1*. In report 25 the median Gloo reuse-barrier time was 9.84 ms across node 0’s eight GPUs in iterations 1–4. The preceding gathers and the 16-rank Gloo barrier protect different buffers.

CPU verification used arm64 macOS 15.6.1 and Python 3.9.12. The return tests use real FIFOs for delayed arrival, repeated stages, cancellation, timeout and partial setup. The two-node H800 numerical and timing checks require the target hosts.

```bash
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_return_exchange_cleanup test_benchmark_routing_worker
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Comparing inter-node combine launch with H800 report 26

Update the Python worker, `rdma_return_exchange.py` and `inter_node_combine.py` on both nodes. After the return-count optimization, the report 26 flags left only `combine_done_us` in the local completion timings. Workers that reuse the post-combine native barrier now skip that gather as well. Use GPU 0, iterations 1–4, and compare the last PCIe RX sample above 5% to the inter-node combine start. In report 26 that gap was 3.75–4.76 ms. The PCIe samples approximate the end of bulk transfer. The kernel still requires native completion and visibility, plus the current local combine event. Compare full iteration time as well.

On the small numerical run, enable both return-copy and intra-node checks and confirm they pass on every rank. In that configuration `return_done_us` should appear alongside `combine_done_us`. The gather follows inter-node launch. Return-only runs continue to provide the valid counts to their consumers.

CPU checks on arm64 macOS with Python 3.9.12 and CPU PyTorch 1.13.1 cover checked and unchecked launch order, empty routes, event reuse and compatibility with local workers that still require the gather. The two-node correctness and performance measurements require the Hopper hosts.

```bash
ctest --test-dir build/mock -R '^test_(rdma_returns|return_copies|return_batch_sync)$' --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_benchmark_routing_worker test_return_exchange_cleanup test_inter_node_combine test_intra_node_combine
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Checking the post-combine barrier against H800 report 27

Update the Python worker and rebuild the native shared library on both nodes with `cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4`. Use the report 27 launch arguments on both nodes. Each rank should finish the inter-node combine kernel before its native `phase=iteration_done` completes. The native log reports the remote and same-node waits as `peer_wait_us` and `local_wait_us`. When the Python reader gather runs, `combine_done_us` measures that later same-node check-in.

For the performance comparison, use GPU 0 and iterations 1–4. Measure the last PCIe RX sample above 5% to inter-node combine start as in report 27, and compare full iteration time. Repeat the small two-node run with the return-copy, intra-node, RDMA-return and inter-node checks enabled to verify reuse across iterations.

Host checks on arm64 macOS 15.6.1 used a Debug mock build, Python 3.9.12 and CPU PyTorch 1.13.1. The native regression holds one of eight mock consumers back and checks when the other ranks can leave the barrier. The worker regression covers an empty iteration and a failed combine. Two-node GPU ordering, numerical checks and timing remain to be verified on Hopper.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_(benchmark_routing|c_api)$' --repeat until-fail:5 --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Checking staged NVLink forwarding against H800 report 28

Rebuild the native shared library on **both** Hopper nodes with `cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4`. The report 28 arguments select the early staged-forwarding path from iteration 1. For the numerical run, use 1,024 tokens, at least three iterations and `--check-projections`. Keep benchmark metadata validation and all four return/combine checks enabled. For timing, repeat the original 20,480-token, five-iteration run with 64 prepared chunks and `complete_round` on both nodes.

On node 0, use the end of each GPU’s local staging gather as the origin and compare iterations 1–4 across all eight GPUs. Report 28’s medians were 0.413 ms to the first positive own-source ready prefix, 0.890 ms to up-GEMM kernel start, 2.118 ms to the first outbound staged P2P copy, and 3.057 ms to the first peer-dependent prefix. Median full iteration time was 44.907 ms. Track the first peer-dependent prefix alongside the first copy to see when up-GEMM can actually use the forwarded rows. For an attribution capture, add `--nvlink_forward_prepared_nvtx_enabled=true` and look for `nvlink_prepared/local_receivers_ready` on the submission thread.

The eight-rank host regression holds one local installer and then withholds a same-index start reply. It checks the first cross-GPU payload, its device gather descriptor, and every mock RDMA receive buffer before releasing the reply. It exercises the atomic ring with local batch synchronization both enabled and disabled. These host checks use an Apple M1 Max on macOS 15.6.1 with a Debug native build. Two-node Hopper numerical validation and timing require the target machines.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:5 --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing test_dynamic_gather -j4
ctest --test-dir build/return-maps-tsan -R '^test_(benchmark_routing|dynamic_gather)$' --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Profiling up-GEMM submission after H800 report 29

Use the updated meon worker and select the updated QuACK checkout with `QUACK_ROOT` on both hosts. Add `--no-prepared-up-gemm --trace-up-launch` to reproduce the report 30 launch path. The diagnostic uses host timestamps and NVTX on the submission thread. It prints one `up_launch_timing` line per rank and iteration after the run. Iteration zero includes the first up launch. Its initial routing bind takes place during runner construction, outside the measured loop.

Use these arguments on each host, with the node's matching launcher.

```bash
args=(
    --num_iterations=5 --num_tokens=20480 --token_dimension=7168
    --nvlink_forward_prepared_batch_chunks=64
    --grouped-gemm-m-tile=128 --grouped-gemm-n-tile=256
    --grouped-gemm-output-dimension=2048 --grouped-gemm-max-swizzle-size=1
    --down-tile-m=192 --down-tile-n=128 --down-cluster-m=1 --down-max-swizzle-size=2
    --down-sm-count=124 --intra-node-combine-ctas=8
    --cpu-scatter-preparation --cpu-scatter-publication=threaded
    --router_local_input_early_ready_enabled=true --nvlink_forward_notification_scheduling_mode=complete_round
    --down-output-reset=end-of-iteration --nvlink_return_local_batch_sync_enabled=true
    --completion_timeout_ms=600000 --return-token-timeout=600 --dynamic-routing --benchmark-metadata-exchange
    --no-check-return-token-results --no-check-intra-node-combine
    --no-check-rdma-return-token-results --no-check-inter-node-combine --no-benchmark-metadata-validation
)
# Node 0
bash scripts/run_node0_torchrun.sh "${args[@]}" --no-prepared-up-gemm --trace-up-launch
# Node 1
bash scripts/run_node1_torchrun.sh "${args[@]}" --no-prepared-up-gemm --trace-up-launch
```

| Host field | Interval |
| --- | --- |
| `bind_routing_us` | Binding this iteration's live tensor views. Present when rebinding ran inside the loop. |
| `bind_to_up_call_us` | Wall time from return of the live-view binding to entry to the up launch call. The up call runs on the submission thread. For split staging, `up_gemm_bind_thread` identifies the thread that bound the views. Reported on nonempty iterations that rebind. |
| `coordinator_submit_us` | Entry to return of the main thread's executor submission. The existing `local_publication_timing` line measures work on the coordinator thread. |
| `up_call_us` | Entry to return of the up runner's launch call on the compute stream. |
| `publication_state_us` | First native publication-state query for a nonempty refreshed route. The startup probe and the recheck after scatter slab growth are outside this interval. |
| `compute_stream_entry_us` | Creating and entering the submission thread's up compute stream. With split staging and submission-thread binding this happens after the exchange is submitted on every refreshed route, including empty and inactive routes. Other early launches enter after arming or identifying scatter storage growth. |
| `format_metadata_stats_us` | Formatting the split exchange's counters and timing dictionary after the up runner returns. Empty and inactive routes format their reports after completing the ordinary payload. |
| `pre_key_us`, `plan_lookup_us` | Up call entry to the start of key construction, then key construction through the actual host plan-cache lookup. |
| `plan_build_us`, `after_plan_us` | On a miss, lookup through insertion of the new plan, including any cold compilation. On a hit, build time is zero. The final span runs from the resolved plan through host return from the launch. |

Group by `node`, `gpu` and `iteration`. Compare `source_index_rows` and `table_rows` with `plan_cache=hit` or `miss`. The four QuACK spans sum to `up_call_us` up to rounding. An empty table reports `plan_cache=empty`. A call that returns before looking up a plan reports `no_lookup`. Both omit the four inner spans.

In Nsight Systems, match `meon/up/bind_routing`, `meon/up/coordinator_submit` and `meon/up/up_call` with the current GPU's local ready-prefix H2D and the CUDA launch inside the up-call range. Across the eight node-0 GPUs and iterations 1–4, report 29 measured a median 415 µs from local publication to CUDA launch entry and 19 µs from entry to kernel start. Use this capture for attribution. Measure a subsequent optimization's iteration time with tracing disabled, and check GPU 0 Tensor Active through the first peer publication.

The Hopper numerical regression exercises a cold lookup, changed live extents, and reuse of the original plan for plain and SwiGLU up-GEMM.

```bash
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_gemm_gather_table.py -k gather_table_plan_observer)
```

Host verification on arm64 macOS 15.6.1 used Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock build. The Python suite ran 130 tests with eight skips, and the three native regressions passed. Both node launchers accepted the capture arguments in worker dry runs. The Hopper numerical regression and two-node timing capture require the target machines.

```bash
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s tests/python -q
ctest --test-dir build/mock -R '^test_(benchmark_routing|dynamic_gather|c_api)$' --output-on-failure
```

#### Prepared Hopper SwiGLU up-GEMM

Dynamic multi-buffer SwiGLU uses the prepared host plan automatically on SM90 when the selected QuACK checkout supplies `quack.hopper_swiglu_gather`. The worker prints `prepared_up_gemm=True` at setup. Passing `--prepared-up-gemm` explicitly requires that support on the current worker. Passing `--no-prepared-up-gemm` selects the report 30 launch path.

The first nonempty launch on each output allocation uses QuACK's ordinary plan lookup and dispatch. Later launches reuse the plan across changes in table and source-index length. With `--trace-up-launch`, these iterations report `plan_cache=prepared` and zero for `plan_lookup_us` and `plan_build_us`. On this path `pre_key_us` ends when QuACK selects the retained plan. Empty iterations report `plan_cache=empty`. If the output allocation grows, the next nonempty launch resolves a plan against the new storage.

On each Hopper host, select the updated QuACK checkout with `QUACK_ROOT`. Use the workload array above and set `launcher=scripts/run_node0_torchrun.sh` on node 0 and `launcher=scripts/run_node1_torchrun.sh` on node 1. Run matching commands together.

```bash
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_gemm_gather_table.py \
    -k 'prepared_swiglu_gather_live_prefixes or gather_table_plan_observer')
bash "$launcher" "${args[@]}" --num_tokens=1024 --num_iterations=3 --prepared-up-gemm \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
bash "$launcher" "${args[@]}" --prepared-up-gemm --trace-up-launch
for mode in --no-prepared-up-gemm --prepared-up-gemm; do
    bash "$launcher" "${args[@]}" "$mode"
done
```

Use the diagnostic run to verify reuse. Compare the two runs with host tracing disabled for performance. In Nsight Systems, measure each GPU from its first positive local gather-ready publication to its up-GEMM CUDA launch and kernel start. Check Tensor Active through the first peer publication and compare steady full-iteration times.

On an Apple M1 Max with macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1, the worker suite ran 132 tests with eight skips and all four Debug native regressions passed. Both node launchers accepted the prepared, baseline, traced and numerical commands in dry runs. The local environment lacks CUDA and CUTLASS DSL. The Hopper numerical regression and two-node timing comparison remain outstanding.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock -R '^test_(benchmark_routing|dynamic_gather|c_api|gemm_geometry)$' --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s tests/python -q
```

#### Three-view up-GEMM binding after H800 report 35

Use the same meon worker on both Hopper nodes. With `--prepared-up-gemm`, startup prints `prepared_up_launch_binding=True` when `QUACK_ROOT` points to the checkout with `bind_launch`. QuACK `e8fce5c` also supports prepared dispatch and prints `prepared_up_launch_binding=False` with this worker. Use that checkout as the baseline to isolate the binding change.

Set `args` to the 20,480-token workload above and `launcher` to the script for the current node. Run the numerical checks with the updated QuACK checkout, then repeat the two timing commands with each checkout selected on both nodes.

```bash
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_gemm_gather_table.py \
    -k prepared_swiglu_gather_live_prefixes)
bash "$launcher" "${args[@]}" --prepared-up-gemm --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
bash "$launcher" "${args[@]}" --prepared-up-gemm --trace-up-launch --log_level=warn
bash "$launcher" "${args[@]}" --prepared-up-gemm --num_iterations=220 --log_level=warn
```

In Nsight Systems, pair each node-0 GPU's first positive local ready publication with its up-GEMM kernel start in iterations 1–4. Report 35's median gap was 205.6 µs over 32 observations, and the median `meon/up/bind_routing` span was 90.4 µs. Also compare staging-gather completion to the first outbound NVLink copy (255.9 µs) and first usable peer prefix (1.203 ms). For the untraced run, compare the median and p95 of the slowest rank's pipeline time per steady iteration.

Local verification used an Apple M1 Max, macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Python suite ran 137 tests with eight skips, and all four selected Debug native tests passed. Both node launchers accepted the three worker commands above in dry runs. A host replay used all 32 steady route sizes from report 35 and stubbed GPU dispatch. Across 16 sources, the number of tensor views created through a warm bind and dispatch fell from 18 to three. Median worker bind time fell from 12.05 µs with QuACK `e8fce5c` to 3.49 µs. The final command below uses the local profile analysis files. GPU numerical correctness, kernel-start latency and two-node throughput still require Hopper.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock -R '^test_(benchmark_routing|dynamic_gather|c_api|gemm_geometry)$' --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B results/prepared-up-bind-host/replay.py results/h800-report-35/rank-timings.csv
```

#### Overlapping route installation with local staging after H800 report 36

Update meon and rebuild both shared libraries on both nodes. The Hopper build of `rdma_cpu_proxy_shared` also builds `router_metadata_exchange2`. Use the same QuACK checkout and the same 20,480-token arguments as report 36. Set `launcher` for each node and run the corresponding commands together. [Hopper workload arguments](#profiling-up-gemm-submission-after-h800-report-29)

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
bash "$launcher" "${args[@]}" --prepared-up-gemm --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
bash "$launcher" "${args[@]}" --prepared-up-gemm --trace-up-launch --log_level=warn
bash "$launcher" "${args[@]}" --prepared-up-gemm --num_iterations=220 --log_level=warn
```

Use the same Nsight capture settings as report 36 for the five-iteration command. Each eligible rank reports `metadata_before_staging=1` from iteration 1. This field identifies use of the split wait. The GPU timeline shows how much work actually overlapped. `exchange_metadata_us` ends when the submitting thread observes metadata readiness. `exchange_staging_us` ends when it returns from the full wait and includes any intervening host installation. The actual gather end is the end of the staging kernel on that GPU.

Match `meon/metadata/collect_route_views` and `meon/metadata/install_before_staging` on the submitting thread with `meon/up/bind_routing` on the coordinator. After `meon/metadata/wait_staging`, `meon/metadata/release_staged_input` requests local publication. Check that the first positive local prefix and the first staged peer copy follow the staging gather. Pair by GPU and iteration, using node 0's eight GPUs and iterations 1–4. Report 36 measured median gaps of 397.4 µs from staging end to up-kernel start, 162.5 µs from local-ready publication to up-kernel start, 275.5 µs from staging end to the first outbound staged NVLink copy, and 1.214 ms from staging end to the first usable peer prefix. Compare the median and p95 slowest-rank iteration times in the 220-iteration untraced run against meon `93f43da`.

Host verification used an Apple M1 Max running macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug suite passed 47 native tests and skipped six CUDA tests. All ten metadata-exchange host tests passed. Python ran 140 tests with eight skips. The eight-rank mock holds back staging on one receiver while the other seven progress and checks publication and forwarding order. It passed five repeated runs and a ThreadSanitizer run. The worker regression holds the bind open while the submitting thread releases staging, and injects failures at both handoffs. Both node launchers accepted all three commands in worker dry runs. Two-node numerical results and latency measurements require Hopper.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:5 --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Comparing up-GEMM binding threads after H800 report 37

Use the updated `python/rdma_proxy_worker.py` and `python/benchmark_metadata_backend.py` on both nodes with the native libraries and QuACK checkout from report 37. Use the 20,480-token `args` array from the profiling section. Set `launcher=scripts/run_node0_torchrun.sh` on node 0 and `launcher=scripts/run_node1_torchrun.sh` on node 1. Set the same `mode` on both hosts and run each command on both hosts together. Repeat with the other mode on the same build. [Workload arguments](#profiling-up-gemm-submission-after-h800-report-29)

```bash
mode=submission   # use coordinator for the report 37 baseline
bind_args=(--prepared-up-gemm "--up-gemm-bind-thread=$mode")

# Numerical check on each rank.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation

# Capture this run with the Nsight settings used for report 37.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=5 --trace-up-launch --log_level=warn

# Run outside Nsight and save both nodes' output.
set -o pipefail
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=220 --log_level=warn \
    2>&1 | tee "$(basename "$launcher" .sh)-$mode-220.log"
```

On iterations 1–4, verify `metadata_before_staging=1`, `up_gemm_bind_thread` equal to the selected mode, and `native_local_publication_growth=0` for a comparison with report 37. With `submission`, Nsight should show `meon/metadata/release_staged_input` ending before `meon/up/bind_routing`, followed by `meon/up/up_call` on the same host thread. Native gather-table publication and staged NVLink copies can proceed during binding. When scatter storage grows, the local request needs the new slab and can start only after rebinding it.

Pair node 0's eight GPUs by GPU and iteration. The primary interval is the end of the first positive local ready-prefix write to the GPU start of the up kernel. Report 37's median was **210 µs** over 32 observations. Also compare staging-gather end to the first local descriptor upload (142 µs), local ready-prefix completion (154 µs), first outbound staged NVLink copy (182 µs), up-kernel start (363 µs), and first usable peer-prefix completion (1,117 µs). For the 220-iteration runs, discard iterations 0–19, take the maximum `pipeline iteration ... elapsed_ms` across all 16 ranks for each remaining iteration, then compare the median and p95 of those 200 maxima.

Host verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Python suite ran 142 tests with eight skips. The Debug native suite passed 47 tests with six CUDA skips, and the metadata-exchange suite passed all ten tests. The worker regressions check the binding thread and stream, release order, empty and inactive routes, scatter slab growth, down-setup overlap and cancellation. Worker dry runs covered both node launchers, all eight local ranks, both modes and all three configurations above. Two-node numerical validation and GPU timings remain pending on H800.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Timing the release-to-bind gap after H800 report 38

Use the updated `python/rdma_proxy_worker.py`, `python/benchmark_metadata_backend.py` and `python/up_launch_timing.py` on both hosts with the report 38 native libraries and QuACK checkout. Use the same `args` array and node-specific `launcher` as in the binding comparison. Run each command on both hosts together. [Workload arguments](#profiling-up-gemm-submission-after-h800-report-29) · [Node launchers and numerical checks](#comparing-up-gemm-binding-threads-after-h800-report-37)

```bash
bind_args=(--prepared-up-gemm --up-gemm-bind-thread=submission)
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
# Use report 38's Nsight capture settings.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=5 --trace-up-launch --log_level=warn
# Run outside Nsight on both revisions and retain each node's log.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=220 --log_level=warn
```

Compare meon `9612b73` against `0869595` with submission-thread binding. Match node 0 GPUs and iterations 1–4 with `metadata_before_staging=1`, `up_gemm_bind_thread=submission` and `native_local_publication_growth=0`. Report 38's median gap from the end of `meon/metadata/release_staged_input` to the start of `meon/up/bind_routing` was 62.4 µs. On `9612b73`, the `meon/up/publication_state` and `meon/up/compute_stream_entry` ranges measured two parts of that interval. `meon/up/format_metadata_stats` starts after `meon/up/up_call` ends, after the host submission timestamp and before the early path joins down preparation. The three ranges appear only with `--trace-up-launch`.

The two prelaunch ranges add host tracing overhead to the release-to-bind measurement. To compare GPU milestones with the same instrumentation on both revisions, capture both with the same Nsight settings and omit `--trace-up-launch` on both.

Compare local-ready completion to up-kernel start (177.7 µs in report 38). From staging end, compare the first local descriptor upload (120.6 µs), local ready-prefix completion (132.1 µs), first outbound staged NVLink copy (159.4 µs), up-kernel start (308.5 µs) and first usable peer-prefix completion (1,099.4 µs). For throughput, discard iterations 0–19 from each untraced run and compare the median and p95 of the remaining per-iteration maxima across all 16 ranks. The `pipeline iteration` interval includes the deferred formatting.

Host verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1 with Debug builds. The Python suite ran 147 tests with eight skips. The native suite passed 47 tests with six CUDA skips, and all ten metadata-exchange tests passed. The worker regressions check that the submission timestamp excludes formatting, total pipeline time includes it, and failures drain the current generation. Both node launchers accepted the checked, traced and untraced arguments for all 16 rank mappings in worker dry runs. Two-node numerical validation and device timing require H800.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Overlapping compute-stream entry after H800 report 39

Deploy the updated `python/rdma_proxy_worker.py` on both hosts with the report 39 workload, native libraries and QuACK checkout. Compare against meon `9612b73`, with `--prepared-up-gemm --up-gemm-bind-thread=submission` on both revisions. Set `launcher` to the matching node script and use the profiling section's `args` array. [Workload arguments](#profiling-up-gemm-submission-after-h800-report-29) · [Checked run](#timing-the-release-to-bind-gap-after-h800-report-38)

```bash
bind_args=(--prepared-up-gemm --up-gemm-bind-thread=submission)
# Use the same Nsight capture settings for both five-iteration comparisons.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=5 --trace-up-launch --log_level=warn
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=5 --log_level=warn
# Measure throughput outside Nsight and retain both nodes' logs.
bash "$launcher" "${args[@]}" "${bind_args[@]}" --num_iterations=220 --log_level=warn
```

In the traced run, `meon/up/compute_stream_entry` should appear once per refreshed route on the submission thread, between the end of `meon/up/coordinator_submit` and the start of `meon/metadata/collect_route_views`. On a nonempty active route, staging release still precedes the publication-state query, routing bind and up call. In report 39, stream entry took a median 38.7 µs inside the 64.9 µs release-to-bind interval. The earlier interval from coordinator submission returning to route-view collection was at least 220 µs in each of the 32 observations.

Use the captures without `--trace-up-launch` for the GPU timing comparison. Pair node 0 GPUs and iterations 1–4 and measure from each GPU's local staging-graph end. Report 39's traced medians were 128.7 µs to the first local descriptor upload, 142.7 µs to local prefix completion, 202.0 µs to the first outbound staged NVLink copy, 305.2 µs to up-kernel start and 1,147.8 µs to the first usable peer prefix. The local-prefix-to-kernel median was 163.2 µs. Check that the kernel starts earlier while forwarding and the first usable peer prefix keep pace. For throughput, discard the first 20 iterations and compare the median and p95 of the remaining per-iteration maxima across all 16 ranks.

Host checks used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and Debug builds. The worker tests exercise the stream selected during exchange, binding and launch, restoration for fallback and failed iterations, and cancellation of setup queued before a failed stream entry. Both launchers accepted the checked, traced, timing and throughput arguments for all 16 rank mappings in worker dry runs. Numerical validation and latency measurements for this change remain pending on the two H800 nodes.

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
```

#### Reusing down-GEMM identity indices after H800 report 40

On node 0 GPU `0000:56:00.0`, iteration 4 had 164,376 packed rows. In report 40
a host `cudaMalloc` took 8.030 ms immediately before the setup-stream
`arange_cuda_out<int>`. The GPU gap from up-GEMM end to down-GEMM start was
5.487 ms, compared with 28 µs on the preceding iteration.

Deploy the updated worker and select the updated QuACK checkout with `QUACK_ROOT`
on both hosts. Rerun the smaller checked workload and the five-iteration capture
with the same arguments and profiling settings as report 40. At 20,480 tokens,
the startup line should show `identity_index_capacity=2621440`, or 10 MiB of
int32 indices per GPU. A value of zero selects QuACK's ordinary per-route
preparation. This also works with older QuACK checkouts and when the optional
startup reservation runs out of GPU memory. [Checked workload and launch arguments](#timing-the-release-to-bind-gap-after-h800-report-38)

For iterations 1–4, inspect each GPU's down setup for the identity `arange`.
With the reservation active, that fill should appear only during initialization.
Compare the up-end to down-start gap on the same GPU and iteration, especially
GPU `0000:56:00.0` iteration 4. A remaining `cudaMalloc` in that interval
warrants separate allocation attribution.

On Hopper, the worker composition test exercises the shared vector through
threaded scatter and deferred down setup. QuACK's gather-table test also
checks invalid views, numerical output and CUDA graph replay.

```bash
python -m unittest discover -s tests/python -p test_worker_composition.py
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_gemm_gather_table.py -k wave_ready_publication_tail_and_replay)
```

Host verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1.
The Python suite ran 149 tests with eight skips. The Debug native suite passed
47 tests with six CUDA skips, and the exchange suite passed all ten tests.
A CPU replay of QuACK input preparation checked borrowed and ordinary indices
for changing counts, including invalid layouts. Two-node H800 numerical results
and a post-change timing capture remain pending.

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
```

#### Up-GEMM gather table reuse

The Debug mock regression starts the host and device tables with different nonzero values. It checks all 34 fields of each published row in a 16-source route, the ready count and the untouched suffix across route changes and an empty iteration. The cancellation regression checks that the visible local row survives and the remaining rows become empty descriptors. [Native gather tests](../tests/native/test_dynamic_gather.cpp)

Host verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The native suite passed 47 tests and skipped six CUDA tests. All ten metadata-exchange host tests passed. The Python suite ran 132 tests with eight skips.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s tests/python -q
```

The CUDA regression and the two-node numerical and timing runs are pending on Hopper. The native regression reads back the published descriptor as the active source changes across three iterations. Build and run it from the meon root on each host.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" -j4 --target rdma_cpu_proxy_shared test_dynamic_gather
ctest --test-dir "${RDMA_PROXY_BUILD_DIR:-build-hopper}" -R '^test_borrowed_routing_upload_cuda$' --output-on-failure
```

Use the 1,024-token projection and return checks in the preceding section, then repeat the 20,480-token report 31 capture with the same launch and tracing options. Compare iterations 1–4 on each GPU from local staging gather completion to the first local descriptor upload, the first positive ready count, the first outgoing staged NVLink copy and the up-GEMM kernel start.

#### Batched route views after H800 report 32

Update the Python worker and rebuild the exchange library on each Hopper node. The worker discovers the batched getter during setup. Run the 1,024-token projection and return checks first, then repeat the report 32 workload at 20,480 tokens per GPU. Use the same `args` and node-specific `launcher` as in the [prepared up-GEMM check](#prepared-hopper-swiglu-up-gemm).

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
bash "$launcher" "${args[@]}" --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
bash "$launcher" "${args[@]}"
```

Look for `route_view_mode=batched` on each rank. For a paired measurement, run the same updated worker with `MEON_BENCHMARK_METADATA_LIBRARY` pointing to the saved report 32 exchange library on each host. That run reports `per_source` and measures the 18 calls for the receiver route. Compare `view_collection_us` and total `install_us` for each GPU in iterations 1–4. In Nsight, compare local staging gather completion to the first local gather-table upload, the first positive ready count, the up-GEMM kernel start and the first outgoing staged NVLink copy. To see the collection itself in the timeline, add `--trace-up-launch` on both nodes and capture NVTX in both comparison runs.

Host verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The exchange suite checks native and ctypes layouts, source-rank order, pointer identity, empty generations and rejection of mixed epochs. All ten exchange host tests passed. The Debug meon suite passed 47 tests and skipped six CUDA tests. The Python suite ran 133 tests with eight skips. CUDA compilation, two-node numerical checks and GPU timing require the Hopper hosts.

```bash
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s tests/python -q
```

#### Earlier up-GEMM submission after H800 report 33

Update `python/benchmark_metadata_backend.py`, `python/rdma_proxy_worker.py` and `python/up_launch_timing.py` together on both nodes. Use the same QuACK checkout, native libraries, routing seed, workload array and node-specific launcher for both builds. The baseline worker is meon `471bd35`. [Workload and launcher setup](#prepared-hopper-swiglu-up-gemm)

```bash
bash "$launcher" "${args[@]}" --num_tokens=1024 --num_iterations=3 --prepared-up-gemm \
    --check-projections --check-return-token-results --check-intra-node-combine \
    --check-rdma-return-token-results --check-inter-node-combine --benchmark-metadata-validation
bash "$launcher" "${args[@]}" --prepared-up-gemm --trace-up-launch
bash "$launcher" "${args[@]}" --prepared-up-gemm --num_iterations=220
```

Capture the five-iteration command with the same Nsight settings as report 33. On node 0, across eight GPUs and iterations 1–4, the baseline median from the end of `meon/up/bind_routing` to the start of `meon/up/up_call` was 58.7 µs. The first positive local ready prefix was already visible before binding began in 26 of the 32 samples. The median from that prefix to the up kernel starting was 235.2 µs.

For the updated worker, check that `meon/up/coordinator_submit` occurs during the exchange, before `meon/metadata/collect_route_views`. Read `bind_to_up_call_us` in the worker log and compare the same NVTX boundaries across both captures. Measure the GPU interval from first positive local prefix to up kernel start and inspect Tensor Active from kernel start through the first peer prefix. Also compare local staging-gather completion to the first local descriptor upload, the first outgoing NVLink copy and the first usable peer prefix. Report 33 measured a median 1.284 ms to that peer prefix. For the untraced run, take the slowest rank's pipeline time per steady iteration and compare the median and p95 between builds.

Local verification used an Apple M1 Max, macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Python suite ran 136 tests with eight skips. The Debug native suite passed 47 tests and skipped six CUDA tests. All ten exchange host tests passed. Both launchers' worker arguments passed `--dry-run` for the three commands above. The two-node numerical, GPU timing and throughput checks require Hopper.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

#### Timing forward RDMA after H800 report 46

Rebuild the payload library on both H800 nodes with `cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4`. The two-node launchers enable early forward RDMA for refreshed direct benchmark routes. This capture used coordinator startup for iteration zero. For a correctness run, use the two-node benchmark metadata workload with `--check-projections` and the return/combine checks enabled.

For timing, repeat the report 46 command on both nodes with the same seed, shapes and GPU placement. Keep `--trace-up-launch` and append `--nvlink_forward_prepared_nvtx_enabled=true` to both commands. Use `--router_benchmark_early_forward_rdma_enabled=false` on both nodes for the baseline and `true` for the early run. Enable CUDA and NVTX capture in Nsight Systems. On each rank, compare the following intervals for iterations 1–4 of the five-iteration run.

| From | To | Measurement |
| --- | --- | --- |
| `meon/metadata/ready` | `rdma/first_forward_post` | Host observation of exchange completion to the first successful forward data post across this rank’s QPs. The post marker excludes metadata traffic, reverse writes and empty-transfer markers. |
| `meon/metadata/ready` | `router/first_remote_ready_prefix` | Host submission of the first gather prefix containing a nonempty range from another node. Follow the preceding ready write on the publication stream to measure device execution. A route with no remote rows has no such marker. |

Both native markers carry the zero-based iteration as the NVTX payload. Also compare local gather completion to the first local ready write and up-GEMM start on the same GPU. The complete-round schedule can continue serving local work after the first RDMA write lands.

Host verification used arm64 macOS 15.6.1, Debug mock transport, and CPU PyTorch 1.13.1 with Python 3.9.12. The eight-rank mock test holds a peer reply or local staging, checks payload bytes and write/marker counts across generations, rejects a stale peer reply, and interrupts a pending peer exchange at shutdown. It also passed under ThreadSanitizer. Device publication timing, numerical checks and verbs posting latency require the two-node Hopper run.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_benchmark_routing$' --repeat until-fail:5 --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
```

### Two-node test on Hopper

Start these commands concurrently. The addresses below are the checked-in Hopper profile. If your hosts have different addresses, use node 0's rendezvous address for `MASTER_ADDR` in both shells and the opposite host's proxy address for each `PEER_HOST`.

Run on **node 0**.

```bash
export MASTER_ADDR=28.59.80.49 MASTER_PORT=29500 PEER_HOST=29.162.224.226
bash scripts/run_node0_torchrun.sh --num_tokens=1024 --num_iterations=3 --check-projections
```

Run on **node 1**.

```bash
export MASTER_ADDR=28.59.80.49 MASTER_PORT=29500 PEER_HOST=28.59.80.49
bash scripts/run_node1_torchrun.sh --num_tokens=1024 --num_iterations=3 --check-projections
```

Each launcher should exit successfully, and every worker should print `Projection numerical checks passed: iteration=2`. The two-node run also checks the reverse RDMA path and prints `RDMA return transport check: PASSED`.

## Forward and backward CTA budgets

Host verification used an Apple M1 Max running macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug mock build had CUDA and verbs disabled. The native suite passed 50 tests and skipped eight. The Python suite passed 399 tests and skipped 25. The tests cover paired table offsets and prefixes, cancellation, saved route replay, profile overrides and both combine launches.

The standalone schedule test also passed under AddressSanitizer and UndefinedBehaviorSanitizer. A CPU comparison against QuACK `d57a58d` matched both tables and prefixes for 148 cases using 192 rows per cluster, 14 column groups and four work IDs per group.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -g -O1 -fsanitize=undefined,address -fno-omit-frame-pointer -I native/include native/src/down_wave_schedule.cpp tests/native/test_down_wave_schedule.cpp -o build/mock/test_forward_dx_waves_asan
build/mock/test_forward_dx_waves_asan
git diff --check
```

The following GPU and transport checks remain outstanding. After rebuilding and installing on both H800 hosts, run the dX numerical and publication test on one GPU. Use the [two-node launcher](python-library.md#compare-on-two-h800-nodes) on both hosts for the two example commands.

```bash
PYTHONPATH=tests/python python -m unittest -v test_backward_activation.HopperBackwardTests.test_input_gradient_scatter_add_and_wave_publication
budgets=(--forward-down-sm-count=120 --forward-intra-node-combine-ctas=12)
"${launch[@]}" examples/run_meon4.py --num_iterations=2 --check "${budgets[@]}"
"${launch[@]}" examples/run_forward4.py --num_iterations=2 --check "${budgets[@]}"
```

With the [H800 profile](python-library.md#forward-down-gemm-and-intra-node-combine-budgets), check for `paired_dx=True` during training and `paired_dx=False` during forward-only setup. For Nsight Systems, repeat without `--check` and add `--forward-sleep-ms=2.0 --trace-up-launch`. On a full route, expect 120 and 12 CTAs for forward down GEMM and intra-node combine. Verify 124 and 8 for backward dX and intra-node combine. Repeat with 128 and 4 for forward to exercise a larger backward combine grid.

## Pooled early publication on H800

Report 48 used the pooled kernel with ordinary host dispatch. The following checks exercise the prepared pooled kernel, native early publication and batched pooled uploads on that workload. On both hosts, use the updated meon checkout, point `QUACK_ROOT` at the updated QuACK checkout, and rebuild the native library. The single-GPU checks cover repeated bindings, a polling kernel released with empty descriptors, and weighted projection and combine.

```bash
export QUACK_ROOT="${QUACK_ROOT:-$PWD/../quack_for_communication_overlap}"
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared test_pooled_gather -j8
CUDA_VISIBLE_DEVICES=0 ctest --test-dir "${RDMA_PROXY_BUILD_DIR:-build-hopper}" \
    -R '^test_pooled_gather_cuda$' --output-on-failure
(cd "$QUACK_ROOT" && CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_gemm_gather_table.py -k prepared)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=tests/python python -m unittest \
    test_worker_composition.CompositionCudaTests.test_hopper_drains_early_up_with_empty_descriptors \
    test_worker_composition.CompositionCudaTests.test_pooled_hopper_weighted_streamed_composition
```

Set `launcher=scripts/run_node0_torchrun.sh` on node 0 and `launcher=scripts/run_node1_torchrun.sh` on node 1. Run each matching command together. The first run checks the projections, metadata and return path with 1,024 tokens. Capture the second with the same Nsight Systems options and GPU metrics as report 48.

```bash
args=(--token_dimension=7168 --nvlink_forward_prepared_batch_chunks=32
      --grouped-gemm-m-tile=128 --grouped-gemm-n-tile=256 --grouped-gemm-output-dimension=2048
      --grouped-gemm-max-swizzle-size=1 --down-tile-m=192 --down-tile-n=128 --down-cluster-m=1
      --down-max-swizzle-size=4 --down-sm-count=124 --intra-node-combine-ctas=8
      --cpu-scatter-preparation --cpu-scatter-publication=threaded --router_local_input_early_ready_enabled=true
      --nvlink_forward_notification_scheduling_mode=complete_round --down-output-reset=end-of-iteration
      --nvlink_return_local_batch_sync_enabled=true --completion_timeout_ms=600000 --return-token-timeout=600
      --dynamic-routing --benchmark-metadata-exchange --inter-node-combine-ctas=132 --log_level=warn
      --prepared-up-gemm --up-gemm-bind-thread=submission)
timing=(--num_tokens=8192 --no-check-return-token-results --no-check-intra-node-combine
        --no-check-rdma-return-token-results --no-check-inter-node-combine --no-benchmark-metadata-validation)

bash "$launcher" "${args[@]}" --pooled-up-gemm --num_tokens=1024 --num_iterations=3 \
    --check-projections --check-intra-node-combine --check-inter-node-combine \
    --check-return-token-results --check-rdma-return-token-results --benchmark-metadata-validation
bash "$launcher" "${args[@]}" "${timing[@]}" --pooled-up-gemm --num_iterations=5 \
    --trace-up-launch --benchmark-ready-up-gemm

for layout in --no-pooled-up-gemm --pooled-up-gemm; do
    bash "$launcher" "${args[@]}" "${timing[@]}" "$layout" --num_iterations=30
done
```

On a refreshed, nonempty route look for `early_up_launch=1`, `native_local_publication=1` and, once the plan is warm, `plan_cache=prepared`. In Nsight Systems, compare local staging completion to the first positive ready write and to up-kernel start on the same GPU. Compare Tensor Active over the same part of the live kernel in each trace. The final all-ready replay times both kernels on identical input. For end-to-end performance use the untraced runs and compare the median of the slowest rank's pipeline time per iteration across both nodes, excluding iteration zero.

For submission counts, append `--nvlink_forward_notification_scheduling_diagnostics=true --log_level=info` and subtract consecutive `gather_metadata_submissions_total` values on the same rank. Each positive pooled prefix with the settings above issues one metadata batch and one four-byte ready copy on the publication stream. The initial zero reset is a separate ready update. Nsight Systems' CUDA API timeline shows the two submissions. The GPU timeline may display individual ranges within a batch.

On node 0, GPU 0, iteration 2 of report 49, 17 positive prefixes carried 136 pooled index ranges, 17 compact descriptor ranges and 17 original descriptor ranges. A CPU mock with the same ten ranges per flush counted 17 metadata submissions and 17 positive ready writes (34 calls, previously 187). The `pooled_index_uploads_total` and `pooled_table_uploads_total` deltas count ranges inside the batches. Compare elapsed time to the first positive ready write and the slowest rank's pipeline time per iteration to measure the effect on H800.

Host verification used a Debug mock build on Apple M1 Max, macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The meon native suite passed 47 tests and skipped seven CUDA tests, including the new pooled publication GPU test. The pooled and dynamic gather regressions each passed five consecutive runs under ThreadSanitizer. The Python suite ran 150 tests with eight skips. The metadata exchange host suites passed, as did the three host tests for QuACK's Hopper communication benchmark (two GPU tests skipped). Earlier worker dry runs covered both node launchers and all 16 rank mappings. The CUDA publication test, Hopper numerical checks and two-node timings require the target hardware.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
cmake --build build/return-maps-tsan --target test_pooled_gather test_dynamic_gather test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_(pooled_gather|dynamic_gather)$' --repeat until-fail:5 --output-on-failure
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
ctest --test-dir build/exchange-host --output-on-failure
ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 \
    /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
(cd "$QUACK_ROOT" && PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests -p test_hopper_communication_bench.py -v)
```

### Weighted up-GEMM binding after H800 report 54

For the two-node timing comparison, deploy the updated Python worker on both hosts and repeat the 8,192-token weighted run with threaded CPU scatter, 64-chunk forwarding, submission-thread binding and the same validation settings as report 54. With `--trace-up-launch`, inspect the CUDA launches inside `meon/up/bind_routing` for the disappearance of the weight stack's `CatArrayBatchedCopy` kernel. Across the eight node 0 GPUs in iterations 1–4, report 55 recorded zero weight-stack launches and a median of 158 µs from the first positive local ready write to up-GEMM start, compared with 32 launches and 276 µs in report 54. Measured from the later of the host metadata-ready marker and the end of local GPU staging, the median up-GEMM start moved from 502 to 355 µs and the first outbound NVLink copy from 226 to 227 µs.

Host verification used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock build. The routing tests exercise CPU-scatter warmup, both GPU-scatter weight lookups and cache invalidation when consecutive routes have the same extents.

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake --build build/mock -j4
ctest --test-dir build/mock -R '^(test_cpu_scatter|test_route_weights|test_dynamic_gather|test_benchmark_routing)$' --output-on-failure
```

### Timing the last local staging release after H800 report 55

On each Hopper node, update the Python worker and rebuild the payload library with `cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4`. Repeat the report 55 launch with `--trace-up-launch`, 64 chunks, and the same check settings. Capture CUDA and NVTX on node 0. The worker enables the native release ranges independently of the detailed per-batch NVLink tracing.

The `router/staging_release/` NVTX labels carry the zero-based iteration. `arm_up` covers the ready-row reset and ordering the compute stream after its event. `scatter_setup` times the submitting thread inside `configure_cpu_scatter_async`. Packing continues on its worker. `wait_previous_local` times a previous local request when present. `scheduler_reset` and `stream_sync` time the scheduler begin/reset and the publication-stream synchronization separately. The `input_requested` marker follows the successful local gather request and, in the prepared forwarding configuration, the NVLink producer wake.

From the repository root, export one node's capture and print the timings on the last GPU to reach that marker in each iteration. Replace `node0.nsys-rep` with the capture filename.

```bash
nsys export --type sqlite --output node0.sqlite node0.nsys-rep
sqlite3 -readonly -header -column node0.sqlite '.read scripts/staging_release.sql'
```

The query ranks absolute timestamps on that node and shows the matching CUDA device. Check `ranks_seen` against the eight expected ranks for this workload. Equal latest timestamps produce a row for each tied rank. Optional phases have blank timings. Use `boundary_ns` to locate the wake in the trace and compare it with the start of the first local descriptor upload, its positive ready write, the first outbound staged peer copy, and up-GEMM start.

On a full older capture, the query can use the Python staging-release return as the rank boundary. It numbers the refreshed releases starting at iteration 1. On that rank, `legacy_wait_to_sync_us` spans the host interval from the end of `cudaStreamWaitEvent` to the start of `cudaStreamSynchronize`. This includes scatter setup, scheduler preparation, and their intervening host work. In report 55, the last returning GPUs for iterations 1–4 were 4, 4, 7 and 4. Their release calls took 142.0, 77.2, 64.4 and 50.7 µs, with 91.9, 51.4, 37.0 and 18.7 µs in that interval.

Local verification used arm64 macOS 15.6.1, CPU PyTorch, and the Debug mock build. All six targeted native tests passed. The Python suite passed 147 tests and skipped eight. The SQL regression exercises iteration payloads, incomplete requests and the older capture format.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock -R '^test_(config|benchmark_routing|cpu_scatter|dynamic_gather|pooled_gather|prepared_forwarding)$' --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Measuring the scatter route lock after H800 report 57

In report 57, CPU scatter setup on the last rank to wake forwarding took 62.3, 5.4, 19.8 and 39.9 µs in iterations 1–4 on node 0. To measure how much of that time goes into acquiring `forwarding_routes_mutex_`, rebuild the native library on both H800 nodes with `cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4`. Repeat the report 57 run with its existing `--trace-up-launch`, 64-chunk batches and check settings. Export the node 0 capture and run [the same SQLite query](../scripts/staging_release.sql).

| Column | What the last rank was doing |
|---|---|
| `scatter_route_lock_wait_us` | Acquiring the shared route lock in `configure_cpu_scatter_async`. The query matches the `router/scatter_route_lock_wait` range to its enclosing scatter setup on the submitting thread. |
| `scatter_after_route_lock_us` | Finishing registration and returning to the caller, from acquisition completion to the end of `scatter_setup`. The scatter worker builds the lookup independently. |
| `peer_transport_overlap_us` | Portion of the acquisition interval during which peer transport held the same mutex exclusively. The `router/peer_transport_route_lock_held` range on the transport thread covers protected work after acquisition and carries the iteration number. |

A long acquisition with a similarly long overlap identifies peer transport as a candidate for narrowing the lock scope. A blank overlap means the capture lacks a complete matching measurement. A measured overlap below 0.05 µs rounds to 0.0. Reports 55 and 57 predate the lock ranges and retain their original timings with these three columns blank.

Host verification used arm64 macOS 15.6.1, a Debug mock build and CPU PyTorch 1.13.1. The native suite passed 47 tests and skipped seven CUDA tests. The Python suite passed 148 and skipped eight. Measuring contention on H800 requires the new node 0 capture.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Comparing startup after H800 report 58

In report 58 on node 0, the peer transport writer overlapped 80.4% of the total time CPU scatter spent acquiring the route lock across eight GPUs and refreshed iterations 1–4. On the last GPU to request local input in each iteration, the overlaps were 95.2, 36.1, 16.5 and 22.5 µs. The split transport path now builds the remote receive chunks and NVLink masks under a shared lock. With prepared local forwarding, `router/peer_transport_route_lock_held` measures the subsequent exclusive publication and counter reset.

Rebuild the payload library on both H800 nodes and repeat the report 58 run with `--trace-up-launch`, 64-chunk batches and the same check settings.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
```

Use the last-rank query above to compare `scatter_route_lock_wait_us` and `peer_transport_overlap_us`. In the GPU timeline, measure from the later of metadata readiness and local staging completion on each rank to the first local gather-table upload and positive ready write, up-GEMM launch and kernel start, and first outbound staged NVLink copy. Compare iterations 1–4 with report 58. [Timing query](../scripts/staging_release.sql)

Host verification used arm64 macOS 15.6.1, Debug mock transport and CPU PyTorch 1.13.1. The native suite passed 47 tests with seven CUDA skips, the exchange host suite passed all ten, and the Python suite passed 148 with eight skips. The benchmark routing regression also passed under ThreadSanitizer. It holds a scatter reader during receive-table construction, checks the published tables and QP counts, and attempts to install the prepared tables in a later iteration. Measuring the effect on GPU startup requires a new H800 capture.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Timing native route installation after H800 report 59

In report 59, each local staging graph had finished when its rank entered `meon/metadata/install_before_staging`. Across eight node 0 GPUs and iterations 1–4, that call took a median of 74.6 µs. The first traced CUDA API on the submitting thread began 36.4 µs after entry.

With `--trace-up-launch`, the refreshed before-staging installer emits the following host NVTX ranges under `router/route_install/`. Each carries the current iteration number.

| Range | Measured work |
|---|---|
| `remote_x3_x4` | Validate and copy the incoming same-index peer’s token IDs and GPU masks, including the split path’s mask check. |
| `expert_views` | Check the incoming expert-list descriptors and build their host views across all sources. |
| `source_route_validation` | Validate and borrow the local GPU’s outgoing host route. |
| `route_lock_wait`, `expert_lock_wait` | Acquire the exclusive forwarding route mutex and the expert token-head mutex, respectively. Each range ends at acquisition. |
| `down_worker_wait`, `scatter_worker_wait` | Quiesce the previous down-wave and threaded CPU scatter workers during install. Each range measures the call, including its mutex and bookkeeping, when that worker is configured. |

Rebuild the payload library on both H800 nodes and repeat the report 59 launch with its 64-chunk batches, existing check settings and `--trace-up-launch`. Export the node 0 capture and run the per-GPU query from the repository root. [Route install query](../scripts/route_install.sql)

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
# After the two-node run, substitute the node 0 capture filename.
nsys export --type sqlite --output node0.sqlite node0.nsys-rep
sqlite3 -readonly -header -column node0.sqlite '.read scripts/route_install.sql'
```

The query prints one row per closed `install_before_staging` range. `install_start_ns` locates the call in the timeline. Compare the phase columns with `before_first_cuda_us`. The `other_before_cuda_us` column measures the part of that interval outside the captured phases. A blank indicates unavailable data or an optional worker. For older captures, the query can recover the iteration from the same thread’s following staging release. Report 59 provides the total and first-API baseline for all 32 installs. Report 60 captured all seven phases.

On arm64 macOS 15.6.1 with Debug mock transport and CPU PyTorch 1.13.1, the native suite passed 47 tests with seven CUDA skips, and the Python suite passed 150 with eight skips. A host NVTX callback recorder observed all seven phase labels with iteration payloads across the mock routing and scatter tests. The report regression checks thread and iteration attribution, optional phases and intervals crossing the first CUDA API.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Comparing the incoming peer copy with H800 report 60

Report 60 measured a median of 12.9 µs in `remote_x3_x4` across the eight GPUs on node 0 and refreshed iterations 1–4. The rank that made the last local input request in each iteration spent 11.4–14.2 µs there. With `--no-benchmark-metadata-validation`, the split installer now checks token bounds and nonzero masks while copying the incoming rows into reusable storage. It keeps x3 in the exchange’s 32-bit format until the transport worker builds its chunks. Full metadata validation also checks uniqueness and row order. [Receive copy](../native/src/router_routing.cpp) · [Routing regression](../tests/native/test_benchmark_routing.cpp)

For the hardware comparison, rebuild the payload library on both H800 nodes and repeat the report 60 launch with its 64-chunk batches, weighted contributions, existing check settings and `--trace-up-launch`. In the new node 0 export, compare `remote_x3_x4_us` across ranks and on the last rank identified by `staging_release.sql`. From the later of each GPU’s local staging completion and host metadata readiness, report 60 medians were 183.1 µs to the first local descriptor upload, 192.7 µs to its ready write, 201.8 µs to the first outbound staged NVLink copy, 320.1 µs to the up-GEMM launch API and 334.4 µs to kernel start. These are the baseline for the outstanding two-node measurement. [Route installer timings](../scripts/route_install.sql) · [Last local request](../scripts/staging_release.sql)

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
```

Local verification used arm64 macOS 15.6.1, Debug mock transport and CPU PyTorch 1.13.1. The native suite passed 47 tests with seven CUDA skips. The exchange host suite passed all ten tests, the Python suite passed 150 with eight skips, and the routing regression passed under ThreadSanitizer. The regression covers both validation modes, caller buffer overwrite after installation, rejection followed by retry, reuse across route sizes, and mask publication across generations.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Profiling scatter registration after H800 report 61

In report 61, GPU 4 made the last local input request in iteration 4, 84.2 µs after the next rank. Its CPU scatter registration took 119.2 µs, including 118.1 µs after acquiring the shared forwarding-route lock. Under `--trace-up-launch`, five NVTX ranges now measure that part of registration on the submitting thread. Each carries the installed route's iteration number. The scatter worker builds the actual lookup and packs rows on its own thread.

| Range under `router/scatter_setup/` | Interval measured |
|---|---|
| `expert_lock_wait` | Acquisition of `expert_token_heads_mutex_`, ending as soon as the submitting thread has the lock. |
| `lookup_job` | Validate the scatter binding, construct the worker's lookup job and bind the live scatter addresses and weights. |
| `slab_setup` | Configure the threaded scatter slab, including worker startup if needed. |
| `worker_lock_wait` | Acquisition of `cpu_scatter_worker_mutex_`. |
| `enqueue_and_notify` | Check worker state, queue the lookup job and notify the worker while holding its mutex. |

Use the same site environment on each H800 node as in report 61. Rebuild the shared library in the launcher's build directory on both hosts. The Bash array reproduces the worker arguments from that capture.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4

args=(
    --num_iterations=5 --num_tokens=8192 --token_dimension=7168
    --nvlink_forward_prepared_batch_chunks=64
    --grouped-gemm-m-tile=128 --grouped-gemm-n-tile=256
    --grouped-gemm-output-dimension=2048 --grouped-gemm-max-swizzle-size=1
    --down-tile-m=192 --down-tile-n=128 --down-cluster-m=1 --down-max-swizzle-size=4
    --down-sm-count=124 --intra-node-combine-ctas=8
    --cpu-scatter-preparation --cpu-scatter-publication=threaded
    --router_local_input_early_ready_enabled=true --nvlink_forward_notification_scheduling_mode=complete_round
    --down-output-reset=end-of-iteration --nvlink_return_local_batch_sync_enabled=true
    --completion_timeout_ms=600000 --return-token-timeout=600 --dynamic-routing --benchmark-metadata-exchange
    --no-check-return-token-results --no-check-intra-node-combine --inter-node-combine-ctas=132
    --no-check-rdma-return-token-results --no-check-inter-node-combine --no-benchmark-metadata-validation
    --trace-up-launch --up-gemm-bind-thread=submission --prepared-up-gemm --pooled-up-gemm
    --weighted-contributions --log_level=warn
)
```

On node 0, enable process-tree CPU scheduling in the Nsight capture. This includes the torchrun workers and their native threads. The command retains GPU 0 Tensor Active sampling at 10 kHz and graph-level CUDA tracing. On node 1, run its usual launcher with the same array. [Nsight Systems CLI options](https://docs.nvidia.com/nsight-systems/UserGuide/#cli-profile-command-switch-options)

```bash
# Node 0
nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph --sample=none --cpuctxsw=process-tree \
    --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 --output=h800-scatter-node0 \
    bash scripts/run_node0_torchrun.sh "${args[@]}"

# Node 1
bash scripts/run_node1_torchrun.sh "${args[@]}"
```

Export the node 0 capture and run the last-rank query from the checkout.

```bash
nsys export --type sqlite --output h800-scatter-node0.sqlite h800-scatter-node0.nsys-rep
sqlite3 -readonly -header -column h800-scatter-node0.sqlite '.read scripts/staging_release.sql'
```

For iterations 1–4, check that `ranks_seen` is eight. The five `scatter_*_us` phase columns measure elapsed host time. `scatter_other_after_route_lock_us` is the rest of the post-lock interval and is blank if any phase is missing. In the Nsight timeline, select the CPU thread `scatter_tid` at `scatter_setup_start_ns` and align its scheduling track with the nested ranges. A long lock acquisition can include time the submitter spent off CPU. Compare the last request with the first outbound NVLink copy, the first positive local gather-ready write and the up-GEMM launch and kernel start. [Last-rank query](../scripts/staging_release.sql)

Local verification used arm64 macOS 15.6.1, Debug mock transport and CPU PyTorch. The native suite passed 47 tests with seven CUDA skips. The Python suite passed 152 tests with eight skips. A host NVTX recorder observed the five phases in order in 19 split-route registrations. In the weighted scatter test it also observed the slab range close on an invalid size and all five phases on retry. The query reproduced all 17 previous output columns for reports 55 and 57–61. The H800 scheduling measurement requires a new node 0 capture.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Comparing the first staged NVLink batch with H800 report 62

On node 0 in report 62, the last local-input request followed the latest prerequisite across eight GPUs by 167–229 µs in iterations 1–4. The prerequisite for each GPU is the later of its `meon/metadata/ready` mark and the end of its staging graph. The first outbound staged GPU copy followed the last request by another 25–44 µs.

With the local staging handoff, `--trace-up-launch` marks `router/staging_release/local_forwarding_requested` before full route-view collection. The existing `router/staging_release/input_requested` still measures the request for this GPU's own gather rows. Rebuild the payload target on both Hopper hosts to build both shared libraries, deploy the matching Python worker, and use the same arguments and Nsight capture as in the preceding section.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
```

Compare the first physical NVLink copy against the latest prerequisite for each iteration. Report 62 measured 236, 238, 261 and 192 µs, respectively. For the up-GEMM, compare each GPU against its own prerequisite. The baseline medians over the 32 GPU-iterations were 197 µs to the first positive local prefix, 351 µs to GPU kernel start, and 1,185 µs to the first peer-dependent prefix. Compare the GPU 0 Tensor Active gap and full iteration time with the same 64-chunk batches and batch-start handshake. These timings come from the original capture. Post-change timings and a two-node weighted projection and return check require the H800 hosts.

The Debug mock test on arm64 macOS 15.6.1 holds one of eight staging events pending and delays that rank's compute-route installation. It checks the first batch handshake, peer copies while installation is blocked, publication ordering, and shutdown with an unarmed receiver. Local checks used the following commands.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Measuring up-GEMM binding after H800 report 64

In report 64, the first local gather rows were ready a median 169 µs before up-GEMM started. The submission thread spent 101 µs in `meon/up/bind_routing`. The GPU started the kernel 15 µs after CUDA launch API entry. Each median covers node 0's eight GPUs and refreshed iterations 1–4.

Report 65 repeated the report 64 capture with nested bind timings in `python/rdma_proxy_worker.py` and `python/up_launch_timing.py`. Both runs used `--trace-up-launch --up-gemm-bind-thread=submission --prepared-up-gemm --pooled-up-gemm --weighted-contributions --nvlink_forward_prepared_nvtx_enabled=false`, 64-chunk batches and the batch-start handshake. [8,192-token launch arguments](#profiling-scatter-registration-after-h800-report-61)

| Field on the worker's `up_launch_timing` line | Host time inside `bind_routing_us` |
|---|---|
| `bind_weight_views_us` | In report 65, slicing the live FP32 routing-weight prefix for each of the 16 sources and collecting those views into a tuple. |
| `quack_bind_launch_us` | The prepared plan's `bind_launch` call, from entry to return of the current launch binding. |
| `bind_other_us` | Time remaining after subtracting the measured child intervals for this bind. It includes reading the returned binding, replacing the previous views, tracing overhead and any output growth or plan construction. A legacy plan's `bind` call also falls here. |

In report 65 the first two fields correspond to the nested NVTX ranges `meon/up/bind_weight_views` and `meon/up/quack_bind_launch`. Each appears only when its operation runs. The residual is computed after the measured iterations. Iteration 0 binds during construction, before tracing begins. Compare the three host intervals within the same GPU and iteration. To track when computation can start, also measure the kernel start and the first positive local ready write from the later of that GPU's metadata-ready mark and the end of its staging graph.

Local verification used arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. Both two-node launchers parsed the report 64 flags for all eight ranks in worker dry runs. The regression exercised weighted, unweighted, empty and failed binds and checked that the reported child times and residual accounted for the enclosing bind.

```bash
cmake --build build/mock --target test_benchmark_routing -j4
ctest --test-dir build/mock -R '^test_benchmark_routing$' --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Routing-weight views after H800 report 65

In report 65 the 16 source-weight slices took 59.6 µs and QuACK's prepared bind took 12.0 µs at the median. The local ready-prefix write completed during slicing in all 32 refreshed GPU-iterations. The updated worker records the live source extent at bind and slices the weights on first use by GPU scatter or projection validation. Threaded CPU scatter uses its native packed weights. With `--trace-up-launch`, a refreshed prepared bind reports `bind_routing_us`, `quack_bind_launch_us` and `bind_other_us`. The `bind_weight_views_us` field and its NVTX range belong to the earlier capture.

For the two-node H800 check, deploy `python/rdma_proxy_worker.py` and `python/up_launch_timing.py` on both hosts. Check weighted projections and returns on a smaller route, then profile with report 65's original arguments. Compare matched GPU-iterations from the first positive local ready write to the device up-kernel start (report 65 median 174.7 µs). Also compare the first physical NVLink copy from the time all eight local GPUs finished metadata exchange and staging (32.1 µs). These timings require a new hardware capture.

Local checks used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock build. A CPU replay of report 65's 32 route extents counted 16 weight slices per prepared bind in revision `9082e04` and zero in the updated worker.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Tracing the NVLink forwarding handoff after H800 report 66

On node 0 in iteration 3, the exchange worker on GPU 2 had observed local staging completion 309.584 µs before the Python `meon/metadata/ready` mark. GPU 2 issued the node's last forwarding request 4.971 µs after that mark. The first physical NVLink copy followed the request by 22.316 µs. [Report 66 measurements](../results/h800-report-66/measurement-notes.txt)

Update both H800 checkouts, then rebuild the exchange library in the launcher's build directory on each host. If `MEON_BENCHMARK_METADATA_LIBRARY` selects a different copy, deploy the rebuilt library there. Repeat the report 66 run with `--trace-up-launch`, `--nvlink_forward_prepared_nvtx_enabled=false`, the 64-chunk batch-start handshake and `complete_round`.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target router_metadata_exchange2 -j4
```

Export the new node 0 capture and run the query from the checkout.

```bash
nsys export --type sqlite --output node0.sqlite node0.nsys-rep
sqlite3 -readonly -header -column node0.sqlite '.read scripts/metadata_handoff.sql'
```

Start with `request_rank = 1` and `ranks_seen = 8` for each refreshed iteration. The query uses the native iteration payloads to pair the publisher and waiter across threads, and matches the Python mark on the waiter's thread. Iteration 0 in this capture used the full wait. Older exchange libraries supply the pre-existing timing boundaries. [Handoff query](../scripts/metadata_handoff.sql)

| Interval | How to read it |
| --- | --- |
| `wait_entry_from_publish_us` | The exchange worker marks `meon/metadata/native_ready_published` after setting the epoch under the mutex, immediately before unlock and notification. The caller marks `meon/metadata/native_wait_enter` before acquiring the mutex. A positive offset measures late entry. A negative offset means the caller entered before publication. |
| `ready_and_waiting_to_return_us` | From the later of publication and wait entry to `meon/metadata/native_wait_return`. This includes any wakeup, host scheduling, mutex acquisition and staging-descriptor work within that interval. The success mark follows descriptor validation and mutex release. |
| `native_return_to_python_us` | From the successful native exit mark to Python's existing ready mark. This includes returning through ctypes and resuming Python. Attributing a long interval specifically to the GIL requires additional evidence. |
| `python_to_request_us` | Signed difference between the Python mark and `router/staging_release/local_forwarding_requested`. The payload marks the request immediately after releasing its sender. A negative value means the exchange worker marked the request before Python observed metadata readiness. |
| `publish_to_request_us` | Elapsed time from native publication to the forwarding request mark. `handoff_mode` identifies the requesting thread when the capture contains the corresponding marks. |

Use the GPU timeline to decide whether a host delay holds up the batch. For each GPU take the later of native metadata publication and the end of its local staging graph. Compare the latest of those eight timestamps to the first physical outgoing NVLink copy on the node. This measures forwarding startup with the receiver checks, staging-event wait and batch-start handshake in place. A new two-node capture is required to measure the three native boundaries.

Local checks ran on arm64 macOS 15.6.1 with Python 3.9.12, CPU PyTorch 1.13.1 and Debug native builds. The mock suite passed 47 tests and skipped seven CUDA tests. All ten exchange host tests passed. The Python suite passed 156 tests and skipped eight. The query reproduced all 32 request timestamps and Python-to-request intervals from report 66.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
sqlite3 -readonly -header -column /private/tmp/meon-nsys66.qxwolm/report.sqlite '.read scripts/metadata_handoff.sql'
```

A temporary CPU replay ran the exchange worker and the C wait API on separate threads with stubbed CUDA calls. It checked the NVTX labels, iteration payloads and thread IDs for entry before and after publication, zero marks with tracing disabled, and successful-exit marks only for valid descriptors. It also exercised cancellation during the wait. The replay passed under ThreadSanitizer.

```bash
replay_dir=/private/tmp/meon-handoff-G4gABM
nvtx_include='/Applications/NVIDIA Nsight Systems.app/Contents/target-linux-x64/nvtx/include'
c++ -std=c++17 -g -O1 -fsanitize=thread -DNVTX_NO_IMPL -DRDMA_PROXY_HAVE_CUDA=1 -DRDMA_PROXY_HAVE_VERBS=0 \
  -I"$replay_dir" -Ibenchmarks/router_metadata_exchange2 -Inative/include -I"$nvtx_include" \
  "$replay_dir/smoke.cpp" build/mock/librdma_cpu_proxy_lib.a -o "$replay_dir/smoke-tsan"
"$replay_dir/smoke-tsan"
```

## Starting NVLink forwarding at metadata publication

In node 0 report 67, the last forwarding request followed node readiness by 16.072, 19.269 and 15.127 µs in iterations 2–4. The corresponding first GPU peer copies started 34.712, 37.464 and 34.292 µs after readiness. Iteration 1 took 52.893 µs to its first copy. Node readiness is the later of the last native metadata publication and the last local staging gather completion across the eight GPUs.

The benchmark now arms the request in the native submission for each refreshed split epoch. The exchange worker uses the validated local x4 slice after the receiver and RDMA completions. The forwarding sender observes the recorded gather event, checks destination readiness and performs the configured batch-start handshake. Python can resume to collect the route views in parallel. Route installation requires the descriptor write to finish. The up-GEMM gather prefix still follows staging release.

On both H800 hosts, rebuild the exchange library used by the launcher. If `MEON_BENCHMARK_METADATA_LIBRARY` is set, point it to that build. Run the report 67 command with the same 64 chunks, complete-round scheduling, weighted contributions, `--trace-up-launch` and `--nvlink_forward_prepared_nvtx_enabled=false`. The default should print `local_forwarding_handoff=exchange_worker` on iterations 1–4. For a paired control, add `--no-benchmark-native-forwarding` on both nodes and check for `local_forwarding_handoff=caller`.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target router_metadata_exchange2 -j4
nsys export --type sqlite --output node0.sqlite node0.nsys-rep
sqlite3 -readonly -header -column node0.sqlite '.read scripts/metadata_handoff.sql'
```

Compare node readiness to the first outgoing physical NVLink copy in each refreshed iteration. Use the last rank's request mark and the signed Python-to-request interval to locate any change. On the GPU timeline, also compare local gather-table readiness to the up-GEMM kernel start and the first forwarded gather-table publication. These separate an earlier host request from earlier data availability for compute.

Local checks used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and Debug builds. The mock suite passed 47 tests and skipped seven CUDA tests. All 11 exchange host tests passed. The Python suite passed 160 tests and skipped eight. The handoff query reproduced the saved request ranks, timestamps and timing intervals for all 32 rank/iteration pairs in each of reports 66 and 67.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

A host replay ran the production two-node submission, worker and wait APIs under ThreadSanitizer with simulated CUDA events and RDMA completions. It exercised both node indices, weighted and unweighted routes, empty slices, repeated epochs, receiver and request failures, and abort during a request. The latency comparison and end-to-end weighted result checks on two physical H800 nodes remain open.

```bash
replay_dir=/private/tmp/meon-forwarding-A01tlR
stub_dir=/private/tmp/meon-handoff-G4gABM
nvtx_include='/Applications/NVIDIA Nsight Systems.app/Contents/target-linux-x64/nvtx/include'
c++ -std=c++17 -g -O1 -fsanitize=thread benchmarks/router_metadata_exchange2/test_local_forwarding_handoff.cpp -o "$replay_dir/handoff-test"
"$replay_dir/handoff-test"
c++ -std=c++17 -g -O1 -fsanitize=thread -DNVTX_NO_IMPL -DRDMA_PROXY_HAVE_CUDA=1 -DRDMA_PROXY_HAVE_VERBS=0 \
  -I"$stub_dir" -Ibenchmarks/router_metadata_exchange2 -Inative/include -I"$nvtx_include" \
  "$replay_dir/worker.cpp" build/mock/librdma_cpu_proxy_lib.a -o "$replay_dir/worker"
"$replay_dir/worker"
```

### Sizing the first two forward batches on H800

In node 0 report 68, GPU 0's first peer-ready prefix followed up-kernel start by
525, 577, 666 and 665 µs in iterations 1–4. At the 10 kHz sampling rate those
intervals contained runs of 2, 1, 2 and 2 consecutive zero Tensor Active samples.
Across the eight senders, the first 64-chunk round took 745–778 µs from the
first peer copy start to the last peer copy end. The earliest peer-ready prefix
on the node followed another 134–147 µs later. [Report 68 measurements](../results/h800-report-68/measurement-notes.txt)

Rebuild on both Hopper hosts with
`cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4`.
Keep the report 68 arguments on both launchers and compare the following options
with the original 64-chunk run.

```bash
--nvlink_forward_prepared_batch_chunks=64 \
--nvlink_forward_prepared_first_two_batch_chunks=16
```

With 32 rows per chunk, the first two rounds each cover up to 512 source rows.
Each later round covers up to 2,048. A source can end with a shorter batch.
In `complete_round` mode a smaller round can publish sooner once the participating
senders finish and enough expert rows are ready for an M cluster. Check the
first three positive peer-dependent prefixes and GPU 0 Tensor Active in
iterations 1–4 to see whether a gap moves to a later round. Also compare the
slowest rank's full iteration time across both nodes with profiling off.
The two-node weighted projection/return checks and paired timings require Hopper.

Host verification used an Apple M1 Max on macOS 15.6.1, Debug C++ and CPU
PyTorch 1.13.1. The native suite passed 47 tests and skipped seven CUDA tests.
The worker suite ran 168 tests with eight skips. The mock checked batch ordinals,
token ranges, payloads and completion frontiers across repeated iterations.
With 8,192 rows per source and 32 rows per chunk, the observed local batches
contained 16, 16, 64, 64, 64 and 32 chunks, followed by four 64-chunk remote
batches. Both launchers passed the report 68 options and the 16-chunk override
through the worker and native handle creation for all 16 rank mappings.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Comparing forwarding padding on H800

Use the same build, seeds, and 16/16/64 chunk schedule for both runs. Rebuild
the native library on each node. With the report 68 arguments, add the following
flag to both launchers for the padded run.

```bash
--nvlink_forward_prepared_first_two_batch_padding_enabled=true
```

To compare opening-only padding with padding in every batch, keep the first
flag enabled and add this option to both launchers for the second run.

```bash
--nvlink_forward_prepared_remaining_batch_padding_enabled=true
```

On a Hopper host, the focused CUDA check submits disjoint useful source
ranges and a separate padding source to contiguous addresses on a peer GPU.
It checks the useful bytes, the padding bytes and the guards on both sides.

```bash
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared test_prepared_forwarding -j4
ctest --test-dir "$RDMA_PROXY_BUILD_DIR" -R '^test_forward_padding_cuda$' --output-on-failure
```

For the two-node numerical run, enable projection, return and combine checks.
For the paired timing run use the same validation settings on both runs. In
iterations 1–4 compare cyclic slot start times, the first positive peer-ready
prefix after local work, the up-GEMM Tensor Active gap, and the slowest rank's
full iteration time. To compare with reports 72 and 73, use their 32-chunk
opening batches. Count source-side `Memcpy PtoP` activities per forwarding
`cudaMemcpyBatchAsync` correlation ID in each process to verify how the
driver grouped the descriptors.

For the all-batch run, inspect local and RDMA-fed batches from batch 3 onward.
Compare the padding byte count and slowest-rank iteration time with the
opening-only run. Slot 7 carries useful bytes only in both captures.

Host verification used Debug C++ on arm64 macOS 15.6.1 and CPU PyTorch 1.13.1
with Python 3.9.12. The mock padding test checks receive-slice tails, useful
payloads and ready frontiers over repeated iterations. It also checks an
exact fit and overflow at the boundary between two manual source slices. The
remaining-batch test checks byte counts across unequal local and RDMA phases,
including the last partial batches and senders that retire early. The
weighted benchmark-routing regression also exercises padding with changing
routes, pooled inputs and the early staging event. The host runs passed 49
native tests, 160 Python tests and all 11 exchange tests, with eight skips
each in the native and Python suites. The CUDA peer-copy check, two-node
numerical checks and Nsight Systems activity counts for later batches await
verification on H800.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_forward_(remaining_)?padding$' --repeat until-fail:5 --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Metadata reuse after H800 report 75

On node 0, GPU 0 took 2.614, 1.952, 1.596 and 1.551 ms from the end of route generation to the start of the metadata graph in iterations 1–4. Its logged Gloo waits were 2.495, 1.854, 1.522 and 1.472 ms. GPU 7 finished generation 0.654–1.608 ms after GPU 0 in those iterations. These per-rank waits include arrival skew.

To compare on the two H800 hosts, deploy the updated Python worker and backend and rebuild the shared library on both with `cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4`. Run the small weighted projection and combine check first. Then run the report 75 command twice on both nodes with the same router seed, arguments and profiler settings. Use the default for one run and append `--no-benchmark-peer-reuse` on both nodes for the Gloo baseline. For the prepared pooled Hopper run, expect `reuse_barrier=peer_tcp` for iterations 0–4 on all 16 ranks. The eager startup path uses Gloo for iteration 0. [Benchmark metadata backend](#benchmark-metadata-backend)

Compare generator end to metadata graph start on GPU 0, and compare the **last generator end across the node to the first metadata graph start on that node** to separate local generation skew. With aligned traces from both hosts, also measure the last generator across all 16 ranks to the first graph. Inspect `reuse_barrier_us`, `metadata_launch_barrier_us` and the full steady iteration time. An early rank can now spend part of its wait inside the native graph launch barrier.

Host verification used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and Debug builds without CUDA or verbs. The 16-rank loopback regression delays a different same-index pair in each of two iterations and checks that both nodes stay behind their local graph gates. The routing regression runs the reuse, start and done markers on one channel and exercises unretired routes and stale replies. The two-host numerical and timing comparisons require Hopper and GPUDirect RDMA.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_iteration_control$' --repeat until-fail:10 --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Clearing compact down outputs on Hopper

In H800 report 75, all 16 BF16 fills after inter-node combine on node 0, GPU 0 cleared 112 MiB each. That is 1.75 GiB per computing GPU per iteration. From the start of the first fill to the end of the last, the four steady iterations took 0.622–0.625 ms. For this shape the compact reset writes 14,336 bytes per distinct source token that reached the computing GPU. Each nonempty source still has its own fill.

For the two-host check, deploy the updated Python worker on both nodes and run the small weighted projection and combine check. Then profile the original 8,192-token command with the same seeds and arguments. Compare the steady BF16 fill kernels after inter-node combine, logged `reset_ms` and complete pipeline time. The hardware timing and two-node numerical check require H800 and GPUDirect RDMA. [Weighted correctness command](#benchmark-metadata-backend)

Host verification used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock build. The Python suite passed 166 tests and the native suite passed 49, with eight skips in each suite. The CPU regression uses changing and empty routes, an unused row filled with a sentinel, and both reset placements in row-major and N-tile-major layouts.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Reader completion after H800 report 77

On node 0, GPU 0 in report 77, steady iterations 1–4 spent 2.20–2.63 ms inside the Python `intra-node-done` gather. The GPU gap from the end of inter-node combine to the start of the first down-output fill was 2.85–3.55 ms. Each local rank had already joined its final combine stream before publishing native `iteration_done`.

Deploy `python/rdma_proxy_worker.py` and `python/rdma_return_exchange.py` together on both nodes. The native library used for report 77 already synchronizes dynamic routes at `iteration_done`. With the same unchecked 8,192-token launch, look for `local_completion=iteration_done` at startup and the absence of `combine_done_us` in the steady iterations. Compare the same GPU gap and full pipeline time against report 77. Run the small weighted check with projection, return and combine checks enabled to exercise the separate reader gather. The two-node timing and numerical comparison require Hopper and GPUDirect RDMA. [Weighted correctness command](#benchmark-metadata-backend)

Host checks used arm64 macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock native build. The worker regressions cover changing and empty routes, final reset, failure of the native barrier and fallback for older workers.

```bash
cmake --build build/mock -j6
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_return_exchange_cleanup test_benchmark_routing_worker
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

## Pooled up GEMM on H200

Use eight H200s per host. Start in the Meon checkout with the GPU/NIC maps and CUDA 12.9 environment from the [Hopper quick start](#hopper-h100-quick-start). The paired runs use one build and QuACK checkout. The pooled reference was inspected at QuACK revision `05e4efc4bb70fed084b3e2f8488f3ed316b1838b`. Run this setup on each host.

```bash
set -eo pipefail
export RDMA_PROXY_GEMM_ARCH=hopper NPROC_PER_NODE=8
export RDMA_PROXY_BUILD_DIR="$PWD/build/h200-release"
native_flags=(-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME"
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON)
cmake -S . -B build/h200-debug -DCMAKE_BUILD_TYPE=Debug "${native_flags[@]}"
cmake --build build/h200-debug --target test_cpu_scatter -j4
CUDA_VISIBLE_DEVICES=0 build/h200-debug/test_cpu_scatter --cuda
cmake -S . -B "$RDMA_PROXY_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "${native_flags[@]}"
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
git -C "$QUACK_ROOT" rev-parse HEAD
CUDA_VISIBLE_DEVICES=0 RDMA_PROXY_TEST_CUDA=1 python -m unittest discover -s tests/python -v
```

Define this function in Bash on each participating host. It checks weighted SwiGLU with the launcher's GPU scatter, repeats with threaded CPU scatter, then measures the default multi-buffer and pooled modes in alternating order. The first pooled timing job also replays its last completed batch sequence after all consumers join. Each replay uses the exact same pool allocation, payload, weights, packed output, ready counter and descriptor order observed on that GPU. Both layouts must reproduce the valid live rows. Eighteen CUDA event samples per layout measure the two kernels in a graph with the order multi, pooled, pooled, multi.

```bash
h200_pooled_runs() {
  local launcher="$1" tag="$2" output_dir="$3"
  local common=(--num_experts=128 --top_k=8 --router_seed=1234 --token_dimension=4096
    --grouped-gemm-activation=swiglu --grouped-gemm-output-dimension=2048
    --grouped-gemm-m-tile=128 --grouped-gemm-n-tile=128 --grouped-gemm-cluster-m=2
    --grouped-gemm-max-swizzle-size=4 --up-sm-count=96
    --down-tile-m=128 --down-tile-n=128 --down-cluster-m=1 --down-max-swizzle-size=1
    --down-pingpong --down-sm-count=74 --intra-node-combine-ctas=6
    --weighted-contributions --nvlink_forward_notification_scheduling_mode=per_notification
    --router_local_input_early_ready_enabled=true --nvlink_forward_prepared_batch_chunks=8
    --completion_timeout_ms=600000 --return-token-timeout=600)
  local checks_off=(--no-check-projections --no-check-return-token-results
    --no-check-rdma-return-token-results --no-check-intra-node-combine --no-check-inter-node-combine)
  local replay=() layout sample=0
  mkdir -p "$output_dir"
  timeout 3600 bash "$launcher" "${common[@]}" --pooled-up-gemm --num_tokens=1024 \
    --num_iterations=3 --check-projections --local_iteration_sync_run_id="${tag}_gpu" \
    2>&1 | tee "$output_dir/check-gpu.log" || return
  timeout 3600 bash "$launcher" "${common[@]}" --pooled-up-gemm --num_tokens=1024 \
    --num_iterations=3 --check-projections --cpu-scatter-preparation \
    --cpu-scatter-publication=threaded --local_iteration_sync_run_id="${tag}_cpu" \
    2>&1 | tee "$output_dir/check-cpu.log" || return
  for layout in --no-pooled-up-gemm --pooled-up-gemm --pooled-up-gemm --no-pooled-up-gemm; do
    sample=$((sample + 1))
    replay=()
    if [[ $sample == 2 ]]; then replay+=(--benchmark-ready-up-gemm); fi
    timeout 7200 bash "$launcher" "${common[@]}" "${checks_off[@]}" "$layout" "${replay[@]}" \
      --num_tokens=20480 --num_iterations=30 --local_iteration_sync_run_id="${tag}_perf_$sample" \
      2>&1 | tee "$output_dir/perf-$sample.log" || return
  done
}
```

**One node, eight logical sources.** Run in the prepared shell.

```bash
MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 h200_pooled_runs scripts/run_single_node_torchrun.sh \
  h200_single_01 results/h200-single/node0
```

**Two nodes, sixteen logical sources.** Start both commands concurrently in the prepared shells. The examples use the shipped Hopper IPs. Set the rendezvous to node 0's reachable address and each proxy peer to the opposite host. Use a fresh shared tag when retrying a failed job.

```bash
# Node 0
MASTER_ADDR=28.59.80.49 MASTER_PORT=29500 PEER_HOST=29.162.224.226 \
  h200_pooled_runs scripts/run_node0_torchrun.sh h200_pair_01 results/h200-pair/node0
```

```bash
# Node 1
MASTER_ADDR=28.59.80.49 MASTER_PORT=29500 PEER_HOST=28.59.80.49 \
  h200_pooled_runs scripts/run_node1_torchrun.sh h200_pair_01 results/h200-pair/node1
```

Check every rank for three projection and combine passes. The two-node profile also checks reverse RDMA. In `perf-2.log`, each `Ready up-GEMM` line reports the per-GPU median time with all descriptors ready. For live runs, the up line (`iteration I: elapsed_ms=… effective_throughput=…`) measures the first publication through up completion, including stalls on later arrivals. The `pipeline iteration I` line measures the complete host interval through returns, combine and reuse barriers. For each job and metric take the largest rank time at each iteration across **both** node logs for a two-node job. Compare medians over iterations 3–29 and retain the spread across the two runs per layout. Live jobs have matching routing and resource budgets. Arrival order can change between jobs.

Collect the per-node log directories under the paths below and summarize each topology.

```bash
python - <<'PY'
from collections import defaultdict
from pathlib import Path
import re, statistics
for path, nodes in (("results/h200-single", 1), ("results/h200-pair", 2)):
    medians = defaultdict(list)
    for run in range(1, 5):
        logs = [Path(path, f"node{n}", f"perf-{run}.log").read_text() for n in range(nodes)]
        layout = "multi" if run in (1, 4) else "pooled"
        for stage, pattern in (
            ("up", r"\biteration (\d+): elapsed_ms=([\d.]+) effective_throughput="),
            ("pipeline", r"\bpipeline iteration (\d+): elapsed_ms=([\d.]+)"),
        ):
            ranks = defaultdict(list)
            for log in logs:
                for i, ms in re.findall(pattern, log):
                    ranks[int(i)].append(float(ms))
            assert all(len(ranks[i]) == 8 * nodes for i in range(30)), (path, run, stage)
            medians[stage, layout].append(statistics.median(max(ranks[i]) for i in range(3, 30)))
    for stage in ("up", "pipeline"):
        multi, pooled = medians[stage, "multi"], medians[stage, "pooled"]
        print(path, stage, "multi ms", multi, "pooled ms", pooled,
              "speedup", statistics.median(multi) / statistics.median(pooled))
PY
```

The reported standalone H200 result exceeded 700 TFLOP/s with eight logical sources and reached about 670–680 TFLOP/s with sixteen or thirty-two. Meon's streaming speedup still needs measurement on H200.

Local validation used an Apple M1 Max MacBook Pro running macOS 15.6.1, with Python 3.9.19 and CPU PyTorch 2.0.0. Debug CTest passed 40 tests and skipped three CUDA tests. The Python suite reported 70 tests, five CUDA skips and zero failures. These runs covered mock transport, scheduler publication, allocator aliases, weighted scatter and CPU numerical references. The H200 commands above cover the outstanding CUDA IPC, GPUDirect registration, live QuACK and timing checks.


```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
./build/mock/rdma_cpu_proxy --config config/example_config.json --cpu_affinity=none
/Users/zhuhao/opt/anaconda3/envs/d2l/bin/python -m unittest discover -s tests/python -v
```

## Mac or CPU-only development

CMake 3.20+, a C++17 compiler and Python 3.9+ suffice for the commands below. The project also builds with CMake 3.18/3.19. With those versions run `(cd build/mock && ctest --output-on-failure)` and use the same pattern in each benchmark build directory. A Python environment containing CPU PyTorch additionally exercises tensor arithmetic and corruption detection. Keep assertions enabled. Socket tests need permission to bind loopback ports.

```bash
export MEON_ROOT="$PWD"
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
./build/mock/rdma_cpu_proxy --config config/example_config.json --cpu_affinity=none
python3 -m unittest discover -s tests/python -v
# Validation on the arm64 Mac used the CPU-PyTorch Python environment.
# OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
python3 -m unittest discover -s metadata -p test_metadata_cute.py -v
for f in scripts/*.sh metadata/*.sh benchmarks/*/*.sh; do bash -n "$f" || exit 1; done
TORCHRUN_BIN=echo bash scripts/run_single_node_torchrun.sh
LOCAL_RANK=0 LOCAL_WORLD_SIZE=2 RANK=0 WORLD_SIZE=2 GROUP_RANK=0 \
  python3 python/rdma_proxy_worker.py --library=/unused.so --cuda-device-map=0,1 \
  --rdma-device-map=nic0,nic1 --config config/single_node_config.json --communication-only --dry-run
```

The two benchmark projects have independent build files. On macOS the CPU exchange library has the `.dylib` suffix. Its Python suite runs multi-process loopback payload and reference checks.

```bash
cmake -S benchmarks/router_metadata_exchange -B build/exchange-cpu -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
suffix=so; if [[ "$(uname -s)" = Darwin ]]; then suffix=dylib; fi
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.$suffix" \
  python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host \
  -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
```

Inspect skips. CUDA scatter copies, CUDA events, return publication, actual CuTe/QuACK kernels, GPUDirect registration and NVLink/IPC need NVIDIA hardware. The host-only exchange build has no GPU transport.

## Linux NVIDIA hosts — build and preflight

Run on **each** host with the same meon revision and external QuACK checkout. Use a fresh Python 3.12 environment for the CUDA 12.9 installation below. An existing matching installation can start at `pip check`. The documented QuACK reference is revision `ccc12c585a453a4d96c333677aa58714d117c496` with CUTLASS DSL 4.7.0. A full toolkit with nvcc, a compatible driver/compiler, rdma-core/libibverbs development files, Ninja and working GPU-memory registration are required. The checkout's `run/` helpers must be present. The separate CUDA 13.0 environment uses the cu130 PyTorch wheel, CUDA bindings 13.0.3 and the QuACK `cu13` extra. Its installation commands are in the [CUDA 13 recipe](runtime.md#cuda-13-alternative).

```bash
set -eo pipefail
export MEON_ROOT="$PWD"
export QUACK_ROOT="${QUACK_ROOT:-$MEON_ROOT/../quack_for_communication_overlap}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="$CUDA_HOME/bin:$PATH"
git -C "$QUACK_ROOT" rev-parse HEAD
"$CUDA_HOME/bin/nvcc" --version
nvidia-smi
python -m pip install 'torch==2.13.0' --index-url https://download.pytorch.org/whl/cu129
python -m pip install 'cuda-python==12.9.4' 'cuda-bindings==12.9.4' ninja
python -m pip install -e "$QUACK_ROOT[dev]"
python -m pip check
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import os, quack, torch
assert torch.cuda.is_available()
assert Path(quack.__file__).resolve().is_relative_to(Path(os.environ["QUACK_ROOT"]).resolve())
print("GPU", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("torch", torch.__version__, "CUDA", torch.version.cuda, "CuTe", version("nvidia-cutlass-dsl"))
PY
```

Select Hopper SM90 or Blackwell SM100-family geometry based on the actual device. B300 reporting 10.3 uses generic SM100 for native transport. Set the PyTorch JIT target separately. Use fresh build and cache locations when switching SDK/architecture or Python environments.

```bash
case "$(python -c 'import torch; print(torch.cuda.get_device_capability(0)[0])')" in
  9)  export RDMA_PROXY_GEMM_ARCH=hopper TORCH_CUDA_ARCH_LIST=9.0; arch=90 ;;
  10) export RDMA_PROXY_GEMM_ARCH=blackwell TORCH_CUDA_ARCH_LIST=10.0; arch=100 ;;
  *) echo "This integrated GEMM profile requires Hopper or Blackwell" >&2; exit 1 ;;
esac
cuda_tag="$(python -c 'import torch; print(torch.version.cuda)')"
export TORCH_EXTENSIONS_DIR="$MEON_ROOT/build/torch-extensions-$arch-cu$cuda_tag"
export RDMA_PROXY_BUILD_DIR="$MEON_ROOT/build/$arch-cu$cuda_tag-debug"
native_cmake=(-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME"
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_CUDA_ARCHITECTURES="$arch"
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON)
cmake -S "$MEON_ROOT" -B "$RDMA_PROXY_BUILD_DIR" -DCMAKE_BUILD_TYPE=Debug "${native_cmake[@]}"
cmake --build "$RDMA_PROXY_BUILD_DIR" -j4
ctest --test-dir "$RDMA_PROXY_BUILD_DIR" --output-on-failure
readelf -d "$RDMA_PROXY_BUILD_DIR/librdma_cpu_proxy.so" | grep libcudart
PYTHONPATH="$MEON_ROOT/python" python - <<'PY'
import os
from pathlib import Path
from rdma_proxy_worker import import_torch_for_proxy, load_proxy_library
torch = import_torch_for_proxy(0)
load_proxy_library(Path(os.environ["RDMA_PROXY_BUILD_DIR"]) / "librdma_cpu_proxy.so",
                   torch_cuda_version=torch.version.cuda)
print("Embedded runtime preflight passed for CUDA", torch.version.cuda)
PY
```

Check CTest output for unexpected device skips. The worker preflight loads PyTorch first and checks the mapped CUDA runtime before native initialization. A mixed major or duplicate runtime must be resolved by matching the toolkit, PyTorch and shared-library build.

## One GPU — kernel loading and numerical composition

The root CMake build compiles the raw routing kernel into the proxy. The PyTorch driver JIT-loads its wrapper and the same CUDA source from `metadata/`. CuTe compiles a separate implementation. Check all three entry points. The following raw benchmark/JIT/CuTe commands can run on one GPU while modeling a larger logical routing topology. Use cache directories specific to the active toolkit, architecture and environment for an initial cold load.

```bash
cd "$MEON_ROOT"
export NVCC="$CUDA_HOME/bin/nvcc" CUDA_ARCH="sm_$arch"
export RDMA_METADATA_BUILD_DIR="$MEON_ROOT/build/raw-metadata-$arch-cu$cuda_tag"
bash metadata/build_rdma_metadata_benchmark.sh
"$RDMA_METADATA_BUILD_DIR/benchmark_rdma_metadata" --device 0 --tokens 1024 --warmup 1 --iters 3
CUDA_VISIBLE_DEVICES=0 python metadata/run.py --tokens 1024 --top-k 8 --experts 128 \
  --experts-per-gpu 8 --node-mask-sort --gpus-per-node 8 --local-gpu-id 0 --check --warmup 1 --iters 3
CUDA_VISIBLE_DEVICES=0 timeout 3600 python metadata/benchmark_metadata_cute.py \
  --device 0 --check-suite --compare-cuda --warmup 1 --iters 3
CUDA_VISIBLE_DEVICES=0 RDMA_PROXY_TEST_CUDA=1 timeout 7200 \
  python -m unittest discover -s tests/python -v
(cd "$QUACK_ROOT" && CUDA_VISIBLE_DEVICES=0 timeout 1800 \
  python -m pytest -q tests/test_gemm_route_weights.py -x)
if [[ "$arch" = 100 ]]; then
  (cd "$QUACK_ROOT" && CUDA_VISIBLE_DEVICES=0 timeout 3600 \
    python -m pytest -q run/test_blackwell_gemm_communication.py run/test_proxy_gemm_integration.py -x)
fi
```

Look for execution of `CompositionCudaTests` and the opt-in combine tests. These check poisoned and reused buffers, partial multi-source clusters, weight alignment and application, the actual up/down/compact scatter plus consumer composition, and output reset. The SM-cap test checks the requested clustered launch under different up budgets. The actual native metadata publication and IPC/RDMA timeline require the distributed runs below. [Projection checks](../python/projection_validation.py) · [Composition tests](../tests/python/test_worker_composition.py)

## One node, then two nodes — transfer and complete pipeline

Use eight peer-accessible GPUs for the shipped profiles. Set site overrides in the remote shell. Inspect `nvidia-smi topo -m`, `rdma link show` and `ibv_devinfo` to check the selected NICs, port and GID. Leave `RDMA_DEVICE_MAP` unset for one NIC per GPU, or specify one device or `nicA+nicB` at each position. The dual-NIC Blackwell example requires explicit pairs. Each pair of peer NICs must have fabric connectivity. Set site-specific SM counts/geometry through `site_options` below when the profile exceeds the device budget.

```bash
nvidia-smi topo -m
rdma link show
ibv_devinfo
export RDMA_PORT="${RDMA_PORT:-1}"
export RDMA_GID_INDEX="${RDMA_GID_INDEX:?set the valid local GID index, or -1 for no global addressing}"
site_options=()
```

Run the function below in Bash on every participating host. It first exercises the communication-only path, then checks an unweighted integrated baseline and two repeated weighted/reset variants. Each integrated job retains the launcher's same-node byte checks, combine references and (on two nodes) reverse-RDMA digest checks. Apply the same stage options on both nodes.

```bash
check_pipeline() {
  local launcher="$1" tag="$2"
  local common=(--num_tokens=1024 --num_iterations=8 --completion_timeout_ms=600000 --return-token-timeout=600)
  local checked=(--check-projections --weighted-contributions --cpu-scatter-preparation)
  timeout 1800 bash "$launcher" "${site_options[@]}" "${common[@]}" --communication-only \
    --local_iteration_sync_run_id="${tag}_comm" || return
  timeout 3600 bash "$launcher" "${site_options[@]}" "${common[@]}" --check-projections \
    --local_iteration_sync_run_id="${tag}_gpu" || return
  local policy
  for policy in deferred threaded; do
    timeout 3600 bash "$launcher" "${site_options[@]}" "${common[@]}" "${checked[@]}" \
      --cpu-scatter-publication="$policy" --down-output-reset=end-of-iteration \
      --nvlink_forward_notification_scheduling_mode=complete_round \
      --router_local_input_early_ready_enabled=true --nvlink_return_local_batch_sync_enabled=true \
      --local_iteration_sync_run_id="${tag}_${policy}" || return
  done
}
cd "$MEON_ROOT"
MASTER_ADDR=127.0.0.1 check_pipeline scripts/run_single_node_torchrun.sh "single_$(date +%s)"
```

For two nodes, set `NODE_RANK=0` on the rendezvous host and `NODE_RANK=1` on its peer. Export the **same** reachable `MASTER_ADDR`, free `MASTER_PORT` and fresh `RUN_TAG` on both. Export each host's `PEER_HOST` as the **other** host's proxy address. Both nodes use equal process counts, options and compatible libraries. Start the following block concurrently in both shells, with the function above already defined. Bootstrap TCP listens at 18515 + local rank, with router metadata at 19515 + local rank by default.

```bash
: "${NODE_RANK:?set to 0 or 1}" "${MASTER_ADDR:?node 0 address}" "${PEER_HOST:?other node address}"
: "${MASTER_PORT:?free rendezvous port}" "${RUN_TAG:?fresh shared launch identifier}"
export MASTER_ADDR MASTER_PORT PEER_HOST
launcher="scripts/run_node${NODE_RANK}_torchrun.sh"
TORCHRUN_BIN=echo bash "$launcher"
check_pipeline "$launcher" "$RUN_TAG"
```

A successful checked iteration should report projection and intra/inter-node numerical success and valid return comparisons. Examine all ranks for missing progress, residency errors, prefix mismatches or failures at shutdown. Repeat on Hopper and Blackwell. For per-entry publication, per-batch CPU preparation, empty/unequal rounds and separate instrumented profiles, use the [extended validation matrix](runtime.md#remote-validation-and-performance-sequence). After a failed launch stop both jobs and use a fresh rendezvous port and run identifier on retry.

## Performance regression against the previous implementation

Use the same hardware, operator-confirmed maps, toolkit, compiler flags, co-tenancy, QuACK revision/cache settings, batch policy and SM budgets on both builds. Supply absolute paths to a retained working baseline checkout/bundle containing its own `scripts/` and its matching **Release** library directory on each remote host. Use the same environment and launch defaults that passed the correctness comparison. Keep timing uninstrumented and run the same paired sequence simultaneously on both nodes. Enable `set -eo pipefail` so a worker failure terminates the comparison.

```bash
: "${BASELINE_ROOT:?prior project root with scripts and config}" "${BASELINE_BUILD:?prior matching Release build}"
export PERF_BUILD="$MEON_ROOT/build/$arch-cu$cuda_tag-release"
cmake -S "$MEON_ROOT" -B "$PERF_BUILD" -DCMAKE_BUILD_TYPE=Release "${native_cmake[@]}"
cmake --build "$PERF_BUILD" --target rdma_cpu_proxy_shared -j4
perf_dir="$MEON_ROOT/results/perf-$RUN_TAG/node$NODE_RANK"
mkdir -p "$perf_dir"
checks_off=(--no-check-projections --no-check-return-token-results --no-check-rdma-return-token-results
  --no-check-intra-node-combine --no-check-inter-node-combine)
sample=0
for variant in baseline migrated migrated baseline; do
  if [[ "$variant" = baseline ]]; then root="$BASELINE_ROOT"; build="$BASELINE_BUILD"
  else root="$MEON_ROOT"; build="$PERF_BUILD"; fi
  sample=$((sample + 1))
  (cd "$perf_dir" && RDMA_PROXY_BUILD_DIR="$build" timeout 3600 \
    bash "$root/$launcher" "${site_options[@]}" "${checks_off[@]}" \
    --num_tokens=20480 --num_iterations=30 --completion_timeout_ms=600000 --return-token-timeout=600 \
    --nvlink_forward_notification_log_enabled=false --nvlink_forward_log_batches=false \
    --nvlink_forward_prepared_nvtx_enabled=false --nvlink_forward_notification_scheduling_diagnostics=false \
    --local_iteration_sync_run_id="${RUN_TAG}_perf_${sample}") >"$perf_dir/$sample-$variant.log" 2>&1
done
```

Run this summary on each node. It reports the median of the **slowest local worker** per warm iteration. Preserve both nodes' results and raw logs. Use the maximum over all participating workers for each iteration when combining logs across nodes. Compare both baseline/migrated pairs and run-to-run spread against your existing regression threshold. The host pipeline interval includes preparation, completion joins and reset. Down-GEMM event timing and outgoing RDMA bandwidth can help attribute a difference.

```bash
python - "$perf_dir" "${NPROC_PER_NODE:-8}" <<'PY'
from collections import defaultdict
from pathlib import Path
import re, statistics, sys
for log in sorted(Path(sys.argv[1]).glob("*.log")):
    times = defaultdict(list)
    for i, ms in re.findall(r"pipeline iteration (\d+): elapsed_ms=([\d.]+)", log.read_text()):
        times[int(i)].append(float(ms))
    assert set(times) == set(range(30)), f"incomplete run: {log}"
    assert all(len(rows) == int(sys.argv[2]) for rows in times.values()), f"incomplete ranks: {log}"
    print(log.name, "warm pipeline ms", statistics.median(max(times[i]) for i in range(3, 30)))
PY
```

For an all-ready combine measurement independent of NIC traffic, use `python python/benchmark_intra_node_combine.py --quack-root "$QUACK_ROOT"`. To measure exchange separately, follow its own build and test procedure. The GPU exchange benchmark has dedicated single-node and paired two-node correctness launchers. [CPU exchange](../benchmarks/router_metadata_exchange/README.md) · [GPU exchange](../benchmarks/router_metadata_exchange2/README.md) · [Raw/CuTe metadata benchmarks](../metadata/README.md)

### Measuring clustered intra-node combine on Hopper

On one Hopper GPU, check the hardware cluster ranks, cancellation, partial column
groups, repeated launches and the per-group GPU and host prefixes. Then time the
production reduction with all inputs ready. This example uses 8,192 synthetic
output rows per source domain. For a closer workload match use the worker's
`rows_by_source` counts.

```bash
RDMA_PROXY_TEST_CUDA=1 PYTHONPATH=tests/python python -m unittest -v test_intra_node_combine.KernelTests
for cluster_m in 1 2; do
  python python/benchmark_intra_node_combine.py --ctas=8 --cluster-m="$cluster_m" \
    --rows-per-domain=8192 --hidden=7168 --tile-n=128 --group-tiles=2 \
    --warmup=10 --iterations=100 --json-output="results/combine-cluster-$cluster_m.json"
done
```

For the two-node comparison, set `--down-cluster-m=2`, `--down-sm-count=124`,
`--down-max-swizzle-size=2` and `--intra-node-combine-ctas=8` on both nodes.
Use `--intra-node-combine-relax-sm-guard` for the independent-block baseline
and `--intra-node-combine-match-down-cluster` for the clustered run. Keep the
same routing seed, tiles and `--benchmark-backward` setting for both. First run
with `--check-intra-node-combine --check-inter-node-combine --check-projections`
to check forward outputs and the combined input gradient. For timing, use the
same disabled checks on both runs. Compare median and p95 all-ready latency,
then compare warm complete-iteration time and backward `gemm_through_combine_ms`
across ranks. In Nsight Systems, the clustered intra-node launch should report
a grid of eight blocks and cluster dimensions of `(2, 1, 1)` in both passes.

Local verification used macOS 15.6.1 arm64, CPU PyTorch 1.13.1 and the Debug
native build. The Python suite passed 181 tests and skipped 12. All four selected
native tests passed. Both two-node launch scripts accepted the 124/8 configuration
in worker dry runs for all 16 ranks. GPU execution and the timing comparison above
still require the Hopper hosts. The host regression commands were

```bash
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
ctest --test-dir build/mock -R 'test_(down_wave_schedule|c_api|cpu_scatter|benchmark_routing)$' --output-on-failure
```

### Checking the first iteration on Hopper

Rebuild the payload and metadata exchange libraries in the existing Hopper build directory on **both nodes**, and deploy the matching meon Python worker. The pooled SwiGLU path uses the QuACK checkout selected by `QUACK_ROOT`.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared router_metadata_exchange2 -j4
```

For the numerical check, run the [two-node weighted backward workload](#checking-backward-dispatch-on-hopper) with `--num_iterations=2` and all projection, return and combine checks enabled. Use the same seed on both nodes. For timing, use the original five-iteration, 8,192-token command with its checks disabled and `--trace-up-launch`. Repeat it with `--no-benchmark-prepare-first-iteration` on both nodes for a baseline.

At 8,192 tokens, look for `Benchmark compute prepared before route 0: output_capacity_rows=98304` during setup. All five per-rank reports should show `phase=steady`, `reuse_barrier=peer_tcp` and `tail_retire_us`. The startup Gloo rendezvous precedes generation of route 0. With `--no-benchmark-peer-reuse`, all five report `reuse_barrier=gloo`. For nonempty routes that fit the reservation, the launch profile should also report `plan_cache=prepared`, `early_up_launch=1` and `local_forwarding_handoff=exchange_worker`.

For the up-GEMM to NVLink gap, measure the start of the first outgoing NVLink payload copy minus the start of that iteration’s GPU up kernel on the same GPU. Identify the kernel through `meon/up/up_call`. The kernel under `meon/setup/up_gemm_warmup` runs during setup. A negative interval means forwarding started first. Compare iteration 0 with 1–4, and compare process start to the first completed forward/backward result to account for the cost of initialization.

In H800 weighted-backward report 7 the last successful `cudaEventQuery` before the first outgoing local copy batch took 332–421 µs across the eight node-0 submission threads in iteration 0. The median for iterations 1–4 was 3.7 µs. To isolate the submission-thread warmup, compare payload libraries from `3351da8` and `ba7d247` with the same five-iteration command on both nodes. Capture CUDA and NVTX. On each thread that submits the first `cudaMemcpyBatchAsync`, look for one `meon/setup/nvlink_submit_event_query` range before route 0. This setup range is visible with the original `--nvlink_forward_prepared_nvtx_enabled=false`. Compare the live successful query and the interval from the end of the local staging graph to the first outgoing device copy for each iteration. The latter interval had medians of 495 µs and 50 µs respectively in report 7.

For the scatter upload warm-up, use weighted-backward report 9 (`ba7d247`) as the baseline. With the same five-iteration command and CUDA/NVTX capture, find one `meon/setup/cpu_scatter_upload` on each `rdma-scatter` thread before route 0. The range contains a pinned host-to-device copy and a private event record and synchronization. On that same thread, measure the host duration of the first **live** `cudaMemcpyAsync` and follow its event to the down-GEMM stream. Report 9 took a median 936 µs inside the host call for iteration 0 and 44 µs for iterations 1–4. The GPU up-GEMM end to down-GEMM start gap was 697 µs and 27 µs respectively. Compare both intervals and the time from process start to the first result. The setup range is visible with the original forwarding NVTX flag disabled.

In weighted-backward report 10 (`87a6ad6`), Nsight recorded a `TLS allocation` on each of the eight node-0 early forward RDMA threads inside its first `router/peer_transport_route_lock_held` range. On GPU 0 this took 563 µs of the 573 µs range. The other four iterations spent 8–12 µs in that range. GPU 0 also paused for 1.128 ms between its eighth (last locally staged) and ninth (first peer-received) forward NVLink batches. The same boundary took 17–22 µs in later iterations.

Rebuild `rdma_cpu_proxy_shared` on both nodes and repeat the report 10 command with the same trace settings. Find `meon/setup/early_forward_trace` on the same CPU thread that later installs peer routes. Check that the profiler's first thread-local allocation occurs during setup and compare the five live lock ranges. On GPU 0, align on the actual up-GEMM kernel, then compare the PCIe RX/TX rise, the last local copy end and the first peer-received copy start. These measure the effect of moving trace initialization and any wait that remains for remote batches.

To measure forward RDMA post skew, enable `--nvlink_forward_prepared_nvtx_enabled=true` on both nodes and collect traces with aligned clocks. The `rdma/first_forward_post` NVTX mark records each proxy’s first successful data post. With backward dispatch enabled, forward iterations 0–4 carry payloads 0, 2, 4, 6 and 8. For each forward iteration, subtract the earliest per-proxy timestamp from the latest.

Local checks used an Apple M1 Max, macOS 15.6.1, CPU PyTorch 1.13.1 and the Debug mock build. The main suites passed 192 Python and 49 native tests, with 12 and eight skips respectively. The metadata exchange passed 25 Python and 11 native tests, with two Python skips. Both node scripts accepted the 8,192-token weighted backward command in worker dry runs for all 16 ranks. The eight-rank native regression checks the setup and live queries on the same submitter, holds route 0's gather event pending, propagates a failed setup query and shuts down idle peers. It also exercises the first event-backed copy to a neighbor, route installation, return maps and backward reuse. The 16-proxy TCP loopback test delays one rank in iteration 0 and later iterations, checking that neither node can launch metadata early. Python tests cover mixed-version negotiation, the Gloo fallback, five consecutive route submissions, empty and single-iteration runs, activation growth, first-launch cancellation and retirement after backward or the final forward replay. The two-node Hopper numerical and timing checks above require GPUDirect RDMA.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_iteration_control$' --repeat until-fail:5 --output-on-failure
cmake --build build/return-maps-tsan --target test_benchmark_routing -j4
ctest --test-dir build/return-maps-tsan -R '^test_benchmark_routing$' --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 RME2_ABI_BIN="$PWD/build/exchange-host/test_native_abi" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
```

The scatter upload change was checked on macOS 15.6.1 arm64 with CPU PyTorch 1.13.1. The Debug build and full native suite used the first two commands above. The native suite passed 49 tests with eight skips, and the Python suite passed 193 with 12 skips. The scatter regression passed ten ThreadSanitizer runs covering repeated reservations, an interrupted upload, shutdown during setup, and the first route waiting for its own publication. The Python regression exercises cleanup when reservation fails before route 0. The additional host commands were

```bash
cmake --build build/return-maps-tsan --target test_cpu_scatter -j4
ctest --test-dir build/return-maps-tsan -R '^test_cpu_scatter$' --repeat until-fail:10 --output-on-failure
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

On Hopper, build `rdma_cpu_proxy_shared` on both nodes and run `test_cpu_scatter_cuda` from a CUDA-enabled test build. The two-node numerical check and report 9 timing comparison above require the H800 deployment.

For the report 10 trace change, the Debug build and full native test commands above passed 49 tests with eight CUDA skips on arm64 macOS 15.6.1. The reserved weighted-backward regression uses staging-release NVTX with detailed forwarding NVTX disabled. The ThreadSanitizer build and run of `test_benchmark_routing` also passed. The Python suite command with both thread limits passed 193 tests with 12 skips on CPU PyTorch 1.13.1. Measuring the change in the forwarding gap requires a fresh two-node H800 capture.

### Checking early backward NVLink forwarding

The [eight-rank mock](../tests/native/test_benchmark_routing.cpp#L486) withholds every `run_backward_payload` call and checks the local gradient bytes and unchanged RDMA send counters. It covers a late receiver, a mixed route, empty local phases, repeated stacks, skipped contexts and shutdown before the last acceptance or after local forwarding. The [Python regression](../tests/python/test_benchmark_routing_worker.py#L2031) fails saved replay after acceptance and checks that shutdown precedes slot reuse.

Host verification used an Apple M1 Max on arm64 macOS 15.6.1, Apple Clang 14.0.3, Python 3.9.12 and CPU PyTorch 1.13.1. Both builds used Debug with CUDA and verbs disabled. The native suite passed 50 tests with eight skips. Python passed 389 with 25 skips. The routing regression also passed under ThreadSanitizer.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake -S . -B build/mock-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build/mock-tsan --target test_benchmark_routing -j4
ctest --test-dir build/mock-tsan -R '^test_benchmark_routing$' --output-on-failure
```

The two-node H800 check remains outstanding. Use the [same launch array and fabric settings](python-library.md#compare-on-two-h800-nodes) on both hosts. Rebuild the shared library for each revision, set `LABEL` to a unique run name and keep epoch receivers enabled in both runs.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
args=(examples/run_meon4.py --forward-sleep-ms=2.0 --epoch-receivers --fixed-order --backward-down-act-pingpong)
"${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
nsys profile --trace=cuda,nvtx --sample=none -o "meon4-${LABEL}-node${NODE_RANK}" \
    "${launch[@]}" "${args[@]}" --trace-up-launch
"${launch[@]}" "${args[@]}" --report-timings --num_iterations=100
```

For each layer on each node, subtract the latest `meon/backward/wait_input_staging` end across local ranks from the earliest outgoing NVLink copy start. Report 13 had a median of 219 µs on node 0 over steps 1–4. Check the new `meon/backward/local_forwarding_requested` mark against `meon/backward/submit_payload`. For a separate diagnostic run add `--nvlink_forward_prepared_nvtx_enabled=true` to inspect receiver waits and the first batch barrier. Compare first peer-dependent ready publication, the activation-to-dW2 gap and the slowest rank's untraced step time as well.

### Checking backward completion with epoch receivers

The [notification regression](../tests/native/test_forward_round_protocol.cpp) withholds one coordinator's completion marker and alternates the delayed rank across two backward calls. The other rank can finish once its sends and all source phases are complete. Missing notifications still block dispatch. The [worker regression](../tests/python/test_benchmark_routing_worker.py) checks that a failed dispatch stops before score gradients and returns.

On arm64 macOS 15.6.1 with Python 3.9.12 and CPU PyTorch 1.13.1, the Debug mock build used neither CUDA nor verbs. The native suite passed 50 tests with eight skips. Python passed 358 with 22 skips. The notification regression passed ten consecutive ThreadSanitizer runs.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake -S . -B build/mock-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build/mock-tsan --target test_forward_round_protocol -j4
ctest --test-dir build/mock-tsan -R '^test_forward_round_protocol$' --repeat until-fail:10 --output-on-failure
```

The [two-node H800 numerical check and trace comparison](python-library.md#compare-on-two-h800-nodes) remain outstanding. Keep `--epoch-receivers` enabled on both builds and compare the gap before `score_grad`, the first return group and the full backward duration.

### Checking fused score gradients

The [scatter regression](../tests/native/test_cpu_scatter.cpp) runs the kernel's [per-route calculation](../native/include/score_gradients.hpp) on host copies of the forward codes and tile-zero addresses. The [Python tests](../tests/python/test_training_session.py) cover live lengths, strided source storage, empty routes and the optional ABI. The worker regression injects a launch error during delayed backward.

On arm64 macOS 15.6.1, Apple Clang 14.0.3, Python 3.9.12 and CPU PyTorch 1.13.1, the Debug mock suite passed 50 native tests with eight skips. Python passed 360 with 23 skips. The two-rank Gloo score and composed autograd references passed separately on loopback.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29963 --module unittest -v test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -m torch.distributed.run --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29964 --module unittest -v test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

<details>
<summary>Reproduce the additional CPU comparison with PyTorch</summary>

This local test substitutes a serial loop for the CUDA grids and exercises the same ctypes descriptor and per-route arithmetic. It matched PyTorch for top-4, top-8 and top-16, including the score-buffer gaps occupied by dX.

```bash
c++ -std=c++17 -dynamiclib -Iinclude -Inative/include -x c++ -o build/mock/score-host.dylib - <<'CPP'
#include "score_gradients.hpp"
#include <algorithm>
extern "C" int rdma_proxy_launch_score_gradients(const RdmaProxyScoreGradients* g, uintptr_t stream) {
    if (g->struct_size != sizeof(*g) || stream != (1ull << 40) + 33) return -1;
    for (uint64_t s = 0; s < g->num_sources; ++s)
        std::fill_n(g->scores + s * g->score_stride, g->capacity * g->top_k, 0.f);
    for (uint64_t i = 0; i < g->routes; ++i)
        if (!rdma_proxy::write_score_gradient(*g, i)) return -2;
    return 0;
}
CPP
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B - <<'PY'
from test_training_session import ScoreGradientTests, ctypes, torch, SimpleNamespace
from meon.score_gradients import bind_score_gradients
test = ScoreGradientTests()
launch = bind_score_gradients(ctypes.CDLL("build/mock/score-host.dylib"))
stream = SimpleNamespace(device=torch.device("cpu"), cuda_stream=2**40+33)
test.check_fused_scores(launch, stream, lambda status, name: test.assertEqual(status,0,name))
print("CPU per-route calculation and strided dS layout match PyTorch for top-4/8/16 and 3/8/17 partials, including empty and shrinking routes")
PY
```

</details>

CUDA compilation, stream ordering, two-node numerical validation and GPU timing require the target hosts. After updating Python and rebuilding on both H800 nodes, run this focused check on one GPU.

```bash
export RDMA_PROXY_BUILD_DIR="${RDMA_PROXY_BUILD_DIR:-$PWD/build-hopper}"
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
RDMA_PROXY_TEST_CUDA=1 PYTHONPATH=tests/python python -m unittest -v \
  test_training_session.ScoreGradientTests.test_fused_score_cuda_matches_pytorch
```

Then run [the two-node `run_meon4.py` check and capture](python-library.md#compare-on-two-h800-nodes) with identical settings on the previous and updated builds. Keep `--epoch-receivers` fixed. Verify [the two kernel names](python-library.md#fused-score-gradients) using CUDA launch correlation IDs. Compare the first-to-last score kernel span, the activation-gradient GEMM end to dW2 start, and the full backward duration. Report time waiting to enter `score_grad` separately.

### Checking backward kernel submission

With statistics disabled, [backward dispatch](../python/backward_activation.py#L88) checks transport success and queues the score and weight gradients on the activation stream. The [worker regression](../tests/python/test_benchmark_routing_worker.py) reuses caller outputs across three backwards, including an empty rank, with immediate and deferred completion. The [activation tests](../tests/python/test_backward_activation.py) check stream cleanup on launch, map restoration and dispatch failures.

Local verification on an Apple M1 Max with macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1 used the first command block in [Checking fused score gradients](#checking-fused-score-gradients). The Debug mock suite passed 50 native tests with eight CUDA skips. Python passed 388 tests with 25 skips. Both two-rank Gloo checks passed separately on loopback.

GPU correctness and latency still require Hopper. With `QUACK_ROOT` set, run the first command on one GPU. Use the [two-node launcher](python-library.md#compare-on-two-h800-nodes) for the remaining commands on both hosts. Update the Python checkout on both nodes. This change needs no native rebuild.

```bash
PYTHONPATH=tests/python python -m unittest -v test_backward_activation.HopperBackwardTests.test_prepared_forward_streams_activation_backward_and_runs_both_weight_gradients
args=(examples/run_meon4.py --forward-sleep-ms=2.0 --trace-up-launch --epoch-receivers --fixed-order --backward-down-act-pingpong)
"${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
nsys profile --trace=cuda,nvtx --sample=none -o "backward-submission-node${NODE_RANK}" "${launch[@]}" "${args[@]}"
```

For nonempty calls in steps 1–4, correlate CPU launches with GPU kernels by process and CUDA correlation ID. Check that the submitting thread no longer calls `cudaStreamSynchronize` on the compute stream between `launch_activation` and `score_grad`. The GPU order remains activation, clear, scatter, dW2, dW1. Compare dW2 GPU start minus activation GPU end and the full backward duration. In the original node 0 H800 capture ending in `run_meon4_12.nsys-rep`, the gap across 96 calls had a median of 220.4 µs and a p95 of 309.3 µs. The dW2 launch API can now start before the activation GEMM finishes.

### Checking backward dispatch on Hopper

Use the updated meon and QuACK checkouts on both nodes. Build the shared proxy in the existing Hopper build directory on each node. The worker loads the Python kernels from `QUACK_ROOT`.

```bash
export QUACK_ROOT="${QUACK_ROOT:-$PWD/../quack_for_communication_overlap}"
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
PYTHONPATH=tests/python python -m unittest -v test_backward_activation
RDMA_PROXY_TEST_CUDA=1 PYTHONPATH=tests/python python -m unittest -v test_inter_node_combine.KernelTests
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_hopper_backward_gather.py tests/test_linear_varlen_k.py::test_gemm_varlen_k_concat_out_m)
```

If the first down-projection weight gradient reports an unbound `len_m` in `quack/gemm_sm90.py`, update the QuACK checkout used by both nodes. The indexed GEMM varies K per expert and uses the full feature width for its M bound. This single-GPU test exercises the same transposed output, a partial M tile, repeated source rows and an empty expert against a PyTorch reference.

```bash
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_hopper_backward_gather.py::test_down_weight_grad_gather_k_partial_m_tile)
```

Append `--benchmark-backward` to both copies of the pooled, weighted, end-of-iteration-reset command. For a numerical run, append the following arguments last on both nodes. This checks the saved forward `X` before pool reuse, every `dH`, `pA`, `dW2` and `dW1` entry against FP32 references, and four original `dO` columns for every dispatched row. The `dX` check covers every source token and feature in blocks of 128 columns. It computes contributions with the original gate and up halves of `W1`, reconstructs token order from the original router assignments and sums across ranks using Gloo. The single-GPU input-gradient test above also checks scatter-add over repeated tokens and an empty expert.

```bash
--benchmark-backward --num_iterations=3 --num_tokens=1024 --check-projections --benchmark-metadata-validation
```

For timing, keep the original 8,192 tokens, five iterations and disabled checks. Look for `Backward up-proj act grad + combine` after the weight-gradient timings. `gemm_ms` covers the producer. `gemm_through_combine_ms` also includes return progress and the final token-order reduction. In Nsight Systems, select a steady iteration under `meon/backward/up_act_grad_combine`. Follow the GPU launch in `meon/backward/up_act_grad` and compare its interval with the NVLink copies and the intra-node combine kernel on their own streams. The first completed groups can move before the producer ends. The dense write under `meon/backward/inter_node_combine` follows reverse-RDMA completion. For width 7,168 with 128-column tiles and swizzle 4, there are 14 return groups of 512 columns.

Host verification used arm64 macOS 15.6.1, a Debug native build, Python 3.9.12 and CPU PyTorch 1.13.1. The native suite passed 49 tests with eight hardware skips. The Python suite passed 179 tests with eleven skips. The native return mock checked that the first backward group arrived before later groups were published, forward and backward readiness reset independently, empty producers participated, and reverse QP markers stayed ordered over two iterations. The CPU projection regression compared `dW1`, `dW2` and `dX` with PyTorch autograd. A separate two-rank Gloo test checked original-token gradients with contributions from both ranks and then with one empty rank.

Both two-node launchers passed worker dry runs for all 16 rank identities at 8,192 tokens and with the 1,024-token numerical overrides above. Each launcher's `TORCHRUN_BIN=echo` output supplied the worker arguments for `--dry-run` at the corresponding `RANK`, `LOCAL_RANK`, `GROUP_RANK`, `WORLD_SIZE=16` and `LOCAL_WORLD_SIZE=8`. The resulting native arguments created handles with the Debug mock library and `--cpu_affinity=none` on macOS. Hopper kernel execution, end-to-end two-node numerical validation and the Nsight overlap measurement remain hardware checks.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_backward_activation test_inter_node_combine
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
(cd tests/python && GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=127.0.0.1 --master_port=29945 --module unittest -v \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks)
```

### Forward W1 for dX on H800

Use both updated working trees on each host. The implementation starts from meon `as_lib` at `38aa275` and QuACK `main` at `34a283c`. Run these Bash commands from the meon root in the existing Hopper training environment. [Two-node build and fabric setup](python-library.md#install-on-both-hosts)

```bash
export QUACK_ROOT="$(cd ../quack_for_communication_overlap && pwd)"
export PYTHONPATH="$PWD/python:$PWD/tests/python:$QUACK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
```

**Fused kernel, one H800.** QuACK `9a86669` accepts the shared-W1 launch in its planner but fails during backward warmup at the `not concat_layout` assertion in `GemmSm90.__init__`. Use the checkout containing the constructor fix on both nodes and start new workers. The constructor accepts the B-only layout for the single-source, N-tile-major bulk reduction. The planner checks the forward W1 strides, scatter addresses and ready groups.

The meon test runs packed and shared W1 through the pregather launcher with interleaved dH, an empty expert, duplicate destinations in two scatter buffers and three return groups. It checks the allocation at binding, updates one half of W1 in place, replaces W1 storage, and compares every compact dX entry with two dense FP32 projections. The QuACK test includes the two-node check's D=1024, K=2I=4096, 192×128 tile and four N tiles per return group. It caps the grid at four CTAs so three routed rows exercise four store waves. It compares every scatter result against an exact FP32 reference and checks both counter entries.

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest -v \
  test_backward_activation.HopperBackwardTests.test_input_gradient_scatter_add_and_wave_publication
(cd "$QUACK_ROOT" && CUDA_VISIBLE_DEVICES=0 QUACK_CACHE_ENABLED=0 python -m pytest -q \
  tests/test_hopper_backward_gather.py::test_concat_b_k_scatter_reduction)
```

**Numerical check, both nodes.** Export `NODE_RANK=0` or `1`, `MASTER_ADDR` for node 0 and the other host's `PEER_HOST` in each shell. Start the same block on both. Three steps cover mixed routes, empty producer ranks, an in-place update and a differently strided replacement. The independent dense autograd check covers O, dX, dW1, dW2 and all eight score slots. D=1024 exercises two 512-column return groups.

```bash
set -eo pipefail
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" examples/run_meon.py)
for flag in --no-backward-dx-use-forward-w1 --backward-dx-use-forward-w1; do
    "${launch[@]}" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 "$flag"
done
```

**Profile, both nodes.** Reuse `launch` in the same shells. The five-step example uses 8 experts per rank, 8,192 tokens, D=7168, I=2048 and BF16. Both runs explicitly use the four in-flight chunks per QP indicated by the report 11 filename. Node 0 captures the same eight GPUs. Each rank logs its PyTorch peak allocated bytes from before initialization through the last backward and optimizer update.

```bash
dx_profiles=$(mktemp -d "$PWD/dx-w1.XXXXXX")
for mode in off on; do
    flag=--no-backward-dx-use-forward-w1
    if [[ $mode == on ]]; then flag=--backward-dx-use-forward-w1; fi
    stem="$dx_profiles/$mode-node$NODE_RANK"
    capture=()
    if [[ $NODE_RANK == 0 ]]; then
        capture=(nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph --sample=none --cpuctxsw=none
                 --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 --output="$stem")
    fi
    "${capture[@]}" "${launch[@]}" --report-peak-memory --num_iterations=5 --num_tokens=8192 \
        --token_dimension=7168 --grouped-gemm-output-dimension=2048 --max_in_flight_chunks_per_qp=4 \
        "$flag" 2>&1 | tee "$stem.log"
done
```

On node 0, export both captures. The checker requires one W1 repack in warmup and one per live rank-iteration for the packed path, and zero in both places for the shared path. It correlates the NVTX launch thread and CUDA correlation ID with the GPU kernel. It also checks for report 11's BF16 `direct_copy_kernel_cuda` with 458,752 blocks of 128 threads on the compute stream between input gather and dX. [Trace checker](../scripts/backward_dx_profile.py)

For current single-layer training captures, `meon/forward/pack_input` must finish before the backward API range begins. Use `api_to_final_ms` to measure the time from that call to the final combine. The checker also accepts historical captures with the input gather inside backward.

```bash
for mode in off on; do
    stem="$dx_profiles/$mode-node0"
    copies=1
    if [[ $mode == on ]]; then copies=0; fi
    nsys export --type sqlite --output="$stem.sqlite" "$stem.nsys-rep"
    python scripts/backward_dx_profile.py "$stem.sqlite" --expect-repacks="$copies"
done
```

On each node, compare the allocator high-water marks for the same rank. The isolated packed tensor occupies 469,762,048 bytes. The full training peak also includes the first gradients, route-dependent workspaces and optimizer tensors.

```bash
python - "$dx_profiles" "$NODE_RANK" <<'PY'
from pathlib import Path
import re, sys
def peaks(mode):
    log = (Path(sys.argv[1]) / f"{mode}-node{sys.argv[2]}.log").read_text()
    return {int(rank): int(size) for rank, size in re.findall(r"rank=(\d+) peak_allocated_bytes=(\d+)", log)}
off, on = peaks("off"), peaks("on")
assert len(off) == 8 and off.keys() == on.keys()
for rank in sorted(off):
    print(f"rank={rank} off_bytes={off[rank]} on_bytes={on[rank]} saved_MiB={(off[rank]-on[rank])/2**20:.2f}")
PY
```

**H800 reports 11 and 12.** The operator reported that the cold-compiled `h800-warmup` fused-kernel regression and the three-iteration, two-node dense autograd check above passed with shared W1. The full-size captures cover the same eight physical GPUs on node 0 of the two-node run, five steps at 8,192 tokens per rank, D=7168 and I=2048. The logged route counts match for all 40 rank-iterations. Report 12 records `--backward-dx-use-forward-w1` on the launch command.

Report 11 contains eight warmup W1 repacks and 40 live repacks. Report 12 contains zero of each, including zero BF16 copy kernels with the original launch dimensions anywhere in the capture. Each run has one fused dX GEMM per rank-iteration with 124 CTAs of 384 threads.

| Median duration per rank (ms) | Report 11 packed, all 40 | Report 12 shared, all 40 | Packed, steps 1–4 (32) | Shared, steps 1–4 (32) |
| --- | ---: | ---: | ---: | ---: |
| W1 repack time per iteration | 0.661 | 0 | 0.664 | 0 |
| Fused dX kernel | 7.751 | 7.752 | 7.751 | 7.752 |
| dX kernel start to final combine end | 9.876 | 9.784 | 9.790 | 9.743 |
| Backward input gather start to final combine end | 28.165 | 27.464 | 28.071 | 27.340 |
| Host return from launching `grad_output` generation to final combine end | 35.744 | 33.723 | 34.735 | 33.942 |
| `backward_pass` NVTX entry to final combine end | — | 33.706 | — | 33.928 |

Across steps 1–4 the input-gather-to-final interval fell by 0.731 ms (2.61%). It includes the packed-path copy, dispatch, weight gradients and returns. The broader interval fell by 0.793 ms (2.28%). Its start is the CUDA runtime return from the example's `randn_like(output)` launch immediately before `backward_pass`. In report 12 that return preceded the API range by 11–25 µs across all 40 samples. Report 11 predates the API range. The first step and time spent entering backward also affect the five-step medians.

The packed W1 allocation at this shape is 469,762,048 bytes (448 MiB) per GPU. Both captures had CUDA memory-usage tracing disabled and neither embedded stdout contains `peak_allocated_bytes`. The full-training PyTorch peak delta is still unmeasured. To collect it, reuse the original H800 training defaults and the `launch` array on both nodes. These two runs only need the rank logs. Use the peak comparison command above with their output directory.

```bash
dx_profiles=$(mktemp -d "$PWD/dx-peaks.XXXXXX")
"${launch[@]}" --report-peak-memory --no-backward-dx-use-forward-w1 2>&1 | tee "$dx_profiles/off-node$NODE_RANK.log"
"${launch[@]}" --report-peak-memory --backward-dx-use-forward-w1 2>&1 | tee "$dx_profiles/on-node$NODE_RANK.log"
```

**Mac verification.** The local runs used an Apple M1 Max, macOS 15.6.1 arm64, Python 3.9.12 and CPU PyTorch 1.13.1. Run these commands from the meon root with the Debug mock build.

```bash
export QUACK_ROOT="$(cd ../quack_for_communication_overlap && pwd)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
"$py" -B -m unittest discover -s tests/python -q
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29961 --module unittest -v \
  test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29962 --module unittest -v \
  test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
trace_dir=$(mktemp -d)
for id in 11 12; do
    "/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys" export --type sqlite \
        --output="$trace_dir/report$id.sqlite" "$HOME"/Downloads/*_ds_fused_"$id".nsys-rep
done
python3 -B scripts/backward_dx_profile.py "$trace_dir/report11.sqlite" --expect-repacks=1
python3 -B scripts/backward_dx_profile.py "$trace_dir/report12.sqlite" --expect-repacks=0
```

The Debug native suite passed 49 tests and skipped eight CUDA cases. The meon Python suite passed 207 tests and skipped 14. Both two-rank Gloo regressions passed on both ranks in separate loopback sessions. The QuACK host regression reproduced the warmup assertion on `9a86669` and passed with the fix. It runs the Python FFI builder, SM90 constructor and gate/up stride transform with stand-ins for CuTe host primitives. The seven GPU cases require Hopper and were skipped on the Mac. Nsight Systems 2026.6.1 exported reports 11 and 12. The trace checker accepted each capture with its recorded repack count and rejected each with the opposite count.

The following CPU tensor check measured allocation and copy operations at the full H800 W1 shape. With the packed path, construction and one training refresh allocated 469,762,048 bytes and issued two `aten::copy_` operations. With shared W1 both counts were zero. The caller's source and output exist before measurement. CUDA events and NVTX ranges are stubbed for this host check.

```bash
PYTHONPATH=python "$py" -B - <<'PY'
import contextlib
from unittest.mock import patch
import torch
from backward_input import InputGradient
w1 = torch.zeros((8, 4096, 7168), dtype=torch.bfloat16).mT
out = w1.new_empty((1, 7168))
with patch.object(torch.cuda, "Event"), patch.object(torch.cuda.nvtx, "range", return_value=contextlib.nullcontext()):
    for share in (False, True):
        with torch.autograd.profiler.profile(profile_memory=True) as record:
            dx = InputGradient(torch, w1, out, out, use_forward_w1=share)
            dx.refresh_weights(w1)
        size = sum(max(e.self_cpu_memory_usage, 0) for e in record.function_events)
        copies = sum(e.name == "aten::copy_" for e in record.function_events)
        assert (size, copies) == ((0, 0) if share else (w1.numel() * w1.element_size(), 2))
        print(share, size, copies)
        del dx
PY
```
