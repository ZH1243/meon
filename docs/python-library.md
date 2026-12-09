# Use meon from a PyTorch training process

Each torchrun rank owns one GPU, one proxy and eight local experts. The training profile uses 16 ranks across two Hopper nodes, 128 global experts and top-8 SwiGLU routing. Its defaults reproduce the five-iteration H800 configuration with 8,192 tokens per rank, model width 7,168 and expert intermediate width 2,048. [Base launcher settings](../config/two_node_torchrun.args) · [H800 overrides](../config/h800_training.args)

## Install on both hosts

Activate the conda environment that runs the existing Hopper benchmark. Use its CUDA-enabled PyTorch, matching CUDA toolkit and rdma-core. On both hosts, point `QUACK_ROOT` at the updated communication-overlap checkout with additive `ColVecReduce` support for the SM90 four-column pooled gather table. From the meon checkout on each host, with `CUDA_HOME` and `QUACK_ROOT` exported, run

```bash
export RDMA_PROXY_BUILD_DIR="$PWD/build-hopper"
cmake -S . -B "$RDMA_PROXY_BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
  -DRDMA_PROXY_REQUIRE_CUDA=ON -DRDMA_PROXY_REQUIRE_VERBS=ON
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
python -m pip install -e .
```

The API loads `librdma_cpu_proxy.so` and its sibling `librouter_metadata_exchange2.so` from the build directory. To use environment-local shared libraries, run `cmake --install "$RDMA_PROXY_BUILD_DIR" --prefix "$CONDA_PREFIX"` and unset `RDMA_PROXY_BUILD_DIR`. The default lookup checks the active environment's `lib` and `lib64` directories, then the checkout's `build-hopper`. Pass `library="/absolute/path/to/librdma_cpu_proxy.so"` to select a specific installation. Export the same NIC map, CUDA map, GID, RDMA port and peer address that work with the benchmark. The exchange backend requires CUDA device ID equal to the local rank. [Hopper environment and fabric setup](development.md#hopper-h100-quick-start)

## Call the layer

Call initialization, forward, backward and close in the same order on all 16 ranks. Initialization registers transport buffers, establishes the RDMA and IPC connections, captures the exchange and staging graphs and warms the compute path before the application submits its first route. The proxy retains these resources across calls. The application owns its model parameters and chooses its router and loss.

The default warmup borrows the first backward's gradient workspaces. If the parameters already exist during initialization, `initialize_proxy(warmup_weights=(w1, w2))` uses them for warmup. Every real forward binds the parameters passed to that call.

With forward-packed score codes enabled, each rank runs the backward decoder once during initialization. It widens 1,024 scratch codes to int64, shifts right by three for the source index and masks the low three bits for the original top-k slot. The scratch tensor uses the same dtype and CUDA device as the forward codes. The existing backward warmup synchronizes the compute stream before the first route.

```python
from meon import initialize_proxy, forward_pass, backward_pass

# w1 and w2 are the application's parameters for this rank's eight experts.
with initialize_proxy(num_iterations=5) as ep:
    for step in range(ep.num_iterations):
        x = next_token_batch()
        scores, expert_ids = router(x)  # scores for the selected experts
        output, ctx = forward_pass(ep, x, expert_ids, scores, w1, w2)
        grad_output = downstream_gradient(output)
        dx, dw1, dw2, dscores = backward_pass(grad_output, ctx)
        apply_gradients(dx, dw1, dw2, dscores)
```

For ordinary PyTorch training, replace the explicit forward and backward calls with the following inside the same session. At least one of `x`, `scores`, `w1` and `w2` must require gradients on every rank. Autograd propagates `dscores` through the application's top-k score selection or softmax.

```python
output = ep.moe(x, expert_ids, scores, w1, w2)
loss = downstream_loss(output)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

### Tensors on each rank

Here `T` is the configured local token count, `D` the model width and `I` the intermediate width. Global expert `e` belongs to rank `e // 8`, at local index `e % 8`.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x`, `output`, `grad_output`, `dx` | `[T, D]` | Model dtype on the local CUDA device, BF16 by default. Output and input gradients use the caller's original token order. |
| `expert_ids` | `[T, 8]` | Int32 or int64. Each row contains eight distinct global IDs in the range 0 through 127. |
| `scores`, `dscores` | `[T, 8]` | FP32. Supply finite, nonnegative scores. Meon uses each supplied value as is and returns its derivative in the original token and slot order, including for a zero score. |
| `w1`, `dw1` | `[8, D, 2*I]` | Up projection, with all gate columns followed by all up columns. A transposed contiguous `[8, 2*I, D]` allocation supplies the native weight layout directly. |
| `w2`, `dw2` | `[8, I, D]` | Down projection. Contiguous storage supplies the native weight layout directly. Both parameter gradients use the model dtype and include routes from all source ranks. |
| `ctx.saved_h` | `[local assignments, 2*I]` | Optional owned copy before backward. Rows follow the local packed expert order. Columns interleave gate and up values. |

`forward_pass` returns after combine completes. Pass the downstream derivative of the loss with respect to `output` into `backward_pass`. Keep the weights unchanged between the two calls. Each session holds one live route and its saved tensors. Backward consumes that route once. Returned outputs, copied activations and gradients belong to the caller and survive later calls and teardown. Submit tensors ready on the caller's current CUDA stream. The API joins its private streams before returning. Explicit and autograd calls use the same dispatch, compute, return and combine paths.

`num_iterations` is a finite count of forward/backward pairs and must match across ranks. Completing the final backward closes the session. The context manager also handles a collective early exit, including after a forward. An existing distributed default group, such as the trainer's NCCL group, remains owned by the application. Initialize it before meon if the trainer needs it. With no existing group, meon initializes and owns the Gloo default group for the session.

The explicit API accepts a worker argument list, a mapping, a node JSON path and keyword overrides. For example, `initialize_proxy(num_tokens=1024, token_dimension=512, grouped_gemm_output_dimension=256)` runs a smaller layer. Command-line flags, paths and environment variables follow the worker's parsing rules. Arguments apply over the shared launch profile and the H800 overrides. Native options still follow the worker's JSON and command-line precedence. The weighted, pooled Hopper backward pipeline determines which feature combinations are valid. [Worker flags](features.md) · [Native options](native-configuration.md)

## Run the example on both nodes

Set `NODE_RANK=0` on node 0 and `NODE_RANK=1` on node 1. Set `MASTER_ADDR` to node 0's rendezvous address on both hosts and `PEER_HOST` to the other host's reachable proxy address on each. In both shells, run

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" \
  examples/run_meon.py --check --num_iterations=3 --num_tokens=1024 \
  --token_dimension=512 --grouped-gemm-output-dimension=256
```

The example compares `O`, `dX`, both local weight gradients and `dScores` with an independent dense PyTorch autograd computation. The three-step check includes zero scores, a route that leaves half the expert ranks empty, in-place parameter updates and replacement parameter storage. Use `examples/run_meon.py` without the trailing flags to run the original five-step dimensions. [Runnable example](../examples/run_meon.py)

The current implementation copies tokens and route data into fixed registered or graph-captured buffers. Each forward and backward checks collective agreement before entering the native phase. By default backward refreshes its interleaved W1 storage each step.

Set `initialize_proxy(backward_dx_use_forward_w1=True)` or pass `--backward-dx-use-forward-w1` to read the current forward W1 in the fused Hopper dX GEMM. An aligned, contiguous `[E, 2*I, D]` allocation exposed as `.mT` shares the caller's storage throughout. For another stride layout or a misaligned base, dX shares the aligned copy forward already made. Each launch binds the current view, including warmup and the first backward after an optimizer update or parameter replacement. dW1 uses the public gate-half/up-half order in both modes. Select the companion QuACK checkout with `QUACK_ROOT`. [H800 numerical and profile commands](development.md#forward-w1-for-dx-on-h800)

During forward dispatch, the training metadata exchange supplies one original top-k slot byte per expert-list entry. Each GPU's `rdma-scatter` thread packs a uint16 source-and-slot code alongside the forward scatter address and FP32 weight for each live GEMM row. The existing scatter upload and completion event cover all three arrays. Rebuild both `librdma_cpu_proxy` and `librouter_metadata_exchange2` on both nodes to enable this path. With an older library that supports fused score returns, the worker uses the original backward slot lookup.

The down-projection activation-gradient GEMM computes `dO @ W2[e].T`. Its epilogue uses that accumulator and the unweighted SwiGLU activation recomputed from saved `H` to write one FP32 dot-product partial per packed row and N tile. With intermediate width 2,048 and tile width 256, each row has eight partials. Immediately after the activation gradient, `meon/backward/score_grad` decodes the source and slot on the GPU, obtains the compact token row from the forward scatter address and stores the FP32 sum of the partials. The first dX column group carries the live score rows on both NVLink and reverse RDMA. The two dX combine kernels sum the scores into the caller’s original token and slot order. A zero route weight still receives its score derivative. Recomputing from model-dtype `H` can give slightly different rounding from using the stored forward activation.

## Verification

The forward-packed score regressions ran on an Apple M1 Max with arm64 macOS 15.6.1, Apple Clang 14.0.3, CPU PyTorch 1.13.1 and Debug CMake builds. The two-rank Gloo test simulates the final combine and compares the score gradients with dense autograd.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
cmake -S . -B build/mock-tsan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=thread -fno-omit-frame-pointer' -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
cmake --build build/mock-tsan --target test_cpu_scatter -j4
TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/mock-tsan -R '^test_cpu_scatter$' \
  --repeat until-fail:10 --output-on-failure
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -v \
  test_backward_activation.BackwardActivationTests.test_warmup_decodes_only_packed_scores_before_stream_sync \
  test_training_session.ScoreGradientTests.test_forward_codes_scatter_high_sources_and_ignore_retired_rows \
  test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_training_driver_waits_for_caller_and_retires_before_next_forward
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python \
  /Users/zhuhao/opt/anaconda3/bin/python3 -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29963 \
  --module unittest -v test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
```

The native suite passed 49 tests and skipped eight CUDA checks. All 11 exchange tests and four metadata tests passed. The Python suite passed 205 tests and skipped 14. The warmup regression checks scratch storage, decoder ordering before stream synchronization and the fallback path. The training driver checks that warmup finishes once before the first route. The separate Gloo test passed on both ranks for mixed, empty and mixed routes with reversed source-buffer order. All ten ThreadSanitizer runs passed. The native scatter test checks sources 31 and 63 with slot 7 using mock buffers, distinct slots sharing a compact row, repeated N descriptors, cancellation while packing, an invalid slot and shorter and empty successor routes.

Earlier package checks also installed editable and wheel builds and imported them outside the checkout. The API matched the shell launchers' H800 settings on ranks 0 and 15. With CPU affinity disabled for macOS, the installed library accepted both the five-step profile and the smaller three-step check. On this CPU host, `/Users/zhuhao/opt/anaconda3/bin/python3 -m pytest --noconftest -p no:cacheprovider -q tests/test_hopper_backward_gather.py` in the QuACK checkout collected and skipped all five GPU cases.

On a Hopper GPU, run the following from the meon checkout. The native scatter test reads back the uploaded codes after the CUDA stream wait. The Python score test decodes synthetic 64-source metadata on the GPU. The QuACK regression checks individual FP32 partials for reordered descriptors, ragged M and N tiles, N swizzling and zero route weights. The activation-backward regression exercises streamed publication with eight partials per route and checks the resulting score and projection gradients.

```bash
cmake --build "$RDMA_PROXY_BUILD_DIR" --target test_cpu_scatter -j4
ctest --test-dir "$RDMA_PROXY_BUILD_DIR" -R '^test_cpu_scatter_cuda$' --output-on-failure
PYTHONPATH=tests/python python -m unittest -v \
  test_backward_activation.BackwardActivationTests.test_warmup_decodes_only_packed_scores_before_stream_sync \
  test_training_session.ScoreGradientTests.test_forward_codes_scatter_high_sources_and_ignore_retired_rows
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_hopper_backward_gather.py -k dgated)
PYTHONPATH=tests/python python -m unittest -v \
  test_backward_activation.HopperBackwardTests.test_prepared_forward_streams_activation_backward_and_runs_both_weight_gradients
RDMA_PROXY_TEST_CUDA=1 PYTHONPATH=tests/python python -m unittest -v \
  test_intra_node_combine.KernelTests.test_register_prefetch_group_readiness_and_reuse \
  test_inter_node_combine.KernelTests.test_score_columns_follow_token_order_and_overwrite_missing_rows
python benchmarks/router_metadata_exchange2/check_direct_x3_x4_gpu.py
```

To exercise eight activation-gradient partials and two dX return groups in the two-node H800 numerical check, set `--grouped-gemm-output-dimension=2048` and `--token_dimension=1024` in the three-step command on both nodes. In a five-step Nsight Systems profile, check that each nonempty forward issues one scatter H2D including the two code bytes per row. The backward `meon/backward/score_grad` range should read those device codes, sum the partials and write compact FP32 scores before the weight gradients. The final backward combine writes both dX and dScores.

Before decoder warmup, report 10 measured a median 10.05 ms host launch for the first right shift across the eight profiled H800 ranks, including 9.99 ms of CUDA module loading. The median host launch in iterations 1–4 was 6.53 µs. To verify the warmup, capture initialization in a fresh process on each rank and locate the first right-shift launch under `meon/setup/score_decode_warmup`. Compare its host launch time in iteration 0's `meon/backward/score_grad` with iterations 1–4.
