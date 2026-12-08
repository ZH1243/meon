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

The current implementation copies tokens and route data into fixed registered or graph-captured buffers. Each forward and backward checks collective agreement before entering the native phase. Backward refreshes its interleaved W1 storage each step so optimizer updates take effect.

The down-projection activation-gradient GEMM computes `dO @ W2[e].T`. Its epilogue reuses that accumulator and the unweighted SwiGLU activation recomputed from saved `H` to write one FP32 dot-product partial per packed route and N tile. With intermediate width 2,048 and tile width 256, each route has eight partials. The training metadata exchange carries one byte per assignment identifying its original top-k slot. Before backward dispatch the worker uploads these slot lists from the installed host records and maps them into packed expert order. Immediately after the activation gradient, `meon/backward/score_grad` sums the partials and writes one element per assignment into compact FP32 score rows. The first dX column group carries the live score rows on both NVLink and reverse RDMA. The two dX combine kernels also sum the scores into the caller’s original token and slot order. Rebuild both `librdma_cpu_proxy` and `librouter_metadata_exchange2` on both nodes for this path. A zero route weight still receives its score derivative. Recomputing from model-dtype `H` can give slightly different rounding from using the stored forward activation.

## Verification

Host verification used arm64 macOS 15.6.1, CPU PyTorch 1.13.1 and Debug CMake builds. The package was also installed in editable mode and from a wheel and imported outside the checkout. The worker options, native overrides and node JSON selected by the Python API matched the two shell launchers with the H800 settings on ranks 0 and 15. With CPU affinity disabled for macOS, the installed native library accepted both the five-step profile and the smaller three-step check. The following commands exercised the native and Python regressions and the packed score mapping across two CPU ranks. The CPU test uses Gloo to simulate the final combine.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python \
  /Users/zhuhao/opt/anaconda3/bin/python3 -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29963 \
  --module unittest -v test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
```

The Python suite exercises the score-slot mapping, CPU scatter, activation backward, and combine sequencing. The separate two-rank Gloo invocation passed on both ranks, including the transition from an empty expert rank back to mixed routing. The native suite passed 49 tests and skipped eight hardware checks. All 11 exchange tests and four metadata tests passed. On this CPU host, `/Users/zhuhao/opt/anaconda3/bin/python3 -m pytest --noconftest -p no:cacheprovider -q tests/test_hopper_backward_gather.py` in the QuACK checkout collected and skipped all five GPU cases.

On a Hopper GPU, run the following from the meon checkout. The QuACK regression checks individual FP32 partials for reordered descriptors, ragged M and N tiles, N swizzling and zero route weights. The meon regression exercises streamed publication with eight partials per route and checks the resulting score and projection gradients.

```bash
(cd "$QUACK_ROOT" && python -m pytest -q tests/test_hopper_backward_gather.py -k dgated)
PYTHONPATH=tests/python python -m unittest -v \
  test_backward_activation.HopperBackwardTests.test_prepared_forward_streams_activation_backward_and_runs_both_weight_gradients
RDMA_PROXY_TEST_CUDA=1 PYTHONPATH=tests/python python -m unittest -v \
  test_intra_node_combine.KernelTests.test_register_prefetch_group_readiness_and_reuse \
  test_inter_node_combine.KernelTests.test_score_columns_follow_token_order_and_overwrite_missing_rows
python benchmarks/router_metadata_exchange2/check_direct_x3_x4_gpu.py
```

The two-node H800 numerical check above and a new five-step Nsight Systems profile remain hardware validation steps. To exercise eight activation-gradient partials and two dX return groups, set `--grouped-gemm-output-dimension=2048` and `--token_dimension=1024` in the three-step command on both nodes. In a profile of the default run, verify that `meon/backward/score_grad` precedes the weight gradients and that the final backward combine writes both dX and dScores. Compare full backward and iteration latency across runs.
