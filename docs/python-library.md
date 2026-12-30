# Use meon from a PyTorch process

Each torchrun rank owns one GPU, one proxy and a contiguous range of experts. Launch eight ranks on one Hopper node or 16 across two, with eight GPUs per node. The default training profile uses 256 global experts and top-8 SwiGLU routing. It defaults to five forward calls per rank with 8,192 tokens per call, model width 7,168 and expert intermediate width 2,048. [Base launcher settings](../config/two_node_torchrun.args) · [H800 overrides](../config/h800_training.args)

## Install on both hosts

Activate the conda environment that runs the existing Hopper benchmark. Use its CUDA-enabled PyTorch and matching CUDA toolkit. Two-node runs also require rdma-core. On each host, point `QUACK_ROOT` at the updated communication-overlap checkout with additive `ColVecReduce` support for the SM90 four-column pooled gather table. From the meon checkout on each host, with `CUDA_HOME` and `QUACK_ROOT` exported, run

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

The API loads `librdma_cpu_proxy.so` and its sibling `librouter_metadata_exchange2.so` from the build directory. To use environment-local shared libraries, run `cmake --install "$RDMA_PROXY_BUILD_DIR" --prefix "$CONDA_PREFIX"` and unset `RDMA_PROXY_BUILD_DIR`. The default lookup checks the active environment's `lib` and `lib64` directories, then the checkout's `build-hopper`. Pass `library="/absolute/path/to/librdma_cpu_proxy.so"` to select a specific installation.

For two nodes, set the peer address, RDMA port and GID for each host. To [select one active NIC per GPU automatically](features.md#automatic-device-maps), run `unset CUDA_DEVICE_MAP RDMA_DEVICE_MAP` on both hosts before torchrun. The default CUDA ordinals 0–7 match local ranks as required by the exchange backend. `initialize_proxy` passes the selected NICs to the native proxy without modifying the environment. [Hopper environment and fabric setup](development.md#hopper-h100-quick-start)

## Single-node H800

Rebuild both shared libraries and update Python using the [installation steps](#install-on-both-hosts) on one Linux host. For a CUDA-only installation, change `-DRDMA_PROXY_REQUIRE_VERBS=ON` to `-DRDMA_PROXY_REQUIRE_VERBS=OFF`. Expose eight peer-accessible Hopper GPUs with CUDA IPC and native peer atomics. Use local CUDA ordinals 0 through 7 in rank order. Keep `QUACK_ROOT` and `RDMA_PROXY_BUILD_DIR` exported. Clear `RDMA_PROXY_CONFIG` if it points to a two-node JSON file.

From the checkout, run either example with the same application flags as on two nodes.

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 examples/run_forward3.py \
  --mode=forward-only --inter-node-combine-per-group --defer-iteration-completion \
  --no-check-router-inputs --up-gemm-workspace-capacity-factor=1.5 \
  --forward-sleep-ms=1.0 --trace-up-launch

torchrun --standalone --nnodes=1 --nproc-per-node=8 examples/run_meon3.py \
  --forward-sleep-ms=1.0 --backward-dx-use-forward-w1 \
  --inter-node-combine-per-group --defer-iteration-completion --no-check-router-inputs \
  --reserve-saved-forward-slots=3 --saved-for-backward-slot-capacity-factor=1.5 \
  --up-gemm-workspace-capacity-factor=1.5
```

For a smaller dense-reference check, append `--check --num_iterations=2 --num_tokens=1024 --token_dimension=1024` to each command. For separate full-size unchecked runs, append `--report-timings --report-peak-memory`. The sleep remains in the example between adjacent forwards. Checked training holds each layer's results and delays SGD until the reference has used the original weights.

`initialize_proxy()` uses torchrun's `WORLD_SIZE=LOCAL_WORLD_SIZE=8` to select [single_node_config.json](../config/single_node_config.json). It still reads the same two argument files, including `--down-output-reset=end-of-iteration`. It drops the profiles' two-node count and reverse RDMA options, disables early forward RDMA and ignores `PEER_HOST`. An explicit `--rdma-return-token-results` override requires a second node.

The eight sources exchange routing records over CUDA IPC and move payloads over NVLink. `--inter-node-combine-per-group` produces token-order outputs and score gradients from the local sums using their local ready count. With `--defer-iteration-completion`, the caller can overlap work with the remaining local completion vote and route retirement. The next call, close or final shutdown joins that work. There is no reverse RDMA tail to overlap. Native call agreement logs `meon training_control=native_shm`. Gloo still handles setup, diagnostics and fallback.

With 128 experts and top-8, each GPU owns 16 experts. The two reusable BF16 dense buffers still take 224 MiB per GPU. Unchecked training adds dW1 `[16,7168,4096]` (896 MiB), dW2 `[16,2048,7168]` (448 MiB) and FP32 dScores `[8192,8]` (0.25 MiB), for **1,568.25 MiB** of reusable outputs per GPU. Parameters, saved slots, input tensors and internal workspaces are separate. `--num_experts=64` gives eight local experts on one node and changes the global model.

## Call the layer

Call initialization, forward, backward and close in the same order on every rank. Initialization sets up IPC buffers and any RDMA connections, captures the exchange and staging graphs and warms the compute path before the application submits its first route. The proxy retains these resources across calls. The application owns its model parameters and chooses its router and loss.

With the default `enable_backward=True` and internally allocated outputs, warmup borrows the first backward's gradient workspaces. A forward-only proxy creates a temporary pair of forward weights for warmup. In either mode, `initialize_proxy(warmup_weights=(w1, w2))` uses the supplied parameters for warmup. Every real forward binds the parameters passed to that call.

### Persistent sessions

Use `persistent=True` when the training loop decides when to stop. Rebuild the native library and use the same session lifetime, backward setting and geometry on all 8 or 16 ranks.

```python
from meon import initialize_proxy

with initialize_proxy(
    worker_options,
    persistent=True,
    statistics_mode="disabled",
    caller_allocated_outputs=True,
) as ep:
    output, gradients = allocate_outputs(ep)  # Application-owned buffers, see layouts below.
    for x, ids, scores, grad in batches:
        y, ctx = ep.forward_pass(x, ids, scores, w1, w2, out=output)
        consume(y)
        dx, dw1, dw2, dscores = ep.backward_pass(grad, ctx, out=gradients)
        update_parameters(w1, w2, dw1, dw2)
```

The context manager calls `ep.close()` after the loop. Frameworks managing the lifecycle directly should call it on all ranks in a `finally` block. Close joins pending transport and route retirement, releases any unconsumed contexts and tears down the proxy once. Repeated close is harmless. With [deferred completion](#deferring-forward-and-backward-completion), the last successful call returns fully computed tensors just like an intermediate call. You can submit the last optimizer update before close. Synchronize your optimizer stream when you need its work to have completed. Always handle late errors from close.

For forward-only use, add `enable_backward=False` and omit the backward call. For autograd, leave `caller_allocated_outputs=False` and use `ep.moe(x, ids, scores, w1, w2)`. A saved context holds its forward's resources until its backward retires or the session closes. Bound the number of outstanding forwards independently of the statistics policy. [Output layouts and stream ownership](#caller-allocated-outputs) · [Runnable v4 examples](#compare-persistent-and-finite-sessions-on-h800)

#### Sequence budget

`persistent=False` remains the default. In persistent mode the implementation replaces forward counts from the profiles, JSON, `num_forward_calls` and its `num_iterations` alias. The read-only `ep.num_forward_calls` reports the effective safety limit. Use your application's stopping condition for the loop.

Each return group consumes one sequence number, even when it carries zero bytes. For the resolved width D, down tile N and swizzle size S, the existing protocol requires `forwards × groups × passes < (1 << 30) - 1`.

```python
groups = (D + N * S - 1) // (N * S)
passes = 2 if enable_backward else 1
maximum_forwards = ((1 << 30) - 2) // groups // passes
```

Both topologies use the same limit. H800 uses D = 7,168, N = 128 and S = 4, so each pass has 14 groups.

| Session | Maximum forwards per rank | Reserved backwards |
| --- | ---: | ---: |
| Forward only | 76,695,844 | 0 |
| Training | 38,347,922 | 38,347,922 |

Only successful forwards consume the forward budget. Training reserves a backward for every possible forward, including those eventually run without saving. No buffers are preallocated for the maximum call count. There is no sequence wraparound or automatic reconnection.

The last valid call returns normally. While contexts remain, an additional forward is rejected collectively and outstanding backwards can still run. Once the budget is exhausted and all contexts are consumed, another forward or backward joins pending work, closes collectively and raises a `RuntimeError` identifying the exhausted budget. An explicit close is valid at any point. Start a fresh session collectively to continue beyond the ceiling.

### Performance statistics

Select the policy with `initialize_proxy(..., statistics_mode="bounded", statistics_capacity=1024)`. The capacity must be a positive integer. The session exposes `ep.statistics_mode` and `ep.statistics_capacity`.

| Mode | Collection and reporting |
| --- | --- |
| `"disabled"` | Persistent default. Skip internal performance histories, timing-only CUDA events, throughput calculations and timing reports. |
| `"bounded"` | Retain the latest `statistics_capacity` records per history (default 1,024). Reports preserve the original iteration IDs. RDMA summaries cover the retained bandwidth samples. |
| `"full"` | Retain the full history. Host memory and shutdown reporting time can grow with the number of calls. Use this for short runs. |

Omitting the mode in a finite session preserves the existing native full history and trace-dependent Python reporting. Explicit bounded and full modes report pipeline timings at normal completion or collective close. Each forward supplies a pipeline sample. Native bandwidth records count dispatches, so a backward can also consume a record. Communication counters, correctness checks, buffer reuse protections and error handling remain active in every mode.

With `statistics_mode="disabled"`, as in [run_meon4.py](../examples/run_meon4.py), the CPU can queue score and weight gradients as soon as gradient transport succeeds. The activation GEMM and its consumers run in order on the same CUDA stream. Bounded and full modes wait for the activation GEMM on the host to measure its completion. [Backward launch order and profiling](development.md#checking-backward-kernel-submission)

`--trace-up-launch` keeps NVTX ranges even with statistics disabled. Plan-cache and up-launch duration histories require both tracing and statistics. The examples' `--report-timings` and `--report-peak-memory` are independent. The forward example retains one application latency per call when timing is requested. Leave that option off when measuring long-run resident memory.

The H800 profile enables [prepared pooled up-GEMM replay](architecture.md#up-scatter-and-down) automatically. Look for `pooled_up_plan_replay=True` at setup. With `--trace-up-launch`, each nonempty `meon/up/up_call` marks either `meon/up/plan_reused` for direct replay or `meon/up/plan_lookup` when entering QuACK's frontend. The frontend can hit its own cache. A lookup alone does not imply compilation. Different layers can share the resolved plan across changes to W1, saved H and live row counts. The first call with a different save mode can require a lookup. [H800 verification](#pooled-up-gemm-plan-reuse-across-layers)

Keep the bundled H800 worker checks off for long runs. Some optional worker-side return and projection checks publish per-iteration records in QuACK's fixed-size local IPC control area. They can exhaust that area independently of statistics. The examples' application-level `--check` uses a separate dense reference.

### Selecting launch profiles

`initialize_proxy()` loads two argument files in order. Use either keyword to replace one file, or supply both. Omitting a keyword or passing `None` keeps its bundled default.

| Keyword | Bundled default |
| --- | --- |
| `base_args_file` | [two_node_torchrun.args](../config/two_node_torchrun.args) |
| `training_args_file` | [h800_training.args](../config/h800_training.args) |

For example, copy the bundled files to a local `profiles/` directory, customize them for your cluster, and select them on each rank.

```python
from pathlib import Path
from meon import initialize_proxy

with initialize_proxy(
    base_args_file="profiles/two_node_torchrun.args",
    training_args_file=Path("profiles/h800_training.args"),
    num_forward_calls=3,
) as ep:
    ...
```

Each rank reads its own files before CUDA initialization. String and path-like arguments accept absolute paths or paths relative to the process working directory. For a bare filename missing there, Meon also checks its installed `config/` directory. A missing file raises `FileNotFoundError`. Use one argument per line, including a separate line for a value when the flag uses the two-argument form.

The training file takes precedence over the base file. Worker arguments or a mapping in `config` apply next, followed by explicit worker keyword overrides. A path passed to `config` still selects the node JSON. Both modes read both profiles, and `enable_backward=False` still disables the backward pipeline after parsing the requested settings.

The bundled H800 profile enables fixed order and epoch receivers for both forward-only and training sessions, whether finite or persistent. Training also uses backward ping-pong. With the [two-node launcher](#compare-on-two-h800-nodes), run the same command on both hosts.

```bash
"${launch[@]}" examples/run_forward4.py --forward-sleep-ms=2.0
"${launch[@]}" examples/run_meon4.py --forward-sleep-ms=2.0 --trace-up-launch
```

| H800 profile setting | Command-line override | Python keyword override |
| --- | --- | --- |
| [`--epoch-receivers`](#epoch-receivers) | `--no-epoch-receivers` | `epoch_receivers=False` |
| [`--fixed-order`](#fixed-order-forwards) | `--no-fixed-order` | `fixed_order=False` |
| [`--backward-down-act-pingpong`](#ping-pong-for-the-down-projection-activation-gradient) | `--no-backward-down-act-pingpong` | `backward_down_act_pingpong=False` |

Use identical settings and call schedules on all ranks. For collective validation and retries, disable both schedule options. The v4 examples check the schedule once at startup if either `ep.fixed_order` or `ep.epoch_receivers` is enabled. With `enable_backward=False`, Meon keeps both schedule settings and disables backward ping-pong.

### Forward down GEMM and intra-node combine budgets

To tune only the forward pass, add either or both lines to [h800_training.args](../config/h800_training.args) on both hosts. The same flags work after `examples/run_meon4.py` and `examples/run_forward4.py`.

```text
--forward-down-sm-count=120
--forward-intra-node-combine-ctas=12
```

With the bundled H800 settings, this example gives the following grids.

| Pass | GEMM CTA cap | Intra-node combine CTAs |
| --- | --- | --- |
| Forward down projection | 120 | 12 |
| Backward up-projection activation gradient (dX) | 124 | 8 |

Python callers can use `initialize_proxy(forward_down_sm_count=120, forward_intra_node_combine_ctas=12)`. Each omitted override inherits its own base setting, `--down-sm-count` or `--intra-node-combine-ctas`. The base settings always govern dX. Inter-node combine keeps its own grid. The startup log reports both pairs.

The worker checks each active pair against device capacity. For the H800 profile with cluster M of 1 and swizzle of 4, choose a down budget divisible by four and leave one SM per combine CTA. Rebuild the native library on both hosts to publish different forward and dX schedules in one transfer. An older library uses QuACK to prepare the extra dX schedule in Python. [Verification](development.md#forward-and-backward-cta-budgets)

### Expert count and top-k

On one or two Hopper nodes with eight GPUs each, choose **64, 128 or 256 global experts** and **top-4, top-8 or top-16** independently. All nine combinations use `--benchmark-metadata-exchange`. The H800 profile selects 256 and 8. Rebuild both shared libraries and update Python on every host before changing the shape. The [installation command](#install-on-both-hosts) builds both libraries.

Use the same values on all ranks. A session fixes the routing shape at initialization. The application can change the selected experts and scores every forward. For example, to use 64 global experts with sixteen selected experts per token, run

```python
from meon import initialize_proxy

with initialize_proxy(num_experts=64, top_k=16) as ep:
    assert (ep.num_experts, ep.local_experts, ep.top_k) == (64, 64 // ep.world_size, 16)
    # Build the router and per-rank weights with these dimensions.
```

The equivalent profile lines are `--num_experts=64` and `--top_k=16`. Both version-3 examples accept the same overrides. The version-2 examples retain their 128/top-8 routing for baseline comparisons.

| Global experts | Experts per GPU on one node | Experts per GPU on two nodes |
| ---: | ---: | ---: |
| 64 | 8 | 4 |
| 128 | 16 | 8 |
| 256 | 32 | 16 |

For `E = ep.local_experts = ep.num_experts // ep.world_size`, global rank r owns expert IDs rE through (r+1)E − 1.

For fixed token count and widths, doubling the expert count doubles the local parameter and weight-gradient sizes. Doubling top-k doubles the number of assignments, the initial saved-row target and the size of each score tensor. A token can select more experts than one GPU owns. Multiple assignments to the same GPU share a token row while retaining distinct score slots.

To check every combination with the H800 scheduling settings, set `NODE_RANK`, `MASTER_ADDR` and `PEER_HOST` as in the [paired runs](#paired-correctness-and-profiling-commands). Run this Bash loop on both hosts. The small token count and model width limit memory for the dense reference.

```bash
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
common=(--check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
        --grouped-gemm-output-dimension=2048 --inter-node-combine-per-group
        --down-output-reset=end-of-iteration --defer-iteration-completion)
train=(--backward-dx-use-forward-w1 --reserve-saved-forward-slots=3
       --saved-for-backward-slot-capacity-factor=1.5 --up-gemm-workspace-capacity-factor=1.5)
for experts in 64 128 256; do
    for k in 4 8 16; do
        shape=(--num_experts="$experts" --top_k="$k")
        "${launch[@]}" examples/run_forward3.py "${common[@]}" "${shape[@]}" || exit 1
        "${launch[@]}" examples/run_meon3.py "${common[@]}" "${shape[@]}" "${train[@]}" || exit 1
    done
done
```

For the full workload, use `--num_tokens=8192 --token_dimension=7168`. Run timing and memory comparisons separately without `--check` and with `--report-timings --report-peak-memory`.

### Forward-only execution

```python
from meon import initialize_proxy

with initialize_proxy(enable_backward=False, num_forward_calls=3) as ep:
    for x, expert_ids, scores in three_batches:
        output, _ = ep.forward_pass(x, expert_ids, scores, w1, w2)
        consume(output)
```

| Initialization | Omit `save_for_backward` | Pass `False` | Pass `True` |
| --- | --- | --- | --- |
| `enable_backward=True` (default) | `(output, ctx)` | `(output, None)` | `(output, ctx)` |
| `enable_backward=False` | `(output, None)` | `(output, None)` | Error |

The module-level `forward_pass(ep, ...)` follows the same defaults. A forward-only proxy rejects `ep.backward_pass(...)` and the autograd entry point `ep.moe(...)`. Use `forward_pass` even if a caller's weights require gradients. The returned output belongs to the caller and has no autograd history. In either mode only successful forward calls consume the budget. With per-call agreement, a rejected call leaves the budget available for a retry.

Set the initialization keyword on every rank. The ranks agree on the mode over Gloo before native transport initialization. The H800 profile skips the per-forward vote. To restore per-call agreement, set `fixed_order=False, epoch_receivers=False` on every rank. With `MEON_TRAINING_CONTROL=auto` (the default), these votes use shared memory when all ranks report support. Two-node sessions also exchange votes over TCP. Rank 0 prints `meon training_control=native_shm` or `meon training_control=native_tcp_shm` at startup. A rank requesting `MEON_TRAINING_CONTROL=gloo`, an older library or worker without forward-only votes, or an unavailable native channel selects Gloo for everyone. Validation errors and call mismatches use Gloo to report details before a retry.

The forward-only proxy runs the caller's weighted routing, up-GEMM, activated SwiGLU output, down-GEMM, payload returns and token-order combine. The token-order combine finishes before each rank signals native iteration completion. The worker joins the remaining GPU work before retiring the borrowed route.

The single keyword overrides the H800 profile's benchmark backward setting. It skips all three saved packed X/H slots, the shared preactivation store, gradient buffers and scratch, score-slot packing and score returns, backward warmup, and native backward dispatch and combine. The shared up-GEMM workspace capacity still applies to the activated output. [H800 comparison commands](#check-and-profile-forward-only-execution-on-h800)

### Fixed-order forwards

The H800 profile enables `--fixed-order` in both modes to skip the internal forward `call_agreement` vote. All ranks must issue the same valid calls, use the same save flags and backward context IDs, and close together. Tokens, scores, selected experts and local workloads can change every call. Use `--no-fixed-order` to restore forward voting.

Rebuild `rdma_cpu_proxy_shared` and update Python on all hosts. Setup rejects mixed modes, `--no-benchmark-peer-reuse` and workers without the required native support.

| Session | When metadata becomes reusable | Rank 0 startup message |
| --- | --- | --- |
| Training | After the existing `forward_done` vote or barrier, including unsaved forwards | `meon metadata_reuse=forward_done fixed_order=true` |
| Forward-only | After `iteration_done` | `meon metadata_reuse=iteration_done fixed_order=true` |

- **Startup and reuse.** Setup authorizes the first forward. Each rank retires the previous route before signaling completion. For saved forwards this includes copying the route needed by backward. The next forward joins any pending completion, checks local readiness, stages inputs and waits for its CUDA event. No forward vote, separate reuse exchange or graph launch barrier is needed. [Ordering](architecture.md#processes-storage-and-setup)
- **Training.** The profile also enables [epoch receivers](#epoch-receivers). Pass `--no-epoch-receivers` to keep backward admission and the forward payload start handshake. The training example keeps its per-layer barriers. [Two-node checks and profiling](#compare-on-two-h800-nodes)
- **Errors and close.** Each rank still checks its own arguments. A failed forward ends the local session. Other ranks may have started exchanging metadata and can fail or time out. Stop the whole job on failure. Use `--no-fixed-order --no-epoch-receivers` for collective validation, retries or coordinated early exit with different requests. Explicit close remains collective and drains the last operation.
- **Example.** `run_forward4.py` skips the per-layer `dist.barrier()` by default. Pass `--no-fixed-order` to restore it. Use the same `--check` setting on all ranks to select the default process group. The example compares step counts, check mode and timing mode once at startup. Timing runs retain one initial barrier. Dense checks still run their own collectives.

After [installation](#install-on-both-hosts), set `NODE_RANK` to 0 or 1 and use the existing fabric and rendezvous exports. Run these commands on both Hopper hosts in the same order.

```bash
launch=(torchrun --nnodes=2 --nproc_per_node=8 --node_rank="${NODE_RANK:?}"
        --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}"
        examples/run_forward4.py --forward-sleep-ms=1.0)
"${launch[@]}" --check --num_iterations=2 --num_tokens=1024 --token_dimension=1024
"${launch[@]}" --report-timings --trace-up-launch
"${launch[@]}" --no-fixed-order --report-timings --trace-up-launch
```

Compare the slowest rank's `end_to_end_ms` across the two timing runs. This includes the final drain and any example barriers. The per-call `return_ms` excludes the example barriers. In a fixed-order trace, expect no `meon/forward/barrier` or `meon/control/call_agreement` inside the forward loop. The close vote can still appear after it. Look for `meon/control/iteration_done` on the coordinator with deferral enabled. A `meon/control/join_pending` interval can still contain time waiting for slower peers.

### Deferring forward and backward completion

On one or two Hopper nodes with eight GPUs each, set the following options on every rank to overlap caller work with completion and any remaining transport. Both training and forward-only sessions support this option.

```python
with initialize_proxy(enable_backward=True, num_forward_calls=3,
                      inter_node_combine_per_group=True,
                      down_output_reset="end-of-iteration",
                      defer_iteration_completion=True) as ep:
    for x, ids, scores, grad in three_batches:
        output, ctx = ep.forward_pass(x, ids, scores, w1, w2)
        consume(output)
        dx, dw1, dw2, dscores = ep.backward_pass(grad, ctx)
        consume_gradients(dx, dw1, dw2, dscores)
```

The worker parser defaults to synchronous completion. The bundled H800 profile enables deferral. The embedded worker accepts `--defer-iteration-completion` and `--no-defer-iteration-completion` in the launch profiles or after either example's script name. It requires `--inter-node-combine-per-group --down-output-reset=end-of-iteration`. With just these two settings, the clear can overlap reverse RDMA and each call waits for its completion barrier and retirement.

With deferral enabled, each intermediate call returns ready tensors. The local `reset_end` event follows the producer GEMM and final combine. Outgoing RDMA sends read separate node sums. The coordinator continues running even if the caller stays idle.

| Call | Foreground return point | Coordinator work |
| --- | --- | --- |
| Saved training forward | Local clear and `save_for_backward` complete. Returns `(output, ctx)`. | Finish transport, vote on capture at `forward_done`, release the forward and retire borrowed metadata. |
| Unsaved training forward | Local clear completes. Returns `(output, None)`. | Finish transport, enter `forward_done` and release the route. |
| Forward with `enable_backward=False` | Local clear completes. Returns `(output, None)`. | Finish transport, enter `iteration_done` and retire the route. |
| Forward-only with `fixed_order=True` | Local clear completes. Returns `(output, None)`. | Finish transport, retire the route and enter `iteration_done`. |
| Training with `fixed_order=True` | Same as the corresponding saved or unsaved training forward. | Finish transport, preserve any saved route, retire shared metadata, join `forward_done` and release the forward. |
| Backward | Local clear completes. Returns `dX`, `dW1`, `dW2` and `dScores`. | Finish reverse transport, enter `iteration_done` and retire the selected route. |

The next forward, backward or `close()` joins the previous pass **before** staging inputs, validating a context or voting on the call. A backward consumes its context immediately. Its storage remains reserved until the join. For finite sessions, automatic shutdown drains the final operation once all budgeted forwards and outstanding backwards have finished. The last saved forward can therefore still return early. Use the context manager or `close()` if you stop early.

A failure that cancels a polling combine fails the current call. A local capture failure waits for collective error reporting on that forward. A late error, including a peer's failed save, surfaces on the next call or close and shuts down the session. Errors identify the pass direction and the original zero-based forward ID, including when backwards run in reverse order. The final finite operation reports any failure during its own drain. Persistent sessions report late failures at the next call or at close, including context-manager exit.

Worker checks for return copies, RDMA returns, intra-node combine, inter-node combine or projections keep synchronous completion. This protects peer reads of compact rows and validation of caller outputs. In both examples, `--check` compares returned tensors in the application and still exercises early return. [Forward-only checks](#checking-deferred-completion-on-h800) · [Training checks](#check-saved-forward-overlap-on-h800)

### Training

With a rebuilt CUDA library, backward warmup runs both [score-gradient kernels](#fused-score-gradients) on one synthetic route before the first real route. Older libraries warm the PyTorch decoder on 1,024 scratch codes when forward-packed codes are available. Both paths use the existing compute stream synchronization.

```python
from meon import initialize_proxy, forward_pass, backward_pass

# w1 and w2 are the application's parameters for this rank's local experts.
with initialize_proxy(num_forward_calls=5) as ep:
    for step in range(ep.num_forward_calls):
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

### Caller-allocated outputs

By default `caller_allocated_outputs=False` and Meon allocates results. Set it to `True` at initialization to supply all destinations in the explicit API. The module functions and proxy methods accept the same keyword-only `out`. Each returned tensor is the exact Python object supplied. Forward-only sessions use the same forward signature and return `(output, None)`. Use the default mode for `ep.moe` and autograd, which have no `out` argument.

```python
import torch
from meon import initialize_proxy, forward_pass, backward_pass

with initialize_proxy(num_forward_calls=1, caller_allocated_outputs=True) as ep:
    t, d, h, e = ep.num_tokens, ep.token_dimension, ep.intermediate_size, ep.local_experts
    kw = dict(device=ep.device, dtype=ep.dtype)
    o = torch.empty(t, d, **kw)
    grads = (torch.empty(t, d, **kw),
             torch.empty(e, 2 * h, d, **kw).mT,
             torch.empty(e, h, d, **kw),
             torch.empty(t, ep.top_k, dtype=torch.float32, device=ep.device))
    output, ctx = forward_pass(ep, x, expert_ids, scores, w1, w2, out=o)
    grad_output = downstream_gradient(output)
    dx, dw1, dw2, dscores = backward_pass(grad_output, ctx, out=grads)
    assert output is o and all(a is b for a, b in zip((dx, dw1, dw2, dscores), grads))
```

Equivalently, call `ep.forward_pass(x, expert_ids, scores, w1, w2, out=o)` and `ep.backward_pass(grad_output, ctx, out=grads)`. The initializer keyword is a Python session option. Worker flags and the native ABI are unchanged.

Use ordinary writable strided tensors on `ep.device` with `requires_grad=False`, no lazy conjugation or negation and a **16-byte aligned start address**. Strides are in elements. Here E is the local expert count, T the local token count, D the model width, I the intermediate width and K the router's top-k. The table shows the two-node H800 profile with E=8, T=8192, D=7168, I=2048 and K=8.

| Destination | Shape | Required strides | Dtype | H800 MiB |
| --- | --- | --- | --- | ---: |
| O | [T, D] | (D, 1) | Model | 112 |
| dX | [T, D] | (D, 1) | Model | 112 |
| dW1 | [E, D, 2I] | (2I×D, 1, D) | Model | 448 |
| dW2 | [E, I, D] | (I×D, D, 1) | Model | 224 |
| dScores | [T, K] | (K, 1) | FP32 | 0.25 |

Use the transposed allocation shown above for dW1 even when the forward received a contiguous W1. A destination must have a disjoint byte range from the call's inputs, the parameters of all outstanding contexts and every other destination. Aligned, disjoint slices of one allocation are allowed. Validation conservatively includes holes between the first and last elements of a strided input. Keep a forward's weights unchanged until its backward returns.

Meon checks for missing destinations, partial gradient tuples, unexpected `out` arguments, invalid layouts and overlapping buffers. With per-call agreement, a rejected call leaves the forward budget, operation number and live context available for a retry. With the [H800 training defaults](#selecting-launch-profiles), a failed call ends the session. These checks also run with `check_router_inputs=False`.

#### Stream and lifetime contract

Make inputs and destinations ready on the caller's current CUDA stream. If another stream still reads a buffer, order the caller stream after that reader with an event or `wait_stream` before passing the buffer again. Do not resize, free or mutate a destination during its call. The final combine writes O or dX and dScores directly. The two weight GEMMs write dW1 and dW2 directly. All writes finish before return, including with [deferred completion](#deferring-forward-and-backward-completion). The caller can read, release or reuse each buffer as soon as its own consumers permit. A saved forward has its own packed X and H and does not need the original X or O for backward.

In this mode, setup uses temporary dW1 and dW2 for backward warmup. It avoids preallocating a first dX and dScores, preserves score reduction and decoder warmup, and releases the temporary weight bindings and the combine output prototype before returning. This removes the persistent first-gradient set (784.25 MiB) and default dense combine output (112 MiB) at the BF16 profile above. PyTorch can keep freed blocks reserved. These are storage sizes, and the actual allocator peak also depends on setup, workspaces, routing and application allocations.

### Tensors on each rank

Here `T` is the configured local token count, `D` the model width, `I` the intermediate width, `E = ep.local_experts` and `K = ep.top_k`. Global expert `e` belongs to rank `e // E`, at local index `e % E`.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `x`, `output`, `grad_output`, `dx` | `[T, D]` | Model dtype on the local CUDA device, BF16 by default. Output and input gradients use the caller's original token order. |
| `expert_ids` | `[T, K]` | Int32 or int64. Each row contains K distinct global IDs in `[0, ep.num_experts)`. |
| `scores`, `dscores` | `[T, K]` | FP32. Supply finite, nonnegative scores. Meon uses each supplied value as is and returns its derivative in the original token and slot order, including for a zero score. |
| `w1`, `dw1` | `[E, D, 2*I]` | Up projection, with all gate columns followed by all up columns. A transposed contiguous `[E, 2*I, D]` allocation supplies the native weight layout directly. |
| `w2`, `dw2` | `[E, I, D]` | Down projection. Contiguous storage supplies the native weight layout directly. Both parameter gradients use the model dtype and include routes from all source ranks. |
| `ctx.saved_h` | `[local assignments, 2*I]` | Optional owned copy before backward. Rows follow the local packed expert order. Columns interleave gate and up values. |

The worker parser enables router value checks. The bundled H800 profile disables them. If your router guarantees **K distinct IDs in `[0, ep.num_experts)` per token and finite, nonnegative scores**, you can pass `initialize_proxy(check_router_inputs=False)` or add `--no-check-router-inputs` to the example command or `config/h800_training.args`. Use `--check-router-inputs` to restore checks. This applies to training, forward-only sessions and autograd. Invalid values can reach GPU routing unchecked and produce incorrect results or execution failures.

Disabling these checks skips the validation sort, comparisons, reductions and two `.item()` calls. Meon still checks tensor shape, layout, dtype and device and stages tokens, expert IDs and scores in original slot order. Native `--benchmark-metadata-validation` and the examples' `--check` remain independent. [H800 comparison](#compare-router-input-checks-on-h800)

With per-call agreement, GPU input staging automatically overlaps native or Gloo call agreement when work is available. Each forward records a CUDA event after its copies on the caller stream. Meon waits for the event after the vote and before submitting metadata or starting transport. Rejected calls and peer close drain pending copies first. A CUDA error during the post-vote wait aborts the session. This behavior is independent of `--defer-iteration-completion`.

`ep.forward_pass(x, expert_ids, scores, w1, w2, save_for_backward=True)` returns `(output, ctx)` after combine and activation capture. The module-level `forward_pass(ep, ...)` accepts the same flag. Each saved forward owns its live packed input rows, preactivations and route, and retains the weight buffers used by its projections. Keep each layer's parameters unchanged until its backward finishes. `ep.backward_pass(grad_output, ctx)` consumes that context once and returns `(dx, dw1, dw2, dscores)`. The session can hold multiple contexts at once. On every rank, select the context from the same forward call. Explicit and autograd calls use the same transport and compute paths.

The H800 profile enables `--overlap-save-for-backward`. The compute stream gathers X and saves metadata after down GEMM while the intra-node combine and returns can continue. Final combine waits for both the save and the local reduction. The saved context and output are ready at the local clear event. [Deferring completion](#deferring-forward-and-backward-completion) allows the call to return there while the coordinator finishes transport and retirement.

The overlapped X gather uses a fixed grid of eight-warp CTAs. By default `--save-gather-ctas` follows `--down-sm-count` (124 with eight local combine CTAs on a 132-SM H800). The automatic count is capped at the visible SM count minus the forward combine grid. With 12 forward combine CTAs on that H800 the cap is 120. An explicit positive value must fit the same limit. CUDA decides which SMs execute the blocks. Set `--save-gather-ctas=0` or `initialize_proxy(save_gather_ctas=0)` to compare with PyTorch. Both paths warm up before the first route.

Use `--no-overlap-save-for-backward` or `initialize_proxy(overlap_save_for_backward=False)` to restore capture after the clear. Early capture requires per-group inter-node combine, end-of-iteration reset, at least one reserved saved-forward slot, native return maps, packed score codes and worker result checks off. The example's `--check` compares returned tensors and can exercise the overlap. Worker checks and older libraries keep their existing capture order. [Two-node checks and profiling](#check-saved-forward-overlap-on-h800)

Pass `save_for_backward=False` on all ranks to receive `(output, None)`. This call skips the packed-X gather, the H store and the context snapshot. It can run while previous layers have outstanding contexts. Outputs, copied activations and returned gradients belong to the caller and survive later calls and teardown. Submit tensors ready on the caller's current CUDA stream. The API waits for the GPU work producing the returned tensors before returning.

`initialize_proxy(num_forward_calls=N)` budgets **N forward calls per rank**, one per MoE layer invocation. All ranks must use the same budget. The keyword overrides `--num_forward_calls=N` in the launch profiles. Read the effective value from `ep.num_forward_calls`. Existing Python callers can use `num_iterations` and `ep.num_iterations`, and existing profiles can use `--num_iterations=N`. The three-layer examples take `--num_iterations` as their outer step count. Versions 2 and 3 set `num_forward_calls=3 * options.num_iterations`. Version 4 uses [persistent sessions](#persistent-sessions).

A finite session closes automatically after the final forward and consumption of all its outstanding contexts. A collective early close retires any remaining contexts. The application retains ownership of an existing default process group, such as NCCL. With no existing group, meon creates and owns a Gloo default group.

The buffer settings are ordinary worker options, like `--grouped-gemm-max-swizzle-size`. Both `initialize_proxy()` and `examples/run_meon2.py` inherit the following lines from the H800 training profile. [H800 profile](../config/h800_training.args)

```text
--reserve-saved-forward-slots=3
--saved-for-backward-slot-capacity-factor=1.5
--up-gemm-workspace-capacity-factor=1.5
```

Set these options one per line in `config/two_node_torchrun.args` or `config/h800_training.args`. The H800 file takes precedence over the base file. Flags passed after `examples/run_meon2.py` override the profiles. Python callers can pass the same flags as the worker argument list, or use a mapping or keyword overrides with underscore names. For example, `initialize_proxy(["--reserve-saved-forward-slots=0"])` and `initialize_proxy(reserve_saved_forward_slots=0)` both select per-forward allocations. [Configuration resolver](../python/meon/config.py)

`--reserve-saved-forward-slots` sets how many **simultaneously outstanding saved forwards** have a slot ready at startup. If omitted from all configuration, the worker falls back to zero slots. `--saved-for-backward-slot-capacity-factor` sets each slot's initial capacity to `ceil(factor * top_k * T)` rows of packed X with width `D` and interleaved SwiGLU H with width `2*I`. The older flags `--num-moe-layers` and `--saved-row-capacity-factor` remain aliases.

`--up-gemm-workspace-capacity-factor` sizes the **shared** up-GEMM output A and the temporary H used for warmup. Training releases the temporary H before reserving saved slots. The worker rounds the scaled balanced load up to equal per-source prefixes and caps each prefix at its registered index capacity. Backward warmup also uses this workspace's row count for its shared activation-gradient scratch. Both capacity factors default to 1.5 and accept finite positive values. At 8,192 tokens per GPU and top-8 routing, 1.5 gives 98,304 rows per saved slot and 98,304 shared workspace rows. Overriding only `--up-gemm-workspace-capacity-factor=1.25` gives 81,920 shared rows. The startup log's `output_capacity_rows` reports the shared workspace. [Up-GEMM reservation and growth](architecture.md#up-scatter-and-down)

The worker reserves the saved forward's destination before launching the up GEMM. Both prepared and eager QuACK launches write H directly into that slot, or into a per-call tensor with `--reserve-saved-forward-slots=0`. Capture retains the live H prefix and gathers X in the same packed row order. At a balanced 65,536 assignments with 4,096 BF16 preactivation columns, this removes a 512 MiB device copy per GPU per forward. Reading `ctx.saved_h` explicitly still returns a separate caller-owned copy.

The slot also holds the packed scores, source/slot codes and scatter addresses. Its local dispatch list holds up to `T` tokens. The down-GEMM table and prefixes use the expert-block, column-group and wave counts. Return counts use one entry per source and optional inverse maps use the per-source token capacity. Enabling `--check-projections` also reserves the independent reference's source lists, up table and expert IDs. Registered transport buffers and backward workspaces stay shared. Each context retains its bound weights and native route snapshot.

On the H800 profile, each saved forward also keeps both combine maps and their domain lengths. At 8,192 tokens per GPU this costs 1,114,256 bytes of GPU memory per slot (about 3.19 MiB for three slots). Backward restores both maps in one device copy during gradient dispatch. The optimization is automatic when the worker reports `Native return maps reserved`. It also applies to per-forward allocations with `--reserve-saved-forward-slots=0`. Older backends without packed maps retain the CPU rebuild path.

Backward releases the slot after its readers finish. An oversized route grows one free slot, and an additional outstanding context gets another slot when all are busy. The proxy retains both kinds of allocation until close. An empty local route holds a context with zero live H/X rows and keeps the maps needed for incoming results. A forward-only call uses zero slots.

The explicit API accepts a worker argument list, a mapping, a node JSON path and keyword overrides. For example, `initialize_proxy(num_tokens=1024, token_dimension=512, grouped_gemm_output_dimension=256)` runs a smaller layer. Command-line flags, paths and environment variables follow the worker's parsing rules. Arguments apply over the shared launch profile and the H800 overrides. Native options follow the worker's JSON and command-line precedence. Both modes require the weighted, pooled Hopper forward pipeline with inter-node combine. [Worker flags](features.md) · [Native options](native-configuration.md)

### Metadata reuse at call agreement

Rebuild `rdma_cpu_proxy_shared` and update the Python package on each host. With `--no-fixed-order`, rank 0 prints `meon metadata_reuse=call_agreement` when all ranks support this optimization. It applies from forward 0 in training and forward-only sessions, with or without deferred completion.

Before voting, each rank joins pending completion and checks that its previous route has retired. Successful native or Gloo call agreement lets each rank submit that forward without a second TCP handshake or an eight-rank graph launch barrier. The local metadata stream synchronization and the wait for completed IPC writes before RDMA remain. A rejected forward launches no graph and can be retried. [Ordering and buffer lifetimes](architecture.md#processes-storage-and-setup)

If a worker or library lacks support, the session keeps the separate reuse check and local launch barrier. To force a separate Gloo reuse barrier and the local launch barrier, pass `--no-fixed-order --no-benchmark-peer-reuse` or `initialize_proxy(fixed_order=False, benchmark_peer_reuse=False)`. Selecting `MEON_TRAINING_CONTROL=gloo` only changes how ranks agree on the call.

### Submitting metadata before weight binding

With the default input copy, prepared sessions that reuse metadata at admission submit the exchange as soon as the input event completes and admission succeeds. This applies to training and forward-only sessions, including fixed order. Rank 0 prints `meon forward_metadata_submit=after_admission`. Update the Python package on both hosts. This change requires no extra flag or native rebuild.

The exchange can run while the worker binds W1 and W2 and sets the training save flag. Route installation still waits for this setup. Sessions with a separate reuse barrier, an unprepared route or `--overlap-forward-input-copy` keep submission in the worker after setup. [Ordering and failure handling](architecture.md#processes-storage-and-setup)

For a two-node H800 comparison, use the [launcher below](#compare-on-two-h800-nodes) on each host. Keep the same settings on both revisions. To measure the ordinary forward vote, replace `--fixed-order` with `--no-fixed-order` on the current build and omit `--fixed-order` on older builds.

```bash
args=(examples/run_meon4.py --forward-sleep-ms=2.0 --fixed-order --epoch-receivers --backward-down-act-pingpong)
"${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
nsys profile --trace=cuda,nvtx --sample=none -o "meon4-submit-node${NODE_RANK}" \
    "${launch[@]}" "${args[@]}" --trace-up-launch
"${launch[@]}" "${args[@]}" --num_iterations=220 --report-timings
```

In each steady-state forward, `meon/forward/submit_metadata` should follow `meon/forward/wait_input_staging` and precede `meon/forward/compute_setup`. These are CPU ranges. The host timer `exchange_metadata_elapsed_ns` includes concurrent setup until the worker observes metadata readiness.

On the GPU, measure from the end of the score DtoD copy after `unrolled_elementwise_kernel` to the start of the metadata graph and to `exchange_two_kernel`. Also compare the first outgoing NVLink copy and up-GEMM start relative to forward entry, and the slowest rank's unprofiled `end_to_end_ms` per step.

### Overlapping the forward input copy

Pass `--overlap-forward-input-copy` to `examples/run_meon4.py` or `examples/run_forward4.py` on every rank, or use `initialize_proxy(overlap_forward_input_copy=True)`. Rank 0 prints `meon overlap_forward_input_copy=True` at startup. Omit the flag or use `--no-overlap-forward-input-copy` to keep the default copy during admission. The setting works with ordinary call agreement and fixed order. It leaves backward dispatch unchanged.

Update the Python package on both hosts, including [the exchange wrapper](../benchmarks/router_metadata_exchange2/native.py). This change requires no native rebuild. The enabled path uses [PyTorch external CUDA events](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.Event.html).

Expert IDs and scores still complete before metadata submission. The worker issues the X copy on the caller stream just before submitting metadata on the exchange stream. The local gather waits for the copy and reads the registered buffer. Route installation also waits for the copy because it can start payload RDMA before the gather finishes. The NVLink handoff and up-GEMM keep their existing dependencies. [Buffer lifetimes](architecture.md#processes-storage-and-setup)

For a paired H800 check, use the [two-node launcher](#compare-on-two-h800-nodes) on both hosts. Keep the same admission settings in both runs. Add `--no-fixed-order` to `args` to test the ordinary forward vote.

```bash
args=(examples/run_meon4.py --forward-sleep-ms=2.0)
for mode in --no-overlap-forward-input-copy --overlap-forward-input-copy; do
    "${launch[@]}" "${args[@]}" "$mode" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none -o "meon4${mode}-node${NODE_RANK}" \
        "${launch[@]}" "${args[@]}" "$mode" --trace-up-launch
    "${launch[@]}" "${args[@]}" "$mode" --num_iterations=220 --report-timings
done
```

With overlap enabled, `meon/forward/copy_registered_input` marks the host enqueue and `meon/forward/wait_registered_input` measures any remaining host wait before installation. Use GPU timestamps to check whether the device copy overlaps metadata. For each steady-state forward, measure from `meon/forward_pass` entry to the first outgoing NVLink payload copy and to the up-GEMM kernel start and end. Compare the largest unprofiled `end_to_end_ms` across all 16 ranks, divided by 220. Actual overlap depends on scheduling and memory bandwidth.

### Ping-pong for the down-projection activation gradient

The H800 training profile enables `--backward-down-act-pingpong`. Select cooperative scheduling with `--no-backward-down-act-pingpong` or `initialize_proxy(backward_down_act_pingpong=False)` on every rank. This switch affects only the pooled `dO @ W2[e].T` GEMM with fused SwiGLU backward. The forward GEMMs and dX retain their own settings.

The H800 profile keeps the forward up tile at 128 × 256. Rank 0 reports `tile=(128,128) pingpong=True` for the activation gradient with the flag enabled. QuACK's SM90 ping-pong limit at M=128 is N=208. Meon keeps a compatible up tile or halves N for backward when needed, preserving the saved M intervals and descriptor capacity. For M=64, 128 and 192, the respective N limits are 256, 208 and 128. The selected N must be a multiple of 16. Incompatible choices fail during setup.

Update Python and [rebuild the native library](#install-on-both-hosts) on both hosts so the proxy publishes the matching number of N groups. After setting the usual two-node environment, run each command on both hosts with the same options.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
launch=(torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK"
        --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}" examples/run_meon4.py)
for mode in --no-backward-down-act-pingpong --backward-down-act-pingpong; do
    "${launch[@]}" "$mode" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
    "${launch[@]}" "$mode" --report-timings --num_iterations=5
done
```

The default comparison changes both scheduling and the activation-gradient tile width. To isolate scheduling, add `--grouped-gemm-n-tile=128` to **both** runs. This keeps the up GEMM and activation gradient at 128 × 128 throughout the comparison. Compare steady-state `GemmMod_dgated_epi` durations separately from whole-step times.

### Backward start at call agreement

Rebuild `rdma_cpu_proxy_shared` and update the Python package on both hosts. With `--no-epoch-receivers`, rank 0 prints `meon backward_start=call_agreement` when all ranks support the combined vote. It works with native or Gloo control, with or without deferred completion. Older workers and libraries, configurations without native local publication or packed return maps, and the standalone synthetic backward benchmark retain their separate `backward_start`.

The native runtime saves the backward descriptors and per-source readiness limits when releasing each saved forward. After joining pending completion and validating a backward call, each rank queues the gradient copy and local x3 gather on the caller stream. The coordinator reuses the Hopper activation-gradient plan with fresh operands while the caller restores the descriptors and prepares NVLink and RDMA transfers. The caller checks both preparations before voting. Each sender waits for a successful vote and its own staging event before dispatch. A validation error, binding failure or mismatched call leaves the context available for retry. Peer close drains staging before teardown. The NVLink batch barriers and final `iteration_done` still apply. [Ordering and recovery](architecture.md#backward-dispatch-and-down-projection-activation-gradient)

### Epoch receivers

The H800 profile enables `--epoch-receivers` in both modes. Use `--no-epoch-receivers` or `epoch_receivers=False` to restore the forward payload start handshake and, in training, the backward vote. Use the H800 profile with first-iteration reservation, native local publication, prepared local staging, NVLink batch synchronization and `complete_round` notification scheduling. Delayed backward also needs packed return maps and prepared receivers. Setup rejects an incompatible library or a mixed mode before the first route.

Use this mode only when every rank will execute the same valid calls, choose the same saved context IDs and close together. Tokens, weights and routing can vary. The v4 examples check their schedules at startup. A local backward failure is terminal and may require stopping the job. Use `--no-epoch-receivers --no-fixed-order` for collective rejection and retry.

| Synchronization | With epoch receivers |
| --- | --- |
| Forward payload `iteration_start` | Skipped, including the separate early RDMA and subsequent local start waits |
| Forward metadata vote | Retained unless using `--fixed-order` |
| Backward `call_agreement` / `backward_start` | Skipped after local staging and receiver preparation |
| Backward local NVLink forwarding | Released at receiver acceptance, before saved operand replay and payload submission. The first batch waits for all local receivers. |
| Backward dispatch completion | Waits for local sends and all source phases at the receiver. Skips the additional wait for peer CPU coordinators |
| `forward_done`, `iteration_done`, NVLink batch synchronization and close | Retained |
| External barriers in `run_meon4.py` | Unchanged |

The runtime records the next receive counts before signaling completion. A write can arrive while another rank is installing its route. [Receiver state and buffer lifetime](architecture.md#preparing-the-next-receive-epoch)

#### Compare on two H800 nodes

Update Python and rebuild the shared library from the same checkout on each host. In each shell set `NODE_RANK` to 0 or 1 and use the same rendezvous settings as the training example. Run each pair of jobs together, keeping the original sleep and barriers fixed.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
launch=(torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK"
        --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}")
"${launch[@]}" examples/run_meon4.py --no-fixed-order --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
"${launch[@]}" examples/run_meon4.py --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
"${launch[@]}" examples/run_forward4.py --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
for mode in baseline epochs; do
    args=(--no-epoch-receivers)
    if [[ "$mode" == epochs ]]; then args=(--epoch-receivers); fi
    nsys profile --trace=cuda,nvtx --sample=none -o "meon4-${mode}-node${NODE_RANK}" \
        "${launch[@]}" examples/run_meon4.py --num_iterations=5 --forward-sleep-ms=2.0 --trace-up-launch "${args[@]}"
    nsys profile --trace=cuda,nvtx --sample=none -o "forward4-${mode}-node${NODE_RANK}" \
        "${launch[@]}" examples/run_forward4.py --num_iterations=5 --forward-sleep-ms=2.0 --trace-up-launch "${args[@]}"
done
```

In the epochs run, expect `meon forward_start=epoch_receivers` and, for training, `meon backward_start=epoch_receivers`. In the training trace verify each backward contains staging, receiver preparation, binding, the local staging wait, submission and launch, with no `meon/control/call_agreement` inside the backward. Compare steady `meon/forward_pass` and `meon/backward_pass` durations separately from the external barriers. Measure gather end to first GEMM and first outgoing NVLink copy, and check `join_pending` for work carried over from the previous pass. A kernel can start polling before any rows arrive.

To check [early backward forwarding](development.md#checking-early-backward-nvlink-forwarding), rebuild the native library on both hosts and keep `--epoch-receivers`. With `--trace-up-launch`, look for `meon/backward/local_forwarding_requested` between the end of `meon/backward/wait_input_staging` and the start of `meon/backward/submit_payload`. The mark carries the transport epoch. Measure the actual first outgoing NVLink copy in CUDA activity. Its start also depends on the other local senders.

To measure the training forward vote separately, keep epoch receivers and the backward kernel fixed. Use the same `launch` array on both hosts.

```bash
for mode in voted fixed; do
    args=(--forward-sleep-ms=2.0 --trace-up-launch)
    if [[ "$mode" == voted ]]; then args+=(--no-fixed-order); fi
    nsys profile --trace=cuda,nvtx --sample=none -o "meon4-training-${mode}-node${NODE_RANK}" \
        "${launch[@]}" examples/run_meon4.py "${args[@]}"
done
```

Expect three forward `meon/control/call_agreement` ranges per step in the voted run and zero in the fixed run. Both runs retain `meon/control/forward_done` for each layer. In the fixed run, `meon/forward/retire_routing` precedes it, possibly on the deferred coordinator. The close vote can appear after the loop. Compare whole-step time and `join_pending` as well as forward latency.

To isolate the change to backward completion, compare the previous and rebuilt libraries with `--epoch-receivers` enabled in both runs. For each rank measure the time from the end of the activation-gradient GEMM to the start of `meon/backward/score_grad`. This offset can be negative when the CPU submits work early. Use the correlated GPU kernel timestamps to measure the actual gap. Compare the slowest rank and full backward duration too. A late coordinator still has to finish its own work and can delay the first return group.

## Run the example on both nodes

Set `NODE_RANK=0` on node 0 and `NODE_RANK=1` on node 1. Set `MASTER_ADDR` to node 0's rendezvous address on both hosts and `PEER_HOST` to the other host's reachable proxy address on each. In both shells, run

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29500}" \
  examples/run_meon.py --check --num_forward_calls=3 --num_tokens=1024 \
  --token_dimension=512 --grouped-gemm-output-dimension=256
```

The example compares `O`, `dX`, both local weight gradients and `dScores` with an independent dense PyTorch autograd computation. The three-step check includes zero scores, a route that leaves half the expert ranks empty, in-place parameter updates and replacement parameter storage. Use `examples/run_meon.py` without the trailing flags to run the original five-step dimensions. [Runnable example](../examples/run_meon.py)

The current implementation copies tokens and route data into fixed registered or graph-captured buffers. Use `--no-fixed-order --no-epoch-receivers` to check collective agreement before every forward and backward.

Set `initialize_proxy(backward_dx_use_forward_w1=True)` or pass `--backward-dx-use-forward-w1` to read the selected context's W1 in the fused Hopper dX GEMM. An aligned, contiguous `[E, 2*I, D]` allocation exposed as `.mT` shares the caller's storage throughout. For another stride layout or a misaligned base, dX shares the aligned copy forward already made. In the default mode, each backward repacks that context's W1 into shared scratch. Both modes return dW1 in public gate-half/up-half order. [H800 numerical and profile commands](development.md#forward-w1-for-dx-on-h800)

During forward dispatch, the training metadata exchange supplies one original top-k slot byte per expert-list entry. For a saved forward, each GPU's `rdma-scatter` thread packs a uint16 source-and-slot code alongside the forward scatter address and FP32 weight for each live GEMM row. The scatter upload and completion event cover all three arrays. With the exchange fallback, the worker resolves slots from the original expert lists while saving the forward. Rebuild the native proxy and its sibling metadata exchange on both nodes before running the training API.

The down-projection activation-gradient GEMM computes `dO @ W2[e].T`. Its epilogue uses that accumulator and the unweighted SwiGLU activation recomputed from saved `H` to write one FP32 dot-product partial per packed row and N tile. At intermediate width 2,048, the H800 profile's 128-column backward tile gives 16 partials per row. A 256-column tile gives eight. Immediately after the activation gradient, `meon/backward/score_grad` decodes the source and slot on the GPU, obtains the compact token row from the forward scatter address and stores the FP32 sum of the partials. The first dX column group carries the live score rows on both NVLink and reverse RDMA. The two dX combine kernels sum the scores into the caller’s original token and slot order. A zero route weight still receives its score derivative. Recomputing from model-dtype `H` can give slightly different rounding from using the stored forward activation.

### Fused score gradients

Update Python and rebuild `rdma_cpu_proxy_shared` on each host. The training API automatically uses the optional `rdma_proxy_launch_score_gradients` entry point with packed codes. It works with either backward start protocol. Earlier ABI-v1 libraries and routes without codes keep the PyTorch implementation.

In Nsight Systems, correlate CUDA launches under `meon/backward/score_grad` with the compute stream between the activation-gradient GEMM and `down_weight_grad` (dW2). Expect two launches for a nonempty rank.

1. `clear_score_rows_kernel` zeros the FP32 score rows for every source, preserving the dX region between them. An empty expert rank only runs this kernel.
2. `scatter_score_gradients_kernel` decodes each 16-bit source and slot code, finds the compact row from the tile-zero address, reduces its FP32 partials and writes the original slot. Top-4 and top-8 use three slot bits. Top-16 uses four. The eight-partial path adds adjacent pairs. Other tile counts can differ slightly from PyTorch due to summation order.

Both kernels run on the activation stream. The existing ordering before the first dX return group protects the score writes. No intermediate index tensors or extra stream synchronization are needed. [Numerical checks and profiling](development.md#checking-fused-score-gradients)

## Check and profile forward-only execution on H800

Install the updated meon checkout and the matching QuACK checkout on both H800 hosts using the build commands above. Run the following in Bash from the meon root. These addresses come from the shipped Hopper configuration. Substitute your fabric's addresses if they differ. [Installation](#install-on-both-hosts)

```bash
# Node 0
export NODE_RANK=0 MASTER_ADDR=28.59.80.49 PEER_HOST=29.162.224.226
```

```bash
# Node 1
export NODE_RANK=1 MASTER_ADDR=28.59.80.49 PEER_HOST=28.59.80.49
```

Run this block concurrently in both shells. The baseline enables backward at initialization and passes `save_for_backward=False` on every call. Both jobs use Gloo call agreement, the same seeded application weights and batches, and the H800 profile with three configured slots. Step two sends every assignment to even expert ranks. Odd expert ranks still receive their token-order outputs. Step three restores mixed routing and replaces the parameter storage. Each rank compares every output with a dense PyTorch sum over the original expert IDs and scores. [Driver](../examples/run_forward.py)

```bash
export QUACK_ROOT="$(cd ../quack_for_communication_overlap && pwd)"
export RDMA_PROXY_BUILD_DIR="$PWD/build-hopper" MEON_TRAINING_CONTROL=gloo
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" examples/run_forward.py
        --no-fixed-order --no-epoch-receivers)
for mode in forward-only backward-enabled; do
    "${launch[@]}" --mode="$mode" --check --num_forward_calls=3 --num_tokens=1024 \
        --top_k=8 --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
done
```

Run the full-size pair in the same two shells. Each capture starts before proxy initialization and covers five unsaved forwards in fresh processes with a fresh QuACK kernel cache per mode. The driver resets PyTorch peak statistics before setup and reports **setup** and **whole-run** peak allocated and reserved bytes for each rank. Nsight also traces CUDA allocations made outside PyTorch. At this shape the three BF16 saved X/H reservations alone account for 6.1875 GiB per GPU in the backward-enabled baseline.

```bash
set -o pipefail
cache_root=$(mktemp -d)
for mode in forward-only backward-enabled; do
    stem="meon-${mode}-node${NODE_RANK}"
    QUACK_CACHE_DIR="$cache_root/$mode" nsys profile --trace=cuda,nvtx --sample=none --cuda-memory-usage=true -o "$stem" \
        "${launch[@]}" --mode="$mode" --report-peak-memory --num_forward_calls=5 --num_tokens=8192 \
        --top_k=8 --token_dimension=7168 --grouped-gemm-output-dimension=2048 \
        2>&1 | tee "$stem.log" || exit 1
done
for mode in forward-only backward-enabled; do
    nsys stats --report nvtx_sum "meon-${mode}-node${NODE_RANK}.nsys-rep" || exit 1
done
grep -hE 'setup_peak_allocated_bytes=| peak_allocated_bytes=' meon-{forward-only,backward-enabled}-node"${NODE_RANK}".log
```

Compare the same rank across modes and report the largest per-rank peak across both nodes. Use the `meon/initialize_proxy` NVTX range and `setup_ms` for startup. The backward-enabled capture should contain `meon/setup/backward_warmup` and `meon/setup/score_grad_warmup` (`meon/setup/score_decode_warmup` on the older packed-code path). These ranges should have zero occurrences in the forward-only capture. Use `meon/forward_pass` to locate the identical unsaved workload in each trace. The final forward includes collective teardown.

With the four logs in one directory, this command compares the maximum across all 16 ranks for each metric. A positive delta is the reduction from enabling forward-only execution.

```bash
python - <<'PY'
from pathlib import Path

def maxima(mode):
    metrics = {k: {} for k in ("setup_ms", "setup_peak_allocated_bytes", "setup_peak_reserved_bytes",
                                "peak_allocated_bytes", "peak_reserved_bytes")}
    for node in (0, 1):
        for line in Path(f"meon-{mode}-node{node}.log").read_text().splitlines():
            if line.startswith("rank=") and f" mode={mode} " in line:
                fields = dict(item.split("=", 1) for item in line.split())
                for key in metrics.keys() & fields.keys():
                    metrics[key][int(fields["rank"])] = float(fields[key])
    for key, values in metrics.items():
        if values.keys() != set(range(16)):
            raise ValueError(f"{mode} {key} missing ranks {sorted(set(range(16)) - values.keys())}")
    return {key: max(values.values()) for key, values in metrics.items()}

forward, baseline = maxima("forward-only"), maxima("backward-enabled")
print("metric                      unit    forward-only    backward-enabled    delta")
for key in forward:
    unit, scale = ("ms", 1) if key == "setup_ms" else ("GiB", 2**30)
    fwd, base = forward[key] / scale, baseline[key] / scale
    print(f"{key:27} {unit:3} {fwd:15.3f} {base:19.3f} {base - fwd:8.3f}")
PY
```

## Three-layer forward-only execution on H800

`examples/run_forward2.py` runs three consecutive MoE layers through one proxy initialized with `enable_backward=False`. Each step starts with a fresh token batch. Layer 2 takes layer 1's output, and layer 3 takes layer 2's output. Each layer keeps its own W1/W2 across steps and generates its own top-8 routes. The example's `--num_iterations` counts complete steps, so `--num_iterations=3` budgets nine forward calls per rank. [Forward-only example](../examples/run_forward2.py)

Use the two-node environment from the preceding section and the updated Python code on both hosts. Rebuild the native library on each host and run the following in both shells. The explicit `auto` setting overrides the single-layer comparison's Gloo setting. With `--check`, a dense PyTorch reference starts from the same tokens, feeds its own output into each subsequent reference layer, and checks all nine outputs. [Host settings](#check-and-profile-forward-only-execution-on-h800)

```bash
export MEON_TRAINING_CONTROL=auto
cmake --build "${RDMA_PROXY_BUILD_DIR:-$PWD/build-hopper}" --target rdma_cpu_proxy_shared -j4
forward2=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
          --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" examples/run_forward2.py)
"${forward2[@]}" --check --num_iterations=3 --num_tokens=1024 \
    --top_k=8 --token_dimension=1024 --grouped-gemm-output-dimension=2048
```

To compare the observed `meon/control/call_agreement` time, run both captures in those same shells. Confirm that rank 0 prints `native_tcp_shm` for `auto` and `gloo` for `gloo`. Each rank submits 15 forwards. Each `meon/forward/step` contains three layer ranges. The call-agreement duration on each rank includes time waiting for other ranks to finish staging inputs.

```bash
for control in auto gloo; do
    stem="meon-forward2-control-${control}-node${NODE_RANK}"
    MEON_TRAINING_CONTROL="$control" nsys profile --trace=cuda,nvtx --sample=none -o "$stem" \
        "${forward2[@]}" --no-fixed-order --no-epoch-receivers --trace-up-launch --report-peak-memory --num_iterations=5 --num_tokens=8192 \
        --top_k=8 --token_dimension=7168 --grouped-gemm-output-dimension=2048 || exit 1
    nsys stats --report nvtx_sum "$stem.nsys-rep" || exit 1
done
```

### Streaming inter-node combine on Hopper

Rebuild the shared library on both hosts. Add `--inter-node-combine-per-group` to the example arguments on both nodes to overlap the final combine with incoming reverse RDMA. Use `NODE_RANK=0` and `NODE_RANK=1` on the respective hosts with their usual fabric settings.

```bash
export RDMA_PROXY_BUILD_DIR="${RDMA_PROXY_BUILD_DIR:-$PWD/build-hopper}"
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
torchrun --nnodes=2 --nproc_per_node=8 --node_rank="${NODE_RANK:?}" \
    --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}" \
    examples/run_forward2.py --mode=forward-only --inter-node-combine-per-group
```

The H800 profile has 14 groups of 512 columns. A single final kernel waits for local combine to finish, then reduces each group once every receive QP has delivered it and its data is visible to the GPU. The worker joins outstanding sends before retiring the layer. Omitting the flag selects the original whole-return wait. Library callers can set `inter_node_combine_per_group=True` in `initialize_proxy`.

For a numerical comparison, add `--check --num_iterations=3 --num_tokens=1024 --token_dimension=1024` to the torchrun command on both nodes and run with the flag enabled and disabled. Each layer checks two groups against the dense reference. To measure the full workload, compare steady-state layer times across all 16 ranks. With streaming enabled the final kernel can start before the last receive marker, and its duration includes time waiting for late groups. The return-tail report's `last_cq_to_combine_us` and `resumed_to_launch_api_us` can therefore be negative.

Local verification used arm64 macOS 15.6.1, a Debug mock build, Python 3.9.12 and CPU PyTorch 1.13.1. The suites passed 49 native and 254 Python tests, with 8 and 18 skipped respectively. The mock tests exercised delayed receive QPs, outstanding sends, repeated return epochs, empty routes and cancellation. The CUDA numerical and two-node overlap checks require the Hopper hosts.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_rdma_returns$' --repeat until-fail:10 --output-on-failure
env QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap \
    OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /Users/zhuhao/opt/anaconda3/bin/python3 \
    -B -m unittest discover -s tests/python -q
```

#### Checking end-of-iteration clearing

Run the following in Bash on both Hopper nodes with their fabric settings. The examples' `--check` compares application-owned outputs and gradients with the dense reference, so it exercises early clearing. The worker options `--check-return-token-results`, `--check-intra-node-combine` and `--check-projections` need the compact rows and select the late clear. The H800 profile disables these worker checks.

```bash
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
reset=(--inter-node-combine-per-group --down-output-reset=end-of-iteration)
for example in run_forward2 run_meon2; do
    "${launch[@]}" "examples/$example.py" "${reset[@]}" --check --num_iterations=3 \
        --num_tokens=1024 --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
    nsys profile --trace=cuda,nvtx --sample=none -o "reset-$example-node$NODE_RANK" \
        "${launch[@]}" "examples/$example.py" "${reset[@]}" --trace-return-tail --num_iterations=5 || exit 1
done
```

On a steady nonempty forward and backward, locate the compact zero fills on the reset stream. Their GPU execution starts after both the producer GEMM and final combine end. Compare the first fill with the last `meon/return_tail/send_cq` marker for the same rank and transport epoch to measure overlap with outstanding sends. With early capture enabled, the saved X gather finishes before final combine starts. The local reset-event wait completes before the API call returns. [Buffer ownership and completion](architecture.md#return-reduce-and-retire)

Host verification used an Apple M1 Max on macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock build. The worker tests held transport and completion barriers open across API returns, replayed nonempty and empty routes in reverse order and exercised cancellation, peer checks, late errors and automatic shutdown. The saved-map tests overwrote the shared tables between forwards, checked map contents and registered addresses on replay, and exercised cleanup after a failed restore. The native suite passed 49 tests with eight skips, and the Python suite passed 290 with 18 skips. The dX, score-slot and three-layer dense-reference checks also passed on two local Gloo ranks. The [two-node Hopper numerical check and Nsight measurement](#check-saved-forward-overlap-on-h800) remain outstanding.

```bash
py=/Users/zhuhao/opt/anaconda3/bin/python3
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -q test_benchmark_routing_worker \
    test_training_session test_delayed_backward test_backward_activation test_inter_node_combine test_async_return_maps
"$py" -B -m unittest discover -s tests/python -q

export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
gloo=(torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1)
"${gloo[@]}" --master_port=29967 --rdzv_conf=timeout=15 --module unittest -q \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
"${gloo[@]}" --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
"${gloo[@]}" --master_port=29969 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

#### Checking deferred completion on H800

Use the [installed two-node environment](#install-on-both-hosts) and the same fabric settings in both shells. Set `NODE_RANK` to 0 and 1 on the respective hosts. Run the two numerical checks first, then capture two separate unchecked profiles. The baseline omits the new option.

```bash
set -o pipefail
export MEON_TRAINING_CONTROL=auto
run=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
     --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}"
     examples/run_forward2.py --mode=forward-only --inter-node-combine-per-group
     --down-output-reset=end-of-iteration)
for mode in off on; do
    extra=()
    if [[ $mode == on ]]; then extra+=(--defer-iteration-completion); fi
    "${run[@]}" "${extra[@]}" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
done
for mode in off on; do
    extra=()
    if [[ $mode == on ]]; then extra+=(--defer-iteration-completion); fi
    stem="forward2-$mode-node$NODE_RANK"
    nsys profile --trace=cuda,nvtx --sample=none -o "$stem" \
        "${run[@]}" "${extra[@]}" --num_iterations=5 --num_tokens=8192 \
        --token_dimension=7168 --grouped-gemm-output-dimension=2048 \
        --report-timings --trace-return-tail 2>&1 | tee "$stem.log" || exit 1
done
```

`--report-timings` starts each rank's wall clock after parameter creation and a shared start barrier. Each `return_ms` interval covers a complete Python call, including any wait for its predecessor. `end_to_end_ms` includes token and router generation, all 15 calls, final drain and context exit. It excludes initialization. In the traces, compare `meon/forward/layer*` with the reset fills and the next call's `meon/control/call_agreement`.

Put both nodes' logs together and run the following comparison. It excludes the first three-layer step and the automatic shutdown call from steady return latency. It keeps every call in the slowest-rank elapsed time.

```bash
python - <<'PY'
from pathlib import Path
import re
from statistics import median

pattern = r"meon_forward_timing rank=(\d+) end_to_end_ms=([\d.]+) return_ms=([\d.,]+)"
for mode in ("off", "on"):
    ranks = {}
    for node in (0, 1):
        log = Path(f"forward2-{mode}-node{node}.log").read_text()
        for rank, elapsed, calls in re.findall(pattern, log):
            times = list(map(float, calls.split(",")))
            assert len(times) == 15 and int(rank) not in ranks
            ranks[int(rank)] = float(elapsed), times
    assert set(ranks) == set(range(16))
    latency = median(t for _, times in ranks.values() for t in times[3:-1])
    total = max(elapsed for elapsed, _ in ranks.values())
    print(f"{mode} median_return_ms={latency:.4f} slowest_end_to_end_ms={total:.4f}")
PY
```

#### Local checks for deferred completion

The host tests ran on an Apple M1 Max with 32 GB, arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug build had CUDA and verbs disabled. The native suite passed 49 tests with eight skips, and the Python suite passed 265 with 18 skips. Both two-rank Gloo checks passed. The selected tests passed all 140 runs across 20 repetitions.

The held-barrier regression used real API admission and CPU tensors with simulated transport and GPU events. It checked omitted, false and true settings, an empty route between two nonempty routes, staging and vote order, idle progress, cancellation, shutdown and error attribution. The two-node numerical and latency comparisons above still require Hopper and GPUDirect RDMA.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
"$py" -B -m unittest discover -s tests/python -q
PYTHONPATH=tests/python "$py" -B - <<'PY'
import unittest
from test_benchmark_routing_worker import BenchmarkRoutingWorkerTests
tests = [test for test in unittest.defaultTestLoader.getTestCaseNames(BenchmarkRoutingWorkerTests)
         if test.startswith(("test_deferred_", "test_forward_return_", "test_late_failure_", "test_worker_checks_"))]
suite = unittest.TestSuite(BenchmarkRoutingWorkerTests(test) for _ in range(20) for test in tests)
raise SystemExit(not unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful())
PY

export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29970 \
    --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29969 \
    --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

### Profile the forward return tail on H800

Use the updated checkout with the original workload and fabric settings on both hosts. Set `NODE_RANK=0` on node 0 and `NODE_RANK=1` on node 1. From the project root, set the following paths in both shells and rebuild once per distinct build directory.

```bash
export RDMA_PROXY_BUILD_DIR="${RDMA_PROXY_BUILD_DIR:-$PWD/build-hopper}"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
```

Start the following capture in both shells. GPU 0 supplies the 10 kHz link counters. CUDA and NVTX record all eight local workers, including GPU 4. The command disables CPU sampling and context-switch tracing separately to match the original node 0 capture.

```bash
stem="meon-return-tail-node${NODE_RANK:?}"
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 -o "$stem" \
    torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK" \
    --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}" \
    examples/run_forward2.py --mode=forward-only --trace-return-tail
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
sqlite3 -header -csv "$stem.sqlite" < scripts/return_tail.sql > "$stem.csv"
```

To measure on-CPU and off-CPU time between Python resuming and the CUDA launch, use an instrumented report that recorded CPU context switches. Check the corresponding full export with `sqlite3 -readonly "$stem.sqlite" '.tables SCHED_EVENTS'`. If it prints `SCHED_EVENTS`, use that export for the scheduling query. If a new capture is needed, use `--cpuctxsw=process-tree`, keep `--sample=none`, and use a fresh stem such as `meon-return-tail-sched-node${NODE_RANK}` for both capture and export. This records scheduling for the torchrun workers. The CUDA and NVTX timing query above works with either capture setting. [Nsight Systems profiling options](https://docs.nvidia.com/nsight-systems/UserGuide/)

The `meon/return_tail/` NVTX marks follow the completion of one forward. Each CQ poller emits `recv_cq/peerN/qpQ` and `send_cq/peerN/qpQ` when it processes the final group marker for that peer and QP, before publishing its completion count. Empty groups use the same markers. The native NVTX payload is the zero-based return epoch. In this example, epochs 0–2 are the first three-layer step and epochs 3–14 are the twelve warmed-up forwards.

The coordinator marks `coordinator_wait_enter` when it enters the final RDMA wait, `all_markers` when it observes every required send and receive, and `receive_visible` after checking GPU ordering and completing any required flush. `native_payload_done` follows the forward payload's final native checks. Python marks `coordinator_returned` on the coordinator thread and brackets the main thread's successful future join with `python_wait` and `python_resumed`. The CUDA trace gives the local combine end, the final launch API entry and the final kernel start.

Expect 120 rows in each host's CSV and eight send and eight receive CQ marks per row with the two-node profile. Inspect GPU 4 alongside GPU 0 and compare durations on the slowest ranks across both nodes. Each duration uses timestamps from a single host. A missing endpoint leaves its duration blank. [Report query](../scripts/return_tail.sql)

- `send_after_recv_and_local_us` measures how long the last outgoing CQ mark trails both the last incoming CQ mark and the local combine kernel. It bounds the potential gain from moving the outgoing wait, before accounting for receive visibility.
- `last_cq_to_combine_us` spans the last CQ mark to the inter-node combine kernel start. Within it, `last_cq_to_observed_us` measures how long the coordinator took to observe all completions. `coordinator_late_entry_us` is the portion of that interval spent before it entered the final RDMA wait.
- `visibility_us` includes the GPU ordering query and any flush. After native completion, `main_late_wait_us` accounts for the main thread reaching the future after the coordinator returned. `future_handoff_us` measures the time from when both threads reached the handoff to when the main thread resumed. `resumed_to_launch_api_us` ends at CUDA launch API entry. `launch_api_to_gpu_us` spans that entry to kernel start.
- `forward_layer_us` measures the entire `meon/forward/layerN` host range around one `forward_pass`. The last budgeted call also tears down the session.

### Compare early output preparation on H800

With `--prebind-combine-output`, the main thread validates this forward's output tensor and builds its CuTe launch descriptor after submitting down and local combine, while the native coordinator can still be completing returns. Once the payload future reports receive visibility, the combine stream waits on this forward's local producer event and the usual CuTe launcher submits the kernel with the prepared output and cached stream handle. Each call keeps its own tensor and descriptor through GPU completion. [CuTe tensor descriptor implementation](https://github.com/NVIDIA/cutlass/blob/v4.7.0/python/CuTeDSL/cutlass/cute/runtime.py#L392-L399)

Use the existing `--cpuctxsw=process-tree` SQLite export as the baseline if it used the same workload, worker options and profiler settings. Apply the Python and report changes on both nodes. The native library from the return-tail capture already supports this experiment. From the project root, run the following in Bash on both hosts with the same fabric environment as the baseline. Set `BASELINE_STEM` to the actual baseline export's path without the `.sqlite` suffix and choose a fresh stem for the treatment.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
combine_bench=(torchrun --nnodes=2 --nproc_per_node=8 --node_rank="${NODE_RANK:?}"
    --master_addr="${MASTER_ADDR:?}" --master_port="${MASTER_PORT:-29500}"
    examples/run_forward2.py --mode=forward-only)
baseline=${BASELINE_STEM:-meon-return-tail-node${NODE_RANK}}
stem="meon-return-tail-prebound-node${NODE_RANK}"

"${combine_bench[@]}" --prebind-combine-output --check --num_iterations=3 --num_tokens=1024 \
    --top_k=8 --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1

nsys profile -s none --cpuctxsw=process-tree --trace=cuda,nvtx,cudnn,cublas \
    --gpu-metrics-devices=0 --gpu-metrics-frequency=10000 --wait=all -o "$stem" \
    "${combine_bench[@]}" --trace-return-tail --prebind-combine-output || exit 1
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep" || exit 1
for run in "$baseline" "$stem"; do
    sqlite3 -readonly -header -csv "$run.sqlite" < scripts/return_tail.sql > "$run.compare.csv" || exit 1
done
```

Compare the same GPU and epoch on each host. Use epochs 3–14 for the launch and return-tail metrics. A reduction in `resumed_to_launch_api_us` shows how much work preparation moved out of the launch interval. Check `main_late_wait_us` for work that extended past coordinator completion and `last_cq_to_combine_us` for the resulting change in the return tail. For steady-state layer latency, compare `forward_layer_us` on epochs 3–13, taking the slowest of the 16 ranks per epoch. If the layer-time difference is small compared with run-to-run variation, repeat the two variants in reverse order.

## Three-layer training on H800

One training step submits F1, F2 and F3 through the same proxy. F2 and F3 take the preceding output. B3 takes a supplied gradient, B2 takes B3's dX, and B1 takes B2's dX. Each layer has its own parameters, expert IDs and independently supplied scores. The example updates all six parameter tensors after B1. Its `--num_iterations` counts complete training steps and it budgets three forwards per step. It inherits the buffer reservations from the H800 training profile and forwards command-line overrides to the worker. Set `--reserve-saved-forward-slots=0` for the per-forward allocation baseline. The shared workspace is reserved in both modes and the example always trains three layers. [Three-layer example](../examples/run_meon2.py)

On both H800 nodes, use the installation and fabric settings above, set `QUACK_ROOT` to the compatible checkout (tested interfaces at `d57a58d`), and rebuild the shared library. Export `NODE_RANK=0` on node 0 and `NODE_RANK=1` on node 1. Both shells need node 0's `MASTER_ADDR` and the opposite node's `PEER_HOST`. In Bash, run the following block concurrently on both nodes.

```bash
export QUACK_ROOT="$(cd ../quack_for_communication_overlap && pwd)"
export RDMA_PROXY_BUILD_DIR="$PWD/build-hopper"
cmake --build "$RDMA_PROXY_BUILD_DIR" --target rdma_cpu_proxy_shared -j4
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" examples/run_meon2.py)
for slots in 3 0; do
    for flag in --backward-dx-use-forward-w1 --no-backward-dx-use-forward-w1; do
        "${launch[@]}" --check --num_iterations=3 --num_tokens=1024 \
            --token_dimension=1024 --grouped-gemm-output-dimension=2048 \
            --reserve-saved-forward-slots="$slots" --saved-for-backward-slot-capacity-factor=1.5 \
            --up-gemm-workspace-capacity-factor=1.5 "$flag" || exit 1
    done
done
```

The reference composes three dense PyTorch layers from the original tokens, IDs, scores and parameters. It uses FP32 matrix products and rounds gated activations and scatter contributions to the model dtype. Each rank sums its experts' contributions. Collectives reconstruct the output and the autograd dX used by the next reference layer. The check compares every layer's output, dX, both expert gradients and all eight dScores slots. It scales token comparisons per row and checks the relative RMS and largest entry errors in every 32-by-32 expert gradient tile. The routes include duplicate compact destinations in distinct slots, zero scores and empty expert ranks. Concentrating assignments on half the ranks can grow a slot in this check. Width 1,024 exercises two 512-column return groups.

To exercise different initial capacities, run this command in the same shells on both nodes. At this shape, the startup target is `output_capacity_rows=10240` for the shared workspace and 12,288 rows per saved slot.

```bash
"${launch[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024 \
    --grouped-gemm-output-dimension=2048 --backward-dx-use-forward-w1 \
    --reserve-saved-forward-slots=3 --saved-for-backward-slot-capacity-factor=1.5 \
    --up-gemm-workspace-capacity-factor=1.25
```

### Check saved-forward overlap on H800

Update the Python package and its installed `metadata/metadata_cute.py` together on both hosts. The change requires no native ABI or QuACK update. First check the packed gather and shared row-copy loop on one Hopper GPU.

```bash
PYTHONPATH=tests/python python3 -m unittest -v \
    test_backward_activation.HopperBackwardTests.test_packed_gather_reuses_grid_across_live_prefixes_and_outputs
python3 metadata/benchmark_metadata_cute.py --workload staging --warmup 1 --iters 2 --check-suite
```

Run this comparison on both hosts with the same fabric environment as above. The checked calls compare outputs and gradients against dense autograd. The unchecked captures compare capture after the clear, the prewarmed PyTorch gather and the fixed grid. For the backward vote variant, add `--no-epoch-receivers` to each mode on both hosts and use fresh report names.

```bash
train4=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}" examples/run_meon4.py)
for mode in after-reset torch 124; do
    case "$mode" in
        after-reset) flags=(--no-overlap-save-for-backward) ;;
        torch) flags=(--overlap-save-for-backward --save-gather-ctas=0) ;;
        *) flags=(--overlap-save-for-backward --save-gather-ctas="$mode") ;;
    esac
    "${train4[@]}" "${flags[@]}" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
    nsys profile --trace=cuda,nvtx --sample=none -o "save-${mode}-node${NODE_RANK}" \
        "${train4[@]}" "${flags[@]}" --num_iterations=5 --trace-up-launch --forward-sleep-ms=2.0 || exit 1
done
```

Check rank 0 for `meon forward_save=after_down save_gather_ctas=124`, `meon forward_save=after_down save_gather=torch` or `meon forward_save=after_reset`. Worker checks can select `after_join`. Look for `meon/setup/save_gather_warmup` before the first overlapped forward. Follow the CUDA launches in `meon/forward/save_for_backward` to GPU time. On each nonempty rank expect one packed-X gather after down GEMM, no 8-byte node-offset readback and seven metadata copies in the usual unchecked profile. For the fixed grid, look for `gather_packed_rows_128` with 124 blocks of 256 threads. Final combine must start after the last save copy and the local combine. The clear follows final combine. Compare the time from down-GEMM end to the last NVLink return, local combine end, final combine end and forward return. Compare full steps across all ranks to detect memory contention.

For a stall, add `--trace-save-for-backward` on both hosts and leave it off for performance measurements. The line `CPU scatter preparation enabled` reports binding the current route before down submission. It does not confirm upload or gather completion. The trace prints the node, GPU and zero-based forward number. A slow reset wait lists pending events every five seconds. Read the first outstanding dependencies on all ranks.

| Pending events | What to inspect |
| --- | --- |
| `down` | Earlier input publication, scatter and wave uploads, and down GEMM. The gather follows these on the compute stream. |
| `gather` after down completes | The compute stream's map wait and packed-X kernel. Empty ranks skip this kernel. |
| `save` after gather completes | The remaining metadata copies. |
| `intra` after save completes | Local return readiness and local reduction. |
| `final` after save and intra complete | Final combine and incoming RDMA group readiness. |

The successful overlap-off run 7 trace recorded `indexSelectSmallIndex` during backward warmup and `Lazy Function Loading` for the first saved-X `vectorized_gather_kernel` on all eight captured GPUs. [CUDA lazy loading](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html) can interfere with kernels waiting for work on another stream. The trace does not identify the cause of the reported stall. To isolate loading on the original revision, start both torchrun commands with `CUDA_MODULE_LOADING=EAGER` and keep the overlap flag enabled.

Host verification used macOS 15.6.1 arm64, Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock build without CUDA or verbs. The native suite passed 50 tests with eight CUDA skips. Python discovery passed 368 tests with 24 skips. The composed autograd reference and admission tests passed on eight local Gloo ranks. The shared metadata suite passed five tests, the exchange host suite passed 11 tests, and the CPU exchange codec and 38 benchmark tests passed. The Hopper kernel checks, two-node stall reproduction and performance measurements above remain outstanding.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" PYTHONDONTWRITEBYTECODE=1 \
    /Users/zhuhao/opt/anaconda3/bin/python3 -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
OMP_NUM_THREADS=1 QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap \
    MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" PYTHONPATH=tests/python \
    /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 \
    --module unittest -q test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
git diff --check
```

#### Compare deferred completion with capture after the clear

Use the `launch` array for `examples/run_meon2.py` above on both nodes. The example's `--check` validates returned tensors and exercises deferral. Worker checks for return copies, RDMA returns, either combine or projections keep synchronous completion.

```bash
training=(--backward-dx-use-forward-w1 --inter-node-combine-per-group --no-overlap-save-for-backward
          --down-output-reset=end-of-iteration --reserve-saved-forward-slots=3
          --saved-for-backward-slot-capacity-factor=1.5 --up-gemm-workspace-capacity-factor=1.5)
for mode in off on; do
    flag=--no-defer-iteration-completion
    if [[ $mode == on ]]; then flag=--defer-iteration-completion; fi
    "${launch[@]}" "${training[@]}" "$flag" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
    nsys profile --trace=cuda,nvtx --sample=none -o "meon-training-$mode-node${NODE_RANK}" \
        "${launch[@]}" "${training[@]}" "$flag" --num_iterations=5 --trace-return-tail --trace-up-launch || exit 1
done
```

For each steady forward on the same rank, locate the last compact clear, then `meon/forward/save_for_backward`. When the last `meon/return_tail/send_cq` mark for this epoch falls inside the save range, capture overlapped an outstanding send. The `meon/control/forward_done` range must follow both capture and `meon/return_tail/python_resumed`. With deferral off, `meon/return_tail/python_wait` follows capture. With deferral on, the coordinator can join transport while capture runs.

Compare `meon/forward_pass` and `meon/backward_pass` return times with the end of capture and the last backward clear, respectively. With deferral on, `meon/control/forward_done` and backward's `meon/control/iteration_done` run on the coordinator and may extend beyond those calls. The next call's `meon/control/join_pending` range measures any remaining wait before staging or agreement. Compare the slowest rank's `meon/training/step` durations and total time from the first step's start through the last step's end across all 16 ranks. The final B1 includes the drain and automatic teardown.

To check map reuse in the same captures, find `meon/forward/save_return_maps` inside `meon/forward/save_for_backward`. Each matching backward should show `meon/backward/restore_return_maps` after dispatch submission, including on an empty expert rank. At the default shape the 1,048,704-byte and 65,552-byte host-to-device map copies before dispatch should be absent. Look for one 1,114,256-byte device-to-device restore on the local combine stream. Include forward capture time in the full-step comparison.

### Check backward start on H800

Use the [training checks and separate unchecked captures](#check-saved-forward-overlap-on-h800) above with `--no-epoch-receivers --no-fixed-order`. Confirm `meon backward_start=call_agreement` at startup. Within a steady `meon/backward_pass` with `--trace-up-launch`, look for the following order.

1. `meon/control/join_pending` drains any deferred work. Then `meon/backward/stage_inputs` submits the device-to-device gradient copy, local gather and event record. At the default 8,192 × 7,168 BF16 shape the copy is 112 MiB.
2. Compare `meon/backward/bind_activation` on the coordinator with `meon/backward/prepare_receivers` on the caller. Both should finish before `meon/control/call_agreement`. On the native publication stream, look for the pooled indices, the 4-byte zero with the default memcpy flag mode, then the precomputed table. Communication setup overlaps the uploads.
3. `meon/backward/wait_input_staging` covers any remaining event wait after the vote. Look for `meon/backward/submit_payload` followed by `meon/backward/launch_activation` on nonempty ranks. Compare the end of `vectorized_gather_kernel` with the first activation-gradient kernel and first outgoing NVLink copy. The kernel can poll for ready rows after it starts.

For a baseline, use the previous Python package and matching shared library on both nodes. Keep the example's barrier setting identical. Compare backward entry through the first outgoing peer copy and kernel start. Also measure `meon/forward/release_forward`, the next `join_pending` and the slowest rank's full training time including final drain. This accounts for the work done when saving the route.

For the persistent example, use the same `MASTER_ADDR`, `MASTER_PORT` and per-host `NODE_RANK` as the forward test. Run each command on both hosts after rebuilding the library on each. Use a separate profile name for each capture.

```bash
cmake --build "${RDMA_PROXY_BUILD_DIR:-build-hopper}" --target rdma_cpu_proxy_shared -j4
launch=(torchrun --nnodes=2 --nproc_per_node=8 --node_rank="$NODE_RANK"
        --master_addr="$MASTER_ADDR" --master_port="${MASTER_PORT:-29500}" examples/run_meon4.py
        --no-fixed-order --no-epoch-receivers)
"${launch[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
nsys profile --trace=cuda,nvtx --sample=none -o "backward-start-node${NODE_RANK}" \
    "${launch[@]}" --forward-sleep-ms=2.0 --num_iterations=5 --trace-up-launch
"${launch[@]}" --forward-sleep-ms=2.0 --num_iterations=5 --report-timings
"${launch[@]}" --forward-sleep-ms=2.0 --num_iterations=5 --report-timings --no-backward-barrier
```

### Check metadata reuse on H800

On both nodes, use the `launch` and `training` arrays from the [saved-forward check](#check-saved-forward-overlap-on-h800). Compare the explicit Gloo fallback and the default using separate numerical and unchecked timing runs.

```bash
for flag in --no-benchmark-peer-reuse --benchmark-peer-reuse; do
    args=("${training[@]}" --no-fixed-order --no-epoch-receivers --defer-iteration-completion --no-check-router-inputs "$flag")
    "${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
    nsys profile --trace=cuda,nvtx --sample=none -o "meon${flag}-node${NODE_RANK}" \
        "${launch[@]}" "${args[@]}" --num_iterations=5 --trace-up-launch || exit 1
done
```

With `reuse_barrier=call_agreement`, both `reuse_barrier_us` and `metadata_launch_barrier_us` should be zero. Measure the gap from the end of `meon/control/call_agreement` to the first metadata graph kernel and the slowest rank's total time through the final drain. For a comparison with the previous TCP marker protocol, repeat the default run with the previous native library on both hosts and verify `reuse_barrier=peer_tcp`.

### Compare router input checks on H800

On both nodes, reuse the `launch` and `training` arrays above. Run the dense reference separately from the full-size profile.

```bash
for flag in --check-router-inputs --no-check-router-inputs; do
    args=("${training[@]}" --no-fixed-order --no-epoch-receivers --defer-iteration-completion "$flag")
    "${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 \
        --token_dimension=1024 --grouped-gemm-output-dimension=2048 || exit 1
    nsys profile --trace=cuda,nvtx --sample=none -o "meon${flag}-node${NODE_RANK}" \
        "${launch[@]}" "${args[@]}" --num_iterations=5 --trace-up-launch || exit 1
done
```

In steady `meon/forward_pass` ranges, compare the interval from the end of `meon/control/join_pending` to the start of `meon/control/call_agreement`. With checks off, the expert-ID validation sort and the two scalar reads should disappear. In both traces, look for the token copy, int64-to-int32 ID conversion and score copy on the caller stream. Their GPU execution can extend into `meon/control/call_agreement` on the CPU.

With `--trace-up-launch`, `meon/forward/wait_input_staging` shows the remaining host wait after agreement. The first metadata graph kernel must follow that wait. To measure the benefit, compare the interval from the end of `join_pending` through the first metadata kernel launch with the same unchecked workload on the previous Python revision. Compare the slowest rank's total elapsed time through the last backward and final drain as well.

### Compare saved-forward allocations and peak memory

At 8,192 tokens per GPU and top-8 routing, the 1.5× reservation holds 98,304 rows per slot. Three BF16 H/X pairs occupy `3 * 98304 * (4096 + 7168) * 2` bytes, or **6.1875 GiB per GPU**, plus routing storage. Reports 3 and 4 used forward W1 for dX and the launch profile's eight in-flight chunks per QP. [Measured H800 results](#saved-forward-reservation-on-h800)

Run the following in the same Bash shells on both nodes. Each mode starts a fresh set of 16 workers. Each rank reports peak allocated and peak reserved PyTorch allocator bytes from before proxy initialization through the last parameter update. The per-node logs retain both values for comparison by rank.

```bash
set -o pipefail
for slots in 0 3; do
    stem="meon-saved-${slots}-node${NODE_RANK}"
    nsys profile --trace=cuda,nvtx --sample=none --cuda-memory-usage=true -o "$stem" \
        "${launch[@]}" --num_iterations=5 --num_tokens=8192 --token_dimension=7168 \
        --grouped-gemm-output-dimension=2048 --max_in_flight_chunks_per_qp=8 \
        --backward-dx-use-forward-w1 --reserve-saved-forward-slots="$slots" \
        --saved-for-backward-slot-capacity-factor=1.5 --up-gemm-workspace-capacity-factor=1.5 \
        --report-peak-memory 2>&1 | tee "$stem.log" || exit 1
    nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep" || exit 1
    sqlite3 -header -column "$stem.sqlite" < scripts/saved_forward_allocations.sql || exit 1
    grep -oE 'rank=[0-9]+ peak_allocated_bytes=[0-9]+ peak_reserved_bytes=[0-9]+' "$stem.log"
done
```

Expect 120 saves and eight save threads per node. With direct H stores, both configurations should have zero `h_copy_ranges`. The remaining device copies inside capture are metadata. Verify that the large H copy has disappeared and the packed-X gather still runs. `expanded_saves` counts extra or grown slots, including allocations on the binding thread before the GEMM. `slot_mallocs` counts raw allocations during this growth. `h_mallocs` counts them during per-call H allocation or the old H copy, and `x_mallocs` covers the X gather. With all routes fitting the three reserved slots, all four counts should be zero. Compare forward and full-step wall time as well as capture time, since binding now includes slot checkout. [Allocation query](../scripts/saved_forward_allocations.sql)

### Compare native and Gloo training control

On two nodes, the updated library selects native training control when all 16 ranks support it. Rank 0 prints `meon training_control=native_tcp_shm` or `meon training_control=gloo` at startup. With `--no-fixed-order --no-epoch-receivers`, the native path checks each of the six requested operations through TCP and node-local shared memory. The three saved forwards include their save status in the existing forward-completion handshake. Gloo handles startup, clean teardown, fallback and detailed validation or save errors. Setting `MEON_TRAINING_CONTROL=gloo` on either host selects Gloo for the vote. Both modes support [combined backward start](#backward-start-at-call-agreement). [Control protocol and buffer lifetime](architecture.md#backward-dispatch-and-down-projection-activation-gradient)

With the Bash `launch` array above, run this block on both H800 hosts. Use matching launch arguments and separate reports per node and mode.

```bash
for mode in gloo auto; do
    MEON_TRAINING_CONTROL="$mode" nsys profile --trace=cuda,nvtx --sample=none \
        -o "meon-control-${mode}-node${NODE_RANK}" "${launch[@]}" --no-fixed-order --no-epoch-receivers \
        --trace-up-launch --backward-dx-use-forward-w1 --reserve-saved-forward-slots=0 --num_iterations=5 \
        --num_tokens=8192 --token_dimension=7168 --grouped-gemm-output-dimension=2048 || exit 1
done
```

`meon/control/call_agreement` measures the host vote after local input preparation. For each saved forward, compare `meon/control/save_status` plus `meon/control/forward_done` on Gloo with the single `meon/control/forward_done` range on native control. The latter includes both the save vote and the completion wait. Use `meon/training/step` to compare the slowest rank's steady-state host step across runs. It spans the six calls through submission of the parameter updates. The final step includes session teardown. H800 captures 1 and 2 predate the native vote implementation.

## Compare caller-allocated outputs on H800

[run_forward3.py](../examples/run_forward3.py) fills A in place and chains A → B → A → B each step. Its two allocations total **224 MiB per GPU** at the full BF16 shape. With `--check`, the first dense reference reads A before layer 2 overwrites it. Every later reference consumes the preceding reference output.

[run_meon3.py](../examples/run_meon3.py) uses the same forward sequence. In unchecked runs it fills B with the supplied dO after F3, then runs B3, B2, B1 through B → A → B → A. Each layer has independent parameters. The example submits both SGD adds at learning rate 0.001 immediately after each backward. It submits the next call from the same stream, so staging orders both gradient reads before the next overwrite. The adds can run during the previous pass's pending completion.

| Reused by all layers and steps | BF16 profile, MiB per GPU |
| --- | ---: |
| A and B | 224 |
| One dW1 | 448 |
| One dW2 | 224 |
| One FP32 dScores | 0.25 |
| **Total** | **896.25** |

This counts the reusable destinations only. Inputs such as router scores, parameters, saved slots, workspaces and communication storage are separate. Checked training uses caller-allocated **separate** destinations for each layer, preserves the initial X and dO, and delays updates until the independent dense autograd check passes. All checked buffers are reused across steps.

**Late failures can leave partial updates.** If a pending send or completion fails, the next call or close reports the original pass and forward ID. Immediate SGD may already have changed parameters. Discard the failed step and restore consistent parameters on all ranks before restarting. Meon does not roll back optimizer writes. The final operation in version 3 drains pending work before automatic shutdown. Version 4 joins it on context-manager exit after the final update has been submitted.

### Simulate work between forwards

Add `--forward-sleep-ms=0.25` to either version-3 example to pause the calling CPU thread for a requested 0.25 ms between consecutive forwards. The default is zero. Fractional milliseconds are supported, and actual wake-up time depends on host scheduling. The pause leaves the coordinator free to finish the previous call and adds no GPU work or synchronization.

- `run_forward3.py` pauses before every forward except the first of the run, including between steps.
- `run_meon3.py` pauses before F2 and F3 in each step. Backward calls and SGD keep their original schedule.

With `--trace-up-launch` and `--defer-iteration-completion`, compare the duration of `meon/control/join_pending` with zero and positive sleep times. The range can still appear when the pending task has already finished. The separate `meon/forward/sleep` NVTX range contributes to step and end-to-end time, outside the forward call ranges and `return_ms` measurements.

### Paired correctness and profiling commands

Use the [installation and fabric settings](#install-on-both-hosts) on both eight-GPU nodes. Set `NODE_RANK` to 0 and 1 respectively, `MASTER_ADDR` to node 0 and `PEER_HOST` to the other node. Run these Bash blocks in order on both hosts. The first block checks all layers at a smaller size with the same scheduling and reservation flags. The version-2 scripts are the baselines.

```bash
set -o pipefail
export MEON_TRAINING_CONTROL=auto
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
common=(--inter-node-combine-per-group --down-output-reset=end-of-iteration
        --defer-iteration-completion --top_k=8 --grouped-gemm-output-dimension=2048)
train=(--backward-dx-use-forward-w1 --reserve-saved-forward-slots=3
       --saved-for-backward-slot-capacity-factor=1.5 --up-gemm-workspace-capacity-factor=1.5)
for name in forward2 forward3 meon2 meon3; do
    extra=()
    if [[ $name == meon* ]]; then extra=("${train[@]}"); fi
    "${launch[@]}" "examples/run_$name.py" "${common[@]}" "${extra[@]}" \
        --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024 || exit 1
done
```

Profile each unchecked workload in a fresh process. The two forward scripts support `--report-timings`. The training comparison below uses the same Nsight step boundaries for both versions. For an independent wall clock, `run_meon3.py --report-timings` starts after a shared barrier and waits for the final caller-stream update after shutdown.

```bash
mkdir -p results
for name in forward2 forward3 meon2 meon3; do
    extra=(--report-timings)
    if [[ $name == meon* ]]; then extra=("${train[@]}"); fi
    stem="results/$name-node$NODE_RANK"
    nsys profile --trace=cuda,nvtx --sample=none -o "$stem" \
        "${launch[@]}" "examples/run_$name.py" "${common[@]}" "${extra[@]}" \
        --trace-up-launch --report-peak-memory --num_iterations=5 \
        --num_tokens=8192 --token_dimension=7168 2>&1 | tee "$stem.log" || exit 1
    nsys export --type sqlite --output "$stem.sqlite" "$stem.nsys-rep" || exit 1
    sqlite3 -header -csv "$stem.sqlite" < scripts/caller_output_profile.sql > "$stem.csv" || exit 1
done
```

The [SQL report](../scripts/caller_output_profile.sql) emits one row per rank and step. Combine the two node files by **node and PID**, keeping 16 processes per run. Compare each version-3 run with its matching version-2 run.

- Sum `forward_malloc` and `backward_malloc` separately. They count raw `cudaMalloc` entries across all threads of the process within call intervals. Cached PyTorch allocations may issue no CUDA allocation calls.
- Compare the median `host_step_ms` at step 1 and across steps 2–4. Use the maximum `end_to_end_ms` over all ranks for the full five steps. It spans the first step start through final shutdown and the last SGD kernel, including gaps between steps.
- Check for six SGD kernels in every training step and three `meon/control/deferred_backward` ranges per rank per step. The query associates launches between backward calls or after B1 with their GPU activity by process and correlation ID. `exposed_sgd_ms` measures the part of those kernels outside deferred backward completion on that rank. This is a timeline overlap measurement. Other work may also overlap SGD.
- Take the maximum `peak_allocated_bytes` and `peak_reserved_bytes` from all 16 ranks' logs. These counters include initialization. Inspect any `meon/forward/allocate_saved_slot` ranges before attributing changes to output allocation.

## Compare persistent and finite sessions on H800

[run_forward4.py](../examples/run_forward4.py) and [run_meon4.py](../examples/run_meon4.py) use persistent sessions with internal statistics disabled. The v3 scripts are the finite baselines. Both versions run three forwards per outer `--num_iterations` step. Forward-only alternates two dense buffers and sleeps between consecutive forwards, including across steps. Training runs F1 → F2 → F3 → B3 → B2 → B1 and sleeps only before F2 and F3. Unchecked training reuses the gradient buffers and submits each layer's SGD immediately. Checked training retains all results and delays updates until the independent reference passes.

With the H800 profile, `run_forward4.py` skips the per-layer `dist.barrier()`. Use `--no-fixed-order` to restore it after route generation and any host sleep. By default `run_meon4.py` waits across all 8 or 16 ranks before each forward and backward. The examples own the default process group so these waits stay separate from Meon's deferred collectives. Unchecked runs use Gloo and checked runs use NCCL.

In unchecked training, each rank synchronizes the CUDA stream running both SGD kernels for layer 3 before entering the B2 barrier and for layer 2 before entering the B1 barrier. The `meon/backward/wait_update` range measures this wait separately from `meon/backward/barrier`. B3 has no preceding update in the step. The final layer 1 update has no following backward barrier. Checked training delays all updates until after validation.

To measure the cost of aligning backward entry, pass `--no-backward-barrier` to `run_meon4.py` on every rank. This skips the example's three backward barriers and both SGD stream waits per step. The forward barriers, initial timing barrier, Meon call agreement, input staging waits and transport synchronization are unchanged. All ranks must use the same option to keep their collective sequences aligned.

The `meon/forward/barrier` and `meon/backward/barrier` NVTX ranges contribute to step and end-to-end time. Individual pass ranges and forward `return_ms` exclude them. Compared with v3, v4 adds six barriers per training step. Forward-only adds three per step only with `--no-fixed-order`. Ranks can still enter a call at slightly different times after the barrier releases.

After [installation](#install-on-both-hosts), use Bash from the checkout. For [one node](#single-node-h800), select the following launcher.

```bash
launch=(torchrun --standalone --nnodes=1 --nproc-per-node=8)
node=0
```

For [two nodes](#run-the-example-on-both-nodes), set `NODE_RANK`, `MASTER_ADDR` and `PEER_HOST` and use this launcher on both hosts. Run the same commands in the same order.

```bash
node=${NODE_RANK:?}
export PEER_HOST=${PEER_HOST:?}
launch=(torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$node"
        --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
```

Keep the H800 profile's 8,192 tokens, 7,168 model width, 2,048 intermediate width, top-8 routing and end-of-iteration clear. First run the independent numerical checks.

```bash
set -eo pipefail
common=(--forward-sleep-ms=1.0 --inter-node-combine-per-group --defer-iteration-completion
        --no-check-router-inputs --up-gemm-workspace-capacity-factor=1.5)
forward=(--mode=forward-only --trace-up-launch)
train=(--backward-dx-use-forward-w1 --reserve-saved-forward-slots=3
       --saved-for-backward-slot-capacity-factor=1.5)
for v in 3 4; do
    "${launch[@]}" "examples/run_forward$v.py" "${common[@]}" "${forward[@]}" --num_iterations=2 --check
    "${launch[@]}" "examples/run_meon$v.py" "${common[@]}" "${train[@]}" --num_iterations=2 --check
done
```

Use fresh, unchecked processes for wall time and peak memory. Run the Nsight capture separately with tracing enabled on both workloads for the coordinator and close ranges.

```bash
mkdir -p results
for name in forward3 forward4 meon3 meon4; do
    flags=("${forward[@]}")
    trace=()
    if [[ $name == meon* ]]; then
        flags=("${train[@]}")
        trace=(--trace-up-launch)
    fi
    stem="results/$name-node$node"
    cmd=("${launch[@]}" "examples/run_$name.py" "${common[@]}" "${flags[@]}" --num_iterations=5)
    "${cmd[@]}" --report-timings --report-peak-memory 2>&1 | tee "$stem.log"
    nsys profile --trace=cuda,nvtx --sample=none -o "$stem" "${cmd[@]}" "${trace[@]}"
    nsys export --type sqlite --output "$stem.sqlite" "$stem.nsys-rep"
    sqlite3 -header -csv "$stem.sqlite" < scripts/caller_output_profile.sql > "$stem.csv"
done
```

Keep node and process ID together when combining CSVs. Compare `host_step_ms` at step 1 and steps 2–4, then `last_forward_ms` and `last_backward_ms` on the final step. The v3 last operation includes automatic teardown. In v4 the `meon/control/close` range measures the pending join, vote and teardown separately as `shutdown_ms`. The per-process shutdown duration repeats on each row, so read it once. Compare `exposed_sgd_ms` and confirm six optimizer kernels per training step. Use the slowest rank's application `end_to_end_ms`, which includes shutdown and any remaining optimizer work, and the maximum allocated and reserved GPU peaks across ranks.

For a long CPU memory comparison, rerun each command with a larger outer count such as `--num_iterations=10000` and omit `--report-timings` and Nsight. Sample the worker PIDs with `pidstat -r -p ALL 10` on each host. Compare resident memory after warmup and near the end of the loop with the same number of live contexts. Send logs to files to keep terminal capture separate from the worker measurements.

## Verification

### H800 profile flags

On an Apple M1 Max with macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock build, 393 Python tests passed and 25 skipped. All four selected native tests passed. The [launch regression](../tests/python/test_delayed_backward.py) compares the short and explicit commands for both `run_forward4.py` and `run_meon4.py` at worker entry before CUDA setup. The [configuration tests](../tests/python/test_training_session.py) cover profile selection, overrides and forward-only behavior.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=tests/python MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_training_session.ConfigurationTests test_delayed_backward.CallerExampleTests test_delayed_backward.SavedBufferTests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
ctest --test-dir build/mock -R '^(test_config|test_c_api|test_iteration_control|test_benchmark_routing)$' --output-on-failure
awk '/^```bash$/{inside=1; next} /^```$/{inside=0} inside' docs/python-library.md | bash -n
git diff --check
```

The [two-node H800 check](#compare-on-two-h800-nodes) remains pending. With the [short commands](#selecting-launch-profiles), verify that rank 0 reports `fixed_order=true` and `forward_start=epoch_receivers` in both modes. Only training should report `backward_start=epoch_receivers` and `tile=(128,128) pingpong=True` for the backward activation gradient.

### Early metadata submission on the Mac

On an Apple M1 Max running macOS 15.6.1 arm64, Python 3.9.12 and CPU PyTorch 1.13.1, the Debug build used mock transports with CUDA and verbs disabled. The native proxy suite passed 50 tests with eight CUDA skips and the exchange host suite passed 11. Python discovery passed 386 proxy tests with 25 skips, 29 exchange tests with one CUDA skip and all five shared metadata tests.

The native local forwarding test hands off the staging descriptor before setting the training save flag. Python regressions check submission order, saved and unsaved forwards, empty routes, backward calls in reverse order and abort before route installation. Tests with two Gloo ranks exercised a save failure and a rejected forward followed by a retry. GPU correctness and performance still require the [two-node H800 comparison](#submitting-metadata-before-weight-binding).

Use the [host build and discovery commands below](#forward-input-copy-overlap-on-the-mac) with these additional checks.

```bash
PYTHONPATH=tests/python "$py" -B -m unittest -v test_benchmark_metadata_backend test_training_session test_benchmark_routing_worker
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_fixed_training_save_failure_across_gloo
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_caller_output_gloo_rejection_and_retry
```

### Forward input copy overlap on the Mac

On an Apple M1 Max running macOS 15.6.1 arm64, Python 3.9.12 and CPU PyTorch 1.13.1, the Debug proxy suite passed 50 tests and skipped eight CUDA tests. The exchange host suite passed 11 CTests. Python discovery passed 381 proxy tests with 25 skips, 29 exchange tests with one CUDA skip and all five metadata tests. The host regressions cover mode agreement, repeated submissions, empty routes, rejection and retry, and failures during copy, recording, submission and waits.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure
export QUACK_ROOT="$PWD/../quack_for_communication_overlap" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib"
py=/Users/zhuhao/opt/anaconda3/bin/python3
"$py" -B -m unittest discover -s tests/python -q
RME2_REFERENCE_BIN="$PWD/build/rme2-host/test_metadata_view" RME2_ABI_BIN="$PWD/build/rme2-host/test_native_abi" \
    "$py" -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
git diff --check
```

The single-GPU replay check and [two-node numerical and timing comparison](#overlapping-the-forward-input-copy) remain pending. Run the replay check with `PYTHONPATH=benchmarks/router_metadata_exchange2 python -m unittest -v test_native_abi.NativeAbiTests.test_cuda_staging_replay_waits_for_each_new_source` on a CUDA host.

### Pooled up-GEMM plan reuse across layers

On arm64 macOS 15.6.1 with Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock build, 50 native tests passed and eight CUDA tests skipped. Python discovery with the mock library ran 399 tests with 25 skips and no failures. The [host regression](../tests/python/test_dynamic_routing.py) uses stand-ins for QuACK dispatch and checks the current W1, activation destinations, independent storage growth, empty routes, save-mode changes and retries after a failed plan lookup. The inspected external QuACK checkout was `d57a58d`.

```bash
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
export QUACK_ROOT="${QUACK_ROOT:-$PWD/../quack_for_communication_overlap}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib"
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
```

Hopper numerical and latency checks remain pending. Run the [composition test](../tests/python/test_worker_composition.py) on one Hopper GPU. It changes W1 and H, checks replay against the independent projection reference and verifies that earlier saved H slots stay unchanged. For the distributed commands use the [two-node launcher](#compare-on-two-h800-nodes) on both hosts.

```bash
PYTHONPATH=tests/python python -m unittest -v test_worker_composition.CompositionCudaTests.test_pooled_hopper_direct_saved_h
args=(examples/run_meon4.py --forward-sleep-ms=2.0)
"${launch[@]}" "${args[@]}" --check --num_iterations=3 --num_tokens=1024 --token_dimension=1024
nsys profile --trace=cuda,nvtx --sample=none -o "meon4-up-replay-node${NODE_RANK}" \
    "${launch[@]}" "${args[@]}" --trace-up-launch
"${launch[@]}" "${args[@]}" --num_iterations=220 --report-timings
```

With unchanged geometry and all three layers saving H, expect `meon/up/plan_reused` on each nonempty forward after warmup. Compare against the same run before this change. For each GPU, measure from the later of local staging graph completion and `meon/metadata/native_ready_published` to the SwiGLU kernel start. Also compare `meon/up/bind_routing`, the interval from `meon/up/up_call` entry to its CUDA launch API, the first ready prefix, kernel completion and unprofiled step times. An earlier launch can spend more time polling for descriptors.

### Direct SwiGLU preactivation stores

Host checks used an Apple M1 Max on macOS 15.6.1, Python 3.9.12, CPU PyTorch 1.13.1 and a Debug mock build without CUDA or verbs. The native suite passed 50 tests and skipped eight. Python discovery reported 374 tests, 22 skips and no failures. Both Gloo checks passed on two local ranks using loopback. Host tests simulate QuACK launches and check the H destination, reverse replay, empty ranks, slot growth and cancellation. The external QuACK interface was inspected at `d57a58d`.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
QUACK_ROOT="$PWD/../quack_for_communication_overlap" OMP_NUM_THREADS=1 \
  MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" \
  /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --master_addr=127.0.0.1 --master_port=29968 --nnodes=1 --nproc_per_node=2 \
  --rdzv_conf=timeout=15 --module unittest -q \
  test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph \
  test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

The following GPU checks remain pending. On Hopper, run the composition test with `QUACK_ROOT` set. Then run the training commands on both hosts with the [two-node launcher](#compare-persistent-and-finite-sessions-on-h800). The smaller checked runs compare each layer's output and all four gradients. The full-size trace should show zero `h_copy_ranges` and no H-sized copy under `meon/forward/save_for_backward`. Compare full-step time and peak allocation with a matching baseline.

```bash
PYTHONPATH=tests/python python -m unittest -v test_worker_composition.CompositionCudaTests.test_pooled_hopper_direct_saved_h
for slots in 3 0; do
    "${launch[@]}" examples/run_meon4.py --num_iterations=3 --check --num_tokens=1024 \
        --token_dimension=1024 --reserve-saved-forward-slots="$slots" || exit 1
done
stem="meon-direct-h-node${NODE_RANK}"
nsys profile --trace=cuda,nvtx --sample=none -o "$stem" "${launch[@]}" examples/run_meon4.py \
    --num_iterations=5 --report-peak-memory --report-timings
nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep"
sqlite3 -header -column "$stem.sqlite" < scripts/saved_forward_allocations.sql
```

### V4 barriers before each pass

The SGD ordering check used an Apple M1 Max on macOS 15.6.1 with Python 3.9.12, CPU PyTorch 1.13.1 and the Debug mock library. The targeted suite passed 39 tests and skipped three distributed cases. The barrier test passed separately on two local Gloo ranks. The ordering test uses a mock CUDA stream. In a new unchecked [H800 trace](#check-backward-start-on-h800), verify that the last GPU kernel launched by each of `meon/training/update_layer3` and `meon/training/update_layer2` ends before the next `meon/backward/barrier` range opens.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=tests/python MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_delayed_backward test_caller_output_profile
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.CallerExampleTests.test_v4_pass_barriers_across_gloo
```

On an Apple M1 Max with macOS, Python 3.9.12 and CPU PyTorch 1.13.1, 33 targeted tests passed and three distributed cases were skipped in the single-process run. The barrier test then passed with 8 and 16 local Gloo ranks. Each rank completed 18 real barriers over two steps of each example with CPU substitutes for the Meon calls. The [H800 runs](#compare-persistent-and-finite-sessions-on-h800) still need to confirm cross-rank entry times and NCCL behavior on one and two GPU nodes.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib"
export PYTHONPATH=tests/python
/Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_delayed_backward test_caller_output_profile
export PYTHONPATH=tests/python GLOO_SOCKET_IFNAME=lo0 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for ranks in 8 16; do
    torchrun --nnodes=1 --nproc_per_node="$ranks" --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.CallerExampleTests.test_v4_pass_barriers_across_gloo || exit 1
done
```

### Backward ping-pong checks on the Mac

On macOS 15.6.1 arm64 with Python 3.9.12 and CPU PyTorch 1.13.1, the Debug build disabled CUDA and verbs. The native suite passed 50 tests with eight CUDA skips. Python discovery passed 365 with 23 skips. The pooled gather tests cover immediate and delayed replay, retry and cancellation with both N tile widths. The Python tests check QuACK arguments, plan reuse and score workspace sizes.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_(config|pooled_gather|cpu_scatter|dynamic_gather)$' --output-on-failure
OMP_NUM_THREADS=1 QUACK_ROOT="$PWD/../quack_for_communication_overlap" MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
OMP_NUM_THREADS=1 QUACK_ROOT="$PWD/../quack_for_communication_overlap" MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_backward_activation test_training_session test_delayed_backward
```

Hopper execution remains outstanding. Run `PYTHONPATH=tests/python python -m unittest -v test_backward_activation.HopperBackwardTests` with `QUACK_ROOT` exported, then the [two-node H800 checks](#ping-pong-for-the-down-projection-activation-gradient). The GPU regression caps the ping-pong launch at four SMs to exercise repeated warpgroup handoffs and checks the partials for each N tile.

### Fixed-order training checks on the Mac

On an Apple M1 Max running macOS 15.6.1 arm64 with Python 3.9.12 and CPU PyTorch 1.13.1, the Debug build disabled CUDA and verbs. The native suite passed 50 tests with eight CUDA skips. Python discovery passed 372 with 25 skips. The exchange host suite passed 11 and the shared metadata suite passed five. Separate Gloo runs verified mixed-mode rejection across eight ranks and a save failure on one of two ranks.

The native mocks overwrite the borrowed records after `forward_done` and before `release_forward`, then check the saved route during backward. The Python tests cover saved and unsaved calls, deferred completion, and independent selection of forward and backward votes. GPU numerics and performance still need the [two-node H800 check and paired traces](#compare-on-two-h800-nodes).

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_metadata_backend.ProviderTests.test_mode_disagreement_across_same_index_pairs_on_gloo
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_fixed_training_save_failure_across_gloo
git diff --check
```

### Fixed-order checks on the Mac

The Apple M1 Max host ran macOS 15.6.1 arm64, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug proxy build had CUDA and verbs disabled. Native tests passed 50 with 8 CUDA skips, the GPU exchange host suite passed 11, Python discovery passed 339 with 22 skips, and the shared metadata suite passed 5. Separate loopback Gloo runs passed on eight ranks for mixed session modes and two ranks for the example schedule. The native two-node mock held one rank back across three iterations to check that no participant could finish before every rank retired its route.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure
OMP_NUM_THREADS=1 QUACK_ROOT="$PWD/../quack_for_communication_overlap" MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
OMP_NUM_THREADS=1 QUACK_ROOT="$PWD/../quack_for_communication_overlap" MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_metadata_backend.ProviderTests.test_mode_disagreement_across_same_index_pairs_on_gloo
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.CallerExampleTests.test_v4_pass_barriers_across_gloo
git diff --check
```

CUDA compilation, live IPC and RDMA, numerical validation and latency measurements remain outstanding on the [two Hopper nodes](#fixed-order-forwards).

### Persistent sessions on the Mac

Tested on an Apple M1 Max, macOS 15.6.1 arm64, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. Both native builds used Debug assertions.

| Check | Result |
| --- | --- |
| Native proxy | 50 passed, 8 CUDA tests skipped in 58.50 s |
| GPU metadata exchange host suite | 11 passed in 5.20 s |
| Python discovery with the mock shared library | 333 passed, 21 skipped in 124.210 s |
| Two-rank CPU Gloo | 6 passed, including mismatched calls, retry and collective close at the limit |
| Eight-rank CPU Gloo | 2 passed, including sharded dense references and forward-only admission |
| Repeated worker tests | 80 passed in 20 runs |
| Repeated native session statistics and dual-device mock forwarding | Both passed 20 consecutive runs |

The native configuration tests checked both budgets and strict maximality across five geometries on simulated 8- and 16-rank profiles. The worker tests lowered the ceiling to three forwards and exercised a zero-row route, outstanding contexts, native and Gloo voting, late failures, explicit close and autograd. CPU tensors and simulated transports gave exact v3/v4 equality for the forward reference chain and the parameters after immediate and delayed SGD. The native retention test fed 10,000 dispatches near the H800 limit and retained zero records when disabled and three with capacity three.

These commands run from the checkout. The two-rank cases use separate launches because this PyTorch version can reuse rendezvous barrier keys when a process group is reinitialized. Explicit loopback avoids resolving the host's VPN name.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_(dual_device_forwarding|session_statistics)$' --repeat until-fail:20 --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-mock -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-mock -j4
ctest --test-dir build/rme2-mock --output-on-failure

export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
export MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib"
"$py" -B -m unittest discover -s tests/python -q
PYTHONPATH=tests/python "$py" -B - <<'PY'
import unittest
from test_benchmark_routing_worker import BenchmarkRoutingWorkerTests as Worker
tests = [name for name in unittest.defaultTestLoader.getTestCaseNames(Worker)
         if name.startswith("test_persistent_") and not name.endswith("_gloo")]
suite = unittest.TestSuite(Worker(name) for _ in range(20) for name in tests)
raise SystemExit(not unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful())
PY

export PYTHONPATH=tests/python GLOO_SOCKET_IFNAME=lo0
for test in \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_persistent_exhaustion_and_peer_close_across_gloo \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_caller_output_gloo_rejection_and_retry \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close; do
  torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q "$test" || exit 1
done
torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

<details>
<summary>Validate the v3 and v4 worker arguments with the native configuration parser</summary>

All 96 configurations passed across the two topologies, two workloads and two lifetimes. The Mac run set `cpu_affinity=none` because automatic CPU affinity requires Linux and `nvidia-smi`. The example consumes the outer step count, forward-only mode and sleep option before passing the remaining flags to the worker.

```bash
PYTHONPATH=python "$py" -B - <<'PY'
import ctypes as c, os
from pathlib import Path
from meon.config import resolve_config
import rdma_proxy_worker as worker
lib = worker.load_proxy_library(Path(os.environ["MEON_TEST_PROXY_LIBRARY"]))
common = "--cpu_affinity=none --inter-node-combine-per-group --defer-iteration-completion --no-check-router-inputs --up-gemm-workspace-capacity-factor=1.5"
train = "--backward-dx-use-forward-w1 --reserve-saved-forward-slots=3 --saved-for-backward-slot-capacity-factor=1.5"
for world in (8,16):
    for rank in range(world):
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank%8),
                          LOCAL_WORLD_SIZE="8", GROUP_RANK=str(rank//8))
        for backward in (False,True):
            flags = common.split() + (train.split() if backward else ["--trace-up-launch"])
            for persistent in (False,True):
                a, native, _ = resolve_config(flags, {} if persistent else dict(num_forward_calls=15),
                                              enable_backward=backward, persistent=persistent)
                assert a.inter_node_combine_per_group and a.defer_iteration_completion and not a.check_router_inputs
                assert a.down_output_reset == "end-of-iteration" and a.backward_dx_use_forward_w1 == backward
                assert a.trace_up_launch != backward
                handle = lib.rdma_proxy_create(len(native), worker.encode_proxy_argv(native))
                assert handle, worker.proxy_last_error(lib)
                try:
                    n = c.c_uint64()
                    assert lib.rdma_proxy_get_num_iterations(handle,c.byref(n)) == 0
                    assert n.value == ((38347922 if backward else 76695844) if persistent else 15)
                finally:
                    lib.rdma_proxy_destroy(handle)
    print(world, "ranks,", world*4, "profiles passed")
PY
```

</details>

This additional measurement isolates Python launch timing with a no-op kernel and NVTX stand-in. The table gives current traced bytes after garbage collection. The measurements exclude CUDA and native allocations.

| Mode | Bytes after 10,000 | Bytes after 100,000 | Records after 100,000 |
| --- | ---: | ---: | ---: |
| Disabled | 2,644 | 3,323 | 0 |
| Bounded, capacity 1,024 | 445,886 | 446,303 | 1,024 |
| Full | 4,216,296 | 43,479,212 | 100,000 |

```bash
PYTHONPATH=python "$py" -B - <<'PY'
import contextlib, gc, tracemalloc
from types import SimpleNamespace
from up_launch_timing import UpLaunchTiming
for cap in [0,1024,None]:
    trace = UpLaunchTiming(SimpleNamespace(range=contextlib.nullcontext), capacity=cap)
    call = trace.timed("up_call", lambda: None)
    tracemalloc.start()
    for i in range(1,100001):
        call()
        trace.finish_iteration((i,1))
        if i in (10000,100000):
            gc.collect()
            print(cap, i, len(trace.iterations), tracemalloc.get_traced_memory())
    tracemalloc.stop()
PY
```

The Mac has no Hopper GPUs or RDMA fabric. The [one- and two-node H800 runs](#compare-persistent-and-finite-sessions-on-h800) remain outstanding for dense numerical checks, actual NVTX and CUDA event ordering, first and steady step latency, last-call and shutdown latency, exposed SGD, long-run process RSS, GPU memory peaks and slowest-rank elapsed time.

### Caller-allocated outputs on the Mac

Local verification on 2026-12-13 used an Apple M1 Max with 10 CPU cores and 32 GB, arm64 macOS 15.6.1, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. The native Debug build disabled CUDA and verbs. QuACK was at `d57a58d`.

| Check | Result |
| --- | --- |
| Native Debug CTest | 49 passed, 8 CUDA skips |
| Python discovery | 307 passed, 20 skips |
| Six focused Python modules | 158 passed, 11 skips |
| Deferred completion, reuse, cancellation and shutdown | 80 passed across 20 repetitions |
| Gloo on loopback | Six two-rank checks and the 16-rank caller-output retry passed on every rank |
| Metadata and QuACK | Four metadata tests and one QuACK layout test passed, seven GPU tests skipped |
| Launch profiles | Both workload sizes and both modes resolved on all 16 simulated ranks |

The CPU tests use real tensors and simulated device events and transport. The example regressions compared all six updated weights with version 2 after two steps, with exact equality in checked and unchecked execution. The Gloo retry test invalidated the forward destination only on rank 1 and dW1 only on rank 0. The SQL test used synthetic Nsight tables. [Paired checks and unchecked traces on H800](#compare-caller-allocated-outputs-on-h800) are outstanding, including actual CUDA allocation counts, peak allocated and reserved memory, latency, optimizer overlap and slowest-rank elapsed time.

From the repository root, the verification commands were

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -q test_backward_activation test_benchmark_routing_worker test_caller_output_profile \
    test_delayed_backward test_inter_node_combine test_training_session
"$py" -B -m unittest discover -s tests/python -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)
PYTHONPATH=python "$py" -B examples/run_forward3.py --help
PYTHONPATH=python "$py" -B examples/run_meon3.py --help
git diff --check

PYTHONPATH=tests/python "$py" -B - <<'PY'
import unittest
from test_benchmark_routing_worker import BenchmarkRoutingWorkerTests as Tests
names = ('test_caller_forward_only_reuse_and_automatic_shutdown',
         'test_deferred_caller_outputs_released_while_sends_are_pending',
         'test_caller_output_final_drain_and_late_failure',
         'test_deferred_training_failed_receive_unblocks_clear_and_skips_completion')
suite = unittest.TestSuite(Tests(name) for _ in range(20) for name in names)
raise SystemExit(not unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful())
PY

export GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python OMP_NUM_THREADS=1
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29970 --module unittest -v \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_caller_output_gloo_rejection_and_retry
torchrun --nnodes=1 --nproc_per_node=16 --master_addr=127.0.0.1 --master_port=29973 --rdzv_conf=timeout=60 --module unittest -q \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_caller_output_gloo_rejection_and_retry
gloo=(torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1)
"${gloo[@]}" --master_port=29971 --rdzv_conf=timeout=15 --module unittest -q \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close &&
"${gloo[@]}" --master_port=29967 --rdzv_conf=timeout=15 --module unittest -q \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks &&
"${gloo[@]}" --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo &&
"${gloo[@]}" --master_port=29969 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph &&
"${gloo[@]}" --master_port=29972 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close

PYTHONPATH=python "$py" -B - <<'PY'
import os
from meon.config import resolve_config
common = ["--inter-node-combine-per-group", "--down-output-reset=end-of-iteration",
          "--defer-iteration-completion", "--top_k=8", "--grouped-gemm-output-dimension=2048"]
train = ["--backward-dx-use-forward-w1", "--reserve-saved-forward-slots=3",
         "--saved-for-backward-slot-capacity-factor=1.5", "--up-gemm-workspace-capacity-factor=1.5"]
for rank in range(16):
    os.environ.update(RANK=str(rank), WORLD_SIZE="16", LOCAL_RANK=str(rank % 8),
                      LOCAL_WORLD_SIZE="8", GROUP_RANK=str(rank // 8))
    for backward in (False, True):
        for n, t, d in ((3, 1024, 1024), (5, 8192, 7168)):
            flags = common + (train if backward else []) + (["--trace-up-launch"] if n == 5 else [])
            flags += [f"--num_tokens={t}", f"--token_dimension={d}"]
            args, native, _ = resolve_config(flags, dict(num_forward_calls=3*n), enable_backward=backward)
            assert args.inter_node_combine_per_group and args.down_output_reset == "end-of-iteration"
            assert args.defer_iteration_completion and args.benchmark_backward == backward
            assert args.backward_dx_use_forward_w1 == backward and args.num_forward_calls == 3*n
            assert args.reserve_saved_forward_slots == 3
            assert args.saved_for_backward_slot_capacity_factor == args.up_gemm_workspace_capacity_factor == 1.5
            assert args.expert_gemm_dimension == 2048
            values = dict(arg[2:].split("=", 1) for arg in native if arg.startswith("--") and "=" in arg)
            assert (values["num_tokens"], values["token_dimension"], values["top_k"]) == (str(t), str(d), "8")
print("64 profile configurations passed")
PY
```

### Epoch receivers on the Mac

On macOS 15.6.1 arm64 with Python 3.9.12 and CPU PyTorch 1.13.1, the Debug mock suite passed 50 tests and skipped eight CUDA tests. The metadata exchange host suite passed all 11 tests. Python discovery passed 353 tests and skipped 26. Separate Gloo runs passed the mixed-mode test on eight ranks and the example barrier and default backward recovery tests on two ranks.

The mock routing tests held one rank before forward route installation and before backward receiver preparation. In each case another rank posted a payload marker before the delayed rank proceeded. They also checked a write and marker received before route binding, out-of-range early arrivals, empty routes, two three-layer steps, unsaved forwards and reverse-order dispatch. The Python tests checked the local event wait, abort on binding failure, setup rejection, forward-only fixed order, and unchanged example barriers. [Two-node hardware checks and timing](#compare-on-two-h800-nodes) remain outstanding.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug && cmake --build build/exchange-host -j4 && ctest --test-dir build/exchange-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -v
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_benchmark_metadata_backend.ProviderTests.test_mode_disagreement_across_same_index_pairs_on_gloo
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q test_delayed_backward.CallerExampleTests.test_v4_pass_barriers_across_gloo test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close
git diff --check
```

### Saved backward descriptors and concurrent binding on the Mac

Host checks used macOS 15.6.1 arm64, Apple Clang 14.0.3, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug mock build had CUDA and verbs disabled. The native suite passed 50 tests and skipped eight CUDA checks. Python discovery passed 348 tests and skipped 22. All 11 exchange host tests and five metadata tests passed. The two-rank Gloo runs used separate loopback ports for disagreement, retry, peer close and both example barrier settings.

The mock tests verify that both preparations can progress concurrently, a failed binding rolls back the receiver, and retry uses the original per-source limits even after the pinned slabs change. The [Hopper activation-gradient test](../tests/python/test_backward_activation.py) still needs a GPU to check reuse of a small warmup plan with a larger live route. [Two-node numerical and timing checks](#check-backward-start-on-h800) remain outstanding.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
QUACK_ROOT="$PWD/../quack_for_communication_overlap" OMP_NUM_THREADS=1 \
    MEON_TEST_PROXY_LIBRARY="$PWD/build/mock/librdma_cpu_proxy.dylib" \
    /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s metadata -p test_metadata_cute.py -q
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29971 --rdzv_conf=timeout=15 \
    --module unittest -v test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29968 --rdzv_conf=timeout=15 \
    --module unittest -v test_delayed_backward.CallerExampleTests.test_v4_pass_barriers_across_gloo
```

### Backward staging before receiver setup on the Mac

On an Apple M1 Max with 32 GB of RAM, macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1, the Debug native suite passed 50 tests and skipped eight CUDA tests. Python discovery passed 337 tests and skipped 25. All 11 metadata exchange host tests passed. The separate two-rank Gloo test passed disagreement, retry and peer close. Host tests cover submission order and cleanup after partial staging or metadata uploads. CUDA execution of `test_pooled_gather_cuda` and [two-node Hopper validation and overlap measurements](#check-backward-start-on-h800) remain outstanding.

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29971 \
    --rdzv_conf=timeout=15 --module unittest -q \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close
cmake -S benchmarks/router_metadata_exchange2 -B build/rme2-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/rme2-host -j4
ctest --test-dir build/rme2-host --output-on-failure
```

### Backward start at call agreement on the Mac

On an Apple M1 Max with 32 GB of RAM, macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1, the Debug native suite passed 49 tests and skipped eight CUDA tests. Python discovery passed 295 and skipped 19. The native test held back one of eight local receivers, exchanged votes with eight simulated peers and verified payloads after rejection and retry. The Python tests checked event ordering, empty routes, partial staging, deferred completion and fallback to the separate barrier. Four two-process Gloo tests passed separately, including a mismatched context, invalid gradient, retry and peer close. [Numerical checks and timing on two H800 nodes](#check-backward-start-on-h800) remain outstanding.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -q test_training_session test_delayed_backward \
    test_benchmark_routing_worker test_backward_activation
"$py" -B -m unittest discover -s tests/python -q
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
gloo=(torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1)
"${gloo[@]}" --master_port=29971 --rdzv_conf=timeout=15 --module unittest -q \
    test_benchmark_routing_worker.BenchmarkRoutingWorkerTests.test_backward_gloo_disagreement_retry_and_peer_close
"${gloo[@]}" --master_port=29967 --rdzv_conf=timeout=15 --module unittest -q \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
"${gloo[@]}" --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
"${gloo[@]}" --master_port=29969 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

### Input staging overlap on the Mac

On an Apple M1 Max running arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1, Python discovery passed 287 tests and skipped 18. Both focused Debug native tests passed. A simulated CUDA event held staging open across agreement and blocked metadata submission in training and forward-only sessions. Two local Gloo processes exercised a failed event recording on one rank, retry and peer close. [H800 numerical checks and overlap measurements](#compare-router-input-checks-on-h800) remain outstanding.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
PYTHONPATH=tests/python "$py" -B -m unittest -q test_training_session test_benchmark_routing_worker test_delayed_backward
"$py" -B -m unittest discover -s tests/python -q
ctest --test-dir build/mock -R '^test_(iteration_control|c_api)$' --output-on-failure
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python torchrun --master_addr=127.0.0.1 \
    --master_port=29970 --nnodes=1 --nproc_per_node=2 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

### Metadata reuse at call agreement on the Mac

The Debug mock and CPU tests ran on an Apple M1 Max with 10 CPU cores and 32 GB RAM, arm64 macOS 15.6.1, Python 3.9.12 and PyTorch 1.13.1. Native CTest passed 49 cases and skipped eight CUDA cases. The 16-rank control test passed ten repeated runs with a late rank on alternating nodes. Python discovery passed 282 cases and skipped 18. The two-process Gloo test passed separately, including a readiness failure on one rank, retry and peer close. The GPU metadata exchange host suite passed 11 CTests and 27 Python tests. [Two-node H800 correctness and latency measurements](#check-metadata-reuse-on-h800) remain outstanding.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_iteration_control$' --repeat until-fail:10 --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -q test_benchmark_metadata_backend \
    test_training_session test_benchmark_routing_worker test_delayed_backward
"$py" -B -m unittest discover -s tests/python -q
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host \
    -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
RME2_REFERENCE_BIN="$PWD/build/exchange-host/test_metadata_view" \
    RME2_ABI_BIN="$PWD/build/exchange-host/test_native_abi" \
    "$py" -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python torchrun --master_addr=127.0.0.1 \
    --master_port=29970 --nnodes=1 --nproc_per_node=2 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

### Router input checks on the Mac

On an Apple M1 Max with macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1, 278 Python tests passed and 18 were skipped. The Debug native suite passed 49 and skipped eight. The tests verified default rejection of invalid values, staging and stream synchronization with checks off, and the original score slots on backward. Three two-rank Gloo tests passed separately. The [two-node numerical check and CUDA trace comparison](#compare-router-input-checks-on-h800) remain outstanding.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
PYTHONPATH=tests/python "$py" -B -m unittest -q test_training_session test_delayed_backward
"$py" -B -m unittest discover -s tests/python -q
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug && cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
gloo=(torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1)
"${gloo[@]}" --master_port=29970 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
"${gloo[@]}" --master_port=29969 --rdzv_conf=timeout=15 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
"${gloo[@]}" --master_port=29968 --rdzv_conf=timeout=15 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
```

### Early combine output preparation on the Mac

On an Apple M1 Max with Python 3.9.12 and the Debug native mock build, the full Python suite passed 252 tests and skipped 17. The native suite passed 49 tests and skipped eight CUDA tests. The worker tests cover per-call destinations, local event and future ordering, zero rows, and cleanup after output preparation fails. The updated SQL also reproduced all previous columns for the 120 layer ranges in the original node 0 H800 SQLite export. The two-node numerical check and timing comparison require the updated Python code on the H800 hosts. [Hardware commands](#compare-early-output-preparation-on-h800)

```bash
env QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap \
    OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
ctest --test-dir build/mock --output-on-failure
```

### Forward return tracing on the Mac

The host checks ran on an Apple M1 Max with Python 3.9.12 and Debug mock transport. The native suite passed 49 tests and skipped eight CUDA tests. The Python suites below passed 129 tests and skipped two. A mock NVTX3 capture verified the final send and receive marks on all eight QPs across 22 return epochs. The report query also matched all 120 layer launches in the original node 0 H800 capture. The paired H800 rerun supplies the hardware completion and handoff timings. [Capture commands](#profile-the-forward-return-tail-on-h800)

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q \
    test_benchmark_routing_worker test_training_session test_worker_activation test_return_exchange_cleanup test_cpu_scatter_publication
OMP_NUM_THREADS=1 PYTHONPATH=tests/python /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest -q test_return_tail_report
```

### Forward-call budget on the Mac

On an Apple M1 Max running arm64 macOS 15.6.1 and Python 3.9.12, 246 Python tests passed and 17 were skipped. The Debug native suite passed 49 tests and skipped eight CUDA tests. The regressions cover the old and new names, profile and keyword overrides, and three-layer steps in both examples. The two-node H800 check for this rename is pending. [H800 command](#three-layer-forward-only-execution-on-h800)

```bash
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
env QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap \
    OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    /Users/zhuhao/opt/anaconda3/bin/python3 -B -m unittest discover -s tests/python -q
```

### Forward-only native call agreement on the Mac

The host tests ran on an Apple M1 Max MacBook Pro with 10 CPU cores and 32 GB, arm64 macOS 15.6.1, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. The Debug native suite passed 49 tests and skipped eight CUDA tests. Python discovery passed 245 tests and skipped 17. The two-rank Gloo fallback regression also passed on both ranks.

The native regression exercised 16 proxy instances, eight loopback TCP connections and two POSIX shared-memory regions. It interleaved successful votes with ordinary iteration completion and covered invalid calls, retries, peer close and compatibility with an older shared-memory creator. The Python regressions covered automatic native selection, Gloo fallback and forward-only output ownership. H800 numerical results and the native-versus-Gloo timing for this change are pending. [H800 comparison](#three-layer-forward-only-execution-on-h800)

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock -R '^test_(iteration_control|config|c_api)$' --output-on-failure
ctest --test-dir build/mock --output-on-failure
"$py" -B -m unittest discover -s tests/python -q
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=127.0.0.1 --master_port=29970 --module unittest -q \
    test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
```

### Three-layer forward-only example on the Mac

The local run used an Apple M1 Max with 32 GB, arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. Single-process discovery passed 244 tests and skipped 17. The example regressions checked two complete steps, separate routes and fixed weights for each layer, and detection of an incorrect second-layer output. The Gloo check passed on both ranks, including a layer with an empty expert rank. The two-node H800 run is pending. [H800 command](#three-layer-forward-only-execution-on-h800)

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
"$py" -B -m unittest discover -s tests/python -q
PYTHONPATH=tests/python "$py" -B -m unittest -q test_delayed_backward
GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=127.0.0.1 --master_port=29969 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

### Forward-only execution on the Mac

The local run used an Apple M1 Max MacBook Pro with 10 CPU cores and 32 GB, arm64 macOS 15.6.1, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. The working tree was based on meon `as_lib` at `4627f5a` with QuACK at `d57a58d`. Run the following from the meon root.

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
cmake -S benchmarks/router_metadata_exchange -B build/exchange-cpu -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
"$py" -B -m unittest discover -s tests/python -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
RME2_ABI_BIN="$PWD/build/exchange-host/test_native_abi" RME2_REFERENCE_BIN="$PWD/build/exchange-host/test_metadata_view" \
    "$py" -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" \
    "$py" -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)

export GLOO_SOCKET_IFNAME=lo0 PYTHONPATH=tests/python
gloo_test() {
    torchrun --nnodes=1 --nproc_per_node="$1" --master_addr=127.0.0.1 --master_port="$2" --module unittest -q "$3"
}
gloo_test 2 29964 test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
gloo_test 2 29965 test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
gloo_test 2 29966 test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
gloo_test 2 29967 test_delayed_backward.SavedBufferTests.test_forward_only_gloo_admission_retry_and_peer_close
gloo_test 16 29968 test_benchmark_metadata_backend.ProviderTests.test_mode_disagreement_across_same_index_pairs_on_gloo
```

The meon Python suite passed 242 tests and skipped 17 in single-process discovery. All four two-rank Gloo tests passed on both ranks. The 16-rank test rejected mixed modes even though each same-index pair agreed, then used the application's original process group again.

The main Debug native suite passed 49 tests and skipped eight CUDA cases. The exchange host suites passed 11 CTests for the GPU metadata backend and one for the CPU backend. The four metadata reference tests and all 27 GPU-exchange host Python tests passed with the Debug reference and ABI executables. The CPU exchange passed all 38 tests on the final run. Two earlier runs each had a TCP timeout in a different case. QuACK passed its host regression and skipped seven GPU cases. The H800 numerical results, traces and allocator peaks are pending. [H800 commands](#check-and-profile-forward-only-execution-on-h800)

### Buffer capacity options on the Mac

The worker profile changes were tested on an Apple M1 Max with 10 CPU cores, 32 GB of memory, arm64 macOS 15.6.1, Python 3.9.12 and CPU PyTorch 1.13.1. The meon changes used `as_lib` at `431c682` as their base and QuACK at `d57a58d`. From the meon root, the commands were

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -v \
    test_training_session.ConfigurationTests \
    test_delayed_backward.DelayedBackwardTests.test_example_reservations_reach_proxy_setup_independently \
    test_delayed_backward.SavedBufferTests
PYTHONPATH=tests/python "$py" -B -m unittest -q \
    test_delayed_backward test_dynamic_routing test_training_session test_benchmark_routing_worker
"$py" -B -m unittest discover -s tests/python -q
GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python \
    torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29966 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

All 12 focused tests passed. They exercise defaults and overrides in both `.args` files, the example's CLI, direct Python calls, and saved values and gradients during slot reuse and growth. The four affected modules passed 91 tests and skipped five. Full Python discovery passed 234 tests and skipped 15. The Debug native suite passed 49 tests and skipped eight CUDA tests. The distributed dense reference passed on both Gloo ranks. The H800 numerical and peak-memory runs with the updated profile are pending. [Two-node check](#three-layer-training-on-h800) · [Allocation and peak-memory commands](#compare-saved-forward-allocations-and-peak-memory)

### Saved-forward reservation on H800

The operator reported that the two-node run passed with `--backward-dx-use-forward-w1 --num-moe-layers=3 --num_iterations=3 --num_tokens=1024 --token_dimension=1024 --grouped-gemm-output-dimension=2048 --check`. This checks every layer's output, dX, dW1, dW2 and dScores against the independent dense reference over three updates. [Numerical check commands](#three-layer-training-on-h800)

The full-size captures ending in `run_meon2_3.nsys-rep` (reservation off) and `run_meon2_4.nsys-rep` (three slots) each cover the eight H800 GPUs on node 0 of a 16-rank job. Both runs selected native training control and completed five steps. Each trace contains 120 saves, three per GPU per step. Matching the H copy size by GPU, step and layer gave identical live row counts for all 120 saves, from 64,914 to 66,047. Even the largest route left 32,257 rows free in its slot.

| Node 0 measurement | Report 3, reservation off | Report 4, three slots |
| --- | ---: | ---: |
| Raw `cudaMalloc` calls inside `meon/forward/save_for_backward` | 62 | 0 |
| Raw calls inside the packed-X gather | 38 | 0 |
| Raw calls inside the H copy | No separate range | 0 |
| Raw calls before each worker's first step, summed over eight workers | 392 | 440 |
| Raw calls from the start of step 1 through the end of step 5, summed over eight workers | 118 | 56 |
| Median save per layer in step 1 | 3.731 ms | 1.281 ms |
| Median save per layer in steps 2–4 | 1.204 ms | 1.249 ms |
| Median of the slowest local rank's step time in steps 2–4 | 140.065 ms | 138.092 ms |

Report 4 recorded zero `meon/forward/allocate_saved_slot` ranges inside the saves. Every save used an available slot at its existing capacity. Both traces have one H device-to-device copy and one X gather kernel per save. Over steps 2–4 their median GPU times were 0.35 ms and 0.67 ms respectively in both runs. The save and step times in the table use host NVTX durations. Step 1 includes first-use allocations in the baseline, and step 5 includes teardown. The whole-step comparison has three observations per run.

After F3, the live rows in the three H/X pairs occupied 4.109–4.141 GiB per GPU across the 40 rank-steps in each trace. The three reserved pairs have 6.1875 GiB of capacity per GPU. Both full-size runs omitted `--report-peak-memory`, so per-rank PyTorch peak allocated and peak reserved bytes remain unmeasured. The paired commands enable this measurement before proxy initialization. [Full-size comparison commands](#compare-saved-forward-allocations-and-peak-memory)

Nsight Systems 2026.6.1 exported both captures on the Mac. From the meon root, run

```bash
report_dir=$(mktemp -d /private/tmp/meon-saved-forward-comparison.XXXXXX)
nsys="/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"
for id in 3 4; do
    "$nsys" export --type=sqlite --output="$report_dir/report$id.sqlite" \
        "$HOME"/Downloads/*run_meon2_"$id".nsys-rep || exit 1
    sqlite3 -readonly -header -column "$report_dir/report$id.sqlite" < scripts/saved_forward_allocations.sql || exit 1
done
```

### Saved-forward buffers on the Mac

The host was a MacBook Pro with an Apple M1 Max, 10 CPU cores, 32 GB unified memory and arm64 macOS 15.6.1. It ran Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. The proxy Debug build used mock transport with CUDA and verbs disabled. The meon base was `as_lib` at `b9a800a` and the compatible QuACK checkout was `main` at `d57a58d`.

From the meon root, the local test commands were

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
PYTHONPATH=tests/python "$py" -B -m unittest -v test_delayed_backward.SavedBufferTests
"$py" -B -m unittest discover -s tests/python -q
PYTHONPATH=tests/python "$py" -B -m unittest -q test_benchmark_routing_worker test_benchmark_metadata_backend \
    test_training_session test_delayed_backward test_backward_activation

cmake -S benchmarks/router_metadata_exchange -B build/exchange-cpu -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" \
    PYTHONDONTWRITEBYTECODE=1 "$py" -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
RME2_ABI_BIN="$PWD/build/exchange-host/test_native_abi" "$py" -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)

export GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29964 --module unittest -q \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29965 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29966 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

The meon Python suite passed 229 tests and skipped 15. All six focused saved-buffer tests passed. They include dense-autograd comparisons for dX, dW1, dW2 and dScores after intervening forwards, pointer reuse across two steps, growth with a live context, an empty overflow context and partial allocation failures. The final run of the five affected modules passed 110 tests and skipped five. The proxy passed 49 Debug tests and skipped eight CUDA tests. Each Gloo reference passed on both ranks. The CPU exchange passed its codec test and all 38 Python tests. The GPU exchange host build passed all 11 CTests, and its Python suite passed 25 tests and skipped two. The four metadata reference tests passed. QuACK passed its host layout test and skipped seven GPU cases.

### Native training control on the Mac

The host run used an Apple M1 Max, arm64 macOS 15.6.1, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. The 16-rank native regression used separate proxy instances, eight real loopback TCP connections and two POSIX shared-memory regions. It covered disagreement between otherwise matching pairs, rejected calls followed by retries, peer close, failed saves, transport-epoch mismatch and compatibility with the older shared-memory layout. It also reopened the same shared-memory regions after a disconnected peer aborted the session.

From the meon checkout, the verification commands were

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
ctest --test-dir build/mock -R '^test_(iteration_control|benchmark_routing|c_api)$' --output-on-failure
"$py" -B -m unittest discover -s tests/python -q

cmake -S benchmarks/router_metadata_exchange -B build/exchange-cpu -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-cpu -j4
ctest --test-dir build/exchange-cpu --output-on-failure
ROUTER_METADATA_BENCH_LIBRARY="$PWD/build/exchange-cpu/librouter_metadata_bench.dylib" \
    PYTHONDONTWRITEBYTECODE=1 "$py" -m unittest discover -s benchmarks/router_metadata_exchange -p test_benchmark.py -v
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
RME2_ABI_BIN="$PWD/build/exchange-host/test_native_abi" "$py" -B -m unittest discover -s benchmarks/router_metadata_exchange2 -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
    tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)

export GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29964 --module unittest -q \
    test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29965 --module unittest -q \
    test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29966 --module unittest -q \
    test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

The proxy passed 49 Debug native tests and skipped eight CUDA cases. The meon Python suite passed 221 tests and skipped 15. Each of the three distributed reference checks passed on both CPU ranks. The CPU exchange passed its codec test and 38 Python tests. The GPU exchange host build passed all 11 CTests, and its separate Python run passed 25 tests and skipped two. All four metadata reference tests passed. QuACK passed its host test and skipped seven GPU cases. Numerical validation and a latency comparison for the new voting path are pending on the two H800 nodes. [H800 correctness and memory commands](#three-layer-training-on-h800) · [Paired timing commands](#compare-native-and-gloo-training-control)

### Two-node H800 check and full-size profile

The operator reported that the three-step dense check passed on two H800 nodes in both W1 modes, with 1,024 tokens per GPU, model width 1,024 and intermediate width 2,048. The first run used the single-dash spelling `-backward-dx-use-forward-w1`. In meon `d9022df` this reaches the native parser and leaves the default packed-W1 mode active. The rerun used `--backward-dx-use-forward-w1` and exercised the shared-W1 path. [Two-node commands](#three-layer-training-on-h800)

The full-size Nsight Systems captures ending in `_ds_fused_run_meon2_1.nsys-rep` and `_ds_fused_run_meon2_2.nsys-rep` cover the eight H800s on node 0 of each 16-rank job, with 8,192 tokens per GPU and model width 7,168. The two captures record the single-dash and double-dash arguments respectively. Both logs record all five completed steps. Each GPU executed three forwards followed by three backwards per step, with one X gather per saved forward. In capture 1, every GPU launched one 448 MiB W1 repack in warmup and one in each of its 15 backwards. In capture 2, the W1 repack NVTX ranges and the corresponding CUDA copy kernels both had zero occurrences across all eight GPUs. The W1 flag was the only script argument in each capture. The checked-in launch profile supplies `--max_in_flight_chunks_per_qp=8`. The filenames mention four chunks per QP, but neither launch records a four-chunk override. [Launch profile](../config/two_node_torchrun.args)

| Measurement on node 0 | Packed W1 (capture 1) | Shared W1 (capture 2) |
| --- | ---: | ---: |
| Three forwards, from input generation to generation of the supplied gradient | 96.04 ms | 91.38 ms |
| Three backwards, from gradient generation through B1's final dX combine | 103.55 ms | 101.47 ms |
| Whole step, from input generation through the sixth parameter update | 201.95 ms | 197.62 ms |
| Total W1 repack kernel time per step | 2.06 ms | 0 ms |
| dX GEMM per layer | 7.754 ms | 7.746 ms |
| Forward activation capture per layer, including the compute-stream join | 1.21 ms | 1.21 ms |
| Packed-X gather per layer | 0.67 ms | 0.67 ms |
| Saved-H device-to-device copy per layer | 0.35 ms | 0.35 ms |

The first four rows are independent medians over eight ranks and steps 2–4. Per-layer rows use all 96 rank-layer observations in steps 2–5. Measurements use CUDA activity timestamps and the `meon/forward/save_for_backward` host range. The backward phase was 2.08 ms shorter with shared W1, close to the 2.06 ms previously spent repacking. Forward timing also varied between the two runs. On the final step, the median gap between B1's final dX and the first parameter update was 3.56 s in capture 1 and 1.37 s in capture 2. That gap includes proxy teardown. The six update kernels took about 2.06 ms in both runs.

The live H copy sizes match between captures for every rank, step and layer. At 7,168 BF16 X columns and 4,096 BF16 H columns per assignment, the three contexts together held a median **4.12 GiB of X and H per GPU** immediately after F3 (range 4.11–4.14 GiB across 40 rank-steps per run). Sharing forward W1 removes one reusable 448 MiB dX weight workspace per GPU. A full-size run with `--report-peak-memory` is still needed to measure the PyTorch allocator peak.

To inspect the recorded script arguments and count W1 copies on the Mac, export both captures with Nsight Systems 2026.6.1. The SQL counts the BF16 layout copy geometry at these dimensions for each GPU that ran kernels.

```bash
trace_dir=$(mktemp -d)
nsys="/Applications/NVIDIA Nsight Systems.app/Contents/MacOS/nsys"
for id in 1 2; do
    "$nsys" export --type sqlite --output="$trace_dir/stack$id.sqlite" \
        "$HOME"/Downloads/*_ds_fused_run_meon2_"$id".nsys-rep
    sqlite3 -header -column "$trace_dir/stack$id.sqlite" <<'SQL'
SELECT name, value FROM META_DATA_CAPTURE
WHERE name IN ('PROCESS_0:ARGUMENT_5', 'PROCESS_0:ARGUMENT_6') ORDER BY name;
SELECT k.deviceId,
       sum(s.value LIKE '%direct_copy_kernel_cuda%c10::BFloat16%'
           AND k.gridX = 458752 AND k.gridY = 1 AND k.gridZ = 1
           AND k.blockX = 128 AND k.blockY = 1 AND k.blockZ = 1) AS w1_copies
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON s.id = k.demangledName
GROUP BY k.deviceId ORDER BY k.deviceId;
SQL
done
```

### Delayed backward on the Mac

The local validation used an Apple M1 Max with 32 GB of unified memory, arm64 macOS 15.6.1, Apple Clang 14.0.3, CMake 3.25.3, Python 3.9.12 and CPU PyTorch 1.13.1. Both native builds used Debug assertions. The proxy build used host-backed mock transport with CUDA and verbs disabled. From the meon root, the commands were

```bash
export QUACK_ROOT=/Users/zhuhao/Desktop/SJTU_Intern/code/quack_for_communication_overlap
export OMP_NUM_THREADS=1
py=/Users/zhuhao/opt/anaconda3/bin/python3
cmake -S . -B build/mock -DCMAKE_BUILD_TYPE=Debug
cmake --build build/mock -j4
ctest --test-dir build/mock --output-on-failure
cmake -S benchmarks/router_metadata_exchange2 -B build/exchange-host -DRME2_HOST_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/exchange-host -j4
ctest --test-dir build/exchange-host --output-on-failure
"$py" -B -m unittest discover -s tests/python -q
"$py" -B -m unittest discover -s metadata -p test_metadata_cute.py -q
(cd "$QUACK_ROOT" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -B -m pytest --noconftest -p no:cacheprovider -q \
  tests/test_hopper_dx_layout.py tests/test_hopper_backward_gather.py)

export GLOO_SOCKET_IFNAME=lo0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests/python
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29964 --module unittest -v \
  test_backward_activation.BackwardActivationTests.test_input_gradient_reference_across_gloo_ranks
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29965 --module unittest -v \
  test_training_session.ScoreGradientTests.test_scores_return_to_original_slots_across_gloo
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29966 --module unittest -v \
  test_delayed_backward.DelayedBackwardTests.test_sharded_reference_matches_a_single_composed_autograd_graph
```

The native suite passed 49 tests and skipped eight CUDA cases. All 11 exchange tests and four metadata tests passed. The meon Python suite passed 217 of 232 tests, with 15 skips. All three separate Gloo runs passed on both ranks. The QuACK suite passed its host test and skipped seven Hopper cases.

The native routing regression executes two training steps on the same eight local mock proxies, poisons the original exchange records and checks the saved pooled rows, received gradient payloads and both reconstructed combine maps. Its forward-only variant drops the middle context. The reverse-RDMA test covers three column groups, including an empty route and a partial final group. Python tests cover both W1 layouts, omitted preactivation stores, weight versions, reverse autograd, and score slots sharing a destination. The example's distributed dense reference also matched a single composed PyTorch graph on the two Gloo ranks. [H800 validation results](#two-node-h800-check-and-full-size-profile)

### Earlier forward-packed score checks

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
