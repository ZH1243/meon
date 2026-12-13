# GPU router metadata exchange, one or two nodes

Run the examples below from `benchmarks/router_metadata_exchange2`. Each local
worker owns one GPU. One node uses the local CuTe module and CUDA IPC across
eight GPUs. Two nodes load the shared [metadata kernels](../../metadata/README.md)
and add GPUDirect RDMA. Both modes gather local rows by default. Match the
options across ranks. `python3 benchmark.py --help` lists the complete CLI.

To run the metadata graph and receiver inside meon with fresh routes and the
real payload buffers, pass `--benchmark-metadata-exchange` on all ranks.
The [single-node H800 examples](../../docs/python-library.md#single-node-h800)
use eight CUDA IPC records, the shared metadata kernels and local staging.
Two-node runs add RDMA transport. Add `--weighted-contributions` on all ranks for
normalized FP32 routing weights. The runtime reports exchange/staging and installation
separately. [Runtime launch and weighted numerical check](../../docs/development.md#benchmark-metadata-backend)

Meon's one- and two-node embedding supports 64, 128 or 256 global experts and K of 4, 8 or 16. The standalone exchange driver uses the original 128/top-8 shape. The embedded single-node path and nondefault two-node shapes use `rme2_create_with_geometry`. The legacy single-node benchmark retains its index-only format. Agree on it across all ranks before exporting IPC or RDMA buffers. Expert records contain one normalized offset per local expert and a final end offset. Four or eight local experts use a 64-byte header. Sixteen use a 96-byte header and 32 use a 160-byte header. Each index, weight or slot array has capacity `T*K`. The directory follows the expert header width and, on two nodes, ends with the original 64-byte x3/x4 header. For nondefault shapes, bits 8–15 of the expert record version specify the local expert count and bits 16–23 specify K. The original 128/top-8 wire format and all existing ABI 15 entry points remain unchanged.

In the default two-node weighted mode the embedding passes the original top-8 weight tensor and an
expert-major output tensor to `rme2_create_weighted`. The final metadata kernel
places each weight at its expert row's position. The expert record uses version 3
and carries a 64-byte header, its live int32 indices, then the same number of
FP32 weights. This adds four bytes per live assignment on IPC and RDMA. Both
peers must select the same mode. Unweighted expert records and x3/x4 records
use version 2.


The meon training API selects version 4 expert records. Each contains the existing header, live int32 indices, FP32 weights, and one uint8 original top-k slot per assignment. Record bases stay word aligned. The RDMA write sends exactly the live bytes, including the unpadded slot tail. Local receiver blocks and incoming RDMA publish the slot list with the corresponding host record. The ordinary weighted and unweighted benchmarks retain their existing record formats.

## Device index views for up-GEMM

Pass `--device-indices` on both nodes to expose all 16 source index lists on
each destination GPU. The eight local lists alias the index values following
their IPC record headers. The destination allocates a separate GPU receive
region for the eight remote lists because its IPC arena also holds outgoing
records that the NIC may still be reading. Each nonempty remote list adds
one RDMA write of its valid int32 values, ordered on the same QP before the
host record and its completion notification. The CPU scheduler retains the
full pinned records. The remote x3/x4 route still goes to pinned memory.

The device pointers stay at fixed addresses across iterations. A successful
exchange wait covers the local producers, remote completions and GPUDirect
visibility on the owning GPU. Each valid prefix matches the host view. Drain
all GPU readers before the next iteration's exchange writes to these slots.
At 20,480 tokens the additional registered receive allocation is 5 MiB per
rank. `rdma_sent_bytes` and `rdma_received_bytes` include the extra four
bytes per remote assignment. Use `--verify all` to compare all live device
values to the independent route reference.

With `--weighted-contributions`, the embedded meon worker negotiates direct
weight slots across all ranks before registration. The local receiver kernel
stores the FP32 weights from each IPC record in a fixed per-source GPU slot
while copying the same record to pinned memory. For each nonempty remote
source, the NIC also writes the live weights into a registered GPU slot.
Both GPU writes precede the host write-with-immediate on the same QP and
share its completion and GPU visibility check. The pinned records remain
available to CPU scatter. This adds four RDMA bytes per remote assignment
beyond direct indices, with one registered and one local GPU weight slot
per same-index source pair. At 8,192 tokens the weight slots occupy 4 MiB
per GPU, of which 2 MiB is registered for remote writes.

## Receiver-kernel D2H (two nodes, opt-in)

Add **`--receiver-kernel` on both nodes** to perform all local metadata readback
with a destination-GPU kernel writing mapped pinned host memory. It copies the
1,088-byte directory and all eight local-source expert records, **including self**.
There are no CPU-submitted directory or payload D2H copies in this mode. The
nonreceiver path remains available by omitting the flag. Update Python and rebuild
the native library on both machines for **ABI 15 / JSON schema 16**. Standalone
benchmark runs use wire format 2.

Each source exchange CTA publishes an aligned 64-bit epoch in the destination's
GPU arena after all its writers system-fence and synchronize. There are 17 flags
and receiver CTAs: 16 expert-directory entries and the outgoing x3/x4 header.
Each 256-thread CTA acquires its entry's epoch, validates its header and writes its
directory entry. The eight local-destination CTAs also copy their record header
and valid index prefix, including empty headers and the self record. Remote-destination
CTAs copy only directory headers: outgoing payloads remain in the registered GPU
arena for GPUDirect RDMA. The pinned incoming RDMA bank, x3/x4 receive record and
unused payload tails are untouched.

When embedded in meon, the receiver can also copy this rank's own outgoing route.
Extra blocks in the same launch write the node offsets, the valid x3 and x4
prefixes for both nodes, and the full top-k R into a process-local pinned buffer.
The CPU can read these arrays after a successful wait for the matching epoch.
The optional ABI 15 entry point `rme2_benchmark_route_views` collects them with
the 16 expert-list views in global-rank order and the remote same-index x3/x4.
It fills the caller's meon descriptors under one lock. The exchange owns the
underlying arrays through the next submission or destruction.
Meon can retain read-only views of x3, x4 and R through the payload iteration.
It retires those views before the next submission reuses the buffer. At 20,480 tokens
the unweighted snapshot reserves 860,192 bytes per rank. A weighted snapshot
also stores the eight original FP32 weights per token, adding 655,360 bytes at
that size. The snapshot uses local GPU-to-host traffic within the receiver event.
The standalone benchmark runs with the snapshot disabled.

With a captured staging graph and source snapshot, an embedding can call
`rme2_wait_metadata(proxy, epoch)` immediately after submission. This optional
ABI 15 call waits for the host records and owner-GPU index writes. It opens
`rme2_benchmark_route_views` and `rme2_source_snapshot_view` for the submitted
1-based epoch, so route installation can overlap the local staging gather.
An embedding using `rme2_wait_metadata_local_staging` also receives the
local-node x4 slice and the CUDA event recorded after that epoch's gather.
It can prepare copies immediately and read the staged tokens once the event
completes. Retire both the borrowed slice and the event's readers before the
next submit. The embedding still collects the full `rme2_wait` result before
reusing inputs or disconnecting. Per-source
`rme2_view` and `rme2_x3_x4_view` also use the full wait. The embedding
retains each borrowed route until its payload readers retire.

For a two-node split epoch, `rme2_submit_with_local_forwarding` accepts the
payload handle and its native request and last-error functions. When
`rme2_supports_initial_local_forwarding()` returns 1 and every payload rank has
reserved its compute and forwarding resources, exchange epoch 1 can deliver
the callback for payload iteration 0. Later exchange epochs remain consecutive.
After installing the metadata, the exchange worker wakes the metadata waiter
and calls the payload with the local packed x4 slice and recorded staging event.
The batched route-view call confirms that the request finished before the
embedding installs the route. A successful full wait also confirms completion.
Keep the payload handle and both libraries alive through that boundary. On
failure, `rme2_abort` joins the worker before payload teardown. Retire readers
on every rank before the next exchange reuses the snapshot or event.

An embedding can call `rme2_enable_metadata_handoff_trace(proxy)` once before
the first submit. The exchange worker marks publication of each metadata-ready
epoch. The caller marks entry and successful return of either metadata wait.
The NVTX payload is the exchange epoch minus one, matching Meon's forwarding
request. Meon's `--trace-up-launch` enables these marks during setup when the
split handoff and the optional ABI 15 symbol are available. [Capture and analysis](../../docs/development.md#tracing-the-nvlink-forwarding-handoff-after-h800-report-66)

Flags live beyond the registered wire arena, use separate 64-byte slots and are
never reset between iterations. The existing all-rank consumption barrier protects
reuse. Setup checks mapped-host access and native P2P atomic support for every
local GPU pair. Kernel polling has a nominal clock-derived timeout, capped at one
hour; stale or malformed records cause an error rather than installation.

```text
GPU work stream: metadata -> outbound exchange -> exchange-end -> wait receiver-end -> gather
                                                    |
receiver stream:                       wait exchange-end -> wait/copy records -> receiver-end
other GPUs:      metadata --------> exchange/store + release record epochs
CPU worker:      all-producer gate -> wait receiver-end -> install / post and progress RDMA
```

By default the receiver starts after **only its own GPU's outbound exchange**,
without a CPU round trip or all-source readiness barrier. It can overlap late
exchange kernels on other GPUs. `--receiver-overlap-exchange` instead gates it on
the local exchange start, permitting same-GPU overlap as described below. This is
a whole-record pipeline; each record must be published before it is copied.

**Local staging always waits for receiver completion in receiver mode.** This is
a CUDA stream-event dependency, with no CPU round trip to launch the gather.
`--local-staging-after-d2h` remains accepted but is redundant in this mode.
`--skip-local-staging` still omits the gather. `--d2h-after-local-staging` is rejected
because it conflicts with the receiver-first ordering. Eager, Python graph and
native metadata launch, with or without direct x3/x4 output, remain supported.
All ranks must use identical options.

CPU installation waits for the receiver event before reading its mapped stores.
Outgoing RDMA now waits for the receiver's directory **and** the existing
all-producer completion gate. Thus removing D2H submissions may trade off against
later outgoing RDMA submission; compare end-to-end latency on the target hardware.
Gather may overlap subsequent RDMA progress.

Timing and volume fields:

- `receiver_gpu_ms`: receiver CUDA-event span, including arrival polling, scheduling
  and all host stores. Excludes waiting for the selected exchange-start/end gate.
  It is not pure copy time and is not additive with exchange time in overlap mode.
- `receiver_wait_ms`: CPU-observed residual wait after the all-producer completion
  gate, before RDMA posting. Replaces the old `receiver_tail_ms` (after self DMA),
  which no longer applies.
- `receiver_copy_bytes`: 1,088 directory bytes plus all eight valid local record
  sizes, including each 64-byte record header. This counter covers exchange
  records and excludes the optional process-local outgoing route.
- `header_bytes`, `payload_copy_bytes`, `headers_d2h_ms`, `payload_d2h_ms`,
  `payload_submit_ms`, `payload_event_record_ms`, `payload_completion_ms` and
  `payload_other_ms`: zero in receiver mode. `payload_checks_ms` still measures
  CPU structural checks and does not represent a D2H stage.

Boundary/all verification checks these byte counters and zero D2H timers against
the reference. Compare `end_to_end_ms` as well as the receiver span.

Build and check on a Hopper node (the isolated CUDA test needs eight GPUs but no
NIC or second node):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DRME2_REQUIRE_RDMA=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`receiver_kernel_cuda` exercises both exchange-end and exchange-start receiver
gates, actual peer stores/acquires, delayed producers,
reused epochs, both node banks, weighted records and source snapshots, empty/full/changing records, untouched host guards,
invalid counts, bounded waits for missing producers, and a downstream GPU consumer
ordered after receiver completion without CPU synchronization. It skips without eight
compatible GPUs. This local CUDA test does not replace the cross-process/RDMA test:

```bash
# Run concurrently on node 0 and node 1, respectively:
bash run_two_node_gpu_checks.sh 0 --native-metadata-launch --receiver-kernel --direct-x3-x4-output
bash run_two_node_gpu_checks.sh 1 --native-metadata-launch --receiver-kernel --direct-x3-x4-output
```

For the requested measurement, on node 0:

```bash
bash ./run_node0_torchrun.sh \
  --tokens 20480 --warmup 20 --iterations 200 \
  --route-pattern affine --verify boundaries \
  --native-metadata-launch --skip-index-validation \
  --metadata-launch-barrier --direct-x3-x4-output --receiver-kernel \
  --output results/receiver_kernel_two_node.json
```

Run the identical options with `run_node1_torchrun.sh` on node 1. For a matched
baseline omit `--receiver-kernel` on both nodes and choose a different output file.
Retain local staging in both runs, or add `--skip-local-staging` to both for a
metadata-only comparison. GPU compilation, correctness and performance must be
checked remotely; host-only tests on macOS do not validate CUDA execution.

### Overlap the receiver with its own GPU's exchange

Add **`--receiver-overlap-exchange` together with `--receiver-kernel` on both nodes**.
The receiver stream waits on the existing exchange **start** event, recorded after
metadata processing, instead of its end event. Outbound exchange is submitted
first; receiver submission follows on its separate nonblocking stream. Both are
then eligible to run after the same metadata dependency. Optional metadata
completion barriers still precede that dependency in every launch mode.

```text
work stream:     metadata -> exchange-start -> exchange -> exchange-end -> wait receiver-end -> gather
                                  |
receiver stream:                  +-> receiver-begin -> receiver -> receiver-end
```

CUDA may serialize these kernels: the option permits concurrency, not identical
start times or guaranteed overlap. Setup requires `concurrentKernels` support;
the receiver uses 17 CTAs, and existing system-scope epoch handshakes,
bounded GPU waits and CPU/RDMA completion checks are retained. If a run times out
under forced serialization or instrumentation, use the exchange-end baseline by
omitting this flag. A timeout is an error, not a valid timing sample.

Gather waits for receiver completion in both runs automatically;
`--local-staging-after-d2h` is optional and redundant with `--receiver-kernel`.
CPU installation, outgoing RDMA and next-iteration reuse retain their readiness
checks. Exchange and receiver are both drained before buffers can be reused.

```bash
# Node 0; use run_node1_torchrun.sh with identical arguments on node 1.
bash ./run_node0_torchrun.sh \
  --tokens 20480 --warmup 20 --iterations 200 \
  --route-pattern affine --verify boundaries \
  --native-metadata-launch --skip-index-validation \
  --metadata-launch-barrier --direct-x3-x4-output \
  --receiver-kernel --receiver-overlap-exchange \
  --output results/receiver_overlap_two_node.json
```

For a matched baseline omit **only** `--receiver-overlap-exchange` and select a
different output file. `receiver_gpu_ms` is still measured between the receiver's
own events, but can now overlap the **local** `exchange_gpu_ms`; do not add them.
JSON records `receiver_overlap_exchange` and `receiver_start_gate` explicitly.
Use end-to-end latency and a GPU timeline to evaluate actual overlap. Kernel and
wire layouts are unchanged; this mode works with eager, Python graph, native graph,
direct x3/x4 output, and optional local staging just like the receiver baseline.

For distributed correctness, run concurrently on the two machines:

```bash
bash run_two_node_gpu_checks.sh 0 --native-metadata-launch --receiver-kernel --receiver-overlap-exchange --direct-x3-x4-output
bash run_two_node_gpu_checks.sh 1 --native-metadata-launch --receiver-kernel --receiver-overlap-exchange --direct-x3-x4-output
```

Omit `--native-metadata-launch` to exercise both Python eager and graph submission.
The isolated CUDA test also covers both gates, delayed local outbound work,
changing epochs/lengths and explicit send-plus-receiver draining before reuse.

The default single-node mode runs **eight torchrun Python processes on one Linux Hopper node**.
Each process owns one GPU and loads `librouter_metadata_exchange2.so`. That library
owns a C++ proxy thread. Python generates fresh routes and launches seven CuTe DSL
metadata kernels; a CUDA C++ kernel writes destination-specific metadata directly
into CUDA-IPC-mapped peer GPU buffers. Each receiver proxy reads the results into
persistent pinned memory and installs pointer/count views of that memory.
After the GPU exchange kernel, a CuTe gather rebuilds the local token staging
buffer each iteration, overlapping CPU metadata readback/communication when possible.

This is an isolated **benchmark-specific proxy**, not the production `Proxy` class
or `librdma_cpu_proxy.so`. The production class currently generates/exchanges
metadata internally during initialization, owns vector-backed records, and rejects
reinstallation. This experiment implements the proposed replacement data path and
production routing/index conventions without changing those APIs. Host tests compare
the new reference and installed views against the actual production `RouterRouting`
CPU implementation. It does not measure inter-GPU token payload dispatch, GEMMs,
GPU `A_idx`/scheduler construction, local `x3/x4` CPU installation, or combine.
In single-node mode the completion endpoint is **all eight source expert tables
installed at the CPU proxy and local token staging complete**. Two-node mode also
exchanges remote `x3/x4`, as below.

## Local token staging (default)

Both one- and two-node modes now include the existing CuTe `LocalStagingPlan`
from `metadata/metadata_cute.py`. Each process owns reusable
source/destination BF16 tensors `[tokens, token_dimension]`; `--token-dimension`
defaults to 4096. At T=20,480 these add 160 MiB each (320 MiB total per GPU),
outside the registered metadata arenas. The vectorized 128-bit gather is used
for aligned rows; odd widths such as 7 select its existing byte-copy fallback.

The gather reads the current local-node slice directly on the GPU:

```text
begin = node_offsets[node]
rows  = node_offsets[node + 1] - begin
staging[row, :] = input_tokens[x3[begin + row], :],  0 <= row < rows
```

No row count is copied to the host before the gather. The slice can grow, shrink
or become empty between iterations; the unused destination tail is untouched.
Synthetic activation bit patterns change with rank, row, column and iteration.
Activation refresh, allocations, compilation, graph capture/upload and verification
are outside timing, just like route generation. The gather itself is timed.

The stream/progress ordering is:

```text
GPU work stream: seven metadata kernels -> exchange -> exchange-ready event
                                                        -> local gather -> staging-done event
CPU worker:                    wait for exchange-ready -> publish/wait local producers
                                                        -> header D2H -> local payload D2H + RDMA
                                                        -> install metadata / drain sends
                                                        -> wait for remaining staging tail -> return
```

Exchange readiness is recorded **before** the gather, so CPU publication,
readback on separate CUDA streams, and RDMA do not wait for staging completion
by default.
The gather uses separate activation buffers and reads this source's local `x3`;
it needs no incoming remote metadata. There is no device-wide synchronization
inside timing. Hardware overlap is permitted, not guaranteed: gather traffic may
contend with D2H/RDMA for GPU memory bandwidth. The consumption barrier protects
both metadata and staging inputs/outputs from premature reuse.

The gather is captured as a **separate single-kernel CUDA graph**, launched by
native code after exchange in every mode. `--mode eager/graph` continues to
select how the seven metadata kernels are submitted; `--native-metadata-launch`
moves their graph launch to the native worker. The staging graph is never included
inside the metadata graph or inside the exchange GPU timer.

`local_staging_gpu_ms` measures the gather's CUDA event span.
`local_staging_wait_ms` measures only the residual CPU wait after metadata work
finishes (including completion-query overhead). `native_ms` and `end_to_end_ms`
now require **both metadata completion and staging completion**. Do not add the
gather GPU duration to the D2H/RDMA spans. JSON schema 16 records the selected
staging workload and expanded completion endpoint.

Use `--skip-local-staging` on all ranks for the metadata-only baseline; this omits
activation allocations/refresh and the gather, and reports all staging timings
as zero. Existing commands enable staging automatically. Update Python files and
rebuild the native library on both nodes for **ABI 15** before running.

To serialize gather and D2H, add **`--d2h-after-local-staging` on all ranks**.
The worker publishes exchange completion as usual, waits for all local producers,
then waits for **its own GPU's staging-done event** before submitting header D2H.
Payload D2H follows header readback as usual. This is not an all-GPU staging
barrier. No header/payload D2H on that GPU overlaps its gather; other GPUs may
still be gathering. Outgoing RDMA is also delayed because record lengths come
from the header readback; incoming RDMA into pinned host memory is not gated.

The additional `staging_before_d2h_wait_ms` metric (terminal row **Local staging
wait before D2H (wall)**) excludes the preceding producer wait and is outside
both D2H timers, but inside native/end-to-end time. It may be near zero if gather
finishes during the producer wait. The existing residual staging wait still
measures the final completion query. Without the flag, the new metric is zero
and the existing overlap behavior is preserved. Combining the flag with
`--skip-local-staging` is rejected.

For a matched two-node comparison, run your existing command on both nodes with
and without this flag; keep the launch barrier, token dimension, validation,
warmup and iteration settings identical. For example, on node 0:

```bash
bash ./run_node0_torchrun.sh \
  --tokens 20480 --warmup 20 --iterations 200 \
  --route-pattern affine --verify boundaries \
  --native-metadata-launch --skip-index-validation \
  --d2h-after-local-staging
```

On node 1 use `run_node1_torchrun.sh` with the same arguments. Rebuild the library
on both nodes for ABI 15. JSON schema 16 records the option and new timing field.
The option also works with Python eager/graph launch and single-node readback.
In single-node per-source mode the gate starts when the first producer is ready;
publication continues while waiting, and the all-source readiness observation
span includes this gate.

To reverse the order, use **`--local-staging-after-d2h` on all ranks** instead:

```text
GPU work:    metadata -> exchange -> (defer gather)
CPU worker:  publish/wait producers -> header D2H -> payload D2H completion
                                                       -> launch gather
                                    -> RDMA submissions/progress -> finish metadata
                                                                 -> drain gather tail
```

In two-node mode RDMA submissions still start after header readback while payload
D2H is in flight. As soon as the CPU observes payload D2H completion, it launches
the gather on the original work stream, before local CPU installation, and resumes
RDMA progress. Thus gather cannot overlap this GPU's header/payload D2H, but it
may overlap remaining RDMA. It does not wait for remote metadata installation or
all sends to finish. This is a local ordering constraint, not a global barrier;
other GPUs can still be copying. Single-node batched readback launches gather
before CPU installation; per-source readback launches it after all source copies
and their installations finish.

`local_staging_gpu_ms` still measures only the gather event span.
`local_staging_wait_ms` captures any gather tail after metadata work, and
`staging_before_d2h_wait_ms` is zero in this mode. Graph launch overhead remains
inside native/end-to-end time, outside the D2H timers. Completion still requires
both metadata and staging. The two ordering flags are mutually exclusive and
both require local staging enabled. With neither flag, overlap remains the default.

For the reverse-order experiment, replace `--d2h-after-local-staging` in your
command with `--local-staging-after-d2h`, keeping all other settings identical.
Update Python and rebuild the library on both nodes for ABI 15.

## Direct x3/x4 output for RDMA

Add **`--direct-x3-x4-output` on both nodes** to write the outgoing remote-node
x3/x4 payload in metadata kernel 4 (`build_node_indices`). The default retains
the exchange-kernel packing path for comparison. This option is two-node only,
works with eager, graph, and native metadata launch, and is independent of the
local staging ordering options (including `--skip-local-staging`).

The producer uses node offsets from kernel 3 to store token IDs and masks in the
proxy's own registered GPU arena:

```text
[64-byte header, written later by exchange][N int32 token IDs][N uint8 masks]
```

The token/mask values are stored while already available in kernel 4. Canonical
x3/x4 arrays are still populated for kernels 5/7, local gather and verification.
Thus this removes the later payload reread/copy, but still writes a second copy
of the remote slice. The exchange kernel skips only the x3/x4 payload loop;
expert metadata exchange, record/directory header generation and completion
publication remain. There are still seven processing kernels, one exchange
kernel, and nine RDMA records on the same connection. Wire format and byte counts
are unchanged; empty slices send only a header.

The borrowed pointer is configured once before capture, and each captured launch
uses the same allocation. The masks start at `payload + 4*N`, calculated on GPU
each iteration; no CPU length readback is added. Each producing thread uses a
[system-scope fence](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_arch.html#cutlass.cute.arch.fence_acq_rel_sys)
after its direct stores. Existing stream ordering, producer completion, RDMA
completion and iteration barriers protect visibility and buffer reuse.

The extra producer stores/fence are included in **Seven metadata kernels (GPU)**.
The exchange row is renamed **GPU exchange / x3/x4 header (GPU)** in this mode.
Compare their combined per-sample duration and end-to-end time; a reduction in
exchange time alone is not a net speedup. JSON schema 16 records the producer
choice and CLI flag. Rebuild on both nodes for **ABI 15**, and also update
`metadata/metadata_cute.py`.

For your D2H-before-gather experiment, on node 0:

```bash
bash ./run_node0_torchrun.sh \
  --tokens 20480 --warmup 20 --iterations 200 \
  --route-pattern affine --verify boundaries \
  --native-metadata-launch --skip-index-validation \
  --metadata-launch-barrier --local-staging-after-d2h \
  --direct-x3-x4-output
```

Use `run_node1_torchrun.sh` with identical arguments on node 1. Omit only the
new flag for the matched baseline.

Remote validation:

```bash
# One GPU on either Hopper node: checks direct output BEFORE exchange can copy.
python check_direct_x3_x4_gpu.py
# Run concurrently on the two nodes with ranks 0 and 1 respectively:
bash run_two_node_gpu_checks.sh 0 --native-metadata-launch --direct-x3-x4-output
bash run_two_node_gpu_checks.sh 1 --native-metadata-launch --direct-x3-x4-output
```

The isolated producer check validates both node slices, partial chunks, changing
mask addresses, empty/full payloads, canonical outputs, and byte guards under
eager and graph launch. The distributed checks validate received records against
the CPU reference; their default suite also includes a direct-output case.

## Two-node exchange (ABI 15)

The benchmark also supports **two Linux Hopper nodes, eight GPUs each**, keeping
128 experts and top-8, hence **eight experts per GPU**. It reuses the existing
seven-kernel `metadata/metadata_cute.py` implementation.
Both nodes generate fresh, independently seeded routes every iteration. Source
identity is global rank; mask ordering and the direct-input exception use the
original source's local GPU index. Seeds are
`(seed + global_rank + 16*(iteration-1)) mod 2^64`.

Two-node mode exchanges **expert tables plus the same-index remote source's
`x3/x4` slice every iteration**, enabled by default with no additional flag.
This matches the production test's `x3/x4` source/destination convention while
using GPU-to-host RDMA instead of its initialization-time TCP exchange. Update
Python and rebuild the library on **both nodes**: ABI 15 / wire format 2 is not
compatible with older benchmark binaries. Existing benchmark commands still work,
but their end-to-end timings now include `x3/x4` packing, transfer and installation
and, by default, local token staging completion.

Build on **both remote machines**, from this benchmark directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DRME2_REQUIRE_RDMA=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Use the same Python files and rebuilt shared library on both nodes. Requirements
in addition to the single-node CUDA/CuTe environment: libibverbs/rdma-core headers
and library, a working GPU-memory registration path (the `ibv_reg_mr` CUDA pointer
path, typically `nvidia-peermem`), a compatible NIC/GPU PCIe topology, and enough
locked-memory allowance for the registered arenas. There is no CPU staging or TCP
payload fallback and no DMA-BUF registration backend in this implementation.
`RME2_REQUIRE_RDMA=ON` fails configuration without verbs; otherwise a CUDA build
can still run single-node mode and rejects two-node use without verbs support.

For an initial full-content check, run the corresponding command on each node:

```bash
# Node 0
bash ./run_node0_torchrun.sh --tokens 257 --warmup 1 --iterations 6 \
  --route-pattern cycle --verify all
# Node 1
bash ./run_node1_torchrun.sh --tokens 257 --warmup 1 --iterations 6 \
  --route-pattern cycle --verify all
```

The scripts default to rendezvous `28.59.80.49:29520`. Set `MASTER_ADDR` and
`MASTER_PORT` consistently if needed. The default NIC map matches the production
scripts: `mlx5_bond_1,mlx5_bond_4,mlx5_bond_3,mlx5_bond_2,mlx5_bond_7,mlx5_bond_6,mlx5_bond_8,mlx5_bond_5`.
Override `RDMA_DEVICE_MAP` or `--rdma-device-map` with eight names indexed by local
CUDA ordinal, or one NIC name for all proxies. `--rdma-port` defaults to 1 and
`--rdma-gid-index` to 3; use -1 for InfiniBand LID routing. The RC connection uses
MTU 4096 and the production path's RoCE hop-limit/retry settings. Check these
against the target fabric. CPU core maps and NIC maps may differ between nodes;
workload and protocol options must match. Keep all eight GPUs visible to every
local worker, as in single-node mode. Only global rank 0 writes the result JSON.

After correctness checks, omit the small-workload arguments for the default
20,480-token run. Eager, graph, `--native-metadata-launch`, and the two optional
node-local metadata barriers work in two-node mode. For example, pass on both nodes:

```bash
--native-metadata-launch --metadata-launch-barrier \
  --skip-index-validation --warmup 20 --iterations 200
```

This first two-node path uses the all-local-senders readiness gate. It explicitly
rejects `--per-source-readback` and `--batch-payload-copy`; those optimizations
remain available in single-node mode.

### Two-node data path and lifetime

The steps below describe the CPU-D2H baseline. With `--receiver-kernel`, the
receiver supplies the directory and all eight local records, gather waits on its
event, and CPU installation/RDMA posting wait for it as described above.

1. Each receiver/relay owns a dedicated CUDA IPC arena and a persistent pinned
   host arena. Both are registered once with verbs. The HBM arena has two banks
   of eight source slots: one bank per destination node. Each record contains a
   64-byte header followed by capacity for `T*8` int32 indices. An additional
   `x3/x4` record holds a 64-byte header and capacity for `T` int32 token IDs plus
   `T` uint8 masks. A separate 1,088-byte directory duplicates all 17 headers for
   one small D2H transfer. At T=20,480, each proxy reserves approximately 10.1 MiB
   each of HBM and pinned host records.
2. After the seven metadata kernels, 16 CTAs (one per global destination) write
   both destination-node slices into the appropriate local relay GPU. All payloads,
   including relay-self slices, enter the registered arena. Records preserve original
   source identity, destination, full 64-bit iteration, and nine normalized offsets.
   The same-index remote CTA also packs its own source's remote-node `x3/x4`
   slice into its registered local arena; it does not collect other sources'
   `x3/x4`. For source node `n`, the slice is
   `[node_offsets[1-n], node_offsets[2-n])`. The packed record contains its header,
   then the valid int32 `x3` entries, then the valid uint8 `x4` masks. No additional
   packing kernel is launched. With `--direct-x3-x4-output`, kernel 4 writes the
   payload instead and this CTA only writes its headers. Every writer system-fences its writes before its
   exchange-completion event. The local staging gather follows that event on the
   same GPU stream and can overlap the subsequent CPU/D2H/RDMA work.
3. CPU proxies publish producer event completion through **node-local** shared
   counters. Each relay waits for all eight local producers. GPU registration enables
   `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`; NIC reads are posted only after producer
   completion and directory readback. The relay's own event alone is insufficient.
4. Each relay validates the directory, queues eight exact-size local D2H payload
   copies, and posts nine signaled RDMA Writes With Immediate on one same-index
   RC connection: eight expert records and one `x3/x4` record. Each RDMA source is
   the relay's HBM record and each destination
   is the remote proxy's final pinned record. There is no sender CPU payload copy,
   extra GPU packing pass, or receiver CPU payload copy. Empty lists still transfer
   a header and produce a receive completion.
5. The worker polls CUDA and RDMA completions together. Local D2H completion
   permits installation of the eight local-source views. Each successful RDMA
   receive completion permits identity/epoch/length validation and installation
   of that original remote source's view. Immediate tags 0..7 identify expert
   sources; tag 8 identifies `x3/x4`. Its receive installs borrowed pointers to the
   final pinned token IDs/masks and their count. Nine receive WQEs are preposted;
   credits are replenished during timing. CQ polling uses a fixed-size stack buffer.
6. `wait()` returns after **all 16 source expert tables and the remote same-index
   `x3/x4` slice are installed, all nine outgoing sends complete, and local token
   staging finishes** (unless `--skip-local-staging`).
   Empty `x3/x4` slices still send a header and require a completion.
   The outer all-16-rank consumption barrier protects
   record reuse, including verification. There is one iteration in flight. Setup,
   route/activation generation, graph compilation, verification, and outer barriers remain outside
   end-to-end timing. Optional native barriers synchronize only the eight workers
   on each node and remain timed.

The global rank mapping is `node * 8 + local_gpu`; torchrun rank groups determine
node identity, so the two machines may report the same container hostname.
Gloo exchanges IPC handles and
QP/MR descriptors during setup, then provides iteration boundaries and reporting;
no expert or `x3/x4` payload uses Gloo. IPC mappings and shared-memory counters stay
local to each node. Normal shutdown stops workers, closes every IPC import,
collectively waits, destroys QPs/deregisters MRs, and frees their arenas. A local
worker failure publishes node-local abort; cross-node failures surface through
CQ errors, bounded native/Gloo waits, and torchrun termination. There is no recovery
of an in-flight failed iteration.

The endpoint is **expert tables and remote `x3/x4` installed at benchmark CPU
proxies, plus local staging completion**. The received `x3/x4` view is not wired
into production token dispatch. Local `x3/x4` CPU installation, GPU `A_idx`,
scheduler reconstruction, inter-GPU token movement, GEMM, and combine remain excluded.
This does not change the production proxy or its initialization-only metadata API.

### Two-node timing and remote validation

JSON schema 16 reports `rdma_post_ms` (record checks and write submissions),
`rdma_poll_ms` (time inside CQ polling), `rdma_post_recv_ms` (credit reposting), and
`rdma_work_complete_ms` (span from starting submissions until all send/receive
completions are processed). `rdma_sent_bytes` and `rdma_received_bytes` include
all nine record headers and both expert and `x3/x4` payloads.
`x3_x4_sent_bytes` and `x3_x4_received_bytes` separately count only the `x3/x4`
payload (five bytes per routed token, excluding its header). The outgoing and
incoming lengths may differ. `received_index_bytes` includes all 16 installed
expert-index payloads, excluding `x3/x4`;
`peer_received_index_bytes` excludes only this process's original source record.
`header_bytes` is the 1,088-byte directory D2H without receiver mode, and zero with it. RDMA and `x3_x4_*` byte fields are zero in single-node
mode. Per-rank reports include node/local rank and selected NIC; critical-rank
statistics select among all 16 ranks.

Local payload copies overlap RDMA work. `payload_completion_ms` includes CPU
observation delay while submitting/progressing RDMA; it is not pure DMA time.
`rdma_work_complete_ms` overlaps D2H and includes receiver validation/installation
and progress scheduling. Do not add overlapping stage times. Compare the overall
`end_to_end_ms` distribution. Source payload volume remains `T*8` indices across
all 16 destinations, plus up to `5*T` bytes of outgoing `x3/x4` per source
(100 KiB at T=20,480). `exchange_gpu_ms` includes packing this record;
`install_ms` includes its receiver validation/view installation. These costs are
also included in `end_to_end_ms`. `x3_x4_exchange` in JSON identifies the expanded
two-node workload; older expert-only measurements have a different endpoint.

Run extended correctness checks on both nodes (same optional flags):

```bash
# Node 0 / node 1 respectively
bash ./run_two_node_gpu_checks.sh 0
bash ./run_two_node_gpu_checks.sh 1
# Repeat with --native-metadata-launch --metadata-launch-barrier --metadata-barrier
```

These cover eager/graph execution, partial chunks and scan carry, seed wraparound,
empty local/remote receives, changing lengths, every installed source table, and
the exact remote `x3/x4` token IDs/masks. `cycle` alternates affine/hot-low/hot-high,
so each direction exercises empty, full and changing `x3/x4` lengths in reused
allocations. Exact verification also checks all reported byte counters and every
staged activation bit against the independent CPU-reference local `x3` slice,
plus untouched-tail sentinels. The GPU scripts also exercise staging dimensions
7 and 8 (fallback and partial vectorized rows), `--skip-local-staging`, and a
serialized cases for both `--d2h-after-local-staging` and
`--local-staging-after-d2h`. Passing either serialization flag to
the scripts applies it throughout and omits the incompatible no-staging case.
The host suite compares both topology references with production CPU routing and
checks record identity, length bounds, borrowed installation, and launch topology.
Host checks cannot establish CUDA compilation, peer-write/NIC visibility, or RDMA
correctness/performance; those checks require the two remote Hopper nodes.

## Single-node mode

The sections below describe the preserved single-node path and its options.

## Build and run on the remote machine

Requirements: Linux, a CUDA toolkit with `nvcc`, CMake >= 3.18, a C++17 compiler,
PyTorch with CUDA and Gloo, `cuda.bindings`, and the same CUTLASS CuTe DSL environment
used by `metadata/benchmark_metadata_cute.py`. No libibverbs,
QuACK checkout, PyTorch C++ extension build, or NCCL metadata collective is needed.
All eight GPUs must be visible to every process and support peer access. Use a
single-node NVLink/NVSwitch machine; peer access alone does not prove the physical
route is NVLink (check `nvidia-smi topo -m`). No host-transport fallback is implemented.

From this directory on the Hopper node:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build -j
ctest --test-dir build --output-on-failure

# Initial full-content check, including empty lists and length changes:
bash ./run_single_node_torchrun.sh \
  --tokens 257 --warmup 1 --iterations 6 --route-pattern cycle --verify all

# Default workload: 20,480 tokens/source, 5 warmups, 50 measured iterations.
bash ./run_single_node_torchrun.sh

# Paired metadata modes; staging always uses a separate native graph.
RESULT_JSON=results/eager.json bash ./run_single_node_torchrun.sh --mode eager
RESULT_JSON=results/graph.json bash ./run_single_node_torchrun.sh --mode graph

# Extended remote GPU checks, including scan carry and partial-chunk boundaries:
bash ./run_gpu_checks.sh
```

The launch script always uses `--standalone --nnodes=1 --nproc_per_node=8` and disables
torchrun restarts. `CUDA_VISIBLE_DEVICES` may reorder the eight physical GPUs; logical
rank maps to the corresponding visible CUDA ordinal. Do not restrict each worker
to a different single visible device. `TORCHRUN_BIN`, `RME2_LIBRARY`, and `RESULT_JSON`
override the launcher binary, shared library, and output path. Output paths are
overwritten on subsequent runs. `--timeout` defaults to 120 seconds, including the
Gloo collective timeout; increase it for slow first-time JIT or exhaustive checking.

`--cpu-core-map=...` accepts eight CPU IDs and pins only the native proxy threads.
Choose cores near each GPU's NUMA node on the actual machine. By default they are
unbound. The proxy actively polls CUDA completion and shared CPU counters, so reserve
CPU capacity for all eight processes and their native threads.

## Routing contract and CuTe adaptation

The topology is truly **one node, eight GPUs, 128 experts, top-8**, hence **16 experts
per GPU**. It does not preserve two logical nodes while omitting remote traffic.
Token count is configurable; GPU count, expert count, and top-k are fixed for this
first experiment.

`metadata_cute_single.py` adapts the existing two-node seven-kernel implementation:

1. `count_input`: expert counts and stable node-mask bitmaps.
2. `scan_input_chunks`: chunk prefixes for 384 expert/mask bins.
3. `build_input_offsets`: expert, mask, and node offsets.
4. `build_node_indices`: stable descending-mask `x3/x4` order.
5. `count_reordered`: 136 expert/GPU bins in reordered order.
6. `scan_reordered`: prefixes over reordered chunks.
7. `scatter_experts`: expert index lists with the direct-input exception.

Routes are distinct expert IDs in `[0,128)`. For source `s` and destination `d`,
the mask bit is `(s-d) mod 8`. The source's own expert lists index the full reordered
node input; other destinations' lists index their compacted input. List order and
duplicates across different expert lists are preserved. Destination offsets are
normalized to zero. In single-node mode `x3/x4` are computed and verified but not
exchanged. Two-node mode exchanges the remote-node slice as described above.

The default GPU generator matches the existing SplitMix64/start/odd-stride generator.
Iteration `i` (starting at 1), source `s`, uses `(seed + s + 8*(i-1)) mod 2^64`.
Every warmup and measured invocation receives fresh routes. `--route-pattern cycle`
alternates affine, all experts 0..7, and all experts 120..127, exercising zero-length
receives and growth/shrinkage in the same allocations. Hot-pattern inputs are filled
outside timing, instead of running the random generator.

## Copy and synchronization protocol

Setup allocates dedicated GPU inboxes with `cudaMalloc`, exports CUDA IPC handles,
and opens peer mappings. Handles and configuration travel through Gloo only during
setup. Dedicated allocations avoid exposing PyTorch allocator slabs. Every source
owns a disjoint slot in each destination inbox; no remote allocation or append atomic
is necessary. A slot's header contains the source slice's absolute begin followed by
17 normalized offsets. Each slot has worst-case `T*8` int32 payload capacity, but only
the valid prefix is transferred. At default T, each receiver has approximately 5 MiB
of GPU inbox space and 5 MiB of pinned storage, excluding CuTe scratch.

For every iteration in the default batched-readback mode:

1. Generate R, refresh input activations, finish generation, and align ranks with
   a CPU collective outside timing.
2. Start the Python wall timer. Launch the seven metadata kernels (eager or graph).
3. Queue the exchange kernel on the **same CUDA stream**. One CTA per destination
   reads source offsets and directly writes the destination header and index slice.
   Every writer executes a system fence. The self CTA writes only a header.
   Record exchange completion, then queue the local staging graph on this stream.
4. The native thread polls its source exchange completion event, then release-publishes
   the iteration number in a cache-line-separated POSIX shared-memory CPU counter.
   Receivers acquire-poll all eight source counters. This is a conservative all-senders
   completion protocol; no GPU spins on remote flags and no Python collective occurs
   inside the timed exchange. CPU polling/publication and peer waiting remain timed.
5. The receiver copies all headers (576 bytes) to pinned storage, waits for that copy,
   validates counts, and submits exact-length D2H copies into each source's final
   pinned record. Self payload is read directly from the CuTe output, bypassing the
   local inbox payload. Empty payloads submit no copy.
6. After D2H completion, install borrowed views and reset per-expert heads/tails.
   There is no pinned-to-vector copy, serialization, or per-iteration allocation in
   the native data path. Optional full index bounds/sorted-order checks are timed.
7. Wait for any remaining local staging work, return to Python and stop the wall
   timer. Optional exact verification runs outside
   timing. A consumption barrier then prevents ANY producer from reusing its output
   or inbox while another proxy still reads it.

The header copy is needed because host-submitted D2H copies require host-known sizes.
Payload capacity is conservative; transfer size is exact. The design avoids sender
D2H, sender packing buffers, self peer payload copies, and receiver CPU payload copies.
It is not zero-copy: peer payloads still move GPU-to-GPU and then GPU-to-CPU.

### Optional batch payload copy (CUDA 12.9)

`--batch-payload-copy` replaces the receiver's nonempty payload copy loop with one
`cudaMemcpyBatchAsync`. It is off by default and requires `--per-source-readback`
to be disabled. It works with Python or native metadata launch and either barrier.
Update Python and rebuild the shared library together (**ABI 15**), using the remote
CUDA 12.9 toolkit:

```bash
cmake --build build -j
bash ./run_gpu_checks.sh --batch-payload-copy --native-metadata-launch --metadata-launch-barrier

RESULT_JSON=results/batch_payload.json bash ./run_single_node_torchrun.sh \
  --native-metadata-launch --metadata-launch-barrier \
  --batch-payload-copy --skip-index-validation --warmup 20 --iterations 200
```

Repeat without `--batch-payload-copy` for a matched baseline. Build-time guards keep
older CUDA builds usable for the default path, but explicitly reject enabling this
feature without CUDA 12.8+ headers/runtime. There is no silent fallback if the batch
API fails. Ensure CMake selected the CUDA 12.9 toolkit, not an older cached installation.

After the unchanged header D2H and structural checks, persistent fixed-size arrays
hold each nonempty copy's source, destination and exact byte length. Self metadata
still reads directly from CuTe output. The batch uses stream-ordered source access,
with one attribute group covering all entries. Payloads are independent and their
pinned destinations are disjoint, so no intra-batch ordering is required. The same
single completion event gates CPU installation and the iteration reuse barrier.
Empty destinations submit no copy; an entirely empty payload set skips the batch
call but still records completion. No payload packing or extra payload copy occurs.

`payload_submit_ms` now measures the single batch API call, labelled accordingly in
terminal output. Descriptor preparation is included in `payload_checks_ms`; tiny
attribute setup remains in `payload_other_ms`. The total and all other subrows retain
their meanings. JSON configuration records the selected mode. Errors identify the
source corresponding to CUDA's failed batch index when available.

The API reduces host submissions; it does not guarantee one contiguous DMA transfer
or improved end-to-end latency. See the [CUDA 12.9 batch-copy API documentation](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html).

### Native worker metadata launch and pre-launch barrier

`--native-metadata-launch` moves metadata graph replay and exchange submission onto
the native proxy worker. It requires `--mode graph` (the default). Add
`--metadata-launch-barrier` to synchronize those workers through shared CPU memory
immediately before they record the start event and launch the metadata graph.
The launch barrier requires native launch; invalid option combinations fail early.
Both flags are off by default, preserving the existing Python launch path.

Update the Python files and **rebuild the library (ABI 15)**:

```bash
cmake --build build -j
# Correctness with native launch, pre-launch alignment, fresh inputs and empty lists:
bash ./run_gpu_checks.sh --native-metadata-launch --metadata-launch-barrier

RESULT_JSON=results/native_launch_barrier.json bash ./run_single_node_torchrun.sh \
  --native-metadata-launch --metadata-launch-barrier \
  --skip-index-validation --warmup 20 --iterations 200
```

For comparison, run native launch without `--metadata-launch-barrier`, and the
original mode without either flag. To measure residual skew after metadata finishes,
also add the independent `--metadata-barrier` described below. All combinations
support `--per-source-readback`. The GPU check script selects only graph mode when
native launch is requested; run it with the additional options to check combinations.

Python still generates R, compiles CuTe and warms its kernels during setup. The C API
begins stream capture, Python queues the seven compiled kernels once, and C++ ends
capture, instantiates and uploads its own CUDA graph executable. This does not depend
on PyTorch exposing raw graph handles. Capture/JIT/upload are outside timing. The
Python wrapper retains the plan and stream, keeping captured tensor addresses alive;
the native proxy destroys its executable only after worker shutdown and stream
completion. The original graph definition is destroyed after instantiation.

Each iteration completes R generation outside timing, then Python queues a native
command and waits. The worker selects its GPU, optionally waits for the pre-launch
barrier, replays the metadata graph and submits exchange on the same stream. Python
does not replay metadata or record metadata timing events in this path. The native
worker's CUDA events supply `metadata_gpu_ms`. There is no Python scheduling step
between barrier release and graph submission. CPU scheduling and CUDA launch latency
can still produce GPU start skew.

`metadata_launch_barrier_ms` is the timed worker arrival/publication/wait interval
before metadata launch (zero when disabled). It is included in `native_ms` and
`end_to_end_ms`, together with command handoff and worker scheduling. Consequently,
waiting can move into this barrier; compare end-to-end latency rather than just peer
wait. The metadata-launch and post-metadata barriers use separate cache-line-aligned,
epoch-tagged arrival arrays and the existing abort/timeout protocol.

### Optional barrier after metadata processing

`--metadata-barrier` (default off) synchronizes after **GPU metadata completion**,
before exchange submission. In the default launch path it runs inside the native
submission call made by each Python caller. With `--native-metadata-launch`, it runs
on the proxy worker after graph submission. An event queued on the metadata stream must
complete before the caller release-publishes its iteration in a separate shared-memory
arrival slot. The C++ callers acquire-poll all eight arrivals, checking timeout/abort,
then enqueue their exchange kernels. Slots carry monotonically increasing epochs;
the existing consumption barrier prevents reuse while peers still consume metadata.

Update Python and rebuild the library together (native **ABI 15**):

```bash
cmake --build build -j
bash ./run_single_node_torchrun.sh --metadata-barrier \
  --tokens 257 --warmup 1 --iterations 6 --route-pattern cycle --verify all

RESULT_JSON=results/metadata_barrier.json bash ./run_single_node_torchrun.sh \
  --metadata-barrier --skip-index-validation --warmup 20 --iterations 200
```

The extra waits remain inside `native_ms` and `end_to_end_ms`, with separate rows:

- `metadata_completion_wait_ms`: recording and polling the metadata completion event
  in the C++ caller. It measures remaining metadata execution and CPU detection delay,
  not the full seven-kernel duration (which remains `metadata_gpu_ms`).
- `metadata_barrier_wait_ms`: publishing this GPU's metadata-ready arrival and waiting
  for all other GPUs' arrivals. This exposes readiness skew after metadata processing.

Both fields are zero when disabled. In default batched readback, the subsequent
`sender_completion_wait_ms` now waits for exchange completion only, since metadata
has completed; `peer_completion_wait_ms` still waits for peer exchange publications.
Neither CPU barrier release nor CPU completion detection guarantees simultaneous GPU
starts. Compare end-to-end time as well as the waits: waiting may move from the peer
exchange stage into the metadata barrier. The flag can also combine with
`--per-source-readback`, whose overlapping timing semantics below still apply.

### Optional per-source readback

Pass `--per-source-readback` to remove the all-sources gate before readback.
The default remains unchanged. **Rebuild the shared library and update Python
together**: the native interface is now ABI 15; Python rejects older libraries.

```bash
cmake --build build -j
# Verify changed lengths, empty payloads, and both eager/graph execution:
bash ./run_gpu_checks.sh --per-source-readback

# Performance comparison with the same validation/warmup/iteration settings:
RESULT_JSON=results/per_source.json bash ./run_single_node_torchrun.sh \
  --per-source-readback --skip-index-validation --warmup 20 --iterations 200
RESULT_JSON=results/batched.json bash ./run_single_node_torchrun.sh \
  --skip-index-validation --warmup 20 --iterations 200
```

The native worker runs a nonblocking sweep over source states:
`waiting for publication -> header in flight -> payload in flight -> installed`.
It also polls and publishes its own GPU completion while progressing other sources;
it does not first block on its own GPU. As soon as a source's iteration counter is
observed, its header is copied. Header completion permits structural validation and
exact-length payload submission. Payload completion permits installing that source's
pinned-memory view. Each source has a reusable nonblocking CUDA stream and event,
so a delayed source cannot impose a host-side wait on other sources. Physical copy
engines may still serialize transfers. Self payload retains the direct CuTe-buffer
path; empty payloads skip the copy but record completion normally.

The worker returns only after all sources are installed. The existing consumption
barrier, iteration counters, timeout/abort checks, and collective IPC teardown remain
in force. The completion publication still means a source finished writing **all**
destinations; this feature does not introduce finer per-destination GPU signals.

Per-source mode changes the interpretation of these existing timing fields (the
terminal labels and JSON `readback_timing_semantics` identify the distinction):

- `sender_completion_wait_ms`: elapsed worker time until local completion is observed,
  including any overlapping peer readback work, rather than an isolated wait.
- `peer_completion_wait_ms`: elapsed worker time until all source publications are
  observed, overlapping earlier readbacks/installations, rather than blocked time.
  With `--d2h-after-local-staging`, this span also includes the staging gate.
- `headers_d2h_ms` and `payload_d2h_ms`: sums of eight per-source submission-to-observed-
  completion latencies, including CPU scheduling/query delays. These intervals overlap
  and can exceed native/end-to-end wall time. Payload latency includes header checking.
- `install_ms`: summed CPU validation/installation/reset time across all eight sources.

Use `end_to_end_ms` and `native_ms` for performance comparison; do not subtract the
overlapping per-source stages from native time to derive an overhead residual. The
extra small header copies, event queries and streams can offset overlap benefits;
speedup must be measured on the remote machine.

Pinned views are owned by the native proxy and valid until its next submission or
destruction. Only the native worker installs them. The Python API exposes snapshots
solely for out-of-band checking. There is only one in-flight iteration. Setup unlinks
the shared-memory name after all mappings exist; normal teardown closes all CUDA IPC
imports, performs a barrier, and only then frees the owning GPU arenas. Native waits
check a timeout and shared abort counter. Torchrun terminates the job if a rank fails;
there is no attempt to recover a CUDA context after an asynchronous device error.

## Measurements and validation

JSON contains every measured per-rank sample, distributions, configuration, versions,
and the distribution of **maximum per-rank end-to-end duration** for each iteration.
This maximum uses aligned starts and local durations, not a cross-device timestamp
subtraction. CUDA event clocks are never compared across GPUs.

The terminal also prints median/mean/p95 timings in **microseconds**, selecting the
rank with the longest end-to-end duration on each iteration and using that same
rank's measurements for every row. These distributions are stored as
`critical_rank_metrics`, with selected ranks in `critical_rank_per_iteration`.
`all_rank_metrics` retains distributions over all rank/iteration samples. JSON
timing fields remain in **milliseconds** (schema version 10).

| Field | Meaning |
|---|---|
| `end_to_end_ms` | Python wall time from metadata submission through installation, send completion, staging completion and wait return |
| `metadata_gpu_ms` | CUDA event span around the seven kernels, including submission gaps |
| `exchange_gpu_ms` | CUDA event span around the direct-write kernel |
| `local_staging_gpu_ms` | CUDA event span around local token-row gather; zero when skipped |
| `staging_before_d2h_wait_ms` | Optional residual local gather wait before any D2H; zero when disabled; outside D2H timers |
| `local_staging_wait_ms` | Residual CPU wait for gather completion after metadata exchange/installation; includes query overhead |
| `sender_completion_wait_ms` | Native worker wait for local stream completion, possibly including unfinished metadata |
| `peer_completion_wait_ms` | Wait after local publication for all peer publications |
| `headers_d2h_ms` | Wall time for header submission and completion |
| `payload_d2h_ms` | Header checks, exact payload submissions, and completion |
| `payload_checks_ms` | Sum of CPU header checks and source/destination address and length preparation |
| `payload_submit_ms` | Sum of wall durations of nonempty `cudaMemcpyAsync` calls, or the single batch call when enabled, including CUDA API overhead |
| `payload_event_record_ms` | CPU wall time recording payload completion events |
| `payload_completion_ms` | Batched mode: polling/yielding until the completion event is observed; per-source mode: summed intervals from event recording to observed completion, including other source work between polls |
| `payload_other_ms` | Parent payload time minus the four measured subintervals: bookkeeping, loop and timestamp-boundary overhead |
| `install_ms` | CPU validation, view installation, and progress reset |
| `native_ms` | Native submit through metadata installation, outgoing sends and staging completion, before return to Python |
| `host_outside_native_ms` | End-to-end minus native duration: host submission before the native timer and wakeup/return overhead after it; not isolated Python CPU time |
| `received_index_bytes` | All received expert-index payload bytes, including self; excludes x3/x4 |
| `peer_received_index_bytes` | Received peer index bytes, excluding self and headers |
| `header_bytes` | Header D2H bytes (576 single-node; 1,088 two-node, per rank per iteration) |
| `x3_x4_sent_bytes`, `x3_x4_received_bytes` | Two-node x3/x4 payload bytes, excluding headers; zero single-node |

The five `payload_*` subrows partition `payload_d2h_ms` per sample. Their **means**
add to the parent mean, up to rounding; medians and p95 values need not add. Do not
add the subrows to the parent again. Timing is always enabled, so rebuild the native
library and update Python together to obtain this breakdown. Extra clock reads can
increase measured latency slightly, particularly for very small copies/checks.
Copies may execute while subsequent CUDA API calls are being submitted; the final
completion wait measures only residual CPU-observed latency, not total DMA time.
Per-source mode retains overlapping latency sums, not additive wall stages.

The other timings overlap and **must not be added together**. Reported bytes are logical
payload bytes, not hardware link transaction counters. The all-senders completion
wait, header round trip, and eight small payload submissions may dominate latency;
the experiment makes these costs visible. Optional per-source progress is described
above; GPU-only readiness is not implemented here. The table describes default-mode
timings; per-source mode uses the explicitly documented overlapping measurements.

Full timed index validation is enabled by default. `--skip-index-validation` omits
expert-index and x3/x4 token/mask scans but retains structural header bounds/order,
record identity, epoch and length checks. `--verify boundaries`
(default) checks the first warmup and final measured result against the independent
CPU reference, including every received source table, GPU generator, all meaningful
CuTe outputs, input scan scratch, received remote x3/x4 in two-node mode, and byte
counters. With staging enabled, it also checks every valid gathered row and the
untouched tail. Input activations change each iteration even for fixed hot routes.
Use `--verify all` for every invocation or
`--verify none` only after remote correctness has been established.

Local host-only checks (including on macOS):

```bash
cmake -S . -B /tmp/rme2-host-build -DRME2_HOST_TESTS_ONLY=ON
cmake --build /tmp/rme2-host-build -j
ctest --test-dir /tmp/rme2-host-build --output-on-failure
```

These test the actual production CPU routing compatibility, generator equivalence,
index conventions, zero-length lists, borrowed-view installation, progress reset,
seed wraparound, malformed metadata and C/ctypes stats layout. They do **not** compile or execute the
CUDA/CuTe kernels or validate NVLink performance. The native CUDA build and
`run_gpu_checks.sh` must be run on the remote eight-GPU machine.
