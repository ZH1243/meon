"""Train three independent MoE layers with caller-owned outputs on one or two eight-GPU Hopper nodes."""

import argparse
from contextlib import nullcontext
import math
import os
import time
from typing import NamedTuple

import torch
import torch.distributed as dist

from meon import initialize_proxy
from run_meon2 import NUM_LAYERS, check_stack, make_parameters
from stack_routes import agree_fixed_schedule, layer_route


class StackBuffers(NamedTuple):
    x: torch.Tensor
    outputs: tuple
    grad_output: torch.Tensor
    gradients: tuple


def allocate_buffers(ep, check):
    """Index destinations by layer, including gradients consumed in reverse."""
    t, d, h, e = ep.num_tokens, ep.token_dimension, ep.intermediate_size, ep.local_experts
    kw = dict(device=ep.device, dtype=ep.dtype)

    def dense():
        return torch.empty(t, d, **kw)

    def weight_and_score_grads():
        return (torch.empty(e, 2 * h, d, **kw).mT, torch.empty(e, h, d, **kw),
                torch.empty(t, ep.top_k, device=ep.device, dtype=torch.float32))

    if check:
        # Keep the original inputs and all 15 results for the composed reference.
        return StackBuffers(dense(), tuple(dense() for _ in range(NUM_LAYERS)), dense(),
                            tuple((dense(), *weight_and_score_grads()) for _ in range(NUM_LAYERS)))

    a, b = dense(), dense()
    shared = weight_and_score_grads()
    # F1..F3 write B, A, B. Replace F3 with the supplied dO in B.
    # B3..B1 write A, B, A. Each dX is the next layer's dO.
    return StackBuffers(a, (b, a, b), b, ((a, *shared), (b, *shared), (a, *shared)))


def training_step(ep, parameters, buffers, step, check, *, forward_sleep_ms=0.0, backward_barrier=True):
    scope = torch.cuda.nvtx.range if buffers.x.is_cuda else nullcontext

    def update(layer):
        w1, w2 = parameters[layer]
        _, dw1, dw2, _ = buffers.gradients[layer]
        with scope(f"meon/training/update_layer{layer + 1}"):
            w1.add_(dw1, alpha=-0.001)
            w2.add_(dw2, alpha=-0.001)

    value = buffers.x.normal_()
    contexts, routes = [], []
    for layer, (w1, w2) in enumerate(parameters):
        ids, scores = layer_route(ep, step, layer, check)
        if forward_sleep_ms and layer:
            with scope("meon/forward/sleep"):
                time.sleep(forward_sleep_ms / 1000)
        with scope("meon/forward/barrier"):
            dist.barrier()
        with scope("meon/forward_pass"):
            value, ctx = ep.forward_pass(value, ids, scores, w1, w2, out=buffers.outputs[layer])
        contexts.append(ctx)
        if check:
            routes.append((ids, scores))

    grad = buffers.grad_output.normal_()
    for layer in reversed(range(NUM_LAYERS)):
        if backward_barrier:
            with scope("meon/backward/barrier"):
                dist.barrier()
        with scope("meon/backward_pass"):
            grad, _, _, _ = ep.backward_pass(grad, contexts[layer], out=buffers.gradients[layer])
        if not check:
            # Without barriers, staging the next dO on this same stream still
            # orders both SGD reads before either shared gradient is overwritten.
            update(layer)
            if backward_barrier and layer > 0 and buffers.x.is_cuda:
                # Gloo aligns hosts. Finish both SGD kernels before entering it.
                with scope("meon/backward/wait_update"):
                    torch.cuda.current_stream(ep.device).synchronize()

    if check:
        check_stack(buffers.x, routes, parameters, buffers.grad_output, buffers.outputs, buffers.gradients)
        for layer in reversed(range(NUM_LAYERS)):
            update(layer)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Use --backward-down-act-pingpong to enable ping-pong for the down-projection "
               "activation gradient (default off). Use --overlap-forward-input-copy to copy X during "
               "metadata exchange (default off). Additional arguments are passed to the meon worker.")
    parser.add_argument("--num_iterations", type=int, default=5, help="number of complete six-call training steps")
    parser.add_argument("--forward-sleep-ms", type=float, default=0.0, metavar="MS",
                        help="sleep on the host before forwards 2 and 3 of each step (default 0 ms)")
    parser.add_argument("--no-backward-barrier", dest="backward_barrier", action="store_false",
                        help="skip the example's backward barriers and their SGD stream waits on all ranks")
    parser.add_argument("--fixed-order", action="store_true",
                        help="skip internal forward votes for an identical training schedule on all ranks")
    parser.add_argument("--epoch-receivers", action="store_true",
                        help="skip payload start handshakes and backward votes for an identical schedule on all ranks")
    parser.add_argument("--check", action="store_true",
                        help="keep separate results for dense validation and delay all updates until it passes")
    parser.add_argument("--report-peak-memory", action="store_true",
                        help="report per-rank peak allocated and reserved PyTorch CUDA bytes, including setup")
    parser.add_argument("--report-timings", action="store_true",
                        help="report per-rank elapsed time through final shutdown and the last SGD update")
    options, worker_options = parser.parse_known_args()
    if options.num_iterations <= 0:
        parser.error("--num_iterations must be positive")
    if not math.isfinite(options.forward_sleep_ms) or options.forward_sleep_ms < 0:
        parser.error("--forward-sleep-ms must be finite and nonnegative")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(1234 + rank)
    # Own the default group so Meon's deferred work uses a separate collective sequence.
    dist.init_process_group("nccl" if options.check else "gloo")
    try:
        if options.check:
            torch.backends.cuda.matmul.allow_tf32 = False
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        with initialize_proxy(
            worker_options,
            caller_allocated_outputs=True,
            persistent=True,
            fixed_order=options.fixed_order,
            epoch_receivers=options.epoch_receivers,
            statistics_mode="disabled",
        ) as ep:
            if options.fixed_order or options.epoch_receivers:
                agree_fixed_schedule(options)
            parameters = make_parameters(ep, options.check)
            buffers = allocate_buffers(ep, options.check)
            if options.report_timings:
                stream = torch.cuda.current_stream(ep.device)
                stream.synchronize()
                dist.barrier()
                started = time.perf_counter_ns()
            for step in range(options.num_iterations):
                with torch.cuda.nvtx.range("meon/training/step"):
                    training_step(ep, parameters, buffers, step, options.check,
                                  forward_sleep_ms=options.forward_sleep_ms, backward_barrier=options.backward_barrier)
                if rank == 0:
                    print(f"Completed three-layer step {step + 1}/{options.num_iterations}", flush=True)
        if options.report_timings:
            stream.synchronize()
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            print(f"meon_training_timing rank={rank} end_to_end_ms={elapsed_ms:.4f}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                  f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
