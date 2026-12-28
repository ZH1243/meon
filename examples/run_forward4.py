"""Chain three MoE forwards through two reusable buffers on one or two eight-GPU Hopper nodes."""

import argparse
import math
import os
import time

import torch
import torch.distributed as dist

from meon import initialize_proxy
from run_forward import check_forward
from run_meon2 import make_parameters
from stack_routes import layer_route


def allocate_buffers(ep):
    return tuple(torch.empty(ep.num_tokens, ep.token_dimension, dtype=ep.dtype, device=ep.device)
                 for _ in range(2))


def agree_fixed_schedule(options):
    """Check the example's collective sequence once before the first forward."""
    schedule = (options.num_iterations, options.check, options.report_timings)
    schedules = [None] * dist.get_world_size()
    dist.all_gather_object(schedules, schedule)
    if any(other != schedule for other in schedules):
        raise ValueError("fixed-order ranks must agree on --num_iterations, --check and --report-timings "
                         f"(received {schedules})")


@torch.no_grad()
def forward_step(ep, parameters, buffers, step, check, return_times=None, *, forward_sleep_ms=0.0, fixed_order=False):
    value = buffers[0].normal_()
    if check:
        # The first check consumes A before layer 2 overwrites it. Subsequent
        # checks use only the preceding reference's independent dense result.
        reference = value
    for layer, (w1, w2) in enumerate(parameters):
        ids, scores = layer_route(ep, step, layer, check)
        # F3 of the previous step also immediately precedes a forward.
        if forward_sleep_ms and (step or layer):
            with torch.cuda.nvtx.range("meon/forward/sleep"):
                time.sleep(forward_sleep_ms / 1000)
        if not fixed_order:
            with torch.cuda.nvtx.range("meon/forward/barrier"):
                dist.barrier()
        with torch.cuda.nvtx.range(f"meon/forward/layer{layer + 1}"):
            if return_times is not None:
                started = time.perf_counter_ns()
            value, ctx = ep.forward_pass(value, ids, scores, w1, w2, out=buffers[(layer + 1) % 2])
            if return_times is not None:
                return_times.append((time.perf_counter_ns() - started) / 1e6)
        if ctx is not None:
            raise AssertionError("forward-only proxy returned a saved context")
        if check:
            reference = check_forward(reference, ids, scores, w1, w2, value,
                                      label=f"layer {layer + 1} output").to(ep.dtype)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Additional arguments are passed to the meon worker.")
    parser.add_argument("--mode", choices=("forward-only",), default="forward-only")
    parser.add_argument("--num_iterations", type=int, default=5, help="number of complete three-layer steps")
    parser.add_argument("--fixed-order", action="store_true",
                        help="skip per-forward barriers and votes for an identical schedule on every rank")
    parser.add_argument("--forward-sleep-ms", type=float, default=0.0, metavar="MS",
                        help="sleep on the host between consecutive forwards, including across steps (default 0 ms)")
    parser.add_argument("--check", action="store_true", help="check every layer against a composed dense reference")
    parser.add_argument("--report-timings", action="store_true",
                        help="report each forward's host latency and elapsed time through final shutdown per rank")
    parser.add_argument("--report-peak-memory", action="store_true",
                        help="report per-rank peak allocated and reserved PyTorch CUDA bytes, including setup")
    options, worker_options = parser.parse_known_args()
    if options.num_iterations <= 0:
        parser.error("--num_iterations must be positive")
    if not math.isfinite(options.forward_sleep_ms) or options.forward_sleep_ms < 0:
        parser.error("--forward-sleep-ms must be finite and nonnegative")

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # All ranks must use the same --check setting to initialize the default group.
    # Meon's deferred work uses a separate collective sequence.
    dist.init_process_group("nccl" if options.check else "gloo")
    try:
        if options.check:
            torch.backends.cuda.matmul.allow_tf32 = False
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        with initialize_proxy(
            worker_options,
            enable_backward=False,
            caller_allocated_outputs=True,
            persistent=True,
            fixed_order=options.fixed_order,
            statistics_mode="disabled",
        ) as ep:
            if options.fixed_order:
                agree_fixed_schedule(options)
            torch.manual_seed(1234 + rank)
            parameters = make_parameters(ep, options.check)
            buffers = allocate_buffers(ep)
            return_times = [] if options.report_timings else None
            if options.report_timings:
                torch.cuda.current_stream(ep.device).synchronize()
                dist.barrier()
                started = time.perf_counter_ns()
            for step in range(options.num_iterations):
                with torch.cuda.nvtx.range("meon/forward/step"):
                    forward_step(ep, parameters, buffers, step, options.check, return_times,
                                 forward_sleep_ms=options.forward_sleep_ms, fixed_order=options.fixed_order)
                if rank == 0:
                    print(f"Completed three-layer forward step {step + 1}/{options.num_iterations}", flush=True)
        if options.report_timings:
            elapsed_ms = (time.perf_counter_ns() - started) / 1e6
            times = ",".join(f"{ms:.4f}" for ms in return_times)
            print(f"meon_forward_timing rank={rank} end_to_end_ms={elapsed_ms:.4f} return_ms={times}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                  f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
