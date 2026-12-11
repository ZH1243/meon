"""Run three chained MoE forwards per iteration on two eight-GPU Hopper nodes."""

import argparse
import os

import torch
import torch.distributed as dist

from meon import initialize_proxy
from run_forward import check_forward
from run_meon2 import NUM_LAYERS, layer_route, make_parameters


@torch.no_grad()
def forward_step(ep, parameters, step, check):
    value = torch.randn(ep.num_tokens, ep.token_dimension, dtype=ep.dtype, device=ep.device)
    if check:
        reference = value
    for layer, (w1, w2) in enumerate(parameters):
        ids, scores = layer_route(ep, step, layer, check)
        with torch.cuda.nvtx.range(f"meon/forward/layer{layer + 1}"):
            value, ctx = ep.forward_pass(value, ids, scores, w1, w2)
        if ctx is not None:
            raise AssertionError("forward-only proxy returned a saved context")
        if check:
            reference = check_forward(reference, ids, scores, w1, w2, value,
                                      label=f"layer {layer + 1} output").to(ep.dtype)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Additional arguments are passed to the meon worker.")
    parser.add_argument("--num_iterations", type=int, default=5, help="number of complete three-layer steps")
    parser.add_argument("--check", action="store_true", help="check every layer against a composed dense reference")
    parser.add_argument("--report-peak-memory", action="store_true",
                        help="report per-rank peak allocated and reserved PyTorch CUDA bytes, including setup")
    options, worker_options = parser.parse_known_args()
    if options.num_iterations <= 0:
        parser.error("--num_iterations must be positive")

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if options.check:
        dist.init_process_group("nccl")
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        with initialize_proxy(worker_options, enable_backward=False,
                              num_forward_calls=NUM_LAYERS * options.num_iterations) as ep:
            torch.manual_seed(1234 + rank)
            parameters = make_parameters(ep, options.check)
            for step in range(options.num_iterations):
                with torch.cuda.nvtx.range("meon/forward/step"):
                    forward_step(ep, parameters, step, options.check)
                if rank == 0:
                    print(f"Completed three-layer forward step {step + 1}/{options.num_iterations}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                  f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
    finally:
        if options.check:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
