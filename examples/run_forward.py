"""Compare unsaved embedded forwards on one or two eight-GPU Hopper nodes."""

import argparse
import math
import os
import time

import torch
import torch.distributed as dist

from meon import initialize_proxy
from run_meon import gather
from run_meon2 import check_values, dense_partial


def check_forward(x, ids, scores, w1, w2, output, label="forward output"):
    """Check this rank's output and return its dense reference rows for the next layer."""
    rank = dist.get_rank()
    total = dense_partial(gather(x), gather(ids), gather(scores), w1.float(), w2.float(), rank, x.dtype)
    dist.all_reduce(total)
    expected = total.narrow(0, rank * len(x), len(x))
    error = None
    try:
        check_values(output, expected, label)
    except AssertionError as exc:
        error = str(exc)
    failed = torch.tensor(int(error is not None), device=x.device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise AssertionError(error or "a peer failed the dense forward check")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("forward-only", "backward-enabled"), default="forward-only")
    parser.add_argument("--check", action="store_true", help="compare each output with the dense expert sum")
    parser.add_argument("--report-peak-memory", action="store_true")
    options, worker_options = parser.parse_known_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if options.check:
        dist.init_process_group("nccl")
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        backward = options.mode == "backward-enabled"
        with torch.cuda.nvtx.range("meon/initialize_proxy"):
            ep = initialize_proxy(worker_options, enable_backward=backward)
        with ep:
            if options.report_peak_memory:
                print(f"rank={rank} mode={options.mode} setup_ms={(time.perf_counter() - start) * 1000:.2f} "
                      f"setup_peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                      f"setup_peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
            # Identical caller tensors in fresh processes, independent of warmup's RNG usage.
            generator = torch.Generator(device=ep.device).manual_seed(1234 + rank)
            kw = dict(device=ep.device, dtype=ep.dtype, generator=generator)
            e, d, h = ep.local_experts, ep.token_dimension, ep.intermediate_size
            w1 = torch.randn(e, 2 * h, d, **kw).mul_(1 / math.sqrt(d)).mT
            w2 = torch.randn(e, h, d, **kw).mul_(1 / math.sqrt(h))
            for step in range(ep.num_forward_calls):
                x = torch.randn(ep.num_tokens, d, **kw)
                logits = torch.randn(ep.num_tokens, ep.num_experts, device=ep.device, generator=generator)
                if options.check and step == 1:
                    logits.view(ep.num_tokens, ep.world_size, e)[:, 1::2].fill_(-torch.inf)
                selected, ids = logits.topk(ep.top_k)
                scores = selected.softmax(-1)
                if options.check:
                    slots = torch.arange(ep.top_k, device=ep.device)
                    ids[0] = slots + (slots // e) * e + (1 - rank // 8) * (ep.num_experts // 2)
                    scores[0, -1] = 0
                    if step == 2:
                        w1, w2 = w1.contiguous(), -w2
                flags = {"save_for_backward": False} if backward or (options.check and step == 1) else {}
                with torch.cuda.nvtx.range("meon/forward_pass"):
                    output, ctx = ep.forward_pass(x, ids, scores, w1, w2, **flags)
                if ctx is not None:
                    raise AssertionError("unsaved forward returned a context")
                if options.check:
                    check_forward(x, ids, scores, w1, w2, output)
                if rank == 0:
                    print(f"mode={options.mode} completed forward {step + 1}/{ep.num_forward_calls}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} mode={options.mode} peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                  f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
    finally:
        if options.check:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
