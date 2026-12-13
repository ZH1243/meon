"""Run the public API with application-owned data on one or two eight-GPU Hopper nodes."""

import argparse
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from meon import initialize_proxy


def gather(tensor):
    result = tensor.new_empty((dist.get_world_size() * len(tensor), *tensor.shape[1:]))
    dist.all_gather_into_tensor(result, tensor.contiguous())
    return result


def check_step(x, ids, scores, w1, w2, grad_output, actual):
    """Dense FP32 autograd reference using original tokens and integer expert IDs."""
    from projection_validation import _assert_values

    rank = dist.get_rank()
    all_x = gather(x).float().requires_grad_()
    all_ids = gather(ids)
    all_scores = gather(scores).requires_grad_()
    all_grad = gather(grad_output).float()
    up = w1.float().requires_grad_()
    down = w2.float().requires_grad_()
    output = torch.zeros_like(all_x)
    for local_expert in range(len(w1)):
        token, slot = torch.where(all_ids == rank * len(w1) + local_expert)
        gate, other = (all_x[token] @ up[local_expert]).chunk(2, dim=1)
        value = (F.silu(gate) * other) @ down[local_expert]
        output.index_add_(0, token, all_scores[token, slot, None] * value)
    dx, dw1, dw2, ds = torch.autograd.grad(output, (all_x, up, down, all_scores), all_grad)
    output = output.detach()
    for summed in (output, dx, ds):
        dist.all_reduce(summed)
    local = slice(rank * len(x), (rank + 1) * len(x))
    expected = (output[local], dx[local], dw1, dw2, ds[local])
    error = None
    try:
        for name, result, reference in zip(("O", "dX", "dW1", "dW2", "dS"), actual, expected):
            _assert_values(torch, result, reference, name, reduction=True)
    except AssertionError as exc:
        error = str(exc)
    failed = torch.tensor(int(error is not None), device=x.device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise AssertionError(error or "another rank failed the dense MoE reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="compare O and all four gradients with dense autograd")
    parser.add_argument("--report-peak-memory", action="store_true",
                        help="print each rank's peak PyTorch allocated bytes across setup and training")
    options, worker_options = parser.parse_known_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(1234 + rank)
    if options.check:
        dist.init_process_group("nccl")
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        with initialize_proxy(worker_options) as ep:
            e, d, h = ep.local_experts, ep.token_dimension, ep.intermediate_size
            kw = dict(device=ep.device, dtype=ep.dtype)
            w1 = torch.randn(e, 2 * h, d, **kw).mul_(1 / math.sqrt(d)).mT
            w2 = torch.randn(e, h, d, **kw).mul_(1 / math.sqrt(h))
            for step in range(ep.num_forward_calls):
                x = torch.randn(ep.num_tokens, d, **kw)
                logits = torch.randn(ep.num_tokens, ep.num_experts, device=ep.device)
                if options.check and step == 1:
                    # Half the expert ranks produce zero rows but still consume all returns.
                    logits.view(ep.num_tokens, ep.world_size, e)[:, 1::2].fill_(-torch.inf)
                selected, ids = logits.topk(ep.top_k)
                scores = selected.softmax(dim=-1)
                if options.check:
                    slots = torch.arange(ep.top_k, device=ep.device)
                    ids[:2] = slots + (slots // e) * e
                    scores[:2, -1] = 0  # A zero forward contribution still has a score gradient.
                output, ctx = ep.forward_pass(x, ids, scores, w1, w2)
                grad_output = torch.randn_like(output)
                with torch.cuda.nvtx.range("meon/backward_pass"):
                    dx, dw1, dw2, ds = ep.backward_pass(grad_output, ctx)
                if options.check:
                    check_step(x, ids, scores, w1, w2, grad_output, (output, dx, dw1, dw2, ds))
                w1.add_(dw1, alpha=-0.001)
                w2.add_(dw2, alpha=-0.001)
                if options.check and step == 1:
                    # A distinct up half exposes stale storage after forward normalizes the new strides.
                    w1, w2 = w1.contiguous(), w2.clone()
                    w1[:, :, h:].neg_()
                if rank == 0:
                    print(f"Completed step {step + 1}/{ep.num_forward_calls}, O={tuple(output.shape)}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} peak_allocated_bytes={torch.cuda.max_memory_allocated()}", flush=True)
    finally:
        if options.check:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
