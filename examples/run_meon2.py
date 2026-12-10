"""Train a three-layer expert stack through one meon proxy on two Hopper nodes."""

import argparse
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from meon import initialize_proxy
from rdma_proxy_worker import add_up_gemm_workspace_argument
from run_meon import gather


def dense_partial(x, ids, scores, w1, w2, rank, model_dtype):
    """This rank's experts applied to the original tokens from every source."""
    output = torch.zeros_like(x, dtype=model_dtype)
    for expert in range(len(w1)):
        token, slot = torch.where(ids == rank * len(w1) + expert)
        gate, other = (x[token].float() @ w1[expert]).chunk(2, dim=1)
        # Both GEMMs accumulate in FP32. The activation and individual
        # scatter contributions cross a model-dtype storage boundary.
        activation = (F.silu(gate) * other).to(model_dtype).float()
        contribution = scores[token, slot, None] * (activation @ w2[expert])
        output.index_add_(0, token, contribution.to(model_dtype))
    return output.float()


def check_values(actual, expected, label):
    """Compare token rows and expert gradient tiles at their own BF16 scales."""
    from projection_validation import _assert_values

    if actual.shape != expected.shape:
        raise AssertionError(f"{label} shapes differ: {actual.shape} and {expected.shape}")
    if expected.ndim == 3:
        # dW reduces over tokens. Compare every tile, including inactive experts,
        # and bound individual entries relative to the local reduction scale.
        rows, cols = expected.shape[-2:]

        def tiles(t):
            if rows % 32 or cols % 32:
                t = F.pad(t, (0, -cols % 32, 0, -rows % 32))
            return t.unflatten(1, (-1, 32)).unflatten(3, (-1, 32))

        ref = tiles(expected)
        error = tiles(actual.float() - expected)
        axes = (2, 4)
        squared_error = error.square().sum(axes)
        squared_norm = ref.square().sum(axes)
        residual = (error.abs() - 0.04 * ref.abs()).amax(axes)
        peak = ref.abs().amax(axes)
        if not ((squared_error <= 0.04 ** 2 * squared_norm) & (residual <= 0.06 * peak)).all().item():
            relative = (squared_error / squared_norm.clamp_min(1e-24)).sqrt().amax().item()
            worst = (residual / peak.clamp_min(1e-12)).amax().item()
            raise AssertionError(f"{label} max tile relative RMS {relative:.4g}, peak-scaled residual {worst:.4g}")
        return

    # Consecutive SwiGLUs amplify differences in per-token magnitude.
    scale = expected.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    _assert_values(torch, actual.float() / scale, expected / scale, label, reduction=True)


def check_stack(x, routes, parameters, grad_output, outputs, gradients):
    """Compose dense FP32 expert contributions and chain their independent autograd VJPs."""
    rank = dist.get_rank()
    local = slice(rank * len(x), (rank + 1) * len(x))
    reference = gather(x)
    graphs = []
    for (ids, scores), (w1, w2) in zip(routes, parameters):
        tokens = reference.detach().requires_grad_()
        weights = [w.detach().float().requires_grad_() for w in (w1, w2)]
        p = gather(scores).requires_grad_()
        partial = dense_partial(tokens, gather(ids), p, *weights, rank, x.dtype)
        total = partial.detach().clone()
        dist.all_reduce(total)
        graphs.append((partial, (tokens, *weights, p), total[local]))
        reference = total.to(x.dtype)

    grad = gather(grad_output).float()
    error = None
    for layer in reversed(range(len(graphs))):
        partial, leaves, output = graphs[layer]
        dx, dw1, dw2, ds = torch.autograd.grad(partial, leaves, grad)
        dx = dx.float()
        dist.all_reduce(dx)
        dist.all_reduce(ds)
        expected = (output, dx[local], dw1, dw2, ds[local])
        actual = (outputs[layer], *gradients[layer])
        try:
            for name, got, want in zip(("O", "dX", "dW1", "dW2", "dScores"), actual, expected):
                check_values(got, want, f"layer {layer + 1} {name}")
        except AssertionError as exc:
            error = error or str(exc)
        grad = dx.to(x.dtype).float()
    failed = torch.tensor(int(error is not None), device=x.device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise AssertionError(error or "a peer failed the dense three-layer check")


def training_step(ep, parameters, step, check):
    x = torch.randn(ep.num_tokens, ep.token_dimension, dtype=ep.dtype, device=ep.device)
    value = x
    routes, outputs, contexts = [], [], []
    for layer, (w1, w2) in enumerate(parameters):
        # Router scores are independent inputs, so each layer passes only dX upstream.
        logits = torch.randn(ep.num_tokens, 128, device=ep.device)
        if check and (layer + step) % 3 == 1:
            logits.view(ep.num_tokens, 16, 8)[:, 1::2].fill_(-torch.inf)
        selected, ids = logits.topk(8)
        scores = selected.softmax(dim=-1)
        if check:
            # Eight distinct slots with a shared return row, including a zero score.
            ids[:2] = (torch.arange(8, device=ep.device) + layer).remainder(8) + 16 * layer
            scores[:2, layer] = 0
        value, ctx = ep.forward_pass(value, ids, scores, w1, w2)
        contexts.append(ctx)
        if check:
            outputs.append(value)
            routes.append((ids, scores))

    grad = torch.randn_like(value)
    grad_output = grad if check else None
    gradients, updates = [], []
    for ctx, (w1, w2) in zip(reversed(contexts), reversed(parameters)):
        grad, dw1, dw2, dscores = ep.backward_pass(grad, ctx)
        updates.append((w1, dw1, w2, dw2))
        if check:
            gradients.append((grad, dw1, dw2, dscores))
    if check:
        check_stack(x, routes, parameters, grad_output, outputs, list(reversed(gradients)))
    for w1, dw1, w2, dw2 in updates:
        w1.add_(dw1, alpha=-0.001)
        w2.add_(dw2, alpha=-0.001)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--num_iterations", type=int, default=5, help="number of complete six-call training steps")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report-peak-memory", action="store_true",
                        help="report per-rank peak allocated and reserved PyTorch CUDA bytes, including setup")
    parser.add_argument("--reserve-saved-forward-slots", "--num-moe-layers", type=int, default=3, metavar="SLOTS",
                        help="saved-forward buffer slots to reserve on each GPU at startup "
                             "(default %(default)s, 0 uses per-forward allocations)")
    parser.add_argument("--saved-for-backward-slot-capacity-factor", "--saved-row-capacity-factor",
                        type=float, default=1.5, metavar="FACTOR",
                        help="initial row capacity of each context saved for backward, as a multiple "
                             "of top_k times local tokens (default %(default)s)")
    add_up_gemm_workspace_argument(parser, default=None)
    options, worker_options = parser.parse_known_args()
    if options.num_iterations <= 0:
        parser.error("--num_iterations must be positive")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(1234 + rank)
    if options.check:
        dist.init_process_group("nccl")
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if options.report_peak_memory:
            torch.cuda.reset_peak_memory_stats()
        with initialize_proxy(
            worker_options, num_iterations=3 * options.num_iterations,
            reserve_saved_forward_slots=options.reserve_saved_forward_slots,
            saved_for_backward_slot_capacity_factor=options.saved_for_backward_slot_capacity_factor,
            up_gemm_workspace_capacity_factor=options.up_gemm_workspace_capacity_factor,
        ) as ep:
            e, d, h = ep.local_experts, ep.token_dimension, ep.intermediate_size
            kw = dict(device=ep.device, dtype=ep.dtype)
            parameters = [(torch.randn(e, 2 * h, d, **kw).mul_(1 / math.sqrt(d)).mT,
                           torch.randn(e, h, d, **kw).mul_(1 / math.sqrt(h))) for _ in range(3)]
            if options.check:
                # Layer two exercises forward's aligned layout copy throughout the stack.
                parameters[1] = parameters[1][0].contiguous(), parameters[1][1]
            for step in range(options.num_iterations):
                with torch.cuda.nvtx.range("meon/training/step"):
                    training_step(ep, parameters, step, options.check)
                if rank == 0:
                    print(f"Completed three-layer step {step + 1}/{options.num_iterations}", flush=True)
        if options.report_peak_memory:
            print(f"rank={rank} peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
                  f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}", flush=True)
    finally:
        if options.check:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
