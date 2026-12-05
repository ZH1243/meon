import torch
from torch.autograd.function import once_differentiable


class MoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, proxy, can_backward, x, expert_ids, scores, w1, w2):
        output, ctx.forward_context = proxy._forward(x, expert_ids, scores, w1, w2, can_backward)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        saved = ctx.forward_context
        dx, dw1, dw2, ds = saved._proxy.backward_pass(grad_output, saved)
        return None, None, dx, None, ds, dw1, dw2
