"""Routing for the three-layer caller-buffer examples."""

import torch
import torch.distributed as dist

from run_meon2 import NUM_LAYERS


def agree_fixed_schedule(options):
    """Check the example's collective sequence once before the first forward."""
    schedule = (options.num_iterations, options.check, options.report_timings)
    if hasattr(options, "backward_barrier"):
        schedule += (options.backward_barrier,)
    schedules = [None] * dist.get_world_size()
    dist.all_gather_object(schedules, schedule)
    if any(other != schedule for other in schedules):
        raise ValueError("fixed-order ranks must agree on --num_iterations, --check, --report-timings "
                         f"and the backward barrier setting (received {schedules})")


def layer_route(ep, step, layer, check):
    logits = torch.randn(ep.num_tokens, ep.num_experts, device=ep.device)
    world = ep.world_size
    local = ep.num_experts // world
    if check and (layer + step) % NUM_LAYERS == 1:
        logits.view(ep.num_tokens, world, local)[:, 1::2].fill_(-torch.inf)
    selected, ids = logits.topk(ep.top_k)
    scores = selected.softmax(dim=-1)
    if check:
        # Share return rows and include a zero score. When K exceeds the
        # local expert count, spill onto even ranks to keep odd ranks empty.
        slots = (torch.arange(ep.top_k, device=ep.device) + layer).remainder(ep.top_k)
        ids[:2] = (layer + slots // local) * (2 * local) + slots % local
        scores[:2, layer] = 0
    return ids, scores
