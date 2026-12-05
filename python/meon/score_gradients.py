"""Return one gradient per selected expert, retaining the source's top-k slot."""

import torch

from rdma_proxy_worker import local_route_positions


def outgoing_slots(ids, x3, node_offsets, experts_per_node):
    """Invert the metadata scatter using the actual forward x3, including tie order."""
    slots = torch.arange(ids.shape[1], device=ids.device)
    assignments, experts = [], []
    for node, (start, end) in enumerate(zip(node_offsets, node_offsets[1:])):
        tokens = x3[start:end].long()
        selected = ids[tokens]
        keep = selected // experts_per_node == node
        assignments.append((tokens[:, None] * ids.shape[1] + slots)[keep])
        experts.append(selected[keep])
    # Each global expert's list visits tokens in its destination node's x3 order.
    order = torch.argsort(torch.cat(experts), stable=True)
    return torch.cat(assignments)[order]


def expert_score_gradients(pool, indices, weights, activations, offsets):
    """Dot each unweighted forward activation with dO @ W2.T in FP32."""
    values = activations.new_empty(len(activations), dtype=torch.float32)
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        weight = weights[expert].float().T
        for first in range(start, end, 512):
            rows = slice(first, min(first + 512, end))
            grad = pool.index_select(0, indices[rows]).float() @ weight
            values[rows] = (grad * activations[rows].float()).sum(dim=1)
    return values


def return_score_gradients(dist, group, values, source_ranks, positions, expert_offsets,
                           original_slots, output):
    """Exchange FP32 expert-list prefixes on the existing CPU control group."""
    world = dist.get_world_size(group=group)
    send_counts = torch.bincount(source_ranks, minlength=world).tolist()
    experts_per_rank = (len(expert_offsets) - 1) // world
    boundaries = expert_offsets[::experts_per_rank]
    recv_counts = [end - start for start, end in zip(boundaries, boundaries[1:])]
    # List positions start at zero independently for every source/destination pair.
    order = (source_ranks * (output.numel() + 1) + positions).argsort()
    send = values[order].cpu()
    recv = torch.empty(sum(recv_counts), dtype=torch.float32, device="cpu")
    dist.all_to_all_single(recv, send, output_split_sizes=recv_counts,
                           input_split_sizes=send_counts, group=group)
    output.view(-1).index_copy_(0, original_slots, recv.to(output.device))


def compute_score_gradients(metadata, up, down, activations, output):
    rows = down.routes
    offsets = down.inputs.cu_seqlens_m.tolist() if rows else [0] * (len(down.weights) + 1)
    values = expert_score_gradients(up.x_pool, up.pooled_a_idx[:rows], down.weights, activations, offsets)
    sources, positions = local_route_positions(torch, up.work_table, len(up.source_pairs),
                                              rows, down.combine_n_groups)
    local_size = metadata.config.num_gpus_per_node
    ranks = torch.tensor([node * local_size + gpu for node, gpu in up.source_pairs], device=values.device)
    plan = metadata.plan
    slots = outgoing_slots(metadata.r, plan.x3, plan.node_offsets.tolist(), len(down.weights) * local_size)
    return_score_gradients(metadata.dist, metadata.group, values, ranks[sources], positions,
                           plan.expert_offsets.tolist(), slots, output)
