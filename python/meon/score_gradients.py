"""Return one gradient per selected expert, retaining the source's top-k slot."""

import ctypes

import torch

from rdma_proxy_worker import local_route_positions


class ScoreReturnStorage:
    """Each domain has one contiguous dX allocation followed by its FP32 score rows."""

    def __init__(self, torch, like, domains, rows, width, score_columns=8):
        self.row_elements = width + score_columns * 4 // like.element_size()
        self.storage = like.new_empty((domains, rows * self.row_elements))
        split = rows * width
        self.payload = self.storage[:, :split]
        self.scores = self.storage[:, split:].view(torch.float32).view(domains, rows, score_columns)


def score_slot_bits(top_k):
    # Keep the original three-bit encoding through top-8.
    return 4 if top_k > 8 else 3


def decode_packed_score_codes(codes, top_k=8):
    """Decode forward scatter codes into source-buffer indices and original top-k slots."""
    words = codes.long()
    if not codes.numel():
        return words, words
    if codes.dtype == torch.int16:
        words.bitwise_and_(0xffff)  # Unsigned widening on older PyTorch.
    bits = score_slot_bits(top_k)
    return words >> bits, words & ((1 << bits) - 1)


def packed_score_slots(metadata, up, down):
    """Return device indices in the same packed order as the forward scatter addresses."""
    codes = getattr(down, "packed_score_codes", None)
    if codes is not None:
        return decode_packed_score_codes(codes, getattr(metadata, "top_k", 8))

    # Compatibility path for scatter implementations without forward score codes.
    device = up.work_table.device
    records = metadata.route_view_buffers[0]
    lists = [records[node * metadata.config.num_gpus_per_node + gpu] for node, gpu in up.source_pairs]
    if sum(r.count for r in lists) != down.routes:
        raise RuntimeError("score metadata and packed expert row counts disagree")
    if not down.routes:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    # The v4 expert record carries count indices, count FP32 weights, then count
    # uint8 slots. The successful forward wait owns the records until retirement.
    packed = torch.empty(down.routes, dtype=torch.uint8, device="cpu")
    offsets = []
    start = 0
    for r in lists:
        offsets.append(start)
        if r.count:
            slot_bytes = ctypes.addressof(r.indices.contents) + 2 * r.count * ctypes.sizeof(ctypes.c_int32)
            ctypes.memmove(packed.data_ptr() + start, slot_bytes, r.count)
            start += r.count
    sources, positions = local_route_positions(torch, up.work_table, len(lists), down.routes, down.combine_n_groups)
    offsets = torch.tensor(offsets, device=device)
    return sources, packed.to(device)[offsets[sources] + positions].long()


def scatter_score_gradients(down, sources, slots, partials):
    """Use the actual tile-zero scatter addresses, including native threaded scatter."""
    scores = down.score_storage.scores
    scores.zero_()
    if down.routes:
        addresses = down.inputs.scatter_row_addresses[:down.routes, 0]
        tile_bytes = down.combine_tile_n * down.weights.element_size()
        rows = (addresses - down.score_bases[sources]) // tile_bytes
        scores[sources, rows, slots] = partials.sum(dim=1)
