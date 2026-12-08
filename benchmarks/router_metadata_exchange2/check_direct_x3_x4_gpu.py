"""Remote Hopper check: validate producer output BEFORE any exchange can repack it.

Run with python check_direct_x3_x4_gpu.py on either remote node. Requires one GPU.
Checks both destination slices, eager/graph launch, partial chunks, changing
lengths, and byte guards around the borrowed output buffer.
"""
import struct
import sys
from pathlib import Path

from reference import make_routes, metadata_two, splitmix64


def check_weighted_graph(torch, stream):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from metadata_cute import MetadataPlan, RouteGenerator
    from projection_validation import original_source_routes

    tokens, node, gpu = 257, 1, 3
    with torch.cuda.stream(stream):
        r = torch.arange(8, device="cuda", dtype=torch.int32).expand(tokens, 8).clone()
        original = torch.empty_like(r, dtype=torch.float32)
        packed = torch.empty(tokens * 8, device="cuda", dtype=torch.float32)
        slots = torch.empty(tokens * 8, device="cuda", dtype=torch.uint8)
        plan = MetadataPlan(r, gpu, weights=(original, packed), expert_slots=slots)
        r_arg, w_arg = from_dlpack(r), from_dlpack(original)
        cu_stream = cuda.CUstream(stream.cuda_stream)
        generate = cute.compile(RouteGenerator(node, gpu), r_arg, cutlass.Uint64(0), cu_stream, w_arg)
        generate(r_arg, cutlass.Uint64(0), cu_stream, w_arg)
        plan.launch(stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        plan.launch(stream)
    for seed, hot in ((2**64 - 1, False), (17, True), (1234, False)):
        routes = make_routes(tokens, seed, "hot-high" if hot else "affine")
        salt = splitmix64(seed ^ (node << 32) ^ gpu ^ 0xD1B54A32D192ED03)
        weights = []
        for token in range(tokens):
            draws = [1 + (splitmix64(salt ^ splitmix64(token * 8 + k)) >> 40) for k in range(8)]
            total = sum(draws)
            weights.append([value / total for value in draws])
        expected = torch.tensor(weights, dtype=torch.float32)
        with torch.cuda.stream(stream):
            generate(r_arg, cutlass.Uint64(seed), cu_stream, w_arg)
            if hot:
                r.copy_(torch.tensor(routes, dtype=torch.int32))
            graph.replay()
        stream.synchronize()
        if r.cpu().tolist() != routes or not torch.equal(original.cpu(), expected):
            raise AssertionError("generated top-8 assignments or normalized FP32 weights differ")
        source_weights = expected.tolist()
        expert_rows, expert_weights, expected_slots = [], [], []
        for dest in range(16):
            entries = original_source_routes(routes, source_weights, source_gpu=gpu,
                                             destination_node=dest // 8, destination_gpu=dest % 8,
                                             num_nodes=2, gpus_per_node=8, num_experts=128)
            for expert, row, weight, token in sorted(entries):
                expected_slots.append(routes[token].index(dest * 8 + expert))
                expert_rows.append(row)
                expert_weights.append(weight)
        if slots.cpu().tolist() != expected_slots:
            raise AssertionError("expert-list slots differ from the original router assignments")
        if plan.expert_token_indices.cpu().tolist() != expert_rows or packed.cpu().tolist() != expert_weights:
            raise AssertionError("packed expert index/weight mismatch on weighted graph replay")
    print("passed weighted generation and expert-list graph replay", flush=True)


def main():
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "metadata"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from metadata_cute import MetadataPlan

    torch.cuda.set_device(0)
    stream = torch.cuda.Stream()
    check_weighted_graph(torch, stream)
    source = 3  # Test nonzero source-relative mask ordering on physical GPU 0.
    guard, sentinel = 64, 0xA5
    for tokens in (1, 33, 257, 8193):
        for remote in (0, 1):
            for mode in ("eager", "graph"):
                with torch.cuda.stream(stream):
                    r = torch.arange(8, dtype=torch.int32, device="cuda").expand(tokens, 8).clone()
                    storage = torch.full((2 * guard + 5 * tokens,), sentinel,
                                         dtype=torch.uint8, device="cuda")
                    plan = MetadataPlan(r, source, rdma_x3_x4_payload=storage.data_ptr() + guard,
                                        remote_output_node=remote)
                    plan.launch(stream)
                stream.synchronize()
                graph = None
                if mode == "graph":
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        plan.launch(stream)
                for iteration, pattern in enumerate(("affine", "hot-low", "hot-high", "affine")):
                    routes = make_routes(tokens, 1234 + iteration, pattern)
                    offsets, values, x3, x4, node_offsets = metadata_two(routes, source)
                    with torch.cuda.stream(stream):
                        storage.fill_(sentinel)
                        r.copy_(torch.tensor(routes, dtype=torch.int32, device="cpu"))
                        if graph is None:
                            plan.launch(stream)
                        else:
                            graph.replay()
                    stream.synchronize()
                    first, last = node_offsets[remote:remote + 2]
                    payload = b"".join(struct.pack("<i", t) for t in x3[first:last]) + bytes(x4[first:last])
                    expected = bytes([sentinel]) * guard + payload
                    expected += bytes([sentinel]) * (guard + 5 * tokens - len(payload))
                    context = f"tokens={tokens} remote={remote} mode={mode} pattern={pattern}"
                    if bytes(storage.cpu().tolist()) != expected:
                        raise AssertionError(f"direct payload or guard mismatch: {context}")
                    actual = (plan.expert_offsets.cpu().tolist(),
                              plan.expert_token_indices[:len(values)].cpu().tolist(),
                              plan.x3[:len(x3)].cpu().tolist(), plan.x4[:len(x4)].cpu().tolist(),
                              plan.node_offsets.cpu().tolist())
                    if actual != (offsets, values, x3, x4, node_offsets):
                        raise AssertionError(f"canonical metadata changed: {context}")
                print(f"passed tokens={tokens} remote={remote} mode={mode}", flush=True)
                # Release captured pointers before their allocation owners.
                del graph, plan, storage


if __name__ == "__main__":
    main()
