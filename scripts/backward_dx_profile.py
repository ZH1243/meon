"""Measure the H800 training example in a full Nsight Systems SQLite export."""

import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3
from statistics import median


def grad_output_launch_ends(db):
    # run_meon.py calls randn_like(output) after forward returns, immediately before
    # backward_pass. Report 11 predates the NVTX range around that call. Match the
    # unique BF16 normal launch between two combines on this GPU in this process.
    rows = db.execute("""
        WITH combines AS (
            SELECT k.deviceId, k.globalPid, k.start, k.end,
                   lag(k.end) OVER (PARTITION BY k.deviceId, k.globalPid ORDER BY k.start) AS prev_end
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE s.value LIKE '%RegisterInterNodeKernel%'
        ), normals AS (
            SELECT k.deviceId, k.globalPid, r.start AS launch_start, r.end AS launch_end
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId
                AND k.globalPid = (r.globalTid & ~0xffffff)
            WHERE s.value LIKE '%normal_and_transform<c10::BFloat16%'
        )
        SELECT c.deviceId, c.globalPid, c.end, min(n.launch_end)
        FROM combines c JOIN normals n USING (deviceId, globalPid)
        WHERE n.launch_start >= c.prev_end AND n.launch_end <= c.start
        GROUP BY c.deviceId, c.globalPid, c.end HAVING count(*) = 1
    """)
    return {(device, pid, end): launch_end for device, pid, end, launch_end in rows}


def measure(db, expected_repacks):
    # NVTX encloses the CPU launch. The GPU can finish outside that range.
    tagged = db.execute("""
        SELECT k.deviceId, k.globalPid, coalesce(n.text, label.value), k.start, k.end,
               k.streamId, name.value
        FROM NVTX_EVENTS n LEFT JOIN StringIds label ON label.id = n.textId
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid = n.globalTid
            AND r.start BETWEEN n.start AND n.end
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = r.correlationId
            AND k.globalPid = (r.globalTid & ~0xffffff)
        JOIN StringIds name ON name.id = k.shortName
        WHERE coalesce(n.text, label.value) IN (
            'meon/setup/backward_warmup', 'meon/forward/pack_input', 'meon/backward/pack_input', 'meon/backward/repack_w1',
            'meon/backward/up_act_grad', 'meon/backward/inter_node_combine')
    """)
    ranks = defaultdict(lambda: defaultdict(set))
    for device, pid, scope, start, end, stream, name in tagged:
        kind = "forward_pack" if scope == "meon/forward/pack_input" else scope.rsplit("/", 1)[1]
        if kind == "up_act_grad" and "GemmDefaultSm90" not in name:
            continue  # The producer also resets its wave workspace.
        if kind == "inter_node_combine" and "InterNode" not in name:
            continue
        ranks[device, pid][kind].add((start, end, stream))

    # Report 11 predates the two inner ranges. Identify the original BF16
    # TensorIterator copy by its full launch size (8 * 2I * D elements).
    for device, pid, start, end, stream, name in db.execute("""
        SELECT k.deviceId, k.globalPid, k.start, k.end, k.streamId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
        WHERE s.value LIKE '%vectorized_gather_kernel<(int)16, int>%'
           OR (s.value LIKE '%direct_copy_kernel_cuda%c10::BFloat16%'
               AND k.gridX = 458752 AND k.gridY = 1 AND k.gridZ = 1
               AND k.blockX = 128 AND k.blockY = 1 AND k.blockZ = 1)
    """):
        kind = "report11_gather" if "vectorized_gather_kernel" in name else "repack_w1"
        ranks[device, pid][kind].add((start, end, stream))

    api = defaultdict(list)
    for pid, start, end in db.execute("""
        SELECT n.globalTid & ~0xffffff, n.start, n.end
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
        WHERE coalesce(n.text, s.value) = 'meon/backward_pass' ORDER BY n.start
    """):
        api[pid].append((start, end))

    grad_launches = grad_output_launch_ends(db)
    samples = []
    warmup_copies = 0
    for (device, pid), events in sorted(ranks.items()):
        forward_packs = events["forward_pack"]
        packs = sorted(forward_packs or events["pack_input"] or events["report11_gather"])
        dx_kernels = sorted(events["up_act_grad"])
        finals = sorted(events["inter_node_combine"])
        copies = events["repack_w1"]
        warmup = len(copies & events["backward_warmup"])
        if not events["backward_warmup"] or warmup != expected_repacks:
            raise ValueError(f"GPU {device} warmup missing or unexpected repack count {warmup}")
        if not packs or not len(packs) == len(dx_kernels) == len(finals):
            raise ValueError(f"GPU {device} gather/dX/final counts {len(packs)}/{len(dx_kernels)}/{len(finals)}")
        if api[pid] and len(api[pid]) != len(packs):
            raise ValueError(f"GPU {device} missing backward API range")
        warmup_copies += warmup
        for step, (pack, gemm, final) in enumerate(zip(packs, dx_kernels, finals)):
            if not pack[1] <= gemm[0] <= final[0]:
                raise ValueError(f"GPU {device} step {step} backward kernels out of order")
            repacks = [end - start for start, end, stream in copies
                       if pack[1] <= start <= end <= gemm[0] and stream == pack[2]]
            if len(repacks) != expected_repacks:
                raise ValueError(f"GPU {device} step {step} found {len(repacks)} W1 repacks")
            row = dict(step=step, repacks=len(repacks), repack_ms=sum(repacks) / 1e6,
                       dx_kernel_ms=(gemm[1] - gemm[0]) / 1e6,
                       dx_to_final_ms=(final[1] - gemm[0]) / 1e6,
                       pack_to_final_ms=(final[1] - pack[0]) / 1e6)
            if api[pid]:
                start, end = api[pid][step]
                pack_in_order = pack[1] <= start if forward_packs else start <= pack[0]
                if not pack_in_order or not start <= gemm[0] <= final[1] <= end:
                    raise ValueError(f"GPU {device} step {step} outside backward API range")
                row["api_to_final_ms"] = (final[1] - start) / 1e6
            grad_end = grad_launches.get((device, pid, final[1]))
            entry = api[pid][step][0] if api[pid] else pack[0]
            if grad_end is not None and grad_end <= entry:
                row["grad_output_launch_to_final_ms"] = (final[1] - grad_end) / 1e6
            samples.append(row)
    if not samples:
        raise ValueError("no training steps found in the CUDA/NVTX capture")
    print(f"GPUs={len(ranks)} warmup_repacks={warmup_copies}")
    for name, rows in [("all", samples), ("steps_after_0", [r for r in samples if r["step"]])]:
        if rows:
            fields = [k for k in rows[0] if k.endswith("_ms") and all(k in r for r in rows)]
            timings = " ".join(f"{k}={median(r[k] for r in rows):.3f}" for k in fields)
            print(f"{name} rank_iterations={len(rows)} repacks={sum(r['repacks'] for r in rows)} {timings}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expect-repacks", type=int, choices=(0, 1), required=True,
                        help="expected W1 copies per rank in warmup and in each training step")
    args = parser.parse_args()
    with sqlite3.connect(args.report.resolve().as_uri() + "?mode=ro", uri=True) as db:
        measure(db, args.expect_repacks)
