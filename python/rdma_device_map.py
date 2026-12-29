"""Choose one active RDMA device per local CUDA ordinal at worker startup."""

import json
from pathlib import Path
import re
import subprocess


DISTANCE = ("PIX", "PXB", "PHB", "NODE", "SYS")


def _rdma_port(proxy_args):
    for arg in reversed(proxy_args):
        if arg.startswith("--rdma_port="):
            return int(arg.split("=", 1)[1])
    for index in reversed(range(len(proxy_args) - 1)):
        if proxy_args[index] in ("--config", "-c"):
            return int(json.loads(Path(proxy_args[index + 1]).read_text()).get("rdma_port", 1))
    return 1


def _query(*command):
    return subprocess.check_output(command, text=True, timeout=15)


def _cuda_uuids(devices):
    import torch

    return [str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix("gpu-")
            for device in devices]


def _gpu_labels(devices):
    inventory = _query("nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader")
    labels = {uuid.lower().removeprefix("gpu-"): f"GPU{index}"
              for index, uuid in re.findall(r"^\s*(\d+),\s*(\S+)", inventory, re.MULTILINE)}
    result = []
    for device, uuid in zip(devices, _cuda_uuids(devices)):
        if uuid not in labels:
            raise ValueError(f"could not match cuda:{device} UUID {uuid} to nvidia-smi")
        result.append(labels[uuid])
    if len(set(result)) != len(devices):
        raise ValueError("CUDA_DEVICE_MAP must select distinct GPUs")
    return result


def _active_nics(links, port):
    active = set()
    for line in links.splitlines():
        match = re.match(r"\s*link\s+([^/\s]+)/(\d+)\s+state\s+ACTIVE\b(?:\s+physical_state\s+(\S+))?", line)
        if match and int(match[2]) == port and match[3] in (None, "LINK_UP"):
            active.add(match[1])
    return active


def _gpu_paths(topology, labels, active):
    legend = dict(re.findall(r"^\s*(NIC\d+):\s*(\S+)", topology, re.MULTILINE))
    lines = [line.split() for line in topology.splitlines() if re.match(r"\s*GPU\d+\s", line)]
    header = lines[0] if lines else []
    columns = [(index, legend[key]) for index, key in enumerate(header)
               if key in legend and legend[key] in active]
    if not columns:
        raise ValueError("no active RDMA devices matched the nvidia-smi topo -m NIC legend")
    rows = {label: values for label, *values in lines[1:]}
    paths = []
    for label in labels:
        row = rows.get(label, [])
        if len(row) <= columns[-1][0]:
            raise ValueError(f"missing or incomplete nvidia-smi topo -m row for {label}")
        paths.append({name: row[index] for index, name in columns if row[index] in DISTANCE})
    return paths


def _assign(paths):
    """Keep the best assignment per GPU subset, minimizing worst paths first, then NIC names."""
    best = {0: ((), ("",) * len(paths))}
    for name in sorted(set().union(*paths)):
        for mask, (cost, assigned) in list(best.items()):
            for rank, row in enumerate(paths):
                if assigned[rank] or name not in row:
                    continue
                updated = mask | (1 << rank)
                distances = tuple(sorted((*cost, DISTANCE.index(row[name])), reverse=True))
                candidate = distances, assigned[:rank] + (name,) + assigned[rank + 1:]
                if updated not in best or candidate < best[updated]:
                    best[updated] = candidate
    full = (1 << len(paths)) - 1
    if full not in best:
        raise ValueError(f"no one-to-one assignment of active RDMA devices to {len(paths)} local GPUs")
    return best[full][1]


def discover_rdma_map(devices, proxy_args):
    """Match actual CUDA ordinals, including visibility reordering, to the host's GPU rows."""
    try:
        if len(devices) > 8 or any(device < 0 for device in devices):
            raise ValueError("automatic mapping supports at most eight nonnegative CUDA ordinals")
        port = _rdma_port(proxy_args)
        labels = _gpu_labels(devices)
        active = _active_nics(_query("rdma", "link", "show"), port)
        if not active:
            raise ValueError(f"rdma link show found no active devices on port {port}")
        paths = _gpu_paths(_query("nvidia-smi", "topo", "-m"), labels, active)
        names = _assign(paths)
        return ",".join(names), ",".join(row[name] for row, name in zip(paths, names))
    except (OSError, subprocess.SubprocessError, ImportError, AttributeError, AssertionError,
            RuntimeError, ValueError) as error:
        raise RuntimeError(f"automatic RDMA mapping failed: {error}. "
                           "Set RDMA_DEVICE_MAP or --rdma-device-map explicitly.") from error
