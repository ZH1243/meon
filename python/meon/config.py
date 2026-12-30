"""Resolve the library profile through the torchrun worker's argument parser."""

import argparse
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import sys

import rdma_proxy_worker as worker
from ._resources import data_root


class _LibraryParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _apply_options(argv, options, parser):
    if "num_forward_calls" in options and "num_iterations" in options:
        raise TypeError("pass only one of num_forward_calls and num_iterations")
    for key, value in options.items():
        if key in ("config", "config_path"):
            argv.extend(["--config", os.fspath(value)])
            continue
        name = "--" + key.replace("_", "-")
        action = parser._option_string_actions.get(name)
        if action is None:
            # Native settings use underscores and the --key=value syntax.
            value = str(value).lower() if isinstance(value, bool) else str(value)
            argv.append(f"--{key.replace('-', '_')}={value}")
        elif isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                raise TypeError(f"{key} requires a boolean")
            argv.append(name if value else "--no-" + name[2:])
        elif isinstance(action, argparse._StoreTrueAction):
            if not isinstance(value, bool):
                raise TypeError(f"{key} requires a boolean")
            argv[:] = [arg for arg in argv if arg != name]
            if value:
                argv.append(name)
        else:
            argv.append(f"{name}={value}")


def _profile_args(directory, default, selected):
    # Defaults always come from Meon. An explicit filename can also name a
    # sibling of the bundled profiles when absent from the working directory.
    path = directory / default if selected is None else Path(selected)
    if len(path.parts) == 1 and not path.exists() and (directory / path).is_file():
        path = directory / path
    return path.read_text().splitlines()


def resolve_config(config, overrides, *, enable_backward=True, base_args_file=None, training_args_file=None,
                   persistent=False, statistics_mode=None, statistics_capacity=1024):
    if not isinstance(persistent, bool):
        raise ValueError("persistent must be a bool")
    if statistics_mode is None and persistent:
        statistics_mode = "disabled"
    if statistics_mode is not None and statistics_mode not in ("disabled", "bounded", "full"):
        raise ValueError("statistics_mode must be disabled, bounded or full")
    if type(statistics_capacity) is not int or not 0 < statistics_capacity <= sys.maxsize:
        raise ValueError("statistics_capacity must be a positive integer within the platform size limit")
    root = Path(__file__).resolve().parents[2]
    data = data_root() / "config"
    local_size = worker.environment_integer("LOCAL_WORLD_SIZE")
    world_size = worker.environment_integer("WORLD_SIZE")
    if local_size != 8 or world_size not in (8, 16):
        raise ValueError("the training session requires one or two torchrun nodes of eight GPUs each")
    single = world_size == local_size
    node = int(os.environ.get("GROUP_RANK", worker.environment_integer("RANK") // local_size))
    library = Path(os.environ.get("RDMA_PROXY_BUILD_DIR", root / "build-hopper")) / "librdma_cpu_proxy.so"
    if "RDMA_PROXY_BUILD_DIR" not in os.environ:
        for libdir in ("lib", "lib64"):
            installed = Path(sys.prefix) / libdir / library.name
            if installed.is_file():
                library = installed
                break
    default_config = "single_node_config.json" if single else f"node{node}_config.json"
    profiles = (_profile_args(data, "two_node_torchrun.args", base_args_file)
                + _profile_args(data, "h800_training.args", training_args_file))
    if single:
        # Keep the same compute/NVLink profile. torchrun supplies num_nodes.
        profiles = [arg for arg in profiles if arg not in (
            "--rdma-return-token-results", "--check-rdma-return-token-results")
            and not arg.startswith(("--num_nodes=", "--router_benchmark_early_forward_rdma_enabled="))]
        profiles.append("--router_benchmark_early_forward_rdma_enabled=false")
    argv = [
        "--config", os.environ.get("RDMA_PROXY_CONFIG", str(data / default_config)),
        f"--library={library}",
        *profiles,
        "--gemm-arch=" + os.environ.get("RDMA_PROXY_GEMM_ARCH", "hopper"),
    ]
    for env, name in (("PEER_HOST", "peer_host"), ("RDMA_GID_INDEX", "gid_index"), ("RDMA_PORT", "rdma_port")):
        if os.environ.get(env) and not (single and env == "PEER_HOST"):
            argv.append(f"--{name}={os.environ[env]}")
    parser = worker.worker_parser(_LibraryParser)
    # These govern admission in Proxy, before the worker runs a pass.
    parser.add_argument("--fixed-order", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--epoch-receivers", action=argparse.BooleanOptionalAction, default=False)
    # Python owns the timing events on the concurrent path. Pass one policy
    # through to the native argument builder, including the finite default.
    parser.set_defaults(statistics_mode=statistics_mode, statistics_capacity=statistics_capacity)
    if isinstance(config, Mapping):
        _apply_options(argv, config, parser)
    elif isinstance(config, (str, os.PathLike)):
        argv.extend(["--config", os.fspath(config)])
    elif isinstance(config, Sequence):
        argv.extend(config)
    elif config is not None:
        raise TypeError("config must be an option mapping, worker argument sequence, or node JSON path")
    _apply_options(argv, overrides, parser)
    if persistent:
        # Replace both profile aliases. A pre-persistent library ignores new
        # native keys but rejects zero for dynamic routing before opening peers.
        argv.append("--num_forward_calls=0")
    if enable_backward is False:
        # benchmark_backward controls native dispatch. Override the other native
        # backward switches too, including values inherited from a node JSON.
        _apply_options(argv, {"benchmark_backward": False, "backward_dx_use_forward_w1": False,
                              "backward_down_act_pingpong": False,
                              "router_backward_combine_enabled": False, "router_delayed_backward_enabled": False}, parser)
    args, native_args, rank = worker.parse_worker_options(argv, parser)
    if (args.dry_run or not args.benchmark_metadata_exchange or not args.pooled_up_gemm
            or args.grouped_gemm_activation != "swiglu" or not args.inter_node_combine or not args.weighted_contributions
            or not args.benchmark_prepare_first_iteration or not args.cpu_scatter_preparation
            or args.cpu_scatter_publication != "threaded"):
        raise ValueError("the embedded API requires weighted pooled Hopper SwiGLU and inter-node combine with prepared "
                         "first-iteration compute and threaded CPU scatter")
    if enable_backward is True and not args.benchmark_backward:
        raise ValueError("enable_backward=True requires the benchmark backward pipeline")
    if persistent:
        # Native config resolves token_dimension (including JSON-only values)
        # and returns the effective ceiling via rdma_proxy_get_num_iterations.
        native_args.append(f"--persistent_return_group_columns={args.down_tile_n * args.down_max_swizzle_size}")
    return args, native_args, rank
