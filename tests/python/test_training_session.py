import ctypes
import contextlib
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import meon
from rdma_proxy_worker import ForwardCall, worker_parser
from meon.config import resolve_config
from meon.control import BACKWARD, CLOSE_ALL, DIAGNOSE, FINISH_SAVED, PROCEED, SAVED_FORWARD, TrainingControl

try:
    import torch
except ImportError:
    torch = None


@patch.dict(os.environ, RDMA_DEVICE_MAP="nic0,nic1,nic2,nic3,nic4,nic5,nic6,nic7")
class ConfigurationTests(unittest.TestCase):
    def test_forward_launch_budgets_in_training_and_forward_only(self):
        from intra_node_combine import combine_budgets

        with patch.dict(os.environ, RANK="0", LOCAL_RANK="0", GROUP_RANK="0", LOCAL_WORLD_SIZE="8", WORLD_SIZE="16"), \
                TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.args"
            profile.write_text((ROOT / "config/h800_training.args").read_text().rstrip() +
                               "\n--forward-down-sm-count=120\n--forward-intra-node-combine-ctas=12\n")
            for training in (True, False):
                _, native, _ = resolve_config([], {}, enable_backward=training)
                for selected, flags, overrides, expected in (
                        (None, [], {}, (124, 8)),
                        (None, ["--forward-down-sm-count=116"], {}, (116, 8)),
                        (None, [], {"forward_intra_node_combine_ctas": 4}, (124, 4)),
                        (profile, [], {}, (120, 12)),
                        (profile, ["--forward-down-sm-count=128"], {"forward_intra_node_combine_ctas": 4}, (128, 4))):
                    with self.subTest(training=training, expected=expected):
                        args, other, _ = resolve_config(flags, overrides, training_args_file=selected,
                                                        enable_backward=training)
                        self.assertEqual(combine_budgets(132, args), (expected, (124, 8) if training else None))
                        self.assertEqual((args.down_sm_count, args.intra_node_combine_ctas), (124, 8))
                        self.assertEqual(other, native)
                args, _, _ = resolve_config(["--down-sm-count=128", "--intra-node-combine-ctas=4"], {},
                                             enable_backward=training)
                self.assertEqual(combine_budgets(132, args), ((128, 4), (128, 4) if training else None))
            for flags, message in (
                    (["--forward-down-sm-count=0"], "forward-down-sm-count"),
                    (["--forward-down-sm-count=121", "--down-cluster-m=2"], "divisible by --down-cluster-m"),
                    (["--forward-intra-node-combine-ctas=-1"], "forward-intra-node-combine-ctas"),
                    (["--forward-intra-node-combine-ctas=7", "--intra-node-combine-match-down-cluster",
                      "--down-cluster-m=2"], "divisible by cluster M")):
                with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                    resolve_config(flags, {})

    def test_forward_input_copy_is_opt_in_and_stays_out_of_native_argv(self):
        with patch.dict(os.environ, RANK="0", LOCAL_RANK="0", GROUP_RANK="0", LOCAL_WORLD_SIZE="8", WORLD_SIZE="16"):
            for training in (True, False):
                for cli, overrides, expected in (
                        ([], {}, False),
                        (["--overlap-forward-input-copy"], {}, True),
                        ([], {"overlap_forward_input_copy": True}, True),
                        (["--overlap-forward-input-copy"], {"overlap_forward_input_copy": False}, False),
                        (["--overlap-forward-input-copy", "--no-overlap-forward-input-copy"], {}, False)):
                    args, native, _ = resolve_config(cli, overrides, enable_backward=training, persistent=True)
                    self.assertIs(args.overlap_forward_input_copy, expected)
                    self.assertFalse(any("overlap_forward_input_copy" in arg.replace("-", "_") for arg in native))

    def test_persistent_profile_budget_and_statistics_options(self):
        env = dict(RANK="0", LOCAL_RANK="0", GROUP_RANK="0", LOCAL_WORLD_SIZE="8", WORLD_SIZE="16")
        with patch.dict(os.environ, env):
            for backward in (False, True):
                args, native, _ = resolve_config(["--num_iterations=42", "--num_forward_calls=2"],
                                                 {"num_forward_calls": 8}, enable_backward=backward, persistent=True)
                self.assertEqual(args.statistics_mode, "disabled")
                self.assertIn("--statistics_mode=disabled", native)
                self.assertIn("--persistent_return_group_columns=512", native)
                self.assertEqual([v for v in native if v.startswith(("--num_forward_calls=", "--num_iterations="))],
                                 ["--num_iterations=0"])
            for persistent in (False, True):
                for mode in ("disabled", "bounded", "full"):
                    args, native, _ = resolve_config(None, {}, persistent=persistent, statistics_mode=mode,
                                                     statistics_capacity=7)
                    self.assertEqual(args.statistics_mode, mode)
                    self.assertIn(f"--statistics_mode={mode}", native)
                    self.assertIn("--statistics_capacity=7", native)
                    if not persistent:
                        self.assertIn("--num_iterations=5", native)
            for key, value in (("persistent", 1), ("statistics_mode", "rolling"), ("statistics_mode", False),
                               ("statistics_capacity", True), ("statistics_capacity", 0), ("statistics_capacity", -1),
                               ("statistics_capacity", 1.5), ("statistics_capacity", 2**64)):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    meon.initialize_proxy(**{key: value})

    @unittest.skipUnless(os.environ.get("MEON_TEST_PROXY_LIBRARY"), "set MEON_TEST_PROXY_LIBRARY to a mock build")
    def test_native_persistent_ceiling_from_effective_hopper_geometry(self):
        import rdma_proxy_worker as worker

        lib = worker.load_proxy_library(Path(os.environ["MEON_TEST_PROXY_LIBRARY"]).resolve())
        for world, rank in ((8, 7), (16, 0), (16, 15)):
            env = dict(RANK=str(rank), LOCAL_RANK=str(rank % 8), GROUP_RANK=str(rank // 8),
                       LOCAL_WORLD_SIZE="8", WORLD_SIZE=str(world))
            for backward in (False, True):
                for width, tile, swizzle, groups in ((7168, 128, 4, 14), (1024, 128, 4, 2),
                                                     (1024, 64, 4, 4), (512, 128, 8, 1), (1152, 128, 4, 3)):
                    with self.subTest(world=world, rank=rank, backward=backward, groups=groups), patch.dict(os.environ, env):
                        options = dict(cpu_affinity="none", num_iterations=2, token_dimension=width,
                                       down_tile_n=tile, down_max_swizzle_size=swizzle)
                        _, native, _ = resolve_config(None, options, enable_backward=backward, persistent=True)
                        handle = lib.rdma_proxy_create(len(native), worker.encode_proxy_argv(native))
                        self.assertTrue(handle, worker.proxy_last_error(lib))
                        try:
                            budget = ctypes.c_uint64()
                            self.assertEqual(lib.rdma_proxy_get_num_iterations(handle, ctypes.byref(budget)), 0)
                            limit, stride = (1 << 30) - 1, groups * (2 if backward else 1)
                            self.assertLess(budget.value * stride, limit)
                            self.assertGreaterEqual((budget.value + 1) * stride, limit)
                            if width == 7168:
                                self.assertEqual(budget.value, 38347922 if backward else 76695844)
                        finally:
                            lib.rdma_proxy_destroy(handle)

    @unittest.skipUnless(os.environ.get("MEON_TEST_PROXY_LIBRARY"), "set MEON_TEST_PROXY_LIBRARY to a mock build")
    def test_routing_shape_from_profile_through_native_proxy(self):
        import rdma_proxy_worker as worker
        from benchmark_metadata_backend import BenchmarkMetadataBackend

        lib = worker.load_proxy_library(Path(os.environ["MEON_TEST_PROXY_LIBRARY"]).resolve())
        for world, rank in [(w, r) for w in (8, 16) for r in range(w)]:
            env = dict(RANK=str(rank), LOCAL_RANK=str(rank % 8), GROUP_RANK=str(rank // 8),
                       LOCAL_WORLD_SIZE="8", WORLD_SIZE=str(world))
            for backward in (False, True):
                for experts in (64, 128, 256):
                    for k in (4, 8, 16):
                        with self.subTest(world=world, rank=rank, backward=backward, experts=experts, k=k), patch.dict(os.environ, env):
                            argv = ["--inter-node-combine-per-group", "--down-output-reset=end-of-iteration",
                                    "--defer-iteration-completion", f"--num_experts={experts}", f"--top_k={k}"]
                            if backward:
                                argv.append("--backward-dx-use-forward-w1")
                            _, native, _ = resolve_config(argv, {"num_forward_calls": 15, "cpu_affinity": "none"},
                                                          enable_backward=backward)
                            native.append("--expert_gemm_device_capacity=9")
                            handle = lib.rdma_proxy_create(len(native), worker.encode_proxy_argv(native))
                            self.assertTrue(handle, worker.proxy_last_error(lib))
                            try:
                                backend = BenchmarkMetadataBackend(lib, handle, None, None, weighted=True)
                                self.assertEqual((backend.num_experts, backend.top_k), (experts, k))
                                self.assertEqual(backend.config.num_nodes, world // 8)
                            finally:
                                lib.rdma_proxy_destroy(handle)

    def test_single_node_h800_keeps_compute_and_local_returns(self):
        env = dict(RANK="7", LOCAL_RANK="7", GROUP_RANK="0", WORLD_SIZE="8", LOCAL_WORLD_SIZE="8",
                   PEER_HOST="unused.example")
        with patch.dict(os.environ, env):
            common = ["--inter-node-combine-per-group", "--defer-iteration-completion", "--no-check-router-inputs",
                      "--up-gemm-workspace-capacity-factor=1.5"]
            for backward in (False, True):
                flags = (["--backward-dx-use-forward-w1", "--reserve-saved-forward-slots=3",
                          "--saved-for-backward-slot-capacity-factor=1.5"] if backward else ["--trace-up-launch"])
                args, native, topology = resolve_config(common + flags, {}, enable_backward=backward)
                self.assertEqual((topology["num_nodes"], topology["world_size"], topology["node_rank"]), (1, 8, 0))
                self.assertEqual(Path(native[native.index("--config") + 1]).name, "single_node_config.json")
                self.assertNotIn("--num_nodes=2", native)
                self.assertNotIn("--peer_host=unused.example", native)
                self.assertIn("--router_benchmark_early_forward_rdma_enabled=false", native)
                self.assertIn("--num_tokens=8192", native)
                self.assertIn("--token_dimension=7168", native)
                self.assertTrue(args.intra_node_combine_publish_ready and args.inter_node_combine_per_group)
                self.assertTrue(args.benchmark_metadata_exchange and args.pooled_up_gemm and args.weighted_contributions)
                self.assertTrue(args.defer_iteration_completion and args.down_output_reset == "end-of-iteration")
                self.assertFalse(args.rdma_return_token_results or args.check_rdma_return_token_results)
                self.assertEqual((args.benchmark_backward, args.backward_dx_use_forward_w1), (backward, backward))
                self.assertEqual((args.expert_gemm_dimension, args.down_sm_count), (2048, 124))
            with self.assertRaisesRegex(ValueError, "at least two nodes"):
                resolve_config(["--rdma-return-token-results"], {})
            for world, local in (("4", "4"), ("8", "4"), ("24", "8")):
                with patch.dict(os.environ, WORLD_SIZE=world, LOCAL_WORLD_SIZE=local):
                    with self.assertRaisesRegex(ValueError, "one or two"):
                        resolve_config(None, {})

    def test_launch_profiles_can_be_replaced_independently(self):
        env = dict(RANK="15", GROUP_RANK="1", LOCAL_RANK="7", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env):
            base, training = Path(tmp) / "fabric.args", Path(tmp) / "workload.args"
            base.write_text((ROOT / "config/two_node_torchrun.args").read_text()
                            + "\n--no-check-router-inputs\n--down-sm-count=119\n")
            # Let the base file (or parser default) select input checking.
            training.write_text((ROOT / "config/h800_training.args").read_text().replace("--no-check-router-inputs\n", "")
                                + "\n--num_tokens=4096\n--down-sm-count=120\n")
            for backward in (True, False):
                for first, second, checks, sms, tokens in (
                        (base, None, False, 124, 8192),
                        (None, str(training), True, 120, 4096),
                        (base, str(training), False, 120, 4096)):
                    with self.subTest(base=first, training=second, backward=backward):
                        args, native, _ = resolve_config(None, {}, enable_backward=backward,
                                                         base_args_file=first, training_args_file=second)
                        self.assertEqual((args.check_router_inputs, args.down_sm_count), (checks, sms))
                        self.assertIs(args.benchmark_backward, backward)
                        self.assertIn("node1_config.json", native[native.index("--config") + 1])
                        flags = dict(arg[2:].split("=", 1) for arg in native if arg.startswith("--") and "=" in arg)
                        self.assertEqual(flags["num_tokens"], str(tokens))
                        self.assertFalse(any("args_file" in arg for arg in native))
            args, _, _ = resolve_config(["--down-sm-count=121", "--check-router-inputs"], {"down_sm_count": 122},
                                        base_args_file=base, training_args_file=training)
            self.assertEqual((args.down_sm_count, args.check_router_inputs), (122, True))

    def test_custom_profile_names_without_bundled_args(self):
        from meon import _resources

        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env):
            root = Path(tmp).resolve()
            (root / "metadata").mkdir()
            (root / "metadata/metadata_cute.py").touch()
            (root / "config").mkdir()
            for original, name in (("two_node_torchrun.args", "fabric.args"), ("h800_training.args", "workload.args")):
                (root / "config" / name).write_text((ROOT / "config" / original).read_text())
            with patch.object(_resources, "__file__", str(root / "python/meon/_resources.py")), \
                    patch("meon.config.data_root", _resources.data_root.__wrapped__):
                args, _, _ = resolve_config(None, {}, base_args_file="fabric.args", training_args_file="workload.args")
                self.assertTrue(args.benchmark_backward)
                with self.assertRaisesRegex(FileNotFoundError, "missing.args"):
                    meon.initialize_proxy(base_args_file="fabric.args", training_args_file=root / "missing.args")

    def test_forward_call_budget_profiles_and_alias_precedence(self):
        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with patch.dict(os.environ, env):
            for config, overrides, expected in (
                ([], {}, 5),
                (["--num_iterations=2", "--num_forward_calls=7"], {}, 7),
                (["--num_forward_calls=7", "--num_iterations=2"], {}, 2),
                ({"num_iterations": 4}, {"num_forward_calls": 9}, 9),
                ({"num_forward_calls": 8}, {"num_iterations": 3}, 3),
            ):
                with self.subTest(config=config, overrides=overrides):
                    args, native, _ = resolve_config(config, overrides)
                    self.assertEqual(args.num_forward_calls, expected)
                    budgets = [arg for arg in native if arg.startswith(("--num_iterations=", "--num_forward_calls="))]
                    self.assertEqual(budgets, [f"--num_iterations={expected}"])
            with self.assertRaisesRegex(TypeError, "num_forward_calls and num_iterations"):
                meon.initialize_proxy(num_forward_calls=9, num_iterations=3)

    def test_forward_only_overrides_h800_backward_settings_on_both_nodes(self):
        for rank in (0, 15):
            env = dict(RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                       WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            with patch.dict(os.environ, env):
                for config in ([], ["--benchmark-backward", "--backward-dx-use-forward-w1", "--backward-down-act-pingpong",
                                    "--router_backward_dispatch_enabled=true", "--router_backward_combine_enabled=true",
                                    "--router_delayed_backward_enabled=true"]):
                    args, native, _ = resolve_config(config, {"num_iterations": 3}, enable_backward=False)
                    flags = dict(arg[2:].split("=", 1) for arg in native if arg.startswith("--") and "=" in arg)
                    self.assertTrue(args.fixed_order and args.epoch_receivers)
                    self.assertFalse(args.benchmark_backward or args.backward_dx_use_forward_w1
                                     or args.backward_down_act_pingpong)
                    self.assertEqual(args.reserve_saved_forward_slots, 3)
                    self.assertEqual(flags["num_iterations"], "3")
                    for key in ("router_backward_dispatch", "router_backward_combine", "router_delayed_backward"):
                        self.assertEqual(flags[key + "_enabled"], "false")
                    self.assertTrue(args.inter_node_combine and args.pooled_up_gemm and args.weighted_contributions)

    def test_reservations_follow_worker_profiles_and_overrides(self):
        keys = ("reserve_saved_forward_slots", "saved_for_backward_slot_capacity_factor",
                "up_gemm_workspace_capacity_factor")
        flags = tuple("--" + key.replace("_", "-") for key in keys)
        self.assertTrue(set(keys).isdisjoint(inspect.signature(meon.initialize_proxy).parameters))

        def resolved(config=(), **overrides):
            args, native, _ = resolve_config(config, overrides)
            native_keys = {arg.split("=", 1)[0].lstrip("-").replace("-", "_") for arg in native}
            self.assertTrue(native_keys.isdisjoint(keys))
            return tuple(getattr(args, key) for key in keys)

        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env), \
                patch("meon.config.data_root", return_value=Path(tmp)):
            profiles = Path(tmp) / "config"
            profiles.mkdir()
            base, h800 = profiles / "two_node_torchrun.args", profiles / "h800_training.args"
            for path in (base, h800):
                lines = (ROOT / "config" / path.name).read_text().splitlines()
                path.write_text("".join(line + "\n" for line in lines if line.split("=", 1)[0] not in flags))
            self.assertEqual(resolved(), (0, 1.5, 1.5))
            with base.open("a") as profile:
                profile.write("--reserve-saved-forward-slots=2\n--saved-for-backward-slot-capacity-factor=0.75\n"
                              "--up-gemm-workspace-capacity-factor=1.25\n")
            self.assertEqual(resolved(), (2, 0.75, 1.25))
            with h800.open("a") as profile:
                profile.write("--reserve-saved-forward-slots=4\n--saved-for-backward-slot-capacity-factor=1.125\n"
                              "--up-gemm-workspace-capacity-factor=1.75\n")
            self.assertEqual(resolved(), (4, 1.125, 1.75))
            self.assertEqual(resolved(["--reserve-saved-forward-slots=0", "--up-gemm-workspace-capacity-factor=2"],
                                      saved_for_backward_slot_capacity_factor=0.5), (0, 0.5, 2))
            self.assertEqual(resolved({"reserve_saved_forward_slots": 6, "saved_row_capacity_factor": 2},
                                      reserve_saved_forward_slots=1), (1, 2, 1.75))

    def test_shared_up_workspace_factor_reaches_compute_only(self):
        from rdma_proxy_worker import compute_options

        flag = "--up-gemm-workspace-capacity-factor"
        key = "up_gemm_workspace_capacity_factor"
        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with patch.dict(os.environ, env):
            for config, overrides, expected in (
                    ([], {}, 1.5), ([flag, "2"], {}, 2), ({key: 0.5}, {}, 0.5),
                    ([flag + "=2"], {key: 1.25}, 1.25)):
                args, native, rank = resolve_config(config, overrides)
                self.assertEqual(compute_options(args, rank)[key], expected)
                self.assertFalse(any(key in arg.replace("-", "_") for arg in native))
            for value in (0, -1, float("inf"), float("nan")):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and positive"):
                    resolve_config([], {key: value})

    def test_h800_schedule_reaches_proxy_and_respects_overrides(self):
        flags = ["--epoch-receivers", "--fixed-order", "--backward-down-act-pingpong"]
        env = dict(RANK="15", GROUP_RANK="1", LOCAL_RANK="7", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with patch.dict(os.environ, env), patch("rdma_proxy_worker.import_torch_for_proxy"), \
                patch("rdma_proxy_worker.load_proxy_library"), patch("rdma_proxy_worker.proxy_iterations") as launch:
            for config, overrides, expected in (
                ([], {}, (True, True, True)),
                (flags, {}, (True, True, True)),
                (["--no-epoch-receivers"], {}, (False, True, True)),
                (["--no-fixed-order"], {}, (True, False, True)),
                ({"fixed_order": False, "epoch_receivers": False}, {"fixed_order": True}, (False, True, True)),
                (flags, {"epoch_receivers": False, "fixed_order": False}, (False, False, True)),
                ([], {"enable_backward": False}, (True, True, False)),
                (flags, {"enable_backward": False}, (True, True, False)),
                (["--no-fixed-order"], {"enable_backward": False}, (True, False, False)),
                (["--no-epoch-receivers"], {"enable_backward": False}, (False, True, False)),
                ([], {"enable_backward": False, "fixed_order": False, "epoch_receivers": False}, (False, False, False)),
            ):
                with self.subTest(config=config, overrides=overrides):
                    ep = meon.initialize_proxy(config, persistent=True, **overrides)
                    self.assertIs(launch.call_args.kwargs["training"], ep)
                    args = launch.call_args.kwargs["down_options"]
                    self.assertEqual((ep.epoch_receivers, ep.fixed_order, args.backward_down_act_pingpong), expected)
                    native = launch.call_args.args[1]
                    self.assertFalse(any(flag[2:] in arg.replace("_", "-") for flag in flags for arg in native))
            for key in ("fixed_order", "epoch_receivers"):
                with self.assertRaisesRegex(TypeError, f"{key} requires a boolean"):
                    meon.initialize_proxy(**{key: "false"})

    def test_schedule_defaults_follow_selected_profiles(self):
        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="8", LOCAL_WORLD_SIZE="8")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env):
            training = Path(tmp) / "training.args"
            flags = ("--fixed-order", "--epoch-receivers", "--backward-down-act-pingpong")
            lines = (ROOT / "config/h800_training.args").read_text().splitlines()
            training.write_text("".join(line + "\n" for line in lines if line not in flags))
            args, _, _ = resolve_config([], {}, training_args_file=training)
            self.assertFalse(args.fixed_order or args.epoch_receivers or args.backward_down_act_pingpong)
            with training.open("a") as profile:
                profile.write("--fixed-order\n--epoch-receivers\n--no-fixed-order\n")
            for backward in (False, True):
                args, _, _ = resolve_config([], {}, enable_backward=backward, training_args_file=training)
                self.assertEqual((args.fixed_order, args.epoch_receivers), (False, True))

    def test_backward_down_act_pingpong_changes_only_backward_geometry(self):
        flag = "--backward-down-act-pingpong"
        self.assertFalse(worker_parser().get_default("backward_down_act_pingpong"))
        for rank in (0, 15):
            env = dict(RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                       WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            with patch.dict(os.environ, env):
                for cli, overrides, enabled in (
                    ([], {}, True), ([flag], {}, True), (["--no-backward-down-act-pingpong"], {}, False),
                    ([], {"backward_down_act_pingpong": True}, True),
                    ([flag], {"backward_down_act_pingpong": False}, False),
                ):
                    args, native, _ = resolve_config(cli, overrides, persistent=True)
                    self.assertIs(args.backward_down_act_pingpong, enabled)
                    self.assertEqual((args.expert_gemm_n_tile, args.down_tile_n, args.down_pingpong), (256, 128, None))
                    self.assertIn("--expert_gemm_n_tile=256", native)
                    self.assertIn(f"--expert_gemm_backward_n_tile={128 if enabled else 0}", native)
                    self.assertNotIn(flag, native)
                with self.assertRaisesRegex(ValueError, "grouped-gemm-m-tile"):
                    resolve_config([flag, "--grouped-gemm-m-tile=256"], {})
                with self.assertRaisesRegex(ValueError, "grouped-gemm-n-tile"):
                    resolve_config([flag, "--grouped-gemm-n-tile=512"], {})
                with self.assertRaisesRegex(ValueError, "requires --benchmark-backward"):
                    resolve_config([flag], {"benchmark_backward": False})

    def test_backward_dx_use_forward_w1_is_a_worker_option(self):
        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        flag = "--backward-dx-use-forward-w1"
        self.assertFalse(worker_parser().get_default("backward_dx_use_forward_w1"))
        with patch.dict(os.environ, env):
            for cli, overrides, expected in [
                ([], {}, True), (["--no-backward-dx-use-forward-w1"], {}, False),
                ([flag], {}, True), ([], {"backward_dx_use_forward_w1": True}, True),
                ([flag], {"backward_dx_use_forward_w1": False}, False),
            ]:
                args, native, _ = resolve_config(cli, overrides)
                self.assertEqual(args.backward_dx_use_forward_w1, expected)
                self.assertFalse(any("backward_dx_use_forward_w1" in arg.replace("-", "_") for arg in native))

    def test_h800_profile_and_overrides_on_both_nodes(self):
        for rank in (0, 15):
            env = dict(RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                       WORLD_SIZE="16", LOCAL_WORLD_SIZE="8", PEER_HOST="peer.example")
            with patch.dict(os.environ, env):
                args, native, topology = resolve_config({"num_tokens": 64}, {"num_tokens": 128,
                    "down_sm_count": 120, "trace_up_launch": False, "benchmark_metadata_validation": True})
            self.assertEqual(topology["node_rank"], rank // 8)
            self.assertEqual(topology["cuda_device_id"], rank % 8)
            self.assertIn(f"node{rank // 8}_config.json", native[native.index("--config") + 1])
            values = dict(arg[2:].split("=", 1) for arg in native if arg.startswith("--") and "=" in arg)
            self.assertEqual(values["num_tokens"], "128")
            self.assertEqual(values["peer_host"], "peer.example")
            self.assertEqual(values["nvlink_forward_prepared_batch_chunks"], "32")
            self.assertEqual(values["router_benchmark_metadata_validation_enabled"], "true")
            self.assertFalse(args.check_router_inputs)
            self.assertTrue(args.inter_node_combine_per_group and args.defer_iteration_completion)
            self.assertEqual((args.expert_gemm_dimension, args.down_sm_count, args.trace_up_launch),
                             (2048, 120, False))

    def test_forward_only_return_tail_options_reach_both_workers(self):
        for rank in (0, 15):
            env = dict(RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                       WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            with patch.dict(os.environ, env):
                for options in ([], ["--trace-return-tail"], ["--prebind-combine-output"],
                                ["--trace-return-tail", "--prebind-combine-output"]):
                    args, native, _ = resolve_config(options, {}, enable_backward=False)
                    self.assertEqual(args.trace_return_tail, "--trace-return-tail" in options)
                    self.assertEqual(args.prebind_combine_output, "--prebind-combine-output" in options)
                    self.assertEqual("--rdma_return_tail_nvtx_enabled=true" in native, args.trace_return_tail)
                    self.assertFalse(any("prebind" in arg for arg in native))

    def test_router_input_checks_default_on_and_follow_profile_and_worker_overrides(self):
        env = dict(RANK="0", GROUP_RANK="0", LOCAL_RANK="0", WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
        with TemporaryDirectory() as tmp, patch.dict(os.environ, env), \
                patch("meon.config.data_root", return_value=Path(tmp)):
            profiles = Path(tmp) / "config"
            profiles.mkdir()
            for name in ("two_node_torchrun.args", "h800_training.args"):
                (profiles / name).write_text((ROOT / "config" / name).read_text().replace("--no-check-router-inputs\n", ""))
            for backward in (False, True):
                args, native, _ = resolve_config([], {}, enable_backward=backward)
                self.assertTrue(args.check_router_inputs)
                for options, overrides in ((["--no-check-router-inputs"], {}), ([], {"check_router_inputs": False})):
                    args, other, _ = resolve_config(options, overrides, enable_backward=backward)
                    self.assertFalse(args.check_router_inputs)
                    self.assertEqual(other, native)
            with (profiles / "h800_training.args").open("a") as profile:
                profile.write("--no-check-router-inputs\n")
            self.assertFalse(resolve_config([], {})[0].check_router_inputs)
            self.assertTrue(resolve_config(["--check-router-inputs"], {})[0].check_router_inputs)
            self.assertTrue(resolve_config([], {"check_router_inputs": True})[0].check_router_inputs)
            with self.assertRaisesRegex(TypeError, "check_router_inputs requires a boolean"):
                meon.initialize_proxy(check_router_inputs="false")

    def test_saved_forward_overlap_is_an_h800_worker_option(self):
        self.assertFalse(worker_parser().get_default("overlap_save_for_backward"))
        for rank in (0, 15):
            with patch.dict(os.environ, RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                            WORLD_SIZE="16", LOCAL_WORLD_SIZE="8"):
                args, native, _ = resolve_config([], {})
                self.assertTrue(args.overlap_save_for_backward)
                self.assertIsNone(args.save_gather_ctas)
                self.assertFalse(args.trace_save_for_backward)
                self.assertEqual((args.down_sm_count, args.intra_node_combine_ctas), (124, 8))
                for flags, overrides, expected in ((["--save-gather-ctas=0"], {}, 0), ([], {"save_gather_ctas": 72}, 72)):
                    other, native_other, _ = resolve_config([*flags, "--trace-save-for-backward"], overrides)
                    self.assertEqual(other.save_gather_ctas, expected)
                    self.assertTrue(other.trace_save_for_backward)
                    self.assertEqual(native, native_other)
                with self.assertRaisesRegex(ValueError, "save-gather-ctas"):
                    resolve_config(["--save-gather-ctas=-1"], {})
                for flags, overrides in ((["--no-overlap-save-for-backward"], {}),
                                         ([], {"overlap_save_for_backward": False})):
                    other, native_other, _ = resolve_config(flags, overrides)
                    self.assertFalse(other.overlap_save_for_backward)
                    self.assertEqual(native, native_other)

    def test_defer_iteration_completion_follows_h800_profile_and_is_worker_only(self):
        self.assertFalse(worker_parser().get_default("defer_iteration_completion"))
        flag = "--defer-iteration-completion"
        common = ["--inter-node-combine-per-group", "--down-output-reset=end-of-iteration"]
        for rank in (0, 15):
            env = dict(RANK=str(rank), GROUP_RANK=str(rank // 8), LOCAL_RANK=str(rank % 8),
                       WORLD_SIZE="16", LOCAL_WORLD_SIZE="8")
            with patch.dict(os.environ, env):
                for flags, overrides, expected in (
                    ([], {}, True), ([flag], {}, True), ([flag, "--no-defer-iteration-completion"], {}, False),
                    ([], {"defer_iteration_completion": True}, True),
                    ([flag], {"defer_iteration_completion": False}, False),
                ):
                    for backward in (False, True):
                        args, native, _ = resolve_config(common + flags, overrides, enable_backward=backward)
                        self.assertIs(args.defer_iteration_completion, expected)
                        self.assertIs(args.benchmark_backward, backward)
                        self.assertFalse(any("defer_iteration_completion" in arg.replace("-", "_") for arg in native))
                with self.assertRaisesRegex(TypeError, "requires a boolean"):
                    meon.initialize_proxy(common, enable_backward=False, defer_iteration_completion="false")
                for flags in (["--no-inter-node-combine-per-group"], [common[0], "--down-output-reset=before-down"]):
                    for backward in (False, True):
                        with self.assertRaisesRegex(ValueError, "end-of-iteration"):
                            meon.initialize_proxy(flags, enable_backward=backward, defer_iteration_completion=True)


class TrainingControlTests(unittest.TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(rank=3, handle=19, _check=lambda status, msg: self.assertEqual(status, 0, msg),
                                    _all=Mock(side_effect=lambda value: [value]))
        self.control = TrainingControl(self.meta)

    def test_setup_negotiates_without_an_extra_collective(self):
        def available(handle, value):
            value._obj.value = 1
            return 0
        lib = SimpleNamespace(rdma_proxy_training_vote_available=Mock(side_effect=available),
                              rdma_proxy_training_vote=Mock())
        for mode, peer, capable in (("auto", 0, True), ("auto", None, False), ("gloo", 0, False)):
            self.meta._setup_step = Mock(side_effect=lambda name, work, gather_status: [work(), peer])
            control = TrainingControl(self.meta)
            with patch.dict(os.environ, MEON_TRAINING_CONTROL=mode):
                self.assertEqual(control.bind(lib, 19, lambda: "weights"), "weights")
            self.assertEqual(control.native is not None, capable)
            self.meta._setup_step.assert_called_once()
        self.meta._all.assert_not_called()

    def test_fused_save_success_failure_and_forward_only(self):
        complete = Mock()
        saved = object()
        self.control._vote = Mock(return_value=PROCEED)
        self.control.native = Mock()
        self.assertIs(self.control.complete_forward(7, lambda: saved, complete), saved)
        self.control._vote.assert_called_once_with(FINISH_SAVED, 0, 7, False)
        self.meta._all.assert_not_called()
        complete.assert_not_called()
        self.assertIsNone(self.control.complete_forward(8, None, complete))
        complete.assert_called_once_with(8)
        self.control._vote.assert_called_once()

        self.control._vote.return_value = DIAGNOSE
        with self.assertRaisesRegex(RuntimeError, "rank 3: MemoryError: saving H"):
            self.control.complete_forward(9, Mock(side_effect=MemoryError("saving H")), complete)
        self.control._vote.assert_called_with(FINISH_SAVED, 0, 9, True)
        self.meta._all.side_effect = lambda status: [status, "rank 15: MemoryError: saving X"]
        with self.assertRaisesRegex(RuntimeError, "rank 15: MemoryError: saving X"):
            self.control.complete_forward(9, lambda: saved, complete)
        self.control._vote.assert_called_with(FINISH_SAVED, 0, 9, False)
        complete.assert_called_once_with(8)

    def test_failed_capture_drains_transport_before_reporting_and_failed_transport_skips_vote(self):
        for native in (False, True):
            with self.subTest(native=native):
                events = []
                control = TrainingControl(self.meta)
                if native:
                    control.native = Mock()
                    control._vote = Mock(side_effect=lambda *args: events.append("vote") or DIAGNOSE)
                self.meta._all.side_effect = lambda status: events.append("diagnose") or [status]
                complete = Mock()

                def save():
                    events.append("save")
                    raise MemoryError("saving H")

                with self.assertRaisesRegex(RuntimeError, "rank 3: MemoryError: saving H"):
                    control.complete_forward(7, save, complete, join_after_save=lambda: events.append("join"))
                self.assertEqual(events, ["save", "join"] + (["vote"] if native else []) + ["diagnose"])
                if native:
                    control._vote.assert_called_once_with(FINISH_SAVED, 0, 7, True)

                events.clear()
                failed_join = Mock(side_effect=RuntimeError("transport failed"))
                with self.assertRaisesRegex(RuntimeError, "transport failed"):
                    control.complete_forward(8, save, complete, join_after_save=failed_join)
                self.assertEqual(events, ["save"])
                complete.assert_not_called()


@unittest.skipIf(torch is None, "requires PyTorch")
class SessionTests(unittest.TestCase):
    def setUp(self):
        # Exercise public ownership and admission with real tensors and a CPU phase driver.
        for name, value in (("device", lambda *args: contextlib.nullcontext()),
                            ("current_stream", lambda *args: Mock())):
            binding = patch.object(torch.cuda, name, value)
            binding.start()
            self.addCleanup(binding.stop)
        self.meta = SimpleNamespace(rank=0, _all=lambda value: [value], r=torch.empty(3, 8, dtype=torch.int32),
            staging=SimpleNamespace(source=torch.zeros(3, 4)), session=SimpleNamespace(weights=(torch.empty(3, 8),)))
        self.ids = torch.arange(8).expand(3, -1)
        self.s = torch.rand(3, 8)
        self.x = torch.randn(3, 4)
        self.start_session()

    def start_session(self, **options):
        self.ep = meon.Proxy(torch, 0, None, **options)
        self.ep.device = torch.device("cpu")
        self.w1, self.w2 = self.ep.bind_runtime(self.meta, getattr(self.meta, "num_experts", 128) // 16, 3, 2)
        if not self.ep.caller_allocated_outputs:
            self.assertEqual(self.w1.data_ptr(), self.ep.first_gradients[1].data_ptr())
        self.w1, self.w2 = torch.randn_like(self.w1), torch.randn_like(self.w2)
        self.closed = []

        def engine():
            result = None
            forwards, pending = 0, set()
            try:
                while self.ep.persistent or forwards < self.ep.num_iterations or pending:
                    call = yield result
                    if call is self.ep.close_request:
                        return
                    if isinstance(call, ForwardCall):
                        self.assertEqual(call.w1.stride(1), 1)
                        call.output.copy_(self.meta.staging.source)
                        saved = None
                        if call.save:
                            saved = SimpleNamespace(h=self.meta.staging.source.clone(), w1=call.w1, w2=call.w2)
                            pending.add(forwards)
                        result = call.output, saved
                        forwards += 1
                    else:
                        pending.remove(call.generation)
                        result = call.outputs
                        for i, value in enumerate(result):
                            value.fill_(i + 1)
                return result
            finally:
                self.closed.append(True)

        self.ep._engine = engine()
        self.ep._resume(None)
        self.addCleanup(self.ep.close)

    def test_output_shapes_and_routing_bounds_across_workloads(self):
        for experts in (64, 128, 256):
            for k in (4, 8, 16):
                with self.subTest(experts=experts, k=k):
                    self.ep.close()
                    self.meta.num_experts, self.meta.top_k = experts, k
                    self.meta.r = torch.empty(3, k, dtype=torch.int32)
                    scores = torch.rand(3, k)
                    self.meta.session.weights = (torch.empty_like(scores),)
                    self.start_session(caller_allocated_outputs=True)
                    self.assertEqual((self.ep.num_experts, self.ep.local_experts, self.ep.top_k), (experts, experts // 16, k))
                    ids = torch.arange(experts - k, experts).repeat(3, 1)
                    dest = torch.empty_like(self.x)
                    gradients = tuple(torch.empty_like(t) for t in (self.x, self.w1, self.w2, scores))
                    with self.assertRaisesRegex(ValueError, "distinct"):
                        self.ep.forward_pass(self.x, ids + 1, scores, self.w1, self.w2, out=dest)
                    for _ in range(2):
                        out, ctx = self.ep.forward_pass(self.x, ids, scores, self.w1, self.w2, out=dest)
                        self.assertIs(out, dest)
                        torch.testing.assert_close(self.meta.r, ids.int())
                        with self.assertRaisesRegex(ValueError, "dscores"):
                            self.ep.backward_pass(out, ctx, out=(*gradients[:3], torch.empty(3, k * 2)))
                        result = self.ep.backward_pass(out, ctx, out=gradients)
                        self.assertTrue(all(a is b for a, b in zip(result, gradients)))
                        self.assertEqual(result[-1].shape, (3, k))

    def test_default_session_keeps_first_gradients_and_rejects_out(self):
        self.assertFalse(self.ep.caller_allocated_outputs)
        inputs = (self.x, self.ids, self.s, self.w1, self.w2)
        initial = self.ep.first_gradients
        with self.assertRaisesRegex(ValueError, "caller_allocated_outputs=True"):
            meon.forward_pass(self.ep, *inputs, out=torch.empty_like(self.x))
        output, ctx = self.ep.forward_pass(*inputs)
        with self.assertRaisesRegex(ValueError, "caller_allocated_outputs=True"):
            meon.backward_pass(output, ctx, out=initial)
        self.assertIs(self.ep.backward_pass(output, ctx), initial)
        self.assertIsNone(self.ep.first_gradients)

    def test_caller_layout_validation_overlap_and_collective_retry(self):
        self.ep.close()
        self.start_session(caller_allocated_outputs=True)
        ep = self.ep
        self.assertIsNone(ep.first_gradients)
        inputs = self.x, self.ids, self.s, self.w1, self.w2
        output = torch.empty_like(self.x)
        votes = []
        self.meta._all = lambda vote: votes.append(vote) or [vote]
        with self.assertRaisesRegex(ValueError, "out="):
            ep.moe(self.x.requires_grad_(), *inputs[1:])
        with self.assertRaisesRegex(ValueError, "out="):
            ep.forward_pass(*inputs)
        for bad, error in (
                (self.x.detach(), "overlaps x"),
                (self.s.flatten()[:12].view_as(output), "overlaps scores"),
                (self.ids[0].view(torch.float32)[:12].view_as(output), "overlaps expert_ids"),
                (self.w1.mT.view(-1)[4:16].view_as(output), "overlaps w1"),
                (self.w2.view(-1)[4:16].view_as(output), "overlaps w2"),
                (output[:1], "shape"), (output.double(), "dtype"), (output.to("meta"), "cpu"),
                (torch.empty(4, 3).T, "strides"), (torch.empty(1, 4).expand_as(output), "strides"),
                (torch.empty(13)[1:].view_as(output), "aligned"),
                (torch.empty_like(output, requires_grad=True), "autograd")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                meon.forward_pass(ep, *inputs, out=bad)
        self.assertTrue(all(v[1] == 0 and v[2] for v in votes))
        self.assertEqual((ep._iteration, ep._operation), (0, 0))
        result, ctx = meon.forward_pass(ep, *inputs, out=output)
        self.assertIs(result, output)
        self.assertEqual(result.data_ptr(), output.data_ptr())
        with self.assertRaisesRegex(ValueError, "overlaps forward 0 w2"):
            ep.forward_pass(*inputs[:3], self.w1.clone(), self.w2.clone(),
                            out=self.w2.flatten()[:12].view_as(output))

        # Four adjacent slices in one allocation, with nonzero storage offsets.
        arena = torch.full((12 + 192 + 96 + 24,), float("nan"))
        dx, dw1, dw2, ds = (arena[:12].view_as(self.x), arena[12:204].view(8, 6, 4).mT,
                            arena[204:300].view_as(self.w2), arena[300:].view_as(self.s))
        outputs = dx, dw1, dw2, ds
        addresses = [t.data_ptr() for t in outputs]
        votes.clear()
        for bad, error in (
                (None, "out="), (outputs[:3], "out="), (list(outputs), "out="),
                ((None, dw1, dw2, ds), "dx"), ((dx, dw1.contiguous(), dw2, ds), "strides"),
                ((dx, dw1, dw2.mT, ds), "dw2"), ((dx, dw1, dw2, ds.half()), "dscores"),
                ((dx, dw1, dw2.to("meta"), ds), "dw2"), ((output, dw1, dw2, ds), "overlaps grad_output"),
                ((dx, self.w1, dw2, ds), "overlaps forward 0 w1"),
                ((dx, dw1, self.w2, ds), "overlaps forward 0 w2"),
                ((dx, arena[8:200].view(8, 6, 4).mT, dw2, ds), "overlaps dx"),
                ((dx, dw1, dw2, arena[296:320].view_as(ds)), "overlaps dw2"),
                ((dx, dw1, dw2, torch.empty(25)[1:].view_as(ds)), "aligned")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                ep.backward_pass(output, ctx, out=bad)
        self.assertTrue(all(v[1] == 1 and v[2] for v in votes))
        self.assertTrue(arena.isnan().all())
        with patch.object(ep, "_allocate_gradients", side_effect=AssertionError("allocated gradients")):
            gradients = meon.backward_pass(output, ctx, out=outputs)
        for i, (actual, supplied) in enumerate(zip(gradients, outputs)):
            self.assertIs(actual, supplied)
            self.assertEqual(actual.data_ptr(), addresses[i])
            self.assertTrue((actual == i + 1).all())

    def test_lifetime_retry_and_early_close(self):
        for invalid_id in (0, -1, 128):
            bad = self.ids.clone()
            bad[0, -1] = invalid_id
            with self.assertRaisesRegex(ValueError, "distinct"):
                self.ep.forward_pass(self.x, bad, self.s, self.w1, self.w2)
        for invalid_score in (float("nan"), float("inf"), -1.0):
            bad = self.s.clone()
            bad[0, -1] = invalid_score
            with self.assertRaisesRegex(ValueError, "finite"):
                self.ep.forward_pass(self.x, self.ids, bad, self.w1, self.w2)
        out, ctx = meon.forward_pass(self.ep, self.x, self.ids, self.s, self.w1, self.w2)
        torch.testing.assert_close(self.meta.r, self.ids.int())
        torch.testing.assert_close(self.meta.session.weights[0], self.s)
        h = ctx.saved_h
        with self.assertRaisesRegex(ValueError, "grad_output"):
            self.ep.backward_pass(out[:, :1], ctx)
        outputs = meon.backward_pass(self.x, ctx)
        with self.assertRaisesRegex(RuntimeError, "retired"):
            _ = ctx.saved_h
        out2, ctx2 = self.ep.forward_pass(self.x + 1, self.ids, self.s, self.w1, self.w2)
        torch.testing.assert_close(h, self.x)
        torch.testing.assert_close(out, self.x)
        torch.testing.assert_close(out2, self.x + 1)
        with self.assertRaisesRegex(ValueError, "outstanding forward"):
            self.ep.backward_pass(out, ctx)
        self.w1.add_(1)
        with self.assertRaisesRegex(ValueError, "weights changed"):
            self.ep.backward_pass(out, ctx2)
        self.ep.close()
        self.ep.close()
        self.assertEqual(self.closed, [True])
        self.assertTrue((outputs[1] == 2).all())

    def test_reverse_contexts_and_collective_selection(self):
        self.ep.num_iterations = 3
        contexts = [self.ep.forward_pass(self.x + i, self.ids + i, self.s, self.w1 + i, self.w2 + i)[1]
                    for i in range(3)]
        for i, ctx in enumerate(contexts):
            torch.testing.assert_close(ctx.saved_h, self.x + i)
            torch.testing.assert_close(ctx._saved.w1, self.w1 + i)
        agree = self.meta._all
        self.meta._all = lambda vote: [vote, (("backward", 0), vote[1], None)]
        with self.assertRaisesRegex(RuntimeError, "different meon calls"):
            self.ep.backward_pass(self.x, contexts[2])
        self.meta._all = agree
        for ctx in reversed(contexts):
            self.ep.backward_pass(self.x, ctx)
            with self.assertRaisesRegex(RuntimeError, "retired"):
                _ = ctx.saved_h
        self.assertEqual(self.closed, [True])

    def test_native_call_votes_through_public_api(self):
        self.ep.num_iterations = 3
        self.meta.handle = 19
        self.meta._check = lambda status, message: self.assertEqual(status, 0, message)
        votes = []

        def vote(handle, call, operation, generation, failed, result):
            votes.append((call, operation, generation, failed))
            result._obj.value = DIAGNOSE if failed else PROCEED
            return 0

        self.ep._control.native = vote
        self.meta._all = Mock(side_effect=lambda value: [value])
        with self.assertRaisesRegex(ValueError, "finite"):
            self.ep.forward_pass(self.x, self.ids, self.s * float("nan"), self.w1, self.w2)
        self.meta._all.assert_called_once()
        self.meta._all.reset_mock()
        x, contexts = self.x, []
        for _ in range(3):
            x, ctx = self.ep.forward_pass(x, self.ids, self.s, self.w1, self.w2)
            contexts.append(ctx)
        for ctx in reversed(contexts):
            x, *_ = self.ep.backward_pass(x, ctx)
        self.assertEqual(votes, [(SAVED_FORWARD, 0, 0, True)] +
                         [(SAVED_FORWARD, i, i, False) for i in range(3)] +
                         [(BACKWARD, 3 + i, 2 - i, False) for i in range(3)])
        self.meta._all.assert_not_called()

    def test_native_peer_close_unwinds_without_gloo(self):
        self.ep._control.native = Mock()
        self.ep._control._vote = Mock(return_value=CLOSE_ALL)
        self.meta._all = Mock()
        stream = Mock()
        done = stream.record_event.return_value
        done.synchronize.side_effect = lambda: self.assertFalse(self.closed)
        with patch.object(torch.cuda, "current_stream", return_value=stream), \
                self.assertRaisesRegex(RuntimeError, "peer closed"):
            self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        done.synchronize.assert_called_once_with()
        self.meta._all.assert_not_called()
        self.assertEqual(self.closed, [True])

    def test_rejected_forward_drains_its_own_event_before_retry(self):
        streams = [Mock(), Mock()]
        first, retry = [s.record_event.return_value for s in streams]
        args = self.x, self.ids, self.s, self.w1, self.w2
        with patch.object(torch.cuda, "current_stream", side_effect=streams):
            with patch.object(self.meta, "_all", side_effect=lambda v: [v, (*v[:2], "peer error")]), \
                    self.assertRaisesRegex(ValueError, "peer error"):
                self.ep.forward_pass(*args)
            first.synchronize.assert_called_once_with()
            retry.synchronize.assert_not_called()
            self.assertEqual((self.ep._operation, self.ep._iteration), (0, 0))
            self.ep.forward_pass(*args, save_for_backward=False)
            retry.synchronize.assert_called_once_with()
        for stream in streams:
            stream.synchronize.assert_not_called()

    def test_overlap_defers_only_x_and_never_submits_a_rejected_input(self):
        self.meta.overlap_forward_input_copy = True
        stream = Mock()
        args = self.x, self.ids, self.s, self.w1, self.w2
        with patch.object(torch.cuda, "current_stream", return_value=stream), \
                patch.object(self.ep, "_resume", return_value=(self.x, None)) as resume:
            with patch.object(self.meta, "_all", side_effect=lambda v: [v, (*v[:2], "rejected")]), \
                    self.assertRaisesRegex(ValueError, "rejected"):
                self.ep.forward_pass(*args, save_for_backward=False)
            resume.assert_not_called()
            stream.record_event.return_value.synchronize.assert_called_once_with()
            self.ep.forward_pass(*args, save_for_backward=False)
            self.assertIs(resume.call_args.args[0].deferred_input, self.x)
            torch.testing.assert_close(self.meta.staging.source, torch.zeros_like(self.x))
            torch.testing.assert_close(self.meta.r, self.ids.int())
            torch.testing.assert_close(self.meta.session.weights[0], self.s)
            self.assertEqual(stream.record_event.return_value.synchronize.call_count, 2)

    def test_partial_staging_drains_before_retry(self):
        stream = Mock()
        args = self.x, self.ids, self.s, self.w1, self.w2
        with patch.object(torch.cuda, "current_stream", return_value=stream):
            for failure in (patch.object(self.meta.r, "copy_"), patch.object(stream, "record_event")):
                stream.reset_mock()
                with failure as failed, self.assertRaisesRegex(ValueError, "partial staging"):
                    failed.side_effect = RuntimeError("partial staging")
                    self.ep.forward_pass(*args)
                stream.synchronize.assert_called_once_with()
                self.assertEqual(self.ep._iteration, 0)
            self.ep.forward_pass(*args, save_for_backward=False)
            stream.record_event.return_value.synchronize.assert_called_once_with()

    def test_asynchronous_staging_failure_aborts_before_dispatch(self):
        stream = Mock()
        stream.record_event.return_value.synchronize.side_effect = RuntimeError("staging failed")
        self.meta._all = Mock(side_effect=lambda value: [value])
        self.meta.reuse_after_agreement = True
        self.meta.agreed_forward = None
        self.meta.check_forward_ready = Mock()
        with patch.object(torch.cuda, "current_stream", return_value=stream), \
                patch.object(self.ep, "_resume") as submit, self.assertRaisesRegex(RuntimeError, "staging failed"):
            self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        self.meta._all.assert_called_once_with((("forward", 0, True), 0, None))
        submit.assert_not_called()
        self.assertIsNone(self.meta.agreed_forward)
        self.assertEqual(self.closed, [True])
        self.assertIsNone(self.ep._engine)

    def test_interrupted_staging_wait_drains_before_teardown(self):
        stream = Mock()
        stream.record_event.return_value.synchronize.side_effect = KeyboardInterrupt()
        stream.synchronize.side_effect = lambda: self.assertFalse(self.closed)
        with patch.object(torch.cuda, "current_stream", return_value=stream), self.assertRaises(KeyboardInterrupt):
            self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        stream.synchronize.assert_called_once_with()
        self.assertEqual(self.closed, [True])

    def test_unexplained_native_rejection_cannot_authorize_metadata(self):
        self.ep._control.native = Mock()
        self.ep._control._vote = Mock(return_value=DIAGNOSE)
        self.meta.reuse_after_agreement = True
        self.meta.check_forward_ready = Mock()
        self.meta.agreed_forward = None
        with self.assertRaisesRegex(RuntimeError, "native call agreement rejected"):
            self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        self.assertIsNone(self.meta.agreed_forward)
        self.assertIsNone(self.ep._engine)

    def test_forward_only_between_saved_forward_and_backward(self):
        _, ctx = self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        output, empty = meon.forward_pass(self.ep, self.x + 1, self.ids + 1, self.s, self.w1, self.w2,
                                         save_for_backward=False)
        self.assertIsNone(empty)
        torch.testing.assert_close(output, self.x + 1)
        torch.testing.assert_close(ctx.saved_h, self.x)
        self.ep.backward_pass(self.x, ctx)
        self.assertEqual(self.closed, [True])

    def test_persistent_autograd_at_the_forward_ceiling(self):
        self.ep.close()
        self.start_session(persistent=True)
        self.assertEqual((self.ep.statistics_mode, self.ep.statistics_capacity), ("disabled", 1024))
        x = self.x.requires_grad_()
        for _ in range(2):
            x = self.ep.moe(x, self.ids, self.s, self.w1, self.w2)
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.ep.moe(x, self.ids, self.s, self.w1, self.w2)
        self.assertEqual(sorted(self.ep._contexts), [0, 1])
        x.sum().backward()
        torch.testing.assert_close(self.x.grad, torch.ones_like(self.x))
        self.assertFalse(self.closed)
        with self.assertRaisesRegex(RuntimeError, "budget exhausted.*closed"):
            self.ep.backward_pass(None, None)
        self.ep.close()
        self.assertEqual(self.closed, [True])

    def test_autograd_and_final_gradient_ownership(self):
        with self.assertRaisesRegex(ValueError, "autograd enabled"):
            self.ep.moe(self.x, self.ids, self.s, self.w1, self.w2)
        self.x.requires_grad_()
        self.w1.requires_grad_()
        self.w2.requires_grad_()
        self.s.requires_grad_()
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "autograd enabled"):
            self.ep.moe(self.x, self.ids, self.s, self.w1, self.w2)
        first = self.ep.moe(self.x, self.ids, self.s, self.w1, self.w2)
        grads = torch.autograd.grad(first.sum(), (self.x, self.w1, self.w2, self.s))
        for i, value in enumerate(grads):
            self.assertTrue((value == i + 1).all())
        out, ctx = self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        next_grads = self.ep.backward_pass(torch.ones_like(out), ctx)
        for previous, current in zip(grads, next_grads):
            self.assertNotEqual(previous.data_ptr(), current.data_ptr())
        self.assertEqual(self.closed, [True])

    def test_autograd_chain_selects_each_layers_context(self):
        self.ep.num_iterations = 3
        x = self.x.requires_grad_()
        leaves = [x]
        expected_gradients = [1]
        for layer in range(3):
            w1, w2, scores = (t.clone().requires_grad_() for t in (self.w1, self.w2, self.s))
            leaves.extend((w1, w2, scores))
            expected_gradients.extend((2, 3, 4))
            x = self.ep.moe(x, self.ids + layer, scores, w1, w2)
        with patch.object(self.ep, "backward_pass", wraps=self.ep.backward_pass) as backward:
            grads = torch.autograd.grad(x.sum(), leaves)
        self.assertEqual([call.args[1]._generation for call in backward.call_args_list], [2, 1, 0])
        for grad, expected in zip(grads, expected_gradients):
            self.assertTrue((grad == expected).all())
        self.assertEqual(self.closed, [True])

    def test_sliced_weights_and_optimizer_updates_reach_prepared_gemms(self):
        from backward_input import InputGradient
        from rdma_proxy_worker import GroupedGemmRunner

        offset = torch.rand(self.w2.numel() + 1)[1:].view_as(self.w2)
        w1, w2 = self.ep._weight_views(self.w1, offset)
        self.assertEqual(w2.data_ptr() % 16, 0)
        torch.testing.assert_close(w2, offset)
        runner = GroupedGemmRunner.__new__(GroupedGemmRunner)
        runner.weights = w1
        runner._prepared_launch = first_plan = object()
        runner.bind_weights(w1.detach())
        self.assertIs(runner._prepared_launch, first_plan)
        replacement = torch.randn_like(w1)
        runner.bind_weights(replacement)
        self.assertIsNone(runner._prepared_launch)
        self.assertEqual(runner.transposed_weights.data_ptr(), replacement.data_ptr())

        with patch.object(torch.cuda, "Event"), patch.object(torch.cuda.nvtx, "range",
                                                            return_value=contextlib.nullcontext()) as repack:
            for output in (None, self.x):  # Synthetic worker and library warmup.
                for use_forward in (False, True):
                    repack.reset_mock()
                    dx = InputGradient(torch, w1, self.x, output, use_forward_w1=use_forward)
                    packed = dx.weights
                    self.assertEqual(packed is None, use_forward)
                    for caller in (w1, replacement.contiguous()):
                        for _ in range(2):
                            caller[:, :, :3].add_(1)
                            bound, _ = self.ep._weight_views(caller, self.w2)
                            self.assertEqual(bound.data_ptr() == caller.data_ptr(), caller.mT.is_contiguous())
                            runner.bind_weights(bound)
                            dx.refresh_weights(runner.weights)
                            self.assertIs(dx.weights, packed)
                            if use_forward:
                                repack.assert_not_called()
                            else:
                                self.assertNotEqual(packed.data_ptr(), bound.data_ptr())
                                torch.testing.assert_close(packed[:, ::2], caller[:, :, :3].mT)
                                torch.testing.assert_close(packed[:, 1::2], caller[:, :, 3:].mT)

    def test_peer_close_releases_the_live_route(self):
        out, ctx = self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        self.meta._all = lambda call: [call, ("close", 0, None)]
        with self.assertRaisesRegex(RuntimeError, "peer closed"):
            self.ep.backward_pass(out, ctx)
        self.assertEqual(self.closed, [True])
        with self.assertRaisesRegex(RuntimeError, "retired"):
            _ = ctx.saved_h

    def test_broken_control_group_unwinds_the_generator(self):
        self.meta._all = Mock(side_effect=RuntimeError("disconnected"))
        stream = Mock()
        done = stream.record_event.return_value
        done.synchronize.side_effect = lambda: self.assertFalse(self.closed)
        with patch.object(torch.cuda, "current_stream", return_value=stream), \
                self.assertRaisesRegex(RuntimeError, "disconnected"):
            self.ep.forward_pass(self.x, self.ids, self.s, self.w1, self.w2)
        done.synchronize.assert_called_once_with()
        self.assertEqual(self.closed, [True])

@unittest.skipIf(torch is None, "requires PyTorch")
class ScoreGradientTests(unittest.TestCase):
    def test_fused_score_descriptor_uses_live_rows_and_current_stream(self):
        from meon.score_gradients import ScoreReturnStorage, bind_score_gradients, launch_score_gradients

        self.assertIsNone(bind_score_gradients(SimpleNamespace()))
        native = Mock(return_value=0)
        launch = bind_score_gradients(SimpleNamespace(rdma_proxy_launch_score_gradients=native))
        storage = ScoreReturnStorage(torch, torch.empty(0, dtype=torch.bfloat16), 16, 7, 128, 16)
        bases = torch.tensor([b.data_ptr() for b in storage.payload])
        stream = SimpleNamespace(cuda_stream=2**40 + 33, device=storage.storage.device)
        meta = SimpleNamespace(top_k=16, _check=Mock())
        down = SimpleNamespace(score_storage=storage, score_bases=bases, weights=storage.payload,
                               combine_tile_n=128)
        partials = torch.empty(9, 8)
        # Warmup precedes installation of any route or scatter pointers.
        launch_score_gradients(launch, meta, stream, down, partials, warmup=True)
        desc = native.call_args.args[0]._obj
        self.assertEqual((desc.routes, desc.address_columns, desc.scatter_addresses), (1, 1, bases.data_ptr()))
        self.assertNotEqual(desc.partials, partials.data_ptr())
        for routes in (5, 0, 9, 1):
            down.routes = routes
            down.packed_score_codes = torch.empty(routes, dtype=torch.int16)
            down.inputs = SimpleNamespace(scatter_row_addresses=torch.empty(routes, 2, dtype=torch.int64)) if routes else None
            launch_score_gradients(launch, meta, stream, down, partials)
            arg, handle = native.call_args.args
            desc = arg._obj
            self.assertEqual(handle, stream.cuda_stream)
            self.assertEqual(desc.struct_size, ctypes.sizeof(desc))
            self.assertEqual((desc.routes, desc.num_sources, desc.capacity, desc.top_k), (routes, 16, 7, 16))
            self.assertEqual((desc.scores, desc.score_stride), (storage.scores.data_ptr(), 7 * (64 + 16)))
            inputs = (desc.codes, desc.scatter_addresses, desc.output_bases, desc.partials)
            if routes:
                self.assertEqual((desc.address_columns, desc.tile_bytes, desc.partial_columns), (2, 256, 8))
                self.assertEqual(inputs, (down.packed_score_codes.data_ptr(), down.inputs.scatter_row_addresses.data_ptr(),
                                          bases.data_ptr(), partials.data_ptr()))
            else:
                self.assertEqual(inputs, (None,) * 4)
        with self.assertRaisesRegex(ValueError, "packed score"):
            launch_score_gradients(launch, meta, stream, down, partials[:, ::2])
        self.assertEqual(native.call_count, 5)
        native.return_value = -1
        meta._check.side_effect = RuntimeError("scatter launch failed")
        with self.assertRaisesRegex(RuntimeError, "scatter launch failed"):
            launch_score_gradients(launch, meta, stream, down, partials)
        self.assertEqual(meta._check.call_args.args[0], -1)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available()
                         and os.environ.get("RDMA_PROXY_TEST_CUDA") == "1", "requires CUDA opt-in")
    def test_fused_score_cuda_matches_pytorch(self):
        import rdma_proxy_worker as worker
        from meon.score_gradients import bind_score_gradients

        path = Path(os.environ.get("RDMA_PROXY_BUILD_DIR", ROOT / "build-hopper")) / "librdma_cpu_proxy.so"
        lib = worker.load_proxy_library(path, torch_cuda_version=torch.version.cuda)
        launch = bind_score_gradients(lib)
        self.assertIsNotNone(launch)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            self.check_fused_scores(launch, stream, lambda status, name: worker.require_proxy_success(lib, status, name))
        stream.synchronize()

    def check_fused_scores(self, launch, stream, check):
        from meon.score_gradients import (ScoreReturnStorage, launch_score_gradients, packed_score_slots,
                                          scatter_score_gradients)

        device = stream.device
        gen = torch.Generator(device=device).manual_seed(531)
        for k, tiles in ((4, 3), (8, 8), (16, 17)):
            meta = SimpleNamespace(top_k=k, _check=check)
            storage = ScoreReturnStorage(torch, torch.empty(0, dtype=torch.bfloat16, device=device), 16, 37, 256, k)
            storage.payload.fill_(123)
            bases = torch.tensor([buf.data_ptr() for buf in storage.payload], device=device)
            down = SimpleNamespace(score_storage=storage, score_bases=bases, weights=storage.payload,
                                   combine_tile_n=128)
            partials = torch.randn((523, tiles), device=device, generator=gen)
            launch_score_gradients(launch, meta, stream, down, partials, warmup=True)
            for routes in (513, 1, 0, 259):
                # Several slots of the same compact row, last source and slot
                # first. The tile-stride column is deliberately unrelated.
                index = torch.arange(routes, device=device)
                source, row, slot = 15 - (index // k) % 16, 36 - index // (16 * k), k - 1 - index % k
                codes = ((source << (4 if k == 16 else 3)) | slot).short()
                down.packed_score_codes = codes.view(getattr(torch, "uint16", torch.int16))
                down.routes = routes
                addresses = torch.stack((bases[source] + 256 * row, index + 11), dim=1)
                down.inputs = SimpleNamespace(scatter_row_addresses=addresses)
                positions = packed_score_slots(meta, None, down)
                scatter_score_gradients(down, *positions, partials[:routes])
                expected = storage.scores.clone()
                storage.scores.fill_(float("nan"))
                launch_score_gradients(launch, meta, stream, down, partials)
                torch.testing.assert_close(storage.scores, expected, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(storage.payload, torch.full_like(storage.payload, 123), atol=0, rtol=0)

    def pack(self, table, partials, slot_lists, compact_rows, capacity, codes=None):
        from benchmark_metadata_backend import BenchmarkSource
        from meon.score_gradients import ScoreReturnStorage, packed_score_slots, scatter_score_gradients

        storage = ScoreReturnStorage(torch, torch.empty(0, dtype=torch.bfloat16), len(slot_lists), capacity, 16)
        up = SimpleNamespace(work_table=table, source_pairs=[(n, 0) for n in range(len(slot_lists))])
        bases = torch.tensor([buf.data_ptr() for buf in storage.payload])
        down = SimpleNamespace(routes=len(partials), score_storage=storage, score_bases=bases, combine_n_groups=1,
                               weights=storage.payload, combine_tile_n=8)
        records = []
        for slots in slot_lists:
            buf = (ctypes.c_int32 * (2 * len(slots) + (len(slots) + 3) // 4))()
            ctypes.memmove(ctypes.addressof(buf) + 8 * len(slots), bytes(slots), len(slots))
            records.append(BenchmarkSource(indices=buf, count=len(slots)))
        metadata = SimpleNamespace(route_view_buffers=(records,), config=SimpleNamespace(num_gpus_per_node=1))
        if codes is not None:
            down.packed_score_codes = torch.tensor(codes, dtype=getattr(torch, "uint16", torch.int16))
            metadata = up = None  # The direct path has no host lists or GPU work table.
        sources, slots = packed_score_slots(metadata, up, down)
        addresses = bases[sources] + torch.tensor(compact_rows, dtype=torch.long) * 16
        down.inputs = SimpleNamespace(scatter_row_addresses=addresses[:, None])
        storage.scores.fill_(123.)
        scatter_score_gradients(down, sources, slots, partials)
        return storage.scores

    def test_score_width_and_slot_codes_include_the_last_slot(self):
        from meon.score_gradients import ScoreReturnStorage, packed_score_slots, scatter_score_gradients

        for k in (4, 8, 16):
            storage = ScoreReturnStorage(torch, torch.empty(0, dtype=torch.bfloat16), 16, 3, 16, k)
            self.assertEqual(storage.storage.stride(0), 3 * (16 + 2 * k))
            bases = torch.tensor([b.data_ptr() for b in storage.payload])
            down = SimpleNamespace(score_storage=storage, weights=storage.payload, score_bases=bases, combine_tile_n=8)
            down.inputs = SimpleNamespace(scatter_row_addresses=(bases[[15, 15, 2]] + 16)[:, None])
            stride = 16 if k == 16 else 8
            partials = torch.tensor([[1., .5], [-1., .25], [4., 2.]])
            for routes in (3, 0, 3):
                down.routes = routes
                down.packed_score_codes = torch.tensor([15 * stride + k - 1, 15 * stride, 2 * stride + k - 1],
                                                       dtype=torch.int16)[:routes]
                positions = packed_score_slots(SimpleNamespace(top_k=k), None, down)
                scatter_score_gradients(down, *positions, partials[:routes])
                expected = torch.zeros(16, 3, k)
                if routes:
                    expected[15, 1, -1], expected[15, 1, 0], expected[2, 1, -1] = 1.5, -.75, 6.
                torch.testing.assert_close(storage.scores, expected, atol=0, rtol=0)

    def test_compact_score_row_has_independent_high_slots_and_zero_tails(self):
        table = torch.tensor([[0, 0, 0, 1, 0, 1], [1, 0, 1, 2, 1, 1]])
        partials = torch.tensor([[.125, -.25], [.5, 1.], [3., -1.]])
        scores = self.pack(table, partials, [[7, 4], [7]], [1, 1, 1], 3)
        expected = torch.zeros_like(scores)
        expected[0, 1, 7], expected[0, 1, 4], expected[1, 1, 7] = -.125, 2., 1.5
        torch.testing.assert_close(scores, expected, atol=0, rtol=0)

    def test_forward_codes_scatter_high_sources_and_ignore_retired_rows(self):
        from meon.score_gradients import ScoreReturnStorage, packed_score_slots, scatter_score_gradients

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        storage = ScoreReturnStorage(torch, torch.empty(0, dtype=torch.bfloat16, device=device), 64, 3, 16)
        bases = torch.tensor([b.data_ptr() for b in storage.payload], device=device)
        down = SimpleNamespace(score_storage=storage, weights=storage.payload, score_bases=bases, combine_tile_n=8)
        backing = torch.empty(4, dtype=getattr(torch, "uint16", torch.int16), device=device)
        addresses = torch.empty((4, 2), dtype=torch.long, device=device)
        down.inputs = SimpleNamespace(scatter_row_addresses=addresses)
        partials = torch.tensor([[1., .5], [-1., .25], [4., 2.], [3., -2.]], device=device)
        for assignments in ([(63, 2, 4), (31, 1, 7), (63, 2, 7), (0, 0, 3)], [(31, 2, 1)], []):
            down.routes = len(assignments)
            down.packed_score_codes = backing[:down.routes]
            expected = torch.zeros_like(storage.scores)
            for i, (source, row, slot) in enumerate(assignments):
                backing.view(torch.int16)[i] = source * 8 + slot
                addresses[i, 0] = bases[source] + 16 * row
                expected[source, row, slot] = partials[i].sum()
            positions = packed_score_slots(None, None, down)
            scatter_score_gradients(down, *positions, partials[:down.routes])
            torch.testing.assert_close(storage.scores, expected, atol=0, rtol=0)

    def test_tile_partials_return_autograd_scores_at_zero_weight_and_empty_expert(self):

        gen = torch.Generator().manual_seed(71)
        w = torch.randn(3, 5, 4, generator=gen)
        a = torch.randn(2, 3, 5, generator=gen)
        dy = torch.randn(2, 4, generator=gen)
        ids = torch.tensor([[2, 0], [0, 2]])
        scores = torch.tensor([[0., .5], [1., .25]], requires_grad=True)
        outputs = torch.einsum("tsh,tshd->tsd", a[torch.arange(2)[:, None], ids], w[ids])
        loss = (scores[:, :, None] * outputs * dy[:, None]).sum()
        expected, = torch.autograd.grad(loss, scores)
        # Packed by expert, then the source's x3 order (token 1 precedes token 0).
        tokens, experts = torch.tensor([1, 0, 1, 0]), torch.tensor([0, 0, 2, 2])
        products = a[tokens, experts] * torch.einsum("rd,rhd->rh", dy[tokens], w[experts])
        partials = torch.stack([tile.sum(1) for tile in products.split(2, dim=1)], dim=1)
        table = torch.tensor([[2, 0, 2, 4], [0, 0, 0, 2]])
        compact = self.pack(table, partials, [[0, 1, 1, 0]], [0, 1, 0, 1], 2)
        actual = compact[0, [1, 0], :2]
        torch.testing.assert_close(actual, expected)
        self.assertNotEqual(actual[0, 0].item(), 0.)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") == "2", "requires two torchrun ranks")
    def test_scores_return_to_original_slots_across_gloo(self):
        import torch.distributed as dist
        dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        rank = dist.get_rank()
        g = torch.Generator().manual_seed(39)
        t, h, d = 4, 5, 7
        a = torch.randn(2, t, 4, h, generator=g)
        w = torch.randn(4, h, d, generator=g)
        dy = torch.randn(2, t, d, generator=g)
        mixed = torch.tensor([[[3, 2], [1, 0], [2, 0], [1, 3]],
                              [[0, 1], [3, 0], [2, 1], [3, 2]]])
        for ids in (mixed, torch.tensor([1, 0]).expand_as(mixed), mixed):
            # Different x3 orders on the two nodes, with repeated tokens across domains.
            x3 = [[[], []], [[], []]]
            for source in range(2):
                for node in range(2):
                    order = [3, 1, 2, 0] if node == source else [2, 0, 3, 1]
                    x3[source][node] = [i for i in order if (ids[source, i] // 2 == node).any()]
            source_order = [1, 0]
            cursors = [0, 0]
            table, partials, compact_rows = [], [], []
            slot_lists = [[], []]
            codes = []
            for expert in range(rank * 2, rank * 2 + 2):
                for i in (expert % 2, 1 - expert % 2):
                    source = source_order[i]
                    start = cursors.copy()
                    for token in x3[source][rank]:
                        if (ids[source, token] == expert).any():
                            product = a[source, token, expert] * (w[expert] @ dy[source, token])
                            slot = ids[source, token].tolist().index(expert)
                            slot_lists[source].append(slot)
                            codes.append((i << 3) | slot)
                            compact_rows.append(x3[source][rank].index(token))
                            partials.append(torch.stack([cols.sum() for cols in product.split(2)]))
                            cursors[i] += 1
                    if cursors != start:
                        table.append([expert % 2, 0, start[0], cursors[0], start[1], cursors[1]])
            # Our two logical source buffers are in reversed order in the work table.
            table = torch.tensor(table, dtype=torch.int32).reshape(-1, 6)
            packed = torch.stack(partials) if partials else a.new_empty((0, (h + 1) // 2))
            legacy = self.pack(table, packed, [slot_lists[s] for s in source_order], compact_rows, t)
            compact = self.pack(table, packed, [slot_lists[s] for s in source_order], compact_rows, t, codes)
            torch.testing.assert_close(compact, legacy, atol=0, rtol=0)
            # CPU stand-in for the fused token-order combines, using the independent x3 maps.
            result = a.new_zeros(2, t, 2)
            for i, source in enumerate(source_order):
                tokens = x3[source][rank]
                result[source, tokens] = compact[i, :len(tokens), :2]
            dist.all_reduce(result)
            received = result[rank]
            scores = torch.rand(t, 2, generator=g)
            scores[0, 0] = 0.
            scores.requires_grad_()
            token = torch.arange(t)[:, None]
            y = torch.einsum("tkh,tkhd->tkd", a[rank, token, ids[rank]], w[ids[rank]])
            expected, = torch.autograd.grad((y * scores[:, :, None] * dy[rank, :, None]).sum(), scores)
            torch.testing.assert_close(received, expected)
