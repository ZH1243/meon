import contextlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from meon.config import resolve_config
import rdma_device_map as mapping
import rdma_proxy_worker as worker


GPUS = [f"GPU{index}" for index in range(8)]
UUIDS = [f"aaaaaaaa-bbbb-cccc-dddd-{index:012d}" for index in range(8)]
NICS = [f"mlx5_{index}" for index in range(18)] + [f"mlx5_bond_{index}" for index in range(1, 9)]
EXPECTED = ["mlx5_bond_1", "mlx5_bond_2", "mlx5_bond_4", "mlx5_bond_3",
            "mlx5_bond_8", "mlx5_bond_7", "mlx5_bond_5", "mlx5_bond_6"]
MOCK_LIBRARY = os.environ.get("MEON_TEST_PROXY_LIBRARY")


def hopper_topology():
    header = GPUS + [f"NIC{index}" for index in range(26)]
    lines = ["\t" + "\t".join(header + ["CPU Affinity", "NUMA Affinity", "GPU NUMA ID"])]
    for index, nearest in enumerate((18, 19, 21, 20, 25, 24, 22, 23)):
        gpu_links = ["NV8"] * 8
        gpu_links[index] = "X"
        paths = ["SYS"] * 18 + ["NODE"] * 4 + ["SYS"] * 4 if index < 4 else (
            ["NODE"] * 18 + ["SYS"] * 4 + ["NODE"] * 4)
        paths[nearest] = "PIX"
        lines.append("\t".join([GPUS[index], *gpu_links, *paths, "0-47,96-143", str(index // 4), "N/A"]))
    lines.extend(["NIC0  SYS SYS SYS SYS NODE NODE NODE NODE", "", "Legend:", "  X = Self", "", "NIC Legend:"])
    lines.extend(f"  NIC{index}: {name}" for index, name in enumerate(NICS))
    return "\n".join(lines)


class DeviceMapTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, RANK="0", LOCAL_RANK="0", GROUP_RANK="0", WORLD_SIZE="16",
                         LOCAL_WORLD_SIZE="8", clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.visible = list(UUIDS)
        cuda = SimpleNamespace(get_device_properties=lambda device: SimpleNamespace(uuid=self.visible[device].upper()))
        modules = patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda))
        modules.start()
        self.addCleanup(modules.stop)
        self.outputs = {
            ("nvidia-smi", "topo", "-m"): hopper_topology(),
            ("nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"):
                "\n".join(f"{index}, GPU-{uuid}" for index, uuid in enumerate(UUIDS)),
            ("rdma", "link", "show"): "\n".join(
                f"link {name}/1 state ACTIVE physical_state LINK_UP netdev eth{index}"
                for index, name in enumerate(reversed(NICS))),
        }
        query = patch.object(mapping, "_query", side_effect=lambda *args: self.outputs[args])
        self.query = query.start()
        self.addCleanup(query.stop)

    def test_persistent_forward_profile_all_ranks_on_both_nodes(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for rank in range(16):
                node, local = divmod(rank, 8)
                os.environ.update(RANK=str(rank), LOCAL_RANK=str(local), GROUP_RANK=str(node))
                args, native, metadata = resolve_config([], {}, enable_backward=False, persistent=True)
                self.assertEqual(args.cuda_device_map, "0,1,2,3,4,5,6,7")
                self.assertEqual(args.rdma_device_map.split(","), EXPECTED)
                self.assertEqual(metadata["rdma_device_name"], EXPECTED[local])
                self.assertIn(f"--cuda_device_id={local}", native)
                self.assertIn(f"--rdma_device_name={EXPECTED[local]}", native)
                self.assertIn("--rdma_device_name2=", native)
        self.assertEqual(log.getvalue().count("paths=" + ",".join(["PIX"] * 8)), 2)
        self.assertNotIn("RDMA_DEVICE_MAP", os.environ)

    @unittest.skipUnless(MOCK_LIBRARY, "set MEON_TEST_PROXY_LIBRARY to a mock build")
    def test_detected_nics_reach_native_metadata_on_both_nodes(self):
        from benchmark_metadata_backend import BenchmarkMetadataBackend

        library = worker.load_proxy_library(Path(MOCK_LIBRARY).resolve())
        for rank in range(16):
            node, local = divmod(rank, 8)
            os.environ.update(RANK=str(rank), LOCAL_RANK=str(local), GROUP_RANK=str(node))
            _, native, _ = resolve_config([], {"cpu_affinity": "none"}, enable_backward=False, persistent=True)
            handle = library.rdma_proxy_create(len(native), worker.encode_proxy_argv(native))
            self.assertTrue(handle, worker.proxy_last_error(library))
            try:
                config = BenchmarkMetadataBackend(library, handle, None, None, weighted=True).config
                self.assertEqual((config.node_rank, config.local_gpu_index, config.cuda_device_id), (node, local, local))
                self.assertEqual((config.rdma_device_name.decode(), config.rdma_port), (EXPECTED[local], 1))
            finally:
                library.rdma_proxy_destroy(handle)

    def test_worker_matches_visible_uuids_then_explicit_cuda_order(self):
        self.visible.reverse()
        os.environ.update(WORLD_SIZE="4", LOCAL_WORLD_SIZE="2", RANK="1", LOCAL_RANK="1",
                          CUDA_DEVICE_MAP="2,1", RDMA_DEVICE_MAP="")
        args, native, _ = worker.parse_worker_options(
            ["--library=/unused", "--cuda-device-map=4,0", "--dry-run"], worker.worker_parser())
        self.assertEqual(args.rdma_device_map.split(","), [EXPECTED[3], EXPECTED[7]])
        self.assertIn("--cuda_device_id=0", native)
        self.assertIn(f"--rdma_device_name={EXPECTED[7]}", native)

    def test_explicit_maps_win_without_probing(self):
        os.environ["RDMA_DEVICE_MAP"] = ",".join(["first+second"] * 8)
        args, native, _ = resolve_config(None, {})
        self.assertEqual(args.cuda_device_map, "0,1,2,3,4,5,6,7")
        self.assertIn("--rdma_device_name=first", native)
        self.assertIn("--rdma_device_name2=second", native)
        _, native, _ = resolve_config(["--rdma-device-map=" + ",".join(["cli"] * 8)],
                                      {"rdma_device_map": ",".join(EXPECTED)})
        self.assertIn("--rdma_device_name=mlx5_bond_1", native)
        self.assertIn("--rdma_device_name2=", native)
        del os.environ["RDMA_DEVICE_MAP"]
        _, native, _ = resolve_config(["--rdma-device-map=" + ",".join(["cli"] * 8)], {})
        self.assertIn("--rdma_device_name=cli", native)
        os.environ["WORLD_SIZE"] = "8"
        _, native, _ = resolve_config(None, {})
        self.assertIn("--rdma_device_name=", native)
        self.query.assert_not_called()

    def test_filtered_port_from_last_json_or_cli(self):
        self.outputs["rdma", "link", "show"] = """
            link mlx5_bond_1/1 state ACTIVE physical_state LINK_UP netdev eth2
            link mlx5_bond_1/2 state DOWN physical_state DISABLED
            link mlx5_bond_2/2 state ACTIVE physical_state LINK_UP netdev eth4
            link mlx5_bond_1/3 state ACTIVE physical_state POLLING
        """
        with TemporaryDirectory() as directory:
            config = Path(directory) / "node.json"
            config.write_text('{"rdma_port": 2}')
            options = ["--config", "unused", "-c", str(config)]
            self.assertEqual(mapping.discover_rdma_map([0], options), ("mlx5_bond_2", "NODE"))
            self.assertEqual(mapping.discover_rdma_map([0], options + ["--rdma_port=3", "--rdma_port=1"]),
                             ("mlx5_bond_1", "PIX"))
            with self.assertRaisesRegex(RuntimeError, "port 3.*RDMA_DEVICE_MAP"):
                mapping.discover_rdma_map([0], options + ["--rdma_port=3"])
            with self.assertRaisesRegex(RuntimeError, "one-to-one.*RDMA_DEVICE_MAP"):
                mapping.discover_rdma_map([0, 1], options)

    def test_assignment_is_global_and_deterministic(self):
        paths = [{"blue": "PIX", "green": "PXB"}, {"blue": "PIX", "green": "SYS"}]
        self.assertEqual(mapping._assign(paths), ("green", "blue"))
        self.assertEqual(mapping._assign([{"green": "PIX", "blue": "PIX"}] * 2), ("blue", "green"))
        self.assertEqual(mapping._assign([{"blue": "PIX", "green": "PHB"},
                                          {"blue": "PHB", "green": "NODE"}]), ("green", "blue"))

    def test_no_guess_on_bad_topology_or_missing_tools(self):
        self.outputs["nvidia-smi", "topo", "-m"] = "GPU0 GPU1 NIC0\nGPU0 X NV8 PIX"
        with self.assertRaisesRegex(RuntimeError, "NIC legend.*RDMA_DEVICE_MAP"):
            resolve_config(None, {})
        self.outputs["nvidia-smi", "topo", "-m"] += "\nNIC0: mlx5_0"
        with self.assertRaisesRegex(RuntimeError, "row for GPU1.*RDMA_DEVICE_MAP"):
            resolve_config(None, {})
        self.visible[0] = "missing"
        with self.assertRaisesRegex(RuntimeError, "cuda:0 UUID.*RDMA_DEVICE_MAP"):
            resolve_config(None, {})
        self.query.side_effect = FileNotFoundError("nvidia-smi")
        with self.assertRaisesRegex(RuntimeError, "nvidia-smi.*RDMA_DEVICE_MAP"):
            resolve_config(None, {})
