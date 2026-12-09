import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from backward_dx_profile import grad_output_launch_ends, measure


class BackwardDxProfileTests(unittest.TestCase):
    def test_forward_gather_precedes_backward_api_and_legacy_gather_stays_inside(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(globalTid, text, textId, start, end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId, globalPid, streamId, correlationId, start, end,
                shortName, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, correlationId, start, end);
        """)
        pid = 1 << 24
        for index, (label, name, start) in enumerate([
            ("meon/setup/backward_warmup", "warmup", 10),
            ("meon/forward/pack_input", "index_select", 40),
            ("meon/backward/up_act_grad", "GemmDefaultSm90", 65),
            ("meon/backward/inter_node_combine", "RegisterInterNodeKernel", 90),
        ], 1):
            db.execute("INSERT INTO StringIds VALUES (?, ?)", (index, name))
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?, ?)", (pid, label, start - 5, start - 1))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
                       (pid, index, start - 4, start - 2))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0, ?, 1, ?, ?, ?, ?, ?, 1, 1, 1, 1, 1, 1)",
                       (pid, index, start, start + 5, index, index))
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?, 'meon/backward_pass', NULL, 50, 100)", (pid,))
        measure(db, 0)
        db.execute("UPDATE NVTX_EVENTS SET start=30 WHERE text='meon/backward_pass'")
        with self.assertRaisesRegex(ValueError, "outside backward API"):
            measure(db, 0)
        db.execute("UPDATE NVTX_EVENTS SET text='meon/backward/pack_input' WHERE text='meon/forward/pack_input'")
        measure(db, 0)

    def test_only_one_grad_launch_between_combines_in_same_process(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                deviceId, globalPid, correlationId, start, end, shortName, demangledName);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, correlationId, start, end);
            INSERT INTO StringIds VALUES (1, 'RegisterInterNodeKernel'),
                                         (2, 'normal_and_transform<c10::BFloat16>');
        """)
        for gpu in range(2):
            pid = (gpu + 1) << 24
            # The two processes reuse CUDA correlation IDs. GPU 1 has another normal
            # launch in the interval, so its backward entry cannot be identified.
            kernels = [(0, 5, 7, 2), (1, 10, 20, 1), (2, 40, 55, 2), (3, 80, 90, 1)]
            if gpu == 1:
                kernels.append((4, 65, 75, 2))
            for correlation, start, end, name in kernels:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (gpu, pid, correlation, start, end, name, name))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)",
                           (pid + 7, correlation, start - 4, start - 2))

        self.assertEqual(grad_output_launch_ends(db), {(0, 1 << 24, 90): 38})
