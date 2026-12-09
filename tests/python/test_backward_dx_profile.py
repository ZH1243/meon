import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from backward_dx_profile import grad_output_launch_ends


class BackwardDxProfileTests(unittest.TestCase):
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
