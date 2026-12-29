"""Host-only reduction of paired forward and training traces."""

from pathlib import Path
import sqlite3
import unittest


class CallerOutputProfileTests(unittest.TestCase):
    def test_saved_h_allocations_before_capture_and_legacy_copies(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(globalTid, text, textId, start, end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, correlationId, start, end, nameId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(globalPid, correlationId, bytes, copyKind);
            INSERT INTO StringIds VALUES (1, 'cudaMalloc_v3020');
            INSERT INTO NVTX_EVENTS VALUES (2, 'meon/forward/allocate_saved_slot', NULL, 1, 5),
                (1, 'meon/forward/save_for_backward', NULL, 10, 20),
                (1, 'meon/forward/pack_input', NULL, 11, 14);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (2, 1, 2, 3, 1), (1, 2, 16, 17, 2);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (0, 2, 1114256, 8);
        """)
        sql = Path(__file__).resolve().parents[2] / "scripts/saved_forward_allocations.sql"
        counts, largest, _ = sql.read_text().split(";")
        self.assertEqual(db.execute(counts).fetchone(), (1, 1, 0, 1, 1, 0, 0, 0))
        self.assertEqual(db.execute(largest).fetchone(), (1114256,))
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1, 'meon/forward/save_h', NULL, 15, 19)")
        self.assertEqual(db.execute(counts).fetchone(), (1, 1, 0, 1, 1, 1, 0, 0))

    def test_scope_malloc_and_optimizer_activity_to_rank_and_step(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(globalTid, text, textId, start, end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, correlationId, start, nameId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid, correlationId, start, end);
            INSERT INTO StringIds VALUES (1, 'cudaMalloc_v3020'), (2, 'cudaMallocAsync'), (3, 'cudaLaunchKernel');
        """)
        # The processes reuse correlation IDs. The second rank has six
        # late launches and the third overlaps part of each SGD pair.
        for rank in (1, 2, 3):
            pid = rank << 24
            def mark(label, start, end, thread=1):
                db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?, ?)",
                           (pid + thread, "meon/" + label, start, end))

            mark("forward/step" if rank == 1 else "training/step", 0, 100)
            mark("forward/layer1" if rank == 1 else "forward_pass", 1, 10)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, 100, 2, 1)", (pid + 2,))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, 101, 2, 2)", (pid + 1,))
            if rank == 1:
                mark("forward/step", 110, 200)
                mark("forward/layer3", 130, 145)
                mark("control/close", 201, 220)
                continue
            if rank == 3:
                mark("control/close", 100, 110)
            for t in (20, 50, 80):
                mark("backward_pass", t, t + 10)
                mark("control/deferred_backward", t + 9, t + 17, thread=2)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, 102, 25, 1)", (pid + 1,))
            for i in range(6):
                launch = 91 + i if rank == 2 else 31 + i // 2 * 30 + i % 2
                start = 100 + i * 4 if rank == 2 else 32 + i // 2 * 30 + i % 2 * 4
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, 3)", (pid + 1, i, launch))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", (pid, i, start, start + 4))
        sql = Path(__file__).resolve().parents[2] / "scripts/caller_output_profile.sql"
        self.assertEqual(db.execute(sql.read_text()).fetchall(), [
            (1, 1, 1, 0, 100e-6, None, None, None, 220e-6, 9e-6, None, 19e-6),
            (1, 2, 0, 0, 90e-6, None, None, None, 220e-6, 15e-6, None, 19e-6),
            (2, 1, 1, 1, 100e-6, 6, 24e-6, 24e-6, 124e-6, 9e-6, 10e-6, None),
            (3, 1, 1, 1, 100e-6, 6, 24e-6, 9e-6, 110e-6, 9e-6, 10e-6, 10e-6),
        ])
