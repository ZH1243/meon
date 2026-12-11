import sqlite3
import unittest
from pathlib import Path


REPORT = (Path(__file__).resolve().parents[2] / "scripts" / "return_tail.sql").read_text()


class ReturnTailReportTests(unittest.TestCase):
    def test_overlapping_ranks_repeated_epochs_and_missing_marks(self):
        with sqlite3.connect(":memory:") as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                CREATE TABLE NVTX_EVENTS(globalTid, text, textId, uint64Value, start, end);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid, deviceId, shortName, start, end, correlationId);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, correlationId, start);
                INSERT INTO StringIds VALUES (1, 'RegisterIntraNodeKernel'), (2, 'RegisterInterNodeKernel'),
                    (3, 'meon/return_tail/all_markers');
            """)
            for gpu, epoch, base, wait in ((0, 0, 0, 5), (4, 0, 0, 30), (0, 1, 100, 5)):
                pid = (20 + gpu) << 24
                main, coordinator = pid + 1, pid + 2
                db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, NULL, ?, ?)",
                           (main, f"meon/forward/layer{epoch + 1}", base * 1000, (base + 90) * 1000))
                for kind, start, end in ((1, 2, 18), (2, 45, 57)):
                    corr = 10 * epoch + kind
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)",
                               (pid, gpu, kind, (base + start) * 1000, (base + end) * 1000, corr))
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)",
                               (main, corr, (base + start - 2) * 1000))
                if epoch == 1:
                    continue
                for phase, offset, tid, payload in (
                        ("recv_cq/peer1/qp0", 10, pid + 3, epoch), ("recv_cq/peer1/qp4", 15, pid + 4, epoch),
                        ("send_cq/peer1/qp0", 20, pid + 3, epoch), ("send_cq/peer1/qp4", 12, pid + 4, epoch),
                        ("coordinator_wait_enter", 9 if gpu == 0 else 21, coordinator, epoch),
                        ("receive_visible", 23, coordinator, epoch), ("native_payload_done", 24, coordinator, epoch),
                        ("coordinator_returned", 26, coordinator, None), ("python_wait", wait, main, None),
                        ("python_resumed", 32, main, None)):
                    db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, ?, ?, NULL)",
                               (tid, "meon/return_tail/" + phase, payload, (base + offset) * 1000))
                db.execute("INSERT INTO NVTX_EVENTS VALUES (?, NULL, 3, ?, ?, NULL)",
                           (coordinator, epoch, (base + 21) * 1000))
            rows = {(r["gpu"], r["layer"]): r for r in db.execute(REPORT)}
        self.assertEqual(set(rows), {(0, 1), (4, 1), (0, 2)})
        self.assertEqual([r["forward_layer_us"] for r in rows.values()], [90, 90, 90])
        for gpu, handoff in ((0, 6), (4, 2)):
            r = rows[gpu, 1]
            self.assertEqual((r["epoch"], r["recv_qps"], r["send_qps"]), (0, 2, 2))
            self.assertEqual((r["last_recv_qp"], r["last_send_qp"]), ("peer1/qp4", "peer1/qp0"))
            self.assertEqual((r["send_minus_recv_us"], r["send_after_recv_and_local_us"]), (5, 2))
            self.assertEqual(r["last_cq_to_combine_us"], 25)
            self.assertEqual((r["last_cq_to_observed_us"], r["visibility_us"], r["visible_to_native_done_us"]),
                             (1, 2, 1))
            self.assertEqual(r["coordinator_late_entry_us"], 0 if gpu == 0 else 1)
            self.assertEqual(r["main_late_wait_us"], 0 if gpu == 0 else 4)
            self.assertEqual((r["native_done_to_coordinator_us"], r["future_handoff_us"]), (2, handoff))
            self.assertEqual((r["resumed_to_launch_api_us"], r["launch_api_to_gpu_us"]), (11, 2))
        missing = rows[0, 2]
        self.assertEqual((missing["epoch"], missing["recv_qps"], missing["send_qps"]), (None, 0, 0))
        self.assertIsNone(missing["future_handoff_us"])
        self.assertIsNone(missing["send_after_recv_and_local_us"])
