import sqlite3
import unittest
from pathlib import Path


REPORT = (Path(__file__).resolve().parents[2] / "scripts" / "staging_release.sql").read_text()


class StagingReleaseReportTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(globalPid, deviceId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, start, end, nameId);
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(globalTid, uint64Value, text, textId, start, end);
            INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (8 << 24, 4), (9 << 24, 7);
            INSERT INTO StringIds VALUES (1, 'cudaStreamWaitEvent_v3020'), (2, 'cudaStreamSynchronize_v3020');
        """)

    def event(self, process, iteration, name, start, end=None, thread=1):
        self.db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, NULL, ?, ?)",
                        ((process << 24) + thread, iteration, name, start, end))

    def phase(self, process, iteration, name, start, end=None):
        self.event(process, iteration, "router/staging_release/" + name, start, end)

    def test_last_successful_wake_uses_absolute_time_and_iteration_payload(self):
        self.phase(8, 5, "scatter_setup", 1000, 20000)
        self.phase(8, 5, "input_requested", 30000)
        self.phase(9, 5, "arm_up", 20000, 22000)
        self.phase(9, 5, "scatter_setup", 23000, 24200)
        self.phase(9, 5, "scheduler_reset", 25000, 30300)
        self.phase(9, 5, "stream_sync", 30800, 33200)
        self.phase(9, 5, "input_requested", 34500)
        self.phase(8, 6, "input_requested", 50000)
        self.phase(9, 6, "arm_up", 51000, 52000)  # No successful request.
        first, second = self.db.execute(REPORT)
        self.assertEqual((first["last_gpu"], first["iteration"], first["ranks_seen"]), (7, 5, 2))
        self.assertEqual((first["ranked_by"], first["arm_to_wake_us"]), ("native wake", 14.5))
        self.assertEqual((first["scatter_setup_us"], first["scheduler_reset_us"]), (1.2, 5.3))
        self.assertEqual((first["stream_sync_us"], first["sync_end_to_wake_us"]), (2.4, 1.3))
        self.assertIsNone(first["wait_previous_local_us"])
        self.assertIsNone(first["scatter_route_lock_wait_us"])  # Report 57 has only the enclosing range.
        self.assertIsNone(first["scatter_after_route_lock_us"])
        self.assertIsNone(first["peer_transport_overlap_us"])
        self.assertEqual((second["last_gpu"], second["iteration"], second["ranks_seen"]), (4, 6, 1))
        self.assertIsNone(second["scatter_setup_us"])

    def test_scatter_lock_wait_and_peer_writer_overlap(self):
        wait = "router/scatter_route_lock_wait"
        held = "router/peer_transport_route_lock_held"
        for iteration, start in [(5, 10000), (6, 50000), (7, 90000)]:
            self.phase(9, iteration, "scatter_setup", start, start + 6000)
            self.event(9, None, wait, start + 100, start + 4100)
            self.phase(9, iteration, "input_requested", start + 7000)
        self.event(9, None, wait, 10200, 13800, thread=3)  # Concurrent call on another thread.
        self.event(9, None, wait, 18000, 19500)  # Same thread, outside the release.
        self.event(8, 5, held, 10000, 14000, thread=2)  # Other rank's mutex.
        self.event(9, 4, held, 10000, 14000, thread=2)  # Other iteration.
        self.event(9, 5, held, 9000, 12600, thread=2)  # Overlaps 2500 ns of the acquisition.
        self.event(9, 6, held, 55000, 57000, thread=2)  # Writer observed, disjoint.
        self.event(9, 7, held, 90500, thread=2)  # Writer range missing its end.
        rows = self.db.execute(REPORT).fetchall()
        self.assertEqual([r["iteration"] for r in rows], [5, 6, 7])
        for row in rows:
            self.assertEqual(row["scatter_setup_us"], 6.0)
            self.assertEqual(row["scatter_route_lock_wait_us"], 4.0)
            self.assertEqual(row["scatter_after_route_lock_us"], 1.9)
        self.assertEqual([r["peer_transport_overlap_us"] for r in rows], [2.5, 0.0, None])

    def test_older_report_finds_the_api_gap_on_the_releasing_thread(self):
        self.db.executescript("""
            INSERT INTO StringIds VALUES (3, 'meon/metadata/release_staged_input');
            INSERT INTO NVTX_EVENTS VALUES ((8 << 24) + 2, NULL, NULL, 3, 1000, 40000),
                                           ((9 << 24) + 3, NULL, NULL, 3, 30000, 50000);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                ((9 << 24) + 3, 32000, 33000, 1), ((9 << 24) + 3, 41000, 42000, 2),
                ((9 << 24) + 4, 39000, 40000, 1);
        """)
        row, = self.db.execute(REPORT)
        self.assertEqual((row["last_gpu"], row["ranked_by"], row["iteration"]), (7, "Python return", 1))
        self.assertEqual((row["legacy_release_us"], row["legacy_wait_to_sync_us"]), (20.0, 8.0))
        self.assertIsNone(row["scatter_setup_us"])
        self.assertIsNone(row["scheduler_reset_us"])
        self.assertIsNone(row["scatter_route_lock_wait_us"])
