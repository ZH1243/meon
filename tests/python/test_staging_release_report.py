import sqlite3
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
REPORT = (SCRIPTS / "staging_release.sql").read_text()
INSTALL_REPORT = (SCRIPTS / "route_install.sql").read_text()
HANDOFF_REPORT = (SCRIPTS / "metadata_handoff.sql").read_text()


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

    def test_metadata_handoff_splits_late_entry_native_wakeup_and_python_return(self):
        prefix = "meon/metadata/"
        self.db.execute("INSERT INTO StringIds VALUES (3, ?)", (prefix + "native_ready_published",))
        for process, entered, returned, observed, request in (
            (8, 100_000, 520_000, 521_000, 526_000),  # Already waiting, slow native return.
            (9, 210_000, 212_000, 530_000, 536_000),  # Late entry, slow Python resumption.
        ):
            self.db.execute("INSERT INTO NVTX_EVENTS VALUES (?, 3, NULL, 3, 200000, NULL)",
                            ((process << 24) + 2,))
            self.event(process, 3, prefix + "native_wait_enter", entered)
            self.event(process, 3, prefix + "native_wait_return", returned)
            self.event(process, None, prefix + "ready", observed)
            self.event(process, 3, prefix + "native_wait_return", observed - 1, thread=3)
            self.event(process, 2, prefix + "native_ready_published", 190_000, thread=2)
            self.phase(process, 3, "local_forwarding_requested", request)

        last, first = self.db.execute(HANDOFF_REPORT)
        fields = ("gpu", "ranks_seen", "request_rank", "wait_entry_from_publish_us", "ready_and_waiting_to_return_us",
                  "native_return_to_python_us", "python_to_request_us", "publish_to_request_us")
        self.assertEqual(tuple(last[key] for key in fields), (7, 2, 1, 10, 2, 318, 6, 336))
        self.assertEqual(tuple(first[key] for key in fields), (4, 2, 2, -100, 320, 1, 5, 326))

    def test_metadata_handoff_handles_older_and_incomplete_captures(self):
        prefix = "meon/metadata/"
        self.event(8, None, prefix + "ready", 5000)
        self.phase(8, 1, "local_forwarding_requested", 7000)
        self.event(8, 2, prefix + "native_wait_enter", 12000)
        self.event(8, None, prefix + "ready", 15000, thread=3)
        self.phase(8, 2, "local_forwarding_requested", 18000)
        self.event(8, 3, prefix + "native_wait_enter", 24000)  # Cancelled without a request.
        old, partial = self.db.execute(HANDOFF_REPORT)
        self.assertEqual(old["python_to_request_us"], 2)
        self.assertIsNone(partial["python_to_request_us"])
        for row in (old, partial):
            for key in ("ready_and_waiting_to_return_us", "native_return_to_python_us", "publish_to_request_us"):
                self.assertIsNone(row[key])

    def test_exchange_worker_request_can_precede_the_wait_or_follow_python(self):
        prefix = "meon/metadata/"
        for epoch, entered, returned, python, request in (
            (1, 12000, 17000, 20000, 11000), (2, 9000, 12000, 14000, 16000)
        ):
            base = epoch * 100000
            self.event(8, epoch, prefix + "native_ready_published", base + 10000, thread=2)
            self.event(8, epoch, "router/staging_release/local_forwarding_requested", base + request, thread=2)
            self.event(8, epoch, prefix + "native_wait_enter", base + entered)
            self.event(8, epoch, prefix + "native_wait_return", base + returned)
            self.event(8, None, prefix + "ready", base + python)
            self.event(8, epoch, prefix + "native_wait_return", base + returned - 1, thread=3)
        early, late = self.db.execute(HANDOFF_REPORT)
        fields = ("handoff_mode", "publish_to_request_us", "python_to_request_us",
                  "wait_entry_from_publish_us", "ready_and_waiting_to_return_us", "native_return_to_python_us")
        self.assertEqual(tuple(early[key] for key in fields), ("exchange_worker", 1, -9, 2, 5, 3))
        self.assertEqual(tuple(late[key] for key in fields), ("exchange_worker", 6, 2, -1, 2, 2))

    def test_install_phases_match_the_call_thread_and_clip_at_first_cuda_api(self):
        parent = "meon/metadata/install_before_staging"
        trace = "router/route_install/"
        self.event(8, None, parent, 1000, 31000)
        self.event(9, None, parent, 1000, 24000)
        for name, start, end in [
            ("expert_views", 7000, 8000), ("source_route_validation", 9000, 13000),
            ("route_lock_wait", 14000, 16000), ("expert_lock_wait", 16100, 16200),
            ("down_worker_wait", 17000, 20000), ("scatter_worker_wait", 20500, 22500),
        ]:
            self.event(8, 12, trace + name, start, end)
        self.db.executescript("""
            INSERT INTO StringIds VALUES (3, 'router/route_install/remote_x3_x4');
            INSERT INTO NVTX_EVENTS VALUES ((8 << 24) + 1, 12, NULL, 3, 2000, 6500);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                ((8 << 24) + 2, 1500, 1800, 2), ((8 << 24) + 1, 500, 1400, 2),
                ((8 << 24) + 1, 21000, 22000, 2), ((8 << 24) + 1, 23000, 24000, 2);
        """)
        self.event(8, 11, trace + "remote_x3_x4", 500, 1500)  # Outside this install.
        self.event(8, 10, trace + "remote_x3_x4", 2000, 10000, thread=2)
        self.event(9, 13, trace + "route_lock_wait", 12000, 12000)
        self.event(9, 13, trace + "down_worker_wait", 13000)  # Truncated range.
        first, second = self.db.execute(INSTALL_REPORT)
        self.assertEqual((first["gpu"], first["iteration"], first["install_us"], first["before_first_cuda_us"]),
                         (4, 12, 30.0, 20.0))
        for name, duration in [("remote_x3_x4", 4.5), ("expert_views", 1.0), ("source_route_validation", 4.0),
                               ("route_lock_wait", 2.0), ("expert_lock_wait", 0.1), ("down_worker_wait", 3.0),
                               ("scatter_worker_wait", 2.0), ("other_before_cuda", 4.9)]:
            self.assertEqual(first[name + "_us"], duration, name)
        self.assertEqual((second["gpu"], second["iteration"], second["route_lock_wait_us"]), (7, 13, 0.0))
        for name in ("before_first_cuda_us", "other_before_cuda_us", "down_worker_wait_us", "scatter_worker_wait_us"):
            self.assertIsNone(second[name])

    def test_older_install_uses_only_its_own_release_to_recover_iteration(self):
        parent = "meon/metadata/install_before_staging"
        self.event(8, None, parent, 1000, 11000)
        self.event(8, None, "meon/metadata/release_staged_input", 12000, 16000)
        self.phase(8, 5, "input_requested", 15000)
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES ((8 << 24) + 1, 4000, 5000, 2)")
        self.event(8, None, parent, 20000, 26000)
        self.phase(8, 6, "input_requested", 27000)  # No enclosing release.
        self.event(8, None, parent, 30000, 36000)
        self.event(8, None, "meon/metadata/release_staged_input", 37000, 39000)
        self.phase(8, 7, "input_requested", 38000)
        self.event(8, None, parent, 40000)  # No completed install to measure.
        rows = {r["install_start_ns"]: r for r in self.db.execute(INSTALL_REPORT)}
        self.assertEqual({s: r["iteration"] for s, r in rows.items()}, {1000: 5, 20000: None, 30000: 7})
        first = rows[1000]
        self.assertEqual((first["install_us"], first["before_first_cuda_us"]), (10.0, 3.0))
        self.assertIsNone(first["remote_x3_x4_us"])
        self.assertIsNone(first["other_before_cuda_us"])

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

    def test_scatter_registration_phases_belong_to_the_last_requesting_thread(self):
        trace = "router/scatter_setup/"
        wait = "router/scatter_route_lock_wait"
        self.phase(8, 5, "input_requested", 31000)
        self.phase(9, 5, "scatter_setup", 1000, 8000)  # Previous attempt.
        self.event(9, None, wait, 1100, 1500)
        self.event(9, 5, trace + "lookup_job", 1600, 7000)
        self.phase(9, 5, "scatter_setup", 10000, 30000)
        self.event(9, None, wait, 10100, 12100)
        self.event(9, 5, trace + "expert_lock_wait", 12300, 14000)
        self.event(9, 5, trace + "lookup_job", 14500, 16700)
        self.event(9, 5, trace + "slab_setup", 17000, 20200)
        self.event(9, 5, trace + "worker_lock_wait", 20600, 24600)
        self.db.executescript("""
            INSERT INTO StringIds VALUES (3, 'router/scatter_setup/enqueue_and_notify');
            INSERT INTO NVTX_EVENTS VALUES ((9 << 24) + 1, 5, NULL, 3, 25000, 27800);
        """)
        self.phase(9, 5, "input_requested", 32000)
        self.event(9, 5, "router/staging_release/scatter_setup", 11000, 31500, thread=2)
        self.event(9, 5, trace + "slab_setup", 13000, 28000, thread=2)
        self.event(9, 4, trace + "slab_setup", 13000, 28000)  # Different iteration.
        self.event(9, 5, trace + "slab_setup", 11000, 16000)  # Starts before the route lock was acquired.
        self.event(9, 5, trace + "slab_setup", 28000, 33000)  # Crosses the end of registration.

        row, = self.db.execute(REPORT)
        self.assertEqual((row["last_gpu"], row["scatter_tid"], row["scatter_setup_start_ns"]), (7, 1, 10000))
        self.assertEqual((row["scatter_setup_us"], row["scatter_after_route_lock_us"]), (20.0, 17.9))
        for name, duration in [("expert_lock_wait", 1.7), ("lookup_job", 2.2), ("slab_setup", 3.2),
                               ("worker_lock_wait", 4.0), ("enqueue_and_notify", 2.8),
                               ("other_after_route_lock", 4.0)]:
            self.assertEqual(row["scatter_" + name + "_us"], duration, name)

    def test_incomplete_scatter_phase_leaves_its_duration_and_remainder_unknown(self):
        self.phase(9, 6, "scatter_setup", 1000, 15000)
        self.event(9, None, "router/scatter_route_lock_wait", 1110, 1210)
        self.event(9, 6, "router/scatter_setup/expert_lock_wait", 1300, 1300)
        self.event(9, 6, "router/scatter_setup/lookup_job", 1400)
        self.phase(9, 6, "input_requested", 17000)
        row, = self.db.execute(REPORT)
        self.assertEqual(row["scatter_expert_lock_wait_us"], 0.0)
        self.assertIsNone(row["scatter_lookup_job_us"])
        self.assertIsNone(row["scatter_other_after_route_lock_us"])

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
