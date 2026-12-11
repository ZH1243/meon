-- One row per GPU and run_forward2.py layer in a node's Nsight Systems SQLite export.
-- Native marks carry the zero-based return epoch. Python marks belong to the enclosing layer.
WITH events AS (
    SELECT n.globalTid AS tid, n.globalTid >> 24 AS pid, n.start, n.end, n.uint64Value AS epoch,
           coalesce(n.text, s.value) AS name
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE coalesce(n.text, s.value) GLOB 'meon/return_tail/*'
       OR coalesce(n.text, s.value) GLOB 'meon/forward/layer[1-3]'
), layers AS (
    SELECT pid, tid, start, end, CAST(substr(name, -1) AS INTEGER) AS layer
    FROM events WHERE name GLOB 'meon/forward/layer[1-3]' AND end IS NOT NULL
), marks AS (
    SELECT pid, start, epoch, substr(name, length('meon/return_tail/') + 1) AS stage
    FROM events WHERE name GLOB 'meon/return_tail/*'
), ranked_qps AS (
    SELECT pid, epoch, start, substr(stage, 1, 7) AS direction, substr(stage, 9) AS peer_qp,
           row_number() OVER (PARTITION BY pid, epoch, substr(stage, 1, 7) ORDER BY start DESC, stage) AS ordinal
    FROM marks WHERE stage GLOB 'send_cq/*' OR stage GLOB 'recv_cq/*'
), completions AS (
    SELECT pid, epoch, count(CASE WHEN direction = 'recv_cq' THEN 1 END) AS recv_qps,
           count(CASE WHEN direction = 'send_cq' THEN 1 END) AS send_qps,
           max(CASE WHEN direction = 'recv_cq' AND ordinal = 1 THEN peer_qp END) AS last_recv_qp,
           max(CASE WHEN direction = 'send_cq' AND ordinal = 1 THEN peer_qp END) AS last_send_qp,
           max(CASE WHEN direction = 'recv_cq' THEN start END) AS recv_ns,
           max(CASE WHEN direction = 'send_cq' THEN start END) AS send_ns
    FROM ranked_qps GROUP BY pid, epoch
), host AS (
    SELECT l.pid, l.start, l.layer, l.end - l.start AS layer_ns,
           max(CASE WHEN m.stage = 'all_markers' OR m.stage GLOB '*_cq/*' THEN m.epoch END) AS epoch,
           max(CASE m.stage WHEN 'coordinator_wait_enter' THEN m.start END) AS poll_start_ns,
           max(CASE m.stage WHEN 'all_markers' THEN m.start END) AS observed_ns,
           max(CASE m.stage WHEN 'receive_visible' THEN m.start END) AS visible_ns,
           max(CASE m.stage WHEN 'native_payload_done' THEN m.start END) AS native_ns,
           max(CASE m.stage WHEN 'coordinator_returned' THEN m.start END) AS coordinator_ns,
           max(CASE m.stage WHEN 'python_wait' THEN m.start END) AS wait_ns,
           max(CASE m.stage WHEN 'python_resumed' THEN m.start END) AS resumed_ns
    FROM layers l LEFT JOIN marks m ON m.pid = l.pid AND m.start BETWEEN l.start AND l.end
    GROUP BY l.pid, l.start, l.end, l.layer
), kernels AS (
    SELECT k.globalPid >> 24 AS pid, k.deviceId AS gpu, k.start, k.end, k.correlationId,
           s.value LIKE '%RegisterInterNodeKernel%' AS inter
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
    WHERE s.value LIKE '%RegisterInterNodeKernel%' OR s.value LIKE '%RegisterIntraNodeKernel%'
), device AS (
    SELECT l.pid, l.start, max(k.gpu) AS gpu,
           max(CASE WHEN k.inter = 0 THEN k.end END) AS local_ns,
           max(CASE WHEN k.inter = 1 THEN api.start END) AS launch_ns,
           max(CASE WHEN k.inter = 1 THEN k.start END) AS inter_ns
    FROM layers l LEFT JOIN kernels k ON k.pid = l.pid AND k.start >= l.start AND k.end <= l.end
    LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME api ON k.inter = 1 AND api.globalTid = l.tid
                                             AND api.correlationId = k.correlationId
    GROUP BY l.pid, l.start
)
SELECT h.epoch, h.layer, d.gpu, coalesce(c.recv_qps, 0) AS recv_qps, coalesce(c.send_qps, 0) AS send_qps,
       c.last_recv_qp, c.last_send_qp,
       round((c.send_ns - c.recv_ns) / 1000.0, 3) AS send_minus_recv_us,
       round(max(0, c.send_ns - max(c.recv_ns, d.local_ns)) / 1000.0, 3) AS send_after_recv_and_local_us,
       round((d.inter_ns - max(c.recv_ns, c.send_ns)) / 1000.0, 3) AS last_cq_to_combine_us,
       round((h.observed_ns - max(c.recv_ns, c.send_ns)) / 1000.0, 3) AS last_cq_to_observed_us,
       round(max(0, h.poll_start_ns - max(c.recv_ns, c.send_ns)) / 1000.0, 3) AS coordinator_late_entry_us,
       round((h.visible_ns - h.observed_ns) / 1000.0, 3) AS visibility_us,
       round((h.native_ns - h.visible_ns) / 1000.0, 3) AS visible_to_native_done_us,
       round((h.coordinator_ns - h.native_ns) / 1000.0, 3) AS native_done_to_coordinator_us,
       round(max(0, h.wait_ns - h.coordinator_ns) / 1000.0, 3) AS main_late_wait_us,
       round((h.resumed_ns - max(h.wait_ns, h.coordinator_ns)) / 1000.0, 3) AS future_handoff_us,
       round((d.launch_ns - h.resumed_ns) / 1000.0, 3) AS resumed_to_launch_api_us,
       round((d.inter_ns - d.launch_ns) / 1000.0, 3) AS launch_api_to_gpu_us,
       round(h.layer_ns / 1000.0, 3) AS forward_layer_us
FROM host h JOIN device d USING (pid, start)
LEFT JOIN completions c USING (pid, epoch)
ORDER BY h.epoch, d.gpu, h.start;
