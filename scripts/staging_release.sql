-- Run against the Nsight Systems SQLite export for one node.
WITH workers AS (
    SELECT DISTINCT globalPid >> 24 AS process, deviceId AS gpu
    FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
), events AS (
    SELECT n.globalTid >> 24 AS process, n.globalTid AS thread, n.uint64Value AS iteration,
           coalesce(n.text, s.value) AS name, n.start, n.end
    FROM NVTX_EVENTS AS n
    LEFT JOIN StringIds AS s ON s.id = n.textId
    WHERE coalesce(n.text, s.value) GLOB 'router/staging_release/*'
       OR coalesce(n.text, s.value) IN ('meon/metadata/release_staged_input',
                                        'router/scatter_route_lock_wait', 'router/peer_transport_route_lock_held')
), releases AS (
    SELECT process, iteration,
           max(CASE WHEN name = 'router/staging_release/input_requested' THEN start END) AS wake,
           min(CASE WHEN name = 'router/staging_release/arm_up' THEN start END) AS arm_start,
           max(CASE WHEN name = 'router/staging_release/arm_up' THEN end - start END) AS arm,
           max(CASE WHEN name = 'router/staging_release/scatter_setup' THEN end - start END) AS scatter,
           max(CASE WHEN name = 'router/staging_release/wait_previous_local' THEN end - start END) AS previous,
           max(CASE WHEN name = 'router/staging_release/scheduler_reset' THEN end - start END) AS reset,
           max(CASE WHEN name = 'router/staging_release/stream_sync' THEN end - start END) AS sync,
           max(CASE WHEN name = 'router/staging_release/stream_sync' THEN end END) AS sync_end
    FROM events
    WHERE iteration IS NOT NULL AND name GLOB 'router/staging_release/*'
    GROUP BY process, iteration
), boundaries AS (
    SELECT process, iteration, wake AS boundary, NULL AS legacy_start, NULL AS thread
    FROM releases WHERE wake IS NOT NULL
    UNION ALL
    -- In full older captures, the first Python staging release is iteration 1.
    SELECT process, row_number() OVER (PARTITION BY process ORDER BY start), end, start, thread
    FROM events
    WHERE name = 'meon/metadata/release_staged_input' AND end IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM releases)
), ranked AS (
    SELECT boundaries.*, workers.gpu, count(*) OVER (PARTITION BY iteration) AS ranks_seen,
           rank() OVER (PARTITION BY iteration ORDER BY boundary DESC) AS release_order
    FROM boundaries JOIN workers USING (process)
), latest AS (
    SELECT * FROM ranked WHERE release_order = 1
), scatter_lock AS (
    -- Scatter can also be configured outside staging release. Match the acquisition to its caller.
    SELECT l.process, l.iteration, w.end - w.start AS wait_ns, setup.end - w.end AS after_lock_ns,
           (SELECT sum(max(0, min(w.end, held.end) - max(w.start, held.start)))
            FROM events AS held
            WHERE held.name = 'router/peer_transport_route_lock_held' AND held.end IS NOT NULL
              AND held.process = l.process AND held.iteration = l.iteration) AS peer_overlap_ns
    FROM latest AS l
    JOIN events AS setup ON setup.process = l.process AND setup.iteration = l.iteration
                        AND setup.name = 'router/staging_release/scatter_setup' AND setup.end <= l.boundary
    JOIN events AS w ON w.thread = setup.thread AND w.name = 'router/scatter_route_lock_wait'
                    AND w.start >= setup.start AND w.end <= setup.end
), legacy_gap AS (
    -- Only attribute a gap when this release contains one wait and one sync, in order.
    SELECT l.process, l.iteration,
           min(CASE WHEN s.value GLOB 'cudaStreamSynchronize*' THEN a.start END)
           - max(CASE WHEN s.value GLOB 'cudaStreamWaitEvent*' THEN a.end END) AS gap
    FROM latest AS l
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS a
      ON a.globalTid = l.thread AND a.start >= l.legacy_start AND a.end <= l.boundary
    JOIN StringIds AS s ON s.id = a.nameId
    WHERE s.value GLOB 'cudaStreamSynchronize*' OR s.value GLOB 'cudaStreamWaitEvent*'
    GROUP BY l.process, l.iteration
    HAVING count(*) = 2 AND gap >= 0
)
SELECT l.iteration, l.ranks_seen, l.gpu AS last_gpu,
       CASE WHEN l.legacy_start IS NULL THEN 'native wake' ELSE 'Python return' END AS ranked_by,
       l.boundary AS boundary_ns,
       round((wake - arm_start) / 1000.0, 1) AS arm_to_wake_us,
       round(arm / 1000.0, 1) AS arm_up_us,
       round(scatter / 1000.0, 1) AS scatter_setup_us,
       round(previous / 1000.0, 1) AS wait_previous_local_us,
       round(reset / 1000.0, 1) AS scheduler_reset_us,
       round(sync / 1000.0, 1) AS stream_sync_us,
       round((wake - sync_end) / 1000.0, 1) AS sync_end_to_wake_us,
       round((l.boundary - l.legacy_start) / 1000.0, 1) AS legacy_release_us,
       round(gap / 1000.0, 1) AS legacy_wait_to_sync_us,
       round(wait_ns / 1000.0, 1) AS scatter_route_lock_wait_us,
       round(after_lock_ns / 1000.0, 1) AS scatter_after_route_lock_us,
       round(peer_overlap_ns / 1000.0, 1) AS peer_transport_overlap_us
FROM latest AS l
LEFT JOIN releases USING (process, iteration)
LEFT JOIN legacy_gap USING (process, iteration)
LEFT JOIN scatter_lock USING (process, iteration)
ORDER BY l.iteration, l.gpu;
