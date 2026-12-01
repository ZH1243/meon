-- Host timings for each split benchmark route install in a one-node Nsight export.
WITH workers AS (
    SELECT DISTINCT globalPid >> 24 AS process, deviceId AS gpu FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
), events AS (
    SELECT n.globalTid AS thread, n.uint64Value AS iteration, coalesce(n.text, s.value) AS name, n.start, n.end
    FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON s.id = n.textId
    WHERE coalesce(n.text, s.value) GLOB 'router/route_install/*'
       OR coalesce(n.text, s.value) IN ('meon/metadata/install_before_staging', 'meon/metadata/release_staged_input',
                                        'router/staging_release/input_requested')
), calls AS (
    SELECT thread, start, end, lead(start) OVER (PARTITION BY thread >> 24 ORDER BY start) AS next_install
    FROM events WHERE name = 'meon/metadata/install_before_staging'
), bounds AS (
    SELECT c.thread, c.start, c.end, c.next_install, min(a.start) AS first_cuda
    FROM calls AS c LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS a
      ON a.globalTid = c.thread AND a.start >= c.start AND a.end <= c.end
    WHERE c.end IS NOT NULL
    GROUP BY c.thread, c.start, c.end, c.next_install
), phases AS (
    SELECT thread, iteration, start, end, substr(name, length('router/route_install/') + 1) AS phase,
           (end - start) / 1000.0 AS duration_us
    FROM events WHERE name GLOB 'router/route_install/*' AND iteration IS NOT NULL AND end IS NOT NULL
)
SELECT coalesce(min(p.iteration), (
           -- Older captures carry the iteration on the local request inside the following staging release.
           SELECT CASE WHEN count(*) = 1 THEN min(w.iteration) END
           FROM events AS rel JOIN events AS w ON w.thread = rel.thread
             AND w.name = 'router/staging_release/input_requested' AND w.start BETWEEN rel.start AND rel.end
           WHERE rel.name = 'meon/metadata/release_staged_input' AND rel.thread = b.thread
             AND rel.start >= b.end AND (b.next_install IS NULL OR rel.end <= b.next_install)
       )) AS iteration,
       workers.gpu, b.start AS install_start_ns,
       round((b.end - b.start) / 1000.0, 3) AS install_us,
       round((b.first_cuda - b.start) / 1000.0, 3) AS before_first_cuda_us,
       round(max(CASE p.phase WHEN 'remote_x3_x4' THEN p.duration_us END), 3) AS remote_x3_x4_us,
       round(max(CASE p.phase WHEN 'expert_views' THEN p.duration_us END), 3) AS expert_views_us,
       round(max(CASE p.phase WHEN 'source_route_validation' THEN p.duration_us END), 3) AS source_route_validation_us,
       round(max(CASE p.phase WHEN 'route_lock_wait' THEN p.duration_us END), 3) AS route_lock_wait_us,
       round(max(CASE p.phase WHEN 'expert_lock_wait' THEN p.duration_us END), 3) AS expert_lock_wait_us,
       round(max(CASE p.phase WHEN 'down_worker_wait' THEN p.duration_us END), 3) AS down_worker_wait_us,
       round(max(CASE p.phase WHEN 'scatter_worker_wait' THEN p.duration_us END), 3) AS scatter_worker_wait_us,
       -- The native phases on the installing thread are disjoint. Count only the part before the first API.
       round((b.first_cuda - b.start - sum(max(0, min(p.end, b.first_cuda) - p.start))) / 1000.0, 3) AS other_before_cuda_us
FROM bounds AS b JOIN workers ON workers.process = (b.thread >> 24)
LEFT JOIN phases AS p ON p.thread = b.thread AND p.start >= b.start AND p.end <= b.end
GROUP BY b.thread, b.start, workers.gpu
ORDER BY iteration, workers.gpu, b.start;
