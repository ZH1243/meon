-- One row per rank and step from a full, unchecked Nsight Systems export.
-- Use --trace-up-launch for the coordinator's deferred completion ranges.
WITH ranges AS (
    SELECT n.globalTid AS tid, n.globalTid >> 24 AS pid, n.start, n.end,
           coalesce(n.text, s.value) AS name
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE n.end IS NOT NULL AND coalesce(n.text, s.value) LIKE 'meon/%'
), steps AS (
    SELECT *, row_number() OVER (PARTITION BY tid ORDER BY start) AS step
    FROM ranges WHERE name IN ('meon/training/step', 'meon/forward/step')
), calls AS (
    SELECT s.pid, s.tid, s.step, s.end AS step_end, c.start, c.end,
           c.name = 'meon/backward_pass' AS backward
    FROM steps s JOIN ranges c ON c.tid = s.tid AND c.start >= s.start AND c.end <= s.end
    WHERE c.name IN ('meon/forward_pass', 'meon/backward_pass') OR c.name GLOB 'meon/forward/layer[123]'
), allocations AS (
    -- Include coordinator allocations in the same process during each call.
    SELECT r.globalTid >> 24 AS pid, r.start
    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
    WHERE s.value = 'cudaMalloc' OR s.value GLOB 'cudaMalloc_v[0-9]*'
), counts AS (
    SELECT c.pid, c.step, sum(1 - c.backward) AS forward_malloc, sum(c.backward) AS backward_malloc
    FROM calls c JOIN allocations a ON a.pid = c.pid AND a.start >= c.start AND a.start < c.end
    GROUP BY c.pid, c.step
), gaps AS (
    -- After a backward returns, the only main-thread kernel launches before
    -- the next backward or step end are the two SGD adds (six after B1 in v2).
    SELECT pid, tid, step, end AS start,
           lead(start, 1, step_end) OVER (PARTITION BY tid, step ORDER BY start) AS stop
    FROM calls WHERE backward
), updates AS (
    SELECT g.pid, g.step, k.start, k.end
    FROM gaps g JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
      ON r.globalTid = g.tid AND r.start >= g.start AND r.start < g.stop
    JOIN CUPTI_ACTIVITY_KIND_KERNEL k
      ON k.correlationId = r.correlationId AND k.globalPid >> 24 = g.pid
), sgd AS (
    SELECT u.pid, u.step, count(*) AS kernels, max(u.end) AS last_update,
           sum(u.end - u.start) AS total_ns,
           sum(coalesce(min(u.end, d.end) - max(u.start, d.start), 0)) AS overlap_ns
    FROM updates u LEFT JOIN ranges d ON d.pid = u.pid AND d.name = 'meon/control/deferred_backward'
        AND u.start < d.end AND u.end > d.start
    GROUP BY u.pid, u.step
)
SELECT s.pid, s.step, coalesce(c.forward_malloc, 0) AS forward_malloc,
       coalesce(c.backward_malloc, 0) AS backward_malloc,
       (s.end - s.start) / 1e6 AS host_step_ms,
       g.kernels AS sgd_kernels, g.total_ns / 1e6 AS sgd_ms,
       (g.total_ns - g.overlap_ns) / 1e6 AS exposed_sgd_ms,
       (max(max(s.end, coalesce(g.last_update, 0))) OVER (PARTITION BY s.pid)
        - min(s.start) OVER (PARTITION BY s.pid)) / 1e6 AS end_to_end_ms
FROM steps s LEFT JOIN counts c USING (pid, step) LEFT JOIN sgd g USING (pid, step)
ORDER BY s.pid, s.step;
