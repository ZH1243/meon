-- One node, one worker per GPU. Rank 1 made the last observed forwarding request.
WITH workers AS (
    SELECT DISTINCT globalPid >> 24 AS process, deviceId AS gpu
    FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
), events AS (
    SELECT n.rowid AS id, n.globalTid >> 24 AS process, n.globalTid AS thread,
           n.uint64Value AS iteration, n.start, coalesce(n.text, s.value) AS name
    FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON s.id = n.textId
    WHERE coalesce(n.text, s.value) IN (
        'meon/metadata/native_ready_published', 'meon/metadata/native_wait_enter',
        'meon/metadata/native_wait_return', 'meon/metadata/ready',
        'router/staging_release/local_forwarding_requested')
), caller AS (
    SELECT *, lag(name) OVER ordered AS previous_name, lag(start) OVER ordered AS previous_ns,
           lead(name) OVER ordered AS next_name, lead(start) OVER ordered AS next_ns,
           lead(iteration) OVER ordered AS next_iteration,
           lead(name, 2) OVER ordered AS second_name, lead(start, 2) OVER ordered AS second_ns
    FROM events WHERE name <> 'meon/metadata/native_ready_published'
    WINDOW ordered AS (PARTITION BY thread ORDER BY start, id)
), requests AS (
    SELECT process, thread, iteration, start AS request_ns,
           CASE WHEN previous_name = 'meon/metadata/ready' THEN previous_ns END AS caller_python_ns
    FROM caller WHERE name = 'router/staging_release/local_forwarding_requested'
), waits AS (
    -- Python's ready mark has no payload. Pair it with the matching wait on
    -- its own thread, even if the exchange worker already requested forwarding.
    SELECT process, thread, iteration, start AS entered_ns,
           CASE WHEN next_name = 'meon/metadata/native_wait_return' AND next_iteration = iteration
                THEN next_ns END AS returned_ns,
           CASE WHEN next_name = 'meon/metadata/native_wait_return' AND next_iteration = iteration
                     AND second_name = 'meon/metadata/ready' THEN second_ns END AS wait_python_ns
    FROM caller WHERE name = 'meon/metadata/native_wait_enter'
), handoffs AS (
    SELECT r.*, p.start AS published_ns, w.entered_ns, w.returned_ns,
           CASE WHEN p.thread = r.thread THEN w.wait_python_ns ELSE r.caller_python_ns END AS python_ns,
           CASE WHEN p.thread = r.thread THEN 'exchange_worker'
                WHEN p.thread IS NOT NULL OR r.caller_python_ns IS NOT NULL THEN 'caller'
                ELSE 'unknown' END AS handoff_mode
    FROM requests AS r
    LEFT JOIN events AS p ON p.process = r.process AND p.iteration = r.iteration
        AND p.name = 'meon/metadata/native_ready_published' AND p.start <= r.request_ns
    LEFT JOIN waits AS w ON w.process = r.process AND w.iteration = r.iteration
        AND (p.thread = r.thread OR w.thread = r.thread)
)
SELECT iteration, gpu, count(*) OVER (PARTITION BY iteration) AS ranks_seen,
       rank() OVER (PARTITION BY iteration ORDER BY request_ns DESC) AS request_rank,
       request_ns,
       round((entered_ns - published_ns) / 1000.0, 3) AS wait_entry_from_publish_us,
       round((returned_ns - max(entered_ns, published_ns)) / 1000.0, 3) AS ready_and_waiting_to_return_us,
       round((python_ns - returned_ns) / 1000.0, 3) AS native_return_to_python_us,
       round((request_ns - python_ns) / 1000.0, 3) AS python_to_request_us,
       round((request_ns - published_ns) / 1000.0, 3) AS publish_to_request_us, handoff_mode
FROM handoffs JOIN workers USING (process)
ORDER BY iteration, request_rank, gpu;
