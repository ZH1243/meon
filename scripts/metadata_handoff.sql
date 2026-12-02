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
    -- Python's ready mark has no iteration payload. It immediately precedes
    -- the request on the same thread among these four caller-side marks.
    SELECT *, lag(name) OVER ordered AS previous_name, lag(start) OVER ordered AS previous_ns
    FROM events WHERE name <> 'meon/metadata/native_ready_published'
    WINDOW ordered AS (PARTITION BY thread ORDER BY start, id)
), requests AS (
    SELECT process, thread, iteration, start AS request_ns,
           CASE WHEN previous_name = 'meon/metadata/ready' THEN previous_ns END AS python_ns
    FROM caller WHERE name = 'router/staging_release/local_forwarding_requested'
), handoffs AS (
    SELECT r.*,
           max(CASE WHEN e.name = 'meon/metadata/native_ready_published' THEN e.start END) AS published_ns,
           max(CASE WHEN e.thread = r.thread AND e.name = 'meon/metadata/native_wait_enter'
                    THEN e.start END) AS entered_ns,
           max(CASE WHEN e.thread = r.thread AND e.name = 'meon/metadata/native_wait_return'
                    THEN e.start END) AS returned_ns
    FROM requests AS r LEFT JOIN events AS e ON e.process = r.process AND e.iteration = r.iteration
        AND e.start <= coalesce(r.python_ns, r.request_ns)
    GROUP BY r.process, r.thread, r.iteration, r.request_ns, r.python_ns
)
SELECT iteration, gpu, count(*) OVER (PARTITION BY iteration) AS ranks_seen,
       rank() OVER (PARTITION BY iteration ORDER BY request_ns DESC) AS request_rank,
       request_ns,
       round((entered_ns - published_ns) / 1000.0, 3) AS wait_entry_from_publish_us,
       round((returned_ns - max(entered_ns, published_ns)) / 1000.0, 3) AS ready_and_waiting_to_return_us,
       round((python_ns - returned_ns) / 1000.0, 3) AS native_return_to_python_us,
       round((request_ns - python_ns) / 1000.0, 3) AS python_to_request_us,
       round((request_ns - published_ns) / 1000.0, 3) AS publish_to_request_us
FROM handoffs JOIN workers USING (process)
ORDER BY iteration, request_rank, gpu;
