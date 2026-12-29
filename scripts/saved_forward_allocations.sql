-- Run against an Nsight Systems SQLite export. CUDA API calls are host events
-- and belong to the enclosing NVTX range on the same process and thread.
WITH ranges AS (
    SELECT n.globalTid, n.start, n.end, coalesce(n.text, s.value) AS name
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE name IN ('meon/forward/save_for_backward', 'meon/forward/save_h',
                   'meon/forward/allocate_saved_h',
                   'meon/forward/pack_input', 'meon/forward/allocate_saved_slot')
), mallocs AS (
    SELECT r.globalTid, r.start, r.end
    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
    WHERE s.value = 'cudaMalloc' OR s.value GLOB 'cudaMalloc_v[0-9]*'
), counts AS (
    SELECT n.*, (SELECT count(*) FROM mallocs m
                 WHERE m.globalTid = n.globalTid AND m.start >= n.start AND m.end <= n.end) AS calls
    FROM ranges n
)
-- Slots may grow at bind time on another thread. Older traces grew them inside capture.
SELECT count(*) AS saves, count(DISTINCT globalTid) AS save_threads, sum(calls) AS raw_cudaMalloc,
       (SELECT count(*) FROM counts WHERE name = 'meon/forward/allocate_saved_slot') AS expanded_saves,
       (SELECT total(calls) FROM counts WHERE name = 'meon/forward/allocate_saved_slot') AS slot_mallocs,
       (SELECT count(*) FROM counts WHERE name = 'meon/forward/save_h') AS h_copy_ranges,
       (SELECT total(calls) FROM counts WHERE name IN ('meon/forward/save_h', 'meon/forward/allocate_saved_h')) AS h_mallocs,
       (SELECT total(calls) FROM counts WHERE name = 'meon/forward/pack_input') AS x_mallocs
FROM counts WHERE name = 'meon/forward/save_for_backward';

-- With direct H stores the remaining copies are metadata, so their sizes
-- cannot be used to infer the number of preactivation rows.
SELECT max(c.bytes) AS largest_save_d2d_bytes
FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid = n.globalTid AND r.start >= n.start AND r.end <= n.end
JOIN CUPTI_ACTIVITY_KIND_MEMCPY c ON c.correlationId = r.correlationId AND (c.globalPid >> 24) = (r.globalTid >> 24)
WHERE coalesce(n.text, s.value) = 'meon/forward/save_for_backward' AND c.copyKind = 8;
