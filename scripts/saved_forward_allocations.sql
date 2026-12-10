-- Run against an Nsight Systems SQLite export. CUDA API calls are host events
-- and belong to the enclosing NVTX range on the same process and thread.
WITH ranges AS (
    SELECT n.globalTid, n.start, n.end, coalesce(n.text, s.value) AS name
    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
    WHERE name IN ('meon/forward/save_for_backward', 'meon/forward/save_h',
                   'meon/forward/pack_input', 'meon/forward/allocate_saved_slot')
), mallocs AS (
    SELECT r.globalTid, r.start, r.end
    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
    WHERE s.value = 'cudaMalloc' OR s.value GLOB 'cudaMalloc_v[0-9]*'
), counts AS (
    SELECT n.*, (SELECT count(*) FROM mallocs m
                 WHERE m.globalTid = n.globalTid AND m.start >= n.start AND m.end <= n.end) AS calls
    FROM ranges n
), saves AS (
    SELECT c.*, EXISTS (
        SELECT 1 FROM ranges a WHERE a.name = 'meon/forward/allocate_saved_slot'
        AND a.globalTid = c.globalTid AND a.start >= c.start AND a.end <= c.end
    ) AS expanded
    FROM counts c WHERE name = 'meon/forward/save_for_backward'
)
SELECT count(*) AS saves, count(DISTINCT globalTid) AS save_threads, sum(expanded) AS expanded_saves,
       sum(calls) AS raw_cudaMalloc, sum(CASE WHEN expanded = 0 THEN calls ELSE 0 END) AS raw_without_expansion,
       (SELECT sum(calls) FROM counts WHERE name = 'meon/forward/save_h') AS h_mallocs,
       (SELECT sum(calls) FROM counts WHERE name = 'meon/forward/pack_input') AS x_mallocs
FROM saves;

-- X is a gather kernel. In the full-size BF16 comparison H is the largest
-- device copy in a save, with 2 * 2048 interleaved columns and two bytes per element.
SELECT max(c.bytes) AS largest_save_d2d_bytes, max(c.bytes) / (2 * 2048 * 2) AS max_h_rows_bf16_i2048
FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid = n.globalTid AND r.start >= n.start AND r.end <= n.end
JOIN CUPTI_ACTIVITY_KIND_MEMCPY c ON c.correlationId = r.correlationId AND (c.globalPid >> 24) = (r.globalTid >> 24)
WHERE coalesce(n.text, s.value) = 'meon/forward/save_for_backward' AND c.copyKind = 8;
