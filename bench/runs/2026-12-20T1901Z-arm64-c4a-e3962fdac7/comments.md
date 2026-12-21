# 2026-12-20T1901Z-arm64-c4a-e3962fdac7

Repro of the t=4 `batch_competitors` timeout in 2026-12-19T2107Z: `ONLY=batch_competitors
THREAD_LIST=4`, callers = cores (4), published 0.3.2. Finished in 87 min with every row and
`[cores]` budget ok (peak 4.03); no stall. Client RSS peak 28.4 GB on the 32 GB VM (`mem.log`, one
sample per 2 min), the same as the CALLERS=1 run beside it (2026-12-20T1900Z).
