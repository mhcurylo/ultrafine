# 2026-12-21T0914Z-arm64-c4a-83ff2fd845

v0.3.2 fleet rerun (`TAG=v032r2`) on arm c4a-standard-8, bench at `83ff2fd` (per-suite Qdrant
storage, engine groups built and dropped one at a time). Partial: stopped by hand.

- t=8: all 17 steps finished, every `[cores]` budget ok. `batch_competitors` 68 min (70 min on
  2026-12-19), 216 rows.
- t=4: `batch_competitors` finished in 53 min, 216 rows, peak 4.02 cores (it timed out at 3 h on
  2026-12-19). `standalone_systems`, `filtered`, `cluster_bench` finished. `tenants` failed
  (rc 1): Qdrant Edge `optimize()` on the m=0 payload_m=16 shard needed 1.51 GiB, 184 MiB free on
  the 200 GB boot disk (`bench/cache/idx` was 155 GB; Edge shards are cached per segment count,
  `_seg8` and `_seg4`). Its earlier rows (to the Edge `is_tenant` group) are in the log, not in a
  results file. `standalone_pareto` was killed when the run was stopped.
- t=1: not run.
