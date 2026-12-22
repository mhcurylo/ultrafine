# 2026-12-21T1544Z-arm64-c4a-a9f5609763

Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`. Passes t = 8, 4, 1, 15:44–02:26 UTC.

- 0 `!! FAILED` steps; 80/80 `[cores] budget … -> ok`.
- Steps per pass match `run_stage4.sh` gating: t=8 17 (30 files), t=4 13 (24),
  t=1 11 (20; no `batch`, `batch_store`, `pdx_head_to_head`).
- Boot disk resized 200 → 300 GB online at 02:23 UTC during t=1 `standalone_pareto`, with 14 GB free.
  The t=1 Edge `_seg1` shards (tenants, then pareto's dbpedia_500k build) are only removed at pass
  end. No step failed or restarted; results unaffected. Later VMs get 300 GB (`9a64203`).
- t=1 `tenants` took 73 min (t=4: 28 min).
