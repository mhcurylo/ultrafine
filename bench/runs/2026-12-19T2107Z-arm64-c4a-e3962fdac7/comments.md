# 2026-12-19T2107Z-arm64-c4a-e3962fdac7

Post-release fleet for v0.3.2 (published PyPI wheel and crates), arm c4a-standard-8, `run_fleet.sh`
defaults. Partial run: stopped by hand after the first failed step.

- t=8: all 17 steps finished; no tracebacks; every `[cores]` budget line `ok`.
- t=4: `batch`, `batch_store`, `rig_*` finished. `batch_competitors` hit the 3 h step timeout
  (`!! FAILED (124)`). Its log stops after the zvec rows (02:54 UTC); the next block is
  Qdrant exact (FP32, gRPC) on arxiv768_1m. From 02:54 to 04:25 the client sat in `ep_poll`
  (CPU time flat) holding 23 GB RSS while Qdrant (7.5 GB RSS, 58 GB virtual) got about 3 s of
  CPU per 20 s: free 250 MB, page cache 6 GB, no swap, `/proc/pressure/io` full avg300 68.9%.
  Snapshot: `thrash-0400.txt`. The t=8 run of the same step finished in 70 min.
- t=4 `standalone_systems` was killed at start (no rows); t=4 and t=1 rows are otherwise missing.
