# 2026-12-15T0049Z-arm64-c4a-bafc2938f5

GCP c4a-standard-8 (Axion, 8 cores, no SMT), europe-west4-a. Thread passes 8T, 4T, 1T.

- No `batch_competitors` step: the bundled commit predates it. Rerun as `ONLY=batch_competitors`.
- durability: LanceDB `200/200 (acked 199)` means all 200 writes survived; the 200th was in
  flight when the process was killed. Not a lost write.
- 100k 1% batched rows ran on one thread (allowed rows < 8192); fixed in 5cf5d8d.
