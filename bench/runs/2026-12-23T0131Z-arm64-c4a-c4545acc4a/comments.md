# 2026-12-23T0131Z-arm64-c4a-c4545acc4a

Fleet `v040`, published 0.4.0 wheel and crates, bench code `c4545ac`, c4a-standard-8
(Axion, Neoverse V2, 8 cores), europe-west1-b: the europe-west4 disk quota does not allow two 300 GB disks.
Passes t = 8, 4, 1, 01:31-03:02 UTC, while the amd VM ran.

- 0 `!! FAILED` steps; 14/14 `[cores] budget ... -> ok` lines.
- Tenants of 4,096 rows are slower than those of 16,384 in insertion order (1.93 against 1.24 ms): a scan below 8,192 rows runs on one thread.
