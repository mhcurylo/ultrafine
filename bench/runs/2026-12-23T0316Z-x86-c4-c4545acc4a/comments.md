# 2026-12-23T0316Z-x86-c4-c4545acc4a

Fleet `v040`, published 0.4.0 wheel and crates, bench code `c4545ac`, c4-standard-8 with
`--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores), europe-west4-a. Passes t = 4, 1, 03:16-04:59 UTC.

- 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines.
- Unfiltered arXiv 1M is slower than in the 0.3.2 run: `VerifiedStore` 17.9 -> 19.9 ms, `VerifiedIndex` 17.9 -> 22.2 ms.
  FAISS Flat did not slow down to match. Not explained; one run per version.
- FAISS SQ8 at 1 core took 108.9 ms against 64.4 ms in the 0.3.2 run.
