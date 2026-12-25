# 2026-12-24T1414Z-x86-c4d-09e75ed47e

Fleet `v041`, published 0.4.1 wheel and crates, bench code `09e75ed`, c4d-standard-8
with `--threads-per-core=1` (AMD EPYC 9B45, 4 cores), europe-west4-a. Passes t = 4, 1.

- 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines.
- Slower VM than in the 0.4.0 run: one unfiltered query on 4 threads takes 18% to 29% longer in FAISS Flat, Qdrant exact and Qdrant Edge exact.
- arXiv 100k on 4 threads (2.21 ms) is barely faster than on 1 (2.26 ms). In the side-by-side run of 0.4.0 and 0.4.1 on another
  c4d VM the same day, 0.4.1 took 1.33 ms on 4 threads (`bench/report-0.4.1.md`).
- One query on 4 threads against 1, `standalone_pareto`: ultrafine 0.89x to 1.17x, FAISS Flat 0.53x to 1.03x, with 3.7 to 4.0 cores busy. In
  the three earlier c4d runs ultrafine gained 1.4x to 1.9x and FAISS Flat 0.6x to 1.3x. The cause was not measured; busy threads without
  a gain point to memory. A batch of 256 is not affected (915 QPS).
- ExSet against FP32 is too low on this machine: the grader's `gemv` rounded a row's score by its position in the answer, so some
  correct answers failed. The JSON files keep the values as graded. The true ExSet is at least `1 - k * (1 - recall)`. ultrafine on
  arXiv 1M, regraded: 0.996 without a filter and 0.992 at the 1% filter (256 queries), 0.995 (200 queries).
