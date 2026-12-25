# 2026-12-24T1602Z-x86-c4-09e75ed47e

Fleet `v041`, published 0.4.1 wheel and crates, bench code `09e75ed`, c4-standard-8
with `--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores), europe-west4-a. Passes t = 4, 1.

- 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines.
- Slower VM than in the 0.4.0 run: in `batch_competitors` on all cores the other engines take 5% to 33% longer.
- FAISS SQ8 at 1 core takes 75% to 77% longer than in the 0.4.0 run on SIFT 1M and on 100k x 1536. Not explained.
- ExSet against FP32 is too low on this machine: the grader's `gemv` rounded a row's score by its position in the answer, so some
  correct answers failed. The JSON files keep the values as graded. The true ExSet is at least `1 - k * (1 - recall)`. ultrafine on
  arXiv 1M, regraded: 0.996 without a filter and 0.992 at the 1% filter (256 queries), 0.995 (200 queries).
