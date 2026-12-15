# 2026-12-15T0300Z-arm64-m5-4b5cba8168

MacBook (Apple M5, 4 P cores used, QoS interactive). Thread passes 4T, 1T.

- 1M unfiltered Q=1: 4T (12.2 ms) is no faster than 1T (11.8 ms), while FAISS Flat gains 1.57x.
  Not seen on arm64-c4a (6.1x at 8T). Thermal throttling over the 4.5 h run or thread overhead;
  not rerun.
- FAISS Flat at Q=256 unfiltered beats ultrafine 2.7-5x (Accelerate sgemm on the matrix unit);
  on x86-c4 ultrafine wins the same cells.
- 100k 1% batched rows ran on one thread (allowed rows < 8192); fixed in 5cf5d8d.
- 1M 1% strided (`g == 0`) is ~19x slower than the same 10k rows contiguous: latency-bound
  gather, not per-call overhead (layout test, scratch script, not archived).
