# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `none`
- **Run selection:** latest run (`2026-12-21T1544Z-arm64-c4a-a9f5609763`) and runs with its commit `a9f5609763` and version `0.3.2`
- **Runs ingested:** 1

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Neoverse-V2 (8c, aarch64) | aarch64 | Neoverse-V2 | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R1@a9f5609763 | Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`. Passes t = 8, 4, 1, 15:44–02:26 UTC. - 0 `!! FAILED` steps; 80/80 `[cores] budget … -> ok`. - Steps per pass match `run_stage4.sh` gating: t=8 17 (30 files), t=4 13 (24), t=1 11 (20; no `batch`, `batch_store`, `pdx_head_to_head`). - Boot disk resized 200 → 300 GB online at 02:23 UTC during t=1 `standalone_pareto`, with 14 GB free. The t=1 Edge `_seg1` shards (tenants, then pareto's dbpedia_500k build) are only removed at pass end. No step failed or restarted; results unaffected. Later VMs get 300 GB (`9a64203`). - t=1 `tenants` took 73 min (t=4: 28 min). |

## Neoverse-V2 (8c, aarch64) (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.07 | 13.706 | 20.897 | 67 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 76.8 | 0.07 | 16.645 | 17.166 | 61 | 1.00 | 0.9890 | 0.890 | 0.890 | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 16.612 | 19.547 | 60 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.07 | 16.735 | 18.934 | 60 | 0.99 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 33.26 | 0.345 | 0.474 | 2,845 | 0.99 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 384.0 | 33.26 | 0.329 | 0.463 | 2,956 | 1.01 | 0.9450 | 0.510 | 0.510 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 1T | 384.0 | 33.26 | 13.349 | 13.679 | 75 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 16.41 | 1.542 | 2.249 | 639 | 1.00 | 0.9940 | 0.950 | 0.950 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 16.41 | 0.376 | 0.623 | 2,635 | 1.00 | 0.8920 | 0.520 | 0.520 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 16.41 | 0.940 | 1.333 | 1,053 | 1.01 | 0.9840 | 0.900 | 0.900 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 185.4 | 5.35 | 0.683 | 0.971 | 1,449 | 1.00 | 0.8870 | 0.200 | 0.200 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 185.4 | 5.35 | 0.157 | 0.238 | 6,238 | 0.99 | 0.8170 | 0.130 | 0.130 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 185.4 | 5.35 | 0.417 | 0.589 | 2,390 | 1.01 | 0.8850 | 0.180 | 0.180 | No (ANN) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.81 | 3.575 | 3.716 | 279 | 1.00 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 87.6 | 1.24 | 3.593 | 3.749 | 277 | 1.00 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 314.5 | 4.94 | 14.122 | 16.182 | 70 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 422.4 | 11.20 | 0.324 | 0.448 | 3,033 | 0.98 | 0.9770 | 0.800 | 0.800 | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 11.20 | 0.358 | 0.489 | 2,752 | 1.01 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 341.7 | 14.05 | 0.600 | 0.881 | 1,620 | 0.99 | 0.9950 | 0.960 | 0.960 | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 341.7 | 14.05 | 0.359 | 0.510 | 2,728 | 0.98 | 0.9870 | 0.900 | 0.900 | No (ANN) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 1.933 | 2.238 | 513 | 1.01 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 1.836 | 2.162 | 540 | 1.01 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 14.680 | 15.112 | 68 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| pgvector HNSW (m=32, efS=128) | srv | 822.0 | 28.09 | 4.169 | 6.303 | 237 | 1.01 | 0.9990 | 0.990 | 0.990 | No (ANN) |
| pgvector HNSW (m=32, efS=64) | srv | 822.0 | 28.09 | 2.437 | 3.543 | 403 | 1.01 | 0.9930 | 0.940 | 0.940 | No (ANN) |
| pgvector exact (seq scan) | srv | 307.2 | 1.71 | 57.380 | 60.947 | 17 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.77 | 136.354 | 139.666 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.85 | 157.486 | 160.806 | 6 | 1.00 | 0.9820 | 0.825 | 0.820 | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.85 | 157.373 | 161.392 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.85 | 157.372 | 160.543 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 448.16 | 0.467 | 0.675 | 2,132 | 1.03 | 0.9915 | 0.945 | 0.935 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 448.16 | 0.450 | 0.657 | 2,198 | 1.00 | 0.9435 | 0.525 | 0.515 | No (ANN+INT8) |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 263.65 | 2.191 | 3.518 | 444 | 1.00 | 0.9890 | 0.925 | 0.915 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 263.65 | 0.518 | 0.917 | 1,865 | 1.02 | 0.8695 | 0.445 | 0.435 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 263.65 | 1.301 | 2.027 | 762 | 1.00 | 0.9735 | 0.840 | 0.830 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 115.74 | 1.156 | 1.858 | 851 | 1.00 | 0.8790 | 0.195 | 0.195 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 115.74 | 0.264 | 0.448 | 3,695 | 1.00 | 0.8025 | 0.140 | 0.140 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 115.74 | 0.680 | 1.052 | 1,471 | 1.00 | 0.8735 | 0.200 | 0.195 | No (ANN) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 8.38 | 34.961 | 38.065 | 29 | 1.00 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 3125.1 | 47.29 | 137.527 | 141.089 | 7 | 1.00 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 4188.6 | 169.40 | 0.446 | 0.674 | 2,219 | 1.01 | 0.9680 | 0.730 | 0.730 | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4188.6 | 169.40 | 0.482 | 0.712 | 2,060 | 0.99 | 0.9870 | 0.915 | 0.910 | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 3406.3 | 184.59 | 0.854 | 1.353 | 1,157 | 1.02 | 0.9895 | 0.930 | 0.925 | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 3406.3 | 184.59 | 0.491 | 0.754 | 2,035 | 1.00 | 0.9735 | 0.835 | 0.830 | No (ANN) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 2.204 | 2.832 | 451 | 0.99 | 0.9940 | 0.955 | 0.950 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 2.139 | 2.742 | 463 | 0.99 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.15 | 28.300 | 31.403 | 35 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 153.6 | 0.17 | 32.086 | 35.521 | 31 | 1.00 | 0.9940 | 0.940 | 0.940 | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.150 | 35.117 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.17 | 32.204 | 35.186 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 104.93 | 1.051 | 1.486 | 965 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 768.0 | 104.93 | 1.018 | 1.367 | 992 | 0.99 | 0.9800 | 0.820 | 0.820 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 1T | 768.0 | 104.93 | 26.077 | 29.107 | 38 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 39.61 | 3.230 | 4.354 | 318 | 0.99 | 0.9940 | 0.960 | 0.960 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 39.61 | 0.669 | 0.918 | 1,487 | 1.01 | 0.9310 | 0.590 | 0.590 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 39.61 | 1.818 | 2.446 | 567 | 1.00 | 0.9900 | 0.920 | 0.920 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 10.73 | 1.179 | 1.587 | 861 | 1.01 | 0.9280 | 0.410 | 0.410 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 10.73 | 0.267 | 0.437 | 3,732 | 0.99 | 0.8830 | 0.270 | 0.270 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 10.73 | 0.699 | 0.944 | 1,469 | 1.00 | 0.9250 | 0.390 | 0.390 | No (ANN) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 1.66 | 7.853 | 8.187 | 127 | 1.00 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.0 | 2.43 | 7.482 | 7.931 | 133 | 1.00 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 620.3 | 8.89 | 27.090 | 30.250 | 37 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 805.3 | 22.23 | 0.607 | 0.829 | 1,676 | 1.01 | 0.9930 | 0.940 | 0.940 | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.23 | 0.624 | 0.835 | 1,627 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 650.0 | 27.40 | 1.203 | 1.627 | 841 | 0.98 | 0.9970 | 0.980 | 0.980 | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 650.0 | 27.40 | 0.700 | 0.951 | 1,460 | 1.00 | 0.9860 | 0.880 | 0.880 | No (ANN) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 3.760 | 4.587 | 272 | 1.00 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 3.683 | 4.589 | 276 | 1.01 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 27.511 | 30.651 | 36 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.74 | 140.176 | 147.443 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 768.0 | 0.86 | 157.990 | 161.585 | 6 | 1.00 | 0.9960 | 0.960 | 0.965 | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.86 | 157.986 | 161.649 | 6 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.86 | 157.862 | 161.863 | 6 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 795.78 | 1.082 | 1.480 | 954 | 0.99 | 0.9840 | 0.915 | 0.910 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 3840.0 | 795.78 | 1.053 | 1.498 | 973 | 1.01 | 0.9720 | 0.800 | 0.795 | No (ANN+INT8) |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 239.31 | 3.483 | 4.895 | 296 | 1.00 | 0.9875 | 0.920 | 0.915 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 239.31 | 0.778 | 1.338 | 1,267 | 0.99 | 0.8975 | 0.580 | 0.575 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 239.31 | 2.026 | 3.079 | 503 | 1.01 | 0.9725 | 0.845 | 0.840 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 81.60 | 1.547 | 2.139 | 657 | 1.01 | 0.9290 | 0.425 | 0.430 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 81.60 | 0.355 | 0.550 | 2,798 | 0.99 | 0.8540 | 0.285 | 0.290 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 81.60 | 0.903 | 1.244 | 1,119 | 1.00 | 0.9155 | 0.410 | 0.415 | No (ANN) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 872.0 | 8.28 | 36.974 | 40.128 | 27 | 1.00 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 3102.0 | 42.62 | 135.546 | 140.323 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 4020.7 | 131.99 | 0.717 | 1.009 | 1,422 | 0.99 | 0.9815 | 0.870 | 0.875 | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4020.7 | 131.99 | 0.768 | 1.061 | 1,326 | 0.99 | 0.9855 | 0.910 | 0.905 | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 3239.9 | 149.90 | 1.408 | 1.941 | 732 | 0.99 | 0.9860 | 0.905 | 0.900 | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 3239.9 | 149.90 | 0.817 | 1.211 | 1,240 | 1.00 | 0.9780 | 0.860 | 0.855 | No (ANN) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 5.488 | 6.980 | 187 | 1.00 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 5.373 | 6.747 | 187 | 1.00 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.254 | 0.279 | 3,921 | 1.02 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.427 | 0.464 | 2,323 | 1.01 | 0.9927 | 0.927 | 0.930 | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.451 | 0.490 | 2,200 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.459 | 0.496 | 2,172 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Qdrant Edge exact (FP32) | 1T | 10.0 | 0.10 | 0.241 | 0.265 | 4,132 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.19 | 0.373 | 0.485 | 2,669 | 0.99 | 0.9977 | 0.977 | 0.967 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.19 | 0.097 | 0.157 | 10,115 | 1.00 | 0.9470 | 0.683 | 0.683 | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.19 | 0.234 | 0.315 | 4,265 | 0.98 | 0.9930 | 0.937 | 0.927 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.06 | 0.131 | 0.173 | 7,611 | 1.02 | 0.9283 | 0.420 | 0.417 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.06 | 0.034 | 0.054 | 28,440 | 1.02 | 0.8913 | 0.310 | 0.310 | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.06 | 0.080 | 0.114 | 12,298 | 1.02 | 0.9247 | 0.403 | 0.400 | No (ANN) |
| USearch exact f32 | 1T | 8.0 | 0.00 | 1.419 | 1.486 | 701 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.086 | 0.117 | 11,413 | 1.00 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.04 | 0.093 | 0.124 | 10,536 | 0.99 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 8.5 | 0.17 | 0.300 | 0.333 | 3,330 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 15.6 | 0.29 | 0.101 | 0.138 | 9,793 | 1.01 | 0.9807 | 0.813 | 0.813 | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 15.6 | 0.29 | 0.116 | 0.155 | 8,512 | 1.01 | 0.9987 | 0.987 | 0.977 | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 11.9 | 0.30 | 0.157 | 0.208 | 6,343 | 1.01 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 11.9 | 0.30 | 0.098 | 0.138 | 10,061 | 1.00 | 0.9950 | 0.953 | 0.943 | No (ANN) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.894 | 1.021 | 1,109 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| pgvector HNSW (m=32, efS=128) | srv | 19.7 | 1.57 | 1.302 | 1.711 | 759 | 1.00 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| pgvector HNSW (m=32, efS=64) | srv | 19.7 | 1.57 | 0.880 | 1.194 | 1,126 | 1.00 | 0.9980 | 0.980 | 0.970 | No (ANN) |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.283 | 1.346 | 774 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 22.801 | 25.927 | 44 | 1.00 | 1.0000 | 1.000 | — | Exact FP32 |
| FAISS SQ8 (raw INT8) | 1T | 128.0 | 0.11 | 21.050 | 24.148 | 47 | 1.00 | 0.9852 | 0.858 | — | No |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.11 | 21.096 | 24.236 | 47 | 1.00 | 0.9994 | 1.000 | — | No (heuristic) |
| FAISS SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.11 | 21.100 | 24.272 | 47 | 1.00 | 0.9994 | 1.000 | — | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 183.09 | 0.226 | 0.284 | 4,476 | 0.98 | 0.9928 | 0.938 | — | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 1T | 640.0 | 183.09 | 0.218 | 0.273 | 4,667 | 1.01 | 0.9704 | 0.724 | — | No (ANN+INT8) |
| USearch HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 97.23 | 1.132 | 1.481 | 911 | 1.00 | 0.9892 | 0.912 | — | No (ANN) |
| USearch HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 97.23 | 0.249 | 0.393 | 3,976 | 1.00 | 0.8116 | 0.288 | — | No (ANN) |
| USearch HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 97.23 | 0.651 | 0.877 | 1,566 | 0.99 | 0.9696 | 0.772 | — | No (ANN) |
| USearch HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 28.84 | 0.438 | 0.567 | 2,343 | 1.01 | 0.9076 | 0.298 | — | No (ANN) |
| USearch HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 28.84 | 0.089 | 0.137 | 11,127 | 1.00 | 0.7756 | 0.112 | — | No (ANN) |
| USearch HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 28.84 | 0.248 | 0.332 | 4,135 | 1.00 | 0.8964 | 0.264 | — | No (ANN) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 156.0 | 3.27 | 8.032 | 8.391 | 124 | 1.00 | 0.9998 | 0.998 | — | YES (Lean 0-ax) |
| zvec Flat (FP32) | 1T | 563.2 | 19.34 | 38.804 | 41.236 | 26 | 1.00 | 0.9996 | 1.000 | — | Exact FP32 |
| zvec HNSW+INT8 (ef=128) | 1T | 988.4 | 52.46 | 0.255 | 0.327 | 4,008 | 1.01 | 0.9830 | 0.842 | — | No (ANN+INT8) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 52.46 | 0.279 | 0.354 | 3,655 | 1.01 | 0.9920 | 0.934 | — | No (heuristic) |
| zvec HNSW-f32 (m=32, ef=128) | 1T | 847.8 | 61.66 | 0.341 | 0.436 | 3,007 | 1.01 | 0.9922 | 0.934 | — | No (ANN) |
| zvec HNSW-f32 (m=32, ef=64) | 1T | 847.8 | 61.66 | 0.203 | 0.264 | 5,022 | 1.01 | 0.9674 | 0.782 | — | No (ANN) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 1.505 | 1.666 | 669 | 1.00 | 0.9988 | 0.996 | — | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 1.484 | 1.640 | 676 | 1.01 | 0.9692 | 0.708 | — | No (ANN+INT8) |
| pgvector HNSW (m=32, efS=128) | srv | 1621.5 | 169.33 | 4.635 | 6.167 | 222 | 1.00 | 0.9962 | 0.974 | — | No (ANN) |
| pgvector HNSW (m=32, efS=64) | srv | 1621.5 | 169.33 | 2.738 | 3.502 | 375 | 1.00 | 0.9864 | 0.904 | — | No (ANN) |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.325 | 0.353 | 0.327 | 3,062 | 1.00 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.608 | 0.864 | 0.618 | 1,619 | 0.99 | 0.080 |
| PDX IVF F32 all probes | 1 | none | 0.341 | 0.521 | 0.354 | 2,822 | 0.98 | 0.990 |
| PDX IVF SQ8 all probes | 1 | none | 0.260 | 0.356 | 0.267 | 3,746 | 0.99 | 0.850 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.096 | 0.119 | 0.099 | 10,060 | 1.00 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.146 | 0.220 | 0.159 | 6,272 | 1.00 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.807 | 0.908 | 0.814 | 1,228 | 1.01 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.984 | 1.089 | 0.990 | 1,010 | 1.00 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.267 | 0.316 | 0.269 | 3,714 | 1.00 | 0.990 |
| zvec Flat (FP32) | 1 | none | 0.327 | 0.366 | 0.329 | 3,039 | 1.01 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 0.239 | 0.273 | 0.240 | 4,162 | 0.98 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.267 | 0.287 | 0.268 | 3,728 | 1.01 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.612 | 0.865 | 0.619 | 1,615 | 1.00 | 0.110 |
| PDX IVF F32 all probes | 1 | none | 0.330 | 0.488 | 0.341 | 2,929 | 0.99 | 1.000 |
| PDX IVF SQ8 all probes | 1 | none | 0.256 | 0.344 | 0.262 | 3,814 | 0.99 | 0.920 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.077 | 0.094 | 0.079 | 12,586 | 0.99 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.104 | 0.121 | 0.107 | 9,342 | 1.02 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.758 | 0.853 | 0.765 | 1,308 | 0.99 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.782 | 0.875 | 0.789 | 1,267 | 1.00 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.069 | 0.092 | 0.070 | 14,241 | 1.00 | 1.000 |
| zvec Flat (FP32) | 1 | none | 0.253 | 0.281 | 0.252 | 3,963 | 1.00 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 0.210 | 0.240 | 0.212 | 4,728 | 1.00 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 13.757 | 15.978 | 13.800 | 72 | 1.00 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.604 | 0.860 | 0.615 | 1,627 | 1.00 | 0.980 |
| PDX IVF F32 all probes | 1 | none | 2.047 | 5.481 | 2.214 | 452 | 1.00 | 0.970 |
| PDX IVF SQ8 all probes | 1 | none | 0.754 | 1.760 | 0.805 | 1,243 | 1.00 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.756 | 0.875 | 0.748 | 1,337 | 1.00 | 0.990 |
| Qdrant Edge exact (FP32) | 1 | none | 13.476 | 15.715 | 13.517 | 74 | 1.00 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 2.372 | 2.836 | 2.384 | 420 | 1.00 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 14.744 | 17.066 | 14.784 | 68 | 1.00 | 1.000 |
| USearch HNSW f32 efS128 | 1 | none | 1.548 | 2.268 | 1.567 | 638 | 1.00 | 0.950 |
| ultrafine VerifiedStore (mmap) | 1 | none | 3.784 | 3.975 | 3.793 | 264 | 1.00 | 1.000 |
| zvec Flat (FP32) | 1 | none | 14.254 | 18.731 | 15.402 | 65 | 1.00 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 0.374 | 0.510 | 0.380 | 2,633 | 0.99 | 0.950 |

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.750 | 4.311 | 3.822 | 262 | 1.00 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.807 | 1.266 | 0.816 | 1,225 | 1.01 | 0.046 |
| PDX IVF F32 all probes | 1 | none | 2.990 | 4.691 | 3.081 | 325 | 1.00 | 0.966 |
| PDX IVF SQ8 all probes | 1 | none | 2.415 | 3.466 | 2.474 | 404 | 1.00 | 0.824 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.752 | 0.938 | 0.755 | 1,325 | 1.00 | 0.990 |
| Qdrant Edge exact (FP32) | 1 | none | 2.121 | 2.863 | 2.157 | 464 | 1.00 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 2.044 | 2.274 | 2.049 | 488 | 1.00 | 0.999 |
| Qdrant exact (FP32, gRPC) | 1 | none | 4.580 | 5.327 | 4.614 | 217 | 1.00 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 3.414 | 3.616 | 3.429 | 292 | 1.00 | 0.995 |
| zvec Flat (FP32) | 1 | none | 3.235 | 3.485 | 3.254 | 307 | 1.00 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 1.180 | 1.255 | 1.186 | 843 | 1.01 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 2.662 | 2.858 | 2.689 | 372 | 0.99 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.804 | 1.286 | 0.817 | 1,223 | 0.99 | 0.039 |
| PDX IVF F32 all probes | 1 | none | 2.904 | 4.478 | 2.981 | 335 | 1.00 | 0.965 |
| PDX IVF SQ8 all probes | 1 | none | 2.325 | 3.393 | 2.387 | 419 | 1.00 | 0.812 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.716 | 0.837 | 0.715 | 1,399 | 1.02 | 0.993 |
| Qdrant Edge exact (FP32) | 1 | none | 1.149 | 1.240 | 1.157 | 864 | 1.00 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.785 | 1.948 | 1.787 | 560 | 0.99 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 2.175 | 2.469 | 2.187 | 457 | 1.00 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.343 | 0.393 | 0.345 | 2,895 | 0.99 | 0.997 |
| zvec Flat (FP32) | 1 | none | 1.936 | 2.040 | 1.945 | 514 | 1.00 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 1.156 | 1.205 | 1.162 | 860 | 0.99 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 137.902 | 142.895 | 138.821 | 7 | 1.00 | 1.000 |
| FAISS HNSW efS128 | 1 | none | 0.816 | 1.361 | 0.836 | 1,196 | 1.00 | 0.927 |
| PDX IVF F32 all probes | 1 | none | 15.248 | 32.799 | 16.001 | 62 | 1.00 | 0.962 |
| PDX IVF SQ8 all probes | 1 | none | 6.592 | 11.780 | 6.810 | 147 | 1.00 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 1.202 | 1.340 | 1.184 | 845 | 1.01 | 0.964 |
| Qdrant Edge exact (FP32) | 1 | none | 134.641 | 137.328 | 134.937 | 7 | 1.00 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 4.509 | 5.045 | 4.455 | 224 | 1.00 | 0.991 |
| Qdrant exact (FP32, gRPC) | 1 | none | 138.652 | 141.972 | 138.690 | 7 | 1.00 | 1.000 |
| USearch HNSW f32 efS128 | 1 | none | 2.206 | 3.442 | 2.243 | 446 | 0.99 | 0.937 |
| ultrafine VerifiedStore (mmap) | 1 | none | 36.201 | 38.821 | 36.353 | 28 | 1.00 | 0.993 |
| zvec Flat (FP32) | 1 | none | 169.210 | 182.498 | 163.052 | 6 | 1.00 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 | none | 0.502 | 0.731 | 0.509 | 1,965 | 1.00 | 0.943 |

#### Filtered Search (Selectivity Sweep)

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.608 | 1,644 | 1.02 | 0.743 | 0.100 | — | 0.0 |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.359 | 2,783 | 1.01 | 0.555 | 0.010 | — | 0.0 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.379 | 2,636 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB Flat (prefilter=True) | auto | 12.672 | 79 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.488 | 223 | 1.00 | 0.004 | 0.000 | — | 0.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.121 | 243 | 1.01 | 0.950 | 0.690 | — | 0.0 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.823 | 1,215 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.994 | 1,006 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | ultrafine_vec.search_filtered (ord) | 1T | 0.265 | 3,767 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 1% | zvec Flat + filter | 1T | 0.358 | 2,796 | 0.99 | 1.000 | 1.000 | — | 987.0 |
| 1% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.260 | 3,845 | 0.98 | 1.000 | 1.000 | — | 30.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.621 | 1,610 | 0.99 | 0.933 | 0.600 | — | 0.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.365 | 2,737 | 0.99 | 0.844 | 0.280 | — | 0.0 |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 1.176 | 850 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB Flat (prefilter=True) | auto | 53.946 | 19 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.610 | 217 | 1.00 | 0.048 | 0.000 | — | 0.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.515 | 221 | 0.99 | 0.940 | 0.590 | — | 0.0 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.235 | 810 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.387 | 419 | 1.02 | 1.000 | 1.000 | — | 5110.0 |
| 5% | ultrafine_vec.search_filtered (ord) | 1T | 1.241 | 806 | 1.00 | 1.000 | 1.000 | — | 41.7 |
| 5% | zvec Flat + filter | 1T | 1.442 | 693 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.757 | 1,321 | 1.00 | 1.000 | 1.000 | — | 30.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.624 | 1,604 | 0.99 | 0.971 | 0.770 | — | 0.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.370 | 2,700 | 1.00 | 0.915 | 0.500 | — | 0.0 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 2.498 | 400 | 0.98 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB Flat (prefilter=True) | auto | 97.249 | 10 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.683 | 214 | 1.00 | 0.096 | 0.000 | — | 0.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.673 | 214 | 1.00 | 0.923 | 0.520 | — | 0.0 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.638 | 610 | 1.02 | 0.998 | 0.980 | — | 30.0 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 4.155 | 241 | 0.98 | 1.000 | 1.000 | — | 10127.0 |
| 10% | ultrafine_vec.search_filtered (ord) | 1T | 2.261 | 442 | 1.01 | 1.000 | 1.000 | — | 40.3 |
| 10% | zvec Flat + filter | 1T | 3.230 | 310 | 1.01 | 1.000 | 1.000 | — | 10127.0 |
| 10% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 2.176 | 459 | 1.00 | 0.998 | 0.980 | — | 30.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.643 | 1,554 | 0.98 | 0.992 | 0.940 | — | 0.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.387 | 2,584 | 1.00 | 0.970 | 0.790 | — | 0.0 |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 6.984 | 143 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB Flat (prefilter=True) | auto | 176.458 | 6 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.814 | 208 | 0.99 | 0.262 | 0.000 | — | 0.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.082 | 197 | 1.00 | 0.900 | 0.400 | — | 0.0 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.863 | 537 | 1.02 | 0.997 | 0.970 | — | 30.0 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 9.036 | 111 | 0.98 | 1.000 | 1.000 | — | 25109.0 |
| 25% | ultrafine_vec.search_filtered (ord) | 1T | 3.638 | 275 | 0.99 | 0.997 | 0.970 | — | 38.5 |
| 25% | zvec Flat + filter | 1T | 5.591 | 179 | 0.99 | 1.000 | 1.000 | — | 25109.0 |
| 25% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 1.190 | 840 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 1T | 0.658 | 1,520 | 1.01 | 0.994 | 0.940 | — | 0.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 1T | 0.392 | 2,549 | 1.00 | 0.985 | 0.890 | — | 0.0 |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 12.691 | 79 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB Flat (prefilter=True) | auto | 191.201 | 5 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.885 | 205 | 1.01 | 0.508 | 0.000 | — | 0.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 6.150 | 163 | 1.00 | 0.883 | 0.360 | — | 0.0 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 2.110 | 474 | 1.01 | 0.999 | 0.990 | — | 30.0 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 16.859 | 59 | 0.99 | 1.000 | 1.000 | — | 50059.0 |
| 50% | ultrafine_vec.search_filtered (ord) | 1T | 3.639 | 275 | 1.00 | 1.000 | 1.000 | — | 39.3 |
| 50% | zvec Flat + filter | 1T | 10.635 | 94 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.826 | 1,210 | 0.98 | 0.997 | 0.970 | — | 30.0 |

#### Filter Selectivity Cliff (Systems)

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 1T | 306.179 | 312.268 | 3 | 1.00 | 1.000 | 1.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.673 | 0.996 | 1,449 | 1.00 | 0.227 | 0.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.394 | 0.567 | 2,482 | 1.00 | 0.123 | 0.000 |
| 0.1% | FAISS IndexFlatIP + IDSelector | 1T | 0.019 | 0.027 | 50,792 | 0.98 | 1.000 | 1.000 |
| 0.1% | LanceDB Flat (SQL prefilter) | auto | 5.256 | 5.554 | 189 | 1.01 | 1.000 | 1.000 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.382 | 5.721 | 185 | 1.01 | 0.934 | 0.640 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.777 | 0.938 | 1,246 | 1.00 | 1.000 | 1.000 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | srv | 0.772 | 0.882 | 1,274 | 1.02 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.049 | 0.066 | 19,796 | 0.98 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.047 | 0.065 | 20,517 | 1.00 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.256 | 0.285 | 3,904 | 1.01 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.261 | 0.285 | 3,833 | 1.03 | 1.000 | 1.000 |
| 0.1% | sqlite-vec (vec0 metadata, exact) | 1T | 129.002 | 132.245 | 8 | 1.00 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.069 | 0.100 | 13,973 | 0.99 | 1.000 | 1.000 |
| 1% | Chroma 1.5 HNSW (where) | 1T | 320.044 | 342.777 | 3 | 1.00 | 1.000 | 1.000 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.677 | 0.999 | 1,446 | 1.02 | 0.749 | 0.090 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.403 | 0.573 | 2,447 | 1.00 | 0.561 | 0.010 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.123 | 0.139 | 7,995 | 1.02 | 1.000 | 1.000 |
| 1% | LanceDB Flat (SQL prefilter) | auto | 5.962 | 6.223 | 166 | 0.99 | 1.000 | 1.000 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.555 | 5.977 | 179 | 1.01 | 0.974 | 0.830 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.933 | 1.137 | 1,057 | 0.96 | 1.000 | 1.000 |
| 1% | Qdrant 1.20 exact=True (FP32) | srv | 0.969 | 1.136 | 1,017 | 1.04 | 1.000 | 1.000 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.142 | 0.170 | 6,851 | 1.00 | 1.000 | 1.000 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.196 | 0.227 | 4,977 | 0.99 | 1.000 | 1.000 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.786 | 0.842 | 1,263 | 1.02 | 1.000 | 1.000 |
| 1% | pgvector exact (FP32) | srv | 0.860 | 0.981 | 1,152 | 0.98 | 1.000 | 1.000 |
| 1% | sqlite-vec (vec0 metadata, exact) | 1T | 150.315 | 155.808 | 7 | 1.00 | 1.000 | 1.000 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.162 | 0.197 | 6,114 | 0.99 | 0.998 | 0.980 |
| 5% | Chroma 1.5 HNSW (where) | 1T | 328.817 | 338.534 | 3 | 1.00 | 1.000 | 1.000 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.686 | 0.994 | 1,431 | 1.00 | 0.941 | 0.640 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.402 | 0.601 | 2,439 | 1.02 | 0.854 | 0.320 |
| 5% | FAISS IndexFlatIP + IDSelector | 1T | 0.622 | 0.857 | 1,579 | 1.00 | 1.000 | 1.000 |
| 5% | LanceDB Flat (SQL prefilter) | auto | 9.106 | 9.461 | 110 | 1.00 | 1.000 | 1.000 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.984 | 6.328 | 166 | 1.01 | 0.991 | 0.940 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.445 | 1.881 | 683 | 1.02 | 1.000 | 1.000 |
| 5% | Qdrant 1.20 exact=True (FP32) | srv | 2.289 | 2.846 | 433 | 1.02 | 1.000 | 1.000 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.584 | 0.696 | 1,715 | 1.02 | 0.999 | 0.990 |
| 5% | Qdrant Edge exact (FP32) | 1T | 0.931 | 1.077 | 1,070 | 1.03 | 1.000 | 1.000 |
| 5% | pgvector HNSW (efS=128, iterative) | srv | 6.950 | 12.661 | 137 | 1.01 | 0.991 | 0.930 |
| 5% | pgvector exact (FP32) | srv | 3.813 | 4.504 | 259 | 0.99 | 1.000 | 1.000 |
| 5% | sqlite-vec (vec0 metadata, exact) | 1T | 156.030 | 159.482 | 6 | 1.00 | 1.000 | 1.000 |
| 5% | ultrafine VerifiedStore (1T) | 1T | 0.431 | 0.498 | 2,295 | 0.99 | 1.000 | 1.000 |
| 10% | Chroma 1.5 HNSW (where) | 1T | 345.559 | 352.808 | 3 | 1.00 | 1.000 | 1.000 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.692 | 0.994 | 1,412 | 1.00 | 0.981 | 0.840 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.405 | 0.612 | 2,421 | 1.01 | 0.925 | 0.530 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.416 | 1.781 | 696 | 0.99 | 1.000 | 1.000 |
| 10% | LanceDB Flat (SQL prefilter) | auto | 12.763 | 13.619 | 78 | 1.00 | 1.000 | 1.000 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 15.597 | 21.335 | 63 | 1.00 | 0.989 | 0.930 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 2.249 | 2.848 | 441 | 0.99 | 1.000 | 1.000 |
| 10% | Qdrant 1.20 exact=True (FP32) | srv | 4.258 | 5.102 | 233 | 1.00 | 1.000 | 1.000 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.682 | 0.842 | 1,455 | 0.99 | 1.000 | 1.000 |
| 10% | Qdrant Edge exact (FP32) | 1T | 2.565 | 3.016 | 392 | 0.99 | 1.000 | 1.000 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 4.365 | 9.111 | 212 | 1.00 | 0.992 | 0.940 |
| 10% | pgvector exact (FP32) | srv | 8.265 | 9.151 | 120 | 1.02 | 1.000 | 1.000 |
| 10% | sqlite-vec (vec0 metadata, exact) | 1T | 158.365 | 161.916 | 6 | 1.00 | 1.000 | 1.000 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.521 | 0.625 | 1,908 | 1.01 | 0.999 | 0.990 |
| 25% | Chroma 1.5 HNSW (where) | 1T | 366.077 | 381.605 | 3 | 1.00 | 0.999 | 0.990 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.721 | 1.044 | 1,367 | 0.99 | 0.984 | 0.840 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.435 | 0.634 | 2,267 | 1.00 | 0.954 | 0.680 |
| 25% | FAISS IndexFlatIP + IDSelector | 1T | 3.770 | 4.811 | 262 | 1.01 | 1.000 | 1.000 |
| 25% | LanceDB Flat (SQL prefilter) | auto | 20.301 | 23.527 | 49 | 0.99 | 1.000 | 1.000 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 19.504 | 22.933 | 51 | 1.00 | 0.994 | 0.960 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 2.691 | 3.311 | 371 | 1.00 | 0.977 | 0.820 |
| 25% | Qdrant 1.20 exact=True (FP32) | srv | 14.889 | 17.991 | 67 | 0.99 | 1.000 | 1.000 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.940 | 1.206 | 1,053 | 1.03 | 0.998 | 0.980 |
| 25% | Qdrant Edge exact (FP32) | 1T | 7.576 | 9.947 | 132 | 1.00 | 1.000 | 1.000 |
| 25% | pgvector HNSW (efS=128, iterative) | srv | 3.997 | 6.275 | 246 | 1.01 | 0.999 | 0.990 |
| 25% | pgvector exact (FP32) | srv | 20.668 | 23.378 | 48 | 1.00 | 1.000 | 1.000 |
| 25% | sqlite-vec (vec0 metadata, exact) | 1T | 165.958 | 169.625 | 6 | 1.00 | 1.000 | 1.000 |
| 25% | ultrafine VerifiedStore (1T) | 1T | 1.165 | 1.623 | 842 | 0.99 | 0.998 | 0.980 |
| 50% | Chroma 1.5 HNSW (where) | 1T | 454.510 | 466.562 | 2 | 1.00 | 0.998 | 0.980 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.760 | 1.239 | 1,271 | 0.99 | 0.992 | 0.920 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.457 | 0.709 | 2,157 | 0.99 | 0.981 | 0.870 |
| 50% | FAISS IndexFlatIP + IDSelector | 1T | 7.615 | 10.151 | 130 | 1.00 | 1.000 | 1.000 |
| 50% | LanceDB Flat (SQL prefilter) | auto | 32.319 | 35.355 | 31 | 1.00 | 1.000 | 1.000 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 17.072 | 18.333 | 59 | 1.00 | 0.995 | 0.950 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 3.592 | 4.780 | 273 | 1.01 | 0.994 | 0.940 |
| 50% | Qdrant 1.20 exact=True (FP32) | srv | 21.680 | 25.141 | 46 | 1.00 | 1.000 | 1.000 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 1T | 1.263 | 1.922 | 780 | 1.02 | 1.000 | 1.000 |
| 50% | Qdrant Edge exact (FP32) | 1T | 14.891 | 18.186 | 67 | 0.99 | 1.000 | 1.000 |
| 50% | pgvector HNSW (efS=128, iterative) | srv | 5.375 | 8.888 | 183 | 1.00 | 0.998 | 0.980 |
| 50% | pgvector exact (FP32) | srv | 39.050 | 42.903 | 26 | 1.00 | 1.000 | 1.000 |
| 50% | sqlite-vec (vec0 metadata, exact) | 1T | 178.190 | 181.772 | 6 | 1.00 | 1.000 | 1.000 |
| 50% | ultrafine VerifiedStore (1T) | 1T | 2.516 | 2.908 | 393 | 0.98 | 0.998 | 0.980 |
| 100% | Chroma 1.5 HNSW (where) | 1T | 2.603 | 3.588 | 379 | 1.02 | 0.997 | 0.970 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 1T | 0.645 | 0.993 | 1,521 | 0.98 | 0.998 | 0.980 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 1T | 0.393 | 0.558 | 2,507 | 1.00 | 0.988 | 0.920 |
| 100% | FAISS IndexFlatIP + IDSelector | 1T | 14.767 | 16.453 | 67 | 1.00 | 1.000 | 1.000 |
| 100% | LanceDB Flat (SQL prefilter) | auto | 164.249 | 176.410 | 6 | 1.00 | 1.000 | 1.000 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 9.645 | 10.937 | 103 | 1.00 | 0.998 | 0.980 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 2.540 | 3.069 | 393 | 0.99 | 1.000 | 1.000 |
| 100% | Qdrant 1.20 exact=True (FP32) | srv | 15.325 | 18.066 | 65 | 0.99 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.766 | 0.886 | 1,311 | 1.00 | 0.999 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 13.559 | 16.637 | 73 | 1.00 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 3.880 | 6.122 | 250 | 1.01 | 0.999 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 55.827 | 59.241 | 18 | 1.00 | 1.000 | 1.000 |
| 100% | sqlite-vec (vec0 metadata, exact) | 1T | 118.249 | 121.527 | 8 | 1.00 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 4.184 | 4.893 | 235 | 1.03 | 1.000 | 1.000 |

#### Fresh-Process Open & RSS (median of runs; warm page cache unless Cache says purged)

| Corpus | Engine | Load ms | Load range | First Q ms | RSS Load MB | RSS Query MB | Anon MB | File MB | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | chromadb | 406.75 | 401.6–436.6 (n=3) | 321.91 | 59.6 | 676.9 | 708.3 | 28.2 | warm page cache |
| 100k_1536d | faiss_mmap | 20.21 | 20.0–20.8 (n=3) | 55.44 | 12.8 | 614.6 | 6.6 | 620.8 | warm page cache |
| 100k_1536d | faiss_ram | 235.56 | 231.9–236.6 (n=3) | 28.31 | 627.1 | 0.3 | 621.0 | 6.4 | warm page cache |
| 100k_1536d | lancedb | 602.94 | 599.1–617.2 (n=3) | 1576.13 | 116.4 | 643.6 | 668.3 | 91.7 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 19.82 | 19.6–20.1 (n=3) | 7.71 | 176.1 | 307.5 | 174.8 | 308.8 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 38.98 | 38.8–39.6 (n=3) | 7.34 | 189.8 | 291.8 | 187.7 | 293.9 | warm page cache |
| 100k_1536d | zvec_mmap | 27.07 | 26.9–27.9 (n=3) | 50.10 | 46.1 | 620.6 | 21.4 | 645.3 | warm page cache |
| 100k_1536d | zvec_ram | 27.77 | 27.5–27.9 (n=3) | 50.23 | 46.1 | 620.6 | 21.4 | 645.3 | warm page cache |
| 100k_384d | chromadb | 403.66 | 402.0–408.2 (n=3) | 128.46 | 59.6 | 216.1 | 247.5 | 28.2 | warm page cache |
| 100k_384d | faiss_mmap | 20.16 | 20.0–22.1 (n=3) | 14.35 | 12.8 | 153.8 | 6.6 | 160.0 | warm page cache |
| 100k_384d | faiss_ram | 77.37 | 77.0–77.5 (n=3) | 6.86 | 166.3 | 0.3 | 160.2 | 6.4 | warm page cache |
| 100k_384d | lancedb | 601.66 | 592.7–609.8 (n=3) | 336.53 | 116.9 | 263.7 | 288.8 | 91.7 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 9.62 | 9.1–9.8 (n=3) | 2.30 | 46.5 | 77.2 | 45.2 | 78.6 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 23.52 | 22.2–25.3 (n=3) | 2.37 | 60.2 | 78.0 | 58.1 | 80.2 | warm page cache |
| 100k_384d | zvec_mmap | 27.07 | 27.1–27.2 (n=3) | 15.26 | 46.0 | 159.5 | 21.4 | 184.2 | warm page cache |
| 100k_384d | zvec_ram | 27.41 | 27.2–27.8 (n=3) | 15.41 | 46.0 | 159.5 | 21.4 | 184.2 | warm page cache |
| 1M_128d_sift | faiss_mmap | 19.90 | 19.7–20.7 (n=3) | 45.17 | 12.8 | 512.3 | 6.6 | 518.5 | warm page cache |
| 1M_128d_sift | faiss_ram | 200.63 | 199.0–204.3 (n=3) | 23.04 | 524.7 | 0.4 | 518.6 | 6.5 | warm page cache |
| 1M_128d_sift | lancedb | 598.99 | 595.7–607.1 (n=3) | 431.20 | 116.3 | 741.6 | 766.1 | 91.7 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 150.78 | 148.0–151.7 (n=3) | 8.43 | 291.8 | 266.2 | 289.7 | 268.3 | warm page cache |
| 1M_128d_sift | zvec_mmap | 43.96 | 43.3–44.8 (n=3) | 55.13 | 89.1 | 525.7 | 47.6 | 567.1 | warm page cache |
| 1M_128d_sift | zvec_ram | 44.89 | 44.8–45.3 (n=3) | 54.97 | 89.1 | 525.7 | 47.6 | 567.1 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 135.7 | 4.366 | 0.771 | 0.014 | 0.013 | 0.005 |
| ultrafine (every_op) | 124.2 | 7.801 | 0.734 | 1.088 | 1.037 | 0.991 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 8.72 | 40.87 | 101.5 |
| FAISS HNSW delete (full rebuild) | 6071.06 | 6071.06 | — |
| FAISS IndexIDMap2(FlatIP) delete | 5.15 | 5.46 | 192.3 |
| Qdrant 1.20 delete (gRPC) | 1.40 | 3.89 | 661.1 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.728 | 128.6 | 0.922 | 2.451 | 1.008 | 2.215 | 12.688 | 13.315 |
| every_op | 2.963 | 125.2 | 0.912 | 5.831 | 1.020 | 2.232 | 9.643 | 10.237 |
| group_commit | 2.528 | 121.1 | 0.943 | 5.964 | 1.002 | 2.517 | 9.550 | 10.139 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.116 | 0.142 | 8,455 |
| 31 | 32 | 2.6 | 6.2 | 0.115 | 0.138 | 8,506 |
| 32 | 32 | 2.6 | 6.4 | 0.114 | 0.139 | 8,609 |
| 33 | 64 | 4.4 | 6.6 | 0.148 | 0.175 | 6,582 |
| 384 | 384 | 22.4 | 76.8 | 0.654 | 0.701 | 1,528 |
| 385 | 416 | 24.2 | 77.0 | 0.709 | 0.759 | 1,407 |
| 1024 | 1024 | 58.4 | 204.8 | 2.086 | 2.239 | 478 |
| 1536 | 1536 | 87.2 | 307.2 | 3.930 | 4.150 | 254 |
| 3072 | 3072 | 173.6 | 614.4 | 7.348 | 7.761 | 136 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.854 | 3.013 | 350 |
| rust_search_mmr | 1.624 | 1.830 | 604 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 2.629 | 3.106 | 0.927 | 0.4031 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 8.49 | 6.567 | 7.419 | 0.972 | 0.4069 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 6.42 | 0.974 | 1.371 | 0.852 | 0.4014 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 6.42 | 4.911 | 5.404 | 0.972 | 0.4069 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.37 | 1.565 | 1.887 | 0.978 | 0.4075 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 8.49 | 1.342 | 2.363 | 1.000 | 0.3478 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 1T | 6.42 | 0.604 | 0.993 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.37 | 0.364 | 0.631 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 1.424 | 1.567 | 0.977 | 0.7223 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.78 | 1.447 | 1.601 | 0.987 | 0.7215 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 1T | 0.64 | 0.347 | 0.440 | 0.980 | 0.7192 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 1T | 0.64 | 0.438 | 0.522 | 0.987 | 0.7219 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.28 | 0.343 | 0.417 | 0.997 | 0.7193 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.78 | 0.753 | 4.999 | 1.000 | 0.7024 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 1T | 0.64 | 0.095 | 0.164 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.28 | 0.058 | 0.099 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-core InMemory (BF) | 22.08 | 30.08 | 43 | 1.000 | 2301.52 |
| 1% | 1 | rig-lancedb Flat | 8.35 | 8.88 | 120 | 1.000 | 3.89 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 4.61 | 5.38 | 217 | 0.900 | 3.13 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.39 | 0.45 | 2,517 | 1.000 | 1.14 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.50 | 0.72 | 1,907 | 1.000 | 1.57 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.29 | 0.46 | 3,125 | 1.000 | 1.19 |
| 1% | 8 | rig-core InMemory (BF) | 22.60 | 29.92 | 43 | 1.000 | 2351.87 |
| 1% | 8 | rig-lancedb Flat | 69.43 | 87.45 | 114 | 1.000 | 7.12 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 24.08 | 28.07 | 328 | 0.900 | 8.18 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 2.34 | 5.51 | 3,188 | 1.000 | 1.68 |
| 1% | 8 | rig-qdrant exact (FP32) | 3.20 | 7.95 | 2,237 | 1.000 | 2.66 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 1.01 | 4.99 | 5,020 | 1.000 | 12.35 |
| 10% | 1 | rig-core InMemory (BF) | 34.27 | 39.14 | 29 | 1.000 | 3483.45 |
| 10% | 1 | rig-lancedb Flat | 14.52 | 17.45 | 68 | 1.000 | 4.40 |
| 10% | 1 | rig-lancedb IVF_HNSW_SQ | 9.94 | 13.20 | 100 | 0.950 | 4.22 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.85 | 0.99 | 1,167 | 0.980 | 1.69 |
| 10% | 1 | rig-qdrant exact (FP32) | 4.03 | 4.57 | 256 | 1.000 | 3.69 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.86 | 1.33 | 1,071 | 0.990 | 1.78 |
| 10% | 8 | rig-core InMemory (BF) | 34.34 | 39.24 | 29 | 1.000 | 3492.50 |
| 10% | 8 | rig-lancedb Flat | 127.36 | 144.66 | 62 | 1.000 | 7.66 |
| 10% | 8 | rig-lancedb IVF_HNSW_SQ | 63.21 | 75.73 | 125 | 0.950 | 8.53 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 6.22 | 13.63 | 1,282 | 0.980 | 2.84 |
| 10% | 8 | rig-qdrant exact (FP32) | 31.31 | 36.86 | 259 | 1.000 | 2.97 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 4.16 | 8.25 | 1,842 | 0.990 | 11.91 |
| none | 1 | rig-core InMemory (BF) | 85.67 | 101.85 | 11 | 1.000 | 8707.43 |
| none | 1 | rig-lancedb Flat | 160.90 | 202.57 | 6 | 1.000 | 100.30 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 6.16 | 21.92 | 125 | 0.820 | 9.11 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.97 | 1.17 | 1,031 | 0.990 | 1.82 |
| none | 1 | rig-qdrant exact (FP32) | 14.15 | 16.62 | 70 | 1.000 | 4.37 |
| none | 1 | rig-ultrafine (mmap, coal) | 3.72 | 3.90 | 268 | 1.000 | 3.10 |
| none | 8 | rig-core InMemory (BF) | 87.05 | 90.00 | 11 | 1.000 | 8717.10 |
| none | 8 | rig-lancedb Flat | 1308.10 | 1681.49 | 6 | 1.000 | 460.21 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 32.52 | 35.43 | 244 | 0.820 | 4.64 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 7.50 | 11.15 | 1,055 | 0.990 | 3.89 |
| none | 8 | rig-qdrant exact (FP32) | 113.44 | 127.68 | 70 | 1.000 | 4.55 |
| none | 8 | rig-ultrafine (mmap, coal) | 11.79 | 14.02 | 646 | 1.000 | 3.64 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 3.74 | 3.95 | 3.74 | 266.5 | 23.5 | 1.000 |
| arxiv768_100k | 8 | 12.20 | 14.14 | 1.52 | 654.2 | 7.2 | 1.000 |
| arxiv768_1m | 1 | 35.21 | 37.75 | 35.21 | 28.4 | 25.0 | 1.000 |
| arxiv768_1m | 8 | 106.84 | 109.47 | 13.35 | 75.0 | 8.2 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.08 | 7.181 | 7.261 | 139 | 3.97 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 10.29 | 0.361 | 0.467 | 2,729 | 2.65 | 0.9950 | 0.970 | 0.970 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 384.0 | 10.29 | 0.345 | 0.450 | 2,861 | 2.62 | 0.9500 | 0.580 | 0.580 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 4T | 384.0 | 10.29 | 6.944 | 7.012 | 144 | 2.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.41 | 1.032 | 1.189 | 962 | 3.61 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 87.6 | 0.82 | 1.074 | 1.223 | 922 | 3.51 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 1.103 | 1.298 | 922 | 1.75 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 1.061 | 1.280 | 942 | 1.77 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 5.891 | 6.271 | 168 | 2.59 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| pgvector exact (seq scan) | srv | 307.2 | 1.71 | 23.844 | 24.222 | 42 | 0.89 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.74 | 68.004 | 70.176 | 15 | 3.96 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 131.72 | 0.501 | 0.682 | 1,979 | 3.46 | 0.9965 | 0.970 | 0.965 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 131.72 | 0.483 | 0.677 | 2,048 | 3.45 | 0.9405 | 0.465 | 0.470 | No (ANN+INT8) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.48 | 9.977 | 10.551 | 100 | 3.91 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 1.128 | 1.518 | 881 | 1.92 | 0.9940 | 0.955 | 0.950 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 1.115 | 1.373 | 895 | 1.91 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.15 | 13.680 | 15.224 | 73 | 3.95 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 25.31 | 1.100 | 1.362 | 932 | 2.71 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 768.0 | 25.31 | 1.075 | 1.326 | 957 | 2.72 | 0.9820 | 0.830 | 0.830 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 4T | 768.0 | 25.31 | 13.552 | 14.199 | 74 | 2.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.86 | 2.212 | 2.325 | 451 | 3.81 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.0 | 1.59 | 2.076 | 2.327 | 476 | 3.72 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 1.761 | 2.686 | 568 | 2.11 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 1.728 | 2.074 | 585 | 2.09 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 14.442 | 14.678 | 69 | 1.97 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.76 | 66.552 | 68.983 | 15 | 3.96 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 155.14 | 1.213 | 1.642 | 838 | 3.55 | 0.9945 | 0.950 | 0.945 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 3840.0 | 155.14 | 1.181 | 1.614 | 862 | 3.57 | 0.9815 | 0.820 | 0.825 | No (ANN+INT8) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.43 | 9.473 | 9.711 | 105 | 3.91 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 1.962 | 2.434 | 519 | 2.23 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 1.954 | 2.424 | 521 | 2.21 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 8.0 | 0.00 | 0.269 | 0.285 | 3,727 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Qdrant Edge exact (FP32) | 4T | 10.0 | 0.10 | 0.277 | 0.297 | 3,611 | 1.19 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 2.3 | 0.01 | 0.083 | 0.111 | 11,934 | 0.99 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 2.3 | 0.03 | 0.093 | 0.122 | 10,614 | 1.02 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.651 | 0.757 | 1,520 | 1.41 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.161 | 1.212 | 859 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.12 | 19.841 | 22.032 | 50 | 3.93 | 1.0000 | 1.000 | — | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 47.55 | 0.256 | 0.313 | 3,947 | 2.76 | 0.9968 | 0.978 | — | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 4T | 640.0 | 47.55 | 0.251 | 0.302 | 4,046 | 2.76 | 0.9672 | 0.684 | — | No (ANN+INT8) |
| ultrafine VerifiedStore (l2, mmap) | 4T | 156.0 | 2.52 | 2.361 | 2.565 | 422 | 3.81 | 0.9998 | 0.998 | — | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 0.999 | 1.094 | 1,016 | 1.56 | 0.9988 | 0.996 | — | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 0.994 | 1.077 | 1,023 | 1.61 | 0.9692 | 0.708 | — | No (ANN+INT8) |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 524.7 | 0.32 | 0.575 | 1.131 | 1,638 | — | 0.9800 | 0.870 | 0.870 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.32 | 2.162 | 5.315 | 435 | — | 0.9960 | 0.970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.43 | 0.233 | 0.302 | 4,216 | — | 0.9560 | 0.720 | 0.720 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.43 | 0.677 | 0.809 | 1,454 | — | 0.9730 | 0.800 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.32 | 0.254 | 0.410 | 3,796 | — | 0.9620 | 0.690 | 0.690 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.32 | 0.752 | 1.582 | 1,258 | — | 0.9780 | 0.790 | 0.790 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.32 | 0.161 | 0.243 | 6,072 | — | 0.9240 | 0.540 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.32 | 0.219 | 0.375 | 4,378 | — | 0.9640 | 0.700 | 0.700 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.41 | 3.776 | 3.903 | 265 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.41 | 1.048 | 1.174 | 955 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.75 | 1.216 | 1.898 | 812 | — | 0.9525 | 0.725 | 0.720 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.75 | 14.891 | 30.757 | 63 | — | 0.9935 | 0.940 | 0.935 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 15.24 | 0.764 | 0.865 | 1,302 | — | 0.9245 | 0.565 | 0.570 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 15.24 | 6.822 | 8.011 | 145 | — | 0.9595 | 0.700 | 0.705 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 5.17 | 0.779 | 0.991 | 1,269 | — | 0.9375 | 0.590 | 0.595 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 5.17 | 6.521 | 11.418 | 148 | — | 0.9725 | 0.740 | 0.745 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.83 | 0.305 | 0.546 | 3,223 | — | 0.9060 | 0.485 | 0.490 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.83 | 0.422 | 0.677 | 2,302 | — | 0.9375 | 0.590 | 0.595 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 4.45 | 35.482 | 36.121 | 28 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.45 | 9.855 | 10.319 | 101 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.55 | 0.846 | 1.431 | 1,171 | — | 0.9690 | 0.770 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.55 | 3.460 | 7.429 | 273 | — | 0.9970 | 0.970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 4.05 | 0.539 | 0.681 | 1,837 | — | 0.9500 | 0.630 | 0.630 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 4.05 | 1.054 | 1.509 | 912 | — | 0.9770 | 0.770 | 0.770 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.56 | 0.416 | 0.610 | 2,374 | — | 0.9620 | 0.700 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.56 | 1.252 | 2.395 | 776 | — | 0.9880 | 0.880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.57 | 0.238 | 0.394 | 3,961 | — | 0.9230 | 0.540 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.57 | 0.333 | 0.521 | 2,921 | — | 0.9590 | 0.700 | 0.700 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.86 | 7.408 | 7.610 | 135 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.86 | 2.162 | 2.286 | 465 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.70 | 1.413 | 2.331 | 674 | — | 0.9385 | 0.645 | 0.645 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.70 | 13.961 | 24.443 | 70 | — | 0.9980 | 0.980 | 0.975 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.74 | 1.213 | 1.435 | 816 | — | 0.9200 | 0.505 | 0.505 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.74 | 4.897 | 7.037 | 195 | — | 0.9800 | 0.810 | 0.815 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.90 | 1.006 | 1.276 | 978 | — | 0.9350 | 0.610 | 0.610 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.90 | 5.663 | 8.973 | 173 | — | 0.9910 | 0.910 | 0.905 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.99 | 0.393 | 0.620 | 2,518 | — | 0.8875 | 0.460 | 0.460 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.99 | 0.541 | 0.902 | 1,803 | — | 0.9330 | 0.615 | 0.615 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 872.0 | 4.65 | 36.323 | 37.896 | 28 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.65 | 10.361 | 10.900 | 96 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.107 | 0.182 | 9,220 | — | 0.9910 | 0.930 | 0.920 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.173 | 0.287 | 5,714 | — | 0.9983 | 0.983 | 0.973 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.058 | 0.081 | 16,789 | — | 0.9487 | 0.550 | 0.553 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.084 | 0.107 | 11,607 | — | 0.9530 | 0.570 | 0.573 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.052 | 0.081 | 19,144 | — | 0.9760 | 0.780 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.078 | 0.123 | 12,500 | — | 0.9830 | 0.830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.036 | 0.058 | 27,691 | — | 0.9367 | 0.600 | 0.603 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.053 | 0.084 | 18,896 | — | 0.9517 | 0.657 | 0.660 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.084 | 0.114 | 11,749 | — | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 695.1 | 1.31 | 0.435 | 0.577 | 2,323 | — | 0.9574 | 0.720 | — | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.31 | 8.062 | 11.574 | 121 | — | 0.9982 | 0.988 | — | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.35 | 0.213 | 0.250 | 4,762 | — | 0.9354 | 0.520 | — | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.35 | 3.380 | 4.464 | 292 | — | 0.9686 | 0.696 | — | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.34 | 0.117 | 0.153 | 8,555 | — | 0.8806 | 0.358 | — | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.34 | 0.179 | 0.224 | 5,658 | — | 0.9356 | 0.522 | — | No (IVF2-SQ8) |
| ultrafine VerifiedStore (ord, mmap) | 1T | 156.0 | 2.47 | 8.060 | 8.220 | 124 | — | 0.9992 | 0.998 | — | YES (Lean 0-ax) |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedStore (ord, mmap) | 4T | 156.0 | 2.47 | 2.383 | 2.523 | 419 | — | 0.9992 | 0.998 | — | YES (Lean 0-ax) |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.336 | 0.354 | 0.334 | 2,997 | 1.01 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.094 | 0.135 | 0.096 | 10,367 | 2.41 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.128 | 0.155 | 0.130 | 7,708 | 2.28 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.624 | 0.715 | 0.628 | 1,592 | 1.31 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.682 | 0.785 | 0.687 | 1,457 | 1.38 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.262 | 0.322 | 0.263 | 3,808 | 1.02 | 0.990 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 0.672 | 0.751 | 0.085 | 11,773 | 3.95 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 20.323 | 20.734 | 0.079 | 12,580 | 3.90 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.406 | 1.586 | 0.176 | 5,690 | 3.74 | 0.080 |
| FAISS HNSW efS128 | 256 | native | 38.801 | 39.378 | 0.152 | 6,598 | 3.91 | 0.080 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.436 | 0.495 | 0.055 | 18,242 | 1.88 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 11.677 | 11.910 | 0.046 | 21,920 | 1.74 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 0.572 | 0.613 | 0.072 | 13,976 | 1.83 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 14.327 | 14.417 | 0.056 | 17,872 | 1.71 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.237 | 3.713 | 0.407 | 2,459 | 1.21 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 85.888 | 123.082 | 0.372 | 2,691 | 1.18 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 3.339 | 3.775 | 0.419 | 2,384 | 1.26 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 86.708 | 118.753 | 0.355 | 2,820 | 1.22 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.564 | 0.624 | 0.071 | 14,175 | 1.64 | 0.990 |
| ultrafine VerifiedStore (mmap) | 256 | native | 9.552 | 10.070 | 0.037 | 26,725 | 2.62 | 0.990 |
| zvec Flat (FP32) | 8 | thread_pool | 3.220 | 3.543 | 0.404 | 2,477 | 3.14 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 97.138 | 97.706 | 0.379 | 2,640 | 3.50 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.996 | 1.260 | 0.125 | 7,969 | 2.62 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 27.842 | 52.475 | 0.114 | 8,768 | 2.77 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 0.329 | 0.396 | 0.086 | 11,611 | 3.93 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.634 | 0.915 | 0.167 | 5,999 | 3.94 | 0.080 |
| PDX IVF F32 all probes | 1 x4 callers | none | 0.349 | 21.445 | 0.359 | 2,782 | 1.01 | 0.990 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 0.267 | 20.942 | 0.273 | 3,660 | 1.01 | 0.850 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 0.101 | 0.131 | 0.173 | 5,777 | 2.33 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 0.138 | 0.163 | 0.214 | 4,683 | 2.26 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.483 | 3.441 | 0.427 | 2,343 | 2.43 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 1.531 | 3.327 | 0.439 | 2,277 | 2.58 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.324 | 0.460 | 0.088 | 11,385 | 3.72 | 0.990 |
| zvec Flat (FP32) | 1 x4 callers | none | 1.492 | 2.219 | 0.374 | 2,673 | 3.52 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.390 | 0.837 | 0.107 | 9,307 | 2.84 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.268 | 0.280 | 0.267 | 3,740 | 0.99 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.111 | 0.124 | 0.111 | 8,984 | 1.90 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.137 | 0.154 | 0.138 | 7,232 | 1.76 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.597 | 0.708 | 0.603 | 1,660 | 1.30 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.623 | 0.726 | 0.628 | 1,593 | 1.28 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.068 | 0.092 | 0.070 | 14,388 | 1.01 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 0.539 | 0.758 | 0.069 | 14,597 | 3.90 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 17.432 | 17.667 | 0.067 | 14,875 | 3.79 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.402 | 1.608 | 0.176 | 5,690 | 3.72 | 0.110 |
| FAISS HNSW efS128 | 256 | native | 38.605 | 39.097 | 0.151 | 6,633 | 3.92 | 0.110 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.561 | 0.608 | 0.071 | 14,172 | 1.23 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 15.935 | 16.056 | 0.062 | 16,060 | 1.07 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 0.787 | 0.846 | 0.099 | 10,141 | 1.15 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 23.058 | 23.299 | 0.090 | 11,092 | 1.02 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.183 | 3.652 | 0.400 | 2,498 | 1.17 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 84.477 | 114.054 | 0.346 | 2,893 | 1.15 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 3.291 | 3.753 | 0.414 | 2,418 | 1.18 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 86.084 | 116.393 | 0.352 | 2,844 | 1.17 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.331 | 0.393 | 0.042 | 23,670 | 2.52 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 8.587 | 21.750 | 0.036 | 28,095 | 2.50 | 1.000 |
| zvec Flat (FP32) | 8 | thread_pool | 3.156 | 3.573 | 0.394 | 2,538 | 3.15 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 97.745 | 124.742 | 0.395 | 2,529 | 3.35 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.951 | 1.146 | 0.119 | 8,414 | 2.61 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 26.684 | 49.987 | 0.109 | 9,154 | 2.76 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 0.269 | 0.349 | 0.071 | 14,054 | 3.91 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.633 | 0.907 | 0.167 | 5,978 | 3.88 | 0.110 |
| PDX IVF F32 all probes | 1 x4 callers | none | 0.334 | 21.297 | 0.344 | 2,905 | 1.01 | 1.000 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 0.261 | 16.111 | 0.268 | 3,727 | 1.01 | 0.920 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 0.120 | 0.138 | 0.188 | 5,314 | 1.91 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 0.145 | 0.166 | 0.215 | 4,648 | 1.79 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.444 | 3.501 | 0.419 | 2,384 | 2.35 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 1.460 | 3.482 | 0.427 | 2,344 | 2.34 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.093 | 0.168 | 0.025 | 39,259 | 3.55 | 1.000 |
| zvec Flat (FP32) | 1 x4 callers | none | 1.537 | 2.333 | 0.376 | 2,661 | 3.45 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.362 | 0.752 | 0.099 | 10,072 | 2.84 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 7.250 | 7.367 | 7.262 | 138 | 3.97 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.686 | 0.827 | 0.683 | 1,465 | 2.57 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 6.968 | 7.051 | 6.971 | 143 | 2.02 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.239 | 1.444 | 1.247 | 802 | 1.87 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 6.233 | 6.376 | 6.245 | 160 | 2.46 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 1.107 | 1.264 | 1.115 | 897 | 3.53 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 9.669 | 9.754 | 1.211 | 826 | 3.98 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 134.592 | 134.649 | 0.526 | 1,902 | 3.99 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.393 | 1.609 | 0.174 | 5,731 | 3.75 | 0.980 |
| FAISS HNSW efS128 | 256 | native | 38.603 | 39.766 | 0.151 | 6,606 | 3.88 | 0.980 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 5.010 | 5.428 | 0.625 | 1,600 | 2.49 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 154.039 | 156.260 | 0.604 | 1,657 | 2.51 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 38.658 | 38.821 | 4.809 | 208 | 2.01 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 1038.514 | 1039.139 | 4.057 | 246 | 1.99 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 7.711 | 8.320 | 0.963 | 1,038 | 1.96 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 171.330 | 179.608 | 0.675 | 1,481 | 2.54 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 31.382 | 31.871 | 3.924 | 255 | 2.53 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 669.618 | 698.130 | 2.642 | 379 | 3.48 | 1.000 |
| USearch HNSW f32 efS128 | 8 | native | 3.429 | 4.131 | 0.430 | 2,326 | 3.32 | 0.950 |
| USearch HNSW f32 efS128 | 256 | native | 90.828 | 92.888 | 0.355 | 2,814 | 3.86 | 0.950 |
| ultrafine VerifiedStore (mmap) | 8 | native | 3.620 | 3.892 | 0.453 | 2,206 | 3.53 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 86.028 | 86.597 | 0.336 | 2,976 | 3.57 | 1.000 |
| zvec Flat (FP32) | 8 | thread_pool | 30.167 | 34.877 | 3.818 | 262 | 3.84 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 978.063 | 984.519 | 3.824 | 262 | 3.90 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.056 | 1.223 | 0.133 | 7,533 | 3.10 | 0.950 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 27.126 | 28.261 | 0.106 | 9,408 | 3.63 | 0.950 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 26.326 | 33.974 | 6.618 | 151 | 3.99 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.630 | 0.905 | 0.164 | 6,079 | 3.93 | 0.980 |
| PDX IVF F32 all probes | 1 x4 callers | none | 2.365 | 49.908 | 2.250 | 444 | 1.00 | 0.970 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 0.759 | 33.505 | 0.783 | 1,277 | 1.01 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 0.699 | 27.442 | 0.727 | 1,376 | 2.58 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 21.193 | 70.940 | 7.064 | 142 | 2.03 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.720 | 5.466 | 0.746 | 1,341 | 3.27 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 15.915 | 24.061 | 4.035 | 248 | 3.92 | 1.000 |
| USearch HNSW f32 efS128 | 1 x4 callers | none | 6.028 | 7.418 | 1.511 | 662 | 1.05 | 0.950 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 3.872 | 11.580 | 1.077 | 929 | 3.56 | 1.000 |
| zvec Flat (FP32) | 1 x4 callers | none | 14.868 | 18.615 | 3.775 | 265 | 3.91 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.378 | 0.568 | 0.099 | 10,104 | 3.84 | 0.950 |

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.690 | 3.834 | 3.697 | 271 | 1.00 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.330 | 0.379 | 0.330 | 3,034 | 3.16 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.668 | 1.180 | 0.709 | 1,410 | 3.32 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.408 | 1.694 | 1.413 | 708 | 1.51 | 0.999 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.957 | 2.604 | 1.971 | 507 | 2.00 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 1.067 | 1.184 | 1.073 | 932 | 3.30 | 0.995 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 6.095 | 6.839 | 0.770 | 1,298 | 3.97 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 195.403 | 196.468 | 0.762 | 1,313 | 3.97 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.950 | 2.501 | 0.244 | 4,099 | 3.60 | 0.046 |
| FAISS HNSW efS128 | 256 | native | 53.687 | 56.871 | 0.211 | 4,734 | 3.88 | 0.046 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 1.510 | 1.588 | 0.190 | 5,256 | 3.39 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 42.281 | 44.011 | 0.166 | 6,035 | 3.43 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 2.743 | 3.117 | 0.345 | 2,900 | 3.59 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 61.727 | 62.928 | 0.242 | 4,136 | 3.57 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.797 | 6.414 | 0.725 | 1,379 | 1.59 | 0.999 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 129.350 | 167.318 | 0.540 | 1,851 | 1.92 | 0.999 |
| Qdrant exact (FP32, gRPC) | 8 | native | 7.443 | 10.022 | 0.939 | 1,065 | 1.90 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 152.089 | 155.585 | 0.595 | 1,680 | 2.33 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.700 | 1.815 | 0.214 | 4,681 | 3.12 | 0.995 |
| ultrafine VerifiedStore (mmap) | 256 | native | 22.129 | 22.311 | 0.086 | 11,585 | 2.87 | 0.995 |
| zvec Flat (FP32) | 8 | thread_pool | 38.617 | 39.006 | 4.821 | 207 | 3.52 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 1209.201 | 1226.045 | 4.732 | 211 | 3.54 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 2.782 | 3.900 | 0.384 | 2,606 | 3.15 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 100.364 | 136.948 | 0.411 | 2,430 | 2.99 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 3.325 | 4.083 | 0.854 | 1,171 | 3.91 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.855 | 1.385 | 0.228 | 4,387 | 3.88 | 0.046 |
| PDX IVF F32 all probes | 1 x4 callers | none | 3.634 | 46.147 | 3.027 | 330 | 1.01 | 0.966 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 2.508 | 56.222 | 2.427 | 412 | 1.01 | 0.824 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 0.327 | 0.381 | 0.414 | 2,414 | 3.08 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 0.622 | 0.840 | 0.750 | 1,333 | 3.28 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.514 | 4.783 | 0.680 | 1,471 | 3.18 | 0.999 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 4.081 | 7.687 | 1.092 | 916 | 3.43 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 3.908 | 8.464 | 1.026 | 975 | 3.40 | 0.995 |
| zvec Flat (FP32) | 1 x4 callers | none | 18.753 | 21.418 | 4.683 | 214 | 3.56 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.303 | 3.289 | 0.395 | 2,530 | 3.03 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 2.651 | 2.707 | 2.653 | 377 | 1.00 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.603 | 0.701 | 0.600 | 1,668 | 1.16 | 0.999 |
| Qdrant Edge exact (FP32) | 1 | none | 1.240 | 1.307 | 1.242 | 805 | 1.09 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.321 | 1.541 | 1.322 | 757 | 1.37 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.278 | 1.600 | 1.289 | 776 | 1.58 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.190 | 0.238 | 0.191 | 5,231 | 2.17 | 0.997 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 5.421 | 6.202 | 0.681 | 1,468 | 3.88 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 166.558 | 168.772 | 0.649 | 1,541 | 3.91 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.942 | 2.513 | 0.243 | 4,112 | 3.61 | 0.039 |
| FAISS HNSW efS128 | 256 | native | 53.689 | 56.377 | 0.210 | 4,756 | 3.90 | 0.039 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 4.363 | 4.626 | 0.544 | 1,837 | 1.04 | 0.999 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 137.094 | 138.631 | 0.537 | 1,863 | 0.99 | 0.999 |
| Qdrant Edge exact (FP32) | 8 | native | 7.858 | 7.951 | 0.983 | 1,017 | 1.02 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 210.943 | 210.946 | 0.824 | 1,214 | 1.01 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.723 | 6.726 | 0.720 | 1,389 | 1.43 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 121.322 | 163.779 | 0.515 | 1,943 | 1.78 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 7.169 | 7.793 | 0.898 | 1,113 | 1.57 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 142.891 | 185.968 | 0.600 | 1,667 | 2.02 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.776 | 0.848 | 0.097 | 10,323 | 2.76 | 0.997 |
| ultrafine VerifiedStore (mmap) | 256 | native | 19.671 | 49.332 | 0.083 | 12,051 | 2.78 | 0.997 |
| zvec Flat (FP32) | 8 | thread_pool | 38.445 | 39.004 | 4.784 | 209 | 3.47 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 1166.208 | 1173.937 | 4.558 | 219 | 3.50 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 2.773 | 3.762 | 0.380 | 2,631 | 3.16 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 99.712 | 105.365 | 0.390 | 2,564 | 3.06 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 2.700 | 2.936 | 0.686 | 1,458 | 3.94 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.851 | 1.332 | 0.226 | 4,422 | 3.86 | 0.039 |
| PDX IVF F32 all probes | 1 x4 callers | none | 3.378 | 49.521 | 2.889 | 346 | 1.01 | 0.965 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 2.455 | 53.946 | 2.362 | 423 | 1.01 | 0.812 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 0.609 | 0.711 | 0.679 | 1,472 | 1.21 | 0.999 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 1.231 | 1.299 | 1.307 | 765 | 1.10 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.332 | 4.379 | 0.634 | 1,577 | 3.01 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 2.466 | 4.514 | 0.666 | 1,502 | 3.17 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.483 | 0.969 | 0.127 | 7,863 | 3.13 | 0.997 |
| zvec Flat (FP32) | 1 x4 callers | none | 18.193 | 20.751 | 4.514 | 222 | 3.50 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.297 | 3.365 | 0.394 | 2,536 | 3.01 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 68.704 | 70.112 | 68.764 | 15 | 3.96 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 1.100 | 1.223 | 1.083 | 923 | 3.70 | 0.989 |
| Qdrant Edge exact (FP32) | 1 | none | 35.712 | 37.936 | 35.846 | 28 | 3.95 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.893 | 2.395 | 1.888 | 530 | 2.18 | 0.991 |
| Qdrant exact (FP32, gRPC) | 1 | none | 53.892 | 57.762 | 54.127 | 18 | 2.62 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 10.129 | 10.679 | 10.153 | 98 | 3.90 | 0.993 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 92.761 | 94.415 | 11.608 | 86 | 3.98 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 1343.929 | 1344.274 | 5.249 | 191 | 3.98 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.973 | 2.488 | 0.246 | 4,070 | 3.57 | 0.927 |
| FAISS HNSW efS128 | 256 | native | 54.014 | 57.135 | 0.211 | 4,740 | 3.84 | 0.927 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 8.036 | 8.608 | 1.003 | 997 | 3.78 | 0.989 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 250.105 | 252.133 | 0.978 | 1,022 | 3.81 | 0.989 |
| Qdrant Edge exact (FP32) | 8 | native | 199.018 | 201.901 | 24.907 | 40 | 3.93 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 5203.301 | 5203.800 | 20.324 | 49 | 3.98 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 11.897 | 12.868 | 1.494 | 670 | 2.33 | 0.991 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 279.535 | 280.110 | 1.089 | 918 | 3.06 | 0.991 |
| Qdrant exact (FP32, gRPC) | 8 | native | 293.501 | 297.951 | 36.754 | 27 | 2.62 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 5989.712 | 6039.263 | 23.442 | 43 | 3.85 | 1.000 |
| USearch HNSW f32 efS128 | 8 | native | 5.030 | 7.657 | 0.641 | 1,559 | 3.29 | 0.937 |
| USearch HNSW f32 efS128 | 256 | native | 136.997 | 139.836 | 0.535 | 1,870 | 3.85 | 0.937 |
| ultrafine VerifiedStore (mmap) | 8 | native | 28.128 | 29.259 | 3.522 | 284 | 3.90 | 0.993 |
| ultrafine VerifiedStore (mmap) | 256 | native | 680.285 | 680.734 | 2.653 | 377 | 3.94 | 0.993 |
| zvec Flat (FP32) | 8 | thread_pool | 301.476 | 360.677 | 38.935 | 26 | 3.86 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 10010.042 | 10095.749 | 39.093 | 26 | 3.96 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.433 | 1.798 | 0.181 | 5,519 | 3.21 | 0.943 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 38.044 | 39.233 | 0.149 | 6,717 | 3.73 | 0.943 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 272.520 | 293.023 | 68.200 | 15 | 4.00 | 1.000 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.851 | 1.376 | 0.226 | 4,416 | 3.85 | 0.927 |
| PDX IVF F32 all probes | 1 x4 callers | none | 52.712 | 211.066 | 15.993 | 63 | 1.01 | 0.962 |
| PDX IVF SQ8 all probes | 1 x4 callers | none | 24.333 | 83.883 | 6.738 | 148 | 1.01 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 x4 callers | none | 1.127 | 35.602 | 1.139 | 878 | 3.69 | 0.989 |
| Qdrant Edge exact (FP32) | 1 x4 callers | none | 110.959 | 470.406 | 36.332 | 28 | 3.96 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 4.676 | 8.737 | 1.226 | 815 | 3.47 | 0.991 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 145.910 | 203.479 | 36.166 | 28 | 3.99 | 1.000 |
| USearch HNSW f32 efS128 | 1 x4 callers | none | 8.646 | 11.187 | 2.164 | 462 | 1.04 | 0.937 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 31.336 | 172.364 | 10.060 | 99 | 3.92 | 0.993 |
| zvec Flat (FP32) | 1 x4 callers | none | 145.095 | 180.212 | 37.236 | 27 | 3.96 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.542 | 0.822 | 0.141 | 7,105 | 3.90 | 0.943 |

#### Filtered Search (Selectivity Sweep)

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.376 | 2,662 | 0.99 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB Flat (prefilter=True) | auto | 10.344 | 97 | 2.58 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.963 | 252 | 1.69 | 0.004 | 0.000 | — | 0.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.666 | 273 | 1.72 | 0.950 | 0.690 | — | 0.0 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.635 | 1,574 | 1.34 | 1.000 | 1.000 | — | 30.0 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.676 | 1,479 | 1.40 | 1.000 | 1.000 | — | 987.0 |
| 1% | ultrafine_vec.search_filtered (ord) | 4T | 0.272 | 3,680 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 5% | FAISS IndexFlatIP + IDSelector | 4T | 1.255 | 797 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB Flat (prefilter=True) | auto | 39.731 | 25 | 2.88 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.279 | 234 | 1.62 | 0.048 | 0.000 | — | 0.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.063 | 246 | 1.75 | 0.940 | 0.590 | — | 0.0 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.850 | 1,177 | 1.51 | 1.000 | 1.000 | — | 30.0 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.217 | 822 | 1.90 | 1.000 | 1.000 | — | 5110.0 |
| 5% | ultrafine_vec.search_filtered (ord) | 4T | 1.383 | 723 | 1.02 | 1.000 | 1.000 | — | 41.7 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 2.793 | 358 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB Flat (prefilter=True) | auto | 68.998 | 14 | 2.97 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.762 | 210 | 1.59 | 0.096 | 0.000 | — | 0.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.562 | 219 | 1.72 | 0.923 | 0.520 | — | 0.0 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.088 | 919 | 1.63 | 0.998 | 0.980 | — | 30.0 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 2.320 | 431 | 2.16 | 1.000 | 1.000 | — | 10127.0 |
| 10% | ultrafine_vec.search_filtered (ord) | 4T | 0.703 | 1,423 | 3.47 | 1.000 | 1.000 | — | 40.3 |
| 25% | FAISS IndexFlatIP + IDSelector | 4T | 7.868 | 127 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB Flat (prefilter=True) | auto | 116.016 | 9 | 3.18 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 5.077 | 197 | 1.58 | 0.262 | 0.000 | — | 0.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.920 | 203 | 1.72 | 0.900 | 0.400 | — | 0.0 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.278 | 782 | 1.73 | 0.997 | 0.970 | — | 30.0 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 4.498 | 222 | 2.40 | 1.000 | 1.000 | — | 25109.0 |
| 25% | ultrafine_vec.search_filtered (ord) | 4T | 1.322 | 756 | 3.49 | 0.997 | 0.970 | — | 38.5 |
| 50% | FAISS IndexFlatIP + IDSelector | 4T | 14.103 | 71 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB Flat (prefilter=True) | auto | 113.825 | 9 | 3.18 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.678 | 214 | 1.62 | 0.508 | 0.000 | — | 0.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.372 | 186 | 1.66 | 0.883 | 0.360 | — | 0.0 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.220 | 819 | 1.78 | 0.999 | 0.990 | — | 30.0 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 6.648 | 150 | 2.63 | 1.000 | 1.000 | — | 50059.0 |
| 50% | ultrafine_vec.search_filtered (ord) | 4T | 1.316 | 760 | 3.49 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.167 | 5,979 | 3.89 | 0.743 | 0.100 | — | 0.0 |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.101 | 9,915 | 3.87 | 0.555 | 0.010 | — | 0.0 |
| 1% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.100 | 10,020 | 3.84 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB Flat (prefilter=True) | auto/4C | 7.930 | 126 | 3.25 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.926 | 519 | 3.17 | 0.004 | 0.000 | — | 0.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.816 | 551 | 3.25 | 0.950 | 0.690 | — | 0.0 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.418 | 2,391 | 2.46 | 1.000 | 1.000 | — | 30.0 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/4C | 0.442 | 2,263 | 2.56 | 1.000 | 1.000 | — | 987.0 |
| 1% | ultrafine_vec.search_filtered (ord) | 4T/4C | 0.091 | 11,047 | 3.92 | 1.000 | 1.000 | — | 36.8 |
| 1% | zvec Flat + filter | 4T/4C | 1.792 | 558 | 0.82 | 1.000 | 1.000 | — | 987.0 |
| 1% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 1.435 | 697 | 0.42 | 1.000 | 1.000 | — | 30.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.167 | 6,004 | 3.94 | 0.933 | 0.600 | — | 0.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.104 | 9,629 | 3.81 | 0.844 | 0.280 | — | 0.0 |
| 5% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.321 | 3,117 | 3.72 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB Flat (prefilter=True) | auto/4C | 34.031 | 29 | 3.33 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.971 | 507 | 3.21 | 0.048 | 0.000 | — | 0.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.941 | 515 | 3.30 | 0.940 | 0.590 | — | 0.0 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.480 | 2,083 | 2.95 | 1.000 | 1.000 | — | 30.0 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/4C | 0.713 | 1,403 | 3.28 | 1.000 | 1.000 | — | 5110.0 |
| 5% | ultrafine_vec.search_filtered (ord) | 4T/4C | 0.368 | 2,714 | 3.94 | 1.000 | 1.000 | — | 41.7 |
| 5% | zvec Flat + filter | 4T/4C | 4.663 | 214 | 1.71 | 1.000 | 1.000 | — | 5110.0 |
| 5% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 1.339 | 747 | 0.82 | 1.000 | 1.000 | — | 30.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.174 | 5,754 | 3.87 | 0.971 | 0.770 | — | 0.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.108 | 9,264 | 3.78 | 0.915 | 0.500 | — | 0.0 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.680 | 1,471 | 3.86 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB Flat (prefilter=True) | auto/4C | 59.946 | 17 | 3.40 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.103 | 475 | 3.19 | 0.096 | 0.000 | — | 0.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.195 | 456 | 3.20 | 0.923 | 0.520 | — | 0.0 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.599 | 1,669 | 3.12 | 0.998 | 0.980 | — | 30.0 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/4C | 1.346 | 743 | 3.47 | 1.000 | 1.000 | — | 10127.0 |
| 10% | ultrafine_vec.search_filtered (ord) | 4T/4C | 0.725 | 1,378 | 3.34 | 1.000 | 1.000 | — | 40.3 |
| 10% | zvec Flat + filter | 4T/4C | 2.043 | 489 | 1.92 | 1.000 | 1.000 | — | 10127.0 |
| 10% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.878 | 1,138 | 2.86 | 0.998 | 0.980 | — | 30.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.190 | 5,252 | 3.92 | 0.992 | 0.940 | — | 0.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.116 | 8,628 | 3.92 | 0.970 | 0.790 | — | 0.0 |
| 25% | FAISS IndexFlatIP + IDSelector | 4T/4C | 1.902 | 526 | 3.86 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB Flat (prefilter=True) | auto/4C | 107.523 | 9 | 3.43 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.200 | 454 | 3.19 | 0.262 | 0.000 | — | 0.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.315 | 432 | 3.25 | 0.900 | 0.400 | — | 0.0 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.697 | 1,434 | 3.16 | 0.997 | 0.970 | — | 30.0 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/4C | 2.767 | 361 | 3.83 | 1.000 | 1.000 | — | 25109.0 |
| 25% | ultrafine_vec.search_filtered (ord) | 4T/4C | 1.275 | 784 | 3.58 | 0.997 | 0.970 | — | 38.5 |
| 25% | zvec Flat + filter | 4T/4C | 1.984 | 504 | 3.25 | 1.000 | 1.000 | — | 25109.0 |
| 25% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.496 | 2,018 | 2.86 | 1.000 | 1.000 | — | 30.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.194 | 5,156 | 3.92 | 0.994 | 0.940 | — | 0.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.118 | 8,450 | 3.94 | 0.985 | 0.890 | — | 0.0 |
| 50% | FAISS IndexFlatIP + IDSelector | 4T/4C | 3.407 | 294 | 3.87 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB Flat (prefilter=True) | auto/4C | 104.390 | 10 | 3.53 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.142 | 467 | 3.19 | 0.508 | 0.000 | — | 0.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.419 | 413 | 3.35 | 0.883 | 0.360 | — | 0.0 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.709 | 1,411 | 3.12 | 0.999 | 0.990 | — | 30.0 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/4C | 4.539 | 220 | 3.92 | 1.000 | 1.000 | — | 50059.0 |
| 50% | ultrafine_vec.search_filtered (ord) | 4T/4C | 1.251 | 799 | 3.56 | 1.000 | 1.000 | — | 39.3 |
| 50% | zvec Flat + filter | 4T/4C | 2.915 | 343 | 3.70 | 1.000 | 1.000 | — | 50059.0 |
| 50% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.316 | 3,161 | 2.92 | 0.997 | 0.970 | — | 30.0 |

#### Filter Selectivity Cliff (Systems)

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 4T | 0.019 | 0.027 | 51,229 | 0.99 | 1.000 | 1.000 |
| 0.1% | LanceDB Flat (SQL prefilter) | auto | 5.525 | 5.701 | 181 | 1.40 | 1.000 | 1.000 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.098 | 5.410 | 196 | 1.44 | 0.934 | 0.640 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.636 | 0.824 | 1,512 | 1.24 | 1.000 | 1.000 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | srv | 0.616 | 0.733 | 1,604 | 1.23 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.074 | 0.098 | 13,206 | 2.13 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T | 0.067 | 0.093 | 14,552 | 2.03 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.147 | 0.170 | 6,743 | 1.05 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T | 0.066 | 0.090 | 14,764 | 1.00 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.119 | 0.134 | 8,241 | 0.99 | 1.000 | 1.000 |
| 1% | LanceDB Flat (SQL prefilter) | auto | 6.015 | 6.420 | 166 | 1.42 | 1.000 | 1.000 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.184 | 5.465 | 192 | 1.43 | 0.974 | 0.830 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.687 | 0.809 | 1,442 | 1.33 | 1.000 | 1.000 |
| 1% | Qdrant 1.20 exact=True (FP32) | srv | 0.717 | 0.822 | 1,386 | 1.36 | 1.000 | 1.000 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.124 | 0.148 | 8,056 | 2.25 | 1.000 | 1.000 |
| 1% | Qdrant Edge exact (FP32) | 4T | 0.146 | 0.170 | 6,825 | 2.14 | 1.000 | 1.000 |
| 1% | pgvector exact (FP32) | srv | 0.674 | 0.707 | 1,480 | 1.02 | 1.000 | 1.000 |
| 1% | ultrafine VerifiedStore (4T) | 4T | 0.153 | 0.181 | 6,477 | 1.02 | 0.998 | 0.980 |
| 5% | FAISS IndexFlatIP + IDSelector | 4T | 0.665 | 0.683 | 1,512 | 1.02 | 1.000 | 1.000 |
| 5% | LanceDB Flat (SQL prefilter) | auto | 7.639 | 8.055 | 130 | 1.49 | 1.000 | 1.000 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.452 | 5.707 | 184 | 1.44 | 0.991 | 0.940 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.901 | 1.075 | 1,102 | 1.50 | 1.000 | 1.000 |
| 5% | Qdrant 1.20 exact=True (FP32) | srv | 1.019 | 1.187 | 976 | 1.60 | 1.000 | 1.000 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.325 | 0.340 | 3,077 | 2.14 | 1.000 | 1.000 |
| 5% | Qdrant Edge exact (FP32) | 4T | 0.478 | 0.527 | 2,123 | 2.10 | 1.000 | 1.000 |
| 5% | pgvector exact (FP32) | srv | 3.484 | 3.789 | 287 | 1.01 | 1.000 | 1.000 |
| 5% | ultrafine VerifiedStore (4T) | 4T | 0.398 | 0.441 | 2,510 | 1.01 | 1.000 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 1.240 | 1.387 | 804 | 0.99 | 1.000 | 1.000 |
| 10% | LanceDB Flat (SQL prefilter) | auto | 9.157 | 9.510 | 109 | 1.60 | 1.000 | 1.000 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 10.935 | 12.764 | 94 | 1.68 | 0.989 | 0.930 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.172 | 1.520 | 847 | 1.66 | 1.000 | 1.000 |
| 10% | Qdrant 1.20 exact=True (FP32) | srv | 1.678 | 1.878 | 601 | 1.73 | 1.000 | 1.000 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.531 | 0.616 | 1,894 | 2.14 | 1.000 | 1.000 |
| 10% | Qdrant Edge exact (FP32) | 4T | 0.859 | 1.117 | 1,119 | 2.01 | 1.000 | 1.000 |
| 10% | pgvector exact (FP32) | srv | 7.769 | 7.941 | 129 | 0.99 | 1.000 | 1.000 |
| 10% | ultrafine VerifiedStore (4T) | 4T | 0.256 | 0.312 | 3,874 | 2.05 | 0.999 | 0.990 |
| 25% | FAISS IndexFlatIP + IDSelector | 4T | 3.587 | 3.719 | 278 | 0.99 | 1.000 | 1.000 |
| 25% | LanceDB Flat (SQL prefilter) | auto | 11.612 | 11.929 | 86 | 2.19 | 1.000 | 1.000 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 11.215 | 12.934 | 89 | 1.93 | 0.994 | 0.960 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.359 | 1.680 | 730 | 1.58 | 0.977 | 0.820 |
| 25% | Qdrant 1.20 exact=True (FP32) | srv | 6.285 | 6.475 | 159 | 2.29 | 1.000 | 1.000 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.727 | 0.904 | 1,361 | 2.41 | 1.000 | 1.000 |
| 25% | Qdrant Edge exact (FP32) | 4T | 3.281 | 3.557 | 320 | 1.79 | 1.000 | 1.000 |
| 25% | pgvector exact (FP32) | srv | 20.882 | 21.332 | 48 | 1.01 | 1.000 | 1.000 |
| 25% | ultrafine VerifiedStore (4T) | 4T | 0.444 | 0.508 | 2,241 | 2.43 | 0.998 | 0.980 |
| 50% | FAISS IndexFlatIP + IDSelector | 4T | 7.161 | 7.328 | 139 | 1.01 | 1.000 | 1.000 |
| 50% | LanceDB Flat (SQL prefilter) | auto | 16.749 | 18.359 | 60 | 2.50 | 1.000 | 1.000 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 10.521 | 11.712 | 95 | 1.82 | 0.995 | 0.950 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.652 | 1.987 | 603 | 1.70 | 0.994 | 0.940 |
| 50% | Qdrant 1.20 exact=True (FP32) | srv | 9.181 | 9.466 | 109 | 2.30 | 1.000 | 1.000 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.983 | 1.270 | 1,007 | 2.41 | 0.999 | 0.990 |
| 50% | Qdrant Edge exact (FP32) | 4T | 6.984 | 7.405 | 145 | 1.73 | 1.000 | 1.000 |
| 50% | pgvector exact (FP32) | srv | 21.415 | 27.078 | 46 | 0.85 | 1.000 | 1.000 |
| 50% | ultrafine VerifiedStore (4T) | 4T | 0.813 | 0.950 | 1,216 | 2.59 | 0.998 | 0.980 |
| 100% | FAISS IndexFlatIP + IDSelector | 4T | 7.334 | 9.358 | 135 | 3.92 | 1.000 | 1.000 |
| 100% | LanceDB Flat (SQL prefilter) | auto | 132.550 | 144.466 | 8 | 1.38 | 1.000 | 1.000 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.621 | 6.495 | 177 | 2.00 | 0.998 | 0.980 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.259 | 1.443 | 794 | 1.70 | 1.000 | 1.000 |
| 100% | Qdrant 1.20 exact=True (FP32) | srv | 6.796 | 6.915 | 147 | 2.25 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.685 | 0.835 | 1,465 | 2.61 | 0.999 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 4T | 7.007 | 7.106 | 143 | 2.03 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 25.377 | 26.119 | 39 | 0.87 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T | 1.135 | 1.290 | 877 | 3.49 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 4T/4C | 820.145 | 972.800 | 5 | 3.56 | 1.000 | 1.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.647 | 0.946 | 5,854 | 3.93 | 0.227 | 0.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.391 | 0.570 | 9,612 | 3.86 | 0.123 | 0.000 |
| 0.1% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.067 | 0.192 | 38,652 | 1.76 | 1.000 | 1.000 |
| 0.1% | LanceDB Flat (SQL prefilter) | auto/4C | 8.420 | 11.878 | 460 | 3.30 | 1.000 | 1.000 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 7.766 | 11.351 | 502 | 3.34 | 0.934 | 0.640 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 1.526 | 3.946 | 2,140 | 2.21 | 1.000 | 1.000 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | srv/4C | 1.490 | 3.899 | 2,206 | 2.22 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.077 | 0.097 | 2,523 | 2.02 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T/4C | 0.072 | 0.094 | 2,560 | 2.00 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T/4C | 0.147 | 0.316 | 24,035 | 2.48 | 1.000 | 1.000 |
| 1% | Chroma 1.5 HNSW (where) | 4T/4C | 1278.930 | 1404.427 | 3 | 3.62 | 1.000 | 1.000 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.650 | 0.945 | 5,802 | 3.92 | 0.749 | 0.090 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.392 | 0.576 | 9,451 | 3.84 | 0.561 | 0.010 |
| 1% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.119 | 0.205 | 29,807 | 3.88 | 1.000 | 1.000 |
| 1% | LanceDB Flat (SQL prefilter) | auto/4C | 9.456 | 13.304 | 412 | 3.32 | 1.000 | 1.000 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 7.908 | 12.092 | 485 | 3.30 | 0.974 | 0.830 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 1.646 | 3.603 | 2,083 | 2.43 | 1.000 | 1.000 |
| 1% | Qdrant 1.20 exact=True (FP32) | srv/4C | 1.657 | 3.552 | 2,073 | 2.44 | 1.000 | 1.000 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.131 | 0.152 | 2,197 | 2.11 | 1.000 | 1.000 |
| 1% | Qdrant Edge exact (FP32) | 4T/4C | 0.154 | 0.181 | 2,066 | 2.07 | 1.000 | 1.000 |
| 1% | ultrafine VerifiedStore (4T) | 4T/4C | 0.167 | 0.272 | 21,821 | 3.80 | 0.998 | 0.980 |
| 5% | Chroma 1.5 HNSW (where) | 4T/4C | 1326.598 | 1449.647 | 3 | 3.61 | 1.000 | 1.000 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.651 | 0.951 | 5,744 | 3.91 | 0.941 | 0.640 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.398 | 0.593 | 9,173 | 3.74 | 0.854 | 0.320 |
| 5% | FAISS IndexFlatIP + IDSelector | 4T/4C | 0.628 | 0.688 | 6,207 | 3.92 | 1.000 | 1.000 |
| 5% | LanceDB Flat (SQL prefilter) | auto/4C | 12.386 | 16.442 | 317 | 3.44 | 1.000 | 1.000 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 8.317 | 13.708 | 468 | 3.36 | 0.991 | 0.940 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 1.965 | 4.122 | 1,818 | 2.85 | 1.000 | 1.000 |
| 5% | Qdrant 1.20 exact=True (FP32) | srv/4C | 2.146 | 4.204 | 1,674 | 3.00 | 1.000 | 1.000 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.331 | 0.356 | 1,473 | 2.04 | 1.000 | 1.000 |
| 5% | Qdrant Edge exact (FP32) | 4T/4C | 0.488 | 0.570 | 1,186 | 2.00 | 1.000 | 1.000 |
| 5% | ultrafine VerifiedStore (4T) | 4T/4C | 0.383 | 0.475 | 9,962 | 3.93 | 1.000 | 1.000 |
| 10% | Chroma 1.5 HNSW (where) | 4T/4C | 1374.281 | 1511.080 | 3 | 3.61 | 1.000 | 1.000 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.658 | 0.942 | 5,723 | 3.92 | 0.981 | 0.840 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.401 | 0.604 | 9,082 | 3.73 | 0.925 | 0.530 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T/4C | 1.312 | 1.395 | 3,012 | 3.93 | 1.000 | 1.000 |
| 10% | LanceDB Flat (SQL prefilter) | auto/4C | 15.697 | 25.626 | 245 | 3.57 | 1.000 | 1.000 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 18.222 | 25.818 | 217 | 3.52 | 0.989 | 0.930 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 2.386 | 4.976 | 1,499 | 3.05 | 1.000 | 1.000 |
| 10% | Qdrant 1.20 exact=True (FP32) | srv/4C | 3.363 | 6.747 | 1,084 | 3.29 | 1.000 | 1.000 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.535 | 0.644 | 1,129 | 2.07 | 1.000 | 1.000 |
| 10% | Qdrant Edge exact (FP32) | 4T/4C | 0.896 | 1.059 | 806 | 2.00 | 1.000 | 1.000 |
| 10% | ultrafine VerifiedStore (4T) | 4T/4C | 0.636 | 1.235 | 5,938 | 3.14 | 0.999 | 0.990 |
| 25% | Chroma 1.5 HNSW (where) | 4T/4C | 1462.289 | 1682.981 | 3 | 3.63 | 0.999 | 0.990 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.677 | 0.972 | 5,582 | 3.94 | 0.984 | 0.840 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.414 | 0.611 | 8,991 | 3.86 | 0.954 | 0.680 |
| 25% | FAISS IndexFlatIP + IDSelector | 4T/4C | 3.609 | 3.893 | 1,097 | 3.94 | 1.000 | 1.000 |
| 25% | LanceDB Flat (SQL prefilter) | auto/4C | 26.671 | 42.390 | 145 | 3.74 | 1.000 | 1.000 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 21.144 | 28.106 | 187 | 3.70 | 0.994 | 0.960 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 2.654 | 5.519 | 1,360 | 3.06 | 0.977 | 0.820 |
| 25% | Qdrant 1.20 exact=True (FP32) | srv/4C | 14.378 | 21.022 | 270 | 3.89 | 1.000 | 1.000 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.733 | 0.912 | 911 | 2.31 | 1.000 | 1.000 |
| 25% | Qdrant Edge exact (FP32) | 4T/4C | 2.503 | 3.404 | 320 | 2.09 | 1.000 | 1.000 |
| 25% | ultrafine VerifiedStore (4T) | 4T/4C | 1.213 | 3.066 | 2,999 | 3.11 | 0.998 | 0.980 |
| 50% | Chroma 1.5 HNSW (where) | 4T/4C | 1602.859 | 2019.389 | 3 | 3.63 | 0.998 | 0.980 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.695 | 1.002 | 5,403 | 3.90 | 0.992 | 0.920 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.423 | 0.631 | 8,648 | 3.77 | 0.981 | 0.870 |
| 50% | FAISS IndexFlatIP + IDSelector | 4T/4C | 7.393 | 7.681 | 534 | 3.94 | 1.000 | 1.000 |
| 50% | LanceDB Flat (SQL prefilter) | auto/4C | 50.456 | 70.979 | 78 | 3.81 | 1.000 | 1.000 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 18.943 | 25.643 | 207 | 3.64 | 0.995 | 0.950 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 3.141 | 5.918 | 1,166 | 3.26 | 0.994 | 0.940 |
| 50% | Qdrant 1.20 exact=True (FP32) | srv/4C | 21.552 | 30.657 | 184 | 3.93 | 1.000 | 1.000 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 1.011 | 1.323 | 722 | 2.31 | 0.999 | 0.990 |
| 50% | Qdrant Edge exact (FP32) | 4T/4C | 6.808 | 14.759 | 147 | 1.95 | 1.000 | 1.000 |
| 50% | ultrafine VerifiedStore (4T) | 4T/4C | 2.223 | 5.382 | 1,635 | 3.38 | 0.998 | 0.980 |
| 100% | Chroma 1.5 HNSW (where) | 4T/4C | 4.416 | 6.970 | 870 | 2.55 | 0.997 | 0.970 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 4T/4C | 0.643 | 0.915 | 5,943 | 3.96 | 0.998 | 0.980 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 4T/4C | 0.390 | 0.576 | 9,627 | 3.81 | 0.988 | 0.920 |
| 100% | FAISS IndexFlatIP + IDSelector | 4T/4C | 26.570 | 33.645 | 149 | 3.98 | 1.000 | 1.000 |
| 100% | LanceDB Flat (SQL prefilter) | auto/4C | 249.219 | 340.766 | 16 | 3.37 | 1.000 | 1.000 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | auto/4C | 11.652 | 16.767 | 339 | 3.48 | 0.998 | 0.980 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | srv/4C | 2.583 | 5.078 | 1,423 | 3.15 | 1.000 | 1.000 |
| 100% | Qdrant 1.20 exact=True (FP32) | srv/4C | 15.287 | 24.387 | 251 | 3.90 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T/4C | 0.700 | 21.770 | 1,367 | 2.58 | 0.999 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 4T/4C | 21.244 | 77.866 | 141 | 2.03 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T/4C | 4.036 | 11.226 | 912 | 3.54 | 1.000 | 1.000 |

#### Fresh-Process Open & RSS (median of runs; warm page cache unless Cache says purged)

| Corpus | Engine | Load ms | Load range | First Q ms | RSS Load MB | RSS Query MB | Anon MB | File MB | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | chromadb | 407.19 | 405.9–410.7 (n=3) | 315.73 | 61.6 | 676.4 | 707.8 | 30.2 | warm page cache |
| 100k_1536d | faiss_mmap | 20.70 | 20.5–21.9 (n=3) | 21.82 | 13.2 | 615.4 | 7.4 | 621.2 | warm page cache |
| 100k_1536d | faiss_ram | 241.05 | 240.2–247.2 (n=3) | 14.18 | 627.4 | 1.0 | 621.8 | 6.7 | warm page cache |
| 100k_1536d | lancedb | 597.82 | 595.8–599.5 (n=3) | 1477.97 | 119.1 | 802.0 | 826.9 | 94.2 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 20.20 | 19.8–20.3 (n=3) | 3.18 | 176.1 | 307.9 | 174.9 | 309.1 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 41.17 | 40.6–41.6 (n=3) | 3.09 | 189.8 | 292.0 | 187.8 | 293.9 | warm page cache |
| 100k_1536d | zvec_mmap | 27.77 | 27.3–29.6 (n=3) | 48.99 | 42.1 | 619.4 | 21.6 | 640.0 | warm page cache |
| 100k_1536d | zvec_ram | 28.80 | 28.8–29.0 (n=3) | 49.52 | 42.1 | 619.4 | 21.6 | 640.0 | warm page cache |
| 100k_384d | chromadb | 406.21 | 403.0–410.2 (n=3) | 128.59 | 61.7 | 215.6 | 247.0 | 30.3 | warm page cache |
| 100k_384d | faiss_mmap | 21.03 | 20.7–22.8 (n=3) | 6.30 | 13.2 | 154.2 | 7.1 | 160.4 | warm page cache |
| 100k_384d | faiss_ram | 84.01 | 82.9–84.8 (n=3) | 3.95 | 166.6 | 0.7 | 160.7 | 6.7 | warm page cache |
| 100k_384d | lancedb | 602.25 | 601.3–607.2 (n=3) | 105.15 | 119.1 | 500.0 | 524.8 | 94.4 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 9.46 | 9.3–9.5 (n=3) | 1.51 | 46.5 | 77.7 | 45.4 | 78.8 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 24.65 | 24.1–24.9 (n=3) | 1.35 | 60.2 | 78.3 | 58.3 | 80.2 | warm page cache |
| 100k_384d | zvec_mmap | 26.99 | 26.9–28.6 (n=3) | 15.12 | 42.1 | 158.3 | 21.5 | 178.9 | warm page cache |
| 100k_384d | zvec_ram | 28.57 | 28.2–28.6 (n=3) | 15.25 | 42.1 | 158.3 | 21.5 | 178.9 | warm page cache |
| 1M_128d_sift | faiss_mmap | 22.02 | 21.7–22.5 (n=3) | 26.41 | 13.2 | 516.5 | 10.9 | 518.8 | warm page cache |
| 1M_128d_sift | faiss_ram | 191.43 | 190.7–194.6 (n=3) | 19.99 | 525.0 | 4.6 | 522.9 | 6.7 | warm page cache |
| 1M_128d_sift | lancedb | 613.65 | 606.0–629.5 (n=3) | 1186.37 | 119.2 | 474.2 | 498.9 | 94.5 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 158.99 | 158.9–161.6 (n=3) | 3.31 | 291.8 | 266.5 | 290.0 | 268.3 | warm page cache |
| 1M_128d_sift | zvec_mmap | 45.45 | 44.9–45.5 (n=3) | 58.00 | 85.2 | 524.5 | 47.8 | 561.9 | warm page cache |
| 1M_128d_sift | zvec_ram | 44.92 | 44.7–45.2 (n=3) | 57.75 | 85.2 | 524.5 | 47.8 | 561.9 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 100.7 | 2.833 | 0.271 | 0.014 | 0.013 | 0.004 |
| ultrafine (every_op) | 101.7 | 3.241 | 0.274 | 1.073 | 1.043 | 0.975 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 8.45 | 10.07 | 117.6 |
| FAISS HNSW delete (full rebuild) | 1536.49 | 1536.49 | — |
| FAISS IndexIDMap2(FlatIP) delete | 5.29 | 5.38 | 189.6 |
| Qdrant 1.20 delete (gRPC) | 1.27 | 4.21 | 739.9 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.397 | 108.4 | 0.946 | 0.979 | 1.023 | 1.053 | 12.249 | 12.767 |
| every_op | 1.728 | 108.2 | 0.929 | 4.308 | 1.004 | 1.040 | 10.735 | 11.252 |
| group_commit | 1.795 | 107.2 | 0.939 | 3.298 | 1.006 | 1.050 | 10.734 | 11.220 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.055 | 0.072 | 17,340 |
| 31 | 32 | 2.6 | 6.2 | 0.052 | 0.087 | 18,491 |
| 32 | 32 | 2.6 | 6.4 | 0.052 | 0.079 | 18,556 |
| 33 | 64 | 4.4 | 6.6 | 0.061 | 0.087 | 15,562 |
| 384 | 384 | 22.4 | 76.8 | 0.204 | 0.236 | 4,838 |
| 385 | 416 | 24.2 | 77.0 | 0.228 | 0.293 | 4,338 |
| 1024 | 1024 | 58.4 | 204.8 | 0.599 | 0.649 | 1,660 |
| 1536 | 1536 | 87.2 | 307.2 | 1.139 | 1.243 | 880 |
| 3072 | 3072 | 173.6 | 614.4 | 2.553 | 2.840 | 392 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 3.113 | 3.319 | 320 |
| rust_search_mmr | 0.627 | 0.770 | 1,589 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 1.543 | 1.784 | 0.926 | 0.4041 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 8.49 | 3.441 | 3.856 | 0.981 | 0.4053 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 6.42 | 1.013 | 1.414 | 0.849 | 0.4012 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 6.42 | 5.074 | 5.546 | 0.978 | 0.4065 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.32 | 1.743 | 2.048 | 0.978 | 0.4075 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 2.32 | 1.065 | 1.362 | 0.978 | 0.4075 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 8.49 | 0.860 | 1.534 | 1.000 | 0.3478 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 6.42 | 0.624 | 1.027 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.32 | 0.373 | 0.602 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 1.131 | 1.235 | 0.973 | 0.7226 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.78 | 1.155 | 1.305 | 0.987 | 0.7204 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.64 | 0.380 | 0.457 | 0.980 | 0.7225 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.64 | 0.498 | 0.597 | 0.983 | 0.7182 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.27 | 0.349 | 0.431 | 0.997 | 0.7193 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 0.27 | 0.350 | 0.428 | 0.997 | 0.7193 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.78 | 0.665 | 4.408 | 1.000 | 0.7024 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.64 | 0.108 | 0.179 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.27 | 0.061 | 0.102 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-core InMemory (BF) | 22.52 | 23.81 | 44 | 1.000 | 1.12 |
| 1% | 1 | rig-lancedb Flat | 6.87 | 7.08 | 146 | 1.000 | 2.05 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 3.92 | 5.01 | 249 | 0.900 | 2.00 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.34 | 0.43 | 2,876 | 1.000 | 1.17 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.50 | 0.72 | 1,915 | 1.000 | 1.49 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.32 | 0.48 | 2,820 | 1.000 | 1.69 |
| 1% | 8 | rig-core InMemory (BF) | 14.79 | 28.43 | 243 | 1.000 | 406.73 |
| 1% | 8 | rig-lancedb Flat | 34.49 | 38.89 | 230 | 1.000 | 2.53 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 7.72 | 11.30 | 1,017 | 0.900 | 3.43 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.76 | 1.30 | 9,942 | 1.000 | 1.40 |
| 1% | 8 | rig-qdrant exact (FP32) | 1.27 | 3.10 | 5,733 | 1.000 | 2.00 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.84 | 1.65 | 8,440 | 1.000 | 1.35 |
| 10% | 1 | rig-core InMemory (BF) | 34.00 | 38.20 | 29 | 1.000 | 1.12 |
| 10% | 1 | rig-lancedb Flat | 8.05 | 10.24 | 123 | 1.000 | 2.03 |
| 10% | 1 | rig-lancedb IVF_HNSW_SQ | 6.59 | 7.83 | 152 | 0.950 | 2.24 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.80 | 0.95 | 1,247 | 0.980 | 1.57 |
| 10% | 1 | rig-qdrant exact (FP32) | 3.82 | 4.43 | 270 | 1.000 | 1.91 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.41 | 0.54 | 2,351 | 0.990 | 1.29 |
| 10% | 8 | rig-core InMemory (BF) | 26.90 | 34.61 | 139 | 1.000 | 695.97 |
| 10% | 8 | rig-lancedb Flat | 47.26 | 57.33 | 168 | 1.000 | 2.25 |
| 10% | 8 | rig-lancedb IVF_HNSW_SQ | 16.54 | 28.36 | 466 | 0.950 | 5.86 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.62 | 3.73 | 4,407 | 0.980 | 1.95 |
| 10% | 8 | rig-qdrant exact (FP32) | 7.60 | 11.97 | 1,027 | 1.000 | 4.57 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 1.97 | 3.71 | 3,764 | 0.990 | 1.66 |
| none | 1 | rig-core InMemory (BF) | 87.01 | 87.79 | 11 | 1.000 | 1.12 |
| none | 1 | rig-lancedb Flat | 120.52 | 132.80 | 8 | 1.000 | 12.67 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 4.52 | 21.56 | 179 | 0.820 | 2.00 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.91 | 1.06 | 1,065 | 0.990 | 1.80 |
| none | 1 | rig-qdrant exact (FP32) | 13.84 | 14.07 | 72 | 1.000 | 1.80 |
| none | 1 | rig-ultrafine (mmap, coal) | 1.15 | 1.29 | 866 | 1.000 | 2.28 |
| none | 8 | rig-core InMemory (BF) | 83.87 | 84.75 | 48 | 1.000 | 2095.36 |
| none | 8 | rig-lancedb Flat | 406.47 | 598.55 | 19 | 1.000 | 113.97 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 9.08 | 13.41 | 870 | 0.820 | 4.67 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 2.02 | 3.98 | 3,776 | 0.990 | 1.79 |
| none | 8 | rig-qdrant exact (FP32) | 28.77 | 43.41 | 278 | 1.000 | 3.68 |
| none | 8 | rig-ultrafine (mmap, coal) | 4.59 | 6.06 | 1,709 | 1.000 | 2.62 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 1.10 | 1.24 | 1.10 | 902.2 | 80.2 | 1.000 |
| arxiv768_100k | 8 | 3.67 | 3.86 | 0.46 | 2167.1 | 24.0 | 1.000 |
| arxiv768_1m | 1 | 9.87 | 10.32 | 9.87 | 101.0 | 89.1 | 1.000 |
| arxiv768_1m | 8 | 28.02 | 28.55 | 3.50 | 285.2 | 31.4 | 1.000 |

### Core Budget: `t8`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 307.2 | 0.08 | 3.845 | 5.617 | 257 | 7.78 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 384.0 | 7.01 | 0.366 | 0.453 | 2,721 | 5.45 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 384.0 | 7.01 | 0.348 | 0.436 | 2,864 | 5.42 | 0.9430 | 0.480 | 0.480 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 8T | 384.0 | 7.01 | 3.644 | 3.738 | 274 | 4.18 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.34 | 0.625 | 0.851 | 1,562 | 6.40 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 87.6 | 0.78 | 0.648 | 0.846 | 1,504 | 6.22 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 0.785 | 0.938 | 1,265 | 2.15 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 0.737 | 0.851 | 1,350 | 2.17 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 5.509 | 5.633 | 181 | 2.70 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| pgvector exact (seq scan) | srv | 307.2 | 1.71 | 24.251 | 24.655 | 41 | 0.82 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.76 | 35.773 | 37.735 | 28 | 7.80 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 89.79 | 0.558 | 0.760 | 1,783 | 5.69 | 0.9965 | 0.970 | 0.965 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 3840.0 | 89.79 | 0.539 | 0.739 | 1,850 | 5.68 | 0.9335 | 0.460 | 0.460 | No (ANN+INT8) |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 880.0 | 3.88 | 5.598 | 6.567 | 177 | 7.57 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 1.097 | 1.355 | 910 | 2.07 | 0.9940 | 0.960 | 0.950 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 1.069 | 1.600 | 925 | 2.04 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 614.4 | 0.15 | 7.244 | 8.339 | 137 | 7.84 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 768.0 | 14.62 | 1.066 | 1.382 | 951 | 5.82 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 768.0 | 14.62 | 1.041 | 1.311 | 974 | 5.80 | 0.9840 | 0.840 | 0.840 | No (ANN+INT8) |
| Qdrant Edge exact (FP32) | 8T | 768.0 | 14.62 | 7.167 | 7.238 | 140 | 4.14 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.73 | 1.198 | 1.472 | 828 | 7.30 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 174.0 | 1.47 | 1.227 | 1.617 | 801 | 7.03 | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 1.627 | 1.946 | 625 | 2.27 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 1.559 | 1.874 | 651 | 2.21 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 13.912 | 14.119 | 72 | 1.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.78 | 34.890 | 37.538 | 29 | 7.86 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 97.87 | 1.335 | 1.760 | 761 | 5.95 | 0.9955 | 0.970 | 0.965 | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 3840.0 | 97.87 | 1.311 | 1.738 | 779 | 5.96 | 0.9820 | 0.835 | 0.830 | No (ANN+INT8) |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 872.0 | 3.92 | 5.908 | 6.463 | 169 | 7.63 | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 1.861 | 2.307 | 547 | 2.30 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 1.841 | 2.303 | 556 | 2.28 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 8.0 | 0.00 | 0.267 | 0.284 | 3,756 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Qdrant Edge exact (FP32) | 8T | 10.0 | 0.10 | 0.283 | 0.310 | 3,536 | 1.20 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 2.3 | 0.01 | 0.086 | 0.116 | 11,466 | 1.01 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 2.3 | 0.03 | 0.096 | 0.127 | 10,318 | 0.99 | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |
| Qdrant 1.20 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.524 | 0.609 | 1,910 | 1.53 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| pgvector exact (seq scan) | srv | 8.0 | 0.05 | 1.151 | 1.194 | 867 | 1.02 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 8T | 512.0 | 0.12 | 10.484 | 13.044 | 95 | 7.73 | 1.0000 | 1.000 | — | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 640.0 | 26.09 | 0.272 | 0.331 | 3,715 | 5.71 | 0.9996 | 0.998 | — | No (heuristic) |
| Qdrant Edge HNSW+INT8 (rescore=False) | 8T | 640.0 | 26.09 | 0.264 | 0.320 | 3,823 | 5.67 | 0.9704 | 0.728 | — | No (ANN+INT8) |
| ultrafine VerifiedStore (l2, mmap) | 8T | 156.0 | 2.44 | 1.351 | 1.574 | 730 | 7.18 | 0.9998 | 0.998 | — | YES (Lean 0-ax) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 0.690 | 0.801 | 1,452 | 2.06 | 0.9988 | 0.996 | — | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 0.662 | 0.800 | 1,492 | 2.03 | 0.9692 | 0.708 | — | No (ANN+INT8) |

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 524.7 | 0.32 | 0.573 | 1.079 | 1,656 | — | 0.9800 | 0.870 | 0.870 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.32 | 2.020 | 5.264 | 458 | — | 0.9960 | 0.970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.43 | 0.230 | 0.301 | 4,282 | — | 0.9560 | 0.720 | 0.720 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.43 | 0.669 | 0.791 | 1,469 | — | 0.9730 | 0.800 | 0.800 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.32 | 0.256 | 0.393 | 3,772 | — | 0.9620 | 0.690 | 0.690 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.32 | 0.754 | 1.602 | 1,243 | — | 0.9780 | 0.790 | 0.790 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.32 | 0.156 | 0.256 | 6,132 | — | 0.9240 | 0.540 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.32 | 0.210 | 0.363 | 4,454 | — | 0.9640 | 0.700 | 0.700 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.34 | 3.651 | 3.761 | 275 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.34 | 0.622 | 0.747 | 1,593 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.75 | 1.203 | 1.927 | 821 | — | 0.9525 | 0.725 | 0.720 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.75 | 14.696 | 30.198 | 64 | — | 0.9935 | 0.940 | 0.935 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 15.24 | 0.764 | 0.859 | 1,306 | — | 0.9245 | 0.565 | 0.570 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 15.24 | 6.665 | 7.847 | 148 | — | 0.9595 | 0.700 | 0.705 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 5.17 | 0.775 | 0.994 | 1,282 | — | 0.9375 | 0.590 | 0.595 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 5.17 | 6.610 | 11.576 | 145 | — | 0.9725 | 0.740 | 0.745 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.83 | 0.306 | 0.502 | 3,207 | — | 0.9060 | 0.485 | 0.490 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.83 | 0.433 | 0.682 | 2,264 | — | 0.9375 | 0.590 | 0.595 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 5.01 | 35.090 | 35.891 | 28 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 880.0 | 5.01 | 5.597 | 6.256 | 177 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.55 | 0.864 | 1.503 | 1,154 | — | 0.9690 | 0.770 | 0.770 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.55 | 3.423 | 7.427 | 276 | — | 0.9970 | 0.970 | 0.970 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 4.05 | 0.531 | 0.672 | 1,863 | — | 0.9500 | 0.630 | 0.630 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 4.05 | 1.012 | 1.460 | 946 | — | 0.9770 | 0.770 | 0.770 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.56 | 0.412 | 0.596 | 2,387 | — | 0.9620 | 0.700 | 0.700 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.56 | 1.228 | 2.351 | 784 | — | 0.9880 | 0.880 | 0.880 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.57 | 0.241 | 0.380 | 4,078 | — | 0.9230 | 0.540 | 0.540 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.57 | 0.330 | 0.510 | 2,998 | — | 0.9590 | 0.700 | 0.700 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.73 | 7.361 | 7.495 | 136 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.73 | 1.158 | 1.452 | 857 | — | 1.0000 | 1.000 | 1.000 | YES (Lean 0-ax) |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.70 | 1.433 | 2.344 | 668 | — | 0.9385 | 0.645 | 0.645 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.70 | 13.860 | 24.384 | 70 | — | 0.9980 | 0.980 | 0.975 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.74 | 1.211 | 1.427 | 816 | — | 0.9200 | 0.505 | 0.505 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.74 | 4.850 | 6.984 | 198 | — | 0.9800 | 0.810 | 0.815 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.90 | 1.014 | 1.284 | 970 | — | 0.9350 | 0.610 | 0.610 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.90 | 5.723 | 8.992 | 172 | — | 0.9910 | 0.910 | 0.905 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.99 | 0.381 | 0.596 | 2,612 | — | 0.8875 | 0.460 | 0.460 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.99 | 0.527 | 0.871 | 1,839 | — | 0.9330 | 0.615 | 0.615 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 872.0 | 3.89 | 35.886 | 38.183 | 28 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 872.0 | 3.89 | 6.009 | 6.828 | 165 | — | 0.9995 | 0.995 | 1.000 | YES (Lean 0-ax) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.103 | 0.164 | 9,567 | — | 0.9910 | 0.930 | 0.920 | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.169 | 0.280 | 5,879 | — | 0.9983 | 0.983 | 0.973 | Prob (ADSampling) |
| PDX IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.058 | 0.077 | 16,924 | — | 0.9487 | 0.550 | 0.553 | No (SAQ4) |
| PDX IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.083 | 0.106 | 11,734 | — | 0.9530 | 0.570 | 0.573 | No (SAQ4) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.052 | 0.077 | 19,210 | — | 0.9760 | 0.780 | 0.780 | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.078 | 0.122 | 12,551 | — | 0.9830 | 0.830 | 0.830 | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.035 | 0.055 | 28,056 | — | 0.9367 | 0.600 | 0.603 | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.052 | 0.079 | 19,146 | — | 0.9517 | 0.657 | 0.660 | No (IVF2-SQ8) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.085 | 0.117 | 11,626 | — | 0.9990 | 0.990 | 1.000 | YES (Lean 0-ax) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PDX IVF-F32 (nprobe=64) | 1T | 695.1 | 1.31 | 0.435 | 0.570 | 2,326 | — | 0.9574 | 0.720 | — | No (IVF+ADSampling) |
| PDX IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.31 | 8.043 | 11.412 | 121 | — | 0.9982 | 0.988 | — | Prob (ADSampling) |
| PDX IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.35 | 0.213 | 0.254 | 4,741 | — | 0.9354 | 0.520 | — | No (IVF-SQ8) |
| PDX IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.35 | 3.377 | 4.485 | 290 | — | 0.9686 | 0.696 | — | No (SQ8+ADSampling) |
| PDX IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.34 | 0.117 | 0.148 | 8,540 | — | 0.8806 | 0.358 | — | No (IVF2-SQ8) |
| PDX IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.34 | 0.179 | 0.229 | 5,658 | — | 0.9356 | 0.522 | — | No (IVF2-SQ8) |
| ultrafine VerifiedStore (ord, mmap) | 1T | 156.0 | 2.38 | 8.819 | 9.043 | 115 | — | 0.9992 | 0.998 | — | YES (Lean 0-ax) |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ultrafine VerifiedStore (ord, mmap) | 8T | 156.0 | 2.38 | 1.383 | 1.661 | 714 | — | 0.9992 | 0.998 | — | YES (Lean 0-ax) |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.333 | 0.351 | 0.332 | 3,014 | 1.01 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.095 | 0.140 | 0.099 | 10,139 | 4.31 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.114 | 0.152 | 0.115 | 8,667 | 4.21 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.579 | 0.668 | 0.580 | 1,723 | 1.39 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.615 | 0.718 | 0.620 | 1,613 | 1.43 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.257 | 0.296 | 0.258 | 3,879 | 1.01 | 0.990 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 0.354 | 0.403 | 0.044 | 22,498 | 7.91 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 10.683 | 11.821 | 0.042 | 23,881 | 7.44 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 0.819 | 0.978 | 0.103 | 9,687 | 7.23 | 0.080 |
| FAISS HNSW efS128 | 256 | native | 20.896 | 22.322 | 0.082 | 12,157 | 7.60 | 0.080 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.358 | 0.413 | 0.045 | 22,215 | 3.23 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 8.555 | 8.741 | 0.033 | 29,860 | 2.74 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 0.382 | 0.449 | 0.048 | 20,722 | 3.05 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 9.318 | 9.546 | 0.036 | 27,460 | 2.55 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.105 | 3.828 | 0.391 | 2,560 | 1.22 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 81.105 | 114.917 | 0.335 | 2,989 | 1.24 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 3.190 | 3.914 | 0.401 | 2,492 | 1.26 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 82.800 | 113.959 | 0.337 | 2,970 | 1.27 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.542 | 0.599 | 0.068 | 14,782 | 2.19 | 0.990 |
| ultrafine VerifiedStore (mmap) | 256 | native | 8.628 | 8.782 | 0.034 | 29,666 | 4.23 | 0.990 |
| zvec Flat (FP32) | 8 | thread_pool | 3.413 | 3.563 | 0.426 | 2,345 | 6.52 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 100.998 | 101.496 | 0.395 | 2,534 | 7.17 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.700 | 0.826 | 0.088 | 11,358 | 3.78 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 17.440 | 18.624 | 0.068 | 14,621 | 4.55 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 0.339 | 0.852 | 0.049 | 20,580 | 7.16 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.687 | 1.435 | 0.094 | 10,655 | 7.28 | 0.080 |
| PDX IVF F32 all probes | 1 x8 callers | none | 0.346 | 42.661 | 0.356 | 2,806 | 1.01 | 0.990 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 0.263 | 36.966 | 0.269 | 3,721 | 1.01 | 0.850 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 0.104 | 0.139 | 0.180 | 5,553 | 3.78 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 0.114 | 0.148 | 0.188 | 5,316 | 3.82 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.647 | 11.507 | 0.428 | 2,338 | 2.51 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 2.754 | 11.087 | 0.435 | 2,299 | 2.70 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 0.430 | 0.740 | 0.058 | 17,104 | 6.71 | 0.990 |
| zvec Flat (FP32) | 1 x8 callers | none | 3.073 | 3.635 | 0.387 | 2,586 | 7.26 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.462 | 1.085 | 0.066 | 15,199 | 4.79 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.268 | 0.280 | 0.268 | 3,735 | 0.99 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.134 | 0.160 | 0.136 | 7,361 | 3.36 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.161 | 0.181 | 0.162 | 6,186 | 3.02 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.558 | 0.656 | 0.564 | 1,774 | 1.34 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 0.560 | 0.638 | 0.565 | 1,770 | 1.41 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.069 | 0.094 | 0.070 | 14,209 | 1.01 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 0.292 | 0.832 | 0.038 | 26,421 | 7.78 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 9.061 | 9.486 | 0.035 | 28,224 | 7.29 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 0.819 | 0.969 | 0.103 | 9,707 | 7.25 | 0.110 |
| FAISS HNSW efS128 | 256 | native | 20.928 | 21.981 | 0.082 | 12,192 | 7.60 | 0.110 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.574 | 0.636 | 0.072 | 13,840 | 1.63 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 15.930 | 16.101 | 0.062 | 16,051 | 1.17 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 0.802 | 0.858 | 0.101 | 9,946 | 1.46 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 23.064 | 23.449 | 0.090 | 11,096 | 1.08 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.105 | 3.874 | 0.406 | 2,463 | 1.18 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 82.501 | 118.329 | 0.352 | 2,838 | 1.20 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 3.178 | 3.915 | 0.400 | 2,498 | 1.20 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 81.283 | 112.762 | 0.333 | 3,002 | 1.20 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.290 | 0.362 | 0.039 | 25,383 | 3.93 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 7.661 | 8.474 | 0.030 | 33,175 | 3.94 | 1.000 |
| zvec Flat (FP32) | 8 | thread_pool | 3.355 | 3.487 | 0.420 | 2,382 | 6.39 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 101.855 | 102.610 | 0.398 | 2,513 | 7.10 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.673 | 0.787 | 0.089 | 11,191 | 3.59 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 16.607 | 37.590 | 0.069 | 14,589 | 4.30 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 0.278 | 0.661 | 0.039 | 25,902 | 7.30 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.686 | 1.444 | 0.094 | 10,661 | 7.31 | 0.110 |
| PDX IVF F32 all probes | 1 x8 callers | none | 0.333 | 43.316 | 0.343 | 2,918 | 1.01 | 1.000 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 0.266 | 37.080 | 0.271 | 3,685 | 1.01 | 0.920 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 0.140 | 0.158 | 0.205 | 4,867 | 3.04 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 0.166 | 0.185 | 0.231 | 4,328 | 2.79 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.620 | 11.306 | 0.421 | 2,373 | 2.42 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 2.637 | 11.268 | 0.425 | 2,351 | 2.45 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 0.190 | 0.390 | 0.025 | 39,439 | 3.69 | 1.000 |
| zvec Flat (FP32) | 1 x8 callers | none | 3.123 | 3.662 | 0.396 | 2,524 | 7.13 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.442 | 1.041 | 0.063 | 15,877 | 4.77 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.828 | 3.900 | 3.842 | 260 | 7.92 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.588 | 0.723 | 0.589 | 1,697 | 4.06 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 3.656 | 3.737 | 3.659 | 273 | 4.19 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.136 | 1.330 | 1.139 | 878 | 2.01 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 5.719 | 5.946 | 5.728 | 175 | 2.55 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.657 | 0.837 | 0.670 | 1,493 | 6.32 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 5.073 | 8.172 | 0.654 | 1,530 | 7.70 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 67.758 | 67.847 | 0.265 | 3,777 | 7.90 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 0.816 | 0.962 | 0.103 | 9,737 | 7.23 | 0.980 |
| FAISS HNSW efS128 | 256 | native | 20.829 | 22.357 | 0.082 | 12,208 | 7.60 | 0.980 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 4.016 | 4.399 | 0.504 | 1,985 | 3.78 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 121.717 | 122.629 | 0.476 | 2,101 | 3.72 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 18.832 | 18.983 | 2.355 | 425 | 3.99 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 521.178 | 521.533 | 2.035 | 491 | 3.96 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 7.417 | 7.897 | 0.923 | 1,083 | 1.98 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 123.583 | 156.828 | 0.515 | 1,943 | 3.32 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 30.575 | 31.159 | 3.825 | 261 | 2.54 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 371.377 | 373.447 | 1.451 | 689 | 6.18 | 1.000 |
| USearch HNSW f32 efS128 | 8 | native | 2.021 | 2.625 | 0.254 | 3,931 | 5.59 | 0.950 |
| USearch HNSW f32 efS128 | 256 | native | 46.484 | 47.509 | 0.181 | 5,526 | 7.54 | 0.950 |
| ultrafine VerifiedStore (mmap) | 8 | native | 2.101 | 2.605 | 0.266 | 3,754 | 6.32 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 47.627 | 74.817 | 0.196 | 5,097 | 6.46 | 1.000 |
| zvec Flat (FP32) | 8 | thread_pool | 15.418 | 20.727 | 1.956 | 511 | 7.54 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 507.432 | 510.064 | 1.982 | 504 | 7.65 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.714 | 0.855 | 0.090 | 11,166 | 4.43 | 0.950 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 18.385 | 40.986 | 0.076 | 13,232 | 5.00 | 0.950 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 26.392 | 53.234 | 3.464 | 289 | 7.70 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.683 | 1.602 | 0.093 | 10,719 | 7.26 | 0.980 |
| PDX IVF F32 all probes | 1 x8 callers | none | 2.363 | 125.236 | 2.226 | 449 | 1.01 | 0.970 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 0.760 | 67.422 | 0.781 | 1,281 | 1.01 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 0.597 | 55.652 | 0.625 | 1,601 | 4.08 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 3.773 | 319.417 | 3.739 | 267 | 4.18 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.597 | 8.356 | 0.490 | 2,040 | 5.01 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 15.882 | 23.836 | 2.027 | 493 | 7.86 | 1.000 |
| USearch HNSW f32 efS128 | 1 x8 callers | none | 11.561 | 13.407 | 1.451 | 689 | 1.04 | 0.950 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 2.937 | 20.516 | 0.535 | 1,870 | 7.37 | 1.000 |
| zvec Flat (FP32) | 1 x8 callers | none | 15.559 | 19.413 | 1.978 | 505 | 7.74 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.403 | 0.827 | 0.055 | 18,087 | 6.47 | 0.950 |

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.777 | 4.123 | 3.798 | 263 | 1.00 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.330 | 0.380 | 0.330 | 3,031 | 4.26 | 1.000 |
| Qdrant Edge exact (FP32) | 1 | none | 0.579 | 0.818 | 0.595 | 1,681 | 4.15 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.235 | 1.408 | 1.236 | 809 | 1.61 | 0.999 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.496 | 1.779 | 1.497 | 668 | 2.05 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.768 | 1.085 | 0.787 | 1,271 | 5.56 | 0.995 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 3.091 | 3.381 | 0.389 | 2,569 | 7.95 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 98.163 | 112.564 | 0.391 | 2,561 | 7.83 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.228 | 1.732 | 0.155 | 6,464 | 6.61 | 0.046 |
| FAISS HNSW efS128 | 256 | native | 29.168 | 31.027 | 0.115 | 8,686 | 7.57 | 0.046 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 1.530 | 1.680 | 0.193 | 5,189 | 3.85 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 42.600 | 42.714 | 0.166 | 6,014 | 3.65 | 1.000 |
| Qdrant Edge exact (FP32) | 8 | native | 2.689 | 3.045 | 0.338 | 2,956 | 3.74 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 61.965 | 62.021 | 0.242 | 4,132 | 3.64 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.530 | 6.200 | 0.694 | 1,442 | 1.65 | 0.999 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 108.741 | 156.469 | 0.470 | 2,126 | 2.13 | 0.999 |
| Qdrant exact (FP32, gRPC) | 8 | native | 7.111 | 7.981 | 0.891 | 1,122 | 1.93 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 118.518 | 164.684 | 0.508 | 1,969 | 2.71 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.239 | 1.667 | 0.158 | 6,325 | 4.98 | 0.995 |
| ultrafine VerifiedStore (mmap) | 256 | native | 17.058 | 17.375 | 0.067 | 14,982 | 4.52 | 0.995 |
| zvec Flat (FP32) | 8 | thread_pool | 38.506 | 39.011 | 4.813 | 208 | 7.11 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 1220.700 | 1221.587 | 4.768 | 210 | 7.17 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.664 | 2.603 | 0.233 | 4,295 | 5.19 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 60.447 | 96.451 | 0.253 | 3,948 | 4.81 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 3.451 | 4.024 | 0.440 | 2,273 | 7.49 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.914 | 1.897 | 0.128 | 7,789 | 7.14 | 0.046 |
| PDX IVF F32 all probes | 1 x8 callers | none | 3.875 | 132.623 | 3.009 | 332 | 1.01 | 0.966 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 2.484 | 160.647 | 2.400 | 417 | 1.01 | 0.824 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 0.333 | 0.386 | 0.412 | 2,424 | 4.06 | 1.000 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 0.606 | 0.821 | 0.705 | 1,419 | 4.01 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.484 | 8.790 | 0.486 | 2,056 | 4.49 | 0.999 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 4.574 | 9.748 | 0.617 | 1,620 | 5.71 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 4.294 | 10.824 | 0.577 | 1,734 | 7.26 | 0.995 |
| zvec Flat (FP32) | 1 x8 callers | none | 38.166 | 41.029 | 4.779 | 209 | 7.16 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.555 | 3.665 | 0.225 | 4,447 | 5.30 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 2.675 | 2.760 | 2.677 | 374 | 1.00 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.642 | 0.763 | 0.639 | 1,566 | 1.61 | 0.997 |
| Qdrant Edge exact (FP32) | 1 | none | 1.212 | 1.381 | 1.221 | 819 | 1.31 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.196 | 1.333 | 1.196 | 836 | 1.44 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.161 | 1.291 | 1.165 | 858 | 1.65 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.174 | 0.222 | 0.175 | 5,716 | 3.21 | 0.997 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 2.799 | 2.927 | 0.351 | 2,852 | 7.82 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 85.082 | 85.842 | 0.332 | 3,011 | 7.66 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.219 | 1.523 | 0.152 | 6,566 | 6.69 | 0.039 |
| FAISS HNSW efS128 | 256 | native | 28.868 | 30.990 | 0.114 | 8,777 | 7.61 | 0.039 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 4.499 | 4.805 | 0.561 | 1,782 | 1.11 | 0.997 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 141.843 | 144.094 | 0.554 | 1,803 | 1.04 | 0.997 |
| Qdrant Edge exact (FP32) | 8 | native | 7.759 | 7.930 | 0.971 | 1,030 | 1.07 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 210.713 | 210.886 | 0.823 | 1,215 | 1.02 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.516 | 6.613 | 0.692 | 1,445 | 1.45 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 102.735 | 146.696 | 0.425 | 2,353 | 2.08 | 1.000 |
| Qdrant exact (FP32, gRPC) | 8 | native | 6.953 | 7.952 | 0.872 | 1,147 | 1.59 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 113.303 | 156.628 | 0.466 | 2,146 | 2.52 | 1.000 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.662 | 0.780 | 0.090 | 11,168 | 4.12 | 0.997 |
| ultrafine VerifiedStore (mmap) | 256 | native | 15.494 | 15.743 | 0.060 | 16,531 | 4.64 | 0.997 |
| zvec Flat (FP32) | 8 | thread_pool | 37.436 | 37.730 | 4.678 | 214 | 7.12 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 1182.320 | 1183.957 | 4.609 | 217 | 7.15 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.603 | 2.494 | 0.225 | 4,447 | 5.26 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 58.358 | 62.074 | 0.226 | 4,430 | 5.17 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 2.643 | 2.970 | 0.337 | 2,966 | 7.85 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.907 | 1.835 | 0.126 | 7,909 | 7.24 | 0.039 |
| PDX IVF F32 all probes | 1 x8 callers | none | 3.564 | 110.522 | 2.880 | 347 | 1.01 | 0.965 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 2.412 | 148.542 | 2.323 | 431 | 1.01 | 0.812 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 0.659 | 0.777 | 0.730 | 1,370 | 1.61 | 0.997 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 1.254 | 1.447 | 1.335 | 749 | 1.32 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.338 | 8.438 | 0.471 | 2,125 | 4.11 | 1.000 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 3.432 | 8.573 | 0.480 | 2,083 | 4.42 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 0.519 | 1.444 | 0.073 | 13,673 | 6.51 | 0.997 |
| zvec Flat (FP32) | 1 x8 callers | none | 36.778 | 39.221 | 4.593 | 218 | 7.16 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.512 | 3.447 | 0.219 | 4,575 | 5.36 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 35.090 | 36.202 | 35.124 | 28 | 7.84 | 1.000 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 1.165 | 1.304 | 1.150 | 870 | 5.67 | 0.990 |
| Qdrant Edge exact (FP32) | 1 | none | 35.450 | 35.946 | 35.439 | 28 | 4.13 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.731 | 1.910 | 1.723 | 580 | 2.27 | 0.991 |
| Qdrant exact (FP32, gRPC) | 1 | none | 52.505 | 53.537 | 52.624 | 19 | 2.63 | 1.000 |
| ultrafine VerifiedStore (mmap) | 1 | none | 5.626 | 6.362 | 5.676 | 176 | 7.53 | 0.993 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 46.813 | 48.364 | 5.861 | 171 | 7.90 | 1.000 |
| FAISS Flat (exact FP32) | 256 | native | 671.548 | 671.847 | 2.623 | 381 | 7.95 | 1.000 |
| FAISS HNSW efS128 | 8 | native | 1.204 | 1.565 | 0.151 | 6,614 | 6.66 | 0.927 |
| FAISS HNSW efS128 | 256 | native | 28.763 | 29.258 | 0.112 | 8,966 | 7.62 | 0.927 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 8.288 | 8.840 | 1.034 | 967 | 5.70 | 0.990 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 254.758 | 255.983 | 0.995 | 1,005 | 5.77 | 0.990 |
| Qdrant Edge exact (FP32) | 8 | native | 186.104 | 188.887 | 23.337 | 43 | 4.03 | 1.000 |
| Qdrant Edge exact (FP32) | 256 | native | 5189.279 | 5200.420 | 20.273 | 49 | 3.99 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 11.444 | 12.111 | 1.429 | 700 | 2.37 | 0.991 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 179.224 | 185.937 | 0.703 | 1,423 | 4.65 | 0.991 |
| Qdrant exact (FP32, gRPC) | 8 | native | 289.971 | 291.344 | 36.254 | 28 | 2.63 | 1.000 |
| Qdrant exact (FP32, gRPC) | 256 | native | 3123.834 | 3127.012 | 12.201 | 82 | 7.34 | 1.000 |
| USearch HNSW f32 efS128 | 8 | native | 3.031 | 4.703 | 0.384 | 2,603 | 5.38 | 0.937 |
| USearch HNSW f32 efS128 | 256 | native | 68.768 | 71.452 | 0.269 | 3,715 | 7.41 | 0.937 |
| ultrafine VerifiedStore (mmap) | 8 | native | 14.966 | 15.814 | 1.876 | 533 | 7.59 | 0.993 |
| ultrafine VerifiedStore (mmap) | 256 | native | 356.178 | 358.175 | 1.393 | 718 | 7.66 | 0.993 |
| zvec Flat (FP32) | 8 | thread_pool | 150.536 | 171.482 | 18.927 | 53 | 7.89 | 1.000 |
| zvec Flat (FP32) | 256 | thread_pool | 5113.114 | 5183.201 | 19.908 | 50 | 7.80 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.924 | 1.241 | 0.117 | 8,527 | 4.86 | 0.943 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 22.811 | 57.550 | 0.098 | 10,242 | 5.62 | 0.943 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 275.002 | 338.986 | 34.315 | 29 | 7.98 | 1.000 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.902 | 2.177 | 0.125 | 8,031 | 7.24 | 0.927 |
| PDX IVF F32 all probes | 1 x8 callers | none | 95.207 | 489.532 | 15.946 | 63 | 1.01 | 0.962 |
| PDX IVF SQ8 all probes | 1 x8 callers | none | 40.634 | 211.382 | 6.691 | 149 | 1.01 | 0.790 |
| Qdrant Edge HNSW+INT8 3x | 1 x8 callers | none | 1.197 | 82.165 | 1.207 | 829 | 5.67 | 0.990 |
| Qdrant Edge exact (FP32) | 1 x8 callers | none | 249.415 | 1049.102 | 35.980 | 28 | 4.15 | 1.000 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 5.241 | 11.025 | 0.700 | 1,428 | 5.93 | 0.991 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 150.883 | 157.865 | 18.903 | 53 | 7.99 | 1.000 |
| USearch HNSW f32 efS128 | 1 x8 callers | none | 17.040 | 20.845 | 2.134 | 469 | 1.04 | 0.937 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 17.348 | 475.286 | 5.416 | 185 | 7.80 | 0.993 |
| zvec Flat (FP32) | 1 x8 callers | none | 152.819 | 188.955 | 19.569 | 51 | 7.87 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.552 | 1.066 | 0.074 | 13,567 | 7.19 | 0.943 |

#### Filtered Search (Selectivity Sweep)

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS IndexFlatIP + IDSelector | 8T | 0.380 | 2,628 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB Flat (prefilter=True) | auto | 10.256 | 98 | 3.34 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.631 | 275 | 2.13 | 0.004 | 0.000 | — | 0.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.371 | 297 | 2.20 | 0.950 | 0.690 | — | 0.0 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.591 | 1,691 | 1.40 | 1.000 | 1.000 | — | 30.0 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.606 | 1,650 | 1.49 | 1.000 | 1.000 | — | 987.0 |
| 1% | ultrafine_vec.search_filtered (ord) | 8T | 0.283 | 3,534 | 1.01 | 1.000 | 1.000 | — | 36.8 |
| 5% | FAISS IndexFlatIP + IDSelector | 8T | 1.253 | 798 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB Flat (prefilter=True) | auto | 40.328 | 25 | 3.87 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.750 | 267 | 2.12 | 0.048 | 0.000 | — | 0.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.493 | 286 | 2.26 | 0.940 | 0.590 | — | 0.0 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.741 | 1,350 | 1.65 | 1.000 | 1.000 | — | 30.0 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 0.999 | 1,001 | 1.84 | 1.000 | 1.000 | — | 5110.0 |
| 5% | ultrafine_vec.search_filtered (ord) | 8T | 1.360 | 735 | 1.00 | 1.000 | 1.000 | — | 41.7 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T | 2.705 | 370 | 1.02 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB Flat (prefilter=True) | auto | 69.432 | 14 | 4.02 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.803 | 263 | 2.10 | 0.096 | 0.000 | — | 0.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.470 | 288 | 2.27 | 0.923 | 0.520 | — | 0.0 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.852 | 1,173 | 1.79 | 0.998 | 0.980 | — | 30.0 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 1.727 | 579 | 2.10 | 1.000 | 1.000 | — | 10127.0 |
| 10% | ultrafine_vec.search_filtered (ord) | 8T | 0.516 | 1,938 | 6.18 | 1.000 | 1.000 | — | 40.3 |
| 25% | FAISS IndexFlatIP + IDSelector | 8T | 6.983 | 143 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB Flat (prefilter=True) | auto | 116.048 | 9 | 4.26 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 3.864 | 259 | 2.09 | 0.262 | 0.000 | — | 0.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.791 | 264 | 2.25 | 0.900 | 0.400 | — | 0.0 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 0.967 | 1,034 | 1.83 | 0.997 | 0.970 | — | 30.0 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 3.362 | 297 | 2.43 | 1.000 | 1.000 | — | 25109.0 |
| 25% | ultrafine_vec.search_filtered (ord) | 8T | 0.660 | 1,516 | 5.97 | 0.997 | 0.970 | — | 38.5 |
| 50% | FAISS IndexFlatIP + IDSelector | 8T | 12.706 | 79 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB Flat (prefilter=True) | auto | 105.343 | 9 | 4.51 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto | 4.067 | 246 | 2.10 | 0.508 | 0.000 | — | 0.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.569 | 219 | 2.17 | 0.883 | 0.360 | — | 0.0 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv | 1.050 | 952 | 1.89 | 0.999 | 0.990 | — | 30.0 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv | 6.255 | 160 | 2.72 | 1.000 | 1.000 | — | 50059.0 |
| 50% | ultrafine_vec.search_filtered (ord) | 8T | 0.701 | 1,427 | 5.93 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 8 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | FAISS HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.098 | 10,197 | 6.96 | 0.743 | 0.100 | — | 0.0 |
| 1% | FAISS HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.060 | 16,597 | 6.81 | 0.555 | 0.010 | — | 0.0 |
| 1% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.051 | 19,440 | 7.53 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB Flat (prefilter=True) | auto/8C | 7.270 | 138 | 4.24 | 1.000 | 1.000 | — | 987.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.083 | 923 | 6.15 | 0.004 | 0.000 | — | 0.0 |
| 1% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.017 | 983 | 6.32 | 0.950 | 0.690 | — | 0.0 |
| 1% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.413 | 2,420 | 2.57 | 1.000 | 1.000 | — | 30.0 |
| 1% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/8C | 0.423 | 2,364 | 2.79 | 1.000 | 1.000 | — | 987.0 |
| 1% | ultrafine_vec.search_filtered (ord) | 8T/8C | 0.062 | 16,228 | 7.60 | 1.000 | 1.000 | — | 36.8 |
| 1% | zvec Flat + filter | 8T/8C | 0.459 | 2,180 | 6.93 | 1.000 | 1.000 | — | 987.0 |
| 1% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.072 | 13,978 | 4.83 | 1.000 | 1.000 | — | 30.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.099 | 10,089 | 6.90 | 0.933 | 0.600 | — | 0.0 |
| 5% | FAISS HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.061 | 16,490 | 6.88 | 0.844 | 0.280 | — | 0.0 |
| 5% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.174 | 5,764 | 7.32 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB Flat (prefilter=True) | auto/8C | 33.841 | 30 | 4.09 | 1.000 | 1.000 | — | 5110.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.115 | 897 | 6.11 | 0.048 | 0.000 | — | 0.0 |
| 5% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.087 | 920 | 6.27 | 0.940 | 0.590 | — | 0.0 |
| 5% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.437 | 2,288 | 3.42 | 1.000 | 1.000 | — | 30.0 |
| 5% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/8C | 0.485 | 2,063 | 4.76 | 1.000 | 1.000 | — | 5110.0 |
| 5% | ultrafine_vec.search_filtered (ord) | 8T/8C | 0.251 | 3,977 | 7.30 | 1.000 | 1.000 | — | 41.7 |
| 5% | zvec Flat + filter | 8T/8C | 2.424 | 413 | 6.99 | 1.000 | 1.000 | — | 5110.0 |
| 5% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.153 | 6,516 | 5.39 | 1.000 | 1.000 | — | 30.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.096 | 10,400 | 7.14 | 0.971 | 0.770 | — | 0.0 |
| 10% | FAISS HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.060 | 16,711 | 6.97 | 0.915 | 0.500 | — | 0.0 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.389 | 2,570 | 7.29 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB Flat (prefilter=True) | auto/8C | 60.946 | 16 | 4.05 | 1.000 | 1.000 | — | 10127.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.126 | 888 | 6.13 | 0.096 | 0.000 | — | 0.0 |
| 10% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.093 | 915 | 6.30 | 0.923 | 0.520 | — | 0.0 |
| 10% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.451 | 2,220 | 4.04 | 0.998 | 0.980 | — | 30.0 |
| 10% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/8C | 0.661 | 1,513 | 5.84 | 1.000 | 1.000 | — | 10127.0 |
| 10% | ultrafine_vec.search_filtered (ord) | 8T/8C | 0.399 | 2,504 | 7.40 | 1.000 | 1.000 | — | 40.3 |
| 10% | zvec Flat + filter | 8T/8C | 0.522 | 1,916 | 6.11 | 1.000 | 1.000 | — | 10127.0 |
| 10% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.363 | 2,752 | 5.73 | 0.998 | 0.980 | — | 30.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.094 | 10,592 | 7.36 | 0.992 | 0.940 | — | 0.0 |
| 25% | FAISS HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.062 | 16,077 | 6.89 | 0.970 | 0.790 | — | 0.0 |
| 25% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.884 | 1,131 | 7.69 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB Flat (prefilter=True) | auto/8C | 104.498 | 10 | 4.21 | 1.000 | 1.000 | — | 25109.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.130 | 885 | 6.17 | 0.262 | 0.000 | — | 0.0 |
| 25% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.158 | 864 | 6.35 | 0.900 | 0.400 | — | 0.0 |
| 25% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.463 | 2,162 | 4.30 | 0.997 | 0.970 | — | 30.0 |
| 25% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/8C | 1.290 | 775 | 7.13 | 1.000 | 1.000 | — | 25109.0 |
| 25% | ultrafine_vec.search_filtered (ord) | 8T/8C | 0.511 | 1,959 | 7.19 | 0.997 | 0.970 | — | 38.5 |
| 25% | zvec Flat + filter | 8T/8C | 0.841 | 1,190 | 6.54 | 1.000 | 1.000 | — | 25109.0 |
| 25% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.235 | 4,254 | 5.07 | 1.000 | 1.000 | — | 30.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.094 | 10,620 | 7.45 | 0.994 | 0.940 | — | 0.0 |
| 50% | FAISS HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.065 | 15,298 | 6.62 | 0.985 | 0.890 | — | 0.0 |
| 50% | FAISS IndexFlatIP + IDSelector | 8T/8C | 1.623 | 616 | 7.55 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB Flat (prefilter=True) | auto/8C | 93.991 | 11 | 4.71 | 1.000 | 1.000 | — | 50059.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.173 | 853 | 6.16 | 0.508 | 0.000 | — | 0.0 |
| 50% | LanceDB IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.291 | 775 | 6.47 | 0.883 | 0.360 | — | 0.0 |
| 50% | Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.478 | 2,091 | 4.63 | 0.999 | 0.990 | — | 30.0 |
| 50% | Qdrant 1.20 exact=True + Filter (gRPC) | srv/8C | 2.465 | 406 | 7.49 | 1.000 | 1.000 | — | 50059.0 |
| 50% | ultrafine_vec.search_filtered (ord) | 8T/8C | 0.551 | 1,815 | 7.14 | 1.000 | 1.000 | — | 39.3 |
| 50% | zvec Flat + filter | 8T/8C | 1.383 | 723 | 7.44 | 1.000 | 1.000 | — | 50059.0 |
| 50% | zvec HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.163 | 6,153 | 5.31 | 0.997 | 0.970 | — | 30.0 |

#### Filter Selectivity Cliff (Systems)

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 8T | 0.019 | 0.027 | 50,843 | 0.99 | 1.000 | 1.000 |
| 0.1% | LanceDB Flat (SQL prefilter) | auto | 5.464 | 5.738 | 183 | 1.61 | 1.000 | 1.000 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 4.965 | 5.163 | 201 | 1.56 | 0.934 | 0.640 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.548 | 0.677 | 1,803 | 1.29 | 1.000 | 1.000 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | srv | 0.581 | 0.667 | 1,700 | 1.30 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.091 | 0.136 | 10,558 | 3.60 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 8T | 0.086 | 0.133 | 11,171 | 3.53 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.150 | 0.173 | 6,610 | 1.05 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (8T) | 8T | 0.069 | 0.095 | 14,085 | 1.00 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 8T | 0.118 | 0.132 | 8,301 | 1.02 | 1.000 | 1.000 |
| 1% | LanceDB Flat (SQL prefilter) | auto | 5.824 | 6.038 | 172 | 1.62 | 1.000 | 1.000 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.070 | 5.347 | 197 | 1.58 | 0.974 | 0.830 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.634 | 0.732 | 1,556 | 1.42 | 1.000 | 1.000 |
| 1% | Qdrant 1.20 exact=True (FP32) | srv | 0.648 | 0.746 | 1,518 | 1.43 | 1.000 | 1.000 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.119 | 0.165 | 8,097 | 3.91 | 1.000 | 1.000 |
| 1% | Qdrant Edge exact (FP32) | 8T | 0.133 | 0.173 | 7,424 | 3.85 | 1.000 | 1.000 |
| 1% | pgvector exact (FP32) | srv | 0.617 | 0.647 | 1,614 | 0.99 | 1.000 | 1.000 |
| 1% | ultrafine VerifiedStore (8T) | 8T | 0.152 | 0.181 | 6,489 | 1.00 | 0.998 | 0.980 |
| 5% | FAISS IndexFlatIP + IDSelector | 8T | 0.663 | 0.689 | 1,507 | 1.00 | 1.000 | 1.000 |
| 5% | LanceDB Flat (SQL prefilter) | auto | 7.017 | 7.263 | 142 | 1.61 | 1.000 | 1.000 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 5.259 | 5.532 | 190 | 1.62 | 0.991 | 0.940 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 0.816 | 0.902 | 1,208 | 1.62 | 1.000 | 1.000 |
| 5% | Qdrant 1.20 exact=True (FP32) | srv | 0.923 | 1.095 | 1,073 | 1.71 | 1.000 | 1.000 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.234 | 0.268 | 4,222 | 4.20 | 1.000 | 1.000 |
| 5% | Qdrant Edge exact (FP32) | 8T | 0.288 | 0.326 | 3,446 | 4.13 | 1.000 | 1.000 |
| 5% | pgvector exact (FP32) | srv | 3.224 | 3.356 | 309 | 1.01 | 1.000 | 1.000 |
| 5% | ultrafine VerifiedStore (8T) | 8T | 0.391 | 0.430 | 2,557 | 1.03 | 1.000 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T | 1.216 | 1.266 | 821 | 1.04 | 1.000 | 1.000 |
| 10% | LanceDB Flat (SQL prefilter) | auto | 8.235 | 8.583 | 121 | 1.70 | 1.000 | 1.000 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 8.270 | 10.327 | 119 | 2.17 | 0.989 | 0.930 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.015 | 1.137 | 977 | 1.79 | 1.000 | 1.000 |
| 10% | Qdrant 1.20 exact=True (FP32) | srv | 1.514 | 1.909 | 658 | 1.89 | 1.000 | 1.000 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.357 | 0.393 | 2,793 | 4.16 | 1.000 | 1.000 |
| 10% | Qdrant Edge exact (FP32) | 8T | 0.478 | 0.536 | 2,084 | 4.07 | 1.000 | 1.000 |
| 10% | pgvector exact (FP32) | srv | 7.290 | 7.587 | 137 | 1.01 | 1.000 | 1.000 |
| 10% | ultrafine VerifiedStore (8T) | 8T | 0.233 | 0.300 | 4,258 | 2.87 | 0.999 | 0.990 |
| 25% | FAISS IndexFlatIP + IDSelector | 8T | 3.527 | 3.694 | 282 | 1.00 | 1.000 | 1.000 |
| 25% | LanceDB Flat (SQL prefilter) | auto | 9.795 | 10.012 | 102 | 2.32 | 1.000 | 1.000 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 8.200 | 9.540 | 119 | 2.64 | 0.994 | 0.960 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.201 | 1.370 | 829 | 1.62 | 0.977 | 0.820 |
| 25% | Qdrant 1.20 exact=True (FP32) | srv | 6.084 | 6.397 | 164 | 2.30 | 1.000 | 1.000 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.598 | 0.708 | 1,679 | 4.74 | 1.000 | 1.000 |
| 25% | Qdrant Edge exact (FP32) | 8T | 1.160 | 1.543 | 840 | 4.01 | 1.000 | 1.000 |
| 25% | pgvector exact (FP32) | srv | 20.233 | 20.753 | 49 | 1.00 | 1.000 | 1.000 |
| 25% | ultrafine VerifiedStore (8T) | 8T | 0.359 | 0.461 | 2,750 | 3.33 | 0.998 | 0.980 |
| 50% | FAISS IndexFlatIP + IDSelector | 8T | 7.021 | 7.091 | 142 | 1.00 | 1.000 | 1.000 |
| 50% | LanceDB Flat (SQL prefilter) | auto | 11.913 | 12.221 | 84 | 3.37 | 1.000 | 1.000 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 8.407 | 9.331 | 119 | 2.32 | 0.995 | 0.950 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.447 | 1.712 | 687 | 1.72 | 0.994 | 0.940 |
| 50% | Qdrant 1.20 exact=True (FP32) | srv | 9.035 | 9.384 | 110 | 2.33 | 1.000 | 1.000 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.768 | 0.940 | 1,295 | 3.65 | 0.995 | 0.950 |
| 50% | Qdrant Edge exact (FP32) | 8T | 2.323 | 2.491 | 431 | 4.50 | 1.000 | 1.000 |
| 50% | pgvector exact (FP32) | srv | 20.811 | 21.102 | 48 | 0.84 | 1.000 | 1.000 |
| 50% | ultrafine VerifiedStore (8T) | 8T | 0.640 | 0.743 | 1,552 | 3.81 | 0.998 | 0.980 |
| 100% | FAISS IndexFlatIP + IDSelector | 8T | 3.843 | 5.758 | 256 | 7.79 | 1.000 | 1.000 |
| 100% | LanceDB Flat (SQL prefilter) | auto | 131.345 | 143.670 | 8 | 1.41 | 1.000 | 1.000 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | auto | 4.268 | 4.771 | 234 | 2.68 | 0.998 | 0.980 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | srv | 1.142 | 1.343 | 868 | 1.82 | 1.000 | 1.000 |
| 100% | Qdrant 1.20 exact=True (FP32) | srv | 6.676 | 6.906 | 150 | 2.23 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.599 | 0.745 | 1,667 | 4.10 | 0.999 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 8T | 3.686 | 3.766 | 271 | 4.18 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 23.471 | 23.782 | 43 | 0.85 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (8T) | 8T | 0.676 | 0.854 | 1,454 | 6.06 | 1.000 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Chroma 1.5 HNSW (where) | 8T/8C | 2012.624 | 2144.024 | 4 | 7.08 | 1.000 | 1.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.673 | 1.391 | 10,171 | 6.87 | 0.227 | 0.000 |
| 0.1% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.429 | 1.098 | 16,130 | 6.69 | 0.123 | 0.000 |
| 0.1% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.119 | 0.371 | 36,751 | 1.74 | 1.000 | 1.000 |
| 0.1% | LanceDB Flat (SQL prefilter) | auto/8C | 10.024 | 15.156 | 772 | 6.00 | 1.000 | 1.000 |
| 0.1% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 8.424 | 12.276 | 918 | 6.39 | 0.934 | 0.640 |
| 0.1% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 2.704 | 12.821 | 2,140 | 2.26 | 1.000 | 1.000 |
| 0.1% | Qdrant 1.20 exact=True (FP32) | srv/8C | 2.804 | 13.222 | 2,124 | 2.23 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.097 | 0.123 | 2,344 | 2.58 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 8T/8C | 0.091 | 0.121 | 2,374 | 2.54 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (8T) | 8T/8C | 0.326 | 0.730 | 22,787 | 2.41 | 1.000 | 1.000 |
| 1% | Chroma 1.5 HNSW (where) | 8T/8C | 3015.885 | 3241.375 | 3 | 7.22 | 1.000 | 1.000 |
| 1% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.681 | 1.546 | 10,727 | 7.28 | 0.749 | 0.090 |
| 1% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.432 | 1.168 | 15,570 | 6.49 | 0.561 | 0.010 |
| 1% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.192 | 0.524 | 34,718 | 5.10 | 1.000 | 1.000 |
| 1% | LanceDB Flat (SQL prefilter) | auto/8C | 10.762 | 14.794 | 737 | 6.12 | 1.000 | 1.000 |
| 1% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 8.527 | 13.305 | 904 | 6.42 | 0.974 | 0.830 |
| 1% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 3.390 | 10.688 | 2,105 | 2.50 | 1.000 | 1.000 |
| 1% | Qdrant 1.20 exact=True (FP32) | srv/8C | 3.258 | 11.155 | 2,073 | 2.53 | 1.000 | 1.000 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.125 | 0.162 | 2,169 | 2.74 | 1.000 | 1.000 |
| 1% | Qdrant Edge exact (FP32) | 8T/8C | 0.132 | 0.163 | 2,140 | 2.81 | 1.000 | 1.000 |
| 1% | ultrafine VerifiedStore (8T) | 8T/8C | 0.330 | 0.683 | 21,894 | 3.96 | 0.998 | 0.980 |
| 5% | Chroma 1.5 HNSW (where) | 8T/8C | 3152.131 | 3363.682 | 3 | 7.23 | 1.000 | 1.000 |
| 5% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.686 | 1.477 | 10,653 | 7.29 | 0.941 | 0.640 |
| 5% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.435 | 1.039 | 16,279 | 6.81 | 0.854 | 0.320 |
| 5% | FAISS IndexFlatIP + IDSelector | 8T/8C | 0.597 | 0.925 | 11,709 | 7.13 | 1.000 | 1.000 |
| 5% | LanceDB Flat (SQL prefilter) | auto/8C | 13.434 | 17.736 | 592 | 6.29 | 1.000 | 1.000 |
| 5% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 9.030 | 13.063 | 863 | 6.49 | 0.991 | 0.940 |
| 5% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 3.382 | 10.476 | 2,028 | 3.37 | 1.000 | 1.000 |
| 5% | Qdrant 1.20 exact=True (FP32) | srv/8C | 3.224 | 11.794 | 1,985 | 3.78 | 1.000 | 1.000 |
| 5% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.238 | 0.265 | 1,730 | 3.10 | 1.000 | 1.000 |
| 5% | Qdrant Edge exact (FP32) | 8T/8C | 0.301 | 0.349 | 1,515 | 3.05 | 1.000 | 1.000 |
| 5% | ultrafine VerifiedStore (8T) | 8T/8C | 0.407 | 0.785 | 17,260 | 6.96 | 1.000 | 1.000 |
| 10% | Chroma 1.5 HNSW (where) | 8T/8C | 3207.113 | 3435.031 | 2 | 7.24 | 1.000 | 1.000 |
| 10% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.683 | 1.537 | 10,555 | 7.22 | 0.981 | 0.840 |
| 10% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.448 | 1.165 | 15,576 | 6.66 | 0.925 | 0.530 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T/8C | 1.241 | 1.862 | 6,207 | 7.70 | 1.000 | 1.000 |
| 10% | LanceDB Flat (SQL prefilter) | auto/8C | 16.166 | 24.155 | 477 | 6.60 | 1.000 | 1.000 |
| 10% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 17.850 | 26.460 | 438 | 6.89 | 0.989 | 0.930 |
| 10% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 3.518 | 10.243 | 1,922 | 4.08 | 1.000 | 1.000 |
| 10% | Qdrant 1.20 exact=True (FP32) | srv/8C | 4.179 | 9.421 | 1,707 | 5.12 | 1.000 | 1.000 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.362 | 0.386 | 1,393 | 3.24 | 1.000 | 1.000 |
| 10% | Qdrant Edge exact (FP32) | 8T/8C | 0.493 | 0.599 | 1,149 | 3.33 | 1.000 | 1.000 |
| 10% | ultrafine VerifiedStore (8T) | 8T/8C | 0.679 | 1.796 | 10,479 | 6.47 | 0.999 | 0.990 |
| 25% | Chroma 1.5 HNSW (where) | 8T/8C | 3378.447 | 3687.457 | 2 | 7.26 | 0.999 | 0.990 |
| 25% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.732 | 1.665 | 9,944 | 7.28 | 0.984 | 0.840 |
| 25% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.446 | 1.078 | 15,229 | 6.62 | 0.954 | 0.680 |
| 25% | FAISS IndexFlatIP + IDSelector | 8T/8C | 3.591 | 3.992 | 2,185 | 7.59 | 1.000 | 1.000 |
| 25% | LanceDB Flat (SQL prefilter) | auto/8C | 27.073 | 46.552 | 284 | 6.95 | 1.000 | 1.000 |
| 25% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 21.196 | 30.074 | 372 | 7.14 | 0.994 | 0.960 |
| 25% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 3.753 | 9.684 | 1,897 | 4.27 | 0.977 | 0.820 |
| 25% | Qdrant 1.20 exact=True (FP32) | srv/8C | 13.816 | 22.076 | 559 | 7.76 | 1.000 | 1.000 |
| 25% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.611 | 0.726 | 1,023 | 3.84 | 1.000 | 1.000 |
| 25% | Qdrant Edge exact (FP32) | 8T/8C | 1.188 | 1.668 | 590 | 3.55 | 1.000 | 1.000 |
| 25% | ultrafine VerifiedStore (8T) | 8T/8C | 1.278 | 3.257 | 5,710 | 6.21 | 0.998 | 0.980 |
| 50% | Chroma 1.5 HNSW (where) | 8T/8C | 3810.462 | 4485.302 | 2 | 7.23 | 0.998 | 0.980 |
| 50% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.715 | 1.631 | 10,132 | 7.24 | 0.992 | 0.920 |
| 50% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.449 | 1.187 | 14,973 | 6.54 | 0.981 | 0.870 |
| 50% | FAISS IndexFlatIP + IDSelector | 8T/8C | 7.311 | 7.672 | 1,084 | 7.84 | 1.000 | 1.000 |
| 50% | LanceDB Flat (SQL prefilter) | auto/8C | 57.702 | 88.366 | 136 | 6.82 | 1.000 | 1.000 |
| 50% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 19.059 | 31.860 | 396 | 6.78 | 0.995 | 0.950 |
| 50% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 4.002 | 9.630 | 1,792 | 4.87 | 0.994 | 0.940 |
| 50% | Qdrant 1.20 exact=True (FP32) | srv/8C | 20.935 | 31.617 | 369 | 7.90 | 1.000 | 1.000 |
| 50% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.788 | 0.962 | 860 | 3.20 | 0.995 | 0.950 |
| 50% | Qdrant Edge exact (FP32) | 8T/8C | 2.332 | 3.466 | 354 | 3.97 | 1.000 | 1.000 |
| 50% | ultrafine VerifiedStore (8T) | 8T/8C | 2.390 | 10.109 | 2,751 | 6.00 | 0.998 | 0.980 |
| 100% | Chroma 1.5 HNSW (where) | 8T/8C | 5.308 | 8.312 | 1,453 | 4.43 | 0.997 | 0.970 |
| 100% | FAISS HNSW + IDSelector (efS=128) | 8T/8C | 0.680 | 1.483 | 10,871 | 7.38 | 0.998 | 0.980 |
| 100% | FAISS HNSW + IDSelector (efS=64) | 8T/8C | 0.424 | 1.037 | 16,758 | 6.89 | 0.988 | 0.920 |
| 100% | FAISS IndexFlatIP + IDSelector | 8T/8C | 26.948 | 56.629 | 272 | 7.31 | 1.000 | 1.000 |
| 100% | LanceDB Flat (SQL prefilter) | auto/8C | 378.782 | 575.365 | 21 | 5.01 | 1.000 | 1.000 |
| 100% | LanceDB IVF_HNSW_SQ (prefilter) | auto/8C | 11.791 | 18.642 | 661 | 6.55 | 0.998 | 0.980 |
| 100% | Qdrant 1.20 HNSW+INT8 (3x) | srv/8C | 3.480 | 7.535 | 2,125 | 4.78 | 1.000 | 1.000 |
| 100% | Qdrant 1.20 exact=True (FP32) | srv/8C | 16.198 | 23.814 | 476 | 7.82 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 8T/8C | 0.606 | 43.002 | 1,560 | 4.11 | 0.999 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 8T/8C | 3.778 | 282.359 | 265 | 4.18 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (8T) | 8T/8C | 3.151 | 17.404 | 1,807 | 7.14 | 1.000 | 1.000 |

#### Fresh-Process Open & RSS (median of runs; warm page cache unless Cache says purged)

| Corpus | Engine | Load ms | Load range | First Q ms | RSS Load MB | RSS Query MB | Anon MB | File MB | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | chromadb | 409.50 | 404.3–414.8 (n=3) | 352.81 | 62.1 | 676.4 | 707.9 | 30.6 | warm page cache |
| 100k_1536d | faiss_mmap | 20.83 | 20.8–21.4 (n=3) | 10.72 | 13.8 | 616.3 | 8.2 | 621.9 | warm page cache |
| 100k_1536d | faiss_ram | 187.74 | 187.4–188.9 (n=3) | 7.53 | 628.1 | 2.0 | 622.6 | 7.5 | warm page cache |
| 100k_1536d | lancedb | 607.75 | 600.2–611.5 (n=3) | 368.64 | 122.2 | 860.8 | 885.9 | 97.1 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 19.18 | 18.8–19.8 (n=3) | 2.21 | 176.1 | 308.1 | 175.2 | 309.1 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 40.26 | 40.2–42.5 (n=3) | 2.53 | 189.8 | 224.7 | 188.1 | 226.5 | warm page cache |
| 100k_1536d | zvec_mmap | 27.25 | 27.2–27.9 (n=3) | 51.39 | 45.4 | 620.5 | 21.6 | 644.2 | warm page cache |
| 100k_1536d | zvec_ram | 28.72 | 28.1–29.0 (n=3) | 52.17 | 45.4 | 620.5 | 21.6 | 644.2 | warm page cache |
| 100k_384d | chromadb | 404.91 | 403.6–489.4 (n=3) | 134.08 | 62.1 | 215.8 | 247.3 | 30.6 | warm page cache |
| 100k_384d | faiss_mmap | 21.13 | 20.7–33.7 (n=3) | 4.58 | 13.8 | 154.9 | 7.5 | 161.1 | warm page cache |
| 100k_384d | faiss_ram | 65.47 | 65.4–66.1 (n=3) | 2.40 | 167.3 | 1.3 | 161.2 | 7.5 | warm page cache |
| 100k_384d | lancedb | 602.71 | 602.6–697.3 (n=3) | 91.56 | 121.7 | 715.1 | 740.0 | 96.8 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 9.25 | 8.7–9.4 (n=3) | 1.06 | 46.5 | 78.0 | 45.7 | 78.8 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 23.95 | 23.6–24.9 (n=3) | 1.26 | 60.2 | 78.5 | 58.6 | 80.2 | warm page cache |
| 100k_384d | zvec_mmap | 27.32 | 27.0–27.8 (n=3) | 12.70 | 45.4 | 159.4 | 21.6 | 183.1 | warm page cache |
| 100k_384d | zvec_ram | 28.37 | 27.9–28.5 (n=3) | 12.76 | 45.4 | 159.4 | 21.6 | 183.1 | warm page cache |
| 1M_128d_sift | faiss_mmap | 20.91 | 20.6–21.1 (n=3) | 12.93 | 13.8 | 517.1 | 11.3 | 519.6 | warm page cache |
| 1M_128d_sift | faiss_ram | 166.65 | 166.3–167.4 (n=3) | 10.86 | 525.7 | 5.1 | 523.3 | 7.5 | warm page cache |
| 1M_128d_sift | lancedb | 625.69 | 618.4–630.0 (n=3) | 292.30 | 121.8 | 674.0 | 698.8 | 97.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 174.28 | 172.5–539.4 (n=3) | 2.31 | 291.8 | 24.4 | 290.4 | 25.8 | warm page cache |
| 1M_128d_sift | zvec_mmap | 46.86 | 46.4–247.0 (n=3) | 49.13 | 88.4 | 525.6 | 47.9 | 566.1 | warm page cache |
| 1M_128d_sift | zvec_ram | 46.48 | 46.3–46.6 (n=3) | 49.19 | 88.5 | 525.6 | 47.9 | 566.1 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 102.9 | 7.022 | 0.211 | 0.014 | 0.013 | 0.004 |
| ultrafine (every_op) | 104.5 | 6.485 | 0.220 | 1.049 | 1.013 | 0.964 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Chroma 1.5 delete | 8.77 | 15.74 | 104.8 |
| FAISS HNSW delete (full rebuild) | 805.79 | 805.79 | — |
| FAISS IndexIDMap2(FlatIP) delete | 5.43 | 5.48 | 184.2 |
| Qdrant 1.20 delete (gRPC) | 1.10 | 3.91 | 723.3 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.416 | 105.5 | 0.922 | 1.019 | 1.022 | 1.060 | 11.440 | 11.996 |
| every_op | 1.574 | 107.1 | 0.924 | 5.600 | 0.999 | 1.073 | 10.793 | 11.372 |
| group_commit | 1.761 | 105.5 | 0.974 | 5.257 | 1.021 | 1.124 | 10.298 | 10.795 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Dimension Scaling & MMR

| Dim | Padded | RAM MB | FP32 MB | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 32 | 2.6 | 1.2 | 0.043 | 0.074 | 21,264 |
| 31 | 32 | 2.6 | 6.2 | 0.041 | 0.086 | 22,800 |
| 32 | 32 | 2.6 | 6.4 | 0.041 | 0.069 | 22,972 |
| 33 | 64 | 4.4 | 6.6 | 0.046 | 0.081 | 19,742 |
| 384 | 384 | 22.4 | 76.8 | 0.154 | 0.193 | 6,414 |
| 385 | 416 | 24.2 | 77.0 | 0.165 | 0.203 | 5,955 |
| 1024 | 1024 | 58.4 | 204.8 | 0.407 | 0.451 | 2,468 |
| 1536 | 1536 | 87.2 | 307.2 | 0.694 | 0.798 | 1,441 |
| 3072 | 3072 | 173.6 | 614.4 | 1.717 | 2.102 | 581 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 3.368 | 12.012 | 216 |
| rust_search_mmr | 0.486 | 0.612 | 2,036 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 1.321 | 1.560 | 0.929 | 0.4047 |
| fiqa | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 8.49 | 3.093 | 3.379 | 0.971 | 0.4059 |
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 6.42 | 0.981 | 1.371 | 0.852 | 0.3998 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 6.42 | 4.849 | 5.256 | 0.971 | 0.4084 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.30 | 1.671 | 2.002 | 0.978 | 0.4075 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 2.30 | 0.963 | 1.262 | 0.978 | 0.4075 |
| fiqa | sparse | Qdrant 1.20 sparse (inverted index) | srv | 8.49 | 0.794 | 0.973 | 1.000 | 0.3478 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 8T | 6.42 | 0.610 | 0.993 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.30 | 0.372 | 0.617 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant 1.20 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 0.880 | 0.971 | 0.987 | 0.7209 |
| scifact | hybrid | Qdrant 1.20 RRF (dense exact FP32) | srv | 0.78 | 0.920 | 1.030 | 0.987 | 0.7223 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 0.64 | 0.368 | 0.441 | 0.987 | 0.7190 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 0.64 | 0.472 | 0.548 | 0.993 | 0.7210 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.26 | 0.350 | 0.417 | 0.997 | 0.7193 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 0.26 | 0.347 | 0.429 | 0.997 | 0.7193 |
| scifact | sparse | Qdrant 1.20 sparse (inverted index) | srv | 0.78 | 0.544 | 0.692 | 1.000 | 0.7024 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 8T | 0.64 | 0.107 | 0.177 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.26 | 0.060 | 0.098 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-core InMemory (BF) | 21.97 | 27.28 | 45 | 1.000 | 1.11 |
| 1% | 1 | rig-lancedb Flat | 6.53 | 6.86 | 153 | 1.000 | 2.02 |
| 1% | 1 | rig-lancedb IVF_HNSW_SQ | 1.81 | 2.23 | 534 | 0.900 | 1.99 |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.32 | 0.38 | 3,090 | 1.000 | 1.77 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.40 | 0.56 | 2,431 | 1.000 | 1.70 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.30 | 0.46 | 3,016 | 1.000 | 1.25 |
| 1% | 8 | rig-core InMemory (BF) | 13.24 | 23.20 | 544 | 1.000 | 169.68 |
| 1% | 8 | rig-lancedb Flat | 34.51 | 36.84 | 234 | 1.000 | 2.30 |
| 1% | 8 | rig-lancedb IVF_HNSW_SQ | 3.95 | 5.76 | 1,980 | 0.900 | 1.59 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.56 | 0.98 | 13,369 | 1.000 | 1.26 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.72 | 1.28 | 10,258 | 1.000 | 1.82 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.80 | 1.58 | 9,396 | 1.000 | 1.76 |
| 10% | 1 | rig-core InMemory (BF) | 34.57 | 35.77 | 29 | 1.000 | 1.12 |
| 10% | 1 | rig-lancedb Flat | 6.51 | 7.59 | 151 | 1.000 | 2.04 |
| 10% | 1 | rig-lancedb IVF_HNSW_SQ | 3.33 | 3.83 | 299 | 0.950 | 2.30 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.72 | 0.86 | 1,369 | 0.950 | 1.55 |
| 10% | 1 | rig-qdrant exact (FP32) | 2.45 | 2.96 | 417 | 1.000 | 1.89 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.34 | 0.44 | 2,936 | 0.990 | 1.37 |
| 10% | 8 | rig-core InMemory (BF) | 23.45 | 32.73 | 315 | 1.000 | 291.67 |
| 10% | 8 | rig-lancedb Flat | 34.18 | 40.21 | 230 | 1.000 | 1.81 |
| 10% | 8 | rig-lancedb IVF_HNSW_SQ | 8.43 | 14.32 | 938 | 0.950 | 3.24 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.49 | 2.72 | 5,023 | 0.950 | 1.56 |
| 10% | 8 | rig-qdrant exact (FP32) | 3.85 | 7.01 | 1,922 | 1.000 | 2.18 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 1.15 | 2.51 | 6,171 | 0.990 | 1.45 |
| none | 1 | rig-core InMemory (BF) | 87.34 | 88.04 | 11 | 1.000 | 1.12 |
| none | 1 | rig-lancedb Flat | 88.52 | 94.64 | 11 | 1.000 | 5.12 |
| none | 1 | rig-lancedb IVF_HNSW_SQ | 1.95 | 9.11 | 390 | 0.820 | 2.00 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.81 | 0.98 | 1,230 | 0.990 | 1.66 |
| none | 1 | rig-qdrant exact (FP32) | 9.23 | 9.52 | 108 | 1.000 | 2.04 |
| none | 1 | rig-ultrafine (mmap, coal) | 0.67 | 0.82 | 1,453 | 1.000 | 1.51 |
| none | 8 | rig-core InMemory (BF) | 82.56 | 84.20 | 93 | 1.000 | 991.05 |
| none | 8 | rig-lancedb Flat | 260.13 | 377.36 | 30 | 1.000 | 60.14 |
| none | 8 | rig-lancedb IVF_HNSW_SQ | 4.81 | 8.06 | 1,630 | 0.820 | 2.09 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.68 | 4.01 | 4,465 | 0.990 | 1.64 |
| none | 8 | rig-qdrant exact (FP32) | 16.76 | 27.29 | 459 | 1.000 | 3.26 |
| none | 8 | rig-ultrafine (mmap, coal) | 2.63 | 2.96 | 3,029 | 1.000 | 1.69 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 0.62 | 0.75 | 0.62 | 1576.9 | 140.9 | 1.000 |
| arxiv768_100k | 8 | 2.00 | 2.13 | 0.25 | 3954.4 | 44.0 | 1.000 |
| arxiv768_1m | 1 | 5.51 | 5.91 | 5.51 | 180.7 | 159.6 | 1.000 |
| arxiv768_1m | 8 | 14.68 | 15.22 | 1.84 | 543.4 | 59.9 | 1.000 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 75 | 227 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 131.11 | 85.26 | 39.45 | 55.65 | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 20 | 66 / 3.2 | none (in-memory; save writes a snapshot) | 483.77 | 226.60 | 357.14 | 518.48 | 0/0 |
| Mem0 Qdrant (server) | 2,553 | 7669 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 2.04 | 3.44 | 4.37 | 4.15 | 0/0 |
| UltrafineMem0VectorStore (batched) | 7,400 | 22215 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.78 | 0.50 | 0.65 | 0.73 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,815 | 5458 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.37 | 7.53 | 8.60 | 8.58 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 5,275 | 15839 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.39 | 2.06 | 2.08 | 2.26 | 0/0 |
| UltrafineMem0VectorStore (none) | 2,006 | 8399 / 4.2 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.87 | 0.41 | 0.59 | 0.67 | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 25.439 | 26.311 | 39 | 1.000 |
| 10,000 | Mem0 Qdrant | 0.966 | 1.116 | 1,027 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.167 | 0.231 | 5,883 | 1.000 |
| 50,000 | Mem0 ChromaDB | 122.863 | 209.601 | 7 | 1.000 |
| 50,000 | Mem0 Qdrant | 3.986 | 14.489 | 202 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.454 | 0.637 | 2,147 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 12276.91 | 12242.38 | 122.424 | 1.00x | 1.000 |
| Mem0 Qdrant | 409.55 | 67.65 | 0.676 | 6.05x | 1.000 |
| UltrafineMem0VectorStore | 45.57 | 6.92 | 0.069 | 6.58x | 0.990 |
