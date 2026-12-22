# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `all`
- **Run selection:** latest run (`2026-12-22T0934Z-x86-c4-a9f5609763`) and runs with its commit `a9f5609763` and version `0.3.2`
- **Runs ingested:** 3

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Machine-A | aarch64 | aarch64 (8 cores) | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R1@a9f5609763 | Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`. Passes t = 8, 4, 1, 15:44–02:26 UTC. - 0 `!! FAILED` steps; 80/80 `[cores] budget … -> ok`. - Steps per pass match `run_stage4.sh` gating: t=8 17 (30 files), t=4 13 (24), t=1 10 (20; no `batch`, `batch_store`, `pdx_head_to_head`). - Boot disk resized 200 → 300 GB online at 02:23 UTC during t=1 `standalone_pareto`, with 14 GB free. The t=1 Edge `_seg1` shards (tenants, then pareto's dbpedia_500k build) are only removed at pass end. No step failed or restarted; results unaffected. Later VMs get 300 GB (`9a64203`). - t=1 `tenants` took 73 min (t=4: 28 min). |
| Machine-B | x86_64 | x86_64 (4 cores) | 4 | 30 GB | Linux 7.0 | L2 4 MiB (4 instances), L3 32 MiB (1 instance) | R2@a9f5609763 | Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`, c4d-standard-8 with `--threads-per-core=1` (AMD EPYC 9B45, 4 cores). Passes t = 4, 1, 03:09–09:12 UTC. - 0 `!! FAILED` steps; 54/54 `[cores] budget … -> ok` lines (run.log and step logs). - t=4, the first pass: 17 steps, 30 files, the same file names as arm's t=8. - t=1: 10 steps, 20 files, the same file names as arm's t=1. |
| Machine-C | x86_64 | x86_64 (4 cores) | 4 | 29 GB | Linux 7.0 | L2 8 MiB (4 instances), L3 260 MiB (1 instance) | R3@a9f5609763 | Fleet `v032r3`, published 0.3.2 wheel and crates, bench code `a9f5609`, c4-standard-8 with `--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores). Passes t = 4, 1, 09:34–18:11 UTC. - 0 `!! FAILED` steps; 54/54 `[cores] budget … -> ok` lines (run.log and step logs). - t=4, the first pass: 17 steps, 30 files. t=1: 10 steps, 20 files. File names and `versions.txt` match the amd run. - The local `run_fleet.sh` ended with a bash syntax error after archiving: the script was edited while running. Only its final status line was lost. |

## Machine-A (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 33.26 | 0.345 | 0.474 | 2,845 | 0.99 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 384.0 | 33.26 | 0.329 | 0.463 | 2,956 | 1.01 | 0.9450 | 0.510 | 0.510 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 384.0 | 33.26 | 13.349 | 13.679 | 75 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.07 | 13.706 | 20.897 | 67 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 76.8 | 0.07 | 16.645 | 17.166 | 61 | 1.00 | 0.9890 | 0.890 | 0.890 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 16.612 | 19.547 | 60 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.07 | 16.735 | 18.934 | 60 | 0.99 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 16.41 | 1.542 | 2.249 | 639 | 1.00 | 0.9940 | 0.950 | 0.950 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 16.41 | 0.376 | 0.623 | 2,635 | 1.00 | 0.8920 | 0.520 | 0.520 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 16.41 | 0.940 | 1.333 | 1,053 | 1.01 | 0.9840 | 0.900 | 0.900 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 185.4 | 5.35 | 0.683 | 0.971 | 1,449 | 1.00 | 0.8870 | 0.200 | 0.200 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 185.4 | 5.35 | 0.157 | 0.238 | 6,238 | 0.99 | 0.8170 | 0.130 | 0.130 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 185.4 | 5.35 | 0.417 | 0.589 | 2,390 | 1.01 | 0.8850 | 0.180 | 0.180 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 314.5 | 4.94 | 14.122 | 16.182 | 70 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 422.4 | 11.20 | 0.324 | 0.448 | 3,033 | 0.98 | 0.9770 | 0.800 | 0.800 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 11.20 | 0.358 | 0.489 | 2,752 | 1.01 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 341.7 | 14.05 | 0.600 | 0.881 | 1,620 | 0.99 | 0.9950 | 0.960 | 0.960 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 341.7 | 14.05 | 0.359 | 0.510 | 2,728 | 0.98 | 0.9870 | 0.900 | 0.900 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.81 | 3.575 | 3.716 | 279 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 87.6 | 1.24 | 3.593 | 3.749 | 277 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 1.933 | 2.238 | 513 | 1.01 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 1.836 | 2.162 | 540 | 1.01 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 14.680 | 15.112 | 68 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 822.0 | 28.09 | 4.169 | 6.303 | 237 | 1.01 | 0.9990 | 0.990 | 0.990 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 822.0 | 28.09 | 2.437 | 3.543 | 403 | 1.01 | 0.9930 | 0.940 | 0.940 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.71 | 57.380 | 60.947 | 17 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 448.16 | 0.467 | 0.675 | 2,132 | 1.03 | 0.9915 | 0.945 | 0.935 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 448.16 | 0.450 | 0.657 | 2,198 | 1.00 | 0.9435 | 0.525 | 0.515 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.77 | 136.354 | 139.666 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 0.85 | 157.486 | 160.806 | 6 | 1.00 | 0.9820 | 0.825 | 0.820 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.85 | 157.373 | 161.392 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.85 | 157.372 | 160.543 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 263.65 | 2.191 | 3.518 | 444 | 1.00 | 0.9890 | 0.925 | 0.915 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 263.65 | 0.518 | 0.917 | 1,865 | 1.02 | 0.8695 | 0.445 | 0.435 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 263.65 | 1.301 | 2.027 | 762 | 1.00 | 0.9735 | 0.840 | 0.830 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 115.74 | 1.156 | 1.858 | 851 | 1.00 | 0.8790 | 0.195 | 0.195 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 115.74 | 0.264 | 0.448 | 3,695 | 1.00 | 0.8025 | 0.140 | 0.140 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 115.74 | 0.680 | 1.052 | 1,471 | 1.00 | 0.8735 | 0.200 | 0.195 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3125.1 | 47.29 | 137.527 | 141.089 | 7 | 1.00 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4188.6 | 169.40 | 0.446 | 0.674 | 2,219 | 1.01 | 0.9680 | 0.730 | 0.730 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4188.6 | 169.40 | 0.482 | 0.712 | 2,060 | 0.99 | 0.9870 | 0.915 | 0.910 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3406.3 | 184.59 | 0.854 | 1.353 | 1,157 | 1.02 | 0.9895 | 0.930 | 0.925 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3406.3 | 184.59 | 0.491 | 0.754 | 2,035 | 1.00 | 0.9735 | 0.835 | 0.830 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 8.38 | 34.961 | 38.065 | 29 | 1.00 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 2.204 | 2.832 | 451 | 0.99 | 0.9940 | 0.955 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 2.139 | 2.742 | 463 | 0.99 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 104.93 | 1.051 | 1.486 | 965 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 768.0 | 104.93 | 1.018 | 1.367 | 992 | 0.99 | 0.9800 | 0.820 | 0.820 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 768.0 | 104.93 | 26.077 | 29.107 | 38 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.15 | 28.300 | 31.403 | 35 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 153.6 | 0.17 | 32.086 | 35.521 | 31 | 1.00 | 0.9940 | 0.940 | 0.940 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.150 | 35.117 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.17 | 32.204 | 35.186 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 39.61 | 3.230 | 4.354 | 318 | 0.99 | 0.9940 | 0.960 | 0.960 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 39.61 | 0.669 | 0.918 | 1,487 | 1.01 | 0.9310 | 0.590 | 0.590 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 39.61 | 1.818 | 2.446 | 567 | 1.00 | 0.9900 | 0.920 | 0.920 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 10.73 | 1.179 | 1.587 | 861 | 1.01 | 0.9280 | 0.410 | 0.410 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 10.73 | 0.267 | 0.437 | 3,732 | 0.99 | 0.8830 | 0.270 | 0.270 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 10.73 | 0.699 | 0.944 | 1,469 | 1.00 | 0.9250 | 0.390 | 0.390 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 620.3 | 8.89 | 27.090 | 30.250 | 37 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 805.3 | 22.23 | 0.607 | 0.829 | 1,676 | 1.01 | 0.9930 | 0.940 | 0.940 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.23 | 0.624 | 0.835 | 1,627 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 650.0 | 27.40 | 1.203 | 1.627 | 841 | 0.98 | 0.9970 | 0.980 | 0.980 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 650.0 | 27.40 | 0.700 | 0.951 | 1,460 | 1.00 | 0.9860 | 0.880 | 0.880 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 1.66 | 7.853 | 8.187 | 127 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.0 | 2.43 | 7.482 | 7.931 | 133 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 3.760 | 4.587 | 272 | 1.00 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 3.683 | 4.589 | 276 | 1.01 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 27.511 | 30.651 | 36 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 795.78 | 1.082 | 1.480 | 954 | 0.99 | 0.9840 | 0.915 | 0.910 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 795.78 | 1.053 | 1.498 | 973 | 1.01 | 0.9720 | 0.800 | 0.795 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.74 | 140.176 | 147.443 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 0.86 | 157.990 | 161.585 | 6 | 1.00 | 0.9960 | 0.960 | 0.965 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.86 | 157.986 | 161.649 | 6 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.86 | 157.862 | 161.863 | 6 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 239.31 | 3.483 | 4.895 | 296 | 1.00 | 0.9875 | 0.920 | 0.915 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 239.31 | 0.778 | 1.338 | 1,267 | 0.99 | 0.8975 | 0.580 | 0.575 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 239.31 | 2.026 | 3.079 | 503 | 1.01 | 0.9725 | 0.845 | 0.840 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 81.60 | 1.547 | 2.139 | 657 | 1.01 | 0.9290 | 0.425 | 0.430 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 81.60 | 0.355 | 0.550 | 2,798 | 0.99 | 0.8540 | 0.285 | 0.290 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 81.60 | 0.903 | 1.244 | 1,119 | 1.00 | 0.9155 | 0.410 | 0.415 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3102.0 | 42.62 | 135.546 | 140.323 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4020.7 | 131.99 | 0.717 | 1.009 | 1,422 | 0.99 | 0.9815 | 0.870 | 0.875 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4020.7 | 131.99 | 0.768 | 1.061 | 1,326 | 0.99 | 0.9855 | 0.910 | 0.905 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3239.9 | 149.90 | 1.408 | 1.941 | 732 | 0.99 | 0.9860 | 0.905 | 0.900 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3239.9 | 149.90 | 0.817 | 1.211 | 1,240 | 1.00 | 0.9780 | 0.860 | 0.855 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 8.28 | 36.974 | 40.128 | 27 | 1.00 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 5.488 | 6.980 | 187 | 1.00 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 5.373 | 6.747 | 187 | 1.00 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 1T | 10.0 | 0.10 | 0.241 | 0.265 | 4,132 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.254 | 0.279 | 3,921 | 1.02 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.427 | 0.464 | 2,323 | 1.01 | 0.9927 | 0.927 | 0.930 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.451 | 0.490 | 2,200 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.459 | 0.496 | 2,172 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.19 | 0.373 | 0.485 | 2,669 | 0.99 | 0.9977 | 0.977 | 0.967 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.19 | 0.097 | 0.157 | 10,115 | 1.00 | 0.9470 | 0.683 | 0.683 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.19 | 0.234 | 0.315 | 4,265 | 0.98 | 0.9930 | 0.937 | 0.927 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.06 | 0.131 | 0.173 | 7,611 | 1.02 | 0.9283 | 0.420 | 0.417 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.06 | 0.034 | 0.054 | 28,440 | 1.02 | 0.8913 | 0.310 | 0.310 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.06 | 0.080 | 0.114 | 12,298 | 1.02 | 0.9247 | 0.403 | 0.400 | No (ANN) |
| Engine-4 exact f32 | 1T | 8.0 | 0.00 | 1.419 | 1.486 | 701 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 Flat (FP32) | 1T | 8.5 | 0.17 | 0.300 | 0.333 | 3,330 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 15.6 | 0.29 | 0.101 | 0.138 | 9,793 | 1.01 | 0.9807 | 0.813 | 0.813 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 15.6 | 0.29 | 0.116 | 0.155 | 8,512 | 1.01 | 0.9987 | 0.987 | 0.977 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 11.9 | 0.30 | 0.157 | 0.208 | 6,343 | 1.01 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 11.9 | 0.30 | 0.098 | 0.138 | 10,061 | 1.00 | 0.9950 | 0.953 | 0.943 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.086 | 0.117 | 11,413 | 1.00 | 0.9990 | 0.990 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.04 | 0.093 | 0.124 | 10,536 | 0.99 | 0.9990 | 0.990 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.894 | 1.021 | 1,109 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 19.7 | 1.57 | 1.302 | 1.711 | 759 | 1.00 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 19.7 | 1.57 | 0.880 | 1.194 | 1,126 | 1.00 | 0.9980 | 0.980 | 0.970 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.05 | 1.283 | 1.346 | 774 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 183.09 | 0.226 | 0.284 | 4,476 | 0.98 | 0.9928 | 0.938 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 640.0 | 183.09 | 0.218 | 0.273 | 4,667 | 1.01 | 0.9704 | 0.724 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 22.801 | 25.927 | 44 | 1.00 | 1.0000 | 1.000 | — | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 128.0 | 0.11 | 21.050 | 24.148 | 47 | 1.00 | 0.9852 | 0.858 | — | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.11 | 21.096 | 24.236 | 47 | 1.00 | 0.9994 | 1.000 | — | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.11 | 21.100 | 24.272 | 47 | 1.00 | 0.9994 | 1.000 | — | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 97.23 | 1.132 | 1.481 | 911 | 1.00 | 0.9892 | 0.912 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 97.23 | 0.249 | 0.393 | 3,976 | 1.00 | 0.8116 | 0.288 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 97.23 | 0.651 | 0.877 | 1,566 | 0.99 | 0.9696 | 0.772 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 28.84 | 0.438 | 0.567 | 2,343 | 1.01 | 0.9076 | 0.298 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 28.84 | 0.089 | 0.137 | 11,127 | 1.00 | 0.7756 | 0.112 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 28.84 | 0.248 | 0.332 | 4,135 | 1.00 | 0.8964 | 0.264 | — | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 563.2 | 19.34 | 38.804 | 41.236 | 26 | 1.00 | 0.9996 | 1.000 | — | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 988.4 | 52.46 | 0.255 | 0.327 | 4,008 | 1.01 | 0.9830 | 0.842 | — | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 52.46 | 0.279 | 0.354 | 3,655 | 1.01 | 0.9920 | 0.934 | — | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 847.8 | 61.66 | 0.341 | 0.436 | 3,007 | 1.01 | 0.9922 | 0.934 | — | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 847.8 | 61.66 | 0.203 | 0.264 | 5,022 | 1.01 | 0.9674 | 0.782 | — | No (ANN) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 3.27 | 8.032 | 8.391 | 124 | 1.00 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 1.505 | 1.666 | 669 | 1.00 | 0.9988 | 0.996 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 1.484 | 1.640 | 676 | 1.01 | 0.9692 | 0.708 | — | No (ANN+INT8) |
| Engine-6 HNSW (m=32, efS=128) | srv | 1621.5 | 169.33 | 4.635 | 6.167 | 222 | 1.00 | 0.9962 | 0.974 | — | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 1621.5 | 169.33 | 2.738 | 3.502 | 375 | 1.00 | 0.9864 | 0.904 | — | No (ANN) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.096 | 0.119 | 0.099 | 10,060 | 1.00 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.146 | 0.220 | 0.159 | 6,272 | 1.00 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.807 | 0.908 | 0.814 | 1,228 | 1.01 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.984 | 1.089 | 0.990 | 1,010 | 1.00 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.325 | 0.353 | 0.327 | 3,062 | 1.00 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 | none | 0.608 | 0.864 | 0.618 | 1,619 | 0.99 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 | none | 0.327 | 0.366 | 0.329 | 3,039 | 1.01 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.239 | 0.273 | 0.240 | 4,162 | 0.98 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 | none | 0.341 | 0.521 | 0.354 | 2,822 | 0.98 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.260 | 0.356 | 0.267 | 3,746 | 0.99 | 0.850 | 0.860 |
| System-X VerifiedStore (mmap) | 1 | none | 0.267 | 0.316 | 0.269 | 3,714 | 1.00 | 0.990 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.077 | 0.094 | 0.079 | 12,586 | 0.99 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.104 | 0.121 | 0.107 | 9,342 | 1.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.758 | 0.853 | 0.765 | 1,308 | 0.99 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.782 | 0.875 | 0.789 | 1,267 | 1.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.267 | 0.287 | 0.268 | 3,728 | 1.01 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.612 | 0.865 | 0.619 | 1,615 | 1.00 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 | none | 0.253 | 0.281 | 0.252 | 3,963 | 1.00 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.210 | 0.240 | 0.212 | 4,728 | 1.00 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 | none | 0.330 | 0.488 | 0.341 | 2,929 | 0.99 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.256 | 0.344 | 0.262 | 3,814 | 0.99 | 0.920 | 0.920 |
| System-X VerifiedStore (mmap) | 1 | none | 0.069 | 0.092 | 0.070 | 14,241 | 1.00 | 1.000 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.756 | 0.875 | 0.748 | 1,337 | 1.00 | 0.990 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 13.476 | 15.715 | 13.517 | 74 | 1.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 2.372 | 2.836 | 2.384 | 420 | 1.00 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 14.744 | 17.066 | 14.784 | 68 | 1.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 13.757 | 15.978 | 13.800 | 72 | 1.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.604 | 0.860 | 0.615 | 1,627 | 1.00 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 | none | 1.548 | 2.268 | 1.567 | 638 | 1.00 | 0.950 | 0.950 |
| Engine-5 Flat (FP32) | 1 | none | 14.254 | 18.731 | 15.402 | 65 | 1.00 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.374 | 0.510 | 0.380 | 2,633 | 0.99 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 | none | 2.047 | 5.481 | 2.214 | 452 | 1.00 | 0.970 | 0.970 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.754 | 1.760 | 0.805 | 1,243 | 1.00 | 0.790 | 0.790 |
| System-X VerifiedStore (mmap) | 1 | none | 3.784 | 3.975 | 3.793 | 264 | 1.00 | 1.000 | 1.000 |

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.752 | 0.938 | 0.755 | 1,325 | 1.00 | 0.990 | 0.985 |
| Engine-1 Embedded exact (FP32) | 1 | none | 2.121 | 2.863 | 2.157 | 464 | 1.00 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 2.044 | 2.274 | 2.049 | 488 | 1.00 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 4.580 | 5.327 | 4.614 | 217 | 1.00 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.750 | 4.311 | 3.822 | 262 | 1.00 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 | none | 0.807 | 1.266 | 0.816 | 1,225 | 1.01 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 | none | 3.235 | 3.485 | 3.254 | 307 | 1.00 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 1.180 | 1.255 | 1.186 | 843 | 1.01 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 | none | 2.990 | 4.691 | 3.081 | 325 | 1.00 | 0.966 | 0.962 |
| Engine-7 IVF SQ8 all probes | 1 | none | 2.415 | 3.466 | 2.474 | 404 | 1.00 | 0.824 | 0.821 |
| System-X VerifiedStore (mmap) | 1 | none | 3.414 | 3.616 | 3.429 | 292 | 1.00 | 0.995 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.716 | 0.837 | 0.715 | 1,399 | 1.02 | 0.993 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.149 | 1.240 | 1.157 | 864 | 1.00 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.785 | 1.948 | 1.787 | 560 | 0.99 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 2.175 | 2.469 | 2.187 | 457 | 1.00 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.662 | 2.858 | 2.689 | 372 | 0.99 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 | none | 0.804 | 1.286 | 0.817 | 1,223 | 0.99 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 | none | 1.936 | 2.040 | 1.945 | 514 | 1.00 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 1.156 | 1.205 | 1.162 | 860 | 0.99 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 | none | 2.904 | 4.478 | 2.981 | 335 | 1.00 | 0.965 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 | none | 2.325 | 3.393 | 2.387 | 419 | 1.00 | 0.812 | 0.812 |
| System-X VerifiedStore (mmap) | 1 | none | 0.343 | 0.393 | 0.345 | 2,895 | 0.99 | 0.997 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 1.202 | 1.340 | 1.184 | 845 | 1.01 | 0.964 | 0.957 |
| Engine-1 Embedded exact (FP32) | 1 | none | 134.641 | 137.328 | 134.937 | 7 | 1.00 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 4.509 | 5.045 | 4.455 | 224 | 1.00 | 0.991 | 0.983 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 138.652 | 141.972 | 138.690 | 7 | 1.00 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 137.902 | 142.895 | 138.821 | 7 | 1.00 | 1.000 | 0.993 |
| Engine-3 HNSW efS128 | 1 | none | 0.816 | 1.361 | 0.836 | 1,196 | 1.00 | 0.927 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 | none | 2.206 | 3.442 | 2.243 | 446 | 0.99 | 0.937 | 0.930 |
| Engine-5 Flat (FP32) | 1 | none | 169.210 | 182.498 | 163.052 | 6 | 1.00 | 1.000 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.502 | 0.731 | 0.509 | 1,965 | 1.00 | 0.943 | 0.935 |
| Engine-7 IVF F32 all probes | 1 | none | 15.248 | 32.799 | 16.001 | 62 | 1.00 | 0.962 | 0.956 |
| Engine-7 IVF SQ8 all probes | 1 | none | 6.592 | 11.780 | 6.810 | 147 | 1.00 | 0.790 | 0.788 |
| System-X VerifiedStore (mmap) | 1 | none | 36.201 | 38.821 | 36.353 | 28 | 1.00 | 0.993 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.823 | 1,215 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.994 | 1,006 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 12.672 | 79 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.488 | 223 | 1.00 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.121 | 243 | 1.01 | 0.950 | 0.690 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.608 | 1,644 | 1.02 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.359 | 2,783 | 1.01 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.379 | 2,636 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 1T | 0.358 | 2,796 | 0.99 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.260 | 3,845 | 0.98 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 1T | 0.265 | 3,767 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.235 | 810 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 2.387 | 419 | 1.02 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 53.946 | 19 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.610 | 217 | 1.00 | 0.048 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.515 | 221 | 0.99 | 0.940 | 0.590 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.621 | 1,610 | 0.99 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.365 | 2,737 | 0.99 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.176 | 850 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 1T | 1.442 | 693 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.757 | 1,321 | 1.00 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 1T | 1.241 | 806 | 1.00 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.638 | 610 | 1.02 | 0.998 | 0.980 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 4.155 | 241 | 0.98 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 97.249 | 10 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.683 | 214 | 1.00 | 0.096 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.673 | 214 | 1.00 | 0.923 | 0.520 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.624 | 1,604 | 0.99 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.370 | 2,700 | 1.00 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 2.498 | 400 | 0.98 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 1T | 3.230 | 310 | 1.01 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 2.176 | 459 | 1.00 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 1T | 2.261 | 442 | 1.01 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.863 | 537 | 1.02 | 0.997 | 0.970 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 9.036 | 111 | 0.98 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 176.458 | 6 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.814 | 208 | 0.99 | 0.262 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.082 | 197 | 1.00 | 0.900 | 0.400 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.643 | 1,554 | 0.98 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.387 | 2,584 | 1.00 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 6.984 | 143 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 1T | 5.591 | 179 | 0.99 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 1.190 | 840 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 1T | 3.638 | 275 | 0.99 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 2.110 | 474 | 1.01 | 0.999 | 0.990 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 16.859 | 59 | 0.99 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 191.201 | 5 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.885 | 205 | 1.01 | 0.508 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 6.150 | 163 | 1.00 | 0.883 | 0.360 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.658 | 1,520 | 1.01 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.392 | 2,549 | 1.00 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 12.691 | 79 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 1T | 10.635 | 94 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.826 | 1,210 | 0.98 | 0.997 | 0.970 | — | 30.0 |
| 50% | System-X filtered (ord) | 1T | 3.639 | 275 | 1.00 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.049 | 0.066 | 19,796 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.047 | 0.065 | 20,517 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.777 | 0.938 | 1,246 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.772 | 0.882 | 1,274 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 5.256 | 5.554 | 189 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.382 | 5.721 | 185 | 1.01 | 0.934 | 0.640 | 0.640 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.673 | 0.996 | 1,449 | 1.00 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.394 | 0.567 | 2,482 | 1.00 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.019 | 0.027 | 50,792 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.256 | 0.285 | 3,904 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.261 | 0.285 | 3,833 | 1.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 1T | 306.179 | 312.268 | 3 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-9 (indexed metadata, exact) | 1T | 129.002 | 132.245 | 8 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.069 | 0.100 | 13,973 | 0.99 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.142 | 0.170 | 6,851 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.196 | 0.227 | 4,977 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.933 | 1.137 | 1,057 | 0.96 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.969 | 1.136 | 1,017 | 1.04 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 5.962 | 6.223 | 166 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.555 | 5.977 | 179 | 1.01 | 0.974 | 0.830 | 0.820 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.677 | 0.999 | 1,446 | 1.02 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.403 | 0.573 | 2,447 | 1.00 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.123 | 0.139 | 7,995 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.786 | 0.842 | 1,263 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.860 | 0.981 | 1,152 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 1T | 320.044 | 342.777 | 3 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-9 (indexed metadata, exact) | 1T | 150.315 | 155.808 | 7 | 1.00 | 1.000 | 1.000 | 0.920 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.162 | 0.197 | 6,114 | 0.99 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.584 | 0.696 | 1,715 | 1.02 | 0.999 | 0.990 | 0.990 |
| 5% | Engine-1 Embedded exact (FP32) | 1T | 0.931 | 1.077 | 1,070 | 1.03 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 1.445 | 1.881 | 683 | 1.02 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 2.289 | 2.846 | 433 | 1.02 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 9.106 | 9.461 | 110 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.984 | 6.328 | 166 | 1.01 | 0.991 | 0.940 | 0.940 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.686 | 0.994 | 1,431 | 1.00 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.402 | 0.601 | 2,439 | 1.02 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.622 | 0.857 | 1,579 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 HNSW (efS=128, iterative) | srv | 6.950 | 12.661 | 137 | 1.01 | 0.991 | 0.930 | 0.930 |
| 5% | Engine-6 exact (FP32) | srv | 3.813 | 4.504 | 259 | 0.99 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 1T | 328.817 | 338.534 | 3 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-9 (indexed metadata, exact) | 1T | 156.030 | 159.482 | 6 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (1T) | 1T | 0.431 | 0.498 | 2,295 | 0.99 | 1.000 | 1.000 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.682 | 0.842 | 1,455 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 2.565 | 3.016 | 392 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 2.249 | 2.848 | 441 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv | 4.258 | 5.102 | 233 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 12.763 | 13.619 | 78 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 15.597 | 21.335 | 63 | 1.00 | 0.989 | 0.930 | 0.920 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.692 | 0.994 | 1,412 | 1.00 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.405 | 0.612 | 2,421 | 1.01 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.416 | 1.781 | 696 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 4.365 | 9.111 | 212 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-6 exact (FP32) | srv | 8.265 | 9.151 | 120 | 1.02 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 1T | 345.559 | 352.808 | 3 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-9 (indexed metadata, exact) | 1T | 158.365 | 161.916 | 6 | 1.00 | 1.000 | 1.000 | 1.000 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.521 | 0.625 | 1,908 | 1.01 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.940 | 1.206 | 1,053 | 1.03 | 0.998 | 0.980 | 0.960 |
| 25% | Engine-1 Embedded exact (FP32) | 1T | 7.576 | 9.947 | 132 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 2.691 | 3.311 | 371 | 1.00 | 0.977 | 0.820 | 0.810 |
| 25% | Engine-1 exact=True (FP32) | srv | 14.889 | 17.991 | 67 | 0.99 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 20.301 | 23.527 | 49 | 0.99 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 19.504 | 22.933 | 51 | 1.00 | 0.994 | 0.960 | 0.940 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.721 | 1.044 | 1,367 | 0.99 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.435 | 0.634 | 2,267 | 1.00 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 3.770 | 4.811 | 262 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 HNSW (efS=128, iterative) | srv | 3.997 | 6.275 | 246 | 1.01 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-6 exact (FP32) | srv | 20.668 | 23.378 | 48 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 1T | 366.077 | 381.605 | 3 | 1.00 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-9 (indexed metadata, exact) | 1T | 165.958 | 169.625 | 6 | 1.00 | 1.000 | 1.000 | 0.920 |
| 25% | System-X VerifiedStore (1T) | 1T | 1.165 | 1.623 | 842 | 0.99 | 0.998 | 0.980 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 1.263 | 1.922 | 780 | 1.02 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 Embedded exact (FP32) | 1T | 14.891 | 18.186 | 67 | 0.99 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 3.592 | 4.780 | 273 | 1.01 | 0.994 | 0.940 | 0.920 |
| 50% | Engine-1 exact=True (FP32) | srv | 21.680 | 25.141 | 46 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 32.319 | 35.355 | 31 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 17.072 | 18.333 | 59 | 1.00 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.760 | 1.239 | 1,271 | 0.99 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.457 | 0.709 | 2,157 | 0.99 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 7.615 | 10.151 | 130 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 HNSW (efS=128, iterative) | srv | 5.375 | 8.888 | 183 | 1.00 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-6 exact (FP32) | srv | 39.050 | 42.903 | 26 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 1T | 454.510 | 466.562 | 2 | 1.00 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-9 (indexed metadata, exact) | 1T | 178.190 | 181.772 | 6 | 1.00 | 1.000 | 1.000 | 1.000 |
| 50% | System-X VerifiedStore (1T) | 1T | 2.516 | 2.908 | 393 | 0.98 | 0.998 | 0.980 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.766 | 0.886 | 1,311 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 13.559 | 16.637 | 73 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 2.540 | 3.069 | 393 | 0.99 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 exact=True (FP32) | srv | 15.325 | 18.066 | 65 | 0.99 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 164.249 | 176.410 | 6 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 9.645 | 10.937 | 103 | 1.00 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.645 | 0.993 | 1,521 | 0.98 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.393 | 0.558 | 2,507 | 1.00 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 14.767 | 16.453 | 67 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 3.880 | 6.122 | 250 | 1.01 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 55.827 | 59.241 | 18 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 1T | 2.603 | 3.588 | 379 | 1.02 | 0.997 | 0.970 | 0.970 |
| 100% | Engine-9 (indexed metadata, exact) | 1T | 118.249 | 121.527 | 8 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 4.184 | 4.893 | 235 | 1.03 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 602.94 | 599.1–617.2 (n=3) | 1576.13 | 668.3 | — | 91.7 | 116.4 | 643.6 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 27.07 | 26.9–27.9 (n=3) | 50.10 | 21.4 | — | 645.3 | 46.1 | 620.6 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 27.77 | 27.5–27.9 (n=3) | 50.23 | 21.4 | — | 645.3 | 46.1 | 620.6 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 406.75 | 401.6–436.6 (n=3) | 321.91 | 708.3 | — | 28.2 | 59.6 | 676.9 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 19.82 | 19.6–20.1 (n=3) | 7.71 | 174.8 | — | 308.8 | 176.1 | 307.5 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 38.98 | 38.8–39.6 (n=3) | 7.34 | 187.7 | — | 293.9 | 189.8 | 291.8 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 20.21 | 20.0–20.8 (n=3) | 55.44 | 6.6 | — | 620.8 | 12.8 | 614.6 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 235.56 | 231.9–236.6 (n=3) | 28.31 | 621.0 | — | 6.4 | 627.1 | 0.3 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 601.66 | 592.7–609.8 (n=3) | 336.53 | 288.8 | — | 91.7 | 116.9 | 263.7 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 27.07 | 27.1–27.2 (n=3) | 15.26 | 21.4 | — | 184.2 | 46.0 | 159.5 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 27.41 | 27.2–27.8 (n=3) | 15.41 | 21.4 | — | 184.2 | 46.0 | 159.5 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 403.66 | 402.0–408.2 (n=3) | 128.46 | 247.5 | — | 28.2 | 59.6 | 216.1 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 9.62 | 9.1–9.8 (n=3) | 2.30 | 45.2 | — | 78.6 | 46.5 | 77.2 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 23.52 | 22.2–25.3 (n=3) | 2.37 | 58.1 | — | 80.2 | 60.2 | 78.0 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 20.16 | 20.0–22.1 (n=3) | 14.35 | 6.6 | — | 160.0 | 12.8 | 153.8 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 77.37 | 77.0–77.5 (n=3) | 6.86 | 160.2 | — | 6.4 | 166.3 | 0.3 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 598.99 | 595.7–607.1 (n=3) | 431.20 | 766.1 | — | 91.7 | 116.3 | 741.6 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 43.96 | 43.3–44.8 (n=3) | 55.13 | 47.6 | — | 567.1 | 89.1 | 525.7 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 44.89 | 44.8–45.3 (n=3) | 54.97 | 47.6 | — | 567.1 | 89.1 | 525.7 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 150.78 | 148.0–151.7 (n=3) | 8.43 | 289.7 | — | 268.3 | 291.8 | 266.2 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 19.90 | 19.7–20.7 (n=3) | 45.17 | 6.6 | — | 518.5 | 12.8 | 512.3 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 200.63 | 199.0–204.3 (n=3) | 23.04 | 518.6 | — | 6.5 | 524.7 | 0.4 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 135.7 | 4.366 | 0.771 | 0.014 | 0.013 | 0.005 |
| System-X (every_op) | 124.2 | 7.801 | 0.734 | 1.088 | 1.037 | 0.991 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.40 | 3.89 | 661.1 |
| Engine-3 HNSW delete (full rebuild) | 6071.06 | 6071.06 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 5.15 | 5.46 | 192.3 |
| Engine-8 delete | 8.72 | 40.87 | 101.5 |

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
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 6.42 | 0.974 | 1.371 | 0.852 | 0.4014 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 6.42 | 4.911 | 5.404 | 0.972 | 0.4069 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 2.629 | 3.106 | 0.927 | 0.4031 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 8.49 | 6.567 | 7.419 | 0.972 | 0.4069 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.37 | 1.565 | 1.887 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 6.42 | 0.604 | 0.993 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 8.49 | 1.342 | 2.363 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.37 | 0.364 | 0.631 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 0.64 | 0.347 | 0.440 | 0.980 | 0.7192 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 0.64 | 0.438 | 0.522 | 0.987 | 0.7219 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 1.424 | 1.567 | 0.977 | 0.7223 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.78 | 1.447 | 1.601 | 0.987 | 0.7215 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.28 | 0.343 | 0.417 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 0.64 | 0.095 | 0.164 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.78 | 0.753 | 4.999 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.28 | 0.058 | 0.099 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.39 | 0.45 | 2,517 | 1.000 | — | 1.14 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.50 | 0.72 | 1,907 | 1.000 | — | 1.57 |
| 1% | 1 | Engine-10 InMemory (BF) | 22.08 | 30.08 | 43 | 1.000 | — | 2301.52 |
| 1% | 1 | Engine-2 (async) Flat | 8.35 | 8.88 | 120 | 1.000 | — | 3.89 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 4.61 | 5.38 | 217 | 0.900 | — | 3.13 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.29 | 0.46 | 3,125 | 1.000 | — | 1.19 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 2.34 | 5.51 | 3,188 | 1.000 | — | 1.68 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 3.20 | 7.95 | 2,237 | 1.000 | — | 2.66 |
| 1% | 8 | Engine-10 InMemory (BF) | 22.60 | 29.92 | 43 | 1.000 | — | 2351.87 |
| 1% | 8 | Engine-2 (async) Flat | 69.43 | 87.45 | 114 | 1.000 | — | 7.12 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 24.08 | 28.07 | 328 | 0.900 | — | 8.18 |
| 1% | 8 | System-X (async) (mmap, coal) | 1.01 | 4.99 | 5,020 | 1.000 | — | 12.35 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.85 | 0.99 | 1,167 | 0.980 | — | 1.69 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 4.03 | 4.57 | 256 | 1.000 | — | 3.69 |
| 10% | 1 | Engine-10 InMemory (BF) | 34.27 | 39.14 | 29 | 1.000 | — | 3483.45 |
| 10% | 1 | Engine-2 (async) Flat | 14.52 | 17.45 | 68 | 1.000 | — | 4.40 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 9.94 | 13.20 | 100 | 0.950 | — | 4.22 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.86 | 1.33 | 1,071 | 0.990 | — | 1.78 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 6.22 | 13.63 | 1,282 | 0.980 | — | 2.84 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 31.31 | 36.86 | 259 | 1.000 | — | 2.97 |
| 10% | 8 | Engine-10 InMemory (BF) | 34.34 | 39.24 | 29 | 1.000 | — | 3492.50 |
| 10% | 8 | Engine-2 (async) Flat | 127.36 | 144.66 | 62 | 1.000 | — | 7.66 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 63.21 | 75.73 | 125 | 0.950 | — | 8.53 |
| 10% | 8 | System-X (async) (mmap, coal) | 4.16 | 8.25 | 1,842 | 0.990 | — | 11.91 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.97 | 1.17 | 1,031 | 0.990 | — | 1.82 |
| none | 1 | Engine-1 (async) exact (FP32) | 14.15 | 16.62 | 70 | 1.000 | — | 4.37 |
| none | 1 | Engine-10 InMemory (BF) | 85.67 | 101.85 | 11 | 1.000 | — | 8707.43 |
| none | 1 | Engine-2 (async) Flat | 160.90 | 202.57 | 6 | 1.000 | — | 100.30 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 6.16 | 21.92 | 125 | 0.820 | — | 9.11 |
| none | 1 | System-X (async) (mmap, coal) | 3.72 | 3.90 | 268 | 1.000 | — | 3.10 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 7.50 | 11.15 | 1,055 | 0.990 | — | 3.89 |
| none | 8 | Engine-1 (async) exact (FP32) | 113.44 | 127.68 | 70 | 1.000 | — | 4.55 |
| none | 8 | Engine-10 InMemory (BF) | 87.05 | 90.00 | 11 | 1.000 | — | 8717.10 |
| none | 8 | Engine-2 (async) Flat | 1308.10 | 1681.49 | 6 | 1.000 | — | 460.21 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 32.52 | 35.43 | 244 | 0.820 | — | 4.64 |
| none | 8 | System-X (async) (mmap, coal) | 11.79 | 14.02 | 646 | 1.000 | — | 3.64 |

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
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 384.0 | 10.29 | 0.361 | 0.467 | 2,729 | 2.65 | 0.9950 | 0.970 | 0.970 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 384.0 | 10.29 | 0.345 | 0.450 | 2,861 | 2.62 | 0.9500 | 0.580 | 0.580 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 384.0 | 10.29 | 6.944 | 7.012 | 144 | 2.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.08 | 7.181 | 7.261 | 139 | 3.97 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.41 | 1.032 | 1.189 | 962 | 3.61 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 87.6 | 0.82 | 1.074 | 1.223 | 922 | 3.51 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 1.103 | 1.298 | 922 | 1.75 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 1.061 | 1.280 | 942 | 1.77 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 5.891 | 6.271 | 168 | 2.59 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.71 | 23.844 | 24.222 | 42 | 0.89 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 131.72 | 0.501 | 0.682 | 1,979 | 3.46 | 0.9965 | 0.970 | 0.965 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 131.72 | 0.483 | 0.677 | 2,048 | 3.45 | 0.9405 | 0.465 | 0.470 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.74 | 68.004 | 70.176 | 15 | 3.96 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.48 | 9.977 | 10.551 | 100 | 3.91 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 1.128 | 1.518 | 881 | 1.92 | 0.9940 | 0.955 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 1.115 | 1.373 | 895 | 1.91 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 768.0 | 25.31 | 1.100 | 1.362 | 932 | 2.71 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 768.0 | 25.31 | 1.075 | 1.326 | 957 | 2.72 | 0.9820 | 0.830 | 0.830 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 768.0 | 25.31 | 13.552 | 14.199 | 74 | 2.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.15 | 13.680 | 15.224 | 73 | 3.95 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.86 | 2.212 | 2.325 | 451 | 3.81 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.0 | 1.59 | 2.076 | 2.327 | 476 | 3.72 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 1.761 | 2.686 | 568 | 2.11 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 1.728 | 2.074 | 585 | 2.09 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 14.442 | 14.678 | 69 | 1.97 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 155.14 | 1.213 | 1.642 | 838 | 3.55 | 0.9945 | 0.950 | 0.945 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 155.14 | 1.181 | 1.614 | 862 | 3.57 | 0.9815 | 0.820 | 0.825 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.76 | 66.552 | 68.983 | 15 | 3.96 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.43 | 9.473 | 9.711 | 105 | 3.91 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 1.962 | 2.434 | 519 | 2.23 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 1.954 | 2.424 | 521 | 2.21 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 4T | 10.0 | 0.10 | 0.277 | 0.297 | 3,611 | 1.19 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 8.0 | 0.00 | 0.269 | 0.285 | 3,727 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 2.3 | 0.01 | 0.083 | 0.111 | 11,934 | 0.99 | 0.9990 | 0.990 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 2.3 | 0.03 | 0.093 | 0.122 | 10,614 | 1.02 | 0.9990 | 0.990 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.651 | 0.757 | 1,520 | 1.41 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.05 | 1.161 | 1.212 | 859 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 640.0 | 47.55 | 0.256 | 0.313 | 3,947 | 2.76 | 0.9968 | 0.978 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 640.0 | 47.55 | 0.251 | 0.302 | 4,046 | 2.76 | 0.9672 | 0.684 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.12 | 19.841 | 22.032 | 50 | 3.93 | 1.0000 | 1.000 | — | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 2.52 | 2.361 | 2.565 | 422 | 3.81 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 0.999 | 1.094 | 1,016 | 1.56 | 0.9988 | 0.996 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 0.994 | 1.077 | 1,023 | 1.61 | 0.9692 | 0.708 | — | No (ANN+INT8) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 524.7 | 0.32 | 0.575 | 1.131 | 1,638 | — | 0.9800 | 0.870 | 0.870 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.32 | 2.162 | 5.315 | 435 | — | 0.9960 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.43 | 0.233 | 0.302 | 4,216 | — | 0.9560 | 0.720 | 0.720 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.43 | 0.677 | 0.809 | 1,454 | — | 0.9730 | 0.800 | 0.800 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.32 | 0.254 | 0.410 | 3,796 | — | 0.9620 | 0.690 | 0.690 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.32 | 0.752 | 1.582 | 1,258 | — | 0.9780 | 0.790 | 0.790 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.32 | 0.161 | 0.243 | 6,072 | — | 0.9240 | 0.540 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.32 | 0.219 | 0.375 | 4,378 | — | 0.9640 | 0.700 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.41 | 3.776 | 3.903 | 265 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.41 | 1.048 | 1.174 | 955 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.75 | 1.216 | 1.898 | 812 | — | 0.9525 | 0.725 | 0.720 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.75 | 14.891 | 30.757 | 63 | — | 0.9935 | 0.940 | 0.935 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 15.24 | 0.764 | 0.865 | 1,302 | — | 0.9245 | 0.565 | 0.570 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 15.24 | 6.822 | 8.011 | 145 | — | 0.9595 | 0.700 | 0.705 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 5.17 | 0.779 | 0.991 | 1,269 | — | 0.9375 | 0.590 | 0.595 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 5.17 | 6.521 | 11.418 | 148 | — | 0.9725 | 0.740 | 0.745 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.83 | 0.305 | 0.546 | 3,223 | — | 0.9060 | 0.485 | 0.490 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.83 | 0.422 | 0.677 | 2,302 | — | 0.9375 | 0.590 | 0.595 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 4.45 | 35.482 | 36.121 | 28 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.45 | 9.855 | 10.319 | 101 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.55 | 0.846 | 1.431 | 1,171 | — | 0.9690 | 0.770 | 0.770 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.55 | 3.460 | 7.429 | 273 | — | 0.9970 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 4.05 | 0.539 | 0.681 | 1,837 | — | 0.9500 | 0.630 | 0.630 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 4.05 | 1.054 | 1.509 | 912 | — | 0.9770 | 0.770 | 0.770 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.56 | 0.416 | 0.610 | 2,374 | — | 0.9620 | 0.700 | 0.700 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.56 | 1.252 | 2.395 | 776 | — | 0.9880 | 0.880 | 0.880 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.57 | 0.238 | 0.394 | 3,961 | — | 0.9230 | 0.540 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.57 | 0.333 | 0.521 | 2,921 | — | 0.9590 | 0.700 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.86 | 7.408 | 7.610 | 135 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.86 | 2.162 | 2.286 | 465 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.70 | 1.413 | 2.331 | 674 | — | 0.9385 | 0.645 | 0.645 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.70 | 13.961 | 24.443 | 70 | — | 0.9980 | 0.980 | 0.975 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.74 | 1.213 | 1.435 | 816 | — | 0.9200 | 0.505 | 0.505 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.74 | 4.897 | 7.037 | 195 | — | 0.9800 | 0.810 | 0.815 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.90 | 1.006 | 1.276 | 978 | — | 0.9350 | 0.610 | 0.610 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.90 | 5.663 | 8.973 | 173 | — | 0.9910 | 0.910 | 0.905 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.99 | 0.393 | 0.620 | 2,518 | — | 0.8875 | 0.460 | 0.460 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.99 | 0.541 | 0.902 | 1,803 | — | 0.9330 | 0.615 | 0.615 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 4.65 | 36.323 | 37.896 | 28 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.65 | 10.361 | 10.900 | 96 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.107 | 0.182 | 9,220 | — | 0.9910 | 0.930 | 0.920 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.173 | 0.287 | 5,714 | — | 0.9983 | 0.983 | 0.973 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.058 | 0.081 | 16,789 | — | 0.9487 | 0.550 | 0.553 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.084 | 0.107 | 11,607 | — | 0.9530 | 0.570 | 0.573 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.052 | 0.081 | 19,144 | — | 0.9760 | 0.780 | 0.780 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.078 | 0.123 | 12,500 | — | 0.9830 | 0.830 | 0.830 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.036 | 0.058 | 27,691 | — | 0.9367 | 0.600 | 0.603 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.053 | 0.084 | 18,896 | — | 0.9517 | 0.657 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.084 | 0.114 | 11,749 | — | 0.9990 | 0.990 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 695.1 | 1.31 | 0.435 | 0.577 | 2,323 | — | 0.9574 | 0.720 | — | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.31 | 8.062 | 11.574 | 121 | — | 0.9982 | 0.988 | — | Prob (Prob) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.35 | 0.213 | 0.250 | 4,762 | — | 0.9354 | 0.520 | — | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.35 | 3.380 | 4.464 | 292 | — | 0.9686 | 0.696 | — | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.34 | 0.117 | 0.153 | 8,555 | — | 0.8806 | 0.358 | — | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.34 | 0.179 | 0.224 | 5,658 | — | 0.9356 | 0.522 | — | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.47 | 8.060 | 8.220 | 124 | — | 0.9992 | 0.998 | — | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 2.47 | 2.383 | 2.523 | 419 | — | 0.9992 | 0.998 | — | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.094 | 0.135 | 0.096 | 10,367 | 2.41 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.128 | 0.155 | 0.130 | 7,708 | 2.28 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.624 | 0.715 | 0.628 | 1,592 | 1.31 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.682 | 0.785 | 0.687 | 1,457 | 1.38 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.336 | 0.354 | 0.334 | 2,997 | 1.01 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 1 | none | 0.262 | 0.322 | 0.263 | 3,808 | 1.02 | 0.990 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.436 | 0.495 | 0.055 | 18,242 | 1.88 | 1.000 | 0.990 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 11.677 | 11.910 | 0.046 | 21,920 | 1.74 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.572 | 0.613 | 0.072 | 13,976 | 1.83 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 256 | native | 14.327 | 14.417 | 0.056 | 17,872 | 1.71 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.237 | 3.713 | 0.407 | 2,459 | 1.21 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 85.888 | 123.082 | 0.372 | 2,691 | 1.18 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 3.339 | 3.775 | 0.419 | 2,384 | 1.26 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 86.708 | 118.753 | 0.355 | 2,820 | 1.22 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.672 | 0.751 | 0.085 | 11,773 | 3.95 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 256 | native | 20.323 | 20.734 | 0.079 | 12,580 | 3.90 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 8 | native | 1.406 | 1.586 | 0.176 | 5,690 | 3.74 | 0.080 | 0.080 |
| Engine-3 HNSW efS128 | 256 | native | 38.801 | 39.378 | 0.152 | 6,598 | 3.91 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 3.220 | 3.543 | 0.404 | 2,477 | 3.14 | 1.000 | 0.990 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 97.138 | 97.706 | 0.379 | 2,640 | 3.50 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.996 | 1.260 | 0.125 | 7,969 | 2.62 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 27.842 | 52.475 | 0.114 | 8,768 | 2.77 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 8 | native | 0.564 | 0.624 | 0.071 | 14,175 | 1.64 | 0.990 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 9.552 | 10.070 | 0.037 | 26,725 | 2.62 | 0.990 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.101 | 0.131 | 0.173 | 5,777 | 2.33 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.138 | 0.163 | 0.214 | 4,683 | 2.26 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.483 | 3.441 | 0.427 | 2,343 | 2.43 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 1.531 | 3.327 | 0.439 | 2,277 | 2.58 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.329 | 0.396 | 0.086 | 11,611 | 3.93 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.634 | 0.915 | 0.167 | 5,999 | 3.94 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 1.492 | 2.219 | 0.374 | 2,673 | 3.52 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.390 | 0.837 | 0.107 | 9,307 | 2.84 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.349 | 21.445 | 0.359 | 2,782 | 1.01 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.267 | 20.942 | 0.273 | 3,660 | 1.01 | 0.850 | 0.860 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.324 | 0.460 | 0.088 | 11,385 | 3.72 | 0.990 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.111 | 0.124 | 0.111 | 8,984 | 1.90 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.137 | 0.154 | 0.138 | 7,232 | 1.76 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.597 | 0.708 | 0.603 | 1,660 | 1.30 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.623 | 0.726 | 0.628 | 1,593 | 1.28 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.268 | 0.280 | 0.267 | 3,740 | 0.99 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.068 | 0.092 | 0.070 | 14,388 | 1.01 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.561 | 0.608 | 0.071 | 14,172 | 1.23 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 15.935 | 16.056 | 0.062 | 16,060 | 1.07 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.787 | 0.846 | 0.099 | 10,141 | 1.15 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 23.058 | 23.299 | 0.090 | 11,092 | 1.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.183 | 3.652 | 0.400 | 2,498 | 1.17 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 84.477 | 114.054 | 0.346 | 2,893 | 1.15 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 3.291 | 3.753 | 0.414 | 2,418 | 1.18 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 86.084 | 116.393 | 0.352 | 2,844 | 1.17 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.539 | 0.758 | 0.069 | 14,597 | 3.90 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 17.432 | 17.667 | 0.067 | 14,875 | 3.79 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.402 | 1.608 | 0.176 | 5,690 | 3.72 | 0.110 | 0.110 |
| Engine-3 HNSW efS128 | 256 | native | 38.605 | 39.097 | 0.151 | 6,633 | 3.92 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 3.156 | 3.573 | 0.394 | 2,538 | 3.15 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 97.745 | 124.742 | 0.395 | 2,529 | 3.35 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.951 | 1.146 | 0.119 | 8,414 | 2.61 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 26.684 | 49.987 | 0.109 | 9,154 | 2.76 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 8 | native | 0.331 | 0.393 | 0.042 | 23,670 | 2.52 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 8.587 | 21.750 | 0.036 | 28,095 | 2.50 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.120 | 0.138 | 0.188 | 5,314 | 1.91 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.145 | 0.166 | 0.215 | 4,648 | 1.79 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.444 | 3.501 | 0.419 | 2,384 | 2.35 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 1.460 | 3.482 | 0.427 | 2,344 | 2.34 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.269 | 0.349 | 0.071 | 14,054 | 3.91 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.633 | 0.907 | 0.167 | 5,978 | 3.88 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 1.537 | 2.333 | 0.376 | 2,661 | 3.45 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.362 | 0.752 | 0.099 | 10,072 | 2.84 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.334 | 21.297 | 0.344 | 2,905 | 1.01 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.261 | 16.111 | 0.268 | 3,727 | 1.01 | 0.920 | 0.920 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.093 | 0.168 | 0.025 | 39,259 | 3.55 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.686 | 0.827 | 0.683 | 1,465 | 2.57 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 6.968 | 7.051 | 6.971 | 143 | 2.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.239 | 1.444 | 1.247 | 802 | 1.87 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 6.233 | 6.376 | 6.245 | 160 | 2.46 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 7.250 | 7.367 | 7.262 | 138 | 3.97 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 1.107 | 1.264 | 1.115 | 897 | 3.53 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 5.010 | 5.428 | 0.625 | 1,600 | 2.49 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 154.039 | 156.260 | 0.604 | 1,657 | 2.51 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 38.658 | 38.821 | 4.809 | 208 | 2.01 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 1038.514 | 1039.139 | 4.057 | 246 | 1.99 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 7.711 | 8.320 | 0.963 | 1,038 | 1.96 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 171.330 | 179.608 | 0.675 | 1,481 | 2.54 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 31.382 | 31.871 | 3.924 | 255 | 2.53 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 669.618 | 698.130 | 2.642 | 379 | 3.48 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 9.669 | 9.754 | 1.211 | 826 | 3.98 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 134.592 | 134.649 | 0.526 | 1,902 | 3.99 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.393 | 1.609 | 0.174 | 5,731 | 3.75 | 0.980 | 0.980 |
| Engine-3 HNSW efS128 | 256 | native | 38.603 | 39.766 | 0.151 | 6,606 | 3.88 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 8 | native | 3.429 | 4.131 | 0.430 | 2,326 | 3.32 | 0.950 | 0.950 |
| Engine-4 HNSW f32 efS128 | 256 | native | 90.828 | 92.888 | 0.355 | 2,814 | 3.86 | 0.950 | 0.950 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 30.167 | 34.877 | 3.818 | 262 | 3.84 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 978.063 | 984.519 | 3.824 | 262 | 3.90 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.056 | 1.223 | 0.133 | 7,533 | 3.10 | 0.950 | 0.950 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 27.126 | 28.261 | 0.106 | 9,408 | 3.63 | 0.950 | 0.950 |
| System-X VerifiedStore (mmap) | 8 | native | 3.620 | 3.892 | 0.453 | 2,206 | 3.53 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 86.028 | 86.597 | 0.336 | 2,976 | 3.57 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.699 | 27.442 | 0.727 | 1,376 | 2.58 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 21.193 | 70.940 | 7.064 | 142 | 2.03 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.720 | 5.466 | 0.746 | 1,341 | 3.27 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 15.915 | 24.061 | 4.035 | 248 | 3.92 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 26.326 | 33.974 | 6.618 | 151 | 3.99 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.630 | 0.905 | 0.164 | 6,079 | 3.93 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 6.028 | 7.418 | 1.511 | 662 | 1.05 | 0.950 | 0.950 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 14.868 | 18.615 | 3.775 | 265 | 3.91 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.378 | 0.568 | 0.099 | 10,104 | 3.84 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 2.365 | 49.908 | 2.250 | 444 | 1.00 | 0.970 | 0.970 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.759 | 33.505 | 0.783 | 1,277 | 1.01 | 0.790 | 0.790 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.872 | 11.580 | 1.077 | 929 | 3.56 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.330 | 0.379 | 0.330 | 3,034 | 3.16 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.668 | 1.180 | 0.709 | 1,410 | 3.32 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.408 | 1.694 | 1.413 | 708 | 1.51 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.957 | 2.604 | 1.971 | 507 | 2.00 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.690 | 3.834 | 3.697 | 271 | 1.00 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 1 | none | 1.067 | 1.184 | 1.073 | 932 | 3.30 | 0.995 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 1.510 | 1.588 | 0.190 | 5,256 | 3.39 | 1.000 | 0.995 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 42.281 | 44.011 | 0.166 | 6,035 | 3.43 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 8 | native | 2.743 | 3.117 | 0.345 | 2,900 | 3.59 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 256 | native | 61.727 | 62.928 | 0.242 | 4,136 | 3.57 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 5.797 | 6.414 | 0.725 | 1,379 | 1.59 | 0.999 | 0.994 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 129.350 | 167.318 | 0.540 | 1,851 | 1.92 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 7.443 | 10.022 | 0.939 | 1,065 | 1.90 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 152.089 | 155.585 | 0.595 | 1,680 | 2.33 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 8 | native | 6.095 | 6.839 | 0.770 | 1,298 | 3.97 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 256 | native | 195.403 | 196.468 | 0.762 | 1,313 | 3.97 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 8 | native | 1.950 | 2.501 | 0.244 | 4,099 | 3.60 | 0.046 | 0.046 |
| Engine-3 HNSW efS128 | 256 | native | 53.687 | 56.871 | 0.211 | 4,734 | 3.88 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 38.617 | 39.006 | 4.821 | 207 | 3.52 | 1.000 | 0.995 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 1209.201 | 1226.045 | 4.732 | 211 | 3.54 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 2.782 | 3.900 | 0.384 | 2,606 | 3.15 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 100.364 | 136.948 | 0.411 | 2,430 | 2.99 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 8 | native | 1.700 | 1.815 | 0.214 | 4,681 | 3.12 | 0.995 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 22.129 | 22.311 | 0.086 | 11,585 | 2.87 | 0.995 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.327 | 0.381 | 0.414 | 2,414 | 3.08 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.622 | 0.840 | 0.750 | 1,333 | 3.28 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.514 | 4.783 | 0.680 | 1,471 | 3.18 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 4.081 | 7.687 | 1.092 | 916 | 3.43 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 3.325 | 4.083 | 0.854 | 1,171 | 3.91 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.855 | 1.385 | 0.228 | 4,387 | 3.88 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 18.753 | 21.418 | 4.683 | 214 | 3.56 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.303 | 3.289 | 0.395 | 2,530 | 3.03 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 3.634 | 46.147 | 3.027 | 330 | 1.01 | 0.966 | 0.962 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 2.508 | 56.222 | 2.427 | 412 | 1.01 | 0.824 | 0.821 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.908 | 8.464 | 1.026 | 975 | 3.40 | 0.995 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.603 | 0.701 | 0.600 | 1,668 | 1.16 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.240 | 1.307 | 1.242 | 805 | 1.09 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.321 | 1.541 | 1.322 | 757 | 1.37 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.278 | 1.600 | 1.289 | 776 | 1.58 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.651 | 2.707 | 2.653 | 377 | 1.00 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 1 | none | 0.190 | 0.238 | 0.191 | 5,231 | 2.17 | 0.997 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 4.363 | 4.626 | 0.544 | 1,837 | 1.04 | 0.999 | 0.996 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 137.094 | 138.631 | 0.537 | 1,863 | 0.99 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 8 | native | 7.858 | 7.951 | 0.983 | 1,017 | 1.02 | 1.000 | 0.997 |
| Engine-1 Embedded exact (FP32) | 256 | native | 210.943 | 210.946 | 0.824 | 1,214 | 1.01 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 5.723 | 6.726 | 0.720 | 1,389 | 1.43 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 121.322 | 163.779 | 0.515 | 1,943 | 1.78 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 7.169 | 7.793 | 0.898 | 1,113 | 1.57 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 142.891 | 185.968 | 0.600 | 1,667 | 2.02 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 8 | native | 5.421 | 6.202 | 0.681 | 1,468 | 3.88 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 256 | native | 166.558 | 168.772 | 0.649 | 1,541 | 3.91 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 8 | native | 1.942 | 2.513 | 0.243 | 4,112 | 3.61 | 0.039 | 0.039 |
| Engine-3 HNSW efS128 | 256 | native | 53.689 | 56.377 | 0.210 | 4,756 | 3.90 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 38.445 | 39.004 | 4.784 | 209 | 3.47 | 1.000 | 0.997 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 1166.208 | 1173.937 | 4.558 | 219 | 3.50 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 2.773 | 3.762 | 0.380 | 2,631 | 3.16 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 99.712 | 105.365 | 0.390 | 2,564 | 3.06 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 8 | native | 0.776 | 0.848 | 0.097 | 10,323 | 2.76 | 0.997 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 19.671 | 49.332 | 0.083 | 12,051 | 2.78 | 0.997 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.609 | 0.711 | 0.679 | 1,472 | 1.21 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 1.231 | 1.299 | 1.307 | 765 | 1.10 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.332 | 4.379 | 0.634 | 1,577 | 3.01 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.466 | 4.514 | 0.666 | 1,502 | 3.17 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 2.700 | 2.936 | 0.686 | 1,458 | 3.94 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.851 | 1.332 | 0.226 | 4,422 | 3.86 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 18.193 | 20.751 | 4.514 | 222 | 3.50 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.297 | 3.365 | 0.394 | 2,536 | 3.01 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 3.378 | 49.521 | 2.889 | 346 | 1.01 | 0.965 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 2.455 | 53.946 | 2.362 | 423 | 1.01 | 0.812 | 0.812 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.483 | 0.969 | 0.127 | 7,863 | 3.13 | 0.997 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 1.100 | 1.223 | 1.083 | 923 | 3.70 | 0.989 | 0.982 |
| Engine-1 Embedded exact (FP32) | 1 | none | 35.712 | 37.936 | 35.846 | 28 | 3.95 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.893 | 2.395 | 1.888 | 530 | 2.18 | 0.991 | 0.983 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 53.892 | 57.762 | 54.127 | 18 | 2.62 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 68.704 | 70.112 | 68.764 | 15 | 3.96 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 10.129 | 10.679 | 10.153 | 98 | 3.90 | 0.993 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 8.036 | 8.608 | 1.003 | 997 | 3.78 | 0.989 | 0.982 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 250.105 | 252.133 | 0.978 | 1,022 | 3.81 | 0.989 | 0.982 |
| Engine-1 Embedded exact (FP32) | 8 | native | 199.018 | 201.901 | 24.907 | 40 | 3.93 | 1.000 | 0.993 |
| Engine-1 Embedded exact (FP32) | 256 | native | 5203.301 | 5203.800 | 20.324 | 49 | 3.98 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 11.897 | 12.868 | 1.494 | 670 | 2.33 | 0.991 | 0.983 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 279.535 | 280.110 | 1.089 | 918 | 3.06 | 0.991 | 0.983 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 293.501 | 297.951 | 36.754 | 27 | 2.62 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 5989.712 | 6039.263 | 23.442 | 43 | 3.85 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 8 | native | 92.761 | 94.415 | 11.608 | 86 | 3.98 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 1343.929 | 1344.274 | 5.249 | 191 | 3.98 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 8 | native | 1.973 | 2.488 | 0.246 | 4,070 | 3.57 | 0.927 | 0.920 |
| Engine-3 HNSW efS128 | 256 | native | 54.014 | 57.135 | 0.211 | 4,740 | 3.84 | 0.927 | 0.920 |
| Engine-4 HNSW f32 efS128 | 8 | native | 5.030 | 7.657 | 0.641 | 1,559 | 3.29 | 0.937 | 0.930 |
| Engine-4 HNSW f32 efS128 | 256 | native | 136.997 | 139.836 | 0.535 | 1,870 | 3.85 | 0.937 | 0.930 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 301.476 | 360.677 | 38.935 | 26 | 3.86 | 1.000 | 0.992 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 10010.042 | 10095.749 | 39.093 | 26 | 3.96 | 1.000 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.433 | 1.798 | 0.181 | 5,519 | 3.21 | 0.943 | 0.935 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 38.044 | 39.233 | 0.149 | 6,717 | 3.73 | 0.943 | 0.935 |
| System-X VerifiedStore (mmap) | 8 | native | 28.128 | 29.259 | 3.522 | 284 | 3.90 | 0.993 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 680.285 | 680.734 | 2.653 | 377 | 3.94 | 0.993 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 1.127 | 35.602 | 1.139 | 878 | 3.69 | 0.989 | 0.982 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 110.959 | 470.406 | 36.332 | 28 | 3.96 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 4.676 | 8.737 | 1.226 | 815 | 3.47 | 0.991 | 0.983 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 145.910 | 203.479 | 36.166 | 28 | 3.99 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 272.520 | 293.023 | 68.200 | 15 | 4.00 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.851 | 1.376 | 0.226 | 4,416 | 3.85 | 0.927 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 8.646 | 11.187 | 2.164 | 462 | 1.04 | 0.937 | 0.930 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 145.095 | 180.212 | 37.236 | 27 | 3.96 | 1.000 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.542 | 0.822 | 0.141 | 7,105 | 3.90 | 0.943 | 0.935 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 52.712 | 211.066 | 15.993 | 63 | 1.01 | 0.962 | 0.956 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 24.333 | 83.883 | 6.738 | 148 | 1.01 | 0.790 | 0.788 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 31.336 | 172.364 | 10.060 | 99 | 3.92 | 0.993 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.635 | 1,574 | 1.34 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.676 | 1,479 | 1.40 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 10.344 | 97 | 2.58 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.963 | 252 | 1.69 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.666 | 273 | 1.72 | 0.950 | 0.690 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.376 | 2,662 | 0.99 | 1.000 | 1.000 | — | 987.0 |
| 1% | System-X filtered (ord) | 4T | 0.272 | 3,680 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.850 | 1,177 | 1.51 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 1.217 | 822 | 1.90 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 39.731 | 25 | 2.88 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.279 | 234 | 1.62 | 0.048 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.063 | 246 | 1.75 | 0.940 | 0.590 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.255 | 797 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | System-X filtered (ord) | 4T | 1.383 | 723 | 1.02 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.088 | 919 | 1.63 | 0.998 | 0.980 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 2.320 | 431 | 2.16 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 68.998 | 14 | 2.97 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.762 | 210 | 1.59 | 0.096 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.562 | 219 | 1.72 | 0.923 | 0.520 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 2.793 | 358 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | System-X filtered (ord) | 4T | 0.703 | 1,423 | 3.47 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.278 | 782 | 1.73 | 0.997 | 0.970 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 4.498 | 222 | 2.40 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 116.016 | 9 | 3.18 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 5.077 | 197 | 1.58 | 0.262 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.920 | 203 | 1.72 | 0.900 | 0.400 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 7.868 | 127 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | System-X filtered (ord) | 4T | 1.322 | 756 | 3.49 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.220 | 819 | 1.78 | 0.999 | 0.990 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 6.648 | 150 | 2.63 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 113.825 | 9 | 3.18 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.678 | 214 | 1.62 | 0.508 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 5.372 | 186 | 1.66 | 0.883 | 0.360 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 14.103 | 71 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | System-X filtered (ord) | 4T | 1.316 | 760 | 3.49 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.418 | 2,391 | 2.46 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.442 | 2,263 | 2.56 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto/4C | 7.930 | 126 | 3.25 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.926 | 519 | 3.17 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.816 | 551 | 3.25 | 0.950 | 0.690 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.167 | 5,979 | 3.89 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.101 | 9,915 | 3.87 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.100 | 10,020 | 3.84 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 4T/4C | 1.792 | 558 | 0.82 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 1.435 | 697 | 0.42 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 4T/4C | 0.091 | 11,047 | 3.92 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.480 | 2,083 | 2.95 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.713 | 1,403 | 3.28 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto/4C | 34.031 | 29 | 3.33 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.971 | 507 | 3.21 | 0.048 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.941 | 515 | 3.30 | 0.940 | 0.590 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.167 | 6,004 | 3.94 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.104 | 9,629 | 3.81 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.321 | 3,117 | 3.72 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 4T/4C | 4.663 | 214 | 1.71 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 1.339 | 747 | 0.82 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 4T/4C | 0.368 | 2,714 | 3.94 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.599 | 1,669 | 3.12 | 0.998 | 0.980 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 1.346 | 743 | 3.47 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto/4C | 59.946 | 17 | 3.40 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.103 | 475 | 3.19 | 0.096 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.195 | 456 | 3.20 | 0.923 | 0.520 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.174 | 5,754 | 3.87 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.108 | 9,264 | 3.78 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.680 | 1,471 | 3.86 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 4T/4C | 2.043 | 489 | 1.92 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.878 | 1,138 | 2.86 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 4T/4C | 0.725 | 1,378 | 3.34 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.697 | 1,434 | 3.16 | 0.997 | 0.970 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 2.767 | 361 | 3.83 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto/4C | 107.523 | 9 | 3.43 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.200 | 454 | 3.19 | 0.262 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.315 | 432 | 3.25 | 0.900 | 0.400 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.190 | 5,252 | 3.92 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.116 | 8,628 | 3.92 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 1.902 | 526 | 3.86 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 4T/4C | 1.984 | 504 | 3.25 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.496 | 2,018 | 2.86 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 4T/4C | 1.275 | 784 | 3.58 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.709 | 1,411 | 3.12 | 0.999 | 0.990 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 4.539 | 220 | 3.92 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto/4C | 104.390 | 10 | 3.53 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 2.142 | 467 | 3.19 | 0.508 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 2.419 | 413 | 3.35 | 0.883 | 0.360 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.194 | 5,156 | 3.92 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.118 | 8,450 | 3.94 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 3.407 | 294 | 3.87 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 4T/4C | 2.915 | 343 | 3.70 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.316 | 3,161 | 2.92 | 0.997 | 0.970 | — | 30.0 |
| 50% | System-X filtered (ord) | 4T/4C | 1.251 | 799 | 3.56 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.074 | 0.098 | 13,206 | 2.13 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T | 0.067 | 0.093 | 14,552 | 2.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.636 | 0.824 | 1,512 | 1.24 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.616 | 0.733 | 1,604 | 1.23 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 5.525 | 5.701 | 181 | 1.40 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.098 | 5.410 | 196 | 1.44 | 0.934 | 0.640 | 0.640 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.019 | 0.027 | 51,229 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.147 | 0.170 | 6,743 | 1.05 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T | 0.066 | 0.090 | 14,764 | 1.00 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.124 | 0.148 | 8,056 | 2.25 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T | 0.146 | 0.170 | 6,825 | 2.14 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.687 | 0.809 | 1,442 | 1.33 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.717 | 0.822 | 1,386 | 1.36 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 6.015 | 6.420 | 166 | 1.42 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.184 | 5.465 | 192 | 1.43 | 0.974 | 0.830 | 0.820 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.119 | 0.134 | 8,241 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.674 | 0.707 | 1,480 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T | 0.153 | 0.181 | 6,477 | 1.02 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.325 | 0.340 | 3,077 | 2.14 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T | 0.478 | 0.527 | 2,123 | 2.10 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 0.901 | 1.075 | 1,102 | 1.50 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 1.019 | 1.187 | 976 | 1.60 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 7.639 | 8.055 | 130 | 1.49 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.452 | 5.707 | 184 | 1.44 | 0.991 | 0.940 | 0.940 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.665 | 0.683 | 1,512 | 1.02 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 exact (FP32) | srv | 3.484 | 3.789 | 287 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T | 0.398 | 0.441 | 2,510 | 1.01 | 1.000 | 1.000 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.531 | 0.616 | 1,894 | 2.14 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T | 0.859 | 1.117 | 1,119 | 2.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 1.172 | 1.520 | 847 | 1.66 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv | 1.678 | 1.878 | 601 | 1.73 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 9.157 | 9.510 | 109 | 1.60 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 10.935 | 12.764 | 94 | 1.68 | 0.989 | 0.930 | 0.920 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.240 | 1.387 | 804 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 7.769 | 7.941 | 129 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T | 0.256 | 0.312 | 3,874 | 2.05 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.727 | 0.904 | 1,361 | 2.41 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T | 3.281 | 3.557 | 320 | 1.79 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 1.359 | 1.680 | 730 | 1.58 | 0.977 | 0.820 | 0.810 |
| 25% | Engine-1 exact=True (FP32) | srv | 6.285 | 6.475 | 159 | 2.29 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 11.612 | 11.929 | 86 | 2.19 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 11.215 | 12.934 | 89 | 1.93 | 0.994 | 0.960 | 0.940 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 3.587 | 3.719 | 278 | 0.99 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 exact (FP32) | srv | 20.882 | 21.332 | 48 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | System-X VerifiedStore (4T) | 4T | 0.444 | 0.508 | 2,241 | 2.43 | 0.998 | 0.980 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.983 | 1.270 | 1,007 | 2.41 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 Embedded exact (FP32) | 4T | 6.984 | 7.405 | 145 | 1.73 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.652 | 1.987 | 603 | 1.70 | 0.994 | 0.940 | 0.920 |
| 50% | Engine-1 exact=True (FP32) | srv | 9.181 | 9.466 | 109 | 2.30 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 16.749 | 18.359 | 60 | 2.50 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 10.521 | 11.712 | 95 | 1.82 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 7.161 | 7.328 | 139 | 1.01 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 exact (FP32) | srv | 21.415 | 27.078 | 46 | 0.85 | 1.000 | 1.000 | 0.980 |
| 50% | System-X VerifiedStore (4T) | 4T | 0.813 | 0.950 | 1,216 | 2.59 | 0.998 | 0.980 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.685 | 0.835 | 1,465 | 2.61 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 4T | 7.007 | 7.106 | 143 | 2.03 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 1.259 | 1.443 | 794 | 1.70 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 exact=True (FP32) | srv | 6.796 | 6.915 | 147 | 2.25 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 132.550 | 144.466 | 8 | 1.38 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.621 | 6.495 | 177 | 2.00 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T | 7.334 | 9.358 | 135 | 3.92 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 25.377 | 26.119 | 39 | 0.87 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (4T) | 4T | 1.135 | 1.290 | 877 | 3.49 | 1.000 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.077 | 0.097 | 2,523 | 2.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.072 | 0.094 | 2,560 | 2.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.526 | 3.946 | 2,140 | 2.21 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv/4C | 1.490 | 3.899 | 2,206 | 2.22 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto/4C | 8.420 | 11.878 | 460 | 3.30 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 7.766 | 11.351 | 502 | 3.34 | 0.934 | 0.640 | 0.640 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.647 | 0.946 | 5,854 | 3.93 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.391 | 0.570 | 9,612 | 3.86 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.067 | 0.192 | 38,652 | 1.76 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 4T/4C | 820.145 | 972.800 | 5 | 3.56 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T/4C | 0.147 | 0.316 | 24,035 | 2.48 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.131 | 0.152 | 2,197 | 2.11 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.154 | 0.181 | 2,066 | 2.07 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.646 | 3.603 | 2,083 | 2.43 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv/4C | 1.657 | 3.552 | 2,073 | 2.44 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto/4C | 9.456 | 13.304 | 412 | 3.32 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 7.908 | 12.092 | 485 | 3.30 | 0.974 | 0.830 | 0.820 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.650 | 0.945 | 5,802 | 3.92 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.392 | 0.576 | 9,451 | 3.84 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.119 | 0.205 | 29,807 | 3.88 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 4T/4C | 1278.930 | 1404.427 | 3 | 3.62 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T/4C | 0.167 | 0.272 | 21,821 | 3.80 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.331 | 0.356 | 1,473 | 2.04 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.488 | 0.570 | 1,186 | 2.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.965 | 4.122 | 1,818 | 2.85 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv/4C | 2.146 | 4.204 | 1,674 | 3.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto/4C | 12.386 | 16.442 | 317 | 3.44 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 8.317 | 13.708 | 468 | 3.36 | 0.991 | 0.940 | 0.940 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.651 | 0.951 | 5,744 | 3.91 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.398 | 0.593 | 9,173 | 3.74 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.628 | 0.688 | 6,207 | 3.92 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 4T/4C | 1326.598 | 1449.647 | 3 | 3.61 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T/4C | 0.383 | 0.475 | 9,962 | 3.93 | 1.000 | 1.000 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.535 | 0.644 | 1,129 | 2.07 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.896 | 1.059 | 806 | 2.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv/4C | 2.386 | 4.976 | 1,499 | 3.05 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv/4C | 3.363 | 6.747 | 1,084 | 3.29 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto/4C | 15.697 | 25.626 | 245 | 3.57 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 18.222 | 25.818 | 217 | 3.52 | 0.989 | 0.930 | 0.920 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.658 | 0.942 | 5,723 | 3.92 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.401 | 0.604 | 9,082 | 3.73 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 1.312 | 1.395 | 3,012 | 3.93 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 4T/4C | 1374.281 | 1511.080 | 3 | 3.61 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T/4C | 0.636 | 1.235 | 5,938 | 3.14 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.733 | 0.912 | 911 | 2.31 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T/4C | 2.503 | 3.404 | 320 | 2.09 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv/4C | 2.654 | 5.519 | 1,360 | 3.06 | 0.977 | 0.820 | 0.810 |
| 25% | Engine-1 exact=True (FP32) | srv/4C | 14.378 | 21.022 | 270 | 3.89 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto/4C | 26.671 | 42.390 | 145 | 3.74 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 21.144 | 28.106 | 187 | 3.70 | 0.994 | 0.960 | 0.940 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.677 | 0.972 | 5,582 | 3.94 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.414 | 0.611 | 8,991 | 3.86 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 3.609 | 3.893 | 1,097 | 3.94 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 4T/4C | 1462.289 | 1682.981 | 3 | 3.63 | 0.999 | 0.990 | 0.970 |
| 25% | System-X VerifiedStore (4T) | 4T/4C | 1.213 | 3.066 | 2,999 | 3.11 | 0.998 | 0.980 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 1.011 | 1.323 | 722 | 2.31 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 Embedded exact (FP32) | 4T/4C | 6.808 | 14.759 | 147 | 1.95 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv/4C | 3.141 | 5.918 | 1,166 | 3.26 | 0.994 | 0.940 | 0.920 |
| 50% | Engine-1 exact=True (FP32) | srv/4C | 21.552 | 30.657 | 184 | 3.93 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto/4C | 50.456 | 70.979 | 78 | 3.81 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 18.943 | 25.643 | 207 | 3.64 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.695 | 1.002 | 5,403 | 3.90 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.423 | 0.631 | 8,648 | 3.77 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 7.393 | 7.681 | 534 | 3.94 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 4T/4C | 1602.859 | 2019.389 | 3 | 3.63 | 0.998 | 0.980 | 0.960 |
| 50% | System-X VerifiedStore (4T) | 4T/4C | 2.223 | 5.382 | 1,635 | 3.38 | 0.998 | 0.980 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.700 | 21.770 | 1,367 | 2.58 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 4T/4C | 21.244 | 77.866 | 141 | 2.03 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv/4C | 2.583 | 5.078 | 1,423 | 3.15 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 exact=True (FP32) | srv/4C | 15.287 | 24.387 | 251 | 3.90 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto/4C | 249.219 | 340.766 | 16 | 3.37 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 11.652 | 16.767 | 339 | 3.48 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.643 | 0.915 | 5,943 | 3.96 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.390 | 0.576 | 9,627 | 3.81 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 26.570 | 33.645 | 149 | 3.98 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 4T/4C | 4.416 | 6.970 | 870 | 2.55 | 0.997 | 0.970 | 0.970 |
| 100% | System-X VerifiedStore (4T) | 4T/4C | 4.036 | 11.226 | 912 | 3.54 | 1.000 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 597.82 | 595.8–599.5 (n=3) | 1477.97 | 826.9 | — | 94.2 | 119.1 | 802.0 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 27.77 | 27.3–29.6 (n=3) | 48.99 | 21.6 | — | 640.0 | 42.1 | 619.4 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 28.80 | 28.8–29.0 (n=3) | 49.52 | 21.6 | — | 640.0 | 42.1 | 619.4 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 407.19 | 405.9–410.7 (n=3) | 315.73 | 707.8 | — | 30.2 | 61.6 | 676.4 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 20.20 | 19.8–20.3 (n=3) | 3.18 | 174.9 | — | 309.1 | 176.1 | 307.9 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 41.17 | 40.6–41.6 (n=3) | 3.09 | 187.8 | — | 293.9 | 189.8 | 292.0 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 20.70 | 20.5–21.9 (n=3) | 21.82 | 7.4 | — | 621.2 | 13.2 | 615.4 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 241.05 | 240.2–247.2 (n=3) | 14.18 | 621.8 | — | 6.7 | 627.4 | 1.0 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 602.25 | 601.3–607.2 (n=3) | 105.15 | 524.8 | — | 94.4 | 119.1 | 500.0 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 26.99 | 26.9–28.6 (n=3) | 15.12 | 21.5 | — | 178.9 | 42.1 | 158.3 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 28.57 | 28.2–28.6 (n=3) | 15.25 | 21.5 | — | 178.9 | 42.1 | 158.3 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 406.21 | 403.0–410.2 (n=3) | 128.59 | 247.0 | — | 30.3 | 61.7 | 215.6 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 9.46 | 9.3–9.5 (n=3) | 1.51 | 45.4 | — | 78.8 | 46.5 | 77.7 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 24.65 | 24.1–24.9 (n=3) | 1.35 | 58.3 | — | 80.2 | 60.2 | 78.3 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 21.03 | 20.7–22.8 (n=3) | 6.30 | 7.1 | — | 160.4 | 13.2 | 154.2 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 84.01 | 82.9–84.8 (n=3) | 3.95 | 160.7 | — | 6.7 | 166.6 | 0.7 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 613.65 | 606.0–629.5 (n=3) | 1186.37 | 498.9 | — | 94.5 | 119.2 | 474.2 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 45.45 | 44.9–45.5 (n=3) | 58.00 | 47.8 | — | 561.9 | 85.2 | 524.5 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 44.92 | 44.7–45.2 (n=3) | 57.75 | 47.8 | — | 561.9 | 85.2 | 524.5 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 158.99 | 158.9–161.6 (n=3) | 3.31 | 290.0 | — | 268.3 | 291.8 | 266.5 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 22.02 | 21.7–22.5 (n=3) | 26.41 | 10.9 | — | 518.8 | 13.2 | 516.5 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 191.43 | 190.7–194.6 (n=3) | 19.99 | 522.9 | — | 6.7 | 525.0 | 4.6 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 100.7 | 2.833 | 0.271 | 0.014 | 0.013 | 0.004 |
| System-X (every_op) | 101.7 | 3.241 | 0.274 | 1.073 | 1.043 | 0.975 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.27 | 4.21 | 739.9 |
| Engine-3 HNSW delete (full rebuild) | 1536.49 | 1536.49 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 5.29 | 5.38 | 189.6 |
| Engine-8 delete | 8.45 | 10.07 | 117.6 |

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
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 6.42 | 1.013 | 1.414 | 0.849 | 0.4012 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 6.42 | 5.074 | 5.546 | 0.978 | 0.4065 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 1.543 | 1.784 | 0.926 | 0.4041 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 8.49 | 3.441 | 3.856 | 0.981 | 0.4053 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.32 | 1.743 | 2.048 | 0.978 | 0.4075 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 2.32 | 1.065 | 1.362 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 6.42 | 0.624 | 1.027 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 8.49 | 0.860 | 1.534 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.32 | 0.373 | 0.602 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 0.64 | 0.380 | 0.457 | 0.980 | 0.7225 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 0.64 | 0.498 | 0.597 | 0.983 | 0.7182 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 1.131 | 1.235 | 0.973 | 0.7226 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.78 | 1.155 | 1.305 | 0.987 | 0.7204 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.27 | 0.349 | 0.431 | 0.997 | 0.7193 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.27 | 0.350 | 0.428 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 0.64 | 0.108 | 0.179 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.78 | 0.665 | 4.408 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.27 | 0.061 | 0.102 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.34 | 0.43 | 2,876 | 1.000 | — | 1.17 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.50 | 0.72 | 1,915 | 1.000 | — | 1.49 |
| 1% | 1 | Engine-10 InMemory (BF) | 22.52 | 23.81 | 44 | 1.000 | — | 1.12 |
| 1% | 1 | Engine-2 (async) Flat | 6.87 | 7.08 | 146 | 1.000 | — | 2.05 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.92 | 5.01 | 249 | 0.900 | — | 2.00 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.32 | 0.48 | 2,820 | 1.000 | — | 1.69 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.76 | 1.30 | 9,942 | 1.000 | — | 1.40 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 1.27 | 3.10 | 5,733 | 1.000 | — | 2.00 |
| 1% | 8 | Engine-10 InMemory (BF) | 14.79 | 28.43 | 243 | 1.000 | — | 406.73 |
| 1% | 8 | Engine-2 (async) Flat | 34.49 | 38.89 | 230 | 1.000 | — | 2.53 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 7.72 | 11.30 | 1,017 | 0.900 | — | 3.43 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.84 | 1.65 | 8,440 | 1.000 | — | 1.35 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.80 | 0.95 | 1,247 | 0.980 | — | 1.57 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 3.82 | 4.43 | 270 | 1.000 | — | 1.91 |
| 10% | 1 | Engine-10 InMemory (BF) | 34.00 | 38.20 | 29 | 1.000 | — | 1.12 |
| 10% | 1 | Engine-2 (async) Flat | 8.05 | 10.24 | 123 | 1.000 | — | 2.03 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 6.59 | 7.83 | 152 | 0.950 | — | 2.24 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.41 | 0.54 | 2,351 | 0.990 | — | 1.29 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.62 | 3.73 | 4,407 | 0.980 | — | 1.95 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 7.60 | 11.97 | 1,027 | 1.000 | — | 4.57 |
| 10% | 8 | Engine-10 InMemory (BF) | 26.90 | 34.61 | 139 | 1.000 | — | 695.97 |
| 10% | 8 | Engine-2 (async) Flat | 47.26 | 57.33 | 168 | 1.000 | — | 2.25 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 16.54 | 28.36 | 466 | 0.950 | — | 5.86 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.97 | 3.71 | 3,764 | 0.990 | — | 1.66 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.91 | 1.06 | 1,065 | 0.990 | — | 1.80 |
| none | 1 | Engine-1 (async) exact (FP32) | 13.84 | 14.07 | 72 | 1.000 | — | 1.80 |
| none | 1 | Engine-10 InMemory (BF) | 87.01 | 87.79 | 11 | 1.000 | — | 1.12 |
| none | 1 | Engine-2 (async) Flat | 120.52 | 132.80 | 8 | 1.000 | — | 12.67 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 4.52 | 21.56 | 179 | 0.820 | — | 2.00 |
| none | 1 | System-X (async) (mmap, coal) | 1.15 | 1.29 | 866 | 1.000 | — | 2.28 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 2.02 | 3.98 | 3,776 | 0.990 | — | 1.79 |
| none | 8 | Engine-1 (async) exact (FP32) | 28.77 | 43.41 | 278 | 1.000 | — | 3.68 |
| none | 8 | Engine-10 InMemory (BF) | 83.87 | 84.75 | 48 | 1.000 | — | 2095.36 |
| none | 8 | Engine-2 (async) Flat | 406.47 | 598.55 | 19 | 1.000 | — | 113.97 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 9.08 | 13.41 | 870 | 0.820 | — | 4.67 |
| none | 8 | System-X (async) (mmap, coal) | 4.59 | 6.06 | 1,709 | 1.000 | — | 2.62 |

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
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 384.0 | 7.01 | 0.366 | 0.453 | 2,721 | 5.45 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 8T | 384.0 | 7.01 | 0.348 | 0.436 | 2,864 | 5.42 | 0.9430 | 0.480 | 0.480 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 8T | 384.0 | 7.01 | 3.644 | 3.738 | 274 | 4.18 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 8T | 307.2 | 0.08 | 3.845 | 5.617 | 257 | 7.78 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.34 | 0.625 | 0.851 | 1,562 | 6.40 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 8T | 87.6 | 0.78 | 0.648 | 0.846 | 1,504 | 6.22 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 10.18 | 0.785 | 0.938 | 1,265 | 2.15 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 10.18 | 0.737 | 0.851 | 1,350 | 2.17 | 0.9430 | 0.470 | 0.470 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 10.18 | 5.509 | 5.633 | 181 | 2.70 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.71 | 24.251 | 24.655 | 41 | 0.82 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 89.79 | 0.558 | 0.760 | 1,783 | 5.69 | 0.9965 | 0.970 | 0.965 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 8T | 3840.0 | 89.79 | 0.539 | 0.739 | 1,850 | 5.68 | 0.9335 | 0.460 | 0.460 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 8T | 3072.0 | 0.76 | 35.773 | 37.735 | 28 | 7.80 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 880.0 | 3.88 | 5.598 | 6.567 | 177 | 7.57 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 155.22 | 1.097 | 1.355 | 910 | 2.07 | 0.9940 | 0.960 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 155.22 | 1.069 | 1.600 | 925 | 2.04 | 0.9300 | 0.405 | 0.410 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 768.0 | 14.62 | 1.066 | 1.382 | 951 | 5.82 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 8T | 768.0 | 14.62 | 1.041 | 1.311 | 974 | 5.80 | 0.9840 | 0.840 | 0.840 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 8T | 768.0 | 14.62 | 7.167 | 7.238 | 140 | 4.14 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 8T | 614.4 | 0.15 | 7.244 | 8.339 | 137 | 7.84 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.73 | 1.198 | 1.472 | 828 | 7.30 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 8T | 174.0 | 1.47 | 1.227 | 1.617 | 801 | 7.03 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 21.87 | 1.627 | 1.946 | 625 | 2.27 | 0.9960 | 0.960 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 21.87 | 1.559 | 1.874 | 651 | 2.21 | 0.9820 | 0.820 | 0.820 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 21.87 | 13.912 | 14.119 | 72 | 1.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 97.87 | 1.335 | 1.760 | 761 | 5.95 | 0.9955 | 0.970 | 0.965 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 8T | 3840.0 | 97.87 | 1.311 | 1.738 | 779 | 5.96 | 0.9820 | 0.835 | 0.830 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 8T | 3072.0 | 0.78 | 34.890 | 37.538 | 29 | 7.86 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 872.0 | 3.92 | 5.908 | 6.463 | 169 | 7.63 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 113.08 | 1.861 | 2.307 | 547 | 2.30 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 113.08 | 1.841 | 2.303 | 556 | 2.28 | 0.9770 | 0.800 | 0.805 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 8T | 10.0 | 0.10 | 0.283 | 0.310 | 3,536 | 1.20 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 8T | 8.0 | 0.00 | 0.267 | 0.284 | 3,756 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 2.3 | 0.01 | 0.086 | 0.116 | 11,466 | 1.01 | 0.9990 | 0.990 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 8T | 2.3 | 0.03 | 0.096 | 0.127 | 10,318 | 0.99 | 0.9990 | 0.990 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.34 | 0.524 | 0.609 | 1,910 | 1.53 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.05 | 1.151 | 1.194 | 867 | 1.02 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 640.0 | 26.09 | 0.272 | 0.331 | 3,715 | 5.71 | 0.9996 | 0.998 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 8T | 640.0 | 26.09 | 0.264 | 0.320 | 3,823 | 5.67 | 0.9704 | 0.728 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 8T | 512.0 | 0.12 | 10.484 | 13.044 | 95 | 7.73 | 1.0000 | 1.000 | — | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 8T | 156.0 | 2.44 | 1.351 | 1.574 | 730 | 7.18 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 58.15 | 0.690 | 0.801 | 1,452 | 2.06 | 0.9988 | 0.996 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 58.15 | 0.662 | 0.800 | 1,492 | 2.03 | 0.9692 | 0.708 | — | No (ANN+INT8) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 524.7 | 0.32 | 0.573 | 1.079 | 1,656 | — | 0.9800 | 0.870 | 0.870 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 524.7 | 0.32 | 2.020 | 5.264 | 458 | — | 0.9960 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 71.2 | 1.43 | 0.230 | 0.301 | 4,282 | — | 0.9560 | 0.720 | 0.720 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.2 | 1.43 | 0.669 | 0.791 | 1,469 | — | 0.9730 | 0.800 | 0.800 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 133.9 | 0.32 | 0.256 | 0.393 | 3,772 | — | 0.9620 | 0.690 | 0.690 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 133.9 | 0.32 | 0.754 | 1.602 | 1,243 | — | 0.9780 | 0.790 | 0.790 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 153.7 | 0.32 | 0.156 | 0.256 | 6,132 | — | 0.9240 | 0.540 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 153.7 | 0.32 | 0.210 | 0.363 | 4,454 | — | 0.9640 | 0.700 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.34 | 3.651 | 3.761 | 275 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.34 | 0.622 | 0.747 | 1,593 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4248.6 | 4.75 | 1.203 | 1.927 | 821 | — | 0.9525 | 0.725 | 0.720 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.6 | 4.75 | 14.696 | 30.198 | 64 | — | 0.9935 | 0.940 | 0.935 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 556.8 | 15.24 | 0.764 | 0.859 | 1,306 | — | 0.9245 | 0.565 | 0.570 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.8 | 15.24 | 6.665 | 7.847 | 148 | — | 0.9595 | 0.700 | 0.705 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 5.17 | 0.775 | 0.994 | 1,282 | — | 0.9375 | 0.590 | 0.595 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 5.17 | 6.610 | 11.576 | 145 | — | 0.9725 | 0.740 | 0.745 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.2 | 4.83 | 0.306 | 0.502 | 3,207 | — | 0.9060 | 0.485 | 0.490 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.2 | 4.83 | 0.433 | 0.682 | 2,264 | — | 0.9375 | 0.590 | 0.595 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 5.01 | 35.090 | 35.891 | 28 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 8T | 880.0 | 5.01 | 5.597 | 6.256 | 177 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 1073.7 | 0.55 | 0.864 | 1.503 | 1,154 | — | 0.9690 | 0.770 | 0.770 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.7 | 0.55 | 3.423 | 7.427 | 276 | — | 0.9970 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 4.05 | 0.531 | 0.672 | 1,863 | — | 0.9500 | 0.630 | 0.630 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 4.05 | 1.012 | 1.460 | 946 | — | 0.9770 | 0.770 | 0.770 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.56 | 0.412 | 0.596 | 2,387 | — | 0.9620 | 0.700 | 0.700 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.56 | 1.228 | 2.351 | 784 | — | 0.9880 | 0.880 | 0.880 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.57 | 0.241 | 0.380 | 4,078 | — | 0.9230 | 0.540 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.57 | 0.330 | 0.510 | 2,998 | — | 0.9590 | 0.700 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.73 | 7.361 | 7.495 | 136 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.73 | 1.158 | 1.452 | 857 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4992.0 | 3.70 | 1.433 | 2.344 | 668 | — | 0.9385 | 0.645 | 0.645 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4992.0 | 3.70 | 13.860 | 24.384 | 70 | — | 0.9980 | 0.980 | 0.975 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 656.9 | 15.74 | 1.211 | 1.427 | 816 | — | 0.9200 | 0.505 | 0.505 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 656.9 | 15.74 | 4.850 | 6.984 | 198 | — | 0.9800 | 0.810 | 0.815 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1267.1 | 3.90 | 1.014 | 1.284 | 970 | — | 0.9350 | 0.610 | 0.610 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1267.1 | 3.90 | 5.723 | 8.992 | 172 | — | 0.9910 | 0.910 | 0.905 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.9 | 3.99 | 0.381 | 0.596 | 2,612 | — | 0.8875 | 0.460 | 0.460 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.9 | 3.99 | 0.527 | 0.871 | 1,839 | — | 0.9330 | 0.615 | 0.615 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 3.89 | 35.886 | 38.183 | 28 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 8T | 872.0 | 3.89 | 6.009 | 6.828 | 165 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.103 | 0.164 | 9,567 | — | 0.9910 | 0.930 | 0.920 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.169 | 0.280 | 5,879 | — | 0.9983 | 0.983 | 0.973 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.46 | 0.058 | 0.077 | 16,924 | — | 0.9487 | 0.550 | 0.553 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.46 | 0.083 | 0.106 | 11,734 | — | 0.9530 | 0.570 | 0.573 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.052 | 0.077 | 19,210 | — | 0.9760 | 0.780 | 0.780 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.078 | 0.122 | 12,551 | — | 0.9830 | 0.830 | 0.830 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.035 | 0.055 | 28,056 | — | 0.9367 | 0.600 | 0.603 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.052 | 0.079 | 19,146 | — | 0.9517 | 0.657 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.01 | 0.085 | 0.117 | 11,626 | — | 0.9990 | 0.990 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 695.1 | 1.31 | 0.435 | 0.570 | 2,326 | — | 0.9574 | 0.720 | — | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 695.1 | 1.31 | 8.043 | 11.412 | 121 | — | 0.9982 | 0.988 | — | Prob (Prob) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 186.2 | 1.35 | 0.213 | 0.254 | 4,741 | — | 0.9354 | 0.520 | — | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 186.2 | 1.35 | 3.377 | 4.485 | 290 | — | 0.9686 | 0.696 | — | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.5 | 1.34 | 0.117 | 0.148 | 8,540 | — | 0.8806 | 0.358 | — | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.5 | 1.34 | 0.179 | 0.229 | 5,658 | — | 0.9356 | 0.522 | — | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.38 | 8.819 | 9.043 | 115 | — | 0.9992 | 0.998 | — | Formal exact |

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedStore (ord, mmap) | 8T | 156.0 | 2.38 | 1.383 | 1.661 | 714 | — | 0.9992 | 0.998 | — | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.095 | 0.140 | 0.099 | 10,139 | 4.31 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.114 | 0.152 | 0.115 | 8,667 | 4.21 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.579 | 0.668 | 0.580 | 1,723 | 1.39 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.615 | 0.718 | 0.620 | 1,613 | 1.43 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.333 | 0.351 | 0.332 | 3,014 | 1.01 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 1 | none | 0.257 | 0.296 | 0.258 | 3,879 | 1.01 | 0.990 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.358 | 0.413 | 0.045 | 22,215 | 3.23 | 1.000 | 0.990 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 8.555 | 8.741 | 0.033 | 29,860 | 2.74 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.382 | 0.449 | 0.048 | 20,722 | 3.05 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 256 | native | 9.318 | 9.546 | 0.036 | 27,460 | 2.55 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.105 | 3.828 | 0.391 | 2,560 | 1.22 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 81.105 | 114.917 | 0.335 | 2,989 | 1.24 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 3.190 | 3.914 | 0.401 | 2,492 | 1.26 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 82.800 | 113.959 | 0.337 | 2,970 | 1.27 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.354 | 0.403 | 0.044 | 22,498 | 7.91 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 256 | native | 10.683 | 11.821 | 0.042 | 23,881 | 7.44 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 8 | native | 0.819 | 0.978 | 0.103 | 9,687 | 7.23 | 0.080 | 0.080 |
| Engine-3 HNSW efS128 | 256 | native | 20.896 | 22.322 | 0.082 | 12,157 | 7.60 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 3.413 | 3.563 | 0.426 | 2,345 | 6.52 | 1.000 | 0.990 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 100.998 | 101.496 | 0.395 | 2,534 | 7.17 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.700 | 0.826 | 0.088 | 11,358 | 3.78 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 17.440 | 18.624 | 0.068 | 14,621 | 4.55 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 8 | native | 0.542 | 0.599 | 0.068 | 14,782 | 2.19 | 0.990 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 8.628 | 8.782 | 0.034 | 29,666 | 4.23 | 0.990 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 0.104 | 0.139 | 0.180 | 5,553 | 3.78 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 0.114 | 0.148 | 0.188 | 5,316 | 3.82 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.647 | 11.507 | 0.428 | 2,338 | 2.51 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 2.754 | 11.087 | 0.435 | 2,299 | 2.70 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 0.339 | 0.852 | 0.049 | 20,580 | 7.16 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.687 | 1.435 | 0.094 | 10,655 | 7.28 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 3.073 | 3.635 | 0.387 | 2,586 | 7.26 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.462 | 1.085 | 0.066 | 15,199 | 4.79 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 0.346 | 42.661 | 0.356 | 2,806 | 1.01 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 0.263 | 36.966 | 0.269 | 3,721 | 1.01 | 0.850 | 0.860 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 0.430 | 0.740 | 0.058 | 17,104 | 6.71 | 0.990 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.134 | 0.160 | 0.136 | 7,361 | 3.36 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.161 | 0.181 | 0.162 | 6,186 | 3.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.558 | 0.656 | 0.564 | 1,774 | 1.34 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.560 | 0.638 | 0.565 | 1,770 | 1.41 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.268 | 0.280 | 0.268 | 3,735 | 0.99 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.069 | 0.094 | 0.070 | 14,209 | 1.01 | 1.000 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.574 | 0.636 | 0.072 | 13,840 | 1.63 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 15.930 | 16.101 | 0.062 | 16,051 | 1.17 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.802 | 0.858 | 0.101 | 9,946 | 1.46 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 23.064 | 23.449 | 0.090 | 11,096 | 1.08 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.105 | 3.874 | 0.406 | 2,463 | 1.18 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 82.501 | 118.329 | 0.352 | 2,838 | 1.20 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 3.178 | 3.915 | 0.400 | 2,498 | 1.20 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 81.283 | 112.762 | 0.333 | 3,002 | 1.20 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.292 | 0.832 | 0.038 | 26,421 | 7.78 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 9.061 | 9.486 | 0.035 | 28,224 | 7.29 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 0.819 | 0.969 | 0.103 | 9,707 | 7.25 | 0.110 | 0.110 |
| Engine-3 HNSW efS128 | 256 | native | 20.928 | 21.981 | 0.082 | 12,192 | 7.60 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 3.355 | 3.487 | 0.420 | 2,382 | 6.39 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 101.855 | 102.610 | 0.398 | 2,513 | 7.10 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.673 | 0.787 | 0.089 | 11,191 | 3.59 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 16.607 | 37.590 | 0.069 | 14,589 | 4.30 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 8 | native | 0.290 | 0.362 | 0.039 | 25,383 | 3.93 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 7.661 | 8.474 | 0.030 | 33,175 | 3.94 | 1.000 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 0.140 | 0.158 | 0.205 | 4,867 | 3.04 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 0.166 | 0.185 | 0.231 | 4,328 | 2.79 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.620 | 11.306 | 0.421 | 2,373 | 2.42 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 2.637 | 11.268 | 0.425 | 2,351 | 2.45 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 0.278 | 0.661 | 0.039 | 25,902 | 7.30 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.686 | 1.444 | 0.094 | 10,661 | 7.31 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 3.123 | 3.662 | 0.396 | 2,524 | 7.13 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.442 | 1.041 | 0.063 | 15,877 | 4.77 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 0.333 | 43.316 | 0.343 | 2,918 | 1.01 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 0.266 | 37.080 | 0.271 | 3,685 | 1.01 | 0.920 | 0.920 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 0.190 | 0.390 | 0.025 | 39,439 | 3.69 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.588 | 0.723 | 0.589 | 1,697 | 4.06 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 3.656 | 3.737 | 3.659 | 273 | 4.19 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.136 | 1.330 | 1.139 | 878 | 2.01 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 5.719 | 5.946 | 5.728 | 175 | 2.55 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.828 | 3.900 | 3.842 | 260 | 7.92 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.657 | 0.837 | 0.670 | 1,493 | 6.32 | 1.000 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 4.016 | 4.399 | 0.504 | 1,985 | 3.78 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 121.717 | 122.629 | 0.476 | 2,101 | 3.72 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 18.832 | 18.983 | 2.355 | 425 | 3.99 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 521.178 | 521.533 | 2.035 | 491 | 3.96 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 7.417 | 7.897 | 0.923 | 1,083 | 1.98 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 123.583 | 156.828 | 0.515 | 1,943 | 3.32 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 30.575 | 31.159 | 3.825 | 261 | 2.54 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 371.377 | 373.447 | 1.451 | 689 | 6.18 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 5.073 | 8.172 | 0.654 | 1,530 | 7.70 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 67.758 | 67.847 | 0.265 | 3,777 | 7.90 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 0.816 | 0.962 | 0.103 | 9,737 | 7.23 | 0.980 | 0.980 |
| Engine-3 HNSW efS128 | 256 | native | 20.829 | 22.357 | 0.082 | 12,208 | 7.60 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 8 | native | 2.021 | 2.625 | 0.254 | 3,931 | 5.59 | 0.950 | 0.950 |
| Engine-4 HNSW f32 efS128 | 256 | native | 46.484 | 47.509 | 0.181 | 5,526 | 7.54 | 0.950 | 0.950 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 15.418 | 20.727 | 1.956 | 511 | 7.54 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 507.432 | 510.064 | 1.982 | 504 | 7.65 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.714 | 0.855 | 0.090 | 11,166 | 4.43 | 0.950 | 0.950 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 18.385 | 40.986 | 0.076 | 13,232 | 5.00 | 0.950 | 0.950 |
| System-X VerifiedStore (mmap) | 8 | native | 2.101 | 2.605 | 0.266 | 3,754 | 6.32 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 47.627 | 74.817 | 0.196 | 5,097 | 6.46 | 1.000 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 0.597 | 55.652 | 0.625 | 1,601 | 4.08 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 3.773 | 319.417 | 3.739 | 267 | 4.18 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.597 | 8.356 | 0.490 | 2,040 | 5.01 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 15.882 | 23.836 | 2.027 | 493 | 7.86 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 26.392 | 53.234 | 3.464 | 289 | 7.70 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.683 | 1.602 | 0.093 | 10,719 | 7.26 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 x8 callers | none | 11.561 | 13.407 | 1.451 | 689 | 1.04 | 0.950 | 0.950 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 15.559 | 19.413 | 1.978 | 505 | 7.74 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.403 | 0.827 | 0.055 | 18,087 | 6.47 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 2.363 | 125.236 | 2.226 | 449 | 1.01 | 0.970 | 0.970 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 0.760 | 67.422 | 0.781 | 1,281 | 1.01 | 0.790 | 0.790 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 2.937 | 20.516 | 0.535 | 1,870 | 7.37 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.330 | 0.380 | 0.330 | 3,031 | 4.26 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.579 | 0.818 | 0.595 | 1,681 | 4.15 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.235 | 1.408 | 1.236 | 809 | 1.61 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.496 | 1.779 | 1.497 | 668 | 2.05 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.777 | 4.123 | 3.798 | 263 | 1.00 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 1 | none | 0.768 | 1.085 | 0.787 | 1,271 | 5.56 | 0.995 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 1.530 | 1.680 | 0.193 | 5,189 | 3.85 | 1.000 | 0.995 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 42.600 | 42.714 | 0.166 | 6,014 | 3.65 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 8 | native | 2.689 | 3.045 | 0.338 | 2,956 | 3.74 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 256 | native | 61.965 | 62.021 | 0.242 | 4,132 | 3.64 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 5.530 | 6.200 | 0.694 | 1,442 | 1.65 | 0.999 | 0.994 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 108.741 | 156.469 | 0.470 | 2,126 | 2.13 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 7.111 | 7.981 | 0.891 | 1,122 | 1.93 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 118.518 | 164.684 | 0.508 | 1,969 | 2.71 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 8 | native | 3.091 | 3.381 | 0.389 | 2,569 | 7.95 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 256 | native | 98.163 | 112.564 | 0.391 | 2,561 | 7.83 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 8 | native | 1.228 | 1.732 | 0.155 | 6,464 | 6.61 | 0.046 | 0.046 |
| Engine-3 HNSW efS128 | 256 | native | 29.168 | 31.027 | 0.115 | 8,686 | 7.57 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 38.506 | 39.011 | 4.813 | 208 | 7.11 | 1.000 | 0.995 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 1220.700 | 1221.587 | 4.768 | 210 | 7.17 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.664 | 2.603 | 0.233 | 4,295 | 5.19 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 60.447 | 96.451 | 0.253 | 3,948 | 4.81 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 8 | native | 1.239 | 1.667 | 0.158 | 6,325 | 4.98 | 0.995 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 17.058 | 17.375 | 0.067 | 14,982 | 4.52 | 0.995 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 0.333 | 0.386 | 0.412 | 2,424 | 4.06 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 0.606 | 0.821 | 0.705 | 1,419 | 4.01 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.484 | 8.790 | 0.486 | 2,056 | 4.49 | 0.999 | 0.994 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 4.574 | 9.748 | 0.617 | 1,620 | 5.71 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 3.451 | 4.024 | 0.440 | 2,273 | 7.49 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.914 | 1.897 | 0.128 | 7,789 | 7.14 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 38.166 | 41.029 | 4.779 | 209 | 7.16 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.555 | 3.665 | 0.225 | 4,447 | 5.30 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 3.875 | 132.623 | 3.009 | 332 | 1.01 | 0.966 | 0.962 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 2.484 | 160.647 | 2.400 | 417 | 1.01 | 0.824 | 0.821 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 4.294 | 10.824 | 0.577 | 1,734 | 7.26 | 0.995 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.642 | 0.763 | 0.639 | 1,566 | 1.61 | 0.997 | 0.994 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.212 | 1.381 | 1.221 | 819 | 1.31 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.196 | 1.333 | 1.196 | 836 | 1.44 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.161 | 1.291 | 1.165 | 858 | 1.65 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.675 | 2.760 | 2.677 | 374 | 1.00 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 1 | none | 0.174 | 0.222 | 0.175 | 5,716 | 3.21 | 0.997 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 4.499 | 4.805 | 0.561 | 1,782 | 1.11 | 0.997 | 0.994 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 141.843 | 144.094 | 0.554 | 1,803 | 1.04 | 0.997 | 0.994 |
| Engine-1 Embedded exact (FP32) | 8 | native | 7.759 | 7.930 | 0.971 | 1,030 | 1.07 | 1.000 | 0.997 |
| Engine-1 Embedded exact (FP32) | 256 | native | 210.713 | 210.886 | 0.823 | 1,215 | 1.02 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 5.516 | 6.613 | 0.692 | 1,445 | 1.45 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 102.735 | 146.696 | 0.425 | 2,353 | 2.08 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 6.953 | 7.952 | 0.872 | 1,147 | 1.59 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 113.303 | 156.628 | 0.466 | 2,146 | 2.52 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 8 | native | 2.799 | 2.927 | 0.351 | 2,852 | 7.82 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 256 | native | 85.082 | 85.842 | 0.332 | 3,011 | 7.66 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 8 | native | 1.219 | 1.523 | 0.152 | 6,566 | 6.69 | 0.039 | 0.039 |
| Engine-3 HNSW efS128 | 256 | native | 28.868 | 30.990 | 0.114 | 8,777 | 7.61 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 37.436 | 37.730 | 4.678 | 214 | 7.12 | 1.000 | 0.997 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 1182.320 | 1183.957 | 4.609 | 217 | 7.15 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.603 | 2.494 | 0.225 | 4,447 | 5.26 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 58.358 | 62.074 | 0.226 | 4,430 | 5.17 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 8 | native | 0.662 | 0.780 | 0.090 | 11,168 | 4.12 | 0.997 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 15.494 | 15.743 | 0.060 | 16,531 | 4.64 | 0.997 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 0.659 | 0.777 | 0.730 | 1,370 | 1.61 | 0.997 | 0.994 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 1.254 | 1.447 | 1.335 | 749 | 1.32 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.338 | 8.438 | 0.471 | 2,125 | 4.11 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 3.432 | 8.573 | 0.480 | 2,083 | 4.42 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 2.643 | 2.970 | 0.337 | 2,966 | 7.85 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.907 | 1.835 | 0.126 | 7,909 | 7.24 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 36.778 | 39.221 | 4.593 | 218 | 7.16 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.512 | 3.447 | 0.219 | 4,575 | 5.36 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 3.564 | 110.522 | 2.880 | 347 | 1.01 | 0.965 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 2.412 | 148.542 | 2.323 | 431 | 1.01 | 0.812 | 0.812 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 0.519 | 1.444 | 0.073 | 13,673 | 6.51 | 0.997 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 1.165 | 1.304 | 1.150 | 870 | 5.67 | 0.990 | 0.983 |
| Engine-1 Embedded exact (FP32) | 1 | none | 35.450 | 35.946 | 35.439 | 28 | 4.13 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.731 | 1.910 | 1.723 | 580 | 2.27 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 52.505 | 53.537 | 52.624 | 19 | 2.63 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 | none | 35.090 | 36.202 | 35.124 | 28 | 7.84 | 1.000 | 0.993 |
| System-X VerifiedStore (mmap) | 1 | none | 5.626 | 6.362 | 5.676 | 176 | 7.53 | 0.993 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 8.288 | 8.840 | 1.034 | 967 | 5.70 | 0.990 | 0.983 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 254.758 | 255.983 | 0.995 | 1,005 | 5.77 | 0.990 | 0.983 |
| Engine-1 Embedded exact (FP32) | 8 | native | 186.104 | 188.887 | 23.337 | 43 | 4.03 | 1.000 | 0.993 |
| Engine-1 Embedded exact (FP32) | 256 | native | 5189.279 | 5200.420 | 20.273 | 49 | 3.99 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 11.444 | 12.111 | 1.429 | 700 | 2.37 | 0.991 | 0.984 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 179.224 | 185.937 | 0.703 | 1,423 | 4.65 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 289.971 | 291.344 | 36.254 | 28 | 2.63 | 1.000 | 0.993 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 3123.834 | 3127.012 | 12.201 | 82 | 7.34 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 8 | native | 46.813 | 48.364 | 5.861 | 171 | 7.90 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 256 | native | 671.548 | 671.847 | 2.623 | 381 | 7.95 | 1.000 | 0.993 |
| Engine-3 HNSW efS128 | 8 | native | 1.204 | 1.565 | 0.151 | 6,614 | 6.66 | 0.927 | 0.920 |
| Engine-3 HNSW efS128 | 256 | native | 28.763 | 29.258 | 0.112 | 8,966 | 7.62 | 0.927 | 0.920 |
| Engine-4 HNSW f32 efS128 | 8 | native | 3.031 | 4.703 | 0.384 | 2,603 | 5.38 | 0.937 | 0.930 |
| Engine-4 HNSW f32 efS128 | 256 | native | 68.768 | 71.452 | 0.269 | 3,715 | 7.41 | 0.937 | 0.930 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 150.536 | 171.482 | 18.927 | 53 | 7.89 | 1.000 | 0.992 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 5113.114 | 5183.201 | 19.908 | 50 | 7.80 | 1.000 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.924 | 1.241 | 0.117 | 8,527 | 4.86 | 0.943 | 0.935 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 22.811 | 57.550 | 0.098 | 10,242 | 5.62 | 0.943 | 0.935 |
| System-X VerifiedStore (mmap) | 8 | native | 14.966 | 15.814 | 1.876 | 533 | 7.59 | 0.993 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 356.178 | 358.175 | 1.393 | 718 | 7.66 | 0.993 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x8 callers | none | 1.197 | 82.165 | 1.207 | 829 | 5.67 | 0.990 | 0.983 |
| Engine-1 Embedded exact (FP32) | 1 x8 callers | none | 249.415 | 1049.102 | 35.980 | 28 | 4.15 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 5.241 | 11.025 | 0.700 | 1,428 | 5.93 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 150.883 | 157.865 | 18.903 | 53 | 7.99 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 275.002 | 338.986 | 34.315 | 29 | 7.98 | 1.000 | 0.993 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.902 | 2.177 | 0.125 | 8,031 | 7.24 | 0.927 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 x8 callers | none | 17.040 | 20.845 | 2.134 | 469 | 1.04 | 0.937 | 0.930 |
| Engine-5 Flat (FP32) | 1 x8 callers | none | 152.819 | 188.955 | 19.569 | 51 | 7.87 | 1.000 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.552 | 1.066 | 0.074 | 13,567 | 7.19 | 0.943 | 0.935 |
| Engine-7 IVF F32 all probes | 1 x8 callers | none | 95.207 | 489.532 | 15.946 | 63 | 1.01 | 0.962 | 0.956 |
| Engine-7 IVF SQ8 all probes | 1 x8 callers | none | 40.634 | 211.382 | 6.691 | 149 | 1.01 | 0.790 | 0.788 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 17.348 | 475.286 | 5.416 | 185 | 7.80 | 0.993 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.591 | 1,691 | 1.40 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.606 | 1,650 | 1.49 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 10.256 | 98 | 3.34 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.631 | 275 | 2.13 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.371 | 297 | 2.20 | 0.950 | 0.690 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.380 | 2,628 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | System-X filtered (ord) | 8T | 0.283 | 3,534 | 1.01 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.741 | 1,350 | 1.65 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 0.999 | 1,001 | 1.84 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 40.328 | 25 | 3.87 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.750 | 267 | 2.12 | 0.048 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.493 | 286 | 2.26 | 0.940 | 0.590 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 8T | 1.253 | 798 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | System-X filtered (ord) | 8T | 1.360 | 735 | 1.00 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.852 | 1,173 | 1.79 | 0.998 | 0.980 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 1.727 | 579 | 2.10 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 69.432 | 14 | 4.02 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.803 | 263 | 2.10 | 0.096 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.470 | 288 | 2.27 | 0.923 | 0.520 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 8T | 2.705 | 370 | 1.02 | 1.000 | 1.000 | — | 10127.0 |
| 10% | System-X filtered (ord) | 8T | 0.516 | 1,938 | 6.18 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.967 | 1,034 | 1.83 | 0.997 | 0.970 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 3.362 | 297 | 2.43 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 116.048 | 9 | 4.26 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.864 | 259 | 2.09 | 0.262 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.791 | 264 | 2.25 | 0.900 | 0.400 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 8T | 6.983 | 143 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | System-X filtered (ord) | 8T | 0.660 | 1,516 | 5.97 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.050 | 952 | 1.89 | 0.999 | 0.990 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 6.255 | 160 | 2.72 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 105.343 | 9 | 4.51 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 4.067 | 246 | 2.10 | 0.508 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.569 | 219 | 2.17 | 0.883 | 0.360 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 8T | 12.706 | 79 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | System-X filtered (ord) | 8T | 0.701 | 1,427 | 5.93 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 8 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.413 | 2,420 | 2.57 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv/8C | 0.423 | 2,364 | 2.79 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto/8C | 7.270 | 138 | 4.24 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.083 | 923 | 6.15 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.017 | 983 | 6.32 | 0.950 | 0.690 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.098 | 10,197 | 6.96 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.060 | 16,597 | 6.81 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.051 | 19,440 | 7.53 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 8T/8C | 0.459 | 2,180 | 6.93 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.072 | 13,978 | 4.83 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 8T/8C | 0.062 | 16,228 | 7.60 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.437 | 2,288 | 3.42 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv/8C | 0.485 | 2,063 | 4.76 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto/8C | 33.841 | 30 | 4.09 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.115 | 897 | 6.11 | 0.048 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.087 | 920 | 6.27 | 0.940 | 0.590 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.099 | 10,089 | 6.90 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.061 | 16,490 | 6.88 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.174 | 5,764 | 7.32 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 8T/8C | 2.424 | 413 | 6.99 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.153 | 6,516 | 5.39 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 8T/8C | 0.251 | 3,977 | 7.30 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.451 | 2,220 | 4.04 | 0.998 | 0.980 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv/8C | 0.661 | 1,513 | 5.84 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto/8C | 60.946 | 16 | 4.05 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.126 | 888 | 6.13 | 0.096 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.093 | 915 | 6.30 | 0.923 | 0.520 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.096 | 10,400 | 7.14 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.060 | 16,711 | 6.97 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.389 | 2,570 | 7.29 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 8T/8C | 0.522 | 1,916 | 6.11 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.363 | 2,752 | 5.73 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 8T/8C | 0.399 | 2,504 | 7.40 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.463 | 2,162 | 4.30 | 0.997 | 0.970 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv/8C | 1.290 | 775 | 7.13 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto/8C | 104.498 | 10 | 4.21 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.130 | 885 | 6.17 | 0.262 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.158 | 864 | 6.35 | 0.900 | 0.400 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.094 | 10,592 | 7.36 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.062 | 16,077 | 6.89 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.884 | 1,131 | 7.69 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 8T/8C | 0.841 | 1,190 | 6.54 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.235 | 4,254 | 5.07 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 8T/8C | 0.511 | 1,959 | 7.19 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/8C | 0.478 | 2,091 | 4.63 | 0.999 | 0.990 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv/8C | 2.465 | 406 | 7.49 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto/8C | 93.991 | 11 | 4.71 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/8C | 1.173 | 853 | 6.16 | 0.508 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/8C | 1.291 | 775 | 6.47 | 0.883 | 0.360 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 8T/8C | 0.094 | 10,620 | 7.45 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 8T/8C | 0.065 | 15,298 | 6.62 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 1.623 | 616 | 7.55 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 8T/8C | 1.383 | 723 | 7.44 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 8T/8C | 0.163 | 6,153 | 5.31 | 0.997 | 0.970 | — | 30.0 |
| 50% | System-X filtered (ord) | 8T/8C | 0.551 | 1,815 | 7.14 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.091 | 0.136 | 10,558 | 3.60 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 8T | 0.086 | 0.133 | 11,171 | 3.53 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.548 | 0.677 | 1,803 | 1.29 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.581 | 0.667 | 1,700 | 1.30 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 5.464 | 5.738 | 183 | 1.61 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.965 | 5.163 | 201 | 1.56 | 0.934 | 0.640 | 0.640 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.019 | 0.027 | 50,843 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.150 | 0.173 | 6,610 | 1.05 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (8T) | 8T | 0.069 | 0.095 | 14,085 | 1.00 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.119 | 0.165 | 8,097 | 3.91 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 8T | 0.133 | 0.173 | 7,424 | 3.85 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.634 | 0.732 | 1,556 | 1.42 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.648 | 0.746 | 1,518 | 1.43 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 5.824 | 6.038 | 172 | 1.62 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.070 | 5.347 | 197 | 1.58 | 0.974 | 0.830 | 0.820 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.118 | 0.132 | 8,301 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.617 | 0.647 | 1,614 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (8T) | 8T | 0.152 | 0.181 | 6,489 | 1.00 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.234 | 0.268 | 4,222 | 4.20 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 8T | 0.288 | 0.326 | 3,446 | 4.13 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 0.816 | 0.902 | 1,208 | 1.62 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 0.923 | 1.095 | 1,073 | 1.71 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 7.017 | 7.263 | 142 | 1.61 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.259 | 5.532 | 190 | 1.62 | 0.991 | 0.940 | 0.940 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.663 | 0.689 | 1,507 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 exact (FP32) | srv | 3.224 | 3.356 | 309 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (8T) | 8T | 0.391 | 0.430 | 2,557 | 1.03 | 1.000 | 1.000 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.357 | 0.393 | 2,793 | 4.16 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 8T | 0.478 | 0.536 | 2,084 | 4.07 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 1.015 | 1.137 | 977 | 1.79 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv | 1.514 | 1.909 | 658 | 1.89 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 8.235 | 8.583 | 121 | 1.70 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 8.270 | 10.327 | 119 | 2.17 | 0.989 | 0.930 | 0.920 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 8T | 1.216 | 1.266 | 821 | 1.04 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 7.290 | 7.587 | 137 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (8T) | 8T | 0.233 | 0.300 | 4,258 | 2.87 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.598 | 0.708 | 1,679 | 4.74 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 8T | 1.160 | 1.543 | 840 | 4.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 1.201 | 1.370 | 829 | 1.62 | 0.977 | 0.820 | 0.810 |
| 25% | Engine-1 exact=True (FP32) | srv | 6.084 | 6.397 | 164 | 2.30 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 9.795 | 10.012 | 102 | 2.32 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 8.200 | 9.540 | 119 | 2.64 | 0.994 | 0.960 | 0.940 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 8T | 3.527 | 3.694 | 282 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 exact (FP32) | srv | 20.233 | 20.753 | 49 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | System-X VerifiedStore (8T) | 8T | 0.359 | 0.461 | 2,750 | 3.33 | 0.998 | 0.980 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.768 | 0.940 | 1,295 | 3.65 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-1 Embedded exact (FP32) | 8T | 2.323 | 2.491 | 431 | 4.50 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.447 | 1.712 | 687 | 1.72 | 0.994 | 0.940 | 0.920 |
| 50% | Engine-1 exact=True (FP32) | srv | 9.035 | 9.384 | 110 | 2.33 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 11.913 | 12.221 | 84 | 3.37 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 8.407 | 9.331 | 119 | 2.32 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 8T | 7.021 | 7.091 | 142 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 exact (FP32) | srv | 20.811 | 21.102 | 48 | 0.84 | 1.000 | 1.000 | 0.980 |
| 50% | System-X VerifiedStore (8T) | 8T | 0.640 | 0.743 | 1,552 | 3.81 | 0.998 | 0.980 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.599 | 0.745 | 1,667 | 4.10 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 8T | 3.686 | 3.766 | 271 | 4.18 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 1.142 | 1.343 | 868 | 1.82 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 exact=True (FP32) | srv | 6.676 | 6.906 | 150 | 2.23 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 131.345 | 143.670 | 8 | 1.41 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.268 | 4.771 | 234 | 2.68 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 8T | 3.843 | 5.758 | 256 | 7.79 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 23.471 | 23.782 | 43 | 0.85 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (8T) | 8T | 0.676 | 0.854 | 1,454 | 6.06 | 1.000 | 1.000 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.097 | 0.123 | 2,344 | 2.58 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 8T/8C | 0.091 | 0.121 | 2,374 | 2.54 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv/8C | 2.704 | 12.821 | 2,140 | 2.26 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv/8C | 2.804 | 13.222 | 2,124 | 2.23 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto/8C | 10.024 | 15.156 | 772 | 6.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 8.424 | 12.276 | 918 | 6.39 | 0.934 | 0.640 | 0.640 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.673 | 1.391 | 10,171 | 6.87 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.429 | 1.098 | 16,130 | 6.69 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.119 | 0.371 | 36,751 | 1.74 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 8T/8C | 2012.624 | 2144.024 | 4 | 7.08 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (8T) | 8T/8C | 0.326 | 0.730 | 22,787 | 2.41 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.125 | 0.162 | 2,169 | 2.74 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 8T/8C | 0.132 | 0.163 | 2,140 | 2.81 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv/8C | 3.390 | 10.688 | 2,105 | 2.50 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv/8C | 3.258 | 11.155 | 2,073 | 2.53 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto/8C | 10.762 | 14.794 | 737 | 6.12 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 8.527 | 13.305 | 904 | 6.42 | 0.974 | 0.830 | 0.820 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.681 | 1.546 | 10,727 | 7.28 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.432 | 1.168 | 15,570 | 6.49 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.192 | 0.524 | 34,718 | 5.10 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 8T/8C | 3015.885 | 3241.375 | 3 | 7.22 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (8T) | 8T/8C | 0.330 | 0.683 | 21,894 | 3.96 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.238 | 0.265 | 1,730 | 3.10 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 8T/8C | 0.301 | 0.349 | 1,515 | 3.05 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv/8C | 3.382 | 10.476 | 2,028 | 3.37 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv/8C | 3.224 | 11.794 | 1,985 | 3.78 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto/8C | 13.434 | 17.736 | 592 | 6.29 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 9.030 | 13.063 | 863 | 6.49 | 0.991 | 0.940 | 0.940 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.686 | 1.477 | 10,653 | 7.29 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.435 | 1.039 | 16,279 | 6.81 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 0.597 | 0.925 | 11,709 | 7.13 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 8T/8C | 3152.131 | 3363.682 | 3 | 7.23 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (8T) | 8T/8C | 0.407 | 0.785 | 17,260 | 6.96 | 1.000 | 1.000 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.362 | 0.386 | 1,393 | 3.24 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 8T/8C | 0.493 | 0.599 | 1,149 | 3.33 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv/8C | 3.518 | 10.243 | 1,922 | 4.08 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv/8C | 4.179 | 9.421 | 1,707 | 5.12 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto/8C | 16.166 | 24.155 | 477 | 6.60 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 17.850 | 26.460 | 438 | 6.89 | 0.989 | 0.930 | 0.920 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.683 | 1.537 | 10,555 | 7.22 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.448 | 1.165 | 15,576 | 6.66 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 1.241 | 1.862 | 6,207 | 7.70 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 8T/8C | 3207.113 | 3435.031 | 2 | 7.24 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (8T) | 8T/8C | 0.679 | 1.796 | 10,479 | 6.47 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.611 | 0.726 | 1,023 | 3.84 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 8T/8C | 1.188 | 1.668 | 590 | 3.55 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv/8C | 3.753 | 9.684 | 1,897 | 4.27 | 0.977 | 0.820 | 0.810 |
| 25% | Engine-1 exact=True (FP32) | srv/8C | 13.816 | 22.076 | 559 | 7.76 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto/8C | 27.073 | 46.552 | 284 | 6.95 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 21.196 | 30.074 | 372 | 7.14 | 0.994 | 0.960 | 0.940 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.732 | 1.665 | 9,944 | 7.28 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.446 | 1.078 | 15,229 | 6.62 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 3.591 | 3.992 | 2,185 | 7.59 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 8T/8C | 3378.447 | 3687.457 | 2 | 7.26 | 0.999 | 0.990 | 0.970 |
| 25% | System-X VerifiedStore (8T) | 8T/8C | 1.278 | 3.257 | 5,710 | 6.21 | 0.998 | 0.980 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.788 | 0.962 | 860 | 3.20 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-1 Embedded exact (FP32) | 8T/8C | 2.332 | 3.466 | 354 | 3.97 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv/8C | 4.002 | 9.630 | 1,792 | 4.87 | 0.994 | 0.940 | 0.920 |
| 50% | Engine-1 exact=True (FP32) | srv/8C | 20.935 | 31.617 | 369 | 7.90 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto/8C | 57.702 | 88.366 | 136 | 6.82 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 19.059 | 31.860 | 396 | 6.78 | 0.995 | 0.950 | 0.930 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.715 | 1.631 | 10,132 | 7.24 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.449 | 1.187 | 14,973 | 6.54 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 7.311 | 7.672 | 1,084 | 7.84 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 8T/8C | 3810.462 | 4485.302 | 2 | 7.23 | 0.998 | 0.980 | 0.960 |
| 50% | System-X VerifiedStore (8T) | 8T/8C | 2.390 | 10.109 | 2,751 | 6.00 | 0.998 | 0.980 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 8T/8C | 0.606 | 43.002 | 1,560 | 4.11 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 8T/8C | 3.778 | 282.359 | 265 | 4.18 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv/8C | 3.480 | 7.535 | 2,125 | 4.78 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 exact=True (FP32) | srv/8C | 16.198 | 23.814 | 476 | 7.82 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto/8C | 378.782 | 575.365 | 21 | 5.01 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/8C | 11.791 | 18.642 | 661 | 6.55 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 8T/8C | 0.680 | 1.483 | 10,871 | 7.38 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 8T/8C | 0.424 | 1.037 | 16,758 | 6.89 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 8T/8C | 26.948 | 56.629 | 272 | 7.31 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 8T/8C | 5.308 | 8.312 | 1,453 | 4.43 | 0.997 | 0.970 | 0.970 |
| 100% | System-X VerifiedStore (8T) | 8T/8C | 3.151 | 17.404 | 1,807 | 7.14 | 1.000 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 607.75 | 600.2–611.5 (n=3) | 368.64 | 885.9 | — | 97.1 | 122.2 | 860.8 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 27.25 | 27.2–27.9 (n=3) | 51.39 | 21.6 | — | 644.2 | 45.4 | 620.5 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 28.72 | 28.1–29.0 (n=3) | 52.17 | 21.6 | — | 644.2 | 45.4 | 620.5 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 409.50 | 404.3–414.8 (n=3) | 352.81 | 707.9 | — | 30.6 | 62.1 | 676.4 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 19.18 | 18.8–19.8 (n=3) | 2.21 | 175.2 | — | 309.1 | 176.1 | 308.1 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 40.26 | 40.2–42.5 (n=3) | 2.53 | 188.1 | — | 226.5 | 189.8 | 224.7 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 20.83 | 20.8–21.4 (n=3) | 10.72 | 8.2 | — | 621.9 | 13.8 | 616.3 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 187.74 | 187.4–188.9 (n=3) | 7.53 | 622.6 | — | 7.5 | 628.1 | 2.0 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 602.71 | 602.6–697.3 (n=3) | 91.56 | 740.0 | — | 96.8 | 121.7 | 715.1 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 27.32 | 27.0–27.8 (n=3) | 12.70 | 21.6 | — | 183.1 | 45.4 | 159.4 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 28.37 | 27.9–28.5 (n=3) | 12.76 | 21.6 | — | 183.1 | 45.4 | 159.4 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 404.91 | 403.6–489.4 (n=3) | 134.08 | 247.3 | — | 30.6 | 62.1 | 215.8 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 9.25 | 8.7–9.4 (n=3) | 1.06 | 45.7 | — | 78.8 | 46.5 | 78.0 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 23.95 | 23.6–24.9 (n=3) | 1.26 | 58.6 | — | 80.2 | 60.2 | 78.5 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 21.13 | 20.7–33.7 (n=3) | 4.58 | 7.5 | — | 161.1 | 13.8 | 154.9 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 65.47 | 65.4–66.1 (n=3) | 2.40 | 161.2 | — | 7.5 | 167.3 | 1.3 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 625.69 | 618.4–630.0 (n=3) | 292.30 | 698.8 | — | 97.0 | 121.8 | 674.0 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 46.86 | 46.4–247.0 (n=3) | 49.13 | 47.9 | — | 566.1 | 88.4 | 525.6 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 46.48 | 46.3–46.6 (n=3) | 49.19 | 47.9 | — | 566.1 | 88.5 | 525.6 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 174.28 | 172.5–539.4 (n=3) | 2.31 | 290.4 | — | 25.8 | 291.8 | 24.4 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 20.91 | 20.6–21.1 (n=3) | 12.93 | 11.3 | — | 519.6 | 13.8 | 517.1 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 166.65 | 166.3–167.4 (n=3) | 10.86 | 523.3 | — | 7.5 | 525.7 | 5.1 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 102.9 | 7.022 | 0.211 | 0.014 | 0.013 | 0.004 |
| System-X (every_op) | 104.5 | 6.485 | 0.220 | 1.049 | 1.013 | 0.964 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.10 | 3.91 | 723.3 |
| Engine-3 HNSW delete (full rebuild) | 805.79 | 805.79 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 5.43 | 5.48 | 184.2 |
| Engine-8 delete | 8.77 | 15.74 | 104.8 |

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
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 8T | 6.42 | 0.981 | 1.371 | 0.852 | 0.3998 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 8T | 6.42 | 4.849 | 5.256 | 0.971 | 0.4084 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 8.49 | 1.321 | 1.560 | 0.929 | 0.4047 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 8.49 | 3.093 | 3.379 | 0.971 | 0.4059 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.30 | 1.671 | 2.002 | 0.978 | 0.4075 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 8T | 2.30 | 0.963 | 1.262 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 8T | 6.42 | 0.610 | 0.993 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 8.49 | 0.794 | 0.973 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.30 | 0.372 | 0.617 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 8T | 0.64 | 0.368 | 0.441 | 0.987 | 0.7190 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 8T | 0.64 | 0.472 | 0.548 | 0.993 | 0.7210 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.78 | 0.880 | 0.971 | 0.987 | 0.7209 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.78 | 0.920 | 1.030 | 0.987 | 0.7223 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.26 | 0.350 | 0.417 | 0.997 | 0.7193 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 8T | 0.26 | 0.347 | 0.429 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 8T | 0.64 | 0.107 | 0.177 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.78 | 0.544 | 0.692 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.26 | 0.060 | 0.098 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.32 | 0.38 | 3,090 | 1.000 | — | 1.77 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.40 | 0.56 | 2,431 | 1.000 | — | 1.70 |
| 1% | 1 | Engine-10 InMemory (BF) | 21.97 | 27.28 | 45 | 1.000 | — | 1.11 |
| 1% | 1 | Engine-2 (async) Flat | 6.53 | 6.86 | 153 | 1.000 | — | 2.02 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 1.81 | 2.23 | 534 | 0.900 | — | 1.99 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.30 | 0.46 | 3,016 | 1.000 | — | 1.25 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.56 | 0.98 | 13,369 | 1.000 | — | 1.26 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.72 | 1.28 | 10,258 | 1.000 | — | 1.82 |
| 1% | 8 | Engine-10 InMemory (BF) | 13.24 | 23.20 | 544 | 1.000 | — | 169.68 |
| 1% | 8 | Engine-2 (async) Flat | 34.51 | 36.84 | 234 | 1.000 | — | 2.30 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 3.95 | 5.76 | 1,980 | 0.900 | — | 1.59 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.80 | 1.58 | 9,396 | 1.000 | — | 1.76 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.72 | 0.86 | 1,369 | 0.950 | — | 1.55 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 2.45 | 2.96 | 417 | 1.000 | — | 1.89 |
| 10% | 1 | Engine-10 InMemory (BF) | 34.57 | 35.77 | 29 | 1.000 | — | 1.12 |
| 10% | 1 | Engine-2 (async) Flat | 6.51 | 7.59 | 151 | 1.000 | — | 2.04 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.33 | 3.83 | 299 | 0.950 | — | 2.30 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.34 | 0.44 | 2,936 | 0.990 | — | 1.37 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.49 | 2.72 | 5,023 | 0.950 | — | 1.56 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 3.85 | 7.01 | 1,922 | 1.000 | — | 2.18 |
| 10% | 8 | Engine-10 InMemory (BF) | 23.45 | 32.73 | 315 | 1.000 | — | 291.67 |
| 10% | 8 | Engine-2 (async) Flat | 34.18 | 40.21 | 230 | 1.000 | — | 1.81 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 8.43 | 14.32 | 938 | 0.950 | — | 3.24 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.15 | 2.51 | 6,171 | 0.990 | — | 1.45 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.81 | 0.98 | 1,230 | 0.990 | — | 1.66 |
| none | 1 | Engine-1 (async) exact (FP32) | 9.23 | 9.52 | 108 | 1.000 | — | 2.04 |
| none | 1 | Engine-10 InMemory (BF) | 87.34 | 88.04 | 11 | 1.000 | — | 1.12 |
| none | 1 | Engine-2 (async) Flat | 88.52 | 94.64 | 11 | 1.000 | — | 5.12 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 1.95 | 9.11 | 390 | 0.820 | — | 2.00 |
| none | 1 | System-X (async) (mmap, coal) | 0.67 | 0.82 | 1,453 | 1.000 | — | 1.51 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.68 | 4.01 | 4,465 | 0.990 | — | 1.64 |
| none | 8 | Engine-1 (async) exact (FP32) | 16.76 | 27.29 | 459 | 1.000 | — | 3.26 |
| none | 8 | Engine-10 InMemory (BF) | 82.56 | 84.20 | 93 | 1.000 | — | 991.05 |
| none | 8 | Engine-2 (async) Flat | 260.13 | 377.36 | 30 | 1.000 | — | 60.14 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 4.81 | 8.06 | 1,630 | 0.820 | — | 2.09 |
| none | 8 | System-X (async) (mmap, coal) | 2.63 | 2.96 | 3,029 | 1.000 | — | 1.69 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 0.62 | 0.75 | 0.62 | 1576.9 | 140.9 | 1.000 |
| arxiv768_100k | 8 | 2.00 | 2.13 | 0.25 | 3954.4 | 44.0 | 1.000 |
| arxiv768_1m | 1 | 5.51 | 5.91 | 5.51 | 180.7 | 159.6 | 1.000 |
| arxiv768_1m | 8 | 14.68 | 15.22 | 1.84 | 543.4 | 59.9 | 1.000 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 2,553 | 7669 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 2.04 | 3.44 | 4.37 | 4.15 | 4.1 | 8.2 | 10 | — | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 20 | 66 / 3.2 | none (in-memory; save writes a snapshot) | 483.77 | 226.60 | 357.14 | 518.48 | 535.1 | 535.0 | 535 | — | — | 0/0 |
| MemStore Engine-8 | 75 | 227 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 131.11 | 85.26 | 39.45 | 55.65 | 637.8 | 151.7 | 764 | — | — | 0/0 |
| System-X (MemStore) (batched) | 7,400 | 22215 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.78 | 0.50 | 0.65 | 0.73 | 1.4 | 22.7 | 208 | — | — | 0/0 |
| System-X (MemStore) (every_op) | 1,815 | 5458 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.37 | 7.53 | 8.60 | 8.58 | 0.6 | 10.8 | 52 | — | — | 0/0 |
| System-X (MemStore) (group_commit) | 5,275 | 15839 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.39 | 2.06 | 2.08 | 2.26 | 0.7 | 19.1 | 108 | — | — | 0/0 |
| System-X (MemStore) (none) | 2,006 | 8399 / 4.2 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.87 | 0.41 | 0.59 | 0.67 | 1.4 | 1.1 | 3,362 | — | — | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 0.966 | 1.116 | 1,027 | 1.000 |
| 10,000 | MemStore Engine-8 | 25.439 | 26.311 | 39 | 1.000 |
| 10,000 | System-X (MemStore) | 0.167 | 0.231 | 5,883 | 1.000 |
| 50,000 | MemStore Engine-1 | 3.986 | 14.489 | 202 | 1.000 |
| 50,000 | MemStore Engine-8 | 122.863 | 209.601 | 7 | 1.000 |
| 50,000 | System-X (MemStore) | 0.454 | 0.637 | 2,147 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 409.55 | 67.65 | 0.676 | 6.05x | 1.000 |
| MemStore Engine-8 | 12276.91 | 12242.38 | 122.424 | 1.00x | 1.000 |
| System-X (MemStore) | 45.57 | 6.92 | 0.069 | 6.58x | 0.990 |

## Machine-B (x86_64, 4 cores, 30 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 18.57 | 0.195 | 0.247 | 5,067 | 1.00 | 0.9940 | 0.950 | 0.950 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 384.0 | 18.57 | 0.186 | 0.238 | 5,272 | 1.00 | 0.9490 | 0.380 | 0.520 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 384.0 | 18.57 | 7.489 | 7.837 | 133 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.08 | 8.714 | 9.064 | 114 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 76.8 | 0.06 | 2.549 | 2.728 | 390 | 1.00 | 0.9890 | 0.830 | 0.890 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.06 | 2.632 | 2.861 | 377 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.06 | 2.621 | 2.763 | 383 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 20.04 | 0.957 | 1.405 | 1,032 | 0.99 | 0.9970 | 0.970 | 0.970 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 20.04 | 0.203 | 0.398 | 4,871 | 1.00 | 0.8890 | 0.520 | 0.520 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 20.04 | 0.555 | 0.845 | 1,771 | 1.02 | 0.9850 | 0.880 | 0.880 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 185.3 | 6.83 | 0.417 | 0.576 | 2,358 | 1.01 | 0.8820 | 0.090 | 0.190 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 185.3 | 6.83 | 0.081 | 0.132 | 12,217 | 0.99 | 0.8270 | 0.050 | 0.140 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 185.3 | 6.83 | 0.240 | 0.339 | 4,059 | 1.02 | 0.8800 | 0.080 | 0.180 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 314.5 | 3.73 | 7.503 | 9.826 | 132 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 422.4 | 9.88 | 0.142 | 0.184 | 6,916 | 1.01 | 0.9770 | 0.690 | 0.800 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 9.88 | 0.159 | 0.204 | 6,184 | 0.97 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 341.7 | 14.86 | 0.269 | 0.368 | 3,648 | 1.00 | 0.9950 | 0.960 | 0.960 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 341.7 | 14.86 | 0.158 | 0.217 | 6,173 | 1.01 | 0.9870 | 0.900 | 0.900 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.23 | 2.496 | 2.640 | 398 | 0.99 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 87.6 | 1.56 | 2.509 | 2.795 | 396 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 14.15 | 0.612 | 0.676 | 1,632 | 1.01 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 14.15 | 0.598 | 0.664 | 1,664 | 1.01 | 0.9540 | 0.420 | 0.580 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 14.15 | 8.166 | 8.440 | 122 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 822.0 | 34.47 | 2.278 | 3.253 | 436 | 1.01 | 0.9990 | 0.990 | 0.990 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 822.0 | 34.47 | 1.353 | 1.813 | 738 | 0.99 | 0.9930 | 0.940 | 0.940 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.44 | 49.435 | 52.119 | 20 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 281.25 | 0.248 | 0.336 | 4,039 | 1.00 | 0.9885 | 0.925 | 0.920 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 281.25 | 0.238 | 0.332 | 4,207 | 1.00 | 0.9380 | 0.290 | 0.485 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.82 | 68.404 | 71.272 | 15 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 0.73 | 27.418 | 29.955 | 36 | 1.00 | 0.9820 | 0.730 | 0.820 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.73 | 27.699 | 30.939 | 36 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.73 | 27.711 | 30.246 | 36 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 389.18 | 1.582 | 2.639 | 612 | 1.00 | 0.9900 | 0.935 | 0.925 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 389.18 | 0.338 | 0.652 | 2,890 | 1.00 | 0.8770 | 0.480 | 0.470 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 389.18 | 0.876 | 1.396 | 1,114 | 1.00 | 0.9700 | 0.830 | 0.820 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 169.94 | 0.717 | 1.152 | 1,369 | 1.02 | 0.8805 | 0.135 | 0.195 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 169.94 | 0.158 | 0.315 | 5,990 | 1.01 | 0.8185 | 0.090 | 0.130 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 169.94 | 0.422 | 0.688 | 2,307 | 1.01 | 0.8725 | 0.135 | 0.195 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3125.1 | 44.15 | 76.510 | 80.124 | 13 | 1.00 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4188.6 | 178.96 | 0.177 | 0.249 | 5,647 | 1.00 | 0.9695 | 0.660 | 0.740 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4188.6 | 178.96 | 0.196 | 0.268 | 5,088 | 1.00 | 0.9890 | 0.930 | 0.925 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3406.3 | 247.65 | 0.352 | 0.534 | 2,797 | 0.99 | 0.9895 | 0.930 | 0.925 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3406.3 | 247.65 | 0.208 | 0.328 | 4,844 | 1.01 | 0.9740 | 0.835 | 0.830 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 10.75 | 24.120 | 26.621 | 41 | 1.00 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 124.43 | 1.405 | 1.695 | 711 | 1.00 | 0.9935 | 0.950 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 124.43 | 1.361 | 1.724 | 712 | 0.97 | 0.9315 | 0.255 | 0.415 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 47.25 | 0.391 | 0.501 | 2,601 | 0.98 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 768.0 | 47.25 | 0.386 | 0.499 | 2,650 | 1.00 | 0.9820 | 0.760 | 0.830 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 768.0 | 47.25 | 14.342 | 16.602 | 70 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.16 | 16.979 | 19.133 | 59 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 153.6 | 0.14 | 5.788 | 5.989 | 173 | 1.00 | 0.9940 | 0.910 | 0.940 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.14 | 5.668 | 6.246 | 175 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.14 | 5.644 | 6.020 | 176 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 49.31 | 2.035 | 2.723 | 507 | 0.99 | 0.9940 | 0.960 | 0.960 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 49.31 | 0.391 | 0.599 | 2,564 | 0.98 | 0.8960 | 0.540 | 0.540 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 49.31 | 1.166 | 1.571 | 877 | 1.01 | 0.9830 | 0.900 | 0.900 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 15.37 | 0.727 | 0.995 | 1,384 | 1.00 | 0.9280 | 0.300 | 0.410 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 15.37 | 0.146 | 0.214 | 6,915 | 1.00 | 0.8720 | 0.210 | 0.260 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 15.37 | 0.419 | 0.559 | 2,441 | 1.01 | 0.9170 | 0.290 | 0.380 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 620.3 | 6.65 | 15.644 | 18.250 | 64 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 805.3 | 21.15 | 0.230 | 0.293 | 4,417 | 1.00 | 0.9930 | 0.900 | 0.940 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.15 | 0.250 | 0.314 | 4,041 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 650.0 | 41.30 | 0.631 | 0.879 | 1,634 | 0.99 | 0.9970 | 0.980 | 0.980 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 650.0 | 41.30 | 0.362 | 0.526 | 2,825 | 1.02 | 0.9860 | 0.880 | 0.880 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.56 | 4.875 | 5.120 | 204 | 1.01 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.0 | 3.36 | 4.843 | 5.019 | 206 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 24.31 | 0.849 | 0.957 | 1,198 | 1.02 | 0.9960 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 24.31 | 0.822 | 0.939 | 1,231 | 1.01 | 0.9840 | 0.770 | 0.860 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 24.31 | 14.729 | 17.139 | 68 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 248.12 | 0.409 | 0.542 | 2,481 | 1.02 | 0.9890 | 0.920 | 0.915 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 248.12 | 0.398 | 0.536 | 2,561 | 1.01 | 0.9825 | 0.775 | 0.850 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.81 | 84.322 | 87.033 | 12 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 0.73 | 24.923 | 27.931 | 40 | 1.00 | 0.9960 | 0.920 | 0.965 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.73 | 25.115 | 29.319 | 39 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 0.73 | 25.246 | 28.227 | 39 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 325.02 | 2.476 | 3.652 | 412 | 1.01 | 0.9810 | 0.900 | 0.895 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 325.02 | 0.506 | 0.880 | 1,923 | 1.01 | 0.8725 | 0.475 | 0.470 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 325.02 | 1.396 | 2.080 | 722 | 0.98 | 0.9720 | 0.850 | 0.845 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 116.94 | 0.882 | 1.315 | 1,138 | 1.00 | 0.9205 | 0.250 | 0.435 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 116.94 | 0.195 | 0.394 | 4,961 | 0.98 | 0.8390 | 0.170 | 0.270 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 116.94 | 0.500 | 0.762 | 1,984 | 1.01 | 0.9140 | 0.250 | 0.430 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3102.0 | 35.23 | 76.874 | 80.625 | 13 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4020.7 | 141.19 | 0.255 | 0.336 | 4,010 | 1.00 | 0.9775 | 0.835 | 0.870 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4020.7 | 141.19 | 0.278 | 0.361 | 3,663 | 1.01 | 0.9815 | 0.905 | 0.900 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3239.9 | 255.45 | 0.698 | 0.979 | 1,465 | 1.01 | 0.9820 | 0.910 | 0.905 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3239.9 | 255.45 | 0.411 | 0.592 | 2,464 | 1.01 | 0.9740 | 0.865 | 0.860 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 13.20 | 23.676 | 26.400 | 42 | 1.00 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 96.16 | 2.138 | 2.585 | 473 | 0.98 | 0.9960 | 0.965 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 96.16 | 2.083 | 2.525 | 487 | 1.00 | 0.9860 | 0.795 | 0.870 | No (ANN+INT8) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 1T | 10.0 | 0.08 | 0.160 | 0.168 | 6,234 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.074 | 0.081 | 13,407 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.053 | 0.059 | 18,786 | 1.02 | 0.9927 | 0.877 | 0.930 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.068 | 0.075 | 14,630 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.076 | 0.084 | 13,040 | 1.00 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.16 | 0.144 | 0.184 | 6,916 | 1.01 | 0.9977 | 0.977 | 0.967 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.16 | 0.036 | 0.051 | 27,773 | 1.01 | 0.9440 | 0.677 | 0.670 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.16 | 0.090 | 0.118 | 11,109 | 1.00 | 0.9923 | 0.937 | 0.927 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.08 | 0.082 | 0.105 | 12,145 | 1.01 | 0.9307 | 0.247 | 0.430 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.08 | 0.020 | 0.030 | 48,094 | 1.01 | 0.8950 | 0.187 | 0.307 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.08 | 0.050 | 0.065 | 19,891 | 0.99 | 0.9283 | 0.243 | 0.423 | No (ANN) |
| Engine-4 exact f32 | 1T | 8.0 | 0.00 | 0.693 | 0.712 | 1,439 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 Flat (FP32) | 1T | 8.5 | 0.12 | 0.131 | 0.145 | 7,556 | 0.98 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 15.6 | 0.24 | 0.049 | 0.061 | 20,230 | 1.01 | 0.9807 | 0.703 | 0.813 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 15.6 | 0.24 | 0.054 | 0.065 | 18,466 | 1.01 | 0.9987 | 0.987 | 0.977 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 11.9 | 0.24 | 0.063 | 0.078 | 15,784 | 0.99 | 1.0000 | 1.000 | 0.990 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 11.9 | 0.24 | 0.041 | 0.052 | 24,099 | 1.01 | 0.9953 | 0.957 | 0.947 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.03 | 0.060 | 0.073 | 16,565 | 0.99 | 0.9990 | 0.983 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.05 | 0.063 | 0.077 | 15,737 | 0.98 | 0.9990 | 0.983 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.28 | 0.536 | 0.576 | 1,864 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 19.7 | 1.26 | 0.642 | 0.835 | 1,538 | 1.00 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 19.7 | 1.26 | 0.394 | 0.535 | 2,522 | 0.99 | 0.9980 | 0.980 | 0.970 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.04 | 0.776 | 0.800 | 1,288 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 139.32 | 0.154 | 0.182 | 6,582 | 1.01 | 0.9924 | 0.938 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 640.0 | 139.32 | 0.150 | 0.177 | 6,731 | 1.00 | 0.9702 | 0.724 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.13 | 11.171 | 12.255 | 89 | 1.00 | 1.0000 | 1.000 | — | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 128.0 | 0.10 | 5.146 | 5.448 | 194 | 0.99 | 0.9852 | 0.858 | — | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.10 | 5.187 | 5.434 | 192 | 1.00 | 0.9990 | 1.000 | — | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.10 | 5.207 | 5.469 | 192 | 1.00 | 0.9990 | 1.000 | — | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 88.72 | 0.483 | 0.635 | 2,125 | 1.02 | 0.9930 | 0.942 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 88.72 | 0.101 | 0.152 | 9,842 | 1.01 | 0.8118 | 0.284 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 88.72 | 0.279 | 0.370 | 3,673 | 1.00 | 0.9692 | 0.788 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 43.21 | 0.264 | 0.340 | 3,880 | 1.00 | 0.9080 | 0.304 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 43.21 | 0.051 | 0.077 | 19,374 | 0.99 | 0.7754 | 0.112 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 43.21 | 0.149 | 0.191 | 6,838 | 1.01 | 0.8954 | 0.272 | — | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 563.2 | 12.95 | 21.735 | 23.973 | 46 | 1.00 | 0.9996 | 1.000 | — | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 988.4 | 57.02 | 0.103 | 0.123 | 9,834 | 1.01 | 0.9838 | 0.850 | — | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 57.02 | 0.118 | 0.138 | 8,597 | 1.02 | 0.9926 | 0.942 | — | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 847.6 | 68.11 | 0.123 | 0.151 | 8,276 | 1.00 | 0.9920 | 0.932 | — | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 847.6 | 68.11 | 0.073 | 0.090 | 13,992 | 1.01 | 0.9690 | 0.784 | — | No (ANN) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 3.01 | 5.179 | 5.408 | 192 | 1.00 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 72.67 | 0.532 | 0.576 | 1,887 | 1.02 | 0.9910 | 0.924 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 72.67 | 0.524 | 0.578 | 1,905 | 0.99 | 0.9702 | 0.720 | — | No (ANN+INT8) |
| Engine-6 HNSW (m=32, efS=128) | srv | 1621.5 | 235.90 | 2.639 | 3.500 | 390 | 1.00 | 0.9962 | 0.974 | — | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 1621.5 | 235.90 | 1.535 | 1.953 | 675 | 1.01 | 0.9866 | 0.906 | — | No (ANN) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.043 | 0.050 | 0.043 | 23,204 | 1.01 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.076 | 0.083 | 0.077 | 13,001 | 1.01 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.454 | 0.497 | 0.458 | 2,185 | 1.01 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.474 | 0.516 | 0.476 | 2,101 | 0.97 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.298 | 0.305 | 0.298 | 3,357 | 1.00 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 | none | 0.350 | 0.476 | 0.354 | 2,825 | 1.00 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 | none | 0.152 | 0.166 | 0.154 | 6,488 | 1.00 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.125 | 0.137 | 0.126 | 7,951 | 0.99 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 | none | 0.188 | 0.277 | 0.193 | 5,168 | 0.99 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.153 | 0.193 | 0.155 | 6,466 | 1.00 | 0.730 | 0.860 |
| System-X VerifiedStore (mmap) | 1 | none | 0.144 | 0.158 | 0.144 | 6,921 | 1.01 | 0.990 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.037 | 0.044 | 0.037 | 26,796 | 1.00 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.061 | 0.068 | 0.062 | 16,109 | 1.01 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.438 | 0.481 | 0.440 | 2,273 | 0.98 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.455 | 0.499 | 0.457 | 2,187 | 1.01 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.241 | 0.250 | 0.243 | 4,121 | 1.01 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.351 | 0.481 | 0.355 | 2,820 | 1.00 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 | none | 0.127 | 0.147 | 0.129 | 7,744 | 1.01 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.110 | 0.122 | 0.111 | 9,015 | 0.99 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 | none | 0.181 | 0.267 | 0.185 | 5,395 | 0.99 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.146 | 0.186 | 0.148 | 6,770 | 1.00 | 0.860 | 0.920 |
| System-X VerifiedStore (mmap) | 1 | none | 0.056 | 0.067 | 0.057 | 17,649 | 0.99 | 1.000 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.423 | 0.490 | 0.421 | 2,373 | 0.99 | 0.990 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 7.464 | 8.035 | 7.484 | 134 | 1.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.883 | 0.955 | 0.880 | 1,137 | 1.01 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 8.116 | 8.490 | 8.143 | 123 | 1.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 8.364 | 8.620 | 8.383 | 119 | 1.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.334 | 0.452 | 0.337 | 2,965 | 1.01 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 | none | 0.814 | 1.185 | 0.823 | 1,216 | 0.99 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 1 | none | 7.871 | 8.318 | 7.888 | 127 | 1.00 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.159 | 0.202 | 0.161 | 6,210 | 1.01 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 | none | 1.105 | 3.061 | 1.195 | 837 | 1.00 | 0.960 | 0.960 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.432 | 1.098 | 0.475 | 2,105 | 0.99 | 0.670 | 0.780 |
| System-X VerifiedStore (mmap) | 1 | none | 2.481 | 2.685 | 2.500 | 400 | 1.00 | 1.000 | 1.000 |

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.353 | 0.414 | 0.352 | 2,845 | 1.01 | 0.993 | 0.988 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.978 | 1.113 | 0.987 | 1,013 | 0.99 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.140 | 1.235 | 1.141 | 877 | 1.02 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.663 | 1.782 | 1.671 | 599 | 0.99 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.381 | 3.850 | 3.396 | 294 | 1.00 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 | none | 0.460 | 0.658 | 0.463 | 2,160 | 1.00 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 | none | 2.686 | 2.856 | 2.694 | 371 | 1.00 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.672 | 0.716 | 0.675 | 1,483 | 0.99 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 | none | 1.586 | 2.847 | 1.659 | 603 | 1.00 | 0.967 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 | none | 1.209 | 1.747 | 1.239 | 807 | 1.00 | 0.730 | 0.821 |
| System-X VerifiedStore (mmap) | 1 | none | 3.333 | 3.525 | 3.350 | 299 | 1.00 | 0.987 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.303 | 0.349 | 0.302 | 3,310 | 0.99 | 0.993 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.659 | 0.694 | 0.662 | 1,511 | 0.99 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.795 | 0.854 | 0.796 | 1,256 | 1.00 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.179 | 1.251 | 1.183 | 846 | 1.01 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.001 | 2.038 | 1.975 | 506 | 1.00 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 | none | 0.456 | 0.653 | 0.460 | 2,174 | 1.00 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 | none | 1.117 | 1.148 | 1.120 | 892 | 1.00 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.560 | 0.578 | 0.561 | 1,781 | 1.00 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 | none | 1.526 | 2.703 | 1.586 | 630 | 1.00 | 0.968 | 0.965 |
| Engine-7 IVF SQ8 all probes | 1 | none | 1.138 | 1.656 | 1.164 | 859 | 1.00 | 0.723 | 0.816 |
| System-X VerifiedStore (mmap) | 1 | none | 0.213 | 0.230 | 0.213 | 4,688 | 1.01 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.533 | 0.591 | 0.526 | 1,901 | 0.99 | 0.963 | 0.956 |
| Engine-1 Embedded exact (FP32) | 1 | none | 73.020 | 76.812 | 73.491 | 14 | 1.00 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 2.637 | 2.877 | 2.599 | 385 | 1.00 | 0.993 | 0.986 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 77.151 | 79.630 | 77.161 | 13 | 1.00 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 | none | 68.142 | 70.158 | 68.248 | 15 | 1.00 | 1.000 | 0.993 |
| Engine-3 HNSW efS128 | 1 | none | 0.471 | 0.854 | 0.485 | 2,060 | 0.99 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 | none | 1.293 | 2.016 | 1.316 | 760 | 1.00 | 0.940 | 0.932 |
| Engine-5 Flat (FP32) | 1 | none | 80.413 | 85.951 | 80.441 | 12 | 1.00 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.206 | 0.279 | 0.207 | 4,819 | 1.00 | 0.945 | 0.938 |
| Engine-7 IVF F32 all probes | 1 | none | 8.478 | 17.098 | 8.853 | 113 | 1.00 | 0.970 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 | none | 4.831 | 8.611 | 4.963 | 202 | 1.00 | 0.703 | 0.797 |
| System-X VerifiedStore (mmap) | 1 | none | 24.562 | 26.610 | 24.673 | 41 | 1.00 | 0.989 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.457 | 2,190 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.490 | 2,042 | 1.02 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 8.686 | 115 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.587 | 387 | 1.00 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.508 | 399 | 1.01 | 0.954 | 0.710 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.359 | 2,784 | 0.99 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.202 | 4,941 | 1.02 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.318 | 3,145 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 1T | 0.165 | 6,064 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.134 | 7,469 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 1T | 0.122 | 8,189 | 1.01 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.639 | 1,565 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 1.084 | 922 | 1.03 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 41.575 | 24 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.620 | 382 | 1.00 | 0.050 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.696 | 371 | 1.01 | 0.938 | 0.590 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.361 | 2,768 | 1.00 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.206 | 4,863 | 1.02 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.640 | 1,562 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 1T | 0.804 | 1,244 | 1.02 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.414 | 2,416 | 1.01 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 1T | 1.153 | 868 | 1.02 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.692 | 1,445 | 0.99 | 0.997 | 0.970 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 2.195 | 456 | 0.99 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 75.087 | 13 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.584 | 387 | 1.00 | 0.106 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.663 | 375 | 1.01 | 0.926 | 0.490 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.368 | 2,720 | 0.99 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.210 | 4,764 | 1.00 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.567 | 638 | 0.99 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 1T | 2.461 | 406 | 0.99 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 1.172 | 853 | 1.00 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 1T | 2.260 | 442 | 1.00 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.805 | 1,242 | 1.02 | 0.998 | 0.980 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 5.307 | 188 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 142.384 | 7 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.640 | 379 | 1.00 | 0.260 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.947 | 339 | 0.99 | 0.910 | 0.420 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.381 | 2,626 | 1.01 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.218 | 4,596 | 0.99 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 3.210 | 312 | 1.03 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 1T | 3.782 | 264 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.599 | 1,670 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 1T | 3.037 | 329 | 1.01 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.855 | 1,170 | 1.04 | 0.995 | 0.940 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 10.273 | 97 | 0.99 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 147.815 | 7 | 1.00 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.641 | 379 | 1.01 | 0.512 | 0.010 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.532 | 283 | 1.00 | 0.882 | 0.330 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.403 | 2,484 | 0.97 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.228 | 4,383 | 1.02 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 5.674 | 176 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 1T | 6.186 | 162 | 1.01 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.401 | 2,495 | 1.00 | 0.997 | 0.960 | — | 30.0 |
| 50% | System-X filtered (ord) | 1T | 2.570 | 389 | 1.02 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.029 | 0.036 | 34,356 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.027 | 0.034 | 36,730 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.462 | 0.508 | 2,119 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.458 | 0.503 | 2,165 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 3.557 | 3.652 | 281 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.366 | 3.473 | 297 | 1.00 | 0.946 | 0.680 | 0.680 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.351 | 0.481 | 2,825 | 1.00 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.198 | 0.268 | 4,970 | 1.02 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.009 | 0.011 | 106,238 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.129 | 0.149 | 7,601 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.125 | 0.145 | 7,826 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 1T | 212.191 | 215.431 | 5 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-9 (indexed metadata, exact) | 1T | 101.141 | 103.274 | 10 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.053 | 0.063 | 18,491 | 0.99 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.073 | 0.080 | 13,682 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.098 | 0.113 | 9,914 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.526 | 0.561 | 1,897 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.543 | 0.598 | 1,835 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 3.769 | 3.908 | 265 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.432 | 3.513 | 292 | 1.01 | 0.973 | 0.830 | 0.820 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.350 | 0.478 | 2,819 | 1.00 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.200 | 0.267 | 4,966 | 1.00 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.057 | 0.063 | 17,451 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.431 | 0.458 | 2,307 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.463 | 0.489 | 2,150 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 1T | 228.924 | 238.107 | 4 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-9 (indexed metadata, exact) | 1T | 113.292 | 117.056 | 9 | 1.00 | 1.000 | 1.000 | 0.920 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.102 | 0.115 | 9,755 | 1.02 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.309 | 0.351 | 3,242 | 1.01 | 0.999 | 0.990 | 0.990 |
| 5% | Engine-1 Embedded exact (FP32) | 1T | 0.426 | 0.444 | 2,343 | 0.98 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 0.757 | 0.820 | 1,316 | 1.03 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 0.986 | 1.055 | 1,012 | 0.99 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 6.477 | 6.805 | 154 | 0.99 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.665 | 3.770 | 273 | 1.00 | 0.993 | 0.950 | 0.950 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.358 | 0.493 | 2,759 | 1.00 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.200 | 0.268 | 4,923 | 1.01 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.250 | 0.262 | 3,978 | 0.99 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 HNSW (efS=128, iterative) | srv | 3.993 | 7.495 | 239 | 1.00 | 0.990 | 0.920 | 0.920 |
| 5% | Engine-6 exact (FP32) | srv | 2.139 | 2.318 | 465 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 1T | 227.754 | 233.286 | 4 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-9 (indexed metadata, exact) | 1T | 113.452 | 115.697 | 9 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (1T) | 1T | 0.231 | 0.248 | 4,306 | 0.98 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.345 | 0.419 | 2,886 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 1.085 | 1.158 | 921 | 0.98 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 0.817 | 0.906 | 1,219 | 1.02 | 0.999 | 0.990 | 0.980 |
| 10% | Engine-1 exact=True (FP32) | srv | 1.749 | 1.856 | 569 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 8.785 | 9.791 | 113 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 10.243 | 13.930 | 94 | 1.00 | 0.997 | 0.970 | 0.960 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.359 | 0.489 | 2,758 | 1.00 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.202 | 0.270 | 4,902 | 0.98 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.622 | 0.656 | 1,601 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 2.484 | 5.197 | 364 | 0.99 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-6 exact (FP32) | srv | 5.670 | 6.177 | 175 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 1T | 238.102 | 241.999 | 4 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-9 (indexed metadata, exact) | 1T | 115.584 | 118.429 | 9 | 1.00 | 1.000 | 1.000 | 1.000 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.265 | 0.288 | 3,767 | 1.03 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.470 | 0.592 | 2,113 | 1.00 | 0.997 | 0.970 | 0.950 |
| 25% | Engine-1 Embedded exact (FP32) | 1T | 3.547 | 3.718 | 282 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 0.979 | 1.125 | 1,013 | 0.99 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv | 8.092 | 8.227 | 123 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 14.938 | 17.299 | 67 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 14.282 | 16.057 | 71 | 1.00 | 0.995 | 0.950 | 0.930 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.370 | 0.505 | 2,659 | 1.02 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.213 | 0.284 | 4,614 | 1.01 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.925 | 1.982 | 519 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 HNSW (efS=128, iterative) | srv | 2.276 | 3.449 | 434 | 1.01 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-6 exact (FP32) | srv | 17.399 | 19.807 | 57 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 1T | 271.981 | 278.449 | 4 | 1.00 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-9 (indexed metadata, exact) | 1T | 121.195 | 124.137 | 8 | 1.00 | 1.000 | 1.000 | 0.920 |
| 25% | System-X VerifiedStore (1T) | 1T | 0.543 | 0.581 | 1,833 | 1.01 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.647 | 0.854 | 1,529 | 0.99 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 Embedded exact (FP32) | 1T | 7.053 | 7.526 | 141 | 0.99 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.176 | 1.415 | 844 | 1.02 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 exact=True (FP32) | srv | 11.052 | 11.395 | 90 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 24.704 | 27.323 | 40 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 11.396 | 12.144 | 88 | 1.00 | 0.996 | 0.960 | 0.940 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.387 | 0.523 | 2,556 | 1.00 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.222 | 0.294 | 4,456 | 1.00 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 3.978 | 4.078 | 251 | 1.01 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 HNSW (efS=128, iterative) | srv | 2.239 | 3.485 | 440 | 0.99 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-6 exact (FP32) | srv | 48.918 | 51.105 | 20 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 1T | 332.107 | 338.860 | 3 | 1.00 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-9 (indexed metadata, exact) | 1T | 131.801 | 134.224 | 8 | 1.00 | 1.000 | 1.000 | 1.000 |
| 50% | System-X VerifiedStore (1T) | 1T | 1.643 | 1.742 | 606 | 1.00 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.437 | 0.504 | 2,308 | 1.01 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 7.278 | 7.514 | 137 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 0.853 | 0.937 | 1,176 | 1.02 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-1 exact=True (FP32) | srv | 8.040 | 8.234 | 124 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 156.128 | 170.068 | 6 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 5.589 | 6.063 | 179 | 1.00 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.330 | 0.446 | 3,000 | 0.98 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.188 | 0.250 | 5,233 | 1.02 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 9.039 | 9.308 | 110 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 2.152 | 3.369 | 458 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 49.035 | 51.673 | 20 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 1T | 1.099 | 1.428 | 902 | 1.00 | 0.997 | 0.970 | 0.970 |
| 100% | Engine-9 (indexed metadata, exact) | 1T | 93.432 | 96.264 | 11 | 0.99 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 2.488 | 2.610 | 401 | 0.99 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 524.12 | 522.6–525.8 (n=3) | 626.78 | 682.9 | — | 90.1 | 116.9 | 656.2 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 23.20 | 23.1–23.4 (n=3) | 42.38 | 21.3 | — | 644.8 | 45.8 | 620.3 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 23.40 | 23.4–23.5 (n=3) | 42.34 | 21.3 | — | 644.8 | 45.8 | 620.3 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 343.47 | 342.5–352.7 (n=3) | 313.25 | 706.7 | — | 29.9 | 61.3 | 675.3 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 22.61 | 22.6–25.2 (n=3) | 5.23 | 174.8 | — | 309.0 | 176.4 | 307.4 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 36.96 | 36.7–37.0 (n=3) | 5.47 | 187.7 | — | 294.2 | 190.3 | 291.6 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 17.30 | 16.9–18.0 (n=3) | 42.23 | 6.8 | — | 623.0 | 15.0 | 614.8 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 206.01 | 205.6–207.0 (n=3) | 18.29 | 621.2 | — | 8.6 | 629.3 | 0.4 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 523.72 | 520.9–525.5 (n=3) | 128.26 | 304.8 | — | 90.1 | 116.9 | 278.0 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 23.10 | 23.0–25.0 (n=3) | 1083.94 | 21.3 | — | 183.6 | 45.7 | 159.2 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 23.23 | 23.0–23.3 (n=3) | 12.89 | 21.3 | — | 183.6 | 45.7 | 159.2 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 344.53 | 342.9–349.6 (n=3) | 118.31 | 245.9 | — | 29.8 | 61.3 | 214.4 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 9.80 | 9.4–9.9 (n=3) | 1.68 | 45.2 | — | 78.8 | 46.8 | 77.2 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 21.20 | 20.9–21.6 (n=3) | 1.84 | 58.1 | — | 80.4 | 60.7 | 77.8 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 16.99 | 16.9–18.7 (n=3) | 12.27 | 6.8 | — | 162.2 | 15.0 | 154.0 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 69.82 | 69.2–70.1 (n=3) | 4.46 | 160.4 | — | 8.6 | 168.5 | 0.4 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 522.82 | 522.8–525.2 (n=3) | 377.87 | 700.3 | — | 90.3 | 116.9 | 673.6 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 38.70 | 38.4–39.1 (n=3) | 45.68 | 47.6 | — | 566.6 | 88.8 | 525.3 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 39.42 | 39.0–41.1 (n=3) | 45.51 | 47.6 | — | 566.6 | 88.8 | 525.3 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 132.93 | 130.8–134.7 (n=3) | 6.45 | 289.7 | — | 268.6 | 292.2 | 266.1 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 17.13 | 17.0–17.8 (n=3) | 32.72 | 6.8 | — | 520.6 | 15.0 | 512.4 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 175.71 | 175.1–176.0 (n=3) | 11.26 | 518.8 | — | 8.6 | 526.9 | 0.5 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 99.8 | 6.022 | 0.405 | 0.011 | 0.011 | 0.002 |
| System-X (every_op) | 101.4 | 6.603 | 0.398 | 1.002 | 0.970 | 0.926 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.16 | 4.87 | 674.4 |
| Engine-3 HNSW delete (full rebuild) | 3319.76 | 3319.76 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 3.38 | 3.82 | 293.8 |
| Engine-8 delete | 8.03 | 11.13 | 122.5 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.612 | 100.4 | 0.464 | 1.710 | 0.504 | 1.434 | 7.126 | 7.776 |
| every_op | 1.965 | 103.7 | 0.473 | 2.867 | 0.514 | 0.846 | 7.143 | 7.854 |
| group_commit | 1.997 | 102.6 | 0.469 | 3.007 | 0.514 | 0.831 | 7.888 | 8.606 |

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
| 6 | 32 | 2.6 | 1.2 | 0.088 | 0.103 | 11,226 |
| 31 | 32 | 2.6 | 6.2 | 0.086 | 0.098 | 11,520 |
| 32 | 32 | 2.6 | 6.4 | 0.087 | 0.097 | 11,396 |
| 33 | 64 | 4.4 | 6.6 | 0.105 | 0.121 | 9,413 |
| 384 | 384 | 22.4 | 76.8 | 0.327 | 0.452 | 2,866 |
| 385 | 416 | 24.2 | 77.0 | 0.351 | 0.368 | 2,839 |
| 1024 | 1024 | 58.4 | 204.8 | 1.614 | 1.732 | 610 |
| 1536 | 1536 | 87.2 | 307.2 | 2.545 | 2.621 | 393 |
| 3072 | 3072 | 173.6 | 614.4 | 5.830 | 6.192 | 171 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.195 | 2.351 | 454 |
| rust_search_mmr | 1.394 | 1.567 | 715 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 4.85 | 0.609 | 0.872 | 0.870 | 0.4025 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 4.85 | 2.886 | 3.180 | 0.972 | 0.4074 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 9.17 | 1.196 | 1.479 | 0.844 | 0.3989 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 9.17 | 3.671 | 4.123 | 0.977 | 0.4066 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 1.96 | 1.054 | 1.267 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 4.85 | 0.381 | 0.602 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 9.17 | 0.787 | 1.042 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 1.96 | 0.211 | 0.344 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 0.52 | 0.165 | 0.204 | 0.987 | 0.7202 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 0.52 | 0.238 | 0.281 | 0.987 | 0.7202 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.65 | 0.851 | 0.986 | 0.987 | 0.7182 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.65 | 0.846 | 0.913 | 0.983 | 0.7197 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.23 | 0.219 | 0.257 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 0.52 | 0.060 | 0.113 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.65 | 0.457 | 4.096 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.23 | 0.036 | 0.059 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.15 | 0.19 | 6,699 | 1.000 | — | 1.76 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.17 | 0.32 | 5,327 | 1.000 | — | 1.63 |
| 1% | 1 | Engine-10 InMemory (BF) | 17.51 | 21.56 | 56 | 1.000 | — | 1787.10 |
| 1% | 1 | Engine-2 (async) Flat | 7.18 | 7.73 | 138 | 1.000 | — | 4.06 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.75 | 4.80 | 267 | 0.910 | — | 2.24 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.26 | 0.39 | 3,765 | 1.000 | — | 1.53 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.94 | 2.35 | 8,050 | 1.000 | — | 1.14 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 1.14 | 2.84 | 5,842 | 1.000 | — | 1.73 |
| 1% | 8 | Engine-10 InMemory (BF) | 16.21 | 18.09 | 61 | 1.000 | — | 1627.66 |
| 1% | 8 | Engine-2 (async) Flat | 60.17 | 72.79 | 131 | 1.000 | — | 12.15 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 16.20 | 19.33 | 492 | 0.910 | — | 3.60 |
| 1% | 8 | System-X (async) (mmap, coal) | 1.01 | 4.51 | 5,760 | 1.000 | — | 2.52 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.44 | 0.56 | 2,245 | 1.000 | — | 1.47 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 1.77 | 2.93 | 587 | 1.000 | — | 2.72 |
| 10% | 1 | Engine-10 InMemory (BF) | 29.35 | 31.12 | 34 | 1.000 | — | 2933.55 |
| 10% | 1 | Engine-2 (async) Flat | 26.69 | 29.06 | 37 | 1.000 | — | 8.03 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 6.35 | 8.92 | 157 | 0.970 | — | 4.03 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.61 | 1.03 | 1,472 | 0.990 | — | 1.78 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 3.40 | 5.09 | 2,371 | 1.000 | — | 2.20 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 13.16 | 29.62 | 589 | 1.000 | — | 3.19 |
| 10% | 8 | Engine-10 InMemory (BF) | 29.34 | 31.01 | 34 | 1.000 | — | 2930.27 |
| 10% | 8 | Engine-2 (async) Flat | 220.76 | 254.60 | 36 | 1.000 | — | 16.75 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 35.77 | 41.86 | 218 | 0.970 | — | 3.74 |
| 10% | 8 | System-X (async) (mmap, coal) | 3.83 | 7.18 | 2,030 | 0.990 | — | 2.90 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.47 | 0.55 | 2,113 | 0.990 | — | 1.48 |
| none | 1 | Engine-1 (async) exact (FP32) | 7.27 | 7.60 | 137 | 1.000 | — | 3.16 |
| none | 1 | Engine-10 InMemory (BF) | 85.73 | 90.95 | 12 | 1.000 | — | 8631.37 |
| none | 1 | Engine-2 (async) Flat | 303.72 | 337.30 | 3 | 1.000 | — | 64.90 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.89 | 27.98 | 184 | 0.870 | — | 4.55 |
| none | 1 | System-X (async) (mmap, coal) | 2.50 | 2.58 | 398 | 1.000 | — | 2.89 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 3.72 | 6.07 | 2,159 | 0.990 | — | 1.47 |
| none | 8 | Engine-1 (async) exact (FP32) | 58.30 | 65.82 | 137 | 1.000 | — | 2.33 |
| none | 8 | Engine-10 InMemory (BF) | 85.60 | 87.86 | 12 | 1.000 | — | 8585.68 |
| none | 8 | Engine-2 (async) Flat | 2574.10 | 2820.44 | 3 | 1.000 | — | 238.57 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 14.87 | 15.57 | 540 | 0.870 | — | 2.18 |
| none | 8 | System-X (async) (mmap, coal) | 6.59 | 6.88 | 1,177 | 1.000 | — | 1.74 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 2.45 | 2.62 | 2.45 | 405.0 | 35.9 | 1.000 |
| arxiv768_100k | 8 | 6.56 | 6.73 | 0.82 | 1215.5 | 13.4 | 1.000 |
| arxiv768_1m | 1 | 24.17 | 25.79 | 24.17 | 41.2 | 36.4 | 1.000 |
| arxiv768_1m | 8 | 58.44 | 60.56 | 7.30 | 136.7 | 15.1 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 384.0 | 6.19 | 0.208 | 0.257 | 4,752 | 2.89 | 0.9960 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 384.0 | 6.19 | 0.195 | 0.247 | 5,055 | 2.95 | 0.9370 | 0.320 | 0.480 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 384.0 | 6.19 | 6.235 | 6.317 | 160 | 2.36 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.08 | 7.049 | 7.744 | 141 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.44 | 1.331 | 1.453 | 747 | 3.64 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 87.6 | 0.78 | 1.350 | 1.447 | 737 | 3.61 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 14.15 | 0.444 | 0.545 | 2,240 | 1.06 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 14.15 | 0.438 | 0.572 | 2,257 | 1.07 | 0.9540 | 0.420 | 0.580 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 14.15 | 8.013 | 8.453 | 125 | 1.32 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.44 | 23.275 | 24.084 | 43 | 0.83 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 91.03 | 0.346 | 0.632 | 2,820 | 3.58 | 0.9955 | 0.965 | 0.960 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 91.03 | 0.334 | 0.596 | 2,929 | 3.63 | 0.9335 | 0.270 | 0.435 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.83 | 69.820 | 71.825 | 14 | 3.99 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.67 | 17.287 | 17.516 | 58 | 3.96 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 124.43 | 0.779 | 0.971 | 1,291 | 1.82 | 0.9935 | 0.945 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 124.43 | 0.753 | 0.958 | 1,332 | 1.80 | 0.9315 | 0.255 | 0.415 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 768.0 | 12.33 | 0.441 | 0.553 | 2,303 | 2.87 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 768.0 | 12.33 | 0.430 | 0.543 | 2,359 | 2.87 | 0.9810 | 0.720 | 0.810 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 768.0 | 12.33 | 12.260 | 12.509 | 81 | 2.43 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.16 | 14.238 | 14.428 | 70 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.94 | 2.980 | 3.503 | 333 | 3.80 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.0 | 1.70 | 3.011 | 3.162 | 331 | 3.83 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 24.31 | 0.665 | 0.789 | 1,528 | 1.02 | 0.9960 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 24.31 | 0.652 | 0.789 | 1,556 | 1.08 | 0.9840 | 0.770 | 0.860 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 24.31 | 14.621 | 15.507 | 68 | 1.07 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 83.41 | 0.595 | 1.021 | 1,683 | 3.63 | 0.9940 | 0.960 | 0.955 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 83.41 | 0.578 | 0.993 | 1,733 | 3.63 | 0.9810 | 0.735 | 0.835 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.82 | 70.978 | 72.317 | 14 | 4.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 5.73 | 16.856 | 17.479 | 59 | 3.92 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 96.16 | 1.178 | 1.450 | 876 | 1.95 | 0.9960 | 0.965 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 96.16 | 1.164 | 1.470 | 878 | 2.02 | 0.9860 | 0.795 | 0.870 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 4T | 10.0 | 0.07 | 0.169 | 0.177 | 5,891 | 1.26 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 8.0 | 0.00 | 0.086 | 0.101 | 11,601 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 2.3 | 0.01 | 0.062 | 0.076 | 16,091 | 0.98 | 0.9990 | 0.983 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 2.3 | 0.03 | 0.065 | 0.078 | 15,453 | 1.00 | 0.9990 | 0.983 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.28 | 0.286 | 0.408 | 3,390 | 1.34 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.04 | 0.810 | 0.830 | 1,233 | 1.02 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 640.0 | 35.52 | 0.162 | 0.187 | 6,295 | 3.13 | 0.9962 | 0.972 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 640.0 | 35.52 | 0.157 | 0.187 | 6,459 | 3.14 | 0.9692 | 0.708 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.13 | 19.899 | 21.263 | 50 | 4.00 | 1.0000 | 1.000 | — | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 2.06 | 3.069 | 3.259 | 325 | 3.89 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 72.67 | 0.376 | 0.501 | 2,624 | 1.09 | 0.9910 | 0.924 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 72.67 | 0.367 | 0.480 | 2,707 | 1.12 | 0.9702 | 0.720 | — | No (ANN+INT8) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 526.0 | 0.35 | 0.315 | 0.587 | 3,041 | — | 0.9750 | 0.830 | 0.830 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 526.0 | 0.35 | 1.117 | 2.934 | 815 | — | 0.9960 | 0.960 | 0.960 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 71.4 | 1.12 | 0.099 | 0.139 | 9,834 | — | 0.9550 | 0.650 | 0.720 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.4 | 1.12 | 0.234 | 0.392 | 4,095 | — | 0.9750 | 0.750 | 0.820 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 134.2 | 0.35 | 0.156 | 0.270 | 6,258 | — | 0.9570 | 0.550 | 0.650 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 134.2 | 0.35 | 0.442 | 1.081 | 2,030 | — | 0.9780 | 0.670 | 0.780 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 154.0 | 0.35 | 0.124 | 0.200 | 7,863 | — | 0.9140 | 0.410 | 0.490 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 154.0 | 0.35 | 0.161 | 0.286 | 6,001 | — | 0.9580 | 0.550 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.44 | 2.526 | 2.606 | 396 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.44 | 1.324 | 1.453 | 750 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4248.9 | 4.96 | 0.543 | 0.944 | 1,802 | — | 0.9480 | 0.720 | 0.710 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4248.9 | 4.96 | 8.408 | 16.554 | 112 | — | 0.9935 | 0.945 | 0.935 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 557.5 | 11.92 | 0.289 | 0.366 | 3,415 | — | 0.9295 | 0.485 | 0.550 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 557.5 | 11.92 | 4.029 | 4.978 | 245 | — | 0.9595 | 0.640 | 0.710 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1082.4 | 5.01 | 0.369 | 0.550 | 2,672 | — | 0.9330 | 0.500 | 0.580 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.4 | 5.01 | 4.858 | 8.946 | 197 | — | 0.9730 | 0.665 | 0.750 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.3 | 5.01 | 0.215 | 0.342 | 4,569 | — | 0.9040 | 0.425 | 0.490 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.3 | 5.01 | 0.302 | 0.486 | 3,252 | — | 0.9330 | 0.500 | 0.580 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 6.69 | 24.050 | 24.810 | 42 | — | 0.9995 | 0.990 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 6.69 | 17.306 | 17.600 | 58 | — | 0.9995 | 0.990 | 1.000 | Formal exact |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 1073.8 | 0.66 | 0.466 | 0.848 | 2,110 | — | 0.9690 | 0.770 | 0.770 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.8 | 0.66 | 2.026 | 4.420 | 469 | — | 0.9970 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 147.2 | 2.61 | 0.271 | 0.349 | 3,595 | — | 0.9500 | 0.560 | 0.630 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.2 | 2.61 | 0.496 | 0.781 | 1,909 | — | 0.9810 | 0.720 | 0.810 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.64 | 0.233 | 0.390 | 4,148 | — | 0.9620 | 0.670 | 0.700 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.64 | 0.811 | 1.719 | 1,170 | — | 0.9880 | 0.830 | 0.880 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.64 | 0.183 | 0.302 | 5,285 | — | 0.9230 | 0.510 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.64 | 0.239 | 0.415 | 4,000 | — | 0.9590 | 0.670 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.97 | 4.844 | 4.993 | 206 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.97 | 2.964 | 3.134 | 336 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4989.3 | 3.94 | 0.694 | 1.191 | 1,365 | — | 0.9390 | 0.650 | 0.650 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4989.3 | 3.94 | 7.913 | 13.649 | 123 | — | 0.9980 | 0.980 | 0.975 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 658.2 | 11.74 | 0.615 | 0.769 | 1,602 | — | 0.9155 | 0.425 | 0.485 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 658.2 | 11.74 | 2.794 | 4.450 | 338 | — | 0.9780 | 0.705 | 0.805 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1266.4 | 3.93 | 0.524 | 0.729 | 1,879 | — | 0.9350 | 0.565 | 0.615 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1266.4 | 3.93 | 4.438 | 6.800 | 224 | — | 0.9910 | 0.860 | 0.905 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.2 | 3.92 | 0.265 | 0.420 | 3,697 | — | 0.8875 | 0.425 | 0.465 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.2 | 3.92 | 0.358 | 0.577 | 2,711 | — | 0.9330 | 0.570 | 0.620 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 6.69 | 23.997 | 24.982 | 42 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 6.69 | 16.850 | 17.431 | 59 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 57.1 | 0.02 | 0.061 | 0.084 | 16,478 | — | 0.9910 | 0.930 | 0.920 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.02 | 0.102 | 0.167 | 9,708 | — | 0.9983 | 0.983 | 0.973 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.40 | 0.028 | 0.037 | 35,643 | — | 0.9477 | 0.427 | 0.543 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.40 | 0.038 | 0.050 | 26,116 | — | 0.9527 | 0.447 | 0.570 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.01 | 0.036 | 0.048 | 27,806 | — | 0.9760 | 0.713 | 0.780 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.01 | 0.056 | 0.085 | 17,641 | — | 0.9830 | 0.757 | 0.830 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.01 | 0.026 | 0.033 | 39,534 | — | 0.9367 | 0.557 | 0.603 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.01 | 0.037 | 0.050 | 26,957 | — | 0.9517 | 0.607 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.062 | 0.076 | 16,030 | — | 0.9990 | 0.983 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 694.3 | 1.27 | 0.243 | 0.320 | 4,121 | — | 0.9578 | 0.718 | — | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 694.3 | 1.27 | 5.323 | 6.953 | 185 | — | 0.9984 | 0.988 | — | Prob (Prob) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 185.9 | 1.25 | 0.141 | 0.178 | 7,150 | — | 0.9358 | 0.518 | — | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 185.9 | 1.25 | 2.167 | 3.331 | 451 | — | 0.9688 | 0.696 | — | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.3 | 1.25 | 0.086 | 0.110 | 11,716 | — | 0.8790 | 0.354 | — | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.3 | 1.25 | 0.128 | 0.165 | 7,865 | — | 0.9358 | 0.518 | — | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.05 | 5.069 | 5.259 | 197 | — | 0.9992 | 0.998 | — | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 2.05 | 3.229 | 3.554 | 309 | — | 0.9992 | 0.998 | — | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.036 | 0.043 | 0.036 | 27,439 | 3.00 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.047 | 0.057 | 0.048 | 20,865 | 2.94 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.283 | 0.364 | 0.287 | 3,486 | 1.10 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.341 | 0.451 | 0.351 | 2,852 | 1.11 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.239 | 0.248 | 0.240 | 4,166 | 1.01 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 1 | none | 0.152 | 0.170 | 0.153 | 6,533 | 1.02 | 0.990 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.194 | 0.234 | 0.027 | 36,592 | 2.01 | 1.000 | 0.990 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 5.244 | 6.176 | 0.021 | 48,283 | 1.72 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.269 | 0.286 | 0.034 | 29,605 | 1.99 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 256 | native | 7.787 | 8.017 | 0.030 | 32,797 | 1.68 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 2.196 | 2.544 | 0.277 | 3,616 | 1.02 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 63.676 | 109.672 | 0.291 | 3,439 | 1.06 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 2.367 | 2.718 | 0.298 | 3,361 | 1.02 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 65.800 | 109.930 | 0.279 | 3,581 | 1.10 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.525 | 0.555 | 0.066 | 15,180 | 4.02 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 256 | native | 16.582 | 17.731 | 0.065 | 15,377 | 4.01 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 8 | native | 1.257 | 1.447 | 0.158 | 6,332 | 4.01 | 0.080 | 0.080 |
| Engine-3 HNSW efS128 | 256 | native | 37.136 | 37.831 | 0.145 | 6,889 | 3.99 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 1.176 | 1.253 | 0.147 | 6,789 | 3.28 | 1.000 | 0.990 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 34.129 | 34.593 | 0.133 | 7,511 | 3.56 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.473 | 0.606 | 0.059 | 16,901 | 2.61 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 13.680 | 40.264 | 0.057 | 17,425 | 2.65 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 8 | native | 0.430 | 0.518 | 0.054 | 18,479 | 1.56 | 0.990 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 9.022 | 10.181 | 0.036 | 27,896 | 1.90 | 0.990 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.038 | 0.053 | 0.064 | 15,537 | 2.83 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.050 | 0.061 | 0.077 | 13,054 | 2.88 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 0.822 | 2.087 | 0.243 | 4,111 | 1.98 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 0.851 | 2.010 | 0.243 | 4,116 | 2.07 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.299 | 0.332 | 0.078 | 12,805 | 3.94 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.559 | 0.844 | 0.146 | 6,843 | 3.91 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 0.515 | 0.803 | 0.131 | 7,618 | 3.57 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.178 | 0.427 | 0.053 | 18,868 | 2.81 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.198 | 15.909 | 0.204 | 4,913 | 1.00 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.152 | 15.673 | 0.156 | 6,424 | 1.00 | 0.730 | 0.860 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.166 | 0.201 | 0.043 | 23,011 | 3.91 | 0.990 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.045 | 0.052 | 0.046 | 21,972 | 2.74 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.069 | 0.075 | 0.070 | 14,347 | 2.19 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.270 | 0.334 | 0.273 | 3,659 | 1.10 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.322 | 0.428 | 0.332 | 3,009 | 1.12 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.236 | 0.243 | 0.237 | 4,223 | 1.00 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.057 | 0.069 | 0.058 | 17,258 | 1.00 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.218 | 0.235 | 0.027 | 36,716 | 1.51 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 5.980 | 6.129 | 0.023 | 42,757 | 1.15 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.396 | 0.422 | 0.050 | 20,120 | 1.23 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 11.938 | 12.110 | 0.047 | 21,411 | 1.04 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 2.134 | 2.475 | 0.269 | 3,719 | 1.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 61.920 | 110.732 | 0.287 | 3,482 | 1.06 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 2.300 | 2.719 | 0.309 | 3,241 | 1.01 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 64.742 | 111.652 | 0.297 | 3,367 | 1.10 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.491 | 0.511 | 0.062 | 16,212 | 4.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 15.351 | 16.767 | 0.060 | 16,574 | 4.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.258 | 1.426 | 0.159 | 6,304 | 3.99 | 0.110 | 0.110 |
| Engine-3 HNSW efS128 | 256 | native | 38.404 | 40.872 | 0.151 | 6,628 | 4.00 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 1.265 | 1.371 | 0.159 | 6,284 | 3.24 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 38.100 | 69.852 | 0.158 | 6,342 | 3.39 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.437 | 0.555 | 0.055 | 18,310 | 2.61 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 12.314 | 37.704 | 0.052 | 19,188 | 2.68 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 8 | native | 0.226 | 0.296 | 0.029 | 34,323 | 2.22 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 7.756 | 9.369 | 0.031 | 32,500 | 1.80 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.048 | 0.056 | 0.074 | 13,466 | 2.73 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.072 | 0.081 | 0.101 | 9,924 | 2.28 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 0.817 | 2.019 | 0.239 | 4,179 | 1.95 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 0.803 | 2.072 | 0.241 | 4,147 | 1.99 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.239 | 0.261 | 0.060 | 16,611 | 3.69 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.560 | 0.827 | 0.146 | 6,833 | 3.92 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 0.574 | 0.888 | 0.145 | 6,897 | 3.57 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.164 | 0.391 | 0.048 | 20,966 | 2.82 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.188 | 15.864 | 0.192 | 5,202 | 1.00 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.145 | 15.598 | 0.148 | 6,777 | 0.99 | 0.860 | 0.920 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.061 | 0.101 | 0.017 | 60,592 | 3.83 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.407 | 0.492 | 0.408 | 2,449 | 2.80 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 6.165 | 6.315 | 6.149 | 163 | 2.40 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.702 | 0.835 | 0.703 | 1,422 | 1.05 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 7.919 | 8.284 | 7.924 | 126 | 1.01 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 7.746 | 9.217 | 7.799 | 128 | 3.99 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 1.597 | 1.796 | 1.603 | 624 | 3.65 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 3.226 | 3.454 | 0.403 | 2,478 | 2.56 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 99.191 | 100.428 | 0.388 | 2,575 | 2.59 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 18.499 | 18.700 | 2.313 | 432 | 2.01 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 531.360 | 531.708 | 2.075 | 482 | 1.99 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 5.641 | 6.279 | 0.707 | 1,414 | 1.01 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 89.920 | 136.162 | 0.376 | 2,659 | 1.87 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 36.582 | 37.188 | 4.575 | 219 | 1.00 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 321.584 | 327.583 | 1.260 | 793 | 3.41 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 10.708 | 10.975 | 1.340 | 746 | 4.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 187.663 | 189.389 | 0.735 | 1,361 | 3.99 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.268 | 1.463 | 0.159 | 6,271 | 4.02 | 0.980 | 0.980 |
| Engine-3 HNSW efS128 | 256 | native | 37.375 | 39.011 | 0.147 | 6,784 | 4.01 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 8 | native | 2.135 | 2.522 | 0.268 | 3,734 | 3.40 | 0.970 | 0.970 |
| Engine-4 HNSW f32 efS128 | 256 | native | 58.897 | 59.380 | 0.230 | 4,344 | 3.91 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 18.316 | 28.338 | 2.407 | 416 | 3.83 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 738.651 | 804.688 | 2.916 | 343 | 3.89 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.480 | 0.724 | 0.063 | 15,983 | 3.04 | 0.950 | 0.950 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 13.731 | 39.183 | 0.058 | 17,263 | 3.35 | 0.950 | 0.950 |
| System-X VerifiedStore (mmap) | 8 | native | 2.628 | 2.974 | 0.330 | 3,031 | 3.42 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 52.985 | 105.276 | 0.226 | 4,428 | 3.21 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.413 | 21.742 | 0.429 | 2,333 | 2.78 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 24.535 | 60.993 | 6.166 | 162 | 2.43 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.271 | 2.532 | 0.344 | 2,905 | 2.55 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 19.500 | 26.909 | 4.894 | 204 | 3.69 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 29.415 | 35.308 | 7.361 | 136 | 3.99 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.527 | 0.806 | 0.137 | 7,325 | 3.92 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 3.384 | 9.378 | 0.869 | 1,151 | 1.03 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 11.514 | 22.970 | 3.203 | 312 | 3.89 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.185 | 0.276 | 0.051 | 19,520 | 3.65 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 1.262 | 41.287 | 1.281 | 781 | 1.01 | 0.960 | 0.960 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.471 | 27.022 | 0.504 | 1,984 | 1.00 | 0.670 | 0.780 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 5.723 | 16.675 | 1.517 | 659 | 3.88 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.107 | 0.203 | 0.115 | 8,710 | 3.32 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.406 | 0.637 | 0.449 | 2,226 | 3.00 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.668 | 0.784 | 0.671 | 1,489 | 1.44 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.003 | 1.201 | 1.014 | 986 | 1.71 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.314 | 3.806 | 3.310 | 302 | 1.01 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 1 | none | 1.080 | 1.867 | 1.149 | 871 | 3.20 | 0.987 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.664 | 1.100 | 0.103 | 9,671 | 2.51 | 1.000 | 0.995 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 18.364 | 19.003 | 0.071 | 14,070 | 2.94 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 8 | native | 1.266 | 2.378 | 0.172 | 5,803 | 3.20 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 256 | native | 33.669 | 34.918 | 0.132 | 7,576 | 3.50 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.662 | 4.471 | 0.462 | 2,165 | 1.37 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 106.196 | 165.068 | 0.473 | 2,116 | 1.30 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 4.219 | 4.852 | 0.519 | 1,928 | 1.60 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 102.894 | 155.708 | 0.429 | 2,329 | 1.67 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 8 | native | 7.337 | 8.164 | 0.923 | 1,083 | 4.01 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 256 | native | 243.685 | 246.950 | 0.939 | 1,065 | 4.01 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 8 | native | 1.831 | 2.153 | 0.228 | 4,393 | 4.01 | 0.046 | 0.046 |
| Engine-3 HNSW efS128 | 256 | native | 55.329 | 56.335 | 0.215 | 4,644 | 4.01 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 13.983 | 14.167 | 1.748 | 572 | 3.66 | 1.000 | 0.995 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 444.395 | 445.520 | 1.735 | 576 | 3.68 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.779 | 3.785 | 0.258 | 3,876 | 2.97 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 59.055 | 109.160 | 0.259 | 3,867 | 2.96 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 8 | native | 1.723 | 2.797 | 0.233 | 4,298 | 3.01 | 0.987 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 17.576 | 19.548 | 0.069 | 14,470 | 2.50 | 0.987 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.115 | 0.216 | 0.170 | 5,867 | 2.92 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.406 | 0.639 | 0.505 | 1,982 | 3.00 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.430 | 3.101 | 0.394 | 2,539 | 2.81 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.380 | 4.973 | 0.663 | 1,508 | 3.04 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 3.920 | 4.334 | 0.982 | 1,019 | 3.91 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.842 | 1.306 | 0.219 | 4,573 | 3.91 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 6.889 | 7.195 | 1.722 | 581 | 3.68 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.780 | 1.802 | 0.224 | 4,460 | 3.27 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 1.929 | 50.247 | 1.841 | 543 | 1.01 | 0.967 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 1.413 | 41.478 | 1.393 | 718 | 1.01 | 0.730 | 0.821 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.781 | 7.628 | 0.969 | 1,032 | 3.85 | 0.987 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.236 | 0.270 | 0.235 | 4,253 | 1.32 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.584 | 0.620 | 0.586 | 1,708 | 1.12 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.529 | 0.656 | 0.537 | 1,863 | 1.25 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.898 | 1.040 | 0.909 | 1,100 | 1.25 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.137 | 2.203 | 2.139 | 467 | 1.00 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 1 | none | 0.138 | 0.181 | 0.142 | 7,050 | 2.07 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 1.883 | 2.113 | 0.236 | 4,236 | 1.07 | 0.999 | 0.996 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 59.070 | 62.262 | 0.232 | 4,314 | 1.05 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 8 | native | 3.626 | 3.752 | 0.455 | 2,197 | 1.03 | 1.000 | 0.997 |
| Engine-1 Embedded exact (FP32) | 256 | native | 108.306 | 108.590 | 0.423 | 2,366 | 1.01 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 3.488 | 4.176 | 0.439 | 2,280 | 1.12 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 107.344 | 170.800 | 0.481 | 2,077 | 1.08 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 4.641 | 5.406 | 0.583 | 1,715 | 1.21 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 136.338 | 187.294 | 0.581 | 1,720 | 1.21 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 8 | native | 5.142 | 5.291 | 0.644 | 1,552 | 3.99 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 256 | native | 164.795 | 165.221 | 0.644 | 1,553 | 3.54 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 8 | native | 1.847 | 2.291 | 0.232 | 4,308 | 4.00 | 0.039 | 0.039 |
| Engine-3 HNSW efS128 | 256 | native | 55.042 | 56.774 | 0.216 | 4,638 | 3.97 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 12.245 | 12.494 | 1.526 | 655 | 3.58 | 1.000 | 0.997 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 388.471 | 389.140 | 1.518 | 659 | 3.63 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.317 | 2.242 | 0.190 | 5,271 | 3.07 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 51.050 | 53.887 | 0.200 | 5,003 | 2.89 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 8 | native | 0.480 | 0.661 | 0.063 | 15,892 | 2.47 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 13.927 | 53.422 | 0.062 | 16,030 | 2.29 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.243 | 0.295 | 0.270 | 3,703 | 1.33 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.599 | 0.667 | 0.629 | 1,591 | 1.14 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.106 | 2.320 | 0.307 | 3,254 | 2.57 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 1.746 | 3.537 | 0.482 | 2,075 | 2.70 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 2.095 | 2.625 | 0.579 | 1,726 | 3.73 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.835 | 1.279 | 0.214 | 4,665 | 3.95 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 6.032 | 6.642 | 1.497 | 668 | 3.64 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.622 | 1.699 | 0.201 | 4,985 | 2.88 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 1.892 | 49.312 | 1.803 | 555 | 1.01 | 0.968 | 0.965 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 1.266 | 37.582 | 1.262 | 792 | 1.01 | 0.723 | 0.816 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.285 | 0.612 | 0.076 | 13,105 | 3.41 | 0.992 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.851 | 1.266 | 0.856 | 1,168 | 3.53 | 0.992 | 0.985 |
| Engine-1 Embedded exact (FP32) | 1 | none | 57.605 | 61.254 | 57.963 | 17 | 3.97 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.439 | 1.602 | 1.399 | 715 | 2.00 | 0.993 | 0.986 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 60.150 | 62.279 | 60.289 | 17 | 3.46 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 | none | 69.661 | 73.684 | 69.827 | 14 | 3.99 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 17.281 | 17.597 | 17.298 | 58 | 3.95 | 0.989 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 6.767 | 7.368 | 0.842 | 1,187 | 3.63 | 0.992 | 0.985 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 203.949 | 205.541 | 0.795 | 1,257 | 3.72 | 0.992 | 0.985 |
| Engine-1 Embedded exact (FP32) | 8 | native | 94.852 | 98.182 | 11.867 | 84 | 3.97 | 1.000 | 0.993 |
| Engine-1 Embedded exact (FP32) | 256 | native | 2656.948 | 2660.953 | 10.378 | 96 | 3.98 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 9.634 | 11.527 | 1.199 | 834 | 2.48 | 0.993 | 0.986 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 262.203 | 266.185 | 1.024 | 976 | 2.94 | 0.993 | 0.986 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 121.232 | 131.403 | 15.226 | 66 | 2.88 | 1.000 | 0.993 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 3419.078 | 3423.619 | 13.358 | 75 | 2.89 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 8 | native | 101.431 | 106.754 | 12.731 | 79 | 3.99 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 1873.853 | 1879.095 | 7.321 | 137 | 3.99 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 8 | native | 1.801 | 2.497 | 0.228 | 4,387 | 3.95 | 0.926 | 0.920 |
| Engine-3 HNSW efS128 | 256 | native | 53.298 | 55.182 | 0.209 | 4,794 | 4.01 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 8 | native | 3.777 | 5.847 | 0.486 | 2,056 | 3.28 | 0.940 | 0.932 |
| Engine-4 HNSW f32 efS128 | 256 | native | 103.638 | 106.953 | 0.404 | 2,476 | 3.86 | 0.940 | 0.932 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 183.612 | 334.322 | 25.328 | 39 | 3.86 | 0.999 | 0.992 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 8974.705 | 9987.619 | 35.110 | 28 | 3.97 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.743 | 1.361 | 0.096 | 10,383 | 3.13 | 0.945 | 0.938 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 21.646 | 74.624 | 0.097 | 10,263 | 3.28 | 0.945 | 0.938 |
| System-X VerifiedStore (mmap) | 8 | native | 21.662 | 22.581 | 2.712 | 369 | 3.90 | 0.989 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 379.204 | 381.570 | 1.481 | 675 | 3.89 | 0.989 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.861 | 32.274 | 0.864 | 1,158 | 3.60 | 0.992 | 0.985 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 175.531 | 633.414 | 57.724 | 17 | 3.97 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 3.348 | 6.706 | 0.894 | 1,118 | 3.56 | 0.993 | 0.986 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 228.869 | 285.579 | 57.122 | 18 | 3.99 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 289.999 | 358.854 | 73.607 | 14 | 3.99 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.832 | 1.285 | 0.213 | 4,693 | 3.96 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 5.944 | 14.194 | 1.520 | 658 | 1.02 | 0.940 | 0.932 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 165.004 | 237.017 | 43.502 | 23 | 3.93 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.300 | 0.462 | 0.078 | 12,756 | 3.88 | 0.945 | 0.938 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 30.859 | 143.056 | 9.521 | 105 | 1.01 | 0.970 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 16.437 | 97.974 | 5.297 | 189 | 1.01 | 0.703 | 0.797 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 51.692 | 302.283 | 16.989 | 59 | 3.98 | 0.989 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.289 | 3,455 | 1.11 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.329 | 3,038 | 1.13 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 4.402 | 227 | 2.54 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.047 | 488 | 1.59 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.925 | 520 | 1.62 | 0.954 | 0.710 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.313 | 3,190 | 1.00 | 1.000 | 1.000 | — | 987.0 |
| 1% | System-X filtered (ord) | 4T | 0.122 | 8,208 | 0.99 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.459 | 2,177 | 1.09 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 0.825 | 1,213 | 1.06 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 18.591 | 54 | 2.87 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.096 | 477 | 1.58 | 0.050 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.987 | 503 | 1.69 | 0.938 | 0.590 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.657 | 1,522 | 0.99 | 1.000 | 1.000 | — | 5110.0 |
| 5% | System-X filtered (ord) | 4T | 1.148 | 871 | 1.02 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.517 | 1,935 | 1.07 | 0.997 | 0.970 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 2.059 | 486 | 1.04 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 32.301 | 31 | 2.94 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.128 | 470 | 1.57 | 0.106 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 1.993 | 502 | 1.68 | 0.926 | 0.490 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.573 | 636 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | System-X filtered (ord) | 4T | 0.794 | 1,260 | 3.40 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.626 | 1,598 | 1.06 | 0.998 | 0.980 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 4.975 | 201 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 55.342 | 18 | 3.08 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.194 | 456 | 1.59 | 0.260 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.249 | 445 | 1.64 | 0.910 | 0.420 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 3.137 | 319 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | System-X filtered (ord) | 4T | 1.296 | 772 | 3.63 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.671 | 1,491 | 1.04 | 0.995 | 0.940 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 9.849 | 102 | 0.99 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 58.744 | 17 | 3.04 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 2.214 | 452 | 1.60 | 0.512 | 0.010 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 2.748 | 364 | 1.61 | 0.882 | 0.330 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 5.713 | 175 | 1.01 | 1.000 | 1.000 | — | 50059.0 |
| 50% | System-X filtered (ord) | 4T | 1.387 | 721 | 3.56 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.239 | 4,187 | 2.02 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.241 | 4,145 | 2.11 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto/4C | 3.700 | 270 | 3.01 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.040 | 962 | 2.97 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 0.984 | 1,017 | 3.02 | 0.954 | 0.710 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.149 | 6,702 | 3.97 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.082 | 12,224 | 3.93 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.081 | 12,409 | 3.96 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 4T/4C | 0.136 | 7,363 | 3.50 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.056 | 17,989 | 2.80 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 4T/4C | 0.035 | 28,502 | 3.98 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.274 | 3,648 | 2.37 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.447 | 2,238 | 2.59 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto/4C | 15.933 | 63 | 3.16 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.036 | 965 | 2.98 | 0.050 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.051 | 951 | 2.99 | 0.938 | 0.590 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.151 | 6,619 | 3.95 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.075 | 13,254 | 3.80 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.186 | 5,367 | 3.83 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 4T/4C | 0.782 | 1,279 | 3.66 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.148 | 6,746 | 3.20 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 4T/4C | 0.423 | 2,363 | 3.94 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.290 | 3,446 | 2.43 | 0.997 | 0.970 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 1.023 | 978 | 2.69 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto/4C | 27.678 | 36 | 3.29 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.054 | 949 | 2.98 | 0.106 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.063 | 941 | 2.96 | 0.926 | 0.490 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.152 | 6,592 | 3.96 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.081 | 12,369 | 3.90 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.473 | 2,112 | 3.89 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 4T/4C | 0.804 | 1,244 | 3.30 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.439 | 2,275 | 3.07 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 4T/4C | 0.712 | 1,405 | 3.79 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.331 | 3,024 | 2.49 | 0.998 | 0.980 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 2.132 | 469 | 3.10 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto/4C | 51.533 | 19 | 3.33 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.105 | 905 | 2.93 | 0.260 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.157 | 864 | 3.03 | 0.910 | 0.420 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.154 | 6,476 | 3.98 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.082 | 12,141 | 3.91 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.961 | 1,041 | 3.90 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 4T/4C | 1.094 | 914 | 3.83 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.235 | 4,263 | 2.97 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 4T/4C | 1.212 | 825 | 3.90 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.350 | 2,854 | 2.53 | 0.995 | 0.940 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 3.665 | 273 | 3.48 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto/4C | 55.577 | 18 | 3.53 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.117 | 895 | 2.94 | 0.512 | 0.010 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.381 | 724 | 3.06 | 0.882 | 0.330 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.159 | 6,283 | 3.93 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.085 | 11,763 | 3.90 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 1.906 | 525 | 3.93 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 4T/4C | 1.887 | 530 | 3.84 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.160 | 6,259 | 2.91 | 0.997 | 0.960 | — | 30.0 |
| 50% | System-X filtered (ord) | 4T/4C | 1.330 | 752 | 3.76 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.035 | 0.043 | 28,588 | 2.55 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T | 0.030 | 0.041 | 32,514 | 2.48 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.298 | 0.455 | 3,114 | 1.10 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.294 | 0.425 | 3,257 | 1.09 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 3.171 | 3.300 | 315 | 1.33 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.063 | 3.196 | 327 | 1.33 | 0.946 | 0.680 | 0.680 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.010 | 0.013 | 103,784 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.096 | 0.105 | 10,274 | 1.06 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T | 0.053 | 0.063 | 18,660 | 1.01 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.051 | 0.063 | 19,059 | 2.63 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T | 0.064 | 0.073 | 15,409 | 2.73 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.354 | 0.794 | 2,541 | 1.13 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.368 | 0.501 | 2,650 | 1.10 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 3.395 | 3.602 | 294 | 1.34 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.096 | 3.295 | 322 | 1.34 | 0.973 | 0.830 | 0.820 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.058 | 0.065 | 17,025 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.394 | 0.407 | 2,531 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T | 0.103 | 0.116 | 9,706 | 1.00 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.144 | 0.152 | 6,894 | 2.38 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T | 0.236 | 0.247 | 4,215 | 2.30 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 0.576 | 0.677 | 1,724 | 1.11 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 0.739 | 0.870 | 1,341 | 1.06 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 5.434 | 5.701 | 184 | 1.39 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.259 | 3.465 | 306 | 1.36 | 0.993 | 0.950 | 0.950 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.243 | 0.253 | 4,102 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 exact (FP32) | srv | 2.073 | 2.152 | 486 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T | 0.233 | 0.250 | 4,293 | 1.00 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.273 | 0.320 | 3,663 | 2.22 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T | 0.562 | 0.604 | 1,777 | 2.10 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 0.641 | 0.733 | 1,545 | 1.07 | 0.999 | 0.990 | 0.980 |
| 10% | Engine-1 exact=True (FP32) | srv | 1.633 | 1.831 | 611 | 1.04 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 7.109 | 7.351 | 141 | 1.62 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 7.637 | 9.029 | 137 | 1.64 | 0.997 | 0.970 | 0.960 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.604 | 0.627 | 1,657 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 5.509 | 5.814 | 181 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T | 0.181 | 0.227 | 5,330 | 1.91 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.388 | 0.470 | 2,567 | 2.63 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T | 1.968 | 2.118 | 508 | 2.16 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 0.799 | 1.114 | 1,234 | 1.06 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv | 8.066 | 8.197 | 124 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 11.995 | 12.587 | 83 | 2.41 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 8.267 | 9.593 | 120 | 1.87 | 0.995 | 0.950 | 0.930 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.883 | 1.918 | 531 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 exact (FP32) | srv | 17.431 | 17.644 | 57 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | System-X VerifiedStore (4T) | 4T | 0.317 | 0.378 | 3,066 | 2.07 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.562 | 0.717 | 1,758 | 2.56 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 Embedded exact (FP32) | 4T | 4.228 | 4.543 | 236 | 2.18 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.007 | 1.288 | 983 | 1.03 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 exact=True (FP32) | srv | 10.950 | 11.177 | 91 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 20.005 | 20.699 | 50 | 2.84 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 7.300 | 8.070 | 137 | 1.72 | 0.996 | 0.960 | 0.940 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 3.852 | 3.922 | 260 | 1.01 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 exact (FP32) | srv | 18.925 | 19.520 | 53 | 0.90 | 1.000 | 1.000 | 0.980 |
| 50% | System-X VerifiedStore (4T) | 4T | 0.794 | 0.933 | 1,239 | 2.45 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.410 | 0.497 | 2,426 | 2.77 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T | 6.215 | 6.544 | 160 | 2.36 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 0.686 | 0.795 | 1,454 | 1.08 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-1 exact=True (FP32) | srv | 7.880 | 8.223 | 127 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 139.064 | 157.327 | 7 | 1.58 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.456 | 3.913 | 290 | 1.90 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T | 7.043 | 7.171 | 142 | 4.01 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 21.593 | 25.572 | 46 | 0.89 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (4T) | 4T | 1.362 | 1.484 | 730 | 3.56 | 1.000 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.033 | 0.054 | 7,099 | 2.46 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.029 | 0.045 | 7,456 | 2.46 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 0.828 | 2.457 | 3,591 | 1.85 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv/4C | 0.909 | 2.420 | 3,601 | 1.84 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto/4C | 4.886 | 7.985 | 780 | 3.12 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 4.563 | 7.374 | 840 | 3.24 | 0.946 | 0.680 | 0.680 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.566 | 0.818 | 6,819 | 3.94 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.320 | 0.458 | 12,016 | 3.94 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.041 | 0.054 | 83,994 | 1.60 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 4T/4C | 503.003 | 537.479 | 8 | 3.65 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T/4C | 0.077 | 0.151 | 46,442 | 3.06 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.055 | 0.073 | 6,158 | 2.56 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.069 | 0.082 | 5,650 | 2.63 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 0.952 | 2.484 | 3,520 | 1.95 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv/4C | 0.969 | 2.385 | 3,537 | 2.09 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto/4C | 5.940 | 8.781 | 655 | 3.08 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 4.451 | 7.137 | 770 | 3.06 | 0.973 | 0.830 | 0.820 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.495 | 0.767 | 7,628 | 3.85 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.314 | 0.454 | 12,171 | 3.92 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.059 | 0.095 | 60,335 | 3.90 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 4T/4C | 716.418 | 757.992 | 6 | 3.64 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T/4C | 0.107 | 0.132 | 34,642 | 3.90 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.149 | 0.165 | 3,846 | 2.46 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.238 | 0.252 | 2,860 | 2.34 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.156 | 2.420 | 3,016 | 2.36 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv/4C | 1.360 | 2.777 | 2,608 | 2.48 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto/4C | 10.571 | 14.114 | 377 | 3.24 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 5.121 | 8.111 | 759 | 3.19 | 0.993 | 0.950 | 0.950 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.572 | 0.821 | 6,735 | 4.00 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.316 | 0.461 | 12,060 | 3.90 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.248 | 0.268 | 15,555 | 3.93 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 4T/4C | 733.823 | 771.914 | 6 | 3.63 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T/4C | 0.249 | 0.301 | 15,304 | 3.86 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.275 | 0.324 | 2,571 | 2.25 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.544 | 0.609 | 1,479 | 2.20 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.263 | 2.555 | 2,818 | 2.41 | 0.999 | 0.990 | 0.980 |
| 10% | Engine-1 exact=True (FP32) | srv/4C | 2.721 | 5.067 | 1,339 | 2.56 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto/4C | 15.707 | 24.212 | 252 | 3.42 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 13.326 | 20.294 | 293 | 3.26 | 0.997 | 0.970 | 0.960 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.574 | 0.826 | 6,724 | 3.96 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.314 | 0.457 | 12,136 | 3.91 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.664 | 0.742 | 5,891 | 3.76 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 4T/4C | 749.495 | 792.172 | 5 | 3.64 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T/4C | 0.362 | 0.740 | 10,353 | 3.37 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.395 | 0.485 | 1,937 | 2.61 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T/4C | 1.973 | 2.101 | 464 | 2.17 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.430 | 2.994 | 2,467 | 2.50 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv/4C | 10.632 | 14.462 | 365 | 3.30 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto/4C | 32.529 | 47.485 | 123 | 3.71 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 16.262 | 24.840 | 240 | 3.40 | 0.995 | 0.950 | 0.930 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.585 | 0.845 | 6,562 | 3.96 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.321 | 0.479 | 11,740 | 3.87 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 2.428 | 3.103 | 1,577 | 3.88 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 4T/4C | 796.558 | 873.959 | 5 | 3.64 | 0.999 | 0.990 | 0.970 |
| 25% | System-X VerifiedStore (4T) | 4T/4C | 0.724 | 1.832 | 4,920 | 3.20 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.571 | 0.736 | 1,415 | 2.55 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 Embedded exact (FP32) | 4T/4C | 4.247 | 4.509 | 225 | 2.14 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.704 | 3.361 | 2,109 | 2.58 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 exact=True (FP32) | srv/4C | 14.888 | 20.296 | 260 | 3.52 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto/4C | 64.583 | 91.993 | 62 | 3.81 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 13.218 | 19.255 | 295 | 3.34 | 0.996 | 0.960 | 0.940 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.595 | 0.864 | 6,333 | 3.89 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.327 | 0.484 | 11,539 | 3.90 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 4.881 | 7.710 | 748 | 3.89 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 4T/4C | 902.221 | 1029.255 | 5 | 3.66 | 0.998 | 0.980 | 0.960 |
| 50% | System-X VerifiedStore (4T) | 4T/4C | 2.155 | 5.102 | 1,705 | 3.47 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.419 | 21.785 | 2,279 | 2.80 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T/4C | 24.850 | 56.029 | 160 | 2.41 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.228 | 2.416 | 2,969 | 2.52 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-1 exact=True (FP32) | srv/4C | 20.186 | 26.401 | 198 | 3.67 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto/4C | 276.153 | 343.555 | 14 | 3.56 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 7.561 | 11.108 | 517 | 3.13 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.557 | 0.794 | 6,944 | 3.95 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.305 | 0.445 | 12,570 | 3.93 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 25.636 | 38.039 | 155 | 3.98 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 4T/4C | 2.289 | 3.597 | 1,725 | 2.18 | 0.997 | 0.970 | 0.970 |
| 100% | System-X VerifiedStore (4T) | 4T/4C | 3.585 | 14.117 | 784 | 3.79 | 1.000 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 522.04 | 520.0–695.0 (n=3) | 400.94 | 1198.7 | — | 97.0 | 123.5 | 1172.3 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 24.83 | 24.2–49.4 (n=3) | 41.32 | 21.5 | — | 644.9 | 45.8 | 620.6 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 27.27 | 25.7–27.8 (n=3) | 40.82 | 21.5 | — | 644.9 | 45.8 | 620.6 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 344.34 | 339.4–603.7 (n=3) | 313.15 | 706.2 | — | 30.1 | 61.6 | 674.7 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 22.91 | 22.4–23.0 (n=3) | 4.37 | 175.0 | — | 309.3 | 176.3 | 307.9 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 38.16 | 37.7–50.1 (n=3) | 5.72 | 187.9 | — | 271.1 | 190.3 | 268.7 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 17.33 | 17.2–17.8 (n=3) | 29.25 | 8.5 | — | 623.0 | 15.0 | 616.4 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 192.46 | 191.5–194.0 (n=3) | 14.62 | 622.9 | — | 8.6 | 629.3 | 2.1 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 518.41 | 516.2–606.0 (n=3) | 99.49 | 533.7 | — | 97.3 | 123.7 | 507.3 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 25.34 | 24.3–25.4 (n=3) | 10.99 | 21.5 | — | 183.8 | 45.8 | 159.5 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 25.49 | 24.5–27.2 (n=3) | 11.61 | 21.5 | — | 183.8 | 45.8 | 159.5 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 343.41 | 342.2–422.8 (n=3) | 113.44 | 245.4 | — | 30.1 | 61.6 | 213.8 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 9.38 | 9.3–9.6 (n=3) | 3.68 | 45.5 | — | 79.1 | 46.7 | 77.8 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 21.68 | 21.3–22.0 (n=3) | 2.22 | 58.3 | — | 80.4 | 60.7 | 78.1 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 17.44 | 17.4–25.0 (n=3) | 13.98 | 8.3 | — | 162.2 | 15.0 | 155.4 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 62.01 | 61.5–63.3 (n=3) | 3.87 | 161.9 | — | 8.6 | 168.5 | 1.9 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 669.06 | 517.9–672.2 (n=3) | 299.88 | 677.1 | — | 97.2 | 123.6 | 650.7 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 43.25 | 42.8–245.5 (n=3) | 40.12 | 47.8 | — | 566.8 | 88.9 | 525.7 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 41.84 | 40.0–42.9 (n=3) | 41.53 | 47.7 | — | 566.8 | 88.9 | 525.6 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 145.10 | 143.2–504.7 (n=3) | 4.82 | 290.0 | — | 26.1 | 292.2 | 23.9 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 17.09 | 17.1–17.6 (n=3) | 37.14 | 11.8 | — | 520.6 | 15.0 | 517.5 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 168.95 | 168.6–170.8 (n=3) | 21.22 | 523.8 | — | 8.6 | 526.9 | 5.5 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 91.8 | 3.118 | 0.187 | 0.012 | 0.012 | 0.002 |
| System-X (every_op) | 91.9 | 6.477 | 0.161 | 1.067 | 1.048 | 0.985 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 0.90 | 3.29 | 830.9 |
| Engine-3 HNSW delete (full rebuild) | 912.88 | 912.88 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 3.78 | 4.76 | 259.5 |
| Engine-8 delete | 7.68 | 9.70 | 127.8 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.630 | 92.4 | 0.485 | 0.507 | 0.540 | 0.571 | 9.924 | 10.496 |
| every_op | 1.700 | 93.3 | 0.476 | 3.586 | 0.525 | 0.612 | 3.281 | 3.887 |
| group_commit | 1.672 | 93.3 | 0.549 | 3.390 | 0.553 | 0.644 | 10.327 | 10.918 |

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
| 6 | 32 | 2.6 | 1.2 | 0.036 | 0.042 | 27,959 |
| 31 | 32 | 2.6 | 6.2 | 0.034 | 0.041 | 29,008 |
| 32 | 32 | 2.6 | 6.4 | 0.035 | 0.041 | 28,775 |
| 33 | 64 | 4.4 | 6.6 | 0.040 | 0.047 | 24,761 |
| 384 | 384 | 22.4 | 76.8 | 0.116 | 0.125 | 8,595 |
| 385 | 416 | 24.2 | 77.0 | 0.117 | 0.127 | 8,487 |
| 1024 | 1024 | 58.4 | 204.8 | 0.711 | 0.847 | 1,387 |
| 1536 | 1536 | 87.2 | 307.2 | 1.388 | 1.478 | 720 |
| 3072 | 3072 | 173.6 | 614.4 | 3.577 | 3.918 | 278 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 1.399 | 1.546 | 712 |
| rust_search_mmr | 0.606 | 0.776 | 1,621 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 4.85 | 0.607 | 0.843 | 0.861 | 0.4030 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 4.85 | 2.774 | 3.064 | 0.968 | 0.4065 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 9.17 | 1.031 | 1.331 | 0.838 | 0.4010 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 9.17 | 3.412 | 3.889 | 0.974 | 0.4059 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 1.70 | 1.094 | 1.311 | 0.978 | 0.4075 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 1.70 | 0.731 | 0.944 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 4.85 | 0.384 | 0.598 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 9.17 | 0.630 | 0.897 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 1.70 | 0.211 | 0.342 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 0.52 | 0.166 | 0.203 | 0.973 | 0.7203 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 0.52 | 0.231 | 0.266 | 0.980 | 0.7264 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.65 | 0.560 | 0.717 | 0.987 | 0.7182 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.65 | 0.554 | 0.682 | 0.983 | 0.7223 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.21 | 0.218 | 0.256 | 0.997 | 0.7193 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.21 | 0.215 | 0.258 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 0.52 | 0.061 | 0.104 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.65 | 0.255 | 0.425 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.21 | 0.036 | 0.058 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.14 | 0.22 | 6,981 | 1.000 | — | 1.46 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.19 | 0.38 | 4,936 | 1.000 | — | 1.63 |
| 1% | 1 | Engine-10 InMemory (BF) | 23.23 | 23.88 | 43 | 1.000 | — | 1.14 |
| 1% | 1 | Engine-2 (async) Flat | 5.55 | 5.98 | 179 | 1.000 | — | 2.05 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 1.61 | 1.81 | 623 | 0.910 | — | 1.94 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.32 | 0.43 | 3,286 | 1.000 | — | 1.17 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.30 | 0.75 | 23,079 | 1.000 | — | 1.52 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.46 | 0.83 | 16,689 | 1.000 | — | 1.73 |
| 1% | 8 | Engine-10 InMemory (BF) | 23.31 | 23.89 | 172 | 1.000 | — | 579.88 |
| 1% | 8 | Engine-2 (async) Flat | 21.79 | 26.51 | 366 | 1.000 | — | 4.02 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 4.89 | 7.95 | 1,559 | 0.910 | — | 1.86 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.80 | 1.98 | 8,480 | 1.000 | — | 1.76 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.43 | 0.61 | 2,274 | 1.000 | — | 1.48 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 1.83 | 2.15 | 569 | 1.000 | — | 2.03 |
| 10% | 1 | Engine-10 InMemory (BF) | 32.03 | 33.13 | 31 | 1.000 | — | 1.14 |
| 10% | 1 | Engine-2 (async) Flat | 11.97 | 14.09 | 83 | 1.000 | — | 3.50 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.50 | 4.31 | 285 | 0.970 | — | 2.11 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.31 | 0.62 | 2,843 | 0.990 | — | 1.40 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.91 | 2.05 | 7,661 | 1.000 | — | 1.32 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 4.48 | 7.01 | 1,735 | 1.000 | — | 4.06 |
| 10% | 8 | Engine-10 InMemory (BF) | 31.73 | 33.53 | 125 | 1.000 | — | 775.92 |
| 10% | 8 | Engine-2 (async) Flat | 71.83 | 92.26 | 109 | 1.000 | — | 8.11 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 12.11 | 18.43 | 657 | 0.970 | — | 4.64 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.74 | 3.27 | 4,246 | 0.990 | — | 1.71 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.47 | 0.58 | 2,122 | 0.990 | — | 1.38 |
| none | 1 | Engine-1 (async) exact (FP32) | 8.38 | 8.90 | 120 | 1.000 | — | 1.83 |
| none | 1 | Engine-10 InMemory (BF) | 93.40 | 94.43 | 11 | 1.000 | — | 1.14 |
| none | 1 | Engine-2 (async) Flat | 153.64 | 163.43 | 6 | 1.000 | — | 7.74 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 1.56 | 9.79 | 505 | 0.870 | — | 1.98 |
| none | 1 | System-X (async) (mmap, coal) | 1.66 | 2.00 | 598 | 1.000 | — | 2.50 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.24 | 2.44 | 6,084 | 0.990 | — | 1.77 |
| none | 8 | Engine-1 (async) exact (FP32) | 31.06 | 45.84 | 257 | 1.000 | — | 3.45 |
| none | 8 | Engine-10 InMemory (BF) | 92.60 | 93.18 | 43 | 1.000 | — | 2314.96 |
| none | 8 | Engine-2 (async) Flat | 731.22 | 948.23 | 11 | 1.000 | — | 114.70 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 5.16 | 7.76 | 1,505 | 0.870 | — | 1.83 |
| none | 8 | System-X (async) (mmap, coal) | 4.16 | 4.77 | 1,895 | 1.000 | — | 3.15 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 1.63 | 1.83 | 1.63 | 608.5 | 53.9 | 1.000 |
| arxiv768_100k | 8 | 2.53 | 2.86 | 0.32 | 3146.6 | 34.8 | 1.000 |
| arxiv768_1m | 1 | 17.34 | 17.59 | 17.34 | 57.6 | 50.7 | 1.000 |
| arxiv768_1m | 8 | 23.62 | 27.18 | 2.95 | 340.1 | 37.2 | 1.000 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 1,876 | 5629 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.05 | 1.72 | 2.73 | 2.60 | 5.5 | 11.6 | 26 | — | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 22 | 71 / 3.2 | none (in-memory; save writes a snapshot) | 45.20 | 361.95 | 315.84 | 66.30 | 357.8 | 532.2 | 537 | — | — | 0/0 |
| MemStore Engine-8 | 131 | 394 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 23.34 | 22.40 | 20.27 | 8.80 | 105.1 | 56.8 | 450 | — | — | 0/0 |
| System-X (MemStore) (batched) | 6,200 | 18604 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.29 | 0.09 | 0.09 | 0.11 | 0.5 | 1.9 | 1,498 | — | — | 0/0 |
| System-X (MemStore) (every_op) | 1,874 | 5625 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.13 | 4.40 | 4.13 | 0.96 | 0.2 | 9.2 | 42 | — | — | 0/0 |
| System-X (MemStore) (group_commit) | 1,562 | 8390 / 5.4 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.29 | 2.12 | 1.63 | 1.30 | 0.4 | 3.3 | 3,117 | — | — | 0/0 |
| System-X (MemStore) (none) | 2,382 | 8390 / 3.5 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.32 | 0.12 | 0.09 | 0.10 | 0.5 | 0.2 | 3,001 | — | — | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 0.640 | 1.051 | 1,501 | 1.000 |
| 10,000 | MemStore Engine-8 | 18.151 | 18.607 | 55 | 1.000 |
| 10,000 | System-X (MemStore) | 0.122 | 0.214 | 7,780 | 1.000 |
| 50,000 | MemStore Engine-1 | 2.224 | 9.497 | 352 | 1.000 |
| 50,000 | MemStore Engine-8 | 91.049 | 156.838 | 10 | 1.000 |
| 50,000 | System-X (MemStore) | 0.283 | 0.723 | 3,021 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 221.87 | 61.30 | 0.613 | 3.62x | 1.000 |
| MemStore Engine-8 | 9059.80 | 9079.28 | 90.793 | 1.00x | 1.000 |
| System-X (MemStore) | 28.22 | 7.02 | 0.070 | 4.02x | 0.990 |

## Machine-C (x86_64, 4 cores, 29 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 24.32 | 0.262 | 0.359 | 3,743 | 1.00 | 0.9930 | 0.940 | 0.940 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 384.0 | 24.32 | 0.252 | 0.347 | 3,925 | 1.02 | 0.9510 | 0.350 | 0.570 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 384.0 | 24.32 | 18.779 | 20.604 | 53 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.13 | 17.903 | 20.487 | 55 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 76.8 | 0.18 | 4.084 | 4.202 | 244 | 0.99 | 0.9890 | 0.830 | 0.890 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.18 | 4.139 | 4.387 | 241 | 0.99 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 76.8 | 0.18 | 4.149 | 4.520 | 239 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 588.0 | 21.62 | 1.174 | 1.693 | 837 | 1.02 | 0.9970 | 0.970 | 0.970 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 588.0 | 21.62 | 0.218 | 0.411 | 4,435 | 1.00 | 0.8920 | 0.530 | 0.530 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 588.0 | 21.62 | 0.676 | 0.965 | 1,467 | 1.02 | 0.9850 | 0.880 | 0.880 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 185.3 | 8.83 | 0.447 | 0.647 | 2,217 | 0.98 | 0.8840 | 0.090 | 0.190 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 185.3 | 8.83 | 0.098 | 0.206 | 10,046 | 1.01 | 0.8220 | 0.050 | 0.130 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 185.3 | 8.83 | 0.260 | 0.402 | 3,764 | 0.98 | 0.8820 | 0.080 | 0.180 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 314.5 | 3.32 | 14.658 | 15.773 | 68 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 422.4 | 10.83 | 0.210 | 0.297 | 4,694 | 1.00 | 0.9770 | 0.690 | 0.800 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.83 | 0.228 | 0.322 | 4,321 | 0.99 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 341.7 | 14.43 | 0.511 | 0.719 | 1,911 | 1.01 | 0.9950 | 0.960 | 0.960 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 341.7 | 14.43 | 0.298 | 0.421 | 3,286 | 0.99 | 0.9870 | 0.900 | 0.900 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.29 | 3.470 | 3.585 | 287 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 87.6 | 1.78 | 3.483 | 4.379 | 284 | 0.99 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 16.86 | 0.880 | 0.985 | 1,129 | 0.98 | 0.9940 | 0.950 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 16.86 | 0.881 | 0.992 | 1,133 | 1.01 | 0.9470 | 0.420 | 0.560 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 16.86 | 19.189 | 22.053 | 52 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 822.0 | 37.80 | 2.983 | 4.228 | 332 | 1.00 | 0.9990 | 0.990 | 0.990 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 822.0 | 37.80 | 1.740 | 2.428 | 567 | 0.96 | 0.9940 | 0.950 | 0.950 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.67 | 57.788 | 60.584 | 17 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 422.41 | 0.443 | 0.615 | 2,251 | 1.02 | 0.9905 | 0.940 | 0.930 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 422.41 | 0.429 | 0.617 | 2,310 | 1.01 | 0.9345 | 0.375 | 0.485 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 1.40 | 204.882 | 209.034 | 5 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 1.84 | 63.330 | 65.945 | 16 | 1.00 | 0.9820 | 0.730 | 0.820 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.84 | 64.365 | 67.384 | 15 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.84 | 64.081 | 66.936 | 16 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4823.1 | 442.16 | 1.902 | 3.032 | 511 | 1.00 | 0.9880 | 0.935 | 0.925 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4823.1 | 442.16 | 0.445 | 0.865 | 2,192 | 1.01 | 0.8760 | 0.470 | 0.460 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4823.1 | 442.16 | 1.097 | 1.749 | 879 | 0.99 | 0.9700 | 0.830 | 0.820 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1601.8 | 214.70 | 1.119 | 1.711 | 878 | 1.00 | 0.8795 | 0.125 | 0.190 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1601.8 | 214.70 | 0.222 | 0.485 | 4,203 | 0.98 | 0.8185 | 0.080 | 0.125 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1601.8 | 214.70 | 0.621 | 1.010 | 1,578 | 1.00 | 0.8720 | 0.125 | 0.190 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3125.1 | 32.39 | 183.605 | 187.128 | 5 | 1.00 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4188.6 | 194.93 | 0.376 | 0.547 | 2,639 | 0.99 | 0.9685 | 0.655 | 0.735 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4188.6 | 194.93 | 0.412 | 0.625 | 2,404 | 1.00 | 0.9880 | 0.925 | 0.920 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3406.3 | 259.30 | 0.877 | 1.354 | 1,134 | 1.01 | 0.9895 | 0.930 | 0.925 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3406.3 | 259.30 | 0.524 | 0.801 | 1,915 | 1.00 | 0.9725 | 0.835 | 0.830 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 12.36 | 69.523 | 72.674 | 14 | 1.00 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 131.34 | 2.380 | 3.011 | 416 | 0.99 | 0.9950 | 0.955 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 131.34 | 2.327 | 2.950 | 420 | 1.00 | 0.9295 | 0.245 | 0.400 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 45.91 | 0.452 | 0.590 | 2,266 | 1.01 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 768.0 | 45.91 | 0.436 | 0.580 | 2,350 | 0.98 | 0.9830 | 0.710 | 0.840 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 1T | 768.0 | 45.91 | 37.621 | 40.541 | 26 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.27 | 38.324 | 41.197 | 26 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 153.6 | 0.37 | 13.247 | 14.335 | 75 | 0.99 | 0.9940 | 0.910 | 0.940 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.37 | 13.683 | 14.422 | 73 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 153.6 | 0.37 | 13.704 | 16.395 | 73 | 0.99 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1124.9 | 60.07 | 2.725 | 3.725 | 375 | 1.02 | 0.9940 | 0.960 | 0.960 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1124.9 | 60.07 | 0.521 | 0.768 | 1,914 | 1.00 | 0.9040 | 0.550 | 0.550 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1124.9 | 60.07 | 1.526 | 2.118 | 661 | 1.01 | 0.9810 | 0.890 | 0.890 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 319.6 | 18.74 | 0.910 | 1.242 | 1,107 | 0.99 | 0.9280 | 0.300 | 0.410 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 319.6 | 18.74 | 0.170 | 0.257 | 5,890 | 1.01 | 0.8730 | 0.190 | 0.240 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 319.6 | 18.74 | 0.534 | 0.725 | 1,907 | 1.00 | 0.9150 | 0.290 | 0.370 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 620.3 | 6.75 | 33.216 | 35.430 | 30 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 805.3 | 22.34 | 0.407 | 0.547 | 2,497 | 0.99 | 0.9930 | 0.900 | 0.940 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.34 | 0.439 | 0.600 | 2,303 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 650.0 | 36.91 | 1.459 | 2.138 | 695 | 0.99 | 0.9960 | 0.970 | 0.970 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 650.0 | 36.91 | 0.839 | 1.242 | 1,212 | 1.01 | 0.9850 | 0.870 | 0.870 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.59 | 10.442 | 11.590 | 95 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.0 | 3.67 | 10.470 | 11.268 | 95 | 0.99 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 29.53 | 1.099 | 1.241 | 913 | 1.00 | 0.9930 | 0.940 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 29.53 | 1.080 | 1.241 | 927 | 0.98 | 0.9820 | 0.710 | 0.830 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 29.53 | 39.217 | 41.885 | 25 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 321.08 | 0.639 | 0.845 | 1,603 | 0.99 | 0.9860 | 0.905 | 0.900 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 3840.0 | 321.08 | 0.614 | 0.844 | 1,666 | 0.98 | 0.9760 | 0.715 | 0.815 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 1.39 | 204.603 | 207.775 | 5 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 768.0 | 1.82 | 83.791 | 86.679 | 12 | 1.00 | 0.9960 | 0.920 | 0.965 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.82 | 84.056 | 86.990 | 12 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 768.0 | 1.82 | 84.229 | 87.467 | 12 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 4550.6 | 391.59 | 3.057 | 4.442 | 334 | 1.01 | 0.9785 | 0.890 | 0.885 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 4550.6 | 391.59 | 0.656 | 0.989 | 1,503 | 1.00 | 0.8820 | 0.480 | 0.475 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 4550.6 | 391.59 | 1.728 | 2.512 | 584 | 1.00 | 0.9690 | 0.830 | 0.825 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 1329.4 | 178.13 | 1.716 | 2.519 | 590 | 0.99 | 0.9205 | 0.245 | 0.430 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 1329.4 | 178.13 | 0.323 | 0.643 | 2,990 | 1.00 | 0.8440 | 0.160 | 0.260 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 1329.4 | 178.13 | 0.966 | 1.428 | 1,030 | 1.01 | 0.9125 | 0.240 | 0.415 | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 3102.0 | 31.17 | 181.113 | 184.675 | 6 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 4020.7 | 166.76 | 0.635 | 0.889 | 1,593 | 0.99 | 0.9800 | 0.825 | 0.860 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 4020.7 | 166.76 | 0.678 | 0.990 | 1,483 | 1.00 | 0.9845 | 0.900 | 0.895 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 3239.9 | 246.67 | 1.763 | 2.460 | 585 | 1.00 | 0.9815 | 0.905 | 0.900 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 3239.9 | 246.67 | 1.010 | 1.539 | 985 | 1.01 | 0.9735 | 0.865 | 0.860 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 11.39 | 71.375 | 75.112 | 14 | 1.00 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 189.42 | 3.258 | 3.902 | 312 | 0.98 | 0.9960 | 0.965 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 189.42 | 3.132 | 3.791 | 323 | 0.98 | 0.9835 | 0.750 | 0.850 | No (ANN+INT8) |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 1T | 10.0 | 0.09 | 0.347 | 0.389 | 2,813 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 1T | 8.0 | 0.00 | 0.278 | 0.304 | 3,522 | 0.98 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 2.0 | 0.01 | 0.082 | 0.109 | 11,815 | 1.00 | 0.9927 | 0.877 | 0.930 | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 2.0 | 0.01 | 0.112 | 0.147 | 8,536 | 0.99 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 2.0 | 0.01 | 0.122 | 0.154 | 7,954 | 1.01 | 1.0000 | 1.000 | 0.990 | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 16.8 | 0.22 | 0.252 | 0.332 | 3,979 | 1.00 | 0.9983 | 0.983 | 0.973 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 16.8 | 0.22 | 0.056 | 0.095 | 17,602 | 1.00 | 0.9440 | 0.690 | 0.683 | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 16.8 | 0.22 | 0.154 | 0.219 | 6,448 | 1.02 | 0.9930 | 0.940 | 0.930 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 16.8 | 0.13 | 0.103 | 0.139 | 9,684 | 1.02 | 0.9290 | 0.237 | 0.410 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 16.8 | 0.13 | 0.027 | 0.049 | 36,071 | 1.01 | 0.8927 | 0.177 | 0.300 | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 16.8 | 0.13 | 0.062 | 0.091 | 15,971 | 0.99 | 0.9263 | 0.230 | 0.400 | No (ANN) |
| Engine-4 exact f32 | 1T | 8.0 | 0.00 | 0.812 | 0.845 | 1,232 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 Flat (FP32) | 1T | 8.5 | 0.13 | 0.366 | 0.420 | 2,659 | 0.99 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 15.6 | 0.26 | 0.062 | 0.092 | 15,770 | 1.02 | 0.9807 | 0.703 | 0.813 | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 15.6 | 0.26 | 0.072 | 0.104 | 13,756 | 1.02 | 0.9987 | 0.987 | 0.977 | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 11.9 | 0.30 | 0.145 | 0.200 | 6,848 | 1.01 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 11.9 | 0.30 | 0.088 | 0.135 | 11,235 | 1.02 | 0.9947 | 0.950 | 0.940 | No (ANN) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.03 | 0.099 | 0.131 | 9,942 | 1.02 | 0.9990 | 0.983 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 2.3 | 0.06 | 0.108 | 0.143 | 9,090 | 1.01 | 0.9990 | 0.983 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.35 | 0.933 | 0.983 | 1,066 | 0.98 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 HNSW (m=32, efS=128) | srv | 19.7 | 1.95 | 1.037 | 1.345 | 955 | 0.98 | 0.9997 | 0.997 | 0.987 | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 19.7 | 1.95 | 0.671 | 0.887 | 1,482 | 1.01 | 0.9980 | 0.980 | 0.970 | No (ANN) |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.05 | 1.157 | 1.204 | 860 | 1.00 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 152.13 | 0.162 | 0.209 | 6,221 | 1.03 | 0.9924 | 0.940 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 1T | 640.0 | 152.13 | 0.156 | 0.204 | 6,425 | 1.02 | 0.9700 | 0.724 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.25 | 36.783 | 41.272 | 27 | 1.00 | 1.0000 | 1.000 | — | Exact FP32 |
| Engine-3 SQ8 (raw INT8) | 1T | 128.0 | 0.33 | 11.121 | 13.241 | 89 | 1.00 | 0.9852 | 0.858 | — | No |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.33 | 11.614 | 14.295 | 86 | 1.00 | 0.9990 | 1.000 | — | No (heuristic) |
| Engine-3 SQ8 + 5x rescore (top-50) | 1T | 128.0 | 0.33 | 11.930 | 14.206 | 83 | 1.00 | 0.9990 | 1.000 | — | No (heuristic) |
| Engine-4 HNSW-f32 (M=32, efS=128) | 1T | 1065.0 | 90.17 | 0.578 | 0.766 | 1,778 | 1.00 | 0.9924 | 0.936 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=16) | 1T | 1065.0 | 90.17 | 0.096 | 0.152 | 10,234 | 0.99 | 0.8108 | 0.286 | — | No (ANN) |
| Engine-4 HNSW-f32 (M=32, efS=64) | 1T | 1065.0 | 90.17 | 0.315 | 0.425 | 3,247 | 1.01 | 0.9680 | 0.788 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=128) | 1T | 796.5 | 33.57 | 0.206 | 0.278 | 4,924 | 1.00 | 0.9080 | 0.304 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=16) | 1T | 796.5 | 33.57 | 0.037 | 0.066 | 26,232 | 0.99 | 0.7740 | 0.116 | — | No (ANN) |
| Engine-4 HNSW-i8 (M=32, efS=64) | 1T | 796.5 | 33.57 | 0.112 | 0.160 | 8,950 | 1.00 | 0.8960 | 0.272 | — | No (ANN) |
| Engine-5 Flat (FP32) | 1T | 563.2 | 12.43 | 39.255 | 41.810 | 25 | 1.00 | 0.9996 | 1.000 | — | Exact FP32 |
| Engine-5 HNSW+INT8 (ef=128) | 1T | 988.4 | 56.37 | 0.122 | 0.184 | 8,012 | 0.98 | 0.9834 | 0.846 | — | No (ANN+INT8) |
| Engine-5 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 56.37 | 0.142 | 0.204 | 6,889 | 0.99 | 0.9922 | 0.938 | — | No (heuristic) |
| Engine-5 HNSW-f32 (m=32, ef=128) | 1T | 847.8 | 69.71 | 0.220 | 0.296 | 4,592 | 0.99 | 0.9928 | 0.936 | — | No (ANN) |
| Engine-5 HNSW-f32 (m=32, ef=64) | 1T | 847.8 | 69.71 | 0.122 | 0.177 | 8,111 | 1.01 | 0.9692 | 0.784 | — | No (ANN) |
| System-X VerifiedStore (l2, mmap) | 1T | 156.0 | 3.47 | 11.596 | 13.492 | 86 | 1.00 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 76.57 | 0.770 | 0.835 | 1,298 | 0.99 | 0.9918 | 0.940 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 76.57 | 0.774 | 0.841 | 1,293 | 0.99 | 0.9666 | 0.696 | — | No (ANN+INT8) |
| Engine-6 HNSW (m=32, efS=128) | srv | 1621.6 | 256.68 | 3.244 | 4.348 | 311 | 0.99 | 0.9966 | 0.978 | — | No (ANN) |
| Engine-6 HNSW (m=32, efS=64) | srv | 1621.6 | 256.68 | 1.935 | 2.486 | 533 | 1.00 | 0.9854 | 0.912 | — | No (ANN) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.070 | 0.099 | 0.073 | 13,742 | 0.99 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.155 | 0.182 | 0.160 | 6,258 | 1.00 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.706 | 0.754 | 0.706 | 1,416 | 0.99 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.805 | 0.860 | 0.807 | 1,240 | 1.00 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.403 | 0.443 | 0.408 | 2,450 | 1.01 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 | none | 0.638 | 0.873 | 0.650 | 1,539 | 1.01 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 | none | 0.355 | 0.405 | 0.362 | 2,760 | 1.00 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.200 | 0.249 | 0.207 | 4,830 | 1.00 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 | none | 0.342 | 0.509 | 0.352 | 2,842 | 1.00 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.262 | 0.362 | 0.268 | 3,735 | 1.01 | 0.730 | 0.860 |
| System-X VerifiedStore (mmap) | 1 | none | 0.415 | 0.457 | 0.418 | 2,390 | 1.00 | 0.990 | 1.000 |

**arxiv768_100k — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.043 | 0.062 | 0.044 | 22,892 | 1.02 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.127 | 0.152 | 0.131 | 7,646 | 1.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.649 | 0.704 | 0.652 | 1,535 | 1.00 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.748 | 0.796 | 0.748 | 1,336 | 1.01 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.323 | 0.351 | 0.325 | 3,075 | 1.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.638 | 0.872 | 0.650 | 1,540 | 1.00 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 | none | 0.261 | 0.307 | 0.266 | 3,753 | 0.99 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.154 | 0.197 | 0.160 | 6,231 | 1.02 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 | none | 0.326 | 0.493 | 0.337 | 2,968 | 0.99 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.247 | 0.344 | 0.252 | 3,970 | 0.99 | 0.860 | 0.920 |
| System-X VerifiedStore (mmap) | 1 | none | 0.065 | 0.087 | 0.066 | 15,062 | 1.02 | 1.000 | 1.000 |

**arxiv768_100k — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.630 | 0.743 | 0.626 | 1,598 | 1.00 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 21.740 | 24.862 | 21.956 | 46 | 1.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.208 | 1.333 | 1.203 | 831 | 1.00 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 19.714 | 21.873 | 19.791 | 51 | 1.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 21.378 | 24.913 | 21.608 | 46 | 1.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 | none | 0.631 | 0.861 | 0.639 | 1,566 | 1.01 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 | none | 1.327 | 1.899 | 1.348 | 742 | 1.00 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 1 | none | 16.812 | 18.993 | 16.817 | 59 | 1.00 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.235 | 0.326 | 0.239 | 4,186 | 1.00 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 | none | 1.965 | 6.681 | 2.254 | 444 | 1.00 | 0.960 | 0.960 |
| Engine-7 IVF SQ8 all probes | 1 | none | 0.720 | 1.815 | 0.771 | 1,297 | 1.00 | 0.670 | 0.780 |
| System-X VerifiedStore (mmap) | 1 | none | 3.714 | 4.935 | 3.769 | 265 | 1.00 | 1.000 | 1.000 |

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.427 | 0.591 | 0.432 | 2,317 | 0.99 | 0.994 | 0.989 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.594 | 1.650 | 1.598 | 626 | 1.01 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.549 | 1.676 | 1.551 | 645 | 1.00 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 2.498 | 2.582 | 2.502 | 400 | 1.00 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.982 | 4.096 | 3.990 | 251 | 1.00 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 | none | 0.854 | 1.216 | 0.855 | 1,169 | 1.00 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 | none | 2.621 | 2.687 | 2.629 | 380 | 1.00 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 1.379 | 1.443 | 1.385 | 722 | 1.00 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 | none | 2.070 | 2.940 | 2.115 | 473 | 1.00 | 0.967 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 | none | 1.783 | 2.331 | 1.809 | 553 | 1.00 | 0.729 | 0.820 |
| System-X VerifiedStore (mmap) | 1 | none | 3.679 | 3.909 | 3.698 | 270 | 1.00 | 0.987 | 1.000 |

**arxiv768_1m — filter: `1% clustered`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.429 | 0.609 | 0.433 | 2,310 | 1.00 | 0.997 | 0.994 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.230 | 1.271 | 1.238 | 808 | 0.99 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.180 | 1.297 | 1.182 | 846 | 0.99 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.904 | 1.990 | 1.909 | 524 | 1.00 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.001 | 3.302 | 2.997 | 334 | 1.00 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 | none | 0.854 | 1.241 | 0.858 | 1,166 | 1.00 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 | none | 1.826 | 1.881 | 1.834 | 545 | 1.00 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.850 | 0.893 | 0.852 | 1,173 | 1.00 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 | none | 1.996 | 2.781 | 2.036 | 491 | 1.00 | 0.966 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 | none | 1.671 | 2.140 | 1.692 | 591 | 1.00 | 0.722 | 0.815 |
| System-X VerifiedStore (mmap) | 1 | none | 0.466 | 0.517 | 0.468 | 2,136 | 0.99 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 1.110 | 1.260 | 1.095 | 913 | 1.01 | 0.965 | 0.958 |
| Engine-1 Embedded exact (FP32) | 1 | none | 206.059 | 211.738 | 206.624 | 5 | 1.00 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 3.953 | 4.355 | 3.910 | 256 | 1.00 | 0.991 | 0.983 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 202.536 | 207.516 | 202.427 | 5 | 1.00 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 196.229 | 199.168 | 196.584 | 5 | 1.00 | 1.000 | 0.993 |
| Engine-3 HNSW efS128 | 1 | none | 0.867 | 1.381 | 0.882 | 1,134 | 0.99 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 | none | 1.687 | 2.570 | 1.712 | 584 | 1.00 | 0.933 | 0.925 |
| Engine-5 Flat (FP32) | 1 | none | 186.234 | 190.912 | 186.586 | 5 | 1.00 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 | none | 0.431 | 0.602 | 0.431 | 2,323 | 1.00 | 0.944 | 0.937 |
| Engine-7 IVF F32 all probes | 1 | none | 15.425 | 41.976 | 16.842 | 59 | 1.00 | 0.970 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 | none | 4.646 | 11.449 | 5.017 | 199 | 1.00 | 0.704 | 0.797 |
| System-X VerifiedStore (mmap) | 1 | none | 71.469 | 78.242 | 71.896 | 14 | 1.00 | 0.989 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.693 | 1,443 | 1.00 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.796 | 1,257 | 0.98 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 8.125 | 123 | 0.99 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.346 | 299 | 0.99 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.292 | 304 | 1.00 | 0.948 | 0.730 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.560 | 1,786 | 1.00 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.317 | 3,150 | 0.99 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.461 | 2,171 | 1.02 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 1T | 0.357 | 2,799 | 1.02 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.207 | 4,838 | 1.00 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 1T | 0.369 | 2,714 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.931 | 1,074 | 1.00 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 1.517 | 659 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 36.176 | 28 | 1.00 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.490 | 286 | 1.00 | 0.053 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.564 | 281 | 1.02 | 0.941 | 0.570 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.563 | 1,775 | 1.00 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.318 | 3,145 | 1.01 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.018 | 982 | 1.01 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 1T | 1.305 | 766 | 0.98 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.719 | 1,391 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 1T | 1.408 | 710 | 1.01 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.005 | 995 | 0.96 | 1.000 | 1.000 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 2.383 | 420 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 67.733 | 15 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.522 | 284 | 1.00 | 0.102 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.557 | 281 | 0.99 | 0.918 | 0.430 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.566 | 1,766 | 1.03 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.321 | 3,118 | 0.99 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.678 | 596 | 1.00 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 1T | 3.152 | 317 | 0.99 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 1.549 | 646 | 1.00 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 1T | 2.244 | 446 | 1.01 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.095 | 913 | 0.97 | 1.000 | 1.000 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 5.144 | 194 | 1.04 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 139.325 | 7 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.564 | 281 | 1.00 | 0.256 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.887 | 257 | 1.00 | 0.907 | 0.430 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.578 | 1,730 | 1.01 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.326 | 3,066 | 0.99 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 3.525 | 284 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 1T | 4.660 | 215 | 1.00 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.837 | 1,194 | 0.99 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 1T | 3.235 | 309 | 1.01 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 1.168 | 856 | 1.00 | 0.999 | 0.980 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 12.373 | 81 | 0.99 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 170.861 | 6 | 1.00 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.638 | 275 | 1.01 | 0.509 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.529 | 221 | 0.99 | 0.882 | 0.340 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 1T | 0.592 | 1,690 | 1.02 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 1T | 0.334 | 2,998 | 0.99 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 8.880 | 113 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 1T | 8.437 | 119 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 1T | 0.578 | 1,730 | 1.01 | 0.997 | 0.960 | — | 30.0 |
| 50% | System-X filtered (ord) | 1T | 3.540 | 282 | 1.00 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.037 | 0.052 | 26,372 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.033 | 0.047 | 29,478 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.648 | 0.712 | 1,495 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.648 | 0.706 | 1,532 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 3.905 | 4.019 | 255 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.868 | 3.977 | 258 | 1.01 | 0.908 | 0.470 | 0.470 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.553 | 0.742 | 1,784 | 1.02 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.311 | 0.419 | 3,162 | 1.01 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.011 | 0.018 | 92,102 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.169 | 0.203 | 5,733 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.167 | 0.201 | 5,771 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 1T | 238.040 | 242.074 | 4 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-9 (indexed metadata, exact) | 1T | 107.098 | 109.164 | 9 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.054 | 0.073 | 18,172 | 1.01 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.093 | 0.118 | 10,529 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.186 | 0.215 | 5,232 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.737 | 0.788 | 1,353 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.828 | 0.883 | 1,208 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 4.602 | 4.867 | 216 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.969 | 4.139 | 251 | 0.99 | 0.967 | 0.820 | 0.810 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.555 | 0.742 | 1,782 | 1.02 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.313 | 0.425 | 3,155 | 0.99 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.110 | 0.136 | 8,870 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.708 | 0.764 | 1,411 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.752 | 0.792 | 1,329 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 1T | 245.648 | 257.869 | 4 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-9 (indexed metadata, exact) | 1T | 117.065 | 120.444 | 9 | 1.00 | 1.000 | 1.000 | 0.920 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.176 | 0.208 | 5,586 | 1.01 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.458 | 0.542 | 2,185 | 0.99 | 0.999 | 0.990 | 0.990 |
| 5% | Engine-1 Embedded exact (FP32) | 1T | 0.786 | 0.819 | 1,271 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 1.105 | 1.251 | 903 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 1.433 | 1.496 | 694 | 1.02 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 7.183 | 7.932 | 137 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.274 | 4.424 | 233 | 1.00 | 0.988 | 0.920 | 0.920 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.561 | 0.757 | 1,753 | 1.02 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.310 | 0.419 | 3,157 | 0.99 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.552 | 0.577 | 1,828 | 1.01 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 HNSW (efS=128, iterative) | srv | 5.025 | 9.202 | 191 | 1.01 | 0.990 | 0.920 | 0.920 |
| 5% | Engine-6 exact (FP32) | srv | 2.826 | 2.896 | 354 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 1T | 241.727 | 249.151 | 4 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-9 (indexed metadata, exact) | 1T | 120.071 | 122.739 | 8 | 1.00 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (1T) | 1T | 0.431 | 0.480 | 2,304 | 1.00 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.524 | 0.646 | 1,901 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 1.510 | 1.543 | 663 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 1.221 | 1.444 | 814 | 0.97 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv | 2.190 | 2.297 | 455 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 10.865 | 13.027 | 91 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 13.242 | 16.844 | 78 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.561 | 0.755 | 1,760 | 0.99 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.317 | 0.422 | 3,141 | 1.02 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.065 | 1.104 | 936 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 3.097 | 6.532 | 295 | 1.01 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-6 exact (FP32) | srv | 5.552 | 5.706 | 179 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 1T | 249.809 | 255.745 | 4 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-9 (indexed metadata, exact) | 1T | 121.618 | 124.182 | 8 | 1.00 | 1.000 | 1.000 | 1.000 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.590 | 0.649 | 1,689 | 1.01 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.694 | 0.906 | 1,420 | 1.00 | 0.998 | 0.980 | 0.960 |
| 25% | Engine-1 Embedded exact (FP32) | 1T | 3.707 | 3.755 | 269 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 1.427 | 1.743 | 693 | 0.99 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv | 8.962 | 9.163 | 111 | 1.03 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 25.498 | 28.367 | 39 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 13.716 | 15.494 | 73 | 1.00 | 0.994 | 0.950 | 0.930 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.582 | 0.778 | 1,705 | 0.99 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.328 | 0.438 | 3,016 | 1.00 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 1T | 2.642 | 2.686 | 378 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 HNSW (efS=128, iterative) | srv | 2.792 | 4.257 | 354 | 1.00 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-6 exact (FP32) | srv | 14.197 | 14.626 | 70 | 1.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 1T | 287.286 | 296.049 | 3 | 1.00 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-9 (indexed metadata, exact) | 1T | 128.609 | 130.918 | 8 | 1.00 | 1.000 | 1.000 | 0.920 |
| 25% | System-X VerifiedStore (1T) | 1T | 1.191 | 1.251 | 836 | 0.99 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.882 | 1.209 | 1,124 | 1.00 | 0.999 | 0.990 | 0.970 |
| 50% | Engine-1 Embedded exact (FP32) | 1T | 9.920 | 10.608 | 101 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.621 | 1.968 | 615 | 0.99 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 exact=True (FP32) | srv | 15.263 | 18.151 | 65 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 49.751 | 52.255 | 20 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 10.096 | 11.028 | 99 | 0.99 | 0.993 | 0.940 | 0.920 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.582 | 0.795 | 1,685 | 1.00 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.331 | 0.444 | 2,961 | 1.02 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 1T | 7.048 | 7.807 | 141 | 1.02 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 HNSW (efS=128, iterative) | srv | 2.765 | 4.054 | 356 | 0.99 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-6 exact (FP32) | srv | 48.404 | 50.845 | 21 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 1T | 347.861 | 355.333 | 3 | 1.00 | 0.998 | 0.980 | 0.960 |
| 50% | Engine-9 (indexed metadata, exact) | 1T | 140.957 | 143.627 | 7 | 1.00 | 1.000 | 1.000 | 1.000 |
| 50% | System-X VerifiedStore (1T) | 1T | 2.219 | 2.312 | 448 | 1.01 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.592 | 0.711 | 1,694 | 1.02 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 19.030 | 21.534 | 52 | 0.99 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 1.216 | 1.319 | 826 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 exact=True (FP32) | srv | 19.265 | 21.981 | 52 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 274.420 | 295.248 | 4 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.679 | 5.025 | 213 | 1.00 | 0.995 | 0.960 | 0.960 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 1T | 0.541 | 0.730 | 1,828 | 0.99 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 1T | 0.306 | 0.410 | 3,243 | 0.99 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 18.027 | 20.655 | 55 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 2.725 | 3.984 | 363 | 1.01 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 56.773 | 59.165 | 18 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 1T | 1.340 | 1.734 | 733 | 0.98 | 0.997 | 0.970 | 0.970 |
| 100% | Engine-9 (indexed metadata, exact) | 1T | 106.277 | 109.320 | 9 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 3.485 | 3.592 | 286 | 0.99 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 624.31 | 621.3–639.4 (n=3) | 1684.59 | 1014.9 | — | 90.5 | 117.3 | 988.1 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 28.02 | 26.4–28.2 (n=3) | 60.66 | 21.3 | — | 645.4 | 46.2 | 620.5 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 28.08 | 27.9–28.1 (n=3) | 62.07 | 21.3 | — | 645.4 | 46.2 | 620.5 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 384.66 | 382.2–395.0 (n=3) | 389.22 | 706.7 | — | 30.2 | 61.8 | 675.1 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 48.30 | 48.0–50.0 (n=3) | 12.40 | 174.8 | — | 309.2 | 176.6 | 307.4 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 77.50 | 73.9–83.8 (n=3) | 13.64 | 187.7 | — | 294.2 | 190.3 | 291.6 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 21.12 | 20.8–24.3 (n=3) | 66.42 | 6.8 | — | 623.4 | 15.3 | 614.8 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 362.39 | 359.6–370.5 (n=3) | 42.88 | 621.2 | — | 9.0 | 629.7 | 0.5 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 632.79 | 614.6–635.5 (n=3) | 210.24 | 427.4 | — | 90.4 | 117.2 | 400.6 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 28.06 | 27.6–28.3 (n=3) | 19.74 | 21.3 | — | 184.3 | 46.2 | 159.4 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 28.48 | 28.4–28.8 (n=3) | 20.77 | 21.3 | — | 184.3 | 46.2 | 159.4 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 384.22 | 382.6–398.3 (n=3) | 158.70 | 245.9 | — | 30.2 | 61.7 | 214.4 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 16.40 | 15.5–20.9 (n=3) | 3.03 | 45.2 | — | 78.9 | 47.0 | 77.2 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 31.92 | 29.8–35.2 (n=3) | 2.53 | 58.1 | — | 80.5 | 60.7 | 77.8 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 21.41 | 21.2–23.2 (n=3) | 19.95 | 6.8 | — | 162.6 | 15.3 | 154.0 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 113.48 | 113.2–114.8 (n=3) | 11.02 | 160.4 | — | 9.0 | 168.9 | 0.5 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 637.61 | 623.1–642.2 (n=3) | 688.84 | 1013.9 | — | 90.5 | 117.2 | 987.2 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 49.79 | 49.6–50.9 (n=3) | 5026.70 | 47.6 | — | 567.2 | 89.3 | 525.5 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 49.69 | 49.6–49.8 (n=3) | 62.42 | 47.6 | — | 567.2 | 89.2 | 525.5 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 213.59 | 210.7–214.2 (n=3) | 17.32 | 289.7 | — | 268.6 | 292.3 | 266.1 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 20.64 | 20.6–22.5 (n=3) | 50.54 | 6.8 | — | 521.0 | 15.3 | 512.5 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 309.31 | 306.7–313.6 (n=3) | 40.85 | 518.8 | — | 9.0 | 527.3 | 0.5 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 159.0 | 4.920 | 1.014 | 0.013 | 0.013 | 0.004 |
| System-X (every_op) | 140.6 | 11.384 | 1.014 | 1.149 | 1.114 | 1.050 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.26 | 4.90 | 713.9 |
| Engine-3 HNSW delete (full rebuild) | 4164.79 | 4164.79 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 4.19 | 5.25 | 234.8 |
| Engine-8 delete | 8.38 | 11.88 | 116.1 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 3.846 | 149.9 | 1.081 | 2.093 | 2.452 | 6.600 | 4.212 | 4.262 |
| every_op | 2.905 | 137.4 | 1.094 | 3.815 | 1.235 | 3.745 | 11.139 | 11.589 |
| group_commit | 2.687 | 143.1 | 1.090 | 3.553 | 1.246 | 2.872 | 11.593 | 11.956 |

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
| 6 | 32 | 2.6 | 1.2 | 0.113 | 0.140 | 8,621 |
| 31 | 32 | 2.6 | 6.2 | 0.113 | 0.140 | 8,655 |
| 32 | 32 | 2.6 | 6.4 | 0.110 | 0.139 | 8,902 |
| 33 | 64 | 4.4 | 6.6 | 0.190 | 0.229 | 5,139 |
| 384 | 384 | 22.4 | 76.8 | 0.908 | 0.942 | 1,099 |
| 385 | 416 | 24.2 | 77.0 | 0.978 | 1.028 | 1,018 |
| 1024 | 1024 | 58.4 | 204.8 | 2.354 | 2.423 | 425 |
| 1536 | 1536 | 87.2 | 307.2 | 3.529 | 3.635 | 282 |
| 3072 | 3072 | 173.6 | 614.4 | 11.878 | 14.345 | 84 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 2.784 | 2.947 | 359 |
| rust_search_mmr | 1.966 | 2.136 | 507 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 5.74 | 0.708 | 0.967 | 0.856 | 0.4021 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 5.74 | 4.139 | 4.489 | 0.983 | 0.4068 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 10.92 | 1.464 | 1.779 | 0.849 | 0.4001 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 10.92 | 4.951 | 5.409 | 0.972 | 0.4064 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.26 | 1.638 | 1.903 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 5.74 | 0.437 | 0.691 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 10.92 | 1.013 | 1.331 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.26 | 0.308 | 0.501 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 1T | 0.58 | 0.272 | 0.333 | 0.983 | 0.7204 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 1T | 0.58 | 0.474 | 0.529 | 0.983 | 0.7194 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.69 | 1.300 | 1.360 | 0.983 | 0.7214 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.69 | 1.314 | 1.450 | 0.980 | 0.7197 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.27 | 0.334 | 0.397 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 1T | 0.58 | 0.068 | 0.138 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.69 | 0.660 | 4.372 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.27 | 0.050 | 0.087 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.32 | 0.39 | 3,065 | 1.000 | — | 1.74 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.44 | 0.64 | 2,129 | 1.000 | — | 1.42 |
| 1% | 1 | Engine-10 InMemory (BF) | 37.53 | 40.38 | 27 | 1.000 | — | 3771.24 |
| 1% | 1 | Engine-2 (async) Flat | 8.17 | 9.06 | 121 | 1.000 | — | 5.11 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 4.38 | 5.44 | 225 | 0.900 | — | 3.33 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.44 | 0.65 | 2,157 | 1.000 | — | 1.50 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 2.04 | 4.60 | 3,693 | 1.000 | — | 1.58 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 2.85 | 6.72 | 2,588 | 1.000 | — | 1.67 |
| 1% | 8 | Engine-10 InMemory (BF) | 36.51 | 38.92 | 27 | 1.000 | — | 3658.67 |
| 1% | 8 | Engine-2 (async) Flat | 71.98 | 103.12 | 108 | 1.000 | — | 34.18 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 21.02 | 22.53 | 378 | 0.900 | — | 4.28 |
| 1% | 8 | System-X (async) (mmap, coal) | 1.63 | 3.93 | 4,213 | 1.000 | — | 6.26 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.74 | 0.91 | 1,348 | 1.000 | — | 1.64 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 2.90 | 4.80 | 323 | 1.000 | — | 3.48 |
| 10% | 1 | Engine-10 InMemory (BF) | 51.56 | 55.49 | 19 | 1.000 | — | 5194.07 |
| 10% | 1 | Engine-2 (async) Flat | 35.41 | 38.72 | 28 | 1.000 | — | 10.07 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 7.67 | 9.77 | 130 | 0.980 | — | 3.27 |
| 10% | 1 | System-X (async) (mmap, coal) | 1.04 | 2.30 | 830 | 0.990 | — | 2.04 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 5.38 | 9.51 | 1,471 | 1.000 | — | 3.48 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 24.21 | 31.20 | 330 | 1.000 | — | 3.03 |
| 10% | 8 | Engine-10 InMemory (BF) | 51.34 | 57.94 | 19 | 1.000 | — | 5170.35 |
| 10% | 8 | Engine-2 (async) Flat | 352.95 | 397.89 | 23 | 1.000 | — | 19.31 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 44.13 | 48.74 | 180 | 0.980 | — | 4.95 |
| 10% | 8 | System-X (async) (mmap, coal) | 4.83 | 14.87 | 1,355 | 0.990 | — | 5.42 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.83 | 1.23 | 1,171 | 0.980 | — | 1.58 |
| none | 1 | Engine-1 (async) exact (FP32) | 21.46 | 23.83 | 46 | 1.000 | — | 3.92 |
| none | 1 | Engine-10 InMemory (BF) | 124.51 | 131.61 | 8 | 1.000 | — | 12565.85 |
| none | 1 | Engine-2 (async) Flat | 468.33 | 498.52 | 2 | 1.000 | — | 112.53 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 4.85 | 40.25 | 142 | 0.890 | — | 7.85 |
| none | 1 | System-X (async) (mmap, coal) | 3.90 | 8.19 | 228 | 1.000 | — | 1.93 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 6.07 | 11.46 | 1,314 | 0.980 | — | 3.63 |
| none | 8 | Engine-1 (async) exact (FP32) | 170.50 | 192.79 | 47 | 1.000 | — | 3.18 |
| none | 8 | Engine-10 InMemory (BF) | 123.90 | 150.22 | 8 | 1.000 | — | 12504.89 |
| none | 8 | Engine-2 (async) Flat | 4467.07 | 5549.58 | 2 | 1.000 | — | 705.52 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 20.58 | 23.59 | 381 | 0.890 | — | 3.85 |
| none | 8 | System-X (async) (mmap, coal) | 15.02 | 21.28 | 501 | 1.000 | — | 2.11 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 4.01 | 5.78 | 4.01 | 242.2 | 21.9 | 1.000 |
| arxiv768_100k | 8 | 11.76 | 14.40 | 1.47 | 671.2 | 7.5 | 1.000 |
| arxiv768_1m | 1 | 78.19 | 84.26 | 78.19 | 12.7 | 11.3 | 1.000 |
| arxiv768_1m | 8 | 139.77 | 149.01 | 17.47 | 56.9 | 6.3 | 1.000 |

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 384.0 | 8.15 | 0.301 | 0.426 | 3,269 | 2.55 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 384.0 | 8.15 | 0.280 | 0.386 | 3,532 | 2.60 | 0.9460 | 0.320 | 0.540 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 384.0 | 8.15 | 8.773 | 9.314 | 114 | 2.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.14 | 10.774 | 11.218 | 92 | 4.02 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.47 | 0.907 | 1.220 | 1,084 | 3.38 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 87.6 | 0.94 | 0.979 | 1.210 | 1,009 | 3.35 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 384.0 | 16.86 | 0.680 | 0.857 | 1,460 | 1.10 | 0.9940 | 0.950 | 0.950 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 384.0 | 16.86 | 0.655 | 0.841 | 1,510 | 1.10 | 0.9470 | 0.420 | 0.560 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 384.0 | 16.86 | 17.772 | 19.296 | 56 | 1.04 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 307.2 | 1.67 | 22.213 | 23.111 | 45 | 0.89 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 103.95 | 0.493 | 0.828 | 1,994 | 3.46 | 0.9935 | 0.950 | 0.945 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 103.95 | 0.478 | 0.931 | 2,058 | 3.45 | 0.9330 | 0.310 | 0.430 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 1.38 | 112.769 | 114.951 | 9 | 3.99 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.88 | 17.887 | 18.504 | 56 | 3.90 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 131.34 | 1.321 | 1.651 | 755 | 1.75 | 0.9955 | 0.955 | 0.955 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 131.34 | 1.288 | 1.592 | 781 | 1.74 | 0.9295 | 0.250 | 0.400 | No (ANN+INT8) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 768.0 | 15.46 | 0.464 | 0.572 | 2,180 | 2.58 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 768.0 | 15.46 | 0.447 | 0.568 | 2,268 | 2.56 | 0.9780 | 0.740 | 0.780 | No (ANN+INT8) |
| Engine-1 Embedded exact (FP32) | 4T | 768.0 | 15.46 | 17.394 | 18.679 | 57 | 2.05 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.26 | 22.081 | 24.198 | 45 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 1.00 | 2.597 | 2.989 | 382 | 3.72 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.0 | 1.93 | 2.661 | 3.218 | 373 | 3.69 | 1.0000 | 1.000 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 768.0 | 29.53 | 0.863 | 1.077 | 1,158 | 1.06 | 0.9930 | 0.940 | 0.940 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 768.0 | 29.53 | 0.844 | 1.063 | 1,184 | 1.10 | 0.9820 | 0.710 | 0.830 | No (ANN+INT8) |
| Engine-1 exact=True (FP32, gRPC) | srv | 768.0 | 29.53 | 37.057 | 38.931 | 27 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |

**dbpedia_500k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 83.02 | 0.699 | 1.236 | 1,440 | 3.45 | 0.9955 | 0.960 | 0.955 | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 3840.0 | 83.02 | 0.678 | 1.344 | 1,429 | 3.34 | 0.9790 | 0.735 | 0.795 | No (ANN+INT8) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 1.35 | 111.546 | 114.889 | 9 | 3.96 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 4.98 | 18.037 | 18.735 | 55 | 3.92 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 189.42 | 1.920 | 2.313 | 533 | 1.87 | 0.9960 | 0.965 | 0.960 | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 3840.0 | 189.42 | 1.809 | 2.205 | 572 | 1.84 | 0.9835 | 0.750 | 0.850 | No (ANN+INT8) |

**scifact_384d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded exact (FP32) | 4T | 10.0 | 0.08 | 0.367 | 0.394 | 2,709 | 1.09 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-3 IndexFlatIP (FP32) | 4T | 8.0 | 0.00 | 0.277 | 0.301 | 3,547 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 2.3 | 0.02 | 0.093 | 0.121 | 10,662 | 0.99 | 0.9990 | 0.983 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 2.3 | 0.04 | 0.099 | 0.129 | 9,948 | 1.00 | 0.9990 | 0.983 | 1.000 | Formal exact |
| Engine-1 exact=True (FP32, gRPC) | srv | 10.0 | 0.35 | 0.634 | 0.776 | 1,564 | 1.34 | 1.0000 | 1.000 | 0.990 | Exact FP32 |
| Engine-6 exact (seq scan) | srv | 8.0 | 0.05 | 1.000 | 1.037 | 1,000 | 1.01 | 1.0000 | 1.000 | 0.990 | Exact FP32 |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 640.0 | 37.93 | 0.224 | 0.292 | 4,432 | 2.67 | 0.9968 | 0.978 | — | No (heuristic) |
| Engine-1 Embedded HNSW+INT8 (rescore=False) | 4T | 640.0 | 37.93 | 0.218 | 0.286 | 4,577 | 2.69 | 0.9708 | 0.720 | — | No (ANN+INT8) |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.22 | 20.566 | 22.443 | 48 | 4.00 | 1.0000 | 1.000 | — | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 156.0 | 2.35 | 3.030 | 3.276 | 329 | 3.84 | 0.9998 | 0.998 | — | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 640.0 | 76.57 | 0.563 | 0.761 | 1,754 | 1.12 | 0.9918 | 0.940 | — | No (heuristic) |
| Engine-1 HNSW+INT8 (rescore=False) | srv | 640.0 | 76.57 | 0.546 | 0.714 | 1,806 | 1.15 | 0.9666 | 0.696 | — | No (ANN+INT8) |

Engine-1 HNSW graphs in this section are built without payload indexes; Batch Throughput and the Filter Selectivity Cliff build it with them. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Early-Termination Head-to-Head

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 526.0 | 0.50 | 0.553 | 1.250 | 1,663 | — | 0.9750 | 0.830 | 0.830 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 526.0 | 0.50 | 1.681 | 5.337 | 507 | — | 0.9960 | 0.960 | 0.960 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 71.4 | 1.41 | 0.201 | 0.233 | 4,955 | — | 0.9540 | 0.630 | 0.690 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 71.4 | 1.41 | 0.515 | 0.604 | 1,922 | — | 0.9730 | 0.720 | 0.800 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 134.2 | 0.52 | 0.233 | 0.396 | 4,115 | — | 0.9570 | 0.550 | 0.650 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 134.2 | 0.52 | 0.675 | 1.528 | 1,337 | — | 0.9780 | 0.670 | 0.780 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 154.0 | 0.52 | 0.232 | 0.411 | 4,063 | — | 0.9140 | 0.410 | 0.490 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 154.0 | 0.52 | 0.257 | 0.465 | 3,705 | — | 0.9580 | 0.550 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.47 | 3.129 | 5.825 | 311 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.47 | 1.017 | 1.547 | 934 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4249.0 | 7.59 | 1.446 | 2.704 | 671 | — | 0.9470 | 0.710 | 0.700 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 4249.0 | 7.59 | 21.364 | 50.419 | 43 | — | 0.9925 | 0.935 | 0.925 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 556.9 | 17.15 | 0.698 | 0.823 | 1,419 | — | 0.9235 | 0.460 | 0.535 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/4000, exh) | 1T | 556.9 | 17.15 | 4.783 | 7.175 | 202 | — | 0.9580 | 0.605 | 0.700 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1082.5 | 7.89 | 0.823 | 1.252 | 1,204 | — | 0.9310 | 0.495 | 0.570 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 1082.5 | 7.89 | 5.911 | 14.850 | 154 | — | 0.9725 | 0.660 | 0.745 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1132.3 | 7.84 | 0.470 | 0.843 | 2,066 | — | 0.9030 | 0.415 | 0.480 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1132.3 | 7.84 | 0.584 | 1.072 | 1,630 | — | 0.9310 | 0.495 | 0.570 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 5.54 | 78.780 | 83.599 | 13 | — | 0.9995 | 0.990 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.54 | 21.197 | 23.262 | 47 | — | 0.9995 | 0.990 | 1.000 | Formal exact |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 1073.8 | 0.97 | 0.894 | 1.985 | 1,074 | — | 0.9690 | 0.770 | 0.770 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/633, exh) | 1T | 1073.8 | 0.97 | 2.868 | 8.764 | 308 | — | 0.9970 | 0.970 | 0.970 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 147.9 | 3.83 | 0.538 | 0.627 | 1,832 | — | 0.9500 | 0.570 | 0.610 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/633, exh) | 1T | 147.9 | 3.83 | 0.863 | 1.184 | 1,112 | — | 0.9770 | 0.720 | 0.770 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 272.7 | 0.97 | 0.364 | 0.647 | 2,639 | — | 0.9620 | 0.670 | 0.700 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/633, exh) | 1T | 272.7 | 0.97 | 1.056 | 2.413 | 884 | — | 0.9880 | 0.830 | 0.880 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 312.2 | 0.99 | 0.387 | 0.650 | 2,514 | — | 0.9230 | 0.510 | 0.540 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 312.2 | 0.99 | 0.431 | 0.772 | 2,206 | — | 0.9590 | 0.670 | 0.700 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 0.99 | 10.852 | 14.171 | 90 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.99 | 2.777 | 4.044 | 350 | — | 1.0000 | 1.000 | 1.000 | Formal exact |

**dbpedia_500k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 4989.3 | 6.06 | 1.733 | 3.402 | 546 | — | 0.9390 | 0.650 | 0.650 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/2829, exh) | 1T | 4989.3 | 6.06 | 20.991 | 41.074 | 46 | — | 0.9980 | 0.980 | 0.975 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 660.0 | 16.63 | 1.150 | 1.374 | 859 | — | 0.9180 | 0.460 | 0.505 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/2829, exh) | 1T | 660.0 | 16.63 | 3.167 | 5.737 | 295 | — | 0.9785 | 0.720 | 0.800 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 1266.4 | 6.30 | 1.025 | 1.621 | 946 | — | 0.9350 | 0.565 | 0.615 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/2829, exh) | 1T | 1266.4 | 6.30 | 5.068 | 10.584 | 184 | — | 0.9910 | 0.860 | 0.905 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 1350.2 | 6.21 | 0.563 | 0.996 | 1,722 | — | 0.8875 | 0.425 | 0.465 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 1350.2 | 6.21 | 0.720 | 1.298 | 1,324 | — | 0.9330 | 0.570 | 0.620 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 872.0 | 6.37 | 80.082 | 90.213 | 12 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedIndex (ord, mmap) | 4T | 872.0 | 6.37 | 21.538 | 25.262 | 46 | — | 0.9995 | 0.995 | 1.000 | Formal exact |

**scifact_384d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 57.1 | 0.03 | 0.137 | 0.200 | 7,242 | — | 0.9910 | 0.930 | 0.920 | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/144, exh) | 1T | 57.1 | 0.03 | 0.255 | 0.393 | 3,932 | — | 0.9983 | 0.983 | 0.973 | Prob (Prob) |
| Engine-7 IVF-SAQ4 (nprobe=64) | 1T | 8.1 | 0.39 | 0.033 | 0.049 | 29,532 | — | 0.9447 | 0.377 | 0.533 | No (SAQ4) |
| Engine-7 IVF-SAQ4 (nprobe=ALL/144, exh) | 1T | 8.1 | 0.39 | 0.044 | 0.069 | 21,858 | — | 0.9490 | 0.393 | 0.553 | No (SAQ4) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 14.6 | 0.02 | 0.049 | 0.080 | 20,301 | — | 0.9760 | 0.713 | 0.780 | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/144, exh) | 1T | 14.6 | 0.02 | 0.077 | 0.148 | 12,443 | — | 0.9830 | 0.757 | 0.830 | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 19.4 | 0.02 | 0.037 | 0.067 | 26,657 | — | 0.9367 | 0.557 | 0.603 | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 19.4 | 0.02 | 0.054 | 0.083 | 18,593 | — | 0.9517 | 0.607 | 0.660 | No (IVF2-SQ8) |
| System-X VerifiedIndex (ord, mmap) | 1T | 2.3 | 0.02 | 0.097 | 0.128 | 10,149 | — | 0.9990 | 0.983 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-7 IVF-F32 (nprobe=64) | 1T | 694.3 | 1.93 | 0.498 | 0.743 | 2,011 | — | 0.9578 | 0.718 | — | No (IVF+Prob) |
| Engine-7 IVF-F32 (nprobe=ALL/4000, exh) | 1T | 694.3 | 1.93 | 6.469 | 11.589 | 144 | — | 0.9984 | 0.988 | — | Prob (Prob) |
| Engine-7 IVF-SQ8 U8 (nprobe=64) | 1T | 185.9 | 1.93 | 0.207 | 0.264 | 4,834 | — | 0.9358 | 0.518 | — | No (IVF-SQ8) |
| Engine-7 IVF-SQ8 U8 (nprobe=ALL/4000, exh) | 1T | 185.9 | 1.93 | 2.332 | 3.511 | 414 | — | 0.9688 | 0.696 | — | No (SQ8+Prob) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=32) | 1T | 194.3 | 2.02 | 0.143 | 0.211 | 6,918 | — | 0.8790 | 0.354 | — | No (IVF2-SQ8) |
| Engine-7 IVFTree-SQ8 U8 (nprobe=64) | 1T | 194.3 | 2.02 | 0.188 | 0.258 | 5,335 | — | 0.9358 | 0.518 | — | No (IVF2-SQ8) |
| System-X VerifiedStore (ord, mmap) | 1T | 156.0 | 2.49 | 16.211 | 18.011 | 61 | — | 0.9992 | 0.998 | — | Formal exact |

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System-X VerifiedStore (ord, mmap) | 4T | 156.0 | 2.49 | 3.550 | 4.396 | 277 | — | 0.9992 | 0.998 | — | Formal exact |

#### Batch Throughput

**arxiv768_100k — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.066 | 0.132 | 0.072 | 13,862 | 2.53 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.129 | 0.178 | 0.128 | 7,828 | 2.10 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.481 | 0.699 | 0.502 | 1,992 | 1.16 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.565 | 0.768 | 0.577 | 1,732 | 1.14 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.357 | 0.394 | 0.363 | 2,752 | 1.00 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 1 | none | 0.525 | 0.561 | 0.525 | 1,906 | 1.02 | 0.990 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.303 | 0.386 | 0.039 | 25,907 | 1.88 | 1.000 | 0.990 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 6.521 | 6.813 | 0.026 | 39,157 | 1.76 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.367 | 0.444 | 0.047 | 21,332 | 1.78 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 256 | native | 9.260 | 9.581 | 0.036 | 27,601 | 1.72 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 2.635 | 3.212 | 0.351 | 2,849 | 1.05 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 67.980 | 107.860 | 0.301 | 3,317 | 1.12 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 2.857 | 3.255 | 0.359 | 2,788 | 1.03 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 68.765 | 108.066 | 0.288 | 3,477 | 1.17 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.804 | 0.838 | 0.101 | 9,933 | 4.00 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 256 | native | 25.187 | 25.361 | 0.098 | 10,154 | 4.01 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 8 | native | 1.111 | 1.366 | 0.141 | 7,086 | 4.01 | 0.080 | 0.080 |
| Engine-3 HNSW efS128 | 256 | native | 31.575 | 33.850 | 0.125 | 8,014 | 3.99 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 2.840 | 3.212 | 0.357 | 2,805 | 3.18 | 1.000 | 0.990 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 84.878 | 86.280 | 0.331 | 3,026 | 3.56 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.009 | 1.221 | 0.127 | 7,900 | 2.50 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 26.704 | 57.369 | 0.112 | 8,930 | 2.64 | 1.000 | 0.990 |
| System-X VerifiedStore (mmap) | 8 | native | 0.575 | 0.655 | 0.077 | 12,924 | 1.76 | 0.990 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 10.098 | 10.719 | 0.039 | 25,363 | 2.52 | 0.990 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.094 | 0.146 | 0.143 | 7,017 | 2.35 | 1.000 | 0.990 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.139 | 0.178 | 0.184 | 5,445 | 2.22 | 1.000 | 0.990 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.447 | 3.743 | 0.435 | 2,300 | 2.17 | 1.000 | 0.990 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 1.525 | 3.390 | 0.432 | 2,315 | 2.28 | 1.000 | 0.990 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.391 | 0.489 | 0.107 | 9,324 | 3.74 | 1.000 | 0.990 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.505 | 0.721 | 0.141 | 7,091 | 3.72 | 0.080 | 0.080 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 1.260 | 1.813 | 0.319 | 3,133 | 3.56 | 1.000 | 0.990 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.390 | 0.874 | 0.107 | 9,358 | 2.72 | 1.000 | 0.990 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.310 | 21.562 | 0.319 | 3,139 | 1.01 | 0.990 | 0.980 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.251 | 21.045 | 0.257 | 3,888 | 1.01 | 0.730 | 0.860 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.447 | 0.611 | 0.137 | 7,326 | 3.33 | 0.990 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.104 | 0.133 | 0.104 | 9,610 | 1.86 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.159 | 0.211 | 0.161 | 6,221 | 1.47 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.446 | 0.684 | 0.468 | 2,137 | 1.18 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 0.535 | 0.770 | 0.560 | 1,785 | 1.14 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 0.305 | 0.330 | 0.308 | 3,248 | 1.00 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.065 | 0.086 | 0.066 | 15,202 | 1.01 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.285 | 0.360 | 0.041 | 24,672 | 1.36 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 7.355 | 7.566 | 0.029 | 34,695 | 1.14 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 0.550 | 0.631 | 0.069 | 14,446 | 1.14 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 15.428 | 15.665 | 0.060 | 16,594 | 1.05 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 2.540 | 2.910 | 0.319 | 3,137 | 1.04 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 66.446 | 108.931 | 0.295 | 3,388 | 1.08 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 2.811 | 3.251 | 0.352 | 2,840 | 1.03 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 69.782 | 104.315 | 0.287 | 3,489 | 1.15 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 0.623 | 0.655 | 0.078 | 12,821 | 4.00 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 19.541 | 19.954 | 0.077 | 13,056 | 4.01 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.123 | 1.377 | 0.142 | 7,057 | 4.01 | 0.110 | 0.110 |
| Engine-3 HNSW efS128 | 256 | native | 31.490 | 33.603 | 0.124 | 8,074 | 4.02 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 2.963 | 3.198 | 0.369 | 2,708 | 3.09 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 89.686 | 90.342 | 0.350 | 2,859 | 3.48 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.885 | 1.073 | 0.110 | 9,055 | 2.45 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 22.720 | 24.483 | 0.089 | 11,230 | 2.71 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 8 | native | 0.328 | 0.433 | 0.042 | 23,627 | 2.31 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 9.187 | 26.119 | 0.039 | 25,887 | 2.21 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.110 | 0.136 | 0.155 | 6,454 | 2.00 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.172 | 0.209 | 0.227 | 4,401 | 1.62 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.336 | 3.778 | 0.429 | 2,331 | 2.09 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 1.465 | 3.696 | 0.443 | 2,260 | 2.18 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 0.319 | 0.402 | 0.086 | 11,633 | 3.82 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.499 | 0.721 | 0.138 | 7,225 | 3.76 | 0.110 | 0.110 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 1.385 | 1.793 | 0.345 | 2,899 | 3.49 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.320 | 0.722 | 0.088 | 11,369 | 2.69 | 1.000 | 1.000 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 0.299 | 21.291 | 0.308 | 3,250 | 1.01 | 1.000 | 1.000 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.241 | 20.864 | 0.248 | 4,039 | 1.02 | 0.860 | 0.920 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.107 | 0.258 | 0.029 | 34,106 | 3.06 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_100k — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.564 | 0.756 | 0.569 | 1,756 | 2.59 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 | none | 9.487 | 10.033 | 9.488 | 105 | 2.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.030 | 1.287 | 1.035 | 966 | 1.07 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 18.548 | 20.252 | 18.712 | 53 | 1.01 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 | none | 10.585 | 12.473 | 10.654 | 94 | 3.99 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 1 | none | 0.938 | 1.216 | 0.958 | 1,043 | 3.37 | 1.000 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 4.373 | 5.024 | 0.551 | 1,814 | 2.44 | 1.000 | 1.000 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 128.020 | 133.271 | 0.499 | 2,003 | 2.68 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 8 | native | 28.472 | 28.981 | 3.559 | 281 | 2.00 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 256 | native | 687.853 | 688.746 | 2.684 | 373 | 2.00 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 7.170 | 7.958 | 0.891 | 1,123 | 1.02 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 106.761 | 143.270 | 0.436 | 2,295 | 1.96 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 57.216 | 58.589 | 7.145 | 140 | 1.00 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 447.422 | 447.562 | 1.746 | 573 | 3.54 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 8 | native | 15.979 | 17.403 | 2.002 | 500 | 3.99 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 256 | native | 228.721 | 229.756 | 0.894 | 1,119 | 4.00 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 8 | native | 1.098 | 1.358 | 0.139 | 7,188 | 4.00 | 0.980 | 0.980 |
| Engine-3 HNSW efS128 | 256 | native | 30.824 | 33.014 | 0.121 | 8,246 | 4.02 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 8 | native | 2.720 | 3.888 | 0.352 | 2,842 | 3.38 | 0.970 | 0.970 |
| Engine-4 HNSW f32 efS128 | 256 | native | 76.606 | 78.408 | 0.300 | 3,331 | 3.83 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 36.497 | 38.901 | 4.557 | 219 | 3.90 | 1.000 | 1.000 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 1149.920 | 1158.332 | 4.495 | 222 | 3.92 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 0.780 | 1.196 | 0.101 | 9,906 | 2.71 | 0.950 | 0.950 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 19.149 | 50.853 | 0.082 | 12,258 | 3.22 | 0.950 | 0.950 |
| System-X VerifiedStore (mmap) | 8 | native | 2.766 | 3.359 | 0.348 | 2,873 | 3.44 | 1.000 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 79.449 | 80.736 | 0.310 | 3,222 | 3.53 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.591 | 28.071 | 0.616 | 1,622 | 2.56 | 1.000 | 1.000 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 19.292 | 182.973 | 9.561 | 105 | 2.01 | 1.000 | 1.000 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.868 | 3.654 | 0.513 | 1,950 | 2.58 | 1.000 | 1.000 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 21.239 | 26.221 | 5.409 | 185 | 3.72 | 1.000 | 1.000 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 33.870 | 45.976 | 8.571 | 117 | 3.98 | 1.000 | 1.000 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.488 | 0.711 | 0.133 | 7,521 | 3.75 | 0.980 | 0.980 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 5.144 | 6.319 | 1.289 | 776 | 1.04 | 0.970 | 0.970 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 18.004 | 21.817 | 4.518 | 221 | 3.91 | 1.000 | 1.000 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.250 | 0.427 | 0.070 | 14,199 | 3.57 | 0.950 | 0.950 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 1.680 | 45.642 | 1.716 | 583 | 1.01 | 0.960 | 0.960 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 0.620 | 29.006 | 0.641 | 1,559 | 1.01 | 0.670 | 0.780 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 2.949 | 9.864 | 0.823 | 1,215 | 3.75 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.269 | 0.455 | 0.287 | 3,490 | 3.02 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.472 | 0.497 | 0.469 | 2,131 | 3.38 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.949 | 1.213 | 0.960 | 1,042 | 1.58 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.149 | 1.585 | 1.166 | 857 | 1.94 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.575 | 3.673 | 3.578 | 279 | 1.00 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 1 | none | 1.152 | 1.741 | 1.201 | 832 | 2.93 | 0.987 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 0.820 | 1.422 | 0.105 | 9,511 | 3.13 | 1.000 | 0.995 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 19.197 | 21.527 | 0.076 | 13,149 | 3.17 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 8 | native | 1.498 | 2.741 | 0.198 | 5,060 | 3.33 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 256 | native | 38.320 | 39.444 | 0.150 | 6,671 | 3.53 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 4.331 | 4.875 | 0.542 | 1,844 | 1.36 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 93.580 | 143.031 | 0.390 | 2,562 | 1.78 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 4.228 | 5.746 | 0.534 | 1,872 | 1.80 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 104.639 | 153.952 | 0.433 | 2,310 | 1.99 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 8 | native | 7.995 | 8.784 | 1.004 | 996 | 4.00 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 256 | native | 255.173 | 256.597 | 0.997 | 1,003 | 3.82 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 8 | native | 1.910 | 2.299 | 0.241 | 4,142 | 4.04 | 0.046 | 0.046 |
| Engine-3 HNSW efS128 | 256 | native | 54.516 | 56.215 | 0.212 | 4,708 | 4.01 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 30.977 | 31.389 | 3.859 | 259 | 3.61 | 1.000 | 0.995 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 987.925 | 989.142 | 3.857 | 259 | 3.67 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 4.102 | 5.018 | 0.493 | 2,030 | 2.83 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 119.587 | 121.001 | 0.467 | 2,139 | 2.92 | 1.000 | 0.995 |
| System-X VerifiedStore (mmap) | 8 | native | 1.834 | 2.616 | 0.236 | 4,242 | 2.93 | 0.987 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 20.273 | 21.504 | 0.080 | 12,556 | 2.75 | 0.987 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.273 | 0.428 | 0.332 | 3,017 | 3.10 | 1.000 | 0.995 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 0.466 | 0.783 | 0.523 | 1,914 | 3.35 | 1.000 | 0.995 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.014 | 4.199 | 0.559 | 1,788 | 2.91 | 1.000 | 0.995 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.687 | 5.415 | 0.725 | 1,380 | 3.23 | 1.000 | 0.995 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 3.740 | 4.620 | 0.989 | 1,011 | 3.84 | 1.000 | 0.995 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.854 | 1.234 | 0.222 | 4,501 | 3.93 | 0.046 | 0.046 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 15.271 | 17.004 | 3.827 | 261 | 3.66 | 1.000 | 0.995 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.639 | 3.718 | 0.476 | 2,102 | 2.93 | 1.000 | 0.995 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 2.181 | 47.596 | 2.101 | 476 | 1.01 | 0.967 | 0.963 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 1.841 | 42.058 | 1.796 | 557 | 1.01 | 0.729 | 0.820 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.988 | 7.232 | 1.020 | 981 | 3.56 | 0.987 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `1% clustered`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.390 | 0.491 | 0.390 | 2,564 | 1.16 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 | none | 1.200 | 1.223 | 1.202 | 832 | 1.05 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.932 | 1.153 | 0.942 | 1,061 | 1.24 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.407 | 1.549 | 1.411 | 709 | 1.29 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 | none | 2.960 | 3.067 | 2.957 | 338 | 1.00 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 1 | none | 0.247 | 0.328 | 0.248 | 4,025 | 2.15 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 2.880 | 3.214 | 0.362 | 2,761 | 1.03 | 0.999 | 0.996 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 90.265 | 91.196 | 0.353 | 2,835 | 1.04 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 8 | native | 4.917 | 5.035 | 0.616 | 1,623 | 1.02 | 1.000 | 0.997 |
| Engine-1 Embedded exact (FP32) | 256 | native | 135.861 | 136.352 | 0.531 | 1,885 | 1.00 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 4.504 | 4.968 | 0.567 | 1,765 | 1.14 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 87.848 | 140.559 | 0.370 | 2,700 | 1.58 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 5.782 | 6.252 | 0.724 | 1,381 | 1.23 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 100.635 | 145.346 | 0.417 | 2,400 | 1.92 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 8 | native | 5.997 | 6.350 | 0.750 | 1,334 | 4.02 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 256 | native | 191.542 | 192.179 | 0.748 | 1,336 | 3.79 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 8 | native | 1.920 | 2.306 | 0.241 | 4,151 | 4.01 | 0.039 | 0.039 |
| Engine-3 HNSW efS128 | 256 | native | 55.186 | 57.260 | 0.215 | 4,646 | 4.01 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 30.376 | 31.321 | 3.793 | 264 | 3.49 | 1.000 | 0.997 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 938.267 | 945.576 | 3.667 | 273 | 3.64 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 2.716 | 3.471 | 0.329 | 3,042 | 2.75 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 78.043 | 123.936 | 0.329 | 3,036 | 2.78 | 1.000 | 0.997 |
| System-X VerifiedStore (mmap) | 8 | native | 0.746 | 0.976 | 0.096 | 10,403 | 2.49 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 18.072 | 57.577 | 0.079 | 12,723 | 2.66 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 0.410 | 0.539 | 0.454 | 2,203 | 1.27 | 0.999 | 0.996 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 1.208 | 1.265 | 1.252 | 799 | 1.08 | 1.000 | 0.997 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.773 | 3.873 | 0.495 | 2,022 | 2.57 | 1.000 | 0.997 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.253 | 4.445 | 0.630 | 1,588 | 2.84 | 1.000 | 0.997 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 2.781 | 3.147 | 0.765 | 1,307 | 3.72 | 1.000 | 0.997 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.854 | 1.242 | 0.225 | 4,446 | 3.87 | 0.039 | 0.039 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 14.551 | 16.276 | 3.637 | 275 | 3.63 | 1.000 | 0.997 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.035 | 2.487 | 0.312 | 3,207 | 2.86 | 1.000 | 0.997 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 2.066 | 44.187 | 1.998 | 501 | 1.01 | 0.966 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 1.699 | 45.719 | 1.677 | 596 | 1.01 | 0.722 | 0.815 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 0.542 | 1.087 | 0.144 | 6,965 | 3.32 | 0.992 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 1.127 | 2.057 | 1.132 | 883 | 3.64 | 0.991 | 0.984 |
| Engine-1 Embedded exact (FP32) | 1 | none | 54.836 | 55.445 | 54.668 | 18 | 3.83 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.682 | 2.684 | 1.705 | 587 | 2.22 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 66.017 | 69.484 | 65.646 | 15 | 2.85 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 | none | 120.147 | 124.793 | 119.561 | 8 | 3.99 | 0.999 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 17.918 | 18.767 | 17.965 | 56 | 3.89 | 0.989 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 8 | native | 8.480 | 10.771 | 1.072 | 933 | 3.70 | 0.991 | 0.984 |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 268.621 | 269.769 | 1.046 | 956 | 3.79 | 0.991 | 0.984 |
| Engine-1 Embedded exact (FP32) | 8 | native | 145.938 | 187.578 | 18.385 | 54 | 3.87 | 1.000 | 0.993 |
| Engine-1 Embedded exact (FP32) | 256 | native | 3413.647 | 3418.352 | 13.328 | 75 | 3.98 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 8 | native | 10.971 | 13.068 | 1.376 | 727 | 2.46 | 0.991 | 0.984 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 267.143 | 275.942 | 1.047 | 955 | 3.07 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 8 | native | 185.040 | 190.213 | 23.157 | 43 | 2.90 | 1.000 | 0.993 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 3832.082 | 3835.866 | 14.960 | 67 | 3.89 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 8 | native | 166.547 | 176.667 | 20.875 | 48 | 4.00 | 0.999 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 2284.310 | 2291.617 | 8.928 | 112 | 3.99 | 0.999 | 0.992 |
| Engine-3 HNSW efS128 | 8 | native | 1.952 | 3.175 | 0.250 | 3,996 | 3.96 | 0.926 | 0.920 |
| Engine-3 HNSW efS128 | 256 | native | 54.922 | 56.873 | 0.214 | 4,664 | 3.99 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 8 | native | 4.279 | 7.232 | 0.555 | 1,802 | 3.17 | 0.933 | 0.925 |
| Engine-4 HNSW f32 efS128 | 256 | native | 116.222 | 122.149 | 0.456 | 2,191 | 3.77 | 0.933 | 0.925 |
| Engine-5 Flat (FP32) | 8 | thread_pool | 355.802 | 362.508 | 44.496 | 22 | 3.98 | 0.999 | 0.992 |
| Engine-5 Flat (FP32) | 256 | thread_pool | 11340.985 | 11363.608 | 44.254 | 23 | 3.98 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 8 | thread_pool | 1.156 | 1.475 | 0.146 | 6,864 | 3.13 | 0.944 | 0.937 |
| Engine-5 HNSW+INT8 ef128 3x | 256 | thread_pool | 30.380 | 73.817 | 0.132 | 7,590 | 3.43 | 0.944 | 0.937 |
| System-X VerifiedStore (mmap) | 8 | native | 32.968 | 34.482 | 4.126 | 242 | 3.90 | 0.989 | 1.000 |
| System-X VerifiedStore (mmap) | 256 | native | 626.736 | 636.653 | 2.456 | 407 | 3.90 | 0.989 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 x4 callers | none | 1.153 | 35.960 | 1.174 | 852 | 3.64 | 0.991 | 0.984 |
| Engine-1 Embedded exact (FP32) | 1 x4 callers | none | 161.234 | 699.943 | 53.892 | 19 | 3.89 | 1.000 | 0.993 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 4.172 | 8.122 | 1.105 | 905 | 3.47 | 0.991 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 195.879 | 266.876 | 49.192 | 20 | 3.99 | 1.000 | 0.993 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 441.986 | 492.145 | 107.211 | 9 | 3.99 | 0.999 | 0.992 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.845 | 1.253 | 0.220 | 4,541 | 3.88 | 0.926 | 0.920 |
| Engine-4 HNSW f32 efS128 | 1 x4 callers | none | 6.729 | 8.589 | 1.685 | 594 | 1.03 | 0.933 | 0.925 |
| Engine-5 Flat (FP32) | 1 x4 callers | none | 177.245 | 185.852 | 44.389 | 23 | 3.98 | 0.999 | 0.992 |
| Engine-5 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.429 | 0.625 | 0.112 | 8,922 | 3.86 | 0.944 | 0.937 |
| Engine-7 IVF F32 all probes | 1 x4 callers | none | 56.334 | 245.906 | 17.322 | 58 | 1.01 | 0.970 | 0.964 |
| Engine-7 IVF SQ8 all probes | 1 x4 callers | none | 14.115 | 89.508 | 4.897 | 204 | 1.01 | 0.704 | 0.797 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 53.241 | 318.345 | 17.783 | 56 | 3.95 | 0.989 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-7: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Filtered Search (Selectivity Sweep)

Corpus: arXiv 100k x 768d. Filter: `bucket < S` at S%, with `bucket` drawn uniformly from 0..99 per row, so the allowed rows are scattered at random. Not comparable with the Filter Selectivity Cliff at equal selectivity: its allowed rows are clustered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.528 | 1,895 | 1.17 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv | 0.615 | 1,627 | 1.11 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto | 8.562 | 117 | 2.69 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.554 | 281 | 1.62 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.409 | 293 | 1.68 | 0.948 | 0.730 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.439 | 2,276 | 1.01 | 1.000 | 1.000 | — | 987.0 |
| 1% | System-X filtered (ord) | 4T | 0.344 | 2,906 | 1.00 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.797 | 1,255 | 1.10 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv | 1.238 | 808 | 1.03 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto | 34.848 | 29 | 2.93 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.636 | 275 | 1.63 | 0.053 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.517 | 284 | 1.74 | 0.941 | 0.570 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.874 | 1,144 | 1.01 | 1.000 | 1.000 | — | 5110.0 |
| 5% | System-X filtered (ord) | 4T | 1.322 | 756 | 1.01 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.838 | 1,194 | 1.11 | 1.000 | 1.000 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv | 1.988 | 503 | 1.03 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto | 62.975 | 16 | 2.98 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.701 | 270 | 1.61 | 0.102 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.424 | 292 | 1.70 | 0.918 | 0.430 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.535 | 651 | 1.01 | 1.000 | 1.000 | — | 10127.0 |
| 10% | System-X filtered (ord) | 4T | 0.667 | 1,499 | 3.29 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.912 | 1,097 | 1.10 | 1.000 | 1.000 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv | 4.420 | 226 | 1.03 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto | 110.870 | 9 | 3.14 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.807 | 263 | 1.61 | 0.256 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 3.641 | 275 | 1.75 | 0.907 | 0.430 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 3.186 | 314 | 1.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | System-X filtered (ord) | 4T | 0.951 | 1,052 | 3.28 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv | 0.977 | 1,024 | 1.08 | 0.999 | 0.980 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv | 11.445 | 87 | 1.01 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto | 109.921 | 9 | 3.11 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto | 3.833 | 261 | 1.61 | 0.509 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto | 4.109 | 243 | 1.66 | 0.882 | 0.340 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 8.369 | 119 | 1.00 | 1.000 | 1.000 | — | 50059.0 |
| 50% | System-X filtered (ord) | 4T | 1.056 | 947 | 3.17 | 1.000 | 1.000 | — | 39.3 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | ms/q | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Exact Reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.417 | 2,400 | 2.18 | 1.000 | 1.000 | — | 30.0 |
| 1% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.414 | 2,414 | 2.32 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 Flat (prefilter=True) | auto/4C | 7.080 | 141 | 3.16 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.591 | 628 | 3.05 | 0.004 | 0.000 | — | 0.0 |
| 1% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.543 | 648 | 3.06 | 0.948 | 0.730 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.136 | 7,363 | 3.83 | 0.743 | 0.100 | — | 0.0 |
| 1% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.081 | 12,363 | 3.82 | 0.555 | 0.010 | — | 0.0 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.121 | 8,269 | 3.80 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 Flat + filter | 4T/4C | 0.325 | 3,081 | 3.44 | 1.000 | 1.000 | — | 987.0 |
| 1% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.110 | 9,132 | 2.68 | 1.000 | 1.000 | — | 30.0 |
| 1% | System-X filtered (ord) | 4T/4C | 0.098 | 10,187 | 3.90 | 1.000 | 1.000 | — | 36.8 |
| 5% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.439 | 2,276 | 2.43 | 1.000 | 1.000 | — | 30.0 |
| 5% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.579 | 1,728 | 2.65 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 Flat (prefilter=True) | auto/4C | 32.337 | 31 | 3.21 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.612 | 620 | 3.04 | 0.053 | 0.000 | — | 0.0 |
| 5% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.657 | 604 | 3.06 | 0.941 | 0.570 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.135 | 7,397 | 3.87 | 0.933 | 0.600 | — | 0.0 |
| 5% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.082 | 12,203 | 3.79 | 0.844 | 0.280 | — | 0.0 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.257 | 3,886 | 3.73 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 Flat + filter | 4T/4C | 1.717 | 582 | 3.63 | 1.000 | 1.000 | — | 5110.0 |
| 5% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.263 | 3,797 | 2.92 | 1.000 | 1.000 | — | 30.0 |
| 5% | System-X filtered (ord) | 4T/4C | 0.374 | 2,675 | 3.62 | 1.000 | 1.000 | — | 41.7 |
| 10% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.454 | 2,205 | 2.50 | 1.000 | 1.000 | — | 30.0 |
| 10% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 0.841 | 1,189 | 2.72 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 Flat (prefilter=True) | auto/4C | 58.466 | 17 | 3.27 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.655 | 604 | 2.99 | 0.102 | 0.000 | — | 0.0 |
| 10% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.613 | 620 | 3.08 | 0.918 | 0.430 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.136 | 7,332 | 3.89 | 0.971 | 0.770 | — | 0.0 |
| 10% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.082 | 12,184 | 3.83 | 0.915 | 0.500 | — | 0.0 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.426 | 2,347 | 3.69 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 Flat + filter | 4T/4C | 1.020 | 980 | 3.08 | 1.000 | 1.000 | — | 10127.0 |
| 10% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.517 | 1,935 | 3.11 | 0.998 | 0.980 | — | 30.0 |
| 10% | System-X filtered (ord) | 4T/4C | 0.589 | 1,699 | 3.57 | 1.000 | 1.000 | — | 40.3 |
| 25% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.487 | 2,052 | 2.50 | 1.000 | 1.000 | — | 30.0 |
| 25% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 1.587 | 630 | 3.01 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 Flat (prefilter=True) | auto/4C | 100.721 | 10 | 3.38 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.691 | 591 | 3.00 | 0.256 | 0.000 | — | 0.0 |
| 25% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.794 | 557 | 3.04 | 0.907 | 0.430 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.140 | 7,145 | 3.87 | 0.992 | 0.940 | — | 0.0 |
| 25% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.084 | 11,970 | 3.86 | 0.970 | 0.790 | — | 0.0 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.956 | 1,046 | 3.45 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 Flat + filter | 4T/4C | 1.562 | 640 | 2.77 | 1.000 | 1.000 | — | 25109.0 |
| 25% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.310 | 3,223 | 2.92 | 1.000 | 1.000 | — | 30.0 |
| 25% | System-X filtered (ord) | 4T/4C | 0.797 | 1,254 | 3.70 | 0.997 | 0.970 | — | 38.5 |
| 50% | Engine-1 HNSW+INT8 (rescore=3x) + Filter | srv/4C | 0.497 | 2,011 | 2.58 | 0.999 | 0.980 | — | 30.0 |
| 50% | Engine-1 exact=True + Filter (gRPC) | srv/4C | 3.469 | 288 | 3.44 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-2 Flat (prefilter=True) | auto/4C | 95.583 | 10 | 3.57 | 1.000 | 0.990 | — | 50059.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, postfilter) | auto/4C | 1.718 | 582 | 2.95 | 0.509 | 0.000 | — | 0.0 |
| 50% | Engine-2 IVF_PQ (np=50, ref=5, prefilter=True) | auto/4C | 1.859 | 538 | 3.15 | 0.882 | 0.340 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=128) | 4T/4C | 0.146 | 6,866 | 3.87 | 0.994 | 0.940 | — | 0.0 |
| 50% | Engine-3 HNSW-f32 + IDSelector (efS=64) | 4T/4C | 0.086 | 11,637 | 3.82 | 0.985 | 0.890 | — | 0.0 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 2.402 | 416 | 3.98 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 Flat + filter | 4T/4C | 2.305 | 434 | 3.78 | 1.000 | 1.000 | — | 50059.0 |
| 50% | Engine-5 HNSW+INT8 (ef=128, refine=3x) + filter | 4T/4C | 0.227 | 4,396 | 2.89 | 0.997 | 0.960 | — | 30.0 |
| 50% | System-X filtered (ord) | 4T/4C | 0.842 | 1,188 | 3.71 | 1.000 | 1.000 | — | 39.3 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.056 | 0.118 | 15,646 | 2.21 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T | 0.052 | 0.105 | 16,993 | 2.11 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv | 0.459 | 0.655 | 2,053 | 1.14 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv | 0.443 | 0.664 | 2,187 | 1.17 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto | 4.467 | 4.742 | 223 | 1.44 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.252 | 4.509 | 234 | 1.42 | 0.908 | 0.470 | 0.470 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.011 | 0.018 | 87,113 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.137 | 0.160 | 7,172 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T | 0.054 | 0.072 | 18,259 | 1.00 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.084 | 0.146 | 10,900 | 2.33 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T | 0.137 | 0.186 | 7,260 | 2.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv | 0.523 | 0.797 | 1,843 | 1.12 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv | 0.641 | 0.848 | 1,549 | 1.10 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto | 4.995 | 5.387 | 200 | 1.43 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.276 | 4.567 | 233 | 1.42 | 0.967 | 0.820 | 0.810 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.094 | 0.117 | 10,387 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.594 | 0.630 | 1,683 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T | 0.181 | 0.213 | 5,432 | 1.02 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.238 | 0.288 | 4,186 | 2.05 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T | 0.410 | 0.483 | 2,404 | 2.01 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv | 0.863 | 1.146 | 1,142 | 1.06 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv | 1.204 | 1.414 | 821 | 1.07 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto | 6.811 | 7.338 | 147 | 1.40 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 4.447 | 4.766 | 224 | 1.44 | 0.988 | 0.920 | 0.920 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.554 | 0.560 | 1,833 | 0.99 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-6 exact (FP32) | srv | 2.551 | 2.593 | 392 | 1.03 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T | 0.364 | 0.403 | 2,738 | 1.00 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.424 | 0.522 | 2,352 | 1.97 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T | 0.720 | 0.826 | 1,355 | 1.98 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv | 1.017 | 1.316 | 972 | 1.04 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv | 1.778 | 2.187 | 551 | 1.03 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto | 9.197 | 9.753 | 110 | 1.47 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 9.480 | 11.942 | 107 | 1.58 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 1.061 | 1.082 | 941 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 5.081 | 5.171 | 197 | 1.02 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T | 0.319 | 0.387 | 3,117 | 2.04 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.584 | 0.778 | 1,705 | 2.44 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T | 1.739 | 1.896 | 574 | 2.02 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv | 1.201 | 1.537 | 825 | 1.04 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv | 8.367 | 8.735 | 119 | 1.03 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto | 12.716 | 14.364 | 78 | 2.31 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 8.085 | 9.521 | 123 | 1.96 | 0.994 | 0.950 | 0.930 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T | 2.619 | 2.642 | 382 | 1.02 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-6 exact (FP32) | srv | 13.059 | 13.487 | 76 | 1.01 | 1.000 | 1.000 | 0.980 |
| 25% | System-X VerifiedStore (4T) | 4T | 0.535 | 0.615 | 1,861 | 2.28 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.740 | 1.061 | 1,323 | 2.46 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 Embedded exact (FP32) | 4T | 4.548 | 4.882 | 220 | 1.91 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv | 1.424 | 1.802 | 703 | 1.05 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 exact=True (FP32) | srv | 14.321 | 15.795 | 69 | 1.01 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto | 22.387 | 38.061 | 43 | 2.58 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 7.089 | 7.867 | 141 | 1.72 | 0.993 | 0.940 | 0.920 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T | 6.819 | 7.029 | 146 | 1.00 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-6 exact (FP32) | srv | 18.760 | 19.812 | 53 | 0.91 | 1.000 | 1.000 | 0.980 |
| 50% | System-X VerifiedStore (4T) | 4T | 0.887 | 1.013 | 1,119 | 2.37 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.558 | 0.777 | 1,768 | 2.56 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T | 9.072 | 9.919 | 109 | 1.97 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv | 0.992 | 1.239 | 1,003 | 1.07 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 exact=True (FP32) | srv | 16.821 | 18.776 | 59 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto | 218.906 | 256.222 | 5 | 1.38 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto | 3.645 | 4.136 | 274 | 1.81 | 0.995 | 0.960 | 0.960 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T | 10.618 | 11.070 | 94 | 4.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 21.455 | 22.350 | 46 | 0.91 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (4T) | 4T | 0.902 | 1.163 | 1,091 | 3.37 | 1.000 | 1.000 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.081 | 0.132 | 3,337 | 2.07 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.073 | 0.122 | 3,354 | 2.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.398 | 4.077 | 2,197 | 2.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 exact=True (FP32) | srv/4C | 1.344 | 4.054 | 2,210 | 2.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 Flat (SQL prefilter) | auto/4C | 6.759 | 9.981 | 579 | 3.26 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 6.295 | 8.795 | 618 | 3.26 | 0.908 | 0.470 | 0.470 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.493 | 0.706 | 7,535 | 3.88 | 0.227 | 0.000 | 0.000 |
| 0.1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.289 | 0.462 | 12,468 | 3.82 | 0.123 | 0.000 | 0.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.129 | 0.760 | 23,924 | 1.72 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-8 HNSW (where) | 4T/4C | 1011.058 | 1153.775 | 4 | 3.48 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T/4C | 0.092 | 0.935 | 23,734 | 2.16 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.117 | 0.157 | 2,905 | 2.11 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.147 | 0.195 | 2,646 | 2.07 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.513 | 3.968 | 2,154 | 2.12 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 exact=True (FP32) | srv/4C | 1.626 | 3.607 | 2,137 | 2.21 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 Flat (SQL prefilter) | auto/4C | 7.606 | 11.180 | 511 | 3.27 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 6.465 | 10.097 | 592 | 3.08 | 0.967 | 0.820 | 0.810 |
| 1% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.501 | 0.726 | 7,323 | 3.77 | 0.749 | 0.090 | 0.090 |
| 1% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.293 | 0.485 | 12,139 | 3.74 | 0.561 | 0.010 | 0.010 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.125 | 0.255 | 26,748 | 3.48 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-8 HNSW (where) | 4T/4C | 1566.322 | 1750.224 | 3 | 3.49 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T/4C | 0.197 | 0.380 | 18,158 | 3.67 | 0.998 | 0.980 | 1.000 |
| 5% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.253 | 0.293 | 2,047 | 2.08 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.426 | 0.502 | 1,474 | 2.04 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.815 | 3.570 | 1,967 | 2.44 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-1 exact=True (FP32) | srv/4C | 2.058 | 3.729 | 1,748 | 2.58 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 Flat (SQL prefilter) | auto/4C | 10.239 | 15.532 | 376 | 3.28 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 6.592 | 9.624 | 583 | 3.26 | 0.988 | 0.920 | 0.920 |
| 5% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.500 | 0.727 | 7,219 | 3.77 | 0.941 | 0.640 | 0.640 |
| 5% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.290 | 0.458 | 12,436 | 3.81 | 0.854 | 0.320 | 0.320 |
| 5% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.475 | 0.611 | 7,988 | 3.92 | 1.000 | 1.000 | 1.000 |
| 5% | Engine-8 HNSW (where) | 4T/4C | 1609.880 | 1800.623 | 2 | 3.50 | 1.000 | 1.000 | 1.000 |
| 5% | System-X VerifiedStore (4T) | 4T/4C | 0.423 | 0.582 | 8,752 | 3.74 | 1.000 | 0.990 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.443 | 0.542 | 1,414 | 2.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T/4C | 0.770 | 0.863 | 956 | 1.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.935 | 3.702 | 1,840 | 2.50 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 exact=True (FP32) | srv/4C | 2.796 | 5.208 | 1,298 | 2.76 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 Flat (SQL prefilter) | auto/4C | 16.028 | 23.070 | 243 | 3.45 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 16.884 | 27.496 | 228 | 3.30 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.503 | 0.733 | 7,216 | 3.79 | 0.981 | 0.840 | 0.850 |
| 10% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.293 | 0.468 | 12,243 | 3.77 | 0.925 | 0.530 | 0.540 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 0.911 | 1.111 | 4,077 | 3.86 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-8 HNSW (where) | 4T/4C | 1669.275 | 1834.033 | 2 | 3.50 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T/4C | 0.722 | 1.416 | 5,265 | 3.18 | 0.999 | 0.990 | 1.000 |
| 25% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.597 | 0.804 | 1,142 | 2.36 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 Embedded exact (FP32) | 4T/4C | 1.796 | 1.944 | 478 | 2.00 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-1 HNSW+INT8 (3x) | srv/4C | 2.091 | 3.892 | 1,722 | 2.61 | 0.999 | 0.990 | 0.970 |
| 25% | Engine-1 exact=True (FP32) | srv/4C | 9.952 | 13.899 | 379 | 3.29 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 Flat (SQL prefilter) | auto/4C | 34.535 | 57.956 | 112 | 3.75 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 16.659 | 24.961 | 234 | 3.51 | 0.994 | 0.950 | 0.930 |
| 25% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.524 | 0.764 | 6,994 | 3.81 | 0.984 | 0.840 | 0.830 |
| 25% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.304 | 0.472 | 11,931 | 3.84 | 0.954 | 0.680 | 0.680 |
| 25% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 2.227 | 2.654 | 1,586 | 3.68 | 1.000 | 1.000 | 0.980 |
| 25% | Engine-8 HNSW (where) | 4T/4C | 1764.736 | 1990.082 | 2 | 3.51 | 0.999 | 0.990 | 0.970 |
| 25% | System-X VerifiedStore (4T) | 4T/4C | 1.284 | 3.498 | 2,736 | 3.25 | 0.998 | 0.970 | 1.000 |
| 50% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.761 | 1.032 | 969 | 2.40 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 Embedded exact (FP32) | 4T/4C | 4.499 | 4.985 | 209 | 1.95 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 HNSW+INT8 (3x) | srv/4C | 2.450 | 4.396 | 1,501 | 2.61 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-1 exact=True (FP32) | srv/4C | 15.866 | 21.043 | 244 | 3.57 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 Flat (SQL prefilter) | auto/4C | 76.376 | 106.672 | 52 | 3.84 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 12.795 | 18.886 | 304 | 3.38 | 0.993 | 0.940 | 0.920 |
| 50% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.530 | 0.780 | 6,864 | 3.87 | 0.992 | 0.920 | 0.900 |
| 50% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.308 | 0.473 | 11,740 | 3.82 | 0.981 | 0.870 | 0.850 |
| 50% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 6.955 | 8.379 | 582 | 3.91 | 1.000 | 1.000 | 0.980 |
| 50% | Engine-8 HNSW (where) | 4T/4C | 1894.737 | 2279.282 | 2 | 3.53 | 0.998 | 0.980 | 0.960 |
| 50% | System-X VerifiedStore (4T) | 4T/4C | 2.074 | 5.437 | 1,622 | 3.39 | 0.998 | 0.970 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T/4C | 0.578 | 22.958 | 1,642 | 2.55 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T/4C | 18.610 | 138.039 | 109 | 2.02 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 HNSW+INT8 (3x) | srv/4C | 1.852 | 3.605 | 1,999 | 2.61 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 exact=True (FP32) | srv/4C | 19.743 | 23.884 | 199 | 3.66 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 Flat (SQL prefilter) | auto/4C | 352.394 | 465.796 | 11 | 3.73 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-2 IVF_HNSW_SQ (prefilter) | auto/4C | 6.998 | 9.688 | 563 | 3.19 | 0.995 | 0.960 | 0.960 |
| 100% | Engine-3 HNSW + IDSelector (efS=128) | 4T/4C | 0.488 | 0.706 | 7,735 | 3.90 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-3 HNSW + IDSelector (efS=64) | 4T/4C | 0.284 | 0.446 | 13,065 | 3.82 | 0.988 | 0.920 | 0.920 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T/4C | 34.391 | 52.664 | 112 | 3.95 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-8 HNSW (where) | 4T/4C | 3.333 | 5.004 | 1,161 | 2.16 | 0.997 | 0.970 | 0.970 |
| 100% | System-X VerifiedStore (4T) | 4T/4C | 2.611 | 9.381 | 1,230 | 3.75 | 1.000 | 1.000 | 1.000 |

Engine-1 Embedded: the Python binding holds the GIL during a query call, so callers in one process run one at a time. These rows measure the binding; they do not show how the native engine scales with callers.

Engine-1 HNSW graphs in this section are built with payload indexes; Standalone Pareto builds it without. Its default settings add graph links per payload index, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Unfiltered rows are not comparable between these sections.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-2 | 793.79 | 788.4–800.4 (n=3) | 625.91 | 667.9 | — | 95.5 | 122.0 | 641.4 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_mmap | 35.82 | 31.1–53.1 (n=3) | 63.61 | 21.5 | — | 645.4 | 46.2 | 620.7 | — | warm page cache (unverified) |
| 100k_1536d | Engine-5_ram | 30.70 | 30.5–32.7 (n=3) | 63.35 | 21.5 | — | 645.4 | 46.2 | 620.7 | — | warm page cache (unverified) |
| 100k_1536d | Engine-8 | 385.41 | 383.5–632.5 (n=3) | 419.76 | 706.3 | — | 30.4 | 62.0 | 674.7 | — | warm page cache (unverified) |
| 100k_1536d | System-X_index_mmap | 46.01 | 45.8–48.0 (n=3) | 6.89 | 175.0 | — | 198.1 | 176.6 | 196.6 | — | warm page cache (unverified) |
| 100k_1536d | System-X_store_mmap | 73.07 | 72.8–391.2 (n=3) | 4.89 | 187.9 | — | 262.8 | 190.3 | 260.3 | — | warm page cache (unverified) |
| 100k_1536d | faiss_mmap | 20.82 | 20.8–21.0 (n=3) | 54.25 | 7.9 | — | 623.4 | 15.4 | 616.0 | — | warm page cache (unverified) |
| 100k_1536d | faiss_ram | 321.41 | 319.4–332.3 (n=3) | 24.53 | 622.3 | — | 9.0 | 629.7 | 1.6 | — | warm page cache (unverified) |
| 100k_384d | Engine-2 | 609.38 | 607.3–701.3 (n=3) | 142.90 | 548.8 | — | 95.5 | 122.0 | 522.3 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_mmap | 28.87 | 27.6–30.1 (n=3) | 15.51 | 21.5 | — | 184.3 | 46.1 | 159.7 | — | warm page cache (unverified) |
| 100k_384d | Engine-5_ram | 31.12 | 30.1–31.5 (n=3) | 14.04 | 21.5 | — | 184.3 | 46.2 | 159.6 | — | warm page cache (unverified) |
| 100k_384d | Engine-8 | 376.02 | 374.6–454.3 (n=3) | 151.40 | 245.4 | — | 30.4 | 61.9 | 213.8 | — | warm page cache (unverified) |
| 100k_384d | System-X_index_mmap | 19.63 | 18.9–20.3 (n=3) | 3.99 | 45.4 | — | 79.1 | 47.0 | 77.6 | — | warm page cache (unverified) |
| 100k_384d | System-X_store_mmap | 36.20 | 34.7–37.5 (n=3) | 3.91 | 58.3 | — | 80.5 | 60.7 | 78.1 | — | warm page cache (unverified) |
| 100k_384d | faiss_mmap | 22.03 | 21.8–32.1 (n=3) | 21.88 | 7.9 | — | 162.6 | 15.4 | 155.2 | — | warm page cache (unverified) |
| 100k_384d | faiss_ram | 108.93 | 107.8–110.1 (n=3) | 7.46 | 161.5 | — | 9.0 | 168.9 | 1.6 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-2 | 793.31 | 618.3–794.5 (n=3) | 444.34 | 582.2 | — | 95.6 | 121.9 | 555.9 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_mmap | 54.12 | 52.0–271.8 (n=3) | 55.23 | 47.8 | — | 567.2 | 89.2 | 525.8 | — | warm page cache (unverified) |
| 1M_128d_sift | Engine-5_ram | 54.16 | 52.1–56.7 (n=3) | 53.93 | 47.7 | — | 567.2 | 89.2 | 525.8 | — | warm page cache (unverified) |
| 1M_128d_sift | System-X_store_mmap | 224.00 | 221.2–611.5 (n=3) | 5.51 | 290.0 | — | 26.2 | 292.3 | 23.9 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_mmap | 21.22 | 21.2–21.7 (n=3) | 47.49 | 12.0 | — | 521.1 | 15.5 | 517.6 | — | warm page cache (unverified) |
| 1M_128d_sift | faiss_ram | 279.27 | 277.4–285.4 (n=3) | 24.02 | 523.9 | — | 9.1 | 527.3 | 5.7 | — | warm page cache (unverified) |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 96.0 | 8.990 | 0.354 | 0.014 | 0.013 | 0.004 |
| System-X (every_op) | 93.5 | 8.229 | 0.355 | 1.090 | 1.038 | 1.005 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.30 | 4.60 | 575.0 |
| Engine-3 HNSW delete (full rebuild) | 1224.21 | 1224.21 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 4.24 | 4.60 | 233.7 |
| Engine-8 delete | 9.34 | 11.64 | 106.5 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.921 | 97.3 | 0.940 | 0.949 | 1.029 | 1.054 | 12.306 | 12.492 |
| every_op | 1.697 | 97.1 | 0.966 | 4.081 | 1.033 | 1.069 | 5.677 | 5.843 |
| group_commit | 2.046 | 95.7 | 1.078 | 3.854 | 1.159 | 1.178 | 12.150 | 12.306 |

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
| 6 | 32 | 2.6 | 1.2 | 0.050 | 0.078 | 18,861 |
| 31 | 32 | 2.6 | 6.2 | 0.048 | 0.063 | 20,576 |
| 32 | 32 | 2.6 | 6.4 | 0.048 | 0.066 | 19,830 |
| 33 | 64 | 4.4 | 6.6 | 0.065 | 0.094 | 14,807 |
| 384 | 384 | 22.4 | 76.8 | 0.292 | 0.408 | 3,286 |
| 385 | 416 | 24.2 | 77.0 | 0.325 | 0.478 | 2,986 |
| 1024 | 1024 | 58.4 | 204.8 | 0.715 | 0.822 | 1,391 |
| 1536 | 1536 | 87.2 | 307.2 | 1.081 | 1.333 | 916 |
| 3072 | 3072 | 173.6 | 614.4 | 3.485 | 4.388 | 282 |

| MMR Variant | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| python_posthoc_mmr | 1.546 | 1.699 | 646 |
| rust_search_mmr | 0.761 | 0.971 | 1,293 |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 5.74 | 0.687 | 0.943 | 0.852 | 0.4019 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 5.74 | 3.957 | 4.242 | 0.975 | 0.4060 |
| fiqa | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 10.92 | 1.315 | 1.724 | 0.844 | 0.3998 |
| fiqa | hybrid | Engine-1 RRF (dense exact FP32) | srv | 10.92 | 4.664 | 5.147 | 0.971 | 0.4065 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.01 | 1.483 | 1.705 | 0.978 | 0.4075 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 2.01 | 0.951 | 1.205 | 0.978 | 0.4075 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 5.74 | 0.427 | 0.667 | 1.000 | 0.3478 |
| fiqa | sparse | Engine-1 sparse (inverted index) | srv | 10.92 | 0.843 | 1.151 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.01 | 0.299 | 0.490 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 0.58 | 0.248 | 0.296 | 0.990 | 0.7220 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 0.58 | 0.453 | 0.509 | 0.977 | 0.7181 |
| scifact | hybrid | Engine-1 RRF (dense HNSW+INT8 3x) | srv | 0.69 | 0.998 | 1.113 | 0.973 | 0.7210 |
| scifact | hybrid | Engine-1 RRF (dense exact FP32) | srv | 0.69 | 1.007 | 1.110 | 0.987 | 0.7224 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.23 | 0.303 | 0.373 | 0.997 | 0.7193 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.23 | 0.303 | 0.372 | 0.997 | 0.7193 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 0.58 | 0.096 | 0.135 | 1.000 | 0.7024 |
| scifact | sparse | Engine-1 sparse (inverted index) | srv | 0.69 | 0.470 | 0.767 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.23 | 0.048 | 0.082 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.33 | 0.44 | 3,024 | 1.000 | — | 1.32 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.47 | 0.70 | 2,063 | 1.000 | — | 1.48 |
| 1% | 1 | Engine-10 InMemory (BF) | 15.00 | 15.83 | 66 | 1.000 | — | 1.14 |
| 1% | 1 | Engine-2 (async) Flat | 8.07 | 8.64 | 124 | 1.000 | — | 2.04 |
| 1% | 1 | Engine-2 (async) IVF_HNSW_SQ | 2.18 | 2.40 | 462 | 0.900 | — | 1.91 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.54 | 0.98 | 1,731 | 1.000 | — | 1.31 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.60 | 1.33 | 12,527 | 1.000 | — | 1.53 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.82 | 1.67 | 8,966 | 1.000 | — | 1.70 |
| 1% | 8 | Engine-10 InMemory (BF) | 15.42 | 24.21 | 252 | 1.000 | — | 380.81 |
| 1% | 8 | Engine-2 (async) Flat | 38.39 | 44.74 | 208 | 1.000 | — | 6.10 |
| 1% | 8 | Engine-2 (async) IVF_HNSW_SQ | 6.56 | 10.07 | 1,167 | 0.900 | — | 3.50 |
| 1% | 8 | System-X (async) (mmap, coal) | 1.29 | 3.35 | 5,179 | 1.000 | — | 1.73 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.68 | 0.89 | 1,444 | 1.000 | — | 1.64 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 2.73 | 3.87 | 353 | 1.000 | — | 1.84 |
| 10% | 1 | Engine-10 InMemory (BF) | 23.40 | 43.01 | 40 | 1.000 | — | 1.14 |
| 10% | 1 | Engine-2 (async) Flat | 15.37 | 17.99 | 65 | 1.000 | — | 4.50 |
| 10% | 1 | Engine-2 (async) IVF_HNSW_SQ | 3.48 | 4.36 | 282 | 0.980 | — | 2.20 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.48 | 0.61 | 2,041 | 0.990 | — | 1.36 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.26 | 3.54 | 5,753 | 1.000 | — | 1.77 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 5.62 | 9.11 | 1,365 | 1.000 | — | 3.98 |
| 10% | 8 | Engine-10 InMemory (BF) | 28.10 | 31.18 | 143 | 1.000 | — | 690.77 |
| 10% | 8 | Engine-2 (async) Flat | 105.68 | 129.47 | 75 | 1.000 | — | 11.61 |
| 10% | 8 | Engine-2 (async) IVF_HNSW_SQ | 11.31 | 16.99 | 693 | 0.980 | — | 5.40 |
| 10% | 8 | System-X (async) (mmap, coal) | 2.43 | 4.72 | 2,979 | 0.990 | — | 2.01 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.75 | 0.97 | 1,333 | 0.980 | — | 1.51 |
| none | 1 | Engine-1 (async) exact (FP32) | 17.71 | 19.45 | 56 | 1.000 | — | 1.90 |
| none | 1 | Engine-10 InMemory (BF) | 104.18 | 110.57 | 10 | 1.000 | — | 1.18 |
| none | 1 | Engine-2 (async) Flat | 236.86 | 249.22 | 4 | 1.000 | — | 8.43 |
| none | 1 | Engine-2 (async) IVF_HNSW_SQ | 2.06 | 15.80 | 369 | 0.890 | — | 1.91 |
| none | 1 | System-X (async) (mmap, coal) | 1.06 | 1.80 | 913 | 1.000 | — | 1.93 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.42 | 3.38 | 4,969 | 0.980 | — | 1.90 |
| none | 8 | Engine-1 (async) exact (FP32) | 38.02 | 54.00 | 206 | 1.000 | — | 3.25 |
| none | 8 | Engine-10 InMemory (BF) | 113.97 | 114.55 | 35 | 1.000 | — | 2846.97 |
| none | 8 | Engine-2 (async) Flat | 1183.40 | 1493.70 | 7 | 1.000 | — | 171.49 |
| none | 8 | Engine-2 (async) IVF_HNSW_SQ | 5.77 | 8.84 | 1,358 | 0.890 | — | 1.97 |
| none | 8 | System-X (async) (mmap, coal) | 4.36 | 7.57 | 1,623 | 1.000 | — | 2.95 |

#### Target Concurrency Sweep

| Dataset | Q | p50 ms | p99 ms | ms/q | QPS | Pass1 GB/s | ExSet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arxiv768_100k | 1 | 1.06 | 1.19 | 1.06 | 937.9 | 83.2 | 1.000 |
| arxiv768_100k | 8 | 2.79 | 3.03 | 0.35 | 2840.1 | 31.5 | 1.000 |
| arxiv768_1m | 1 | 18.93 | 20.65 | 18.93 | 52.5 | 46.5 | 1.000 |
| arxiv768_1m | 8 | 35.09 | 36.55 | 4.39 | 227.1 | 25.1 | 1.000 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 1,517 | 4559 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.60 | 2.08 | 3.33 | 3.19 | 5.6 | 11.5 | 21 | — | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 22 | 70 / 3.2 | none (in-memory; save writes a snapshot) | 50.80 | 68.11 | 272.45 | 77.98 | 1065.8 | 462.7 | 1,266 | — | — | 0/0 |
| MemStore Engine-8 | 95 | 287 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 49.63 | 33.30 | 24.62 | 10.72 | 117.0 | 63.7 | 119 | — | — | 0/0 |
| System-X (MemStore) (batched) | 4,822 | 14472 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.63 | 0.25 | 0.25 | 0.33 | 1.1 | 2.3 | 894 | — | — | 0/0 |
| System-X (MemStore) (every_op) | 1,601 | 4809 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.42 | 3.19 | 4.33 | 4.27 | 0.5 | 8.1 | 211 | — | — | 0/0 |
| System-X (MemStore) (group_commit) | 1,442 | 8390 / 5.8 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.63 | 1.59 | 2.28 | 1.50 | 1.1 | 3.6 | 3,031 | — | — | 0/0 |
| System-X (MemStore) (none) | 1,877 | 8390 / 4.5 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.72 | 0.26 | 0.23 | 0.31 | 1.2 | 0.5 | 3,278 | — | — | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 1.055 | 1.267 | 937 | 1.000 |
| 10,000 | MemStore Engine-8 | 18.545 | 19.160 | 54 | 1.000 |
| 10,000 | System-X (MemStore) | 0.250 | 0.306 | 3,929 | 1.000 |
| 50,000 | MemStore Engine-1 | 2.896 | 5.337 | 366 | 1.000 |
| 50,000 | MemStore Engine-8 | 104.703 | 143.684 | 9 | 1.000 |
| 50,000 | System-X (MemStore) | 0.670 | 1.121 | 1,452 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 216.52 | 63.89 | 0.639 | 3.39x | 1.000 |
| MemStore Engine-8 | 10455.34 | 10486.44 | 104.864 | 1.00x | 1.000 |
| System-X (MemStore) | 67.52 | 7.82 | 0.078 | 8.64x | 0.990 |
