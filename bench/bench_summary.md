# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `all`
- **Run selection:** latest run (`2026-12-23T0316Z-x86-c4-c4545acc4a`) and runs with its commit `c4545acc4a` and version `0.4.0`
- **Runs ingested:** 3

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Machine-A | x86_64 | x86_64 (4 cores) | 4 | 30 GB | Linux 7.0 | L2 4 MiB (4 instances), L3 32 MiB (1 instance) | R1@c4545acc4a | Fleet `v040`, published 0.4.0 wheel and crates, bench code `c4545ac`, c4d-standard-8 with `--threads-per-core=1` (AMD EPYC 9B45, 4 cores), europe-west4-a. Passes t = 4, 1, 01:30-02:56 UTC. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. |
| Machine-B | aarch64 | aarch64 (8 cores) | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R2@c4545acc4a | Fleet `v040`, published 0.4.0 wheel and crates, bench code `c4545ac`, c4a-standard-8 (Axion, Neoverse V2, 8 cores), europe-west1-b: the europe-west4 disk quota does not allow two 300 GB disks. Passes t = 8, 4, 1, 01:31-03:02 UTC, while the amd VM ran. - 0 `!! FAILED` steps; 14/14 `[cores] budget ... -> ok` lines. - Tenants of 4,096 rows are slower than those of 16,384 in insertion order (1.93 against 1.24 ms): a scan below 8,192 rows runs on one thread. |
| Machine-C | x86_64 | x86_64 (4 cores) | 4 | 29 GB | Linux 7.0 | L2 8 MiB (4 instances), L3 260 MiB (1 instance) | R3@c4545acc4a | Fleet `v040`, published 0.4.0 wheel and crates, bench code `c4545ac`, c4-standard-8 with `--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores), europe-west4-a. Passes t = 4, 1, 03:16-04:59 UTC. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. - Unfiltered arXiv 1M is slower than in the 0.3.2 run: `VerifiedStore` 17.9 -> 19.9 ms, `VerifiedIndex` 17.9 -> 22.2 ms. FAISS Flat did not slow down to match. Not explained; one run per version. - FAISS SQ8 at 1 core took 108.9 ms against 64.4 ms in the 0.3.2 run. |

## Machine-A (x86_64, 4 cores, 30 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 7.44 | 0.197 | 0.247 | 5,041 | 1.01 | 0.9950 | 0.960 | 0.960 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.09 | 8.848 | 9.052 | 113 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 2.871 | 2.971 | 349 | 0.99 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.14 | 0.157 | 0.197 | 6,331 | 0.99 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 307.2 | 0.33 | 1.102 | 2.998 | 834 | 1.02 | 0.9960 | 0.960 | 0.960 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 76.8 | 0.32 | 0.430 | 1.067 | 2,120 | 1.00 | 0.9780 | 0.670 | 0.780 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.20 | 2.500 | 2.635 | 400 | 0.98 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.62 | 2.498 | 2.612 | 399 | 1.01 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 203.91 | 0.482 | 0.565 | 2,102 | 1.00 | 0.9920 | 0.945 | 0.940 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.82 | 74.877 | 76.350 | 13 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.72 | 25.880 | 26.653 | 39 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 175.14 | 0.199 | 0.268 | 5,037 | 1.01 | 0.9890 | 0.935 | 0.930 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 3072.0 | 5.01 | 8.402 | 16.631 | 113 | 1.00 | 0.9935 | 0.945 | 0.935 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 768.0 | 5.34 | 4.738 | 8.592 | 202 | 1.00 | 0.9730 | 0.665 | 0.750 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 13.00 | 25.072 | 25.797 | 40 | 1.00 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 178.29 | 2.196 | 2.790 | 445 | 1.00 | 0.9975 | 0.980 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 15.61 | 0.390 | 0.490 | 2,639 | 1.00 | 0.9960 | 0.980 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.17 | 18.173 | 18.337 | 55 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.14 | 5.380 | 5.518 | 186 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.16 | 0.249 | 0.312 | 4,082 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 614.4 | 0.61 | 1.989 | 4.310 | 477 | 1.00 | 0.9970 | 0.970 | 0.970 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 153.6 | 0.59 | 0.733 | 1.830 | 1,263 | 0.99 | 0.9880 | 0.830 | 0.880 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.58 | 4.914 | 5.095 | 203 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 3.52 | 4.826 | 4.960 | 207 | 0.99 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 45.49 | 0.151 | 0.178 | 6,720 | 0.99 | 0.9914 | 0.930 | 0.922 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 12.773 | 13.852 | 78 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.10 | 5.169 | 5.231 | 193 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 55.79 | 0.119 | 0.141 | 8,526 | 1.00 | 0.9924 | 0.936 | 0.930 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 512.0 | 1.25 | 5.106 | 6.727 | 192 | 1.00 | 0.9978 | 0.988 | 0.978 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 128.0 | 1.28 | 2.175 | 3.200 | 449 | 1.01 | 0.9688 | 0.696 | 0.698 | No (Prob) |
| System-X VerifiedStore (l2, mmap) | 1T | 160.0 | 2.67 | 5.330 | 5.517 | 187 | 1.00 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 3.867 | 4.076 | 3.875 | 258 | 1.00 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 3.465 | 3.545 | 3.460 | 289 | 1.01 | 0.980 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 82.206 | 84.723 | 82.232 | 12 | 1.00 | 1.000 | 0.996 |
| System-X VerifiedStore (mmap) | 1 | none | 25.357 | 25.869 | 25.352 | 39 | 1.00 | 0.992 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.028 | 0.035 | 34,837 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.027 | 0.033 | 37,321 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.009 | 0.012 | 108,859 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.126 | 0.144 | 7,790 | 1.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.124 | 0.142 | 7,950 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.054 | 0.063 | 18,515 | 0.99 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.072 | 0.080 | 13,736 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.102 | 0.111 | 9,827 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.057 | 0.062 | 17,564 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.423 | 0.441 | 2,361 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.457 | 0.477 | 2,187 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.103 | 0.116 | 9,663 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.337 | 0.416 | 2,942 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 1.088 | 1.144 | 921 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.618 | 0.645 | 1,616 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 2.567 | 5.164 | 363 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-6 exact (FP32) | srv | 5.780 | 6.131 | 173 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.266 | 0.287 | 3,758 | 1.01 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.423 | 0.491 | 2,374 | 1.01 | 0.998 | 0.980 | 0.980 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 7.341 | 7.458 | 136 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 8.853 | 8.998 | 113 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 2.232 | 3.195 | 443 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 47.255 | 49.176 | 21 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 2.565 | 2.676 | 389 | 1.01 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 384.0 | 6.18 | 0.209 | 0.261 | 4,732 | 2.92 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.09 | 7.018 | 8.255 | 142 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.48 | 1.330 | 1.442 | 748 | 3.75 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.89 | 1.353 | 1.492 | 734 | 3.64 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 137.44 | 0.657 | 1.047 | 1,507 | 3.62 | 0.9985 | 0.990 | 0.985 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.80 | 70.243 | 72.949 | 14 | 3.99 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.62 | 17.343 | 17.729 | 58 | 3.94 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 178.29 | 1.224 | 1.497 | 751 | 1.88 | 0.9980 | 0.980 | 0.980 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 768.0 | 12.63 | 0.454 | 0.583 | 2,245 | 2.85 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.17 | 14.077 | 15.470 | 70 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 1.04 | 2.971 | 3.181 | 335 | 3.87 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.88 | 3.031 | 3.189 | 328 | 3.82 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 640.0 | 35.03 | 0.161 | 0.191 | 6,281 | 3.11 | 0.9972 | 0.982 | 0.970 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.14 | 20.064 | 22.156 | 49 | 3.98 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 160.0 | 1.88 | 3.391 | 3.718 | 295 | 3.88 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.109 | 0.212 | 0.129 | 7,769 | 3.13 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.438 | 0.653 | 0.459 | 2,176 | 3.26 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.459 | 0.608 | 0.471 | 2,124 | 1.56 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.038 | 1.317 | 1.050 | 952 | 1.84 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.705 | 3.771 | 3.705 | 270 | 1.00 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 1.082 | 1.867 | 1.129 | 886 | 3.29 | 0.980 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 17.119 | 19.609 | 0.068 | 14,749 | 3.03 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 256 | native | 33.854 | 36.118 | 0.133 | 7,523 | 3.49 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 82.292 | 133.534 | 0.349 | 2,868 | 1.38 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 102.631 | 155.358 | 0.442 | 2,263 | 1.70 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 260.599 | 262.718 | 1.018 | 982 | 4.01 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 256 | native | 54.202 | 54.800 | 0.212 | 4,721 | 4.01 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 59.855 | 62.573 | 0.234 | 4,274 | 3.24 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 256 | native | 16.499 | 52.405 | 0.072 | 13,956 | 2.48 | 0.980 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.074 | 2.270 | 0.293 | 3,418 | 2.75 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.549 | 4.999 | 0.670 | 1,492 | 3.18 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 4.113 | 4.641 | 1.030 | 971 | 3.94 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 4.127 | 4.480 | 1.035 | 966 | 3.95 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.838 | 1.259 | 0.213 | 4,702 | 3.97 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.798 | 2.024 | 0.233 | 4,295 | 3.27 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.763 | 7.629 | 0.971 | 1,029 | 3.82 | 0.980 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 4.668 | 5.314 | 1.165 | 858 | 3.96 | 0.980 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.697 | 1.049 | 0.698 | 1,433 | 3.61 | 0.984 | 0.984 |
| Engine-1 Embedded exact (FP32) | 1 | none | 57.049 | 57.517 | 57.113 | 18 | 3.97 | 0.996 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.194 | 1.429 | 1.178 | 849 | 1.97 | 0.980 | 0.977 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 59.889 | 61.327 | 60.053 | 17 | 3.23 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 69.737 | 93.984 | 70.656 | 14 | 3.95 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 17.344 | 17.908 | 17.369 | 58 | 3.94 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 167.345 | 167.913 | 0.654 | 1,530 | 3.65 | 0.984 | 0.984 |
| Engine-1 Embedded exact (FP32) | 256 | native | 2779.526 | 2779.526 | 10.858 | 92 | 3.82 | 0.996 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 222.618 | 225.155 | 0.870 | 1,149 | 2.89 | 0.980 | 0.977 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 3302.451 | 3302.451 | 12.900 | 78 | 3.00 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 1936.672 | 1936.672 | 7.565 | 132 | 3.90 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 256 | native | 53.678 | 54.252 | 0.209 | 4,779 | 3.95 | 0.910 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 20.978 | 21.846 | 0.082 | 12,218 | 3.73 | 0.930 | 0.926 |
| System-X VerifiedStore (mmap) | 256 | native | 380.721 | 381.706 | 1.487 | 672 | 3.90 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.330 | 5.425 | 0.763 | 1,310 | 3.40 | 0.980 | 0.977 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 225.994 | 301.829 | 57.038 | 18 | 3.98 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 282.083 | 313.763 | 70.239 | 14 | 3.99 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 172.642 | 227.944 | 44.687 | 22 | 3.99 | 1.000 | 0.996 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.815 | 1.267 | 0.208 | 4,818 | 3.95 | 0.910 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.301 | 0.445 | 0.078 | 12,814 | 3.89 | 0.930 | 0.926 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 51.889 | 275.994 | 17.120 | 58 | 3.97 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 34.263 | 51.994 | 8.825 | 113 | 3.87 | 0.992 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Engine-1 HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.033 | 0.044 | 30,354 | 2.46 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T | 0.029 | 0.039 | 34,394 | 2.48 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.009 | 0.012 | 107,090 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.095 | 0.103 | 10,441 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T | 0.054 | 0.063 | 18,428 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.050 | 0.063 | 19,435 | 2.64 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T | 0.066 | 0.073 | 15,067 | 2.73 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.057 | 0.062 | 17,559 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.394 | 0.404 | 2,532 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T | 0.104 | 0.116 | 9,619 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.268 | 0.312 | 3,746 | 2.23 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T | 0.592 | 0.623 | 1,698 | 2.11 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.626 | 0.646 | 1,600 | 0.98 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 5.906 | 6.177 | 169 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T | 0.181 | 0.229 | 5,263 | 1.91 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.409 | 0.495 | 2,439 | 2.78 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T | 6.237 | 6.426 | 160 | 2.39 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T | 7.028 | 8.875 | 141 | 3.99 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 22.419 | 27.059 | 44 | 3.69 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (4T) | 4T | 1.377 | 1.542 | 722 | 3.55 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-4_mmap | 24.55 | 24.4–25.5 (n=3) | 42.73 | 21.5 | 645.4 | 645.4 | 46.2 | 620.7 | 100.0 | warm page cache |
| 100k_1536d | Engine-4_ram | 29.67 | 29.5–31.8 (n=3) | 2675.78 | 646.7 | 28.9 | 28.9 | 50.5 | 625.1 | 100.0 | warm page cache |
| 100k_1536d | System-X_index_mmap | 28.68 | 28.6–28.9 (n=3) | 7.95 | 175.2 | 34.1 | 309.8 | 177.0 | 308.0 | 100.0 | warm page cache |
| 100k_1536d | System-X_store_mmap | 37.42 | 37.3–37.9 (n=3) | 7.68 | 184.6 | 25.2 | 294.7 | 187.4 | 291.9 | 100.0 | warm page cache |
| 100k_1536d | faiss_mmap | 17.17 | 16.8–18.1 (n=3) | 32.22 | 8.5 | 623.2 | 623.2 | 15.3 | 616.4 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 196.76 | 195.7–199.1 (n=3) | 14.67 | 622.9 | 8.9 | 8.9 | 629.6 | 2.1 | 100.0 | warm page cache |
| 100k_384d | Engine-4_mmap | 24.75 | 24.3–24.8 (n=3) | 11.42 | 21.5 | 184.3 | 184.3 | 46.2 | 159.6 | 100.0 | warm page cache |
| 100k_384d | Engine-4_ram | 27.20 | 27.0–33.7 (n=3) | 1551.91 | 180.5 | 28.9 | 28.9 | 47.8 | 161.7 | 100.0 | warm page cache |
| 100k_384d | System-X_index_mmap | 12.49 | 12.3–12.7 (n=3) | 1.65 | 45.7 | 69.8 | 79.5 | 47.4 | 77.9 | 100.0 | warm page cache |
| 100k_384d | System-X_store_mmap | 20.94 | 20.5–21.0 (n=3) | 1.95 | 55.1 | 50.2 | 80.9 | 57.8 | 78.2 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 17.45 | 17.4–19.8 (n=3) | 16.00 | 8.3 | 162.4 | 162.4 | 15.3 | 155.4 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 63.46 | 63.3–63.9 (n=3) | 3.79 | 161.9 | 8.9 | 8.9 | 168.8 | 1.9 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_mmap | 40.40 | 39.7–42.7 (n=3) | 44.44 | 47.8 | 567.2 | 567.2 | 89.3 | 525.7 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_ram | 51.63 | 51.3–52.1 (n=3) | 14384.05 | 600.6 | 28.9 | 28.9 | 87.4 | 542.0 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_index_mmap | 30.74 | 30.7–31.5 (n=3) | 8.34 | 161.0 | 61.4 | 258.6 | 162.6 | 257.0 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_store_mmap | 123.67 | 123.6–124.5 (n=3) | 4.33 | 250.3 | 64.0 | 269.1 | 253.0 | 266.4 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 17.09 | 17.0–17.2 (n=3) | 43.17 | 11.8 | 520.9 | 520.9 | 15.3 | 517.4 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 164.65 | 164.4–164.7 (n=3) | 22.31 | 523.8 | 8.9 | 8.9 | 527.3 | 5.5 | 100.0 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 94.1 | 2.608 | 0.182 | 0.012 | 0.011 | 0.002 |
| System-X (every_op) | 101.4 | 1.911 | 0.165 | 0.987 | 0.964 | 0.939 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 0.94 | 3.36 | 769.0 |
| Engine-3 HNSW delete (full rebuild) | 907.83 | 907.83 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 3.38 | 3.56 | 295.7 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.372 | 100.5 | 0.508 | 0.527 | 0.563 | 0.662 | 3.878 | 4.537 |
| every_op | 2.062 | 99.7 | 0.533 | 2.491 | 0.547 | 0.572 | 5.400 | 6.028 |
| group_commit | 1.660 | 101.4 | 0.515 | 2.683 | 0.580 | 0.699 | 4.789 | 5.488 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 4.73 | 0.599 | 0.836 | 0.866 | 0.4020 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 4.73 | 2.764 | 3.036 | 0.969 | 0.4064 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 1.90 | 1.032 | 1.240 | 0.989 | 0.4060 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 1.90 | 0.698 | 0.938 | 0.989 | 0.4060 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 4.73 | 0.381 | 0.596 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 1.90 | 0.213 | 0.349 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 0.51 | 0.163 | 0.237 | 0.983 | 0.7209 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 0.51 | 0.231 | 0.265 | 0.990 | 0.7196 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.20 | 0.217 | 0.263 | 0.997 | 0.7216 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.20 | 0.216 | 0.260 | 0.997 | 0.7216 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 0.51 | 0.060 | 0.111 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.20 | 0.036 | 0.060 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.13 | 0.17 | 7,800 | 1.000 | 1.10 | 1.11 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.16 | 0.27 | 5,976 | 1.000 | 1.14 | 1.18 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.30 | 0.40 | 3,461 | 1.000 | 1.22 | 2.02 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.30 | 0.69 | 24,737 | 1.000 | 1.29 | 1.97 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.40 | 0.92 | 18,370 | 1.000 | 1.36 | 1.46 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.74 | 1.45 | 10,409 | 1.000 | 1.88 | 2.26 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.39 | 0.48 | 2,555 | 0.990 | 1.37 | 1.50 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 1.65 | 2.00 | 631 | 1.000 | 1.91 | 2.00 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.26 | 0.55 | 3,321 | 0.990 | 1.39 | 1.60 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.89 | 1.93 | 8,438 | 0.990 | 1.60 | 2.81 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 3.85 | 7.56 | 2,002 | 1.000 | 3.15 | 6.02 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.39 | 3.02 | 5,534 | 0.990 | 1.99 | 2.70 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.44 | 0.53 | 2,245 | 0.990 | 1.36 | 1.47 |
| none | 1 | Engine-1 (async) exact (FP32) | 7.60 | 7.88 | 131 | 1.000 | 1.64 | 1.77 |
| none | 1 | System-X (async) (mmap, coal) | 1.34 | 1.48 | 739 | 1.000 | 1.85 | 2.53 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.05 | 2.29 | 7,164 | 0.990 | 1.78 | 3.12 |
| none | 8 | Engine-1 (async) exact (FP32) | 30.71 | 46.71 | 253 | 1.000 | 2.82 | 4.11 |
| none | 8 | System-X (async) (mmap, coal) | 3.28 | 4.09 | 2,453 | 1.000 | 2.40 | 2.56 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 1,832 | 5501 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.02 | 1.84 | 2.89 | 2.68 | 6.3 | 10.1 | 33 | 0 | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 23 | 72 / 3.1 | none (in-memory; save writes a snapshot) | 67.88 | 76.72 | 306.56 | 67.30 | 390.0 | 477.5 | 478 | 51 | — | 0/0 |
| MemStore Engine-7 | 129 | 390 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 29.94 | 28.27 | 20.35 | 8.79 | 116.1 | 45.1 | 440 | 60 | — | 0/0 |
| System-X (MemStore) (batched) | 12,453 | 37363 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.40 | 0.14 | 0.08 | 0.10 | 0.8 | 1.9 | 113 | 5 | 5 | 0/0 |
| System-X (MemStore) (every_op) | 1,784 | 5356 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.13 | 4.01 | 4.39 | 4.29 | 0.2 | 8.3 | 43 | 0 | 1 | 0/0 |
| System-X (MemStore) (group_commit) | 3,674 | 11027 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.28 | 2.10 | 1.55 | 1.30 | 0.4 | 3.1 | 109 | 4 | 2 | 0/0 |
| System-X (MemStore) (none) | 11,270 | 33813 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.47 | 0.14 | 0.09 | 0.10 | 1.0 | 0.2 | 96 | 4 | 5 | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 0.990 | 5.967 | 581 | 1.000 |
| 10,000 | MemStore Engine-7 | 18.317 | 18.851 | 55 | 1.000 |
| 10,000 | System-X (MemStore) | 0.130 | 0.232 | 7,286 | 1.000 |
| 50,000 | MemStore Engine-1 | 2.547 | 7.694 | 330 | 1.000 |
| 50,000 | MemStore Engine-7 | 91.118 | 156.691 | 10 | 1.000 |
| 50,000 | System-X (MemStore) | 0.281 | 0.724 | 3,167 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 238.76 | 64.16 | 0.642 | 3.72x | 1.000 |
| MemStore Engine-7 | 9092.75 | 9074.47 | 90.745 | 1.00x | 1.000 |
| System-X (MemStore) | 28.09 | 8.33 | 0.083 | 3.37x | 0.990 |

## Machine-B (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 7.91 | 0.336 | 0.460 | 2,936 | 1.00 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.08 | 13.525 | 14.126 | 74 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.08 | 17.097 | 17.422 | 59 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.80 | 0.344 | 0.471 | 2,847 | 1.00 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 307.2 | 0.29 | 1.875 | 5.070 | 487 | 1.01 | 0.9960 | 0.970 | 0.970 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 76.8 | 0.29 | 0.700 | 1.638 | 1,333 | 0.99 | 0.9780 | 0.790 | 0.790 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.83 | 3.424 | 3.665 | 291 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.32 | 3.477 | 3.735 | 287 | 1.02 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 201.04 | 0.888 | 1.045 | 1,151 | 1.00 | 0.9910 | 0.930 | 0.925 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 0.75 | 135.011 | 138.215 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.82 | 157.040 | 157.321 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 171.47 | 0.469 | 0.700 | 2,115 | 0.99 | 0.9870 | 0.920 | 0.910 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 3072.0 | 4.65 | 14.316 | 29.777 | 66 | 1.00 | 0.9935 | 0.940 | 0.935 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 768.0 | 4.76 | 5.783 | 10.770 | 165 | 1.00 | 0.9725 | 0.740 | 0.745 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 8.40 | 34.789 | 36.011 | 29 | 1.00 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 193.64 | 3.715 | 4.459 | 271 | 0.99 | 0.9965 | 0.970 | 0.965 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 18.46 | 1.000 | 1.292 | 1,032 | 1.00 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.16 | 27.742 | 28.172 | 36 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.666 | 33.032 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.76 | 0.602 | 0.808 | 1,688 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 614.4 | 0.52 | 3.163 | 6.764 | 301 | 1.01 | 0.9970 | 0.970 | 0.970 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 153.6 | 0.52 | 1.121 | 2.251 | 852 | 1.00 | 0.9880 | 0.880 | 0.880 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 1.67 | 6.743 | 6.914 | 148 | 1.01 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 2.57 | 7.187 | 7.686 | 138 | 1.01 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 32.82 | 0.209 | 0.257 | 4,854 | 1.00 | 0.9906 | 0.926 | 0.918 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.13 | 23.023 | 25.103 | 44 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.11 | 21.093 | 21.173 | 47 | 1.00 | 0.9994 | 1.000 | 0.992 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 49.61 | 0.272 | 0.348 | 3,777 | 1.00 | 0.9918 | 0.934 | 0.926 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 512.0 | 1.32 | 7.530 | 10.888 | 130 | 1.00 | 0.9976 | 0.988 | 0.976 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 128.0 | 1.32 | 3.002 | 4.105 | 331 | 1.00 | 0.9686 | 0.696 | 0.696 | No (Prob) |
| System-X VerifiedStore (l2, mmap) | 1T | 160.0 | 2.76 | 8.150 | 8.501 | 123 | 1.00 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 3.442 | 3.701 | 3.433 | 291 | 1.00 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 2.704 | 3.020 | 2.719 | 368 | 1.00 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 134.421 | 137.471 | 134.596 | 7 | 1.00 | 1.000 | 0.996 |
| System-X VerifiedStore (mmap) | 1 | none | 33.898 | 34.853 | 33.900 | 29 | 1.00 | 0.996 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.048 | 0.060 | 20,741 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.046 | 0.058 | 21,615 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.019 | 0.027 | 52,041 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.252 | 0.273 | 3,953 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.246 | 0.267 | 4,061 | 1.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.064 | 0.088 | 15,116 | 1.00 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.141 | 0.160 | 6,942 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.186 | 0.213 | 5,259 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.117 | 0.134 | 8,356 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.773 | 0.814 | 1,293 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.815 | 0.862 | 1,225 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.146 | 0.171 | 6,801 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.612 | 0.747 | 1,633 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 2.004 | 2.419 | 499 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 1.215 | 1.287 | 821 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 4.416 | 8.985 | 214 | 1.01 | 0.992 | 0.940 | 0.930 |
| 10% | Engine-6 exact (FP32) | srv | 7.395 | 8.526 | 135 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.447 | 0.539 | 2,220 | 0.98 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.740 | 0.855 | 1,370 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 13.145 | 13.498 | 76 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 13.489 | 14.093 | 74 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 3.863 | 5.751 | 253 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 55.584 | 57.393 | 18 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 3.483 | 3.770 | 287 | 1.00 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.08 | 7.182 | 7.387 | 139 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.44 | 0.920 | 1.043 | 1,080 | 3.59 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.91 | 0.932 | 1.072 | 1,066 | 3.56 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 0.75 | 67.040 | 67.851 | 15 | 3.98 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.41 | 9.434 | 9.712 | 106 | 3.92 | 0.9995 | 0.995 | 1.000 | Formal exact |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.16 | 13.403 | 13.537 | 75 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.90 | 1.965 | 2.205 | 504 | 3.81 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.77 | 2.036 | 2.182 | 492 | 3.76 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.13 | 19.058 | 19.742 | 52 | 3.96 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 160.0 | 2.14 | 2.203 | 2.280 | 453 | 3.84 | 0.9998 | 0.998 | 1.000 | Formal exact |

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 3.180 | 3.437 | 3.186 | 314 | 1.00 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 0.893 | 1.017 | 0.896 | 1,116 | 3.22 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 256 | native | 185.777 | 187.114 | 0.727 | 1,375 | 4.01 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 256 | native | 20.863 | 32.232 | 0.084 | 11,936 | 2.92 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 3.134 | 3.507 | 0.790 | 1,265 | 3.97 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 3.131 | 3.478 | 0.789 | 1,267 | 3.94 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.046 | 6.984 | 0.818 | 1,223 | 3.48 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 3.272 | 3.522 | 0.817 | 1,225 | 3.94 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 66.757 | 67.760 | 66.792 | 15 | 3.99 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 9.374 | 9.681 | 9.389 | 107 | 3.90 | 0.996 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 256 | native | 1334.455 | 1334.455 | 5.213 | 192 | 3.99 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 256 | native | 682.739 | 682.739 | 2.667 | 375 | 3.95 | 0.996 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 266.555 | 311.748 | 66.567 | 15 | 4.00 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 139.776 | 143.795 | 35.263 | 28 | 3.96 | 1.000 | 0.996 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 29.352 | 161.373 | 9.297 | 108 | 3.93 | 0.996 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 35.365 | 36.969 | 8.864 | 113 | 4.00 | 0.996 | 1.000 |

### Core Budget: `t8`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 384.0 | 6.92 | 0.359 | 0.446 | 2,774 | 5.50 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 8T | 307.2 | 0.08 | 3.771 | 4.906 | 262 | 7.90 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.37 | 0.553 | 0.737 | 1,765 | 6.44 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 8T | 88.0 | 0.84 | 0.577 | 0.748 | 1,702 | 6.30 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 142.48 | 0.919 | 1.115 | 1,104 | 5.59 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 8T | 3072.0 | 0.72 | 34.896 | 38.486 | 28 | 7.80 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 880.0 | 3.95 | 5.274 | 5.924 | 188 | 7.58 | 0.9995 | 0.995 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 193.64 | 1.480 | 1.714 | 641 | 2.19 | 0.9965 | 0.970 | 0.965 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 768.0 | 14.62 | 1.026 | 1.265 | 989 | 5.72 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 8T | 614.4 | 0.15 | 7.091 | 9.065 | 140 | 7.89 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.77 | 1.235 | 3.154 | 705 | 6.12 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 8T | 174.4 | 1.58 | 1.157 | 1.627 | 841 | 6.97 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 8T | 640.0 | 25.04 | 0.267 | 0.327 | 3,747 | 5.70 | 0.9994 | 0.996 | 0.992 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 8T | 512.0 | 0.12 | 10.133 | 12.174 | 98 | 7.72 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 8T | 160.0 | 2.05 | 1.253 | 1.560 | 786 | 7.26 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.333 | 0.381 | 0.334 | 2,992 | 4.23 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.496 | 0.710 | 0.505 | 1,980 | 4.25 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.040 | 1.217 | 1.043 | 959 | 1.87 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.675 | 2.049 | 1.673 | 598 | 2.03 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.309 | 3.661 | 3.302 | 303 | 1.01 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 0.681 | 0.952 | 0.702 | 1,424 | 5.43 | 0.992 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 41.726 | 41.984 | 0.163 | 6,132 | 3.71 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 256 | native | 61.368 | 61.463 | 0.240 | 4,171 | 3.70 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 107.449 | 147.267 | 0.459 | 2,177 | 2.31 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 116.089 | 153.800 | 0.489 | 2,043 | 2.76 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 96.028 | 97.784 | 0.375 | 2,666 | 7.80 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 256 | native | 26.721 | 28.026 | 0.105 | 9,541 | 7.65 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 57.597 | 60.164 | 0.223 | 4,494 | 5.29 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 256 | native | 16.385 | 51.450 | 0.075 | 13,302 | 4.30 | 0.992 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.967 | 6.800 | 0.398 | 2,512 | 5.02 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 4.211 | 8.521 | 0.554 | 1,806 | 5.95 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 3.128 | 3.633 | 0.396 | 2,523 | 7.73 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x8 callers | none | 3.209 | 3.675 | 0.407 | 2,456 | 7.71 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.850 | 1.325 | 0.109 | 9,141 | 7.78 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.492 | 3.573 | 0.221 | 4,520 | 5.28 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 3.602 | 9.206 | 0.504 | 1,985 | 7.10 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 3.406 | 4.139 | 0.431 | 2,318 | 7.82 | 0.992 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.918 | 1.114 | 0.913 | 1,096 | 5.77 | 0.988 | 0.984 |
| Engine-1 Embedded exact (FP32) | 1 | none | 34.627 | 36.427 | 34.676 | 29 | 4.16 | 1.000 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.582 | 1.846 | 1.574 | 635 | 2.26 | 0.973 | 0.969 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 49.851 | 52.825 | 50.152 | 20 | 2.74 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 34.869 | 37.242 | 35.175 | 28 | 7.81 | 1.000 | 0.996 |
| System-X VerifiedStore (mmap) | 1 | none | 5.387 | 6.418 | 5.441 | 184 | 7.51 | 0.996 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 205.115 | 207.851 | 0.802 | 1,246 | 5.71 | 0.988 | 0.984 |
| Engine-1 Embedded exact (FP32) | 256 | native | 5166.219 | 5166.219 | 20.181 | 50 | 3.99 | 1.000 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 164.989 | 206.038 | 0.684 | 1,461 | 4.29 | 0.973 | 0.969 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 3060.341 | 3060.341 | 11.954 | 84 | 7.47 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 675.790 | 675.790 | 2.640 | 379 | 7.92 | 1.000 | 0.996 |
| Engine-3 HNSW efS128 | 256 | native | 26.998 | 28.619 | 0.106 | 9,449 | 7.64 | 0.914 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 21.598 | 23.170 | 0.084 | 11,855 | 6.06 | 0.918 | 0.910 |
| System-X VerifiedStore (mmap) | 256 | native | 360.228 | 360.988 | 1.407 | 711 | 7.69 | 0.996 | 1.000 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 4.627 | 9.423 | 0.604 | 1,656 | 6.05 | 0.973 | 0.969 |
| Engine-1 exact (FP32, gRPC) | 1 x8 callers | none | 147.992 | 202.977 | 18.529 | 54 | 7.98 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x8 callers | none | 273.940 | 336.028 | 34.225 | 29 | 7.97 | 1.000 | 0.996 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x8 callers | none | 145.844 | 151.422 | 18.364 | 54 | 7.92 | 1.000 | 0.996 |
| Engine-3 HNSW efS128 | 1 x8 callers | none | 0.855 | 1.368 | 0.111 | 9,045 | 7.73 | 0.914 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.510 | 0.978 | 0.067 | 14,964 | 7.39 | 0.918 | 0.910 |
| System-X VerifiedStore (mmap) | 1 x8 callers | none | 16.234 | 402.975 | 5.188 | 193 | 7.76 | 0.996 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 36.647 | 40.095 | 4.648 | 215 | 7.91 | 0.996 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Engine-1 HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.091 | 0.138 | 10,508 | 3.61 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 8T | 0.086 | 0.129 | 11,226 | 3.60 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.019 | 0.028 | 51,002 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.157 | 0.186 | 6,333 | 1.04 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (8T) | 8T | 0.065 | 0.088 | 14,946 | 1.01 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.120 | 0.168 | 8,036 | 3.93 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 8T | 0.134 | 0.176 | 7,273 | 3.89 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 8T | 0.118 | 0.134 | 8,303 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.621 | 0.650 | 1,608 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (8T) | 8T | 0.149 | 0.177 | 6,654 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.360 | 0.394 | 2,752 | 4.18 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 8T | 0.502 | 0.565 | 1,977 | 4.11 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 8T | 1.210 | 1.267 | 825 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 6.989 | 8.150 | 142 | 0.98 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (8T) | 8T | 0.222 | 0.281 | 4,452 | 2.95 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 8T | 0.584 | 0.729 | 1,699 | 4.08 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 8T | 3.545 | 4.036 | 281 | 4.18 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 8T | 3.801 | 6.001 | 257 | 7.76 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 23.399 | 23.973 | 43 | 4.68 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (8T) | 8T | 0.619 | 0.802 | 1,588 | 6.02 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-4_mmap | 27.31 | 27.3–27.7 (n=3) | 53.08 | 21.7 | 644.5 | 644.5 | 45.5 | 620.6 | 100.0 | warm page cache |
| 100k_1536d | Engine-4_ram | 32.32 | 31.9–33.8 (n=3) | 3117.70 | 646.8 | 27.9 | 27.9 | 49.7 | 625.1 | 100.0 | warm page cache |
| 100k_1536d | System-X_index_mmap | 37.69 | 37.4–38.1 (n=3) | 1.99 | 175.4 | 34.0 | 309.5 | 176.9 | 308.0 | 100.0 | warm page cache |
| 100k_1536d | System-X_store_mmap | 47.46 | 46.4–48.4 (n=3) | 1.72 | 184.8 | 24.8 | 294.3 | 187.0 | 292.1 | 100.0 | warm page cache |
| 100k_1536d | faiss_mmap | 19.63 | 19.3–20.7 (n=3) | 14.46 | 8.2 | 621.7 | 621.7 | 13.7 | 616.2 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 191.08 | 190.9–191.6 (n=3) | 7.45 | 622.6 | 7.2 | 7.2 | 628.0 | 1.9 | 100.0 | warm page cache |
| 100k_384d | Engine-4_mmap | 26.33 | 26.3–27.1 (n=3) | 12.98 | 21.6 | 183.4 | 183.4 | 45.5 | 159.5 | 100.0 | warm page cache |
| 100k_384d | Engine-4_ram | 29.80 | 29.5–30.0 (n=3) | 1463.08 | 180.6 | 27.9 | 27.9 | 46.9 | 161.6 | 100.0 | warm page cache |
| 100k_384d | System-X_index_mmap | 15.42 | 15.0–15.7 (n=3) | 1.25 | 46.0 | 69.6 | 79.3 | 47.3 | 77.9 | 100.0 | warm page cache |
| 100k_384d | System-X_store_mmap | 24.88 | 24.7–25.4 (n=3) | 1.13 | 55.3 | 49.7 | 80.5 | 57.4 | 78.4 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 19.88 | 19.5–21.7 (n=3) | 2.45 | 7.6 | 160.9 | 160.9 | 13.7 | 154.8 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 64.93 | 62.1–68.3 (n=3) | 2.31 | 161.2 | 7.2 | 7.2 | 167.2 | 1.2 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_mmap | 44.80 | 42.2–45.0 (n=3) | 48.18 | 47.9 | 566.4 | 566.4 | 88.6 | 525.7 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_ram | 52.06 | 51.0–52.6 (n=3) | 14877.20 | 600.6 | 28.0 | 28.0 | 86.5 | 542.1 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_index_mmap | 37.43 | 37.4–37.5 (n=3) | 2.41 | 161.4 | 61.2 | 258.3 | 162.5 | 257.2 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_store_mmap | 143.58 | 143.2–144.2 (n=3) | 1.95 | 250.7 | 63.6 | 268.7 | 252.6 | 266.8 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 19.88 | 19.9–21.1 (n=3) | 16.70 | 11.3 | 519.4 | 519.4 | 13.7 | 516.9 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 158.62 | 158.4–160.4 (n=3) | 10.52 | 523.3 | 7.3 | 7.3 | 525.6 | 5.0 | 100.0 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 101.4 | 5.007 | 0.193 | 0.014 | 0.012 | 0.004 |
| System-X (every_op) | 102.6 | 3.553 | 0.199 | 1.057 | 1.016 | 0.966 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.14 | 3.76 | 740.4 |
| Engine-3 HNSW delete (full rebuild) | 737.56 | 737.56 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 4.82 | 5.38 | 205.5 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.441 | 104.6 | 0.832 | 0.898 | 0.904 | 1.006 | 4.259 | 4.813 |
| every_op | 1.621 | 106.8 | 0.830 | 2.584 | 0.938 | 1.178 | 5.581 | 6.134 |
| group_commit | 1.824 | 104.9 | 1.047 | 2.235 | 0.884 | 0.952 | 4.922 | 5.504 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 8T | 6.07 | 0.955 | 1.334 | 0.850 | 0.4039 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 8T | 6.07 | 4.712 | 5.220 | 0.985 | 0.4056 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.45 | 1.472 | 1.892 | 0.989 | 0.4060 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 8T | 2.45 | 0.897 | 1.178 | 0.989 | 0.4060 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 8T | 6.07 | 0.605 | 0.988 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.45 | 0.362 | 0.587 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 8T | 0.63 | 0.362 | 0.439 | 0.987 | 0.7200 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 8T | 0.63 | 0.444 | 0.532 | 0.983 | 0.7226 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.26 | 0.335 | 0.407 | 0.997 | 0.7216 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 8T | 0.26 | 0.333 | 0.400 | 0.997 | 0.7216 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 8T | 0.63 | 0.107 | 0.179 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.26 | 0.060 | 0.102 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.30 | 0.36 | 3,276 | 1.000 | 1.22 | 1.43 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.38 | 0.50 | 2,590 | 1.000 | 1.31 | 1.46 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.29 | 0.46 | 3,156 | 1.000 | 1.23 | 1.31 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.55 | 1.10 | 13,639 | 1.000 | 1.54 | 1.74 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.70 | 1.39 | 10,709 | 1.000 | 1.51 | 2.14 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.72 | 1.21 | 10,863 | 1.000 | 1.88 | 1.99 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.67 | 0.79 | 1,484 | 0.990 | 1.55 | 1.62 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 1.93 | 2.84 | 509 | 1.000 | 1.94 | 2.04 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.29 | 0.38 | 3,344 | 0.990 | 1.21 | 1.24 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.42 | 3.08 | 5,312 | 0.990 | 1.95 | 2.53 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 3.58 | 6.88 | 2,148 | 1.000 | 2.80 | 4.66 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.17 | 2.17 | 6,817 | 0.990 | 1.92 | 2.56 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.77 | 0.95 | 1,293 | 1.000 | 1.59 | 1.73 |
| none | 1 | Engine-1 (async) exact (FP32) | 8.62 | 8.90 | 116 | 1.000 | 1.55 | 1.72 |
| none | 1 | System-X (async) (mmap, coal) | 0.61 | 0.75 | 1,618 | 1.000 | 1.47 | 1.94 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.63 | 3.40 | 4,630 | 1.000 | 2.04 | 2.95 |
| none | 8 | Engine-1 (async) exact (FP32) | 15.02 | 22.90 | 523 | 1.000 | 3.31 | 5.84 |
| none | 8 | System-X (async) (mmap, coal) | 2.57 | 3.27 | 3,081 | 1.000 | 2.83 | 2.93 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 2,559 | 7685 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 2.08 | 3.36 | 4.33 | 4.08 | 4.4 | 8.3 | 11 | 0 | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 19 | 66 / 3.2 | none (in-memory; save writes a snapshot) | 501.44 | 227.27 | 348.75 | 525.59 | 536.4 | 536.8 | 537 | 61 | — | 0/0 |
| MemStore Engine-7 | 74 | 229 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 128.14 | 86.57 | 35.39 | 58.79 | 375.6 | 147.5 | 671 | 181 | — | 0/0 |
| System-X (MemStore) (batched) | 8,853 | 26566 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.86 | 0.58 | 0.75 | 0.77 | 1.5 | 2.3 | 109 | 16 | 4 | 0/0 |
| System-X (MemStore) (every_op) | 1,874 | 5630 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.37 | 7.27 | 8.39 | 8.35 | 0.6 | 10.9 | 47 | 0 | 1 | 0/0 |
| System-X (MemStore) (group_commit) | 5,708 | 17131 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.40 | 2.03 | 2.08 | 2.26 | 0.8 | 4.6 | 110 | 8 | 3 | 0/0 |
| System-X (MemStore) (none) | 8,305 | 24922 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 1.04 | 0.52 | 0.72 | 0.79 | 1.6 | 1.4 | 105 | 15 | 4 | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 0.942 | 1.093 | 1,050 | 1.000 |
| 10,000 | MemStore Engine-7 | 24.692 | 25.570 | 41 | 0.975 |
| 10,000 | System-X (MemStore) | 0.186 | 0.235 | 5,352 | 1.000 |
| 50,000 | MemStore Engine-1 | 4.309 | 11.934 | 201 | 1.000 |
| 50,000 | MemStore Engine-7 | 117.463 | 196.769 | 8 | 1.000 |
| 50,000 | System-X (MemStore) | 0.446 | 0.695 | 2,162 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 383.57 | 77.99 | 0.780 | 4.92x | 1.000 |
| MemStore Engine-7 | 11615.91 | 11739.50 | 117.395 | 0.99x | 1.000 |
| System-X (MemStore) | 44.79 | 8.22 | 0.082 | 5.45x | 0.990 |

## Machine-C (x86_64, 4 cores, 29 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.39 | 0.220 | 0.299 | 4,511 | 1.00 | 0.9940 | 0.960 | 0.960 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 307.2 | 0.14 | 18.015 | 18.647 | 56 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.12 | 2.999 | 3.030 | 333 | 1.02 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.15 | 0.175 | 0.232 | 5,697 | 1.01 | 0.9930 | 0.950 | 0.950 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 307.2 | 0.49 | 1.232 | 4.120 | 729 | 1.00 | 0.9960 | 0.960 | 0.960 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 76.8 | 0.48 | 0.513 | 1.046 | 1,869 | 1.01 | 0.9780 | 0.670 | 0.780 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.35 | 2.258 | 2.567 | 441 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.97 | 2.262 | 2.784 | 438 | 1.01 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 259.18 | 0.703 | 0.824 | 1,450 | 1.02 | 0.9935 | 0.960 | 0.955 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 3072.0 | 1.31 | 192.864 | 201.715 | 5 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.33 | 108.862 | 111.549 | 9 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 179.69 | 0.332 | 0.457 | 3,009 | 1.03 | 0.9885 | 0.930 | 0.925 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 3072.0 | 6.62 | 13.470 | 36.890 | 65 | 1.00 | 0.9925 | 0.935 | 0.925 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 768.0 | 6.84 | 3.757 | 9.282 | 241 | 1.01 | 0.9725 | 0.660 | 0.745 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 880.0 | 14.25 | 74.018 | 76.605 | 13 | 1.00 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 195.69 | 3.123 | 3.546 | 325 | 1.00 | 0.9985 | 0.985 | 0.980 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 768.0 | 16.72 | 0.378 | 0.483 | 2,701 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 1T | 614.4 | 0.28 | 37.259 | 38.126 | 27 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.26 | 10.408 | 11.115 | 96 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.55 | 0.344 | 0.438 | 2,957 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 614.4 | 0.90 | 2.189 | 7.223 | 401 | 1.00 | 0.9970 | 0.970 | 0.970 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 153.6 | 0.90 | 0.829 | 1.603 | 1,165 | 1.01 | 0.9880 | 0.830 | 0.880 | No (Prob) |
| System-X VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.77 | 8.546 | 9.481 | 116 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 1T | 174.4 | 4.03 | 8.610 | 9.672 | 114 | 1.00 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 1T | 640.0 | 49.78 | 0.139 | 0.170 | 7,315 | 1.02 | 0.9906 | 0.920 | 0.916 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 1T | 512.0 | 0.23 | 35.972 | 37.034 | 28 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Engine-3 SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.19 | 10.073 | 11.539 | 99 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| Engine-4 HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 57.47 | 0.117 | 0.148 | 8,618 | 1.01 | 0.9922 | 0.934 | 0.928 | No (heuristic) |
| Engine-5 IVF F32 all probes | 1T | 512.0 | 1.77 | 4.759 | 8.936 | 196 | 1.00 | 0.9978 | 0.988 | 0.978 | No (Prob) |
| Engine-5 IVF SQ8 all probes | 1T | 128.0 | 1.82 | 1.819 | 2.748 | 531 | 1.00 | 0.9688 | 0.696 | 0.698 | No (Prob) |
| System-X VerifiedStore (l2, mmap) | 1T | 160.0 | 3.00 | 10.297 | 11.202 | 97 | 1.00 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 3.312 | 4.167 | 3.377 | 296 | 1.00 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 3.145 | 3.463 | 3.153 | 317 | 1.00 | 0.980 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-3 Flat (exact FP32) | 1 | none | 193.501 | 201.851 | 194.066 | 5 | 1.00 | 1.000 | 0.996 |
| System-X VerifiedStore (mmap) | 1 | none | 74.071 | 76.887 | 74.286 | 13 | 1.00 | 0.992 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.036 | 0.045 | 27,321 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 1T | 0.034 | 0.045 | 28,671 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.011 | 0.016 | 88,767 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.158 | 0.180 | 6,210 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.160 | 0.183 | 6,105 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (1T) | 1T | 0.053 | 0.065 | 18,642 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.089 | 0.101 | 11,121 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 1T | 0.161 | 0.210 | 5,978 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.086 | 0.105 | 11,445 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 HNSW (efS=128, iterative) | srv | 0.647 | 0.800 | 1,535 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.686 | 0.808 | 1,452 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (1T) | 1T | 0.139 | 0.181 | 7,072 | 1.02 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.449 | 0.558 | 2,220 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 1T | 1.257 | 1.456 | 792 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 1T | 0.807 | 0.819 | 1,241 | 1.02 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 HNSW (efS=128, iterative) | srv | 2.836 | 5.971 | 328 | 1.03 | 0.993 | 0.950 | 0.940 |
| 10% | Engine-6 exact (FP32) | srv | 5.135 | 5.188 | 195 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (1T) | 1T | 0.442 | 0.480 | 2,261 | 1.01 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 1T | 0.508 | 0.713 | 1,972 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-1 Embedded exact (FP32) | 1T | 20.987 | 21.499 | 48 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 1T | 17.261 | 17.722 | 58 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 HNSW (efS=128, iterative) | srv | 2.508 | 3.421 | 398 | 1.01 | 0.999 | 0.990 | 0.990 |
| 100% | Engine-6 exact (FP32) | srv | 61.568 | 66.732 | 16 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (1T) | 1T | 2.284 | 2.824 | 430 | 1.02 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 384.0 | 7.52 | 0.236 | 0.318 | 4,181 | 2.62 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 307.2 | 0.14 | 9.707 | 11.489 | 102 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.53 | 0.744 | 1.028 | 1,300 | 3.45 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 88.0 | 1.10 | 0.757 | 1.051 | 1,276 | 3.38 | 1.0000 | 1.000 | 1.000 | Formal exact |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 158.84 | 0.709 | 1.316 | 1,408 | 3.59 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 3072.0 | 1.40 | 115.600 | 119.038 | 9 | 3.99 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 880.0 | 6.64 | 22.207 | 23.444 | 45 | 3.89 | 0.9995 | 0.990 | 1.000 | Formal exact |
| Engine-1 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 195.69 | 1.728 | 2.188 | 549 | 1.78 | 0.9990 | 0.990 | 0.985 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 768.0 | 14.86 | 0.473 | 0.595 | 2,142 | 2.47 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| Engine-3 IndexFlatIP (FP32) | 4T | 614.4 | 0.29 | 23.586 | 25.605 | 42 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| System-X VerifiedIndex (ord, mmap) | 4T | 174.4 | 1.16 | 3.117 | 4.061 | 322 | 3.73 | 1.0000 | 1.000 | 1.000 | Formal exact |
| System-X VerifiedStore (cosine, mmap) | 4T | 174.4 | 2.38 | 3.165 | 4.673 | 313 | 3.66 | 1.0000 | 1.000 | 1.000 | Formal exact |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 (rescore=3x) | 4T | 640.0 | 39.71 | 0.205 | 0.253 | 4,853 | 2.77 | 0.9978 | 0.988 | 0.976 | No (heuristic) |
| Engine-3 IndexFlatL2 (FP32) | 4T | 512.0 | 0.23 | 28.597 | 31.362 | 35 | 3.99 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| System-X VerifiedStore (l2, mmap) | 4T | 160.0 | 2.23 | 3.680 | 4.677 | 271 | 3.81 | 0.9998 | 0.998 | 1.000 | Formal exact |

Engine-1 HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.209 | 0.385 | 0.233 | 4,289 | 3.06 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 1 | none | 0.403 | 0.740 | 0.439 | 2,279 | 3.31 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 0.914 | 1.058 | 0.919 | 1,088 | 1.44 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 1.273 | 1.445 | 1.281 | 781 | 1.59 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 | none | 3.312 | 4.125 | 3.330 | 300 | 0.99 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 0.951 | 1.677 | 1.036 | 965 | 3.10 | 0.980 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 19.211 | 23.014 | 0.076 | 13,084 | 3.14 | 1.000 | 0.992 |
| Engine-1 Embedded exact (FP32) | 256 | native | 39.388 | 41.799 | 0.155 | 6,449 | 3.57 | 1.000 | 0.992 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 119.717 | 126.982 | 0.471 | 2,125 | 1.32 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 116.422 | 164.968 | 0.500 | 2,000 | 1.69 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 256 | native | 227.907 | 227.968 | 0.890 | 1,124 | 3.86 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 256 | native | 49.840 | 50.831 | 0.195 | 5,137 | 3.99 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 105.517 | 107.359 | 0.408 | 2,450 | 2.95 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 256 | native | 18.312 | 55.860 | 0.080 | 12,480 | 2.63 | 0.980 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.762 | 3.542 | 0.470 | 2,128 | 2.89 | 1.000 | 0.992 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 2.447 | 4.716 | 0.645 | 1,550 | 3.21 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 3.400 | 4.111 | 0.906 | 1,104 | 3.79 | 1.000 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 3.393 | 4.147 | 0.909 | 1,100 | 3.78 | 1.000 | 0.992 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.783 | 1.129 | 0.198 | 5,039 | 3.94 | 0.027 | 0.027 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.388 | 3.294 | 0.417 | 2,399 | 2.84 | 1.000 | 0.992 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 3.180 | 6.042 | 0.806 | 1,241 | 3.67 | 0.980 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 3.344 | 3.847 | 0.859 | 1,164 | 3.78 | 0.980 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 1 | none | 0.698 | 1.377 | 0.719 | 1,391 | 3.53 | 0.980 | 0.977 |
| Engine-1 Embedded exact (FP32) | 1 | none | 62.542 | 68.650 | 63.159 | 16 | 3.92 | 0.996 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 | none | 1.802 | 2.066 | 1.760 | 568 | 1.75 | 0.988 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 | none | 85.587 | 92.294 | 86.532 | 12 | 2.89 | 1.000 | 0.996 |
| Engine-3 Flat (exact FP32) | 1 | none | 104.617 | 107.942 | 104.461 | 10 | 3.99 | 0.996 | 0.992 |
| System-X VerifiedStore (mmap) | 1 | none | 19.931 | 21.022 | 19.979 | 50 | 3.88 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 Embedded HNSW+INT8 3x | 256 | native | 162.018 | 164.167 | 0.633 | 1,581 | 3.84 | 0.980 | 0.977 |
| Engine-1 Embedded exact (FP32) | 256 | native | 3569.436 | 3569.436 | 13.943 | 72 | 3.97 | 0.996 | 0.996 |
| Engine-1 HNSW+INT8 3x (gRPC) | 256 | native | 243.609 | 286.470 | 0.991 | 1,009 | 2.74 | 0.988 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 256 | native | 4607.784 | 4607.784 | 17.999 | 56 | 2.90 | 1.000 | 0.996 |
| Engine-3 Flat (exact FP32) | 256 | native | 2338.086 | 2338.086 | 9.133 | 109 | 3.98 | 0.996 | 0.992 |
| Engine-3 HNSW efS128 | 256 | native | 50.262 | 52.678 | 0.197 | 5,079 | 3.95 | 0.910 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 256 | thread_pool | 26.284 | 27.923 | 0.103 | 9,717 | 3.66 | 0.926 | 0.922 |
| System-X VerifiedStore (mmap) | 256 | native | 674.362 | 674.362 | 2.634 | 380 | 3.93 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Batch p99 ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine-1 HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 3.430 | 6.801 | 0.901 | 1,110 | 3.50 | 0.988 | 0.984 |
| Engine-1 exact (FP32, gRPC) | 1 x4 callers | none | 251.995 | 318.004 | 63.078 | 16 | 3.98 | 1.000 | 0.996 |
| Engine-3 Flat (exact FP32) | 1 x4 callers | none | 410.005 | 452.773 | 100.316 | 10 | 3.99 | 0.996 | 0.992 |
| Engine-3 Flat (exact FP32), threads=1 | 1 x4 callers | none | 212.635 | 213.957 | 52.884 | 19 | 3.98 | 1.000 | 0.996 |
| Engine-3 HNSW efS128 | 1 x4 callers | none | 0.769 | 1.121 | 0.197 | 5,078 | 3.91 | 0.910 | 0.906 |
| Engine-4 HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.367 | 0.508 | 0.095 | 10,545 | 3.85 | 0.926 | 0.922 |
| System-X VerifiedStore (mmap) | 1 x4 callers | none | 58.960 | 334.425 | 19.657 | 51 | 3.94 | 0.992 | 1.000 |
| System-X VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 80.151 | 81.238 | 20.097 | 50 | 3.95 | 0.992 | 1.000 |

Not timed with callers: Engine-1 Embedded and Engine-5. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Engine-1 HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.046 | 0.080 | 20,069 | 2.15 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-1 Embedded exact (FP32) | 4T | 0.042 | 0.071 | 22,092 | 2.04 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.011 | 0.017 | 88,461 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Engine-6 exact (FP32) | srv | 0.126 | 0.164 | 7,740 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | System-X VerifiedStore (4T) | 4T | 0.053 | 0.071 | 18,344 | 1.00 | 1.000 | 1.000 | 1.000 |
| 1% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.072 | 0.111 | 12,914 | 2.26 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-1 Embedded exact (FP32) | 4T | 0.098 | 0.127 | 9,915 | 2.16 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.086 | 0.098 | 11,489 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | Engine-6 exact (FP32) | srv | 0.564 | 0.703 | 1,762 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | System-X VerifiedStore (4T) | 4T | 0.141 | 0.165 | 7,054 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.366 | 0.452 | 2,724 | 2.03 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-1 Embedded exact (FP32) | 4T | 0.666 | 0.707 | 1,489 | 2.01 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-3 IndexFlatIP + IDSelector | 4T | 0.814 | 0.818 | 1,231 | 1.04 | 1.000 | 1.000 | 0.990 |
| 10% | Engine-6 exact (FP32) | srv | 4.881 | 4.926 | 205 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | System-X VerifiedStore (4T) | 4T | 0.289 | 0.358 | 3,457 | 1.93 | 0.999 | 0.990 | 1.000 |
| 100% | Engine-1 Embedded HNSW+INT8 (3x) | 4T | 0.449 | 0.610 | 2,199 | 2.63 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-1 Embedded exact (FP32) | 4T | 10.338 | 10.798 | 97 | 2.05 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-3 IndexFlatIP + IDSelector | 4T | 9.706 | 11.834 | 102 | 3.99 | 1.000 | 1.000 | 1.000 |
| 100% | Engine-6 exact (FP32) | srv | 22.530 | 27.280 | 44 | 3.77 | 1.000 | 1.000 | 1.000 |
| 100% | System-X VerifiedStore (4T) | 4T | 0.756 | 1.019 | 1,270 | 3.33 | 1.000 | 1.000 | 1.000 |

Engine-1 HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | Engine-4_mmap | 33.30 | 31.1–34.7 (n=3) | 55.61 | 21.5 | 645.5 | 645.5 | 46.3 | 620.7 | 100.0 | warm page cache |
| 100k_1536d | Engine-4_ram | 35.14 | 33.9–41.4 (n=3) | 2649.72 | 646.7 | 28.9 | 28.9 | 50.4 | 625.2 | 100.0 | warm page cache |
| 100k_1536d | System-X_index_mmap | 61.89 | 61.8–62.4 (n=3) | 6.18 | 175.2 | 34.3 | 309.9 | 177.2 | 308.0 | 100.0 | warm page cache |
| 100k_1536d | System-X_store_mmap | 73.00 | 72.9–79.9 (n=3) | 3.55 | 184.6 | 25.4 | 294.9 | 187.6 | 291.9 | 100.0 | warm page cache |
| 100k_1536d | faiss_mmap | 20.53 | 20.4–21.0 (n=3) | 51.45 | 7.9 | 623.4 | 623.4 | 15.4 | 615.9 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 345.65 | 339.9–348.9 (n=3) | 23.16 | 622.3 | 8.9 | 8.9 | 629.7 | 1.6 | 100.0 | warm page cache |
| 100k_384d | Engine-4_mmap | 29.19 | 28.4–32.0 (n=3) | 12.83 | 21.5 | 184.4 | 184.4 | 46.2 | 159.6 | 100.0 | warm page cache |
| 100k_384d | Engine-4_ram | 32.72 | 32.0–33.8 (n=3) | 1578.03 | 180.5 | 28.9 | 28.9 | 47.6 | 161.8 | 100.0 | warm page cache |
| 100k_384d | System-X_index_mmap | 19.35 | 18.9–19.4 (n=3) | 1.94 | 45.7 | 70.0 | 79.7 | 47.6 | 77.8 | 100.0 | warm page cache |
| 100k_384d | System-X_store_mmap | 32.59 | 32.2–34.9 (n=3) | 3.79 | 55.1 | 50.4 | 81.1 | 58.0 | 78.2 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 20.62 | 20.6–20.7 (n=3) | 15.75 | 7.9 | 162.6 | 162.6 | 15.4 | 155.1 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 101.68 | 99.7–111.3 (n=3) | 6.28 | 161.5 | 8.9 | 8.9 | 168.9 | 1.6 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_mmap | 52.22 | 50.9–53.4 (n=3) | 52.34 | 47.8 | 567.3 | 567.3 | 89.3 | 525.8 | 100.0 | warm page cache |
| 1M_128d_sift | Engine-4_ram | 62.47 | 60.4–64.4 (n=3) | 13897.66 | 600.7 | 28.9 | 28.9 | 87.4 | 542.2 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_index_mmap | 66.11 | 65.5–68.9 (n=3) | 4.84 | 161.0 | 61.6 | 258.8 | 162.8 | 256.9 | 100.0 | warm page cache |
| 1M_128d_sift | System-X_store_mmap | 188.91 | 187.8–194.6 (n=3) | 4.48 | 250.3 | 64.2 | 269.3 | 253.2 | 266.4 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 20.82 | 20.5–21.4 (n=3) | 53.59 | 11.9 | 521.0 | 521.0 | 15.4 | 517.5 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 290.30 | 290.0–290.8 (n=3) | 28.13 | 523.9 | 9.0 | 9.0 | 527.3 | 5.6 | 100.0 | warm page cache |

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| System-X (batched) | 93.6 | 2.138 | 0.289 | 0.014 | 0.014 | 0.003 |
| System-X (every_op) | 93.3 | 4.467 | 0.286 | 0.984 | 0.946 | 0.905 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| Engine-1 delete (gRPC) | 1.09 | 3.64 | 654.5 |
| Engine-3 HNSW delete (full rebuild) | 1039.20 | 1039.20 | — |
| Engine-3 IndexIDMap2(FlatIP) delete | 3.70 | 6.12 | 264.4 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.409 | 95.0 | 0.894 | 0.932 | 0.964 | 0.997 | 2.590 | 4.066 |
| every_op | 2.279 | 94.0 | 0.886 | 2.833 | 0.958 | 1.043 | 2.449 | 3.691 |
| group_commit | 1.438 | 97.4 | 0.875 | 3.101 | 0.953 | 0.982 | 8.228 | 8.451 |

#### Certificate Pruning Histogram

| Dataset | Sure Winners | Boundary | Reads Mean | Reads p95 | Reads Max | Pruning |
| --- | --- | --- | --- | --- | --- | --- |
| arxiv_100k_768d | 2.60 | 35.53 | 38.13 | 62.0 | 70 | 99.96% |
| dbpedia_100k_1536d | 5.66 | 12.33 | 17.99 | 25.0 | 35 | 99.98% |
| nfcorpus_384d | 3.32 | 30.61 | 33.93 | 59.9 | 66 | 99.07% |
| scifact_384d | 3.26 | 31.79 | 35.05 | 60.1 | 69 | 99.32% |

#### Sparse & Hybrid (RRF)

| Dataset | Mode | Engine | Threads | Build s | p50 ms | p99 ms | ExSet | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fiqa | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 5.71 | 0.680 | 0.966 | 0.843 | 0.4035 |
| fiqa | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 5.71 | 3.518 | 4.216 | 0.978 | 0.4067 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 1T | 2.35 | 1.378 | 1.637 | 0.989 | 0.4060 |
| fiqa | hybrid | System-X dense + sparse + rrf_fuse | 4T | 2.35 | 0.849 | 1.078 | 0.989 | 0.4060 |
| fiqa | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 5.71 | 0.434 | 0.675 | 1.000 | 0.3478 |
| fiqa | sparse | System-X search_sparse (exact int) | 1T | 2.35 | 0.315 | 0.507 | 0.992 | 0.3478 |
| scifact | hybrid | Engine-1 Embedded RRF (dense HNSW+INT8 3x) | 4T | 0.57 | 0.230 | 0.281 | 0.987 | 0.7195 |
| scifact | hybrid | Engine-1 Embedded RRF (dense exact FP32) | 4T | 0.57 | 0.393 | 0.439 | 0.987 | 0.7218 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 1T | 0.25 | 0.291 | 0.352 | 0.997 | 0.7216 |
| scifact | hybrid | System-X dense + sparse + rrf_fuse | 4T | 0.25 | 0.287 | 0.351 | 0.997 | 0.7216 |
| scifact | sparse | Engine-1 Embedded sparse (inverted index) | 4T | 0.57 | 0.078 | 0.133 | 1.000 | 0.7024 |
| scifact | sparse | System-X search_sparse (exact int) | 1T | 0.25 | 0.051 | 0.088 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.27 | 0.35 | 3,698 | 1.000 | 1.19 | 1.31 |
| 1% | 1 | Engine-1 (async) exact (FP32) | 0.43 | 0.71 | 2,295 | 1.000 | 1.44 | 1.52 |
| 1% | 1 | System-X (async) (mmap, coal) | 0.32 | 0.42 | 3,053 | 1.000 | 1.27 | 1.30 |
| 1% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 0.50 | 1.11 | 14,775 | 1.000 | 1.42 | 1.93 |
| 1% | 8 | Engine-1 (async) exact (FP32) | 0.78 | 1.76 | 9,487 | 1.000 | 1.54 | 2.49 |
| 1% | 8 | System-X (async) (mmap, coal) | 0.74 | 1.45 | 10,530 | 1.000 | 1.92 | 2.10 |
| 10% | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.58 | 0.71 | 1,721 | 1.000 | 1.50 | 1.60 |
| 10% | 1 | Engine-1 (async) exact (FP32) | 2.50 | 4.00 | 374 | 1.000 | 1.90 | 2.00 |
| 10% | 1 | System-X (async) (mmap, coal) | 0.36 | 0.49 | 2,693 | 0.990 | 1.23 | 1.56 |
| 10% | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.15 | 2.49 | 6,506 | 1.000 | 1.70 | 3.03 |
| 10% | 8 | Engine-1 (async) exact (FP32) | 5.22 | 9.79 | 1,474 | 1.000 | 3.29 | 4.69 |
| 10% | 8 | System-X (async) (mmap, coal) | 1.23 | 2.64 | 6,275 | 0.990 | 1.91 | 2.32 |
| none | 1 | Engine-1 (async) HNSW+INT8 (3x) | 0.58 | 0.75 | 1,717 | 0.990 | 1.49 | 1.66 |
| none | 1 | Engine-1 (async) exact (FP32) | 24.66 | 26.03 | 40 | 1.000 | 1.64 | 1.94 |
| none | 1 | System-X (async) (mmap, coal) | 0.80 | 1.00 | 1,236 | 1.000 | 1.60 | 2.42 |
| none | 8 | Engine-1 (async) HNSW+INT8 (3x) | 1.27 | 2.80 | 5,919 | 0.990 | 1.81 | 3.56 |
| none | 8 | Engine-1 (async) exact (FP32) | 52.99 | 80.30 | 151 | 1.000 | 3.12 | 4.42 |
| none | 8 | System-X (async) (mmap, coal) | 2.81 | 4.45 | 2,786 | 1.000 | 2.21 | 7.63 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 (server) | 1,566 | 4701 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.52 | 1.97 | 3.22 | 3.04 | 5.5 | 12.7 | 16 | 0 | — | 0/0 |
| MemStore Engine-3 (mutex O(N) rebuild) | 23 | 73 / 3.2 | none (in-memory; save writes a snapshot) | 72.54 | 64.19 | 272.70 | 76.56 | 569.0 | 470.6 | 569 | 49 | — | 0/0 |
| MemStore Engine-7 | 104 | 316 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 45.57 | 33.76 | 22.61 | 9.75 | 126.6 | 64.1 | 171 | 81 | — | 0/0 |
| System-X (MemStore) (batched) | 7,420 | 22263 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.62 | 0.30 | 0.26 | 0.30 | 1.0 | 1.9 | 115 | 4 | 3 | 0/0 |
| System-X (MemStore) (every_op) | 1,941 | 5828 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.35 | 2.90 | 3.97 | 3.96 | 0.5 | 6.3 | 46 | 0 | 1 | 0/0 |
| System-X (MemStore) (group_commit) | 3,124 | 9376 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.50 | 1.56 | 2.29 | 1.43 | 0.9 | 3.8 | 109 | 4 | 2 | 0/0 |
| System-X (MemStore) (none) | 6,724 | 20176 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.76 | 0.30 | 0.23 | 0.29 | 1.2 | 0.4 | 118 | 4 | 3 | 0/0 |

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | MemStore Engine-1 | 1.323 | 4.029 | 585 | 1.000 |
| 10,000 | MemStore Engine-7 | 19.211 | 20.594 | 52 | 0.975 |
| 10,000 | System-X (MemStore) | 0.230 | 0.310 | 4,258 | 1.000 |
| 50,000 | MemStore Engine-1 | 2.721 | 7.164 | 321 | 1.000 |
| 50,000 | MemStore Engine-7 | 108.632 | 149.456 | 9 | 1.000 |
| 50,000 | System-X (MemStore) | 0.676 | 1.074 | 1,447 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| MemStore Engine-1 | 253.83 | 68.16 | 0.682 | 3.72x | 1.000 |
| MemStore Engine-7 | 10752.72 | 10768.16 | 107.682 | 1.00x | 1.000 |
| System-X (MemStore) | 67.85 | 9.52 | 0.095 | 7.12x | 0.990 |
