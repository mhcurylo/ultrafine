# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `none`
- **Run selection:** latest run (`2026-12-28T0330Z-x86-c4-b91602fe8b`) and runs with its commit `b91602fe8b` and version `0.5.0-rc.1`
- **Runs ingested:** 3

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AMD EPYC 9B45 (4c, x86_64) | x86_64 | AMD EPYC 9B45 | 4 | 30 GB | Linux 7.0 | L2 4 MiB (4 instances), L3 32 MiB (1 instance) | R1@b91602fe8b | Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4d-standard-8 (EPYC 9B45, 4 cores, SMT off), europe-west4-a. Passes t = 4, 1. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. - FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`. |
| Neoverse-V2 (8c, aarch64) | aarch64 | Neoverse-V2 | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R2@b91602fe8b | Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4a-standard-8 (Axion, Neoverse V2, 8 cores), europe-west1-b. Passes t = 8, 4, 1. - 0 `!! FAILED` steps; 14/14 `[cores] budget ... -> ok` lines. - FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`. |
| INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz (4c, x86_64) | x86_64 | INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz | 4 | 29 GB | Linux 7.0 | L2 8 MiB (4 instances), L3 260 MiB (1 instance) | R3@b91602fe8b | Fleet `rc050`, published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, c4-standard-8 (Xeon Platinum 8581C, 4 cores, SMT off), europe-west4-a. Passes t = 4, 1. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. - FAISS Flat evaluates its filter over a numpy column inside the timer. Its filtered cells cannot be compared with runs before `3d20914`. |

## AMD EPYC 9B45 (4c, x86_64) (x86_64, 4 cores, 30 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.09 | 8.756 | 8.971 | 114 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 3.025 | 3.094 | 330 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.34 | 1.159 | 3.080 | 793 | 1.01 | 0.9960 | 0.960 | 0.960 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.33 | 0.446 | 1.110 | 2,040 | 1.00 | 0.9780 | 0.780 | 0.780 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 7.42 | 0.198 | 0.245 | 5,007 | 0.99 | 0.9930 | 0.940 | 0.940 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 0.76 | 1.769 | 1.862 | 564 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 9.92 | 0.161 | 0.205 | 6,149 | 0.99 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.83 | 68.587 | 69.680 | 15 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.72 | 27.982 | 29.585 | 36 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 4.95 | 8.915 | 17.504 | 106 | 1.00 | 0.9935 | 0.945 | 0.935 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 4.99 | 5.068 | 8.872 | 189 | 1.00 | 0.9730 | 0.745 | 0.750 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 204.67 | 0.497 | 0.602 | 2,042 | 1.01 | 0.9925 | 0.950 | 0.945 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 880.0 | 9.05 | 18.908 | 19.247 | 53 | 1.00 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 177.74 | 0.209 | 0.311 | 4,738 | 0.99 | 0.9885 | 0.930 | 0.925 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 178.26 | 2.257 | 2.997 | 427 | 1.00 | 0.9960 | 0.970 | 0.960 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.16 | 14.063 | 14.240 | 71 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.15 | 6.094 | 6.426 | 166 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 0.62 | 2.075 | 4.539 | 455 | 1.01 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.60 | 0.786 | 1.782 | 1,190 | 1.01 | 0.9880 | 0.880 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 15.76 | 0.408 | 0.517 | 2,507 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 1.53 | 3.552 | 3.682 | 281 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.49 | 0.256 | 0.320 | 3,974 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.13 | 13.046 | 13.400 | 76 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.13 | 5.217 | 5.329 | 191 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 1.29 | 5.302 | 6.947 | 184 | 1.00 | 0.9978 | 0.988 | 0.978 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 1.28 | 2.261 | 3.275 | 435 | 1.00 | 0.9688 | 0.696 | 0.698 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 45.40 | 0.156 | 0.182 | 6,515 | 1.01 | 0.9906 | 0.924 | 0.918 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 1.63 | 3.012 | 3.375 | 330 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 55.83 | 0.121 | 0.143 | 8,444 | 0.99 | 0.9918 | 0.932 | 0.926 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.799 | 768 | 0.942 | 1.475 | 0.803 | 1,245 | 1.02 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.256 | 2,048 | 0.276 | 0.507 | 0.256 | 3,909 | 1.02 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 83.775 | 256 | 86.841 | 87.512 | 83.821 | 12 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 19.446 | 256 | 22.151 | 22.853 | 19.561 | 51 | 1.00 | 0.996 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 1T | 0.029 | 0.035 | 34,396 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.029 | 0.036 | 34,388 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.027 | 0.034 | 36,719 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.126 | 0.145 | 7,774 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.124 | 0.143 | 7,912 | 0.98 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.016 | 0.022 | 62,354 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 1T | 0.083 | 0.090 | 11,992 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.073 | 0.081 | 13,584 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.103 | 0.111 | 9,830 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.435 | 0.456 | 2,291 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.465 | 0.491 | 2,143 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.053 | 0.061 | 18,717 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 1T | 0.723 | 0.797 | 1,380 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.334 | 0.413 | 2,987 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 1T | 1.123 | 1.220 | 887 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 2.697 | 5.375 | 347 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | pgvector exact (FP32) | srv | 5.961 | 7.299 | 166 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.197 | 0.211 | 5,063 | 1.01 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 1T | 7.056 | 7.187 | 142 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.438 | 0.501 | 2,313 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 7.586 | 7.785 | 132 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 2.307 | 3.278 | 429 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 50.579 | 51.096 | 20 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 1.752 | 1.856 | 570 | 1.00 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

> **Warning: poor scaling on this machine.** From 1 to 4 threads these exact scans gain less than 1.2x for one query, with their threads busy. Compare engines within this table, not with other machines or runs.
>
> - arxiv_1m_768d, FAISS IndexFlatIP (FP32): 68.587 -> 70.337 ms (0.98x, 3.99 active cores)
> - arxiv_1m_768d, ultrafine VerifiedStore (cosine, mmap): 18.908 -> 16.512 ms (1.15x, 3.95 active cores)
> - dbpedia_100k_1536d, FAISS IndexFlatIP (FP32): 14.063 -> 14.351 ms (0.98x, 4.00 active cores)
> - sift_1m_128d_l2, FAISS IndexFlatL2 (FP32): 13.046 -> 20.149 ms (0.65x, 3.98 active cores)
> - sift_1m_128d_l2, ultrafine VerifiedStore (l2, mmap): 3.012 -> 2.518 ms (1.20x, 3.89 active cores)

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.09 | 7.081 | 8.833 | 140 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 6.15 | 0.207 | 0.265 | 4,761 | 2.95 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.66 | 1.281 | 1.588 | 767 | 3.75 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.83 | 70.337 | 74.227 | 14 | 3.99 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 137.28 | 0.660 | 1.093 | 1,511 | 3.63 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 880.0 | 8.25 | 16.512 | 16.865 | 60 | 3.95 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 178.26 | 1.225 | 1.494 | 831 | 1.95 | 0.9965 | 0.970 | 0.965 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.17 | 14.351 | 15.465 | 69 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 13.07 | 0.457 | 0.577 | 2,227 | 2.83 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.34 | 2.941 | 3.228 | 338 | 3.87 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.13 | 20.149 | 22.298 | 49 | 3.98 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 35.32 | 0.161 | 0.191 | 6,287 | 3.10 | 0.9970 | 0.982 | 0.970 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 1.57 | 2.518 | 2.739 | 395 | 3.89 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 0.802 | 768 | 0.965 | 1.506 | 0.824 | 1,214 | 0.99 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.110 | 4,096 | 0.213 | 0.415 | 0.122 | 8,226 | 3.30 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.438 | 1,024 | 0.666 | 1.046 | 0.451 | 2,217 | 3.38 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.471 | 1,024 | 0.608 | 1.340 | 0.480 | 2,084 | 1.53 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.068 | 512 | 1.313 | 2.580 | 1.073 | 932 | 1.74 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.157 | 3,072 | 0.203 | 1.971 | 0.167 | 5,986 | 2.14 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 5.321 | 96 | — | 7.293 | 0.669 | 1,495 | 4.00 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 75.651 | 7 | — | 78.194 | 0.297 | 3,366 | 3.98 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.909 | 384 | 2.264 | 3.596 | 0.239 | 4,193 | 4.01 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 55.050 | 12 | — | 56.122 | 0.215 | 4,651 | 3.98 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.590 | 640 | 1.118 | 2.388 | 0.088 | 11,384 | 2.89 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 16.960 | 28 | — | 20.264 | 0.068 | 14,727 | 3.14 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 1.273 | 352 | 2.422 | 3.080 | 0.173 | 5,792 | 3.28 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 33.666 | 14 | — | 37.083 | 0.134 | 7,484 | 3.50 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.034 | 256 | 3.507 | 3.916 | 0.380 | 2,631 | 1.37 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 87.075 | 8 | — | 91.465 | 0.338 | 2,959 | 1.35 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 8 | native | 4.238 | 128 | 4.701 | 5.370 | 0.524 | 1,908 | 1.57 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 99.666 | 5 | — | 101.388 | 0.391 | 2,559 | 1.80 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.316 | 1,408 | 0.452 | 2.099 | 0.044 | 22,569 | 2.56 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 6.785 | 72 | — | 8.819 | 0.027 | 36,517 | 2.91 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.746 | 384 | 2.593 | 2.921 | 0.236 | 4,243 | 3.32 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 59.720 | 12 | — | 62.769 | 0.234 | 4,268 | 3.21 | 1.000 | 0.992 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 1.251 | 10,240 | 1.431 | 4.255 | 0.315 | 3,174 | 3.76 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 1.254 | 10,240 | 1.405 | 4.838 | 0.316 | 3,169 | 3.76 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.900 | 16,384 | 1.342 | 3.652 | 0.228 | 4,386 | 3.95 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.067 | 12,288 | 2.236 | 3.716 | 0.285 | 3,510 | 2.78 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 2.452 | 5,120 | 4.820 | 6.236 | 0.649 | 1,542 | 3.13 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.334 | 33,792 | 0.720 | 2.331 | 0.090 | 11,081 | 3.40 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 0.265 | 45,056 | 0.374 | 3.281 | 0.068 | 14,749 | 3.90 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.781 | 16,384 | 1.950 | 3.464 | 0.224 | 4,462 | 3.27 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 70.108 | 256 | 73.529 | 75.389 | 70.384 | 14 | 3.99 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.655 | 1,024 | 1.112 | 1.980 | 0.658 | 1,519 | 3.70 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 1 | none | 57.441 | 256 | 58.563 | 60.235 | 57.559 | 17 | 3.96 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.219 | 1,024 | 1.458 | 2.406 | 1.193 | 838 | 1.96 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 1 | none | 61.042 | 256 | 62.002 | 84.767 | 61.190 | 16 | 3.30 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 16.470 | 256 | 17.141 | 18.264 | 16.492 | 61 | 3.96 | 0.996 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 101.711 | 32 | — | 103.435 | 12.735 | 79 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 1881.531 | 1 | — | 1881.531 | 7.350 | 136 | 3.98 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.814 | 384 | 3.383 | 4.652 | 0.233 | 4,296 | 3.94 | 0.910 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 54.389 | 12 | — | 55.518 | 0.212 | 4,713 | 3.94 | 0.910 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 5.480 | 128 | 6.129 | 6.895 | 0.680 | 1,471 | 3.59 | 0.980 | 0.977 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 169.391 | 4 | — | 171.176 | 0.661 | 1,513 | 3.64 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 8 | native | 95.388 | 32 | — | 98.967 | 11.951 | 84 | 3.96 | 0.996 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 2675.550 | 1 | — | 2675.550 | 10.451 | 96 | 3.96 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 8.817 | 128 | 10.015 | 10.212 | 1.092 | 916 | 2.24 | 0.973 | 0.969 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 227.647 | 4 | — | 230.708 | 0.891 | 1,123 | 2.93 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 8 | native | 111.999 | 32 | — | 116.970 | 14.088 | 71 | 3.12 | 1.000 | 0.996 |
| Qdrant exact (FP32, gRPC) | 256 | native | 3146.300 | 1 | — | 3146.300 | 12.290 | 81 | 3.15 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 8 | native | 19.301 | 32 | — | 20.784 | 2.419 | 413 | 3.94 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 207.749 | 3 | — | 210.972 | 0.813 | 1,230 | 3.92 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.738 | 768 | 1.086 | 1.810 | 0.094 | 10,637 | 3.30 | 0.926 | 0.922 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 21.273 | 24 | — | 23.082 | 0.084 | 11,907 | 3.71 | 0.926 | 0.922 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 285.254 | 1,024 | 321.731 | 339.981 | 71.097 | 14 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 120.716 | 1,024 | 174.203 | 178.315 | 31.214 | 32 | 3.94 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.823 | 16,384 | 1.233 | 8.776 | 0.209 | 4,774 | 3.95 | 0.910 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.374 | 6,144 | 5.443 | 8.516 | 0.767 | 1,304 | 3.40 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 228.987 | 1,024 | 301.931 | 351.019 | 57.227 | 17 | 3.98 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 49.518 | 1,024 | 282.488 | 494.585 | 16.340 | 61 | 3.96 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 32.290 | 1,024 | 39.037 | 42.522 | 8.216 | 122 | 3.78 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.306 | 40,960 | 0.451 | 3.384 | 0.078 | 12,832 | 3.93 | 0.926 | 0.922 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 4T | 0.029 | 0.035 | 34,263 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.034 | 0.044 | 29,661 | 2.51 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T | 0.030 | 0.041 | 33,058 | 2.49 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.094 | 0.102 | 10,587 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T | 0.016 | 0.022 | 63,139 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 4T | 0.083 | 0.089 | 12,010 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.050 | 0.060 | 19,347 | 2.65 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 4T | 0.063 | 0.072 | 15,745 | 2.73 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.399 | 0.410 | 2,496 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (4T) | 4T | 0.053 | 0.061 | 18,712 | 0.99 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 4T | 0.724 | 0.752 | 1,381 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.264 | 0.319 | 3,759 | 2.20 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 4T | 0.585 | 0.623 | 1,701 | 2.10 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 5.973 | 7.488 | 166 | 1.04 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (4T) | 4T | 0.128 | 0.164 | 7,486 | 2.10 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 4T | 7.080 | 8.375 | 141 | 4.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.413 | 0.505 | 2,409 | 2.79 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge exact (FP32) | 4T | 6.273 | 6.520 | 159 | 2.38 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 22.979 | 23.406 | 43 | 3.73 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T | 1.271 | 1.537 | 777 | 3.74 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 17.15 | 17.1–17.8 (n=3) | 29.13 | 8.5 | 631.0 | 631.0 | 22.4 | 617.0 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 201.28 | 200.8–202.3 (n=3) | 14.77 | 622.9 | 16.5 | 16.5 | 636.7 | 2.7 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 35.09 | 35.1–35.9 (n=3) | 4.30 | 184.8 | 25.8 | 295.2 | 188.2 | 291.9 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 26.29 | 24.6–28.2 (n=3) | 44.35 | 21.5 | 655.0 | 655.0 | 57.8 | 618.7 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 29.76 | 29.2–30.0 (n=3) | 2783.61 | 646.7 | 38.1 | 38.1 | 61.9 | 622.9 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 16.93 | 16.8–17.4 (n=3) | 9.34 | 8.3 | 170.2 | 170.2 | 22.4 | 156.0 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 64.47 | 63.9–65.2 (n=3) | 3.96 | 161.9 | 16.5 | 16.5 | 175.9 | 2.5 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 19.59 | 19.4–19.8 (n=3) | 1.51 | 55.3 | 50.7 | 81.5 | 58.5 | 78.2 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 24.47 | 24.3–28.5 (n=3) | 13.15 | 21.5 | 193.9 | 193.9 | 57.8 | 157.6 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 28.59 | 28.5–29.3 (n=3) | 1729.65 | 180.5 | 38.1 | 38.1 | 59.1 | 159.5 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 17.09 | 17.0–17.6 (n=3) | 33.61 | 11.8 | 528.8 | 528.8 | 22.4 | 518.2 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 173.80 | 168.5–175.6 (n=3) | 23.99 | 523.8 | 16.8 | 16.8 | 534.3 | 6.3 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 121.77 | 119.8–122.4 (n=3) | 3.48 | 250.9 | 64.5 | 269.6 | 254.0 | 266.6 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 41.13 | 40.0–42.7 (n=3) | 42.63 | 47.8 | 576.8 | 576.8 | 100.8 | 523.8 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 49.37 | 48.3–51.7 (n=3) | 15230.87 | 600.6 | 38.1 | 38.1 | 98.9 | 539.9 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 84.3 | 0.836 | 0.145 | 0.007 | 0.007 | 0.004 |
| ultrafine (every_op) | 86.8 | 0.772 | 0.134 | 1.089 | 1.063 | 1.025 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 916.98 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 3.37 | 3.65 | 295.8 |
| Qdrant 1.20 delete (gRPC) | 1.18 | 4.44 | 670.3 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.728 | 88.1 | 0.545 | 0.676 | 0.546 | 0.774 | 0.818 | 0.910 |
| every_op | 2.086 | 87.7 | 0.548 | 2.963 | 0.572 | 0.689 | 1.057 | 1.173 |
| group_commit | 2.431 | 89.7 | 0.497 | 2.001 | 0.506 | 0.606 | 0.753 | 0.767 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 4.84 | 0.612 | 0.848 | 0.858 | 0.4023 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 4.84 | 2.941 | 3.267 | 0.975 | 0.4059 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 1.85 | 0.993 | 1.301 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 1.85 | 0.695 | 0.934 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 4.84 | 0.393 | 0.610 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 1.85 | 0.291 | 0.473 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.53 | 0.175 | 0.207 | 0.987 | 0.7223 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.53 | 0.235 | 0.272 | 0.980 | 0.7232 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.19 | 0.167 | 0.209 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 0.19 | 0.167 | 0.210 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.53 | 0.061 | 0.105 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.19 | 0.046 | 0.077 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.12 | 0.17 | 7,823 | 1.000 | 1.10 | 1.71 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.16 | 0.28 | 5,864 | 1.000 | 1.19 | 1.23 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.05 | 0.08 | 17,680 | 1.000 | 1.11 | 1.11 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.30 | 0.70 | 24,459 | 1.000 | 1.30 | 1.57 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.41 | 0.93 | 18,020 | 1.000 | 1.29 | 1.62 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.16 | 0.31 | 47,006 | 1.000 | 1.87 | 2.03 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.39 | 0.49 | 2,538 | 1.000 | 1.35 | 1.50 |
| 10% | 1 | rig-qdrant exact (FP32) | 1.68 | 2.03 | 617 | 1.000 | 1.92 | 2.60 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.14 | 0.32 | 6,165 | 0.990 | 1.19 | 1.41 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.89 | 1.99 | 8,400 | 1.000 | 1.65 | 2.51 |
| 10% | 8 | rig-qdrant exact (FP32) | 3.90 | 7.98 | 1,972 | 1.000 | 3.44 | 5.94 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 0.53 | 1.16 | 14,105 | 0.990 | 1.91 | 2.18 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.45 | 0.55 | 2,214 | 0.980 | 1.38 | 1.51 |
| none | 1 | rig-qdrant exact (FP32) | 7.73 | 8.03 | 129 | 1.000 | 1.70 | 1.88 |
| none | 1 | rig-ultrafine (mmap, coal) | 1.28 | 1.62 | 774 | 1.000 | 2.05 | 2.84 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.06 | 2.39 | 7,086 | 0.980 | 1.88 | 2.55 |
| none | 8 | rig-qdrant exact (FP32) | 30.48 | 49.88 | 263 | 1.000 | 3.10 | 5.52 |
| none | 8 | rig-ultrafine (mmap, coal) | 2.94 | 4.31 | 2,769 | 1.000 | 2.36 | 2.66 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 119 | 114–121 (5) | 362 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 27.30 | 31.55 | 22.00 | 9.90 | 251.1 | 58.2 | 337 | 61 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 23 | 23–23 (5) | 72 / 3.2 | none (in-memory; save writes a snapshot) | 67.06 | 64.69 | 296.08 | 68.23 | 391.9 | 533.2 | 542 | 53 | — | 0/0 |
| Mem0 Qdrant (server) | 1,745 | 1,646–1,801 (5) | 5240 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 0.99 | 1.97 | 3.24 | 2.83 | 5.1 | 12.5 | 29 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 14,941 | 14,583–15,128 (5) | 40000 / 2.7 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.27 | 0.14 | 0.11 | 0.14 | 0.7 | 2.1 | 77 | 1 | 5 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,659 | 1,475–1,688 (5) | 4980 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.08 | 4.43 | 4.65 | 4.60 | 0.1 | 8.2 | 32 | 0 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 3,353 | 2,975–3,605 (5) | 10062 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.16 | 2.51 | 1.99 | 1.41 | 0.2 | 4.2 | 87 | 1 | 2 | 0/0 |
| UltrafineMem0VectorStore (none) | 11,173 | 11,045–12,377 (5) | 33524 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.48 | 0.09 | 0.08 | 0.09 | 1.2 | 0.3 | 79 | 1 | 5 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 18.620 | 19.362 | 54 | 1.000 |
| 10,000 | Mem0 Qdrant | 1.189 | 2.910 | 748 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.091 | 0.126 | 10,622 | 1.000 |
| 50,000 | Mem0 ChromaDB | 93.499 | 157.513 | 10 | 1.000 |
| 50,000 | Mem0 Qdrant | 2.779 | 5.029 | 361 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.138 | 0.201 | 7,069 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 9246.66 | 9249.29 | 92.493 | 1.00x | 1.000 |
| Mem0 Qdrant | 269.02 | 58.27 | 0.583 | 4.62x | 1.000 |
| UltrafineMem0VectorStore | 13.75 | 6.45 | 0.065 | 2.13x | 0.990 |

## Neoverse-V2 (8c, aarch64) (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.08 | 13.608 | 13.837 | 73 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.09 | 16.961 | 17.379 | 59 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.30 | 1.757 | 4.936 | 516 | 1.00 | 0.9960 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.30 | 0.670 | 1.519 | 1,402 | 1.00 | 0.9780 | 0.790 | 0.790 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.07 | 0.332 | 0.461 | 2,972 | 1.00 | 0.9950 | 0.950 | 0.950 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.01 | 2.365 | 2.562 | 421 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.70 | 0.325 | 0.446 | 3,037 | 1.01 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.76 | 135.494 | 154.520 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.83 | 157.164 | 158.097 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 4.61 | 14.088 | 29.434 | 66 | 1.00 | 0.9935 | 0.940 | 0.935 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 4.70 | 5.992 | 10.957 | 160 | 1.00 | 0.9725 | 0.740 | 0.745 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 203.15 | 0.981 | 1.248 | 1,039 | 1.00 | 0.9925 | 0.955 | 0.945 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 880.0 | 10.56 | 25.556 | 25.909 | 39 | 1.00 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 168.89 | 0.469 | 0.695 | 2,132 | 1.01 | 0.9885 | 0.930 | 0.925 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 185.96 | 3.555 | 4.413 | 283 | 1.00 | 0.9965 | 0.975 | 0.970 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.16 | 27.820 | 28.896 | 36 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.645 | 33.289 | 31 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 0.53 | 3.248 | 7.062 | 295 | 1.02 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.53 | 1.063 | 2.170 | 897 | 0.98 | 0.9880 | 0.880 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 18.69 | 1.148 | 1.552 | 897 | 1.01 | 0.9960 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 1.88 | 5.349 | 5.504 | 187 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.72 | 0.653 | 0.854 | 1,571 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 22.389 | 23.129 | 45 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.11 | 20.974 | 21.425 | 48 | 1.00 | 0.9994 | 1.000 | 0.992 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 1.30 | 7.221 | 10.625 | 135 | 1.00 | 0.9976 | 0.988 | 0.976 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 1.32 | 2.907 | 3.974 | 341 | 1.00 | 0.9686 | 0.696 | 0.696 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 34.08 | 0.216 | 0.290 | 4,624 | 1.01 | 0.9920 | 0.932 | 0.926 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 2.15 | 5.062 | 5.290 | 197 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 49.87 | 0.310 | 0.415 | 3,278 | 1.00 | 0.9922 | 0.934 | 0.930 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 1.551 | 512 | 2.151 | 2.741 | 1.617 | 619 | 0.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.386 | 1,280 | 0.427 | 0.859 | 0.390 | 2,567 | 1.00 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 134.436 | 256 | 145.584 | 149.917 | 134.895 | 7 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 29.397 | 256 | 33.456 | 34.998 | 29.616 | 34 | 1.00 | 0.996 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 1T | 0.047 | 0.065 | 20,839 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.047 | 0.068 | 20,924 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.045 | 0.065 | 21,685 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.255 | 0.292 | 3,830 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.252 | 0.286 | 3,890 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.023 | 0.033 | 43,177 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 1T | 0.175 | 0.205 | 5,564 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.136 | 0.168 | 7,115 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.186 | 0.219 | 5,224 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.782 | 0.819 | 1,279 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.837 | 0.880 | 1,195 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.075 | 0.104 | 13,011 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 1T | 1.510 | 1.658 | 661 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.609 | 0.745 | 1,645 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 1T | 1.665 | 2.120 | 595 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 4.031 | 8.154 | 227 | 1.00 | 0.993 | 0.950 | 0.940 |
| 10% | pgvector exact (FP32) | srv | 7.249 | 8.514 | 135 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.321 | 0.357 | 3,082 | 1.02 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 1T | 13.533 | 13.693 | 74 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.745 | 0.861 | 1,365 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 13.034 | 13.257 | 77 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 3.698 | 5.679 | 266 | 1.01 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 55.738 | 57.018 | 18 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 2.449 | 2.633 | 407 | 1.00 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

A scaling check between 1 and all 8 cores: `run_stage4.sh` times only ultrafine and FAISS Flat here. The other engines are in the 1-core and all-core tables.

#### Standalone Recall / Latency Pareto

> **Warning: poor scaling on this machine.** From 1 to 4 threads these exact scans gain less than 1.2x for one query, with their threads busy. Compare engines within this table, not with other machines or runs.
>
> - sift_1m_128d_l2, FAISS IndexFlatL2 (FP32): 22.389 -> 19.760 ms (1.13x, 3.92 active cores)

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.08 | 7.301 | 7.393 | 137 | 3.98 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.86 | 0.774 | 0.883 | 1,289 | 3.57 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.75 | 68.182 | 68.945 | 15 | 3.97 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 880.0 | 10.21 | 7.357 | 7.842 | 136 | 3.92 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.15 | 13.631 | 13.763 | 73 | 3.97 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.54 | 1.604 | 1.720 | 622 | 3.72 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.13 | 19.760 | 20.520 | 51 | 3.92 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 2.05 | 1.431 | 1.849 | 678 | 3.79 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 1.839 | 512 | 2.140 | 2.784 | 1.848 | 541 | 1.00 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.222 | 2,304 | 0.272 | 0.419 | 0.225 | 4,448 | 2.48 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 6.072 | 96 | — | 6.267 | 0.760 | 1,316 | 3.95 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 98.760 | 6 | — | 102.896 | 0.388 | 2,575 | 3.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.525 | 960 | 0.575 | 0.738 | 0.066 | 15,246 | 2.90 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 10.333 | 48 | — | 10.794 | 0.040 | 24,722 | 3.22 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 1.639 | 8,192 | 1.786 | 2.472 | 0.412 | 2,429 | 3.91 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 1.756 | 7,168 | 2.043 | 3.150 | 0.449 | 2,226 | 3.84 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.596 | 19,456 | 1.263 | 1.977 | 0.158 | 6,338 | 3.33 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 0.440 | 27,648 | 0.510 | 0.891 | 0.112 | 8,951 | 3.94 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 68.023 | 256 | 72.086 | 74.599 | 68.258 | 15 | 3.96 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 7.475 | 256 | 9.256 | 9.572 | 7.641 | 131 | 3.90 | 0.996 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 92.238 | 32 | — | 92.588 | 11.530 | 87 | 3.97 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 1337.986 | 1 | — | 1337.986 | 5.227 | 191 | 4.00 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 15.568 | 64 | — | 15.872 | 1.947 | 514 | 3.92 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 482.987 | 2 | — | 483.017 | 1.887 | 530 | 3.94 | 0.996 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 270.009 | 1,024 | 323.765 | 368.975 | 67.397 | 15 | 4.00 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 141.134 | 1,024 | 148.949 | 158.663 | 35.737 | 28 | 3.94 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 22.283 | 1,024 | 133.997 | 224.544 | 7.455 | 134 | 3.89 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 34.065 | 1,024 | 34.465 | 34.577 | 8.509 | 118 | 4.00 | 0.996 | 1.000 |

### Core Budget: `t8`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 307.2 | 0.09 | 3.791 | 7.198 | 252 | 7.64 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 384.0 | 6.95 | 0.371 | 0.467 | 2,665 | 5.40 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 88.0 | 0.83 | 0.509 | 0.598 | 1,957 | 6.16 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.75 | 35.015 | 37.308 | 28 | 7.82 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 142.53 | 0.930 | 1.124 | 1,084 | 5.66 | 0.9975 | 0.975 | 0.970 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 880.0 | 9.19 | 4.225 | 4.775 | 235 | 7.57 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 185.96 | 1.422 | 1.616 | 711 | 2.24 | 0.9965 | 0.975 | 0.970 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 614.4 | 0.16 | 7.236 | 8.689 | 137 | 7.87 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 768.0 | 15.19 | 1.029 | 1.582 | 976 | 5.59 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 174.4 | 1.47 | 1.015 | 1.304 | 956 | 6.95 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 8T | 512.0 | 0.13 | 10.094 | 14.468 | 97 | 7.73 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 640.0 | 25.60 | 0.276 | 0.348 | 3,638 | 5.59 | 0.9992 | 0.994 | 0.990 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 8T | 160.0 | 1.90 | 0.884 | 1.241 | 1,103 | 6.86 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 1.961 | 256 | 2.381 | 2.931 | 1.983 | 504 | 1.00 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.322 | 2,048 | 0.374 | 2.495 | 0.324 | 3,085 | 4.07 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.500 | 1,024 | 0.575 | 1.730 | 0.502 | 1,990 | 4.12 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.060 | 1,024 | 1.210 | 1.603 | 1.058 | 945 | 1.76 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.501 | 512 | 1.844 | 2.525 | 1.479 | 676 | 1.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.197 | 2,560 | 0.268 | 0.345 | 0.202 | 4,958 | 3.80 | 0.992 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 3.098 | 160 | 6.659 | 6.745 | 0.403 | 2,482 | 7.48 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 55.231 | 10 | — | 56.215 | 0.216 | 4,638 | 7.24 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.266 | 512 | 1.626 | 2.458 | 0.159 | 6,290 | 6.45 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 26.951 | 20 | — | 28.863 | 0.106 | 9,462 | 7.64 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 1.495 | 384 | 1.604 | 2.069 | 0.188 | 5,326 | 3.77 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 41.796 | 12 | — | 41.975 | 0.163 | 6,125 | 3.69 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 2.483 | 192 | 2.747 | 2.883 | 0.312 | 3,207 | 3.78 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 61.492 | 8 | — | 61.539 | 0.240 | 4,164 | 3.69 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.526 | 128 | 6.194 | 6.325 | 0.691 | 1,448 | 1.59 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 106.014 | 8 | — | 111.420 | 0.416 | 2,403 | 2.31 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 8 | native | 6.838 | 96 | — | 7.676 | 0.864 | 1,157 | 1.84 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 115.753 | 5 | — | 118.307 | 0.453 | 2,206 | 2.83 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.463 | 1,056 | 0.575 | 0.649 | 0.059 | 17,092 | 4.63 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 7.466 | 65 | — | 11.130 | 0.030 | 32,943 | 5.08 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.668 | 384 | 2.634 | 3.868 | 0.231 | 4,327 | 5.27 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 58.541 | 12 | — | 62.010 | 0.230 | 4,351 | 5.22 | 1.000 | 0.992 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 1.628 | 15,872 | 2.697 | 11.537 | 0.215 | 4,656 | 7.41 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x8 callers | none | 1.712 | 14,336 | 3.356 | 8.275 | 0.223 | 4,479 | 7.52 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x8 callers | none | 1.072 | 24,576 | 1.828 | 3.940 | 0.138 | 7,226 | 7.09 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 2.945 | 8,192 | 6.979 | 10.631 | 0.397 | 2,518 | 4.88 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 4.006 | 6,144 | 7.980 | 12.037 | 0.525 | 1,906 | 5.88 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 0.658 | 34,560 | 1.862 | 3.833 | 0.091 | 10,942 | 6.48 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 0.450 | 53,248 | 0.605 | 5.444 | 0.058 | 17,149 | 7.69 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.557 | 16,384 | 3.604 | 6.160 | 0.225 | 4,445 | 5.25 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 35.302 | 256 | 37.973 | 42.135 | 35.447 | 28 | 7.81 | 1.000 | 0.996 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.916 | 1,024 | 1.120 | 1.365 | 0.906 | 1,103 | 5.57 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 1 | none | 34.403 | 256 | 35.134 | 35.965 | 34.411 | 29 | 4.14 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.538 | 1,024 | 1.750 | 2.221 | 1.526 | 655 | 2.17 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 1 | none | 55.407 | 256 | 56.306 | 85.167 | 55.511 | 18 | 2.46 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 4.069 | 256 | 4.661 | 4.997 | 4.093 | 244 | 7.58 | 0.996 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 47.060 | 32 | — | 48.524 | 5.901 | 169 | 7.88 | 1.000 | 0.996 |
| FAISS Flat (exact FP32) | 256 | native | 675.914 | 1 | — | 675.914 | 2.640 | 379 | 7.92 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 8 | native | 1.150 | 512 | 1.924 | 3.366 | 0.146 | 6,831 | 6.71 | 0.914 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 26.768 | 20 | — | 28.729 | 0.105 | 9,524 | 7.65 | 0.914 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 6.614 | 128 | 7.340 | 7.955 | 0.825 | 1,213 | 5.51 | 0.980 | 0.977 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 201.016 | 4 | — | 202.348 | 0.785 | 1,273 | 5.60 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 8 | native | 183.440 | 32 | — | 184.085 | 22.940 | 44 | 4.03 | 0.996 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 5160.309 | 1 | — | 5160.309 | 20.157 | 50 | 4.00 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 10.421 | 128 | 15.329 | 15.998 | 1.354 | 738 | 2.24 | 0.973 | 0.969 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 161.827 | 4 | — | 163.832 | 0.632 | 1,581 | 4.44 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 8 | native | 314.032 | 32 | — | 315.596 | 39.218 | 25 | 2.43 | 1.000 | 0.996 |
| Qdrant exact (FP32, gRPC) | 256 | native | 3243.163 | 1 | — | 3243.163 | 12.669 | 79 | 7.06 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 8 | native | 8.434 | 64 | — | 8.793 | 1.054 | 949 | 7.61 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 254.909 | 2 | — | 255.345 | 0.996 | 1,004 | 7.71 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.916 | 640 | 1.205 | 1.383 | 0.116 | 8,629 | 4.79 | 0.926 | 0.922 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 22.542 | 24 | — | 24.089 | 0.088 | 11,365 | 5.89 | 0.926 | 0.922 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 277.007 | 2,048 | 338.016 | 410.433 | 34.538 | 29 | 7.97 | 1.000 | 0.996 |
| FAISS Flat (exact FP32), threads=1 | 1 x8 callers | none | 147.615 | 2,048 | 158.043 | 164.982 | 18.652 | 54 | 7.90 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.867 | 32,768 | 1.369 | 7.019 | 0.112 | 8,911 | 7.69 | 0.914 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 4.419 | 8,192 | 9.235 | 12.828 | 0.582 | 1,719 | 6.01 | 0.973 | 0.969 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 147.134 | 2,048 | 206.997 | 227.001 | 18.573 | 54 | 7.96 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 11.917 | 2,048 | 311.811 | 1788.378 | 3.899 | 256 | 7.82 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 34.785 | 2,048 | 35.276 | 39.781 | 4.347 | 230 | 7.93 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.519 | 49,152 | 0.903 | 4.222 | 0.067 | 14,849 | 7.41 | 0.926 | 0.922 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 8T | 0.048 | 0.068 | 20,261 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.111 | 0.172 | 8,585 | 3.61 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 8T | 0.104 | 0.165 | 9,080 | 3.63 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.152 | 0.188 | 6,439 | 1.08 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (8T) | 8T | 0.023 | 0.035 | 42,532 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 8T | 0.175 | 0.204 | 5,566 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.139 | 0.192 | 7,044 | 3.90 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 8T | 0.152 | 0.199 | 6,554 | 3.89 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.608 | 0.639 | 1,645 | 1.04 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (8T) | 8T | 0.076 | 0.104 | 12,848 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 8T | 1.523 | 1.581 | 658 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.371 | 0.416 | 2,677 | 4.20 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 8T | 0.483 | 0.582 | 2,032 | 4.16 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 6.632 | 7.448 | 151 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (8T) | 8T | 0.181 | 0.240 | 5,428 | 3.40 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 8T | 3.799 | 7.357 | 254 | 7.68 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.595 | 0.743 | 1,670 | 4.07 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge exact (FP32) | 8T | 3.509 | 3.585 | 285 | 4.14 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 24.033 | 24.771 | 41 | 4.67 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (8T) | 8T | 0.505 | 0.604 | 1,977 | 6.23 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 19.84 | 19.6–20.4 (n=3) | 13.91 | 8.2 | 627.0 | 627.0 | 19.0 | 616.2 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 192.22 | 191.3–195.7 (n=3) | 7.37 | 622.6 | 12.8 | 12.8 | 633.6 | 1.9 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 36.84 | 35.8–37.3 (n=3) | 1.94 | 185.2 | 24.9 | 294.4 | 187.3 | 292.3 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 26.27 | 26.1–27.1 (n=3) | 51.03 | 21.6 | 650.6 | 650.6 | 52.9 | 619.3 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 31.01 | 30.9–32.5 (n=3) | 2962.42 | 646.8 | 32.9 | 32.9 | 55.6 | 624.1 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 20.26 | 19.8–20.3 (n=3) | 2.50 | 7.6 | 166.6 | 166.6 | 19.5 | 154.7 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 69.89 | 63.5–70.1 (n=3) | 2.39 | 161.2 | 12.3 | 12.3 | 172.2 | 1.3 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 22.06 | 21.3–22.5 (n=3) | 1.02 | 55.8 | 49.9 | 80.7 | 57.8 | 78.7 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 26.34 | 25.5–27.3 (n=3) | 12.31 | 21.6 | 188.7 | 188.7 | 51.5 | 158.9 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 30.22 | 29.3–30.7 (n=3) | 1492.68 | 180.6 | 32.8 | 32.8 | 53.1 | 160.3 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 19.49 | 19.0–20.0 (n=3) | 16.99 | 11.3 | 524.9 | 524.9 | 18.7 | 517.5 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 162.52 | 160.3–163.0 (n=3) | 10.80 | 523.3 | 13.3 | 13.3 | 531.2 | 5.5 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 134.91 | 131.7–136.4 (n=3) | 1.57 | 251.6 | 63.8 | 268.9 | 253.2 | 267.3 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 45.45 | 45.3–45.6 (n=3) | 48.75 | 47.9 | 572.1 | 572.1 | 94.9 | 525.1 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 52.38 | 50.9–53.2 (n=3) | 14166.34 | 600.6 | 33.5 | 33.5 | 93.4 | 540.8 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 95.3 | 0.796 | 0.198 | 0.013 | 0.012 | 0.004 |
| ultrafine (every_op) | 95.7 | 0.968 | 0.199 | 1.047 | 1.001 | 0.944 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 736.54 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.88 | 5.15 | 204.9 |
| Qdrant 1.20 delete (gRPC) | 1.18 | 3.70 | 717.7 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.417 | 96.8 | 0.668 | 0.694 | 0.748 | 0.775 | 0.847 | 0.970 |
| every_op | 1.695 | 100.5 | 0.660 | 4.862 | 0.727 | 0.742 | 0.909 | 1.140 |
| group_commit | 1.712 | 98.1 | 0.665 | 4.527 | 0.751 | 0.768 | 1.413 | 2.080 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 6.07 | 0.958 | 1.366 | 0.860 | 0.4026 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 6.07 | 4.708 | 5.167 | 0.971 | 0.4070 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.37 | 1.206 | 1.509 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 2.37 | 0.858 | 1.142 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 8T | 6.07 | 0.601 | 0.990 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.37 | 0.371 | 0.618 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 0.62 | 0.356 | 0.429 | 0.990 | 0.7184 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 0.62 | 0.444 | 0.522 | 0.987 | 0.7227 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.26 | 0.273 | 0.334 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 0.26 | 0.274 | 0.334 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 8T | 0.62 | 0.108 | 0.173 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.26 | 0.059 | 0.105 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.33 | 0.40 | 2,998 | 1.000 | 1.25 | 1.32 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.42 | 0.56 | 2,343 | 1.000 | 1.33 | 1.54 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.11 | 0.16 | 8,885 | 1.000 | 1.12 | 1.14 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.59 | 1.19 | 12,711 | 1.000 | 1.49 | 1.79 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.75 | 1.48 | 10,024 | 1.000 | 1.55 | 1.97 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.25 | 0.42 | 32,156 | 1.000 | 1.93 | 2.02 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.71 | 0.83 | 1,412 | 1.000 | 1.50 | 1.85 |
| 10% | 1 | rig-qdrant exact (FP32) | 2.10 | 2.94 | 474 | 1.000 | 1.93 | 2.05 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.22 | 0.27 | 4,530 | 0.990 | 1.13 | 1.51 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.45 | 3.01 | 5,191 | 1.000 | 1.83 | 2.13 |
| 10% | 8 | rig-qdrant exact (FP32) | 3.74 | 6.80 | 2,076 | 1.000 | 2.58 | 4.13 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 0.66 | 1.12 | 12,664 | 0.990 | 1.94 | 2.05 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.81 | 0.99 | 1,230 | 1.000 | 1.69 | 1.87 |
| none | 1 | rig-qdrant exact (FP32) | 8.96 | 9.23 | 111 | 1.000 | 1.82 | 1.95 |
| none | 1 | rig-ultrafine (mmap, coal) | 0.52 | 0.61 | 1,902 | 1.000 | 1.42 | 1.48 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.66 | 3.49 | 4,538 | 1.000 | 2.01 | 2.87 |
| none | 8 | rig-qdrant exact (FP32) | 15.00 | 23.73 | 520 | 1.000 | 3.56 | 5.99 |
| none | 8 | rig-ultrafine (mmap, coal) | 1.62 | 2.07 | 4,858 | 1.000 | 2.17 | 2.43 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 74 | 74–75 (5) | 229 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 128.47 | 83.82 | 32.44 | 57.74 | 237.5 | 154.1 | 1,234 | 180 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 19 | 19–19 (5) | 66 / 3.2 | none (in-memory; save writes a snapshot) | 477.33 | 225.70 | 391.24 | 506.31 | 870.9 | 536.0 | 1,038 | 61 | — | 0/0 |
| Mem0 Qdrant (server) | 2,465 | 2,419–2,526 (5) | 7403 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 2.15 | 3.51 | 4.46 | 4.26 | 4.4 | 8.7 | 10 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 8,721 | 8,634–8,882 (5) | 26171 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.85 | 0.74 | 0.82 | 0.82 | 1.5 | 2.4 | 75 | 1 | 4 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,797 | 1,773–1,861 (5) | 5400 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.18 | 8.14 | 8.75 | 8.77 | 0.4 | 15.4 | 38 | 0 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 5,909 | 5,882–6,005 (5) | 17735 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.36 | 1.98 | 2.12 | 2.29 | 0.8 | 4.5 | 78 | 1 | 3 | 0/0 |
| UltrafineMem0VectorStore (none) | 8,573 | 8,500–9,302 (5) | 25727 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.89 | 0.69 | 0.76 | 0.81 | 1.6 | 1.5 | 91 | 1 | 4 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 24.983 | 25.868 | 40 | 1.000 |
| 10,000 | Mem0 Qdrant | 0.986 | 1.161 | 1,009 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.125 | 0.173 | 7,710 | 1.000 |
| 50,000 | Mem0 ChromaDB | 115.802 | 186.328 | 8 | 1.000 |
| 50,000 | Mem0 Qdrant | 4.145 | 11.853 | 208 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.200 | 0.291 | 4,835 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 11593.03 | 11347.94 | 113.479 | 1.02x | 1.000 |
| Mem0 Qdrant | 359.29 | 66.58 | 0.666 | 5.40x | 1.000 |
| UltrafineMem0VectorStore | 19.33 | 7.02 | 0.070 | 2.75x | 0.990 |

## INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz (4c, x86_64) (x86_64, 4 cores, 29 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.14 | 18.102 | 19.158 | 55 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.13 | 3.013 | 3.309 | 333 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.45 | 1.267 | 4.045 | 697 | 1.03 | 0.9960 | 0.960 | 0.960 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.45 | 0.508 | 1.056 | 1,885 | 1.01 | 0.9780 | 0.780 | 0.780 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.91 | 0.221 | 0.298 | 4,495 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 0.97 | 2.274 | 2.634 | 438 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 10.39 | 0.175 | 0.234 | 5,654 | 1.00 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.37 | 197.761 | 202.953 | 5 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.26 | 112.939 | 114.702 | 9 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 6.69 | 13.677 | 38.007 | 65 | 1.00 | 0.9925 | 0.935 | 0.925 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 6.73 | 3.783 | 9.349 | 238 | 1.01 | 0.9725 | 0.740 | 0.745 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 261.86 | 0.693 | 0.800 | 1,471 | 0.99 | 0.9930 | 0.945 | 0.935 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 880.0 | 12.46 | 46.882 | 50.453 | 21 | 1.00 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 181.18 | 0.332 | 0.460 | 3,000 | 0.99 | 0.9880 | 0.920 | 0.915 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 205.82 | 3.116 | 3.563 | 324 | 0.99 | 0.9965 | 0.980 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.27 | 37.363 | 37.897 | 27 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.25 | 11.023 | 13.689 | 90 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 0.85 | 2.251 | 7.676 | 389 | 1.01 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.84 | 0.820 | 1.690 | 1,181 | 1.00 | 0.9880 | 0.880 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 16.92 | 0.401 | 0.539 | 2,546 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 1.97 | 5.904 | 6.659 | 168 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 21.57 | 0.368 | 0.497 | 2,777 | 0.99 | 0.9960 | 0.970 | 0.970 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.22 | 36.156 | 37.229 | 28 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.17 | 10.259 | 12.049 | 97 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 1.69 | 4.760 | 9.269 | 195 | 1.01 | 0.9978 | 0.988 | 0.978 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 1.72 | 1.894 | 2.671 | 515 | 1.01 | 0.9688 | 0.696 | 0.698 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 46.78 | 0.151 | 0.193 | 6,685 | 0.99 | 0.9908 | 0.928 | 0.920 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 1.93 | 4.075 | 4.894 | 242 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 51.59 | 0.118 | 0.150 | 8,486 | 0.99 | 0.9918 | 0.934 | 0.926 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 1.169 | 512 | 1.455 | 1.481 | 1.180 | 848 | 1.01 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.471 | 1,280 | 0.493 | 0.506 | 0.471 | 2,123 | 1.01 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 195.700 | 256 | 201.205 | 201.656 | 196.083 | 5 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 46.527 | 256 | 51.495 | 52.366 | 46.906 | 21 | 1.00 | 0.996 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 1T | 0.037 | 0.048 | 26,422 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.037 | 0.047 | 26,701 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.034 | 0.044 | 28,719 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.158 | 0.181 | 6,207 | 1.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.161 | 0.220 | 5,862 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.020 | 0.028 | 49,946 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 1T | 0.148 | 0.172 | 6,618 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.089 | 0.101 | 11,085 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.161 | 0.198 | 6,085 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.650 | 0.787 | 1,532 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.681 | 0.709 | 1,468 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.057 | 0.070 | 17,356 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 1T | 1.063 | 1.105 | 937 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.451 | 0.551 | 2,213 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 1T | 1.265 | 1.288 | 790 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 2.971 | 6.084 | 310 | 1.02 | 0.992 | 0.940 | 0.930 |
| 10% | pgvector exact (FP32) | srv | 5.162 | 6.424 | 191 | 0.99 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.364 | 0.453 | 2,724 | 1.00 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 1T | 17.506 | 17.999 | 57 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.509 | 0.666 | 1,977 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 21.104 | 21.755 | 47 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 2.623 | 3.674 | 377 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 63.240 | 65.068 | 16 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 2.285 | 2.671 | 435 | 1.01 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.14 | 9.675 | 11.532 | 102 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 7.94 | 0.246 | 0.325 | 4,001 | 2.68 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.83 | 0.905 | 1.158 | 1,085 | 3.63 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 1.37 | 107.497 | 110.550 | 9 | 3.99 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 164.70 | 0.690 | 1.351 | 1,432 | 3.56 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 880.0 | 11.18 | 12.692 | 13.448 | 79 | 3.87 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 205.82 | 1.730 | 2.033 | 590 | 1.83 | 0.9965 | 0.980 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.28 | 22.621 | 24.316 | 44 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 16.06 | 0.437 | 0.552 | 2,339 | 2.61 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.88 | 1.710 | 2.301 | 573 | 3.72 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.22 | 25.393 | 27.453 | 39 | 3.99 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 37.85 | 0.180 | 0.230 | 5,532 | 2.79 | 0.9968 | 0.978 | 0.966 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 1.74 | 1.402 | 1.641 | 707 | 3.84 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 1.170 | 512 | 1.190 | 1.977 | 1.174 | 852 | 1.00 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.265 | 2,048 | 0.409 | 1.037 | 0.275 | 3,638 | 3.14 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.482 | 1,024 | 0.770 | 1.056 | 0.518 | 1,929 | 3.27 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.870 | 1,024 | 1.028 | 1.398 | 0.874 | 1,144 | 1.52 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.289 | 512 | 1.482 | 1.677 | 1.287 | 777 | 1.72 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.255 | 2,048 | 0.366 | 1.238 | 0.274 | 3,655 | 2.38 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 6.881 | 96 | — | 9.044 | 0.869 | 1,151 | 4.00 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 96.878 | 6 | — | 97.630 | 0.379 | 2,640 | 3.99 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.901 | 384 | 2.309 | 3.742 | 0.240 | 4,168 | 3.99 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 51.813 | 12 | — | 52.772 | 0.202 | 4,942 | 3.99 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.768 | 640 | 1.455 | 1.695 | 0.104 | 9,591 | 3.03 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 19.442 | 24 | — | 22.844 | 0.078 | 12,863 | 3.15 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 1.491 | 320 | 2.792 | 2.866 | 0.198 | 5,061 | 3.35 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 39.774 | 12 | — | 43.299 | 0.158 | 6,327 | 3.49 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.677 | 256 | 4.028 | 4.200 | 0.459 | 2,177 | 1.35 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 88.025 | 8 | — | 100.779 | 0.350 | 2,859 | 1.43 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 8 | native | 5.108 | 128 | 5.489 | 6.134 | 0.623 | 1,605 | 1.56 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 112.297 | 5 | — | 112.913 | 0.433 | 2,309 | 1.85 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 0.456 | 1,056 | 0.639 | 1.839 | 0.060 | 16,768 | 2.62 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 8.086 | 61 | — | 9.706 | 0.032 | 31,091 | 3.17 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 3.451 | 256 | 4.537 | 5.160 | 0.423 | 2,363 | 2.98 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 108.738 | 8 | — | 112.434 | 0.425 | 2,351 | 2.97 | 1.000 | 0.992 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 1.544 | 8,192 | 1.631 | 5.827 | 0.386 | 2,588 | 3.92 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 1.545 | 8,192 | 1.635 | 3.123 | 0.389 | 2,569 | 3.89 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.931 | 16,384 | 1.332 | 4.077 | 0.237 | 4,215 | 3.80 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.872 | 8,192 | 3.800 | 5.298 | 0.499 | 2,005 | 2.92 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 2.680 | 5,120 | 5.357 | 8.206 | 0.707 | 1,415 | 3.29 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 0.662 | 18,176 | 1.311 | 6.762 | 0.173 | 5,785 | 3.59 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 0.579 | 20,224 | 1.123 | 9.609 | 0.151 | 6,640 | 3.82 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.483 | 8,192 | 3.386 | 5.560 | 0.438 | 2,285 | 2.81 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 106.634 | 256 | 110.047 | 115.844 | 106.677 | 9 | 3.99 | 0.996 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.706 | 1,024 | 1.410 | 2.613 | 0.727 | 1,376 | 3.55 | 0.984 | 0.980 |
| Qdrant Edge exact (FP32) | 1 | none | 63.009 | 256 | 65.619 | 67.752 | 63.391 | 16 | 3.92 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.790 | 1,024 | 2.096 | 2.719 | 1.745 | 573 | 1.80 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 1 | none | 77.597 | 256 | 83.123 | 101.208 | 78.093 | 13 | 3.23 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 12.695 | 256 | 13.524 | 14.061 | 12.737 | 79 | 3.85 | 0.996 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 163.851 | 32 | — | 167.828 | 20.510 | 49 | 3.98 | 0.996 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 2345.483 | 1 | — | 2345.483 | 9.162 | 109 | 3.97 | 0.996 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.825 | 384 | 3.604 | 3.734 | 0.236 | 4,233 | 3.95 | 0.910 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 51.839 | 12 | — | 53.888 | 0.203 | 4,930 | 3.95 | 0.910 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 5.244 | 128 | 9.820 | 10.488 | 0.677 | 1,477 | 3.67 | 0.984 | 0.980 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 164.923 | 4 | — | 170.749 | 0.649 | 1,540 | 3.84 | 0.984 | 0.980 |
| Qdrant Edge exact (FP32) | 8 | native | 158.302 | 32 | — | 165.540 | 19.844 | 50 | 3.91 | 0.996 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 3556.727 | 1 | — | 3556.727 | 13.893 | 72 | 3.96 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 8.994 | 128 | 12.289 | 13.117 | 1.135 | 881 | 2.48 | 0.984 | 0.980 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 231.971 | 4 | — | 235.161 | 0.909 | 1,101 | 2.96 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 8 | native | 190.342 | 32 | — | 205.629 | 23.844 | 42 | 3.20 | 1.000 | 0.996 |
| Qdrant exact (FP32, gRPC) | 256 | native | 4148.849 | 1 | — | 4148.849 | 16.206 | 62 | 3.22 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 8 | native | 17.310 | 32 | — | 19.296 | 2.174 | 460 | 3.88 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 365.845 | 2 | — | 366.431 | 1.429 | 700 | 3.92 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.008 | 512 | 1.593 | 1.895 | 0.130 | 7,718 | 3.07 | 0.918 | 0.914 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 26.518 | 20 | — | 28.850 | 0.105 | 9,566 | 3.68 | 0.918 | 0.914 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 401.026 | 1,024 | 457.987 | 489.013 | 99.744 | 10 | 3.99 | 0.996 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 214.795 | 1,024 | 222.831 | 223.503 | 53.783 | 19 | 3.98 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.786 | 16,384 | 1.134 | 3.999 | 0.200 | 4,990 | 3.93 | 0.910 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 3.422 | 4,096 | 7.035 | 9.665 | 0.904 | 1,106 | 3.50 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 253.005 | 1,024 | 327.822 | 376.014 | 63.479 | 16 | 3.98 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 36.909 | 1,024 | 237.582 | 398.971 | 12.448 | 80 | 3.92 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 55.873 | 1,024 | 59.895 | 60.249 | 14.007 | 71 | 3.99 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.375 | 32,768 | 0.814 | 5.332 | 0.098 | 10,186 | 3.76 | 0.918 | 0.914 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + column filter | 4T | 0.038 | 0.047 | 26,187 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.047 | 0.082 | 18,772 | 2.15 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T | 0.043 | 0.074 | 20,828 | 2.05 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.126 | 0.141 | 7,822 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T | 0.019 | 0.027 | 51,129 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + column filter | 4T | 0.149 | 0.166 | 6,621 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.077 | 0.113 | 12,437 | 2.26 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 4T | 0.100 | 0.129 | 9,797 | 2.20 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.575 | 0.588 | 1,743 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (4T) | 4T | 0.058 | 0.071 | 16,993 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + column filter | 4T | 1.069 | 1.300 | 931 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.380 | 0.485 | 2,629 | 2.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 4T | 0.720 | 0.825 | 1,395 | 2.06 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 5.018 | 5.157 | 199 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (4T) | 4T | 0.213 | 0.266 | 4,612 | 2.11 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + column filter | 4T | 9.914 | 12.220 | 100 | 4.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.484 | 0.608 | 2,065 | 2.65 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge exact (FP32) | 4T | 10.327 | 11.415 | 96 | 2.04 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 22.908 | 24.775 | 44 | 3.80 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T | 0.890 | 1.170 | 1,099 | 3.62 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 20.25 | 20.0–20.3 (n=3) | 45.49 | 7.9 | 630.3 | 630.3 | 21.9 | 616.3 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 344.99 | 337.9–347.1 (n=3) | 23.01 | 622.3 | 15.9 | 15.9 | 636.2 | 2.0 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 66.50 | 65.9–69.5 (n=3) | 3.12 | 184.8 | 25.8 | 295.2 | 188.2 | 291.9 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 30.32 | 27.9–31.1 (n=3) | 55.01 | 21.6 | 655.3 | 655.3 | 58.3 | 618.6 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 36.45 | 36.3–37.8 (n=3) | 2794.55 | 646.7 | 38.5 | 38.5 | 61.9 | 623.3 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 20.82 | 19.6–20.9 (n=3) | 21.02 | 7.9 | 169.5 | 169.5 | 21.9 | 155.5 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 100.78 | 93.9–102.5 (n=3) | 6.16 | 161.5 | 15.9 | 15.9 | 175.4 | 2.0 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 29.76 | 25.0–30.7 (n=3) | 2.69 | 55.4 | 50.7 | 81.4 | 58.5 | 78.3 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 30.02 | 29.2–30.7 (n=3) | 13.02 | 21.5 | 194.2 | 194.2 | 58.2 | 157.4 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 34.14 | 32.9–34.7 (n=3) | 1616.56 | 180.5 | 38.5 | 38.5 | 59.2 | 159.8 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 20.73 | 20.7–23.0 (n=3) | 50.31 | 11.9 | 528.2 | 528.2 | 21.9 | 518.2 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 291.50 | 283.3–294.4 (n=3) | 28.45 | 523.9 | 16.2 | 16.2 | 533.8 | 6.2 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 182.35 | 181.1–182.5 (n=3) | 2.54 | 250.8 | 64.5 | 269.6 | 254.0 | 266.5 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 55.52 | 53.2–58.8 (n=3) | 51.16 | 47.8 | 577.1 | 577.1 | 101.3 | 523.6 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 62.84 | 62.3–65.7 (n=3) | 14237.69 | 600.6 | 38.5 | 38.5 | 98.9 | 540.2 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 84.0 | 0.855 | 0.276 | 0.008 | 0.008 | 0.003 |
| ultrafine (every_op) | 85.8 | 1.126 | 0.290 | 1.065 | 1.043 | 0.994 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 1134.20 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 3.72 | 3.96 | 267.8 |
| Qdrant 1.20 delete (gRPC) | 1.20 | 4.67 | 619.5 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.571 | 85.6 | 0.715 | 0.825 | 0.787 | 0.818 | 0.844 | 0.903 |
| every_op | 1.895 | 87.6 | 0.724 | 3.331 | 0.752 | 0.938 | 0.935 | 0.957 |
| group_commit | 1.780 | 94.0 | 0.756 | 2.074 | 0.812 | 0.907 | 1.458 | 1.985 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 5.72 | 0.667 | 0.995 | 0.850 | 0.3998 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 5.72 | 3.430 | 3.807 | 0.971 | 0.4069 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.15 | 1.186 | 1.422 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 2.15 | 0.793 | 0.988 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 5.72 | 0.428 | 0.684 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.15 | 0.317 | 0.517 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.57 | 0.236 | 0.283 | 0.980 | 0.7209 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.57 | 0.405 | 0.452 | 0.983 | 0.7241 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.22 | 0.227 | 0.277 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 0.22 | 0.223 | 0.276 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.57 | 0.082 | 0.136 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.22 | 0.049 | 0.085 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.26 | 0.35 | 3,729 | 1.000 | 1.21 | 1.40 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.42 | 0.71 | 2,336 | 1.000 | 1.41 | 1.59 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.09 | 0.13 | 10,958 | 1.000 | 1.13 | 1.67 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.53 | 1.19 | 14,004 | 1.000 | 1.37 | 1.74 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.81 | 1.79 | 9,194 | 1.000 | 1.65 | 2.35 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.22 | 0.43 | 34,837 | 1.000 | 1.93 | 2.03 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.58 | 0.69 | 1,726 | 0.990 | 1.46 | 1.55 |
| 10% | 1 | rig-qdrant exact (FP32) | 2.50 | 3.81 | 384 | 1.000 | 1.95 | 2.02 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.24 | 0.31 | 4,128 | 0.990 | 1.16 | 1.26 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.22 | 2.62 | 6,137 | 0.990 | 1.79 | 2.29 |
| 10% | 8 | rig-qdrant exact (FP32) | 5.51 | 9.93 | 1,421 | 1.000 | 3.59 | 4.93 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 0.66 | 1.35 | 11,764 | 0.990 | 1.93 | 2.11 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.60 | 0.80 | 1,659 | 0.990 | 1.51 | 1.70 |
| none | 1 | rig-qdrant exact (FP32) | 23.34 | 24.68 | 43 | 1.000 | 1.52 | 1.86 |
| none | 1 | rig-ultrafine (mmap, coal) | 0.93 | 1.09 | 1,064 | 1.000 | 1.88 | 2.00 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.41 | 3.06 | 5,348 | 0.990 | 1.89 | 2.15 |
| none | 8 | rig-qdrant exact (FP32) | 51.17 | 77.10 | 156 | 1.000 | 2.47 | 4.26 |
| none | 8 | rig-ultrafine (mmap, coal) | 2.15 | 3.04 | 3,704 | 1.000 | 2.34 | 2.69 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 101 | 99–104 (5) | 307 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 46.71 | 34.53 | 23.70 | 9.98 | 114.5 | 72.5 | 159 | 80 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 23 | 23–23 (5) | 73 / 3.1 | none (in-memory; save writes a snapshot) | 11.76 | 84.46 | 244.06 | 77.71 | 744.0 | 525.0 | 791 | 51 | — | 0/0 |
| Mem0 Qdrant (server) | 1,521 | 1,289–1,543 (5) | 4567 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.55 | 2.11 | 3.31 | 3.21 | 6.0 | 10.8 | 25 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 7,880 | 7,463–8,185 (5) | 23644 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.49 | 0.36 | 0.26 | 0.28 | 1.0 | 2.2 | 89 | 1 | 3 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,685 | 1,609–1,735 (5) | 5060 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.13 | 4.14 | 4.49 | 4.51 | 0.2 | 7.4 | 38 | 0 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 3,532 | 3,129–3,643 (5) | 10599 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.30 | 2.03 | 1.59 | 1.30 | 0.5 | 3.9 | 87 | 1 | 2 | 0/0 |
| UltrafineMem0VectorStore (none) | 7,933 | 7,825–8,204 (5) | 23804 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.51 | 0.37 | 0.27 | 0.31 | 1.0 | 0.6 | 86 | 1 | 4 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 19.052 | 23.427 | 51 | 0.975 |
| 10,000 | Mem0 Qdrant | 1.017 | 5.735 | 793 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.104 | 0.145 | 9,359 | 1.000 |
| 50,000 | Mem0 ChromaDB | 105.932 | 150.748 | 9 | 1.000 |
| 50,000 | Mem0 Qdrant | 3.719 | 71.091 | 147 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.213 | 0.299 | 4,641 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 10485.13 | 10516.93 | 105.169 | 1.00x | 1.000 |
| Mem0 Qdrant | 190.42 | 61.72 | 0.617 | 3.09x | 1.000 |
| UltrafineMem0VectorStore | 21.28 | 7.43 | 0.074 | 2.87x | 0.990 |
