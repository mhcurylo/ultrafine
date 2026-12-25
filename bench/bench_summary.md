# Consolidated Benchmark Summary

- **Deduplication rule:** latest run timestamp per `(machine, core_budget, benchmark, workload, engine)`
- **Anonymization mode:** `none`
- **Run selection:** latest run (`2026-12-24T1602Z-x86-c4-09e75ed47e`) and runs with its commit `09e75ed47e` and version `0.4.1`
- **Runs ingested:** 3

## Hardware & Run Inventory

| Machine | Arch | CPU | Cores | RAM | OS | Cache | Runs | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Neoverse-V2 (8c, aarch64) | aarch64 | Neoverse-V2 | 8 | 31 GB | Linux 7.0 | L2 16 MiB (8 instances), L3 80 MiB (1 instance) | R1@09e75ed47e | Fleet `v041`, published 0.4.1 wheel and crates, bench code `09e75ed`, c4a-standard-8 (Axion, Neoverse V2, 8 cores), europe-west1-b. Passes t = 8, 4, 1. - 0 `!! FAILED` steps; 14/14 `[cores] budget ... -> ok` lines. - Against the 0.4.0 run, 31 of 36 competitor rows of `batch_competitors` on 8 threads are within 5%; FAISS Flat with the 1% filter is 16% slower at 1 thread. |
| AMD EPYC 9B45 (4c, x86_64) | x86_64 | AMD EPYC 9B45 | 4 | 30 GB | Linux 7.0 | L2 4 MiB (4 instances), L3 32 MiB (1 instance) | R2@09e75ed47e | Fleet `v041`, published 0.4.1 wheel and crates, bench code `09e75ed`, c4d-standard-8 with `--threads-per-core=1` (AMD EPYC 9B45, 4 cores), europe-west4-a. Passes t = 4, 1. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. - Slower VM than in the 0.4.0 run: one unfiltered query on 4 threads takes 18% to 29% longer in FAISS Flat, Qdrant exact and Qdrant Edge exact. - arXiv 100k on 4 threads (2.21 ms) is barely faster than on 1 (2.26 ms). In the side-by-side run of 0.4.0 and 0.4.1 on another c4d VM the same day, 0.4.1 took 1.33 ms on 4 threads (`bench/report-0.4.1.md`). - One query on 4 threads against 1, `standalone_pareto`: ultrafine 0.89x to 1.17x, FAISS Flat 0.53x to 1.03x, with 3.7 to 4.0 cores busy. In the three earlier c4d runs ultrafine gained 1.4x to 1.9x and FAISS Flat 0.6x to 1.3x. The cause was not measured; busy threads without a gain point to memory. A batch of 256 is not affected (915 QPS). - ExSet against FP32 is too low on this machine: the grader's `gemv` rounded a row's score by its position in the answer, so some correct answers failed. The JSON files keep the values as graded. The true ExSet is at least `1 - k * (1 - recall)`. ultrafine on arXiv 1M, regraded: 0.996 without a filter and 0.992 at the 1% filter (256 queries), 0.995 (200 queries). |
| INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz (4c, x86_64) | x86_64 | INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz | 4 | 29 GB | Linux 7.0 | L2 8 MiB (4 instances), L3 260 MiB (1 instance) | R3@09e75ed47e | Fleet `v041`, published 0.4.1 wheel and crates, bench code `09e75ed`, c4-standard-8 with `--threads-per-core=1` (Intel Xeon Platinum 8581C, 4 cores), europe-west4-a. Passes t = 4, 1. - 0 `!! FAILED` steps; 12/12 `[cores] budget ... -> ok` lines. - Slower VM than in the 0.4.0 run: in `batch_competitors` on all cores the other engines take 5% to 33% longer. - FAISS SQ8 at 1 core takes 75% to 77% longer than in the 0.4.0 run on SIFT 1M and on 100k x 1536. Not explained. - ExSet against FP32 is too low on this machine: the grader's `gemv` rounded a row's score by its position in the answer, so some correct answers failed. The JSON files keep the values as graded. The true ExSet is at least `1 - k * (1 - recall)`. ultrafine on arXiv 1M, regraded: 0.996 without a filter and 0.992 at the 1% filter (256 queries), 0.995 (200 queries). |

## Neoverse-V2 (8c, aarch64) (aarch64, 8 cores, 31 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.08 | 14.074 | 14.573 | 71 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.09 | 17.097 | 17.375 | 58 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.31 | 2.225 | 5.618 | 422 | 1.00 | 0.9960 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.31 | 0.812 | 1.855 | 1,166 | 1.01 | 0.9780 | 0.790 | 0.790 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 8.14 | 0.339 | 0.460 | 2,905 | 0.99 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 0.83 | 3.885 | 4.104 | 257 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.34 | 3.853 | 4.004 | 259 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 11.04 | 0.369 | 0.506 | 2,675 | 1.01 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.76 | 140.829 | 143.430 | 7 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.83 | 157.169 | 157.378 | 6 | 1.00 | 0.9995 | 1.000 | 0.990 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 4.67 | 14.786 | 30.319 | 64 | 1.00 | 0.9935 | 0.940 | 0.935 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 4.79 | 6.461 | 11.177 | 149 | 1.00 | 0.9725 | 0.740 | 0.745 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 204.92 | 1.094 | 1.323 | 932 | 0.99 | 0.9930 | 0.970 | 0.960 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 8.40 | 36.298 | 37.118 | 28 | 1.00 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 178.03 | 0.503 | 0.759 | 1,972 | 0.99 | 0.9890 | 0.935 | 0.930 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 196.29 | 4.615 | 5.347 | 220 | 1.00 | 0.9965 | 0.980 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.17 | 28.816 | 29.326 | 35 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.17 | 32.861 | 33.332 | 30 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 0.54 | 3.676 | 7.753 | 256 | 1.01 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.54 | 1.347 | 2.602 | 720 | 0.99 | 0.9880 | 0.880 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 19.63 | 1.067 | 1.446 | 945 | 0.99 | 0.9940 | 0.960 | 0.960 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 1.68 | 7.538 | 7.917 | 132 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 2.62 | 7.583 | 7.841 | 132 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.86 | 0.663 | 0.834 | 1,562 | 1.02 | 0.9960 | 0.970 | 0.970 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 23.254 | 23.908 | 43 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.11 | 21.064 | 21.119 | 47 | 1.00 | 0.9994 | 1.000 | 0.992 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 1.31 | 8.154 | 11.446 | 119 | 1.00 | 0.9976 | 0.988 | 0.976 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 1.32 | 3.456 | 4.570 | 283 | 1.00 | 0.9686 | 0.696 | 0.696 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 35.47 | 0.228 | 0.287 | 4,458 | 1.01 | 0.9898 | 0.924 | 0.918 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 2.85 | 5.963 | 6.218 | 167 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 53.56 | 0.293 | 0.377 | 3,503 | 0.99 | 0.9920 | 0.934 | 0.928 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.982 | 256 | 4.165 | — | 3.983 | 251 | 0.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 3.454 | 256 | 3.626 | — | 3.450 | 290 | 1.01 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 139.738 | 256 | 141.779 | — | 139.757 | 7 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 35.322 | 256 | 36.095 | — | 35.341 | 28 | 1.00 | 0.996 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 1T | 0.019 | 0.027 | 51,952 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.048 | 0.063 | 20,504 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.046 | 0.060 | 21,516 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.254 | 0.288 | 3,883 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.246 | 0.278 | 4,010 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.059 | 0.083 | 16,584 | 0.98 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.120 | 0.137 | 8,170 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.140 | 0.171 | 6,923 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.188 | 0.223 | 5,166 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.811 | 0.855 | 1,231 | 1.00 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.871 | 0.933 | 1,145 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.148 | 0.182 | 6,654 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 1.288 | 1.391 | 775 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.670 | 0.815 | 1,488 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 1T | 2.491 | 2.797 | 406 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 4.854 | 9.759 | 193 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | pgvector exact (FP32) | srv | 8.472 | 8.861 | 118 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.478 | 0.537 | 2,090 | 1.00 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 1T | 14.009 | 14.283 | 71 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.763 | 0.879 | 1,327 | 1.03 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 13.533 | 13.861 | 74 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 4.278 | 6.261 | 229 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 56.966 | 57.632 | 18 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 3.713 | 3.885 | 269 | 1.00 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

A scaling check between 1 and all 8 cores: `run_stage4.sh` times only ultrafine and FAISS Flat here. The other engines are in the 1-core and all-core tables.

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.09 | 7.028 | 7.088 | 142 | 4.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.43 | 0.910 | 1.025 | 1,092 | 3.61 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.92 | 0.954 | 1.092 | 1,042 | 3.55 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.77 | 66.866 | 67.271 | 15 | 3.99 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 880.0 | 4.54 | 9.149 | 9.442 | 109 | 3.92 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.16 | 13.352 | 13.470 | 75 | 4.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 174.4 | 0.89 | 1.978 | 2.081 | 506 | 3.82 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.78 | 2.050 | 2.187 | 486 | 3.77 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.12 | 18.855 | 19.399 | 53 | 3.96 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 2.16 | 1.685 | 1.817 | 592 | 3.81 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.807 | 256 | 4.220 | — | 3.826 | 261 | 1.00 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.971 | 512 | 1.065 | — | 0.973 | 1,028 | 3.29 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 6.066 | 96 | — | — | 0.759 | 1,318 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 192.469 | 3 | — | — | 0.751 | 1,331 | 3.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.603 | 320 | 1.741 | — | 0.201 | 4,967 | 3.20 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 19.187 | 26 | — | — | 0.078 | 12,900 | 2.95 | 0.992 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 3.214 | 4,096 | 3.366 | — | 0.804 | 1,243 | 3.93 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 3.194 | 4,096 | 3.503 | — | 0.801 | 1,248 | 3.92 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 3.448 | 4,096 | 7.905 | — | 0.929 | 1,077 | 3.40 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 2.953 | 4,096 | 3.169 | — | 0.738 | 1,355 | 3.92 | 0.992 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 66.579 | 256 | 66.961 | — | 66.585 | 15 | 3.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 9.128 | 256 | 9.446 | — | 9.141 | 109 | 3.90 | 0.996 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 90.815 | 32 | — | — | 11.354 | 88 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 1334.352 | 1 | — | 1334.352 | 5.212 | 192 | 4.00 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 18.421 | 32 | — | — | 2.302 | 434 | 3.88 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 569.506 | 1 | — | 569.506 | 2.225 | 450 | 3.93 | 0.996 | 1.000 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 265.607 | 1,024 | 311.996 | — | 66.271 | 15 | 4.00 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 142.583 | 1,024 | 146.044 | — | 35.783 | 28 | 3.99 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 29.250 | 1,024 | 155.767 | — | 9.455 | 106 | 3.92 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 35.794 | 1,024 | 36.241 | — | 8.950 | 112 | 4.00 | 0.996 | 1.000 |

### Core Budget: `t8`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 307.2 | 0.08 | 3.810 | 5.351 | 260 | 7.91 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 384.0 | 7.16 | 0.368 | 0.462 | 2,705 | 5.46 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 88.0 | 0.37 | 0.583 | 0.766 | 1,675 | 6.54 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 88.0 | 0.89 | 0.604 | 0.792 | 1,621 | 6.33 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 3072.0 | 0.80 | 36.028 | 44.462 | 27 | 7.69 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 3840.0 | 143.46 | 0.974 | 1.219 | 1,031 | 5.59 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 880.0 | 4.00 | 5.676 | 6.339 | 175 | 7.61 | 0.9995 | 0.995 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 196.29 | 1.511 | 1.794 | 631 | 2.19 | 0.9965 | 0.980 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 8T | 614.4 | 0.16 | 7.208 | 9.347 | 137 | 7.85 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 768.0 | 15.73 | 1.072 | 1.646 | 943 | 5.79 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 8T | 174.4 | 0.78 | 1.265 | 1.620 | 775 | 7.19 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 8T | 174.4 | 1.61 | 1.191 | 1.544 | 819 | 7.09 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 8 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 8T | 512.0 | 0.13 | 10.326 | 12.541 | 95 | 7.76 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 8T | 640.0 | 26.76 | 0.278 | 0.347 | 3,593 | 5.72 | 0.9988 | 0.992 | 0.988 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 8T | 160.0 | 2.13 | 1.089 | 1.413 | 900 | 7.06 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.624 | 256 | 4.110 | — | 3.648 | 274 | 1.00 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.329 | 2,048 | 0.384 | — | 0.331 | 3,025 | 4.19 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.548 | 1,024 | 0.764 | — | 0.562 | 1,780 | 4.07 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.045 | 1,024 | 1.189 | — | 1.045 | 957 | 1.85 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.738 | 512 | 2.017 | — | 1.733 | 577 | 2.04 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 0.648 | 768 | 1.006 | — | 0.677 | 1,477 | 5.24 | 0.992 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 3.073 | 160 | 7.002 | — | 0.427 | 2,342 | 7.37 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 98.245 | 6 | — | — | 0.382 | 2,617 | 7.78 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.107 | 512 | 1.420 | — | 0.139 | 7,172 | 6.83 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 26.737 | 20 | — | — | 0.105 | 9,530 | 7.65 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 1.511 | 384 | 1.631 | — | 0.189 | 5,279 | 3.85 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 41.951 | 12 | — | — | 0.164 | 6,094 | 3.70 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 2.633 | 192 | 2.881 | — | 0.330 | 3,032 | 3.77 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 61.575 | 8 | — | — | 0.240 | 4,159 | 3.71 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.321 | 128 | 5.980 | — | 0.668 | 1,497 | 1.71 | 0.996 | 0.988 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 107.898 | 8 | — | — | 0.435 | 2,298 | 2.33 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 8 | native | 7.283 | 96 | — | — | 0.912 | 1,097 | 1.91 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 121.495 | 4 | — | — | 0.503 | 1,987 | 2.69 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.132 | 448 | 1.544 | — | 0.145 | 6,897 | 5.24 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 15.215 | 31 | — | — | 0.065 | 15,496 | 4.84 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.632 | 384 | 2.543 | — | 0.226 | 4,420 | 5.33 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 58.045 | 12 | — | — | 0.226 | 4,428 | 5.27 | 1.000 | 0.992 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 3.210 | 8,192 | 3.698 | — | 0.406 | 2,464 | 7.63 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x8 callers | none | 3.193 | 8,192 | 3.592 | — | 0.404 | 2,477 | 7.65 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.851 | 32,768 | 1.281 | — | 0.109 | 9,191 | 7.82 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 3.004 | 8,192 | 6.665 | — | 0.400 | 2,500 | 4.94 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 4.231 | 6,144 | 8.845 | — | 0.558 | 1,794 | 5.94 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 3.498 | 8,192 | 9.004 | — | 0.462 | 2,165 | 7.21 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 3.477 | 8,192 | 4.040 | — | 0.441 | 2,269 | 7.60 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 1.505 | 16,384 | 3.659 | — | 0.223 | 4,475 | 5.25 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 35.511 | 256 | 38.493 | — | 35.782 | 28 | 7.77 | 1.000 | 0.996 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.964 | 1,024 | 1.177 | — | 0.955 | 1,047 | 5.61 | 0.988 | 0.984 |
| Qdrant Edge exact (FP32) | 1 | none | 34.399 | 256 | 35.466 | — | 34.534 | 29 | 4.18 | 1.000 | 0.996 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.611 | 1,024 | 1.852 | — | 1.602 | 624 | 2.25 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 1 | none | 54.303 | 256 | 55.339 | — | 54.519 | 18 | 2.56 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 5.420 | 256 | 6.111 | — | 5.474 | 183 | 7.50 | 0.996 | 1.000 |

*Track `nt_batch`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 47.222 | 32 | — | — | 5.952 | 168 | 7.85 | 1.000 | 0.996 |
| FAISS Flat (exact FP32) | 256 | native | 676.534 | 1 | — | 676.534 | 2.643 | 378 | 7.92 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 8 | native | 1.125 | 512 | 1.756 | — | 0.145 | 6,888 | 6.66 | 0.914 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 26.861 | 20 | — | — | 0.105 | 9,537 | 7.69 | 0.914 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 6.650 | 128 | 8.497 | — | 0.834 | 1,199 | 5.73 | 0.988 | 0.984 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 204.982 | 4 | — | — | 0.800 | 1,250 | 5.80 | 0.988 | 0.984 |
| Qdrant Edge exact (FP32) | 8 | native | 186.010 | 32 | — | — | 23.250 | 43 | 4.01 | 1.000 | 0.996 |
| Qdrant Edge exact (FP32) | 256 | native | 5153.847 | 1 | — | 5153.847 | 20.132 | 50 | 4.01 | 1.000 | 0.996 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 10.707 | 128 | 11.233 | — | 1.336 | 748 | 2.31 | 0.984 | 0.980 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 167.446 | 4 | — | — | 0.652 | 1,533 | 4.48 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 8 | native | 297.335 | 32 | — | — | 37.234 | 27 | 2.57 | 1.000 | 0.996 |
| Qdrant exact (FP32, gRPC) | 256 | native | 3250.828 | 1 | — | 3250.828 | 12.699 | 79 | 7.04 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 8 | native | 9.994 | 64 | — | — | 1.252 | 799 | 7.53 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 303.156 | 2 | — | — | 1.184 | 844 | 7.67 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.903 | 640 | 1.289 | — | 0.115 | 8,662 | 4.81 | 0.930 | 0.926 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 21.649 | 24 | — | — | 0.086 | 11,679 | 6.20 | 0.930 | 0.926 |

*Track `nt_concurrent`, 8 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x8 callers | none | 276.948 | 2,048 | 341.989 | — | 34.623 | 29 | 7.97 | 1.000 | 0.996 |
| FAISS Flat (exact FP32), threads=1 | 1 x8 callers | none | 149.115 | 2,048 | 154.941 | — | 18.851 | 53 | 7.90 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x8 callers | none | 0.857 | 32,768 | 1.353 | — | 0.111 | 8,991 | 7.71 | 0.914 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x8 callers | none | 4.701 | 8,192 | 9.795 | — | 0.619 | 1,616 | 6.02 | 0.984 | 0.980 |
| Qdrant exact (FP32, gRPC) | 1 x8 callers | none | 151.994 | 2,048 | 220.999 | — | 19.159 | 52 | 7.97 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x8 callers | none | 16.813 | 2,048 | 561.015 | — | 5.241 | 191 | 7.79 | 0.996 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x8 callers | none | 36.780 | 2,048 | 38.254 | — | 4.605 | 217 | 7.96 | 0.996 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x8 callers | none | 0.525 | 49,152 | 0.952 | — | 0.068 | 14,605 | 7.44 | 0.930 | 0.926 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 8 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 8T | 0.019 | 0.027 | 51,205 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.094 | 0.143 | 10,183 | 3.60 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 8T | 0.088 | 0.133 | 10,970 | 3.61 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.145 | 0.174 | 6,767 | 1.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (8T) | 8T | 0.059 | 0.081 | 16,527 | 1.01 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 8T | 0.118 | 0.133 | 8,291 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.121 | 0.170 | 7,900 | 3.92 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 8T | 0.138 | 0.177 | 7,204 | 3.94 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.602 | 0.632 | 1,660 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (8T) | 8T | 0.149 | 0.176 | 6,650 | 1.00 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 8T | 1.215 | 1.328 | 817 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.359 | 0.398 | 2,772 | 4.19 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 8T | 0.494 | 0.583 | 2,008 | 4.10 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 7.170 | 7.514 | 139 | 1.02 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (8T) | 8T | 0.221 | 0.289 | 4,447 | 2.99 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 8T | 3.809 | 6.048 | 259 | 7.85 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 8T | 0.594 | 0.742 | 1,682 | 4.07 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 8T | 3.632 | 3.731 | 276 | 4.24 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 24.023 | 24.952 | 42 | 4.67 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (8T) | 8T | 0.628 | 0.839 | 1,550 | 6.07 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 21.13 | 20.5–21.4 (n=3) | 12.12 | 8.2 | 624.7 | 624.7 | 16.1 | 616.8 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 194.38 | 193.9–199.1 (n=3) | 7.42 | 622.6 | 11.6 | 11.6 | 631.7 | 2.5 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 38.87 | 38.7–39.7 (n=3) | 1.83 | 175.5 | 34.1 | 309.7 | 177.5 | 307.7 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 50.05 | 48.8–50.2 (n=3) | 1.84 | 184.8 | 24.9 | 294.4 | 187.3 | 291.9 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 28.18 | 28.0–28.6 (n=3) | 53.57 | 21.6 | 651.0 | 651.0 | 54.3 | 618.3 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 32.76 | 32.6–33.5 (n=3) | 3273.43 | 646.8 | 34.2 | 34.2 | 58.3 | 622.7 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 21.73 | 21.6–22.3 (n=3) | 2.43 | 7.6 | 164.1 | 164.1 | 16.5 | 155.2 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 68.51 | 64.8–69.8 (n=3) | 2.35 | 161.2 | 11.6 | 11.6 | 170.9 | 1.8 | 100.0 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 15.68 | 15.6–16.3 (n=3) | 0.99 | 46.0 | 69.8 | 79.5 | 47.8 | 77.6 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 26.97 | 26.8–27.9 (n=3) | 1.08 | 55.4 | 49.9 | 80.6 | 57.7 | 78.3 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 28.40 | 28.3–32.6 (n=3) | 12.60 | 21.6 | 190.0 | 190.0 | 54.2 | 157.4 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 30.93 | 30.7–32.2 (n=3) | 1799.77 | 180.6 | 34.5 | 34.5 | 55.9 | 159.3 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 21.71 | 20.1–21.9 (n=3) | 14.80 | 11.3 | 522.4 | 522.4 | 16.1 | 517.6 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 160.42 | 157.4–161.4 (n=3) | 10.64 | 523.3 | 11.2 | 11.2 | 529.0 | 5.6 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_index_mmap | 38.69 | 37.6–39.5 (n=3) | 2.40 | 161.4 | 61.5 | 258.7 | 163.3 | 256.7 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 146.60 | 141.4–147.0 (n=3) | 1.70 | 251.0 | 63.7 | 268.8 | 253.1 | 266.7 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 46.44 | 46.3–47.4 (n=3) | 48.97 | 47.9 | 573.0 | 573.0 | 97.3 | 523.6 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 56.19 | 52.7–62.1 (n=3) | 15912.73 | 600.6 | 32.4 | 32.4 | 92.9 | 540.2 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 102.7 | 2.665 | 0.192 | 0.014 | 0.013 | 0.004 |
| ultrafine (every_op) | 105.5 | 3.959 | 0.202 | 1.087 | 1.037 | 0.982 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 737.94 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.92 | 5.11 | 203.3 |
| Qdrant 1.20 delete (gRPC) | 1.13 | 3.89 | 762.6 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.599 | 106.5 | 0.855 | 0.920 | 0.881 | 0.939 | 1.856 | 2.815 |
| every_op | 1.818 | 108.2 | 0.875 | 2.233 | 0.918 | 1.047 | 2.671 | 3.202 |
| group_commit | 1.979 | 107.9 | 0.887 | 2.164 | 0.947 | 1.023 | 1.855 | 2.851 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 6.09 | 0.950 | 1.330 | 0.856 | 0.4035 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 6.09 | 4.623 | 5.088 | 0.974 | 0.4057 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.41 | 1.470 | 1.793 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 2.41 | 0.899 | 1.209 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 8T | 6.09 | 0.599 | 0.982 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.41 | 0.421 | 0.716 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 8T | 0.62 | 0.350 | 0.420 | 0.980 | 0.7199 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 8T | 0.62 | 0.426 | 0.518 | 0.983 | 0.7202 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.27 | 0.317 | 0.391 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 8T | 0.27 | 0.316 | 0.386 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 8T | 0.62 | 0.104 | 0.170 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.27 | 0.060 | 0.115 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.30 | 0.36 | 3,324 | 1.000 | 1.21 | 1.75 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.37 | 0.51 | 2,638 | 1.000 | 1.33 | 1.38 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.28 | 0.42 | 3,378 | 1.000 | 1.24 | 1.69 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.56 | 1.14 | 13,480 | 1.000 | 1.46 | 1.74 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.70 | 1.34 | 10,810 | 1.000 | 1.50 | 1.72 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.64 | 1.06 | 12,202 | 1.000 | 1.81 | 1.96 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.67 | 0.80 | 1,488 | 1.000 | 1.56 | 1.74 |
| 10% | 1 | rig-qdrant exact (FP32) | 1.94 | 2.83 | 507 | 1.000 | 1.94 | 2.03 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.29 | 0.37 | 3,414 | 0.990 | 1.19 | 1.26 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.43 | 3.06 | 5,256 | 1.000 | 1.90 | 2.50 |
| 10% | 8 | rig-qdrant exact (FP32) | 3.62 | 6.76 | 2,130 | 1.000 | 2.83 | 4.17 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 1.12 | 2.06 | 7,194 | 0.990 | 1.97 | 2.11 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.78 | 0.96 | 1,273 | 1.000 | 1.58 | 1.78 |
| none | 1 | rig-qdrant exact (FP32) | 8.65 | 8.86 | 115 | 1.000 | 1.58 | 1.69 |
| none | 1 | rig-ultrafine (mmap, coal) | 0.57 | 0.69 | 1,744 | 1.000 | 1.39 | 1.65 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.60 | 3.38 | 4,705 | 1.000 | 1.91 | 2.52 |
| none | 8 | rig-qdrant exact (FP32) | 14.96 | 21.03 | 528 | 1.000 | 3.03 | 4.92 |
| none | 8 | rig-ultrafine (mmap, coal) | 1.69 | 2.09 | 4,658 | 1.000 | 2.13 | 2.56 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 73 | — | 226 / 3.1 | no full barrier per write (1.15 ms): kill -9 safe | 133.39 | 89.62 | 41.23 | 59.91 | 396.5 | 149.2 | 417 | 180 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 19 | — | 66 / 3.2 | none (in-memory; save writes a snapshot) | 500.02 | 230.73 | 351.24 | 532.89 | 549.1 | 549.3 | 549 | 61 | — | 0/0 |
| Mem0 Qdrant (server) | 2,387 | — | 7168 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.98 | 4.16 | 4.68 | 4.41 | 4.2 | 10.4 | 18 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 8,721 | — | 26171 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.87 | 0.58 | 0.76 | 0.78 | 1.4 | 2.8 | 117 | 16 | 4 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,694 | — | 5091 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.35 | 8.13 | 9.20 | 9.17 | 0.5 | 12.4 | 51 | 5 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 5,357 | — | 16079 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.42 | 2.23 | 2.24 | 2.46 | 0.8 | 5.1 | 117 | 8 | 2 | 0/0 |
| UltrafineMem0VectorStore (none) | 8,303 | — | 24916 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.99 | 0.57 | 0.74 | 0.81 | 1.6 | 1.4 | 110 | 16 | 4 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 25.127 | 26.084 | 40 | 1.000 |
| 10,000 | Mem0 Qdrant | 0.917 | 1.123 | 1,080 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.181 | 0.234 | 5,380 | 1.000 |
| 50,000 | Mem0 ChromaDB | 116.370 | 196.871 | 8 | 1.000 |
| 50,000 | Mem0 Qdrant | 4.001 | 14.399 | 216 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.493 | 0.636 | 2,019 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 11494.21 | 11379.03 | 113.790 | 1.01x | 1.000 |
| Mem0 Qdrant | 518.57 | 66.31 | 0.663 | 7.82x | 1.000 |
| UltrafineMem0VectorStore | 46.80 | 8.08 | 0.081 | 5.79x | 0.990 |

## AMD EPYC 9B45 (4c, x86_64) (x86_64, 4 cores, 30 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.09 | 9.091 | 9.796 | 110 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.07 | 2.922 | 3.339 | 340 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.36 | 1.193 | 3.049 | 779 | 1.01 | 0.9960 | 0.960 | 0.960 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.36 | 0.525 | 1.309 | 1,737 | 1.02 | 0.9780 | 0.670 | 0.780 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 7.87 | 0.204 | 0.262 | 4,862 | 1.00 | 0.9940 | 0.950 | 0.950 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.19 | 2.226 | 2.567 | 450 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 1.63 | 2.264 | 2.605 | 438 | 1.02 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 11.37 | 0.160 | 0.203 | 6,180 | 1.00 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 0.83 | 84.464 | 87.029 | 12 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 0.73 | 26.273 | 28.488 | 38 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 5.17 | 9.620 | 19.509 | 99 | 1.00 | 0.9935 | 0.945 | 0.935 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 5.01 | 5.724 | 9.669 | 169 | 1.00 | 0.9730 | 0.665 | 0.750 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 235.38 | 0.579 | 0.718 | 1,742 | 1.01 | 0.9940 | 0.950 | 0.945 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 12.65 | 20.868 | 25.535 | 47 | 1.00 | 0.9995 | 0.990 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 190.96 | 0.261 | 0.383 | 3,827 | 1.02 | 0.9885 | 0.930 | 0.925 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 195.45 | 2.420 | 4.466 | 394 | 1.00 | 0.9990 | 0.995 | 0.985 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.17 | 14.336 | 14.676 | 70 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.15 | 5.502 | 5.932 | 180 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 0.66 | 2.117 | 4.510 | 449 | 1.00 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.63 | 0.854 | 1.928 | 1,104 | 1.01 | 0.9880 | 0.830 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 17.59 | 0.400 | 0.512 | 2,549 | 1.01 | 0.9970 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 2.61 | 3.802 | 5.172 | 256 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 3.54 | 3.920 | 4.501 | 254 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 22.80 | 0.259 | 0.336 | 3,900 | 1.00 | 0.9970 | 0.980 | 0.980 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.14 | 13.301 | 14.940 | 75 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.13 | 5.242 | 5.310 | 191 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 1.31 | 5.510 | 7.370 | 179 | 1.00 | 0.9978 | 0.988 | 0.978 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 1.26 | 2.955 | 4.044 | 334 | 1.00 | 0.9688 | 0.696 | 0.698 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 50.72 | 0.162 | 0.196 | 6,259 | 1.01 | 0.9912 | 0.926 | 0.920 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 2.81 | 3.636 | 4.625 | 268 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 70.82 | 0.127 | 0.158 | 7,973 | 1.01 | 0.9926 | 0.934 | 0.932 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.330 | 256 | 3.661 | — | 3.324 | 301 | 0.99 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 2.349 | 256 | 2.537 | — | 2.362 | 423 | 0.99 | 0.980 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 72.488 | 256 | 85.259 | — | 74.293 | 13 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 20.493 | 256 | 23.277 | — | 20.767 | 48 | 1.00 | 0.992 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 1T | 0.009 | 0.014 | 105,085 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.029 | 0.035 | 34,317 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.027 | 0.033 | 36,591 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.125 | 0.144 | 7,848 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.123 | 0.140 | 8,027 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.051 | 0.060 | 19,307 | 1.02 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.056 | 0.061 | 17,791 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.072 | 0.080 | 13,731 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.100 | 0.110 | 10,012 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.427 | 0.447 | 2,337 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.462 | 0.483 | 2,163 | 0.98 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.105 | 0.118 | 9,473 | 0.98 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 0.631 | 0.686 | 1,574 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.353 | 0.427 | 2,838 | 1.00 | 0.999 | 0.990 | 0.980 |
| 10% | Qdrant Edge exact (FP32) | 1T | 1.226 | 1.392 | 811 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 2.927 | 5.755 | 320 | 1.02 | 0.992 | 0.940 | 0.930 |
| 10% | pgvector exact (FP32) | srv | 8.092 | 8.535 | 126 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.295 | 0.325 | 3,378 | 0.99 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 1T | 8.687 | 8.893 | 115 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.439 | 0.506 | 2,297 | 0.99 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge exact (FP32) | 1T | 7.737 | 8.182 | 129 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 2.546 | 4.003 | 381 | 0.99 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 47.438 | 50.794 | 21 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 2.442 | 3.570 | 395 | 0.99 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

> **Warning: poor scaling on this machine.** From 1 to 4 threads these exact scans gain less than 1.2x for one query, with their threads busy. Compare engines within this table, not with other machines or runs.
>
> - arxiv_100k_768d, FAISS IndexFlatIP (FP32): 9.091 -> 8.817 ms (1.03x, 3.99 active cores)
> - arxiv_100k_768d, ultrafine VerifiedIndex (ord, mmap): 2.226 -> 1.905 ms (1.17x, 3.77 active cores)
> - arxiv_100k_768d, ultrafine VerifiedStore (cosine, mmap): 2.264 -> 2.210 ms (1.02x, 3.69 active cores)
> - arxiv_1m_768d, FAISS IndexFlatIP (FP32): 84.464 -> 85.461 ms (0.99x, 3.99 active cores)
> - arxiv_1m_768d, ultrafine VerifiedIndex (ord, mmap): 20.868 -> 19.024 ms (1.10x, 3.95 active cores)
> - dbpedia_100k_1536d, FAISS IndexFlatIP (FP32): 14.336 -> 19.251 ms (0.74x, 3.99 active cores)
> - dbpedia_100k_1536d, ultrafine VerifiedIndex (ord, mmap): 3.802 -> 4.278 ms (0.89x, 3.88 active cores)
> - dbpedia_100k_1536d, ultrafine VerifiedStore (cosine, mmap): 3.920 -> 4.412 ms (0.89x, 3.85 active cores)
> - sift_1m_128d_l2, FAISS IndexFlatL2 (FP32): 13.301 -> 25.053 ms (0.53x, 3.98 active cores)
> - sift_1m_128d_l2, ultrafine VerifiedStore (l2, mmap): 3.636 -> 3.261 ms (1.11x, 3.87 active cores)

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.09 | 8.817 | 10.189 | 113 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 6.61 | 0.235 | 0.330 | 4,156 | 2.92 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.47 | 1.905 | 2.715 | 513 | 3.77 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 0.87 | 2.210 | 3.108 | 450 | 3.69 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 0.83 | 85.461 | 97.335 | 12 | 3.99 | 0.9995 | 1.000 | 0.990 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 149.78 | 0.857 | 1.269 | 1,173 | 3.67 | 0.9970 | 0.970 | 0.965 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 880.0 | 5.70 | 19.024 | 21.305 | 52 | 3.95 | 0.9995 | 0.990 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 195.45 | 1.408 | 1.831 | 635 | 1.87 | 0.9990 | 0.990 | 0.985 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.17 | 19.251 | 23.591 | 51 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 13.58 | 0.532 | 0.678 | 1,912 | 2.86 | 0.9970 | 0.970 | 0.970 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 174.4 | 1.00 | 4.278 | 5.011 | 233 | 3.88 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 1.92 | 4.412 | 5.764 | 223 | 3.85 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.14 | 25.053 | 30.088 | 39 | 3.98 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 40.43 | 0.169 | 0.198 | 6,005 | 3.11 | 0.9972 | 0.982 | 0.970 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 3.14 | 3.261 | 4.218 | 302 | 3.87 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.729 | 256 | 4.040 | — | 3.716 | 269 | 1.01 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.112 | 4,096 | 0.230 | — | 0.130 | 7,686 | 3.22 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.448 | 1,024 | 0.838 | — | 0.488 | 2,048 | 3.26 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 0.541 | 1,024 | 0.711 | — | 0.549 | 1,821 | 1.44 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.361 | 512 | 1.800 | — | 1.368 | 731 | 1.74 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 1.481 | 512 | 1.932 | — | 1.524 | 656 | 3.32 | 0.980 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 8.361 | 64 | — | — | 1.043 | 959 | 4.01 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 255.735 | 2 | — | — | 0.999 | 1,001 | 4.01 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 2.314 | 256 | 2.835 | — | 0.290 | 3,447 | 4.02 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 67.921 | 8 | — | — | 0.268 | 3,725 | 4.02 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.630 | 640 | 1.223 | — | 0.095 | 10,531 | 2.82 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 17.760 | 24 | — | — | 0.070 | 14,320 | 3.04 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 1.342 | 320 | 2.624 | — | 0.179 | 5,581 | 3.30 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 34.314 | 14 | — | — | 0.135 | 7,399 | 3.48 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 3.443 | 256 | 3.838 | — | 0.430 | 2,323 | 1.37 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 89.216 | 8 | — | — | 0.379 | 2,635 | 1.34 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 8 | native | 5.061 | 96 | — | — | 0.636 | 1,572 | 1.56 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 112.690 | 4 | — | — | 0.499 | 2,002 | 1.60 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.944 | 256 | 3.054 | — | 0.250 | 3,993 | 3.31 | 0.980 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 16.386 | 25 | — | — | 0.085 | 11,793 | 2.24 | 0.980 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 2.660 | 256 | 4.177 | — | 0.345 | 2,895 | 3.39 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 79.103 | 8 | — | — | 0.307 | 3,253 | 3.31 | 1.000 | 0.992 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 4.034 | 3,072 | 4.592 | — | 1.011 | 989 | 3.92 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 3.692 | 4,096 | 4.269 | — | 0.930 | 1,075 | 3.94 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x4 callers | none | 1.018 | 12,288 | 1.619 | — | 0.260 | 3,840 | 3.95 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 1.180 | 12,288 | 2.534 | — | 0.325 | 3,076 | 2.76 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 2.685 | 4,864 | 5.504 | — | 0.738 | 1,355 | 3.16 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 4.917 | 3,072 | 9.183 | — | 1.226 | 816 | 3.90 | 0.980 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 2.918 | 4,096 | 4.018 | — | 0.742 | 1,348 | 3.93 | 0.980 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.122 | 12,288 | 2.483 | — | 0.311 | 3,216 | 3.28 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 90.122 | 256 | 100.692 | — | 90.588 | 11 | 3.99 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.765 | 1,024 | 1.211 | — | 0.768 | 1,302 | 3.73 | 0.965 | 0.961 |
| Qdrant Edge exact (FP32) | 1 | none | 67.261 | 256 | 77.309 | — | 68.080 | 15 | 3.96 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.388 | 1,024 | 1.771 | — | 1.372 | 729 | 1.95 | 0.992 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 | none | 73.680 | 256 | 95.581 | — | 74.491 | 13 | 3.47 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 18.945 | 256 | 20.784 | — | 19.031 | 53 | 3.94 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 110.808 | 32 | — | — | 13.981 | 72 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 1888.979 | 1 | — | 1888.979 | 7.379 | 136 | 3.96 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 2.176 | 256 | 3.638 | — | 0.278 | 3,596 | 3.98 | 0.910 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 66.057 | 8 | — | — | 0.262 | 3,816 | 3.95 | 0.910 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 5.871 | 128 | 8.379 | — | 0.742 | 1,347 | 3.71 | 0.965 | 0.961 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 203.499 | 4 | — | — | 0.787 | 1,270 | 3.75 | 0.965 | 0.961 |
| Qdrant Edge exact (FP32) | 8 | native | 99.704 | 32 | — | — | 12.457 | 80 | 3.96 | 0.996 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 2671.575 | 1 | — | 2671.575 | 10.436 | 96 | 3.96 | 0.996 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 9.356 | 128 | 11.004 | — | 1.169 | 855 | 2.44 | 0.992 | 0.988 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 255.275 | 4 | — | — | 0.992 | 1,008 | 3.07 | 0.992 | 0.988 |
| Qdrant exact (FP32, gRPC) | 8 | native | 121.703 | 32 | — | — | 15.284 | 65 | 3.05 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 3243.322 | 1 | — | 3243.322 | 12.669 | 79 | 3.06 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 21.023 | 32 | — | — | 2.622 | 381 | 3.87 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 279.887 | 2 | — | — | 1.093 | 915 | 3.88 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 0.953 | 640 | 1.376 | — | 0.121 | 8,238 | 3.31 | 0.926 | 0.922 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 25.958 | 20 | — | — | 0.102 | 9,826 | 3.72 | 0.926 | 0.922 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 319.980 | 1,024 | 363.044 | — | 80.293 | 12 | 3.99 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 195.381 | 1,024 | 270.879 | — | 47.910 | 21 | 3.98 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x4 callers | none | 1.048 | 12,288 | 1.656 | — | 0.268 | 3,734 | 3.96 | 0.910 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 3.154 | 4,096 | 6.352 | — | 0.828 | 1,207 | 3.56 | 0.992 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 271.977 | 1,024 | 387.644 | — | 68.143 | 15 | 3.97 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 56.409 | 1,024 | 337.063 | — | 18.800 | 53 | 3.97 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 41.447 | 1,024 | 65.634 | — | 9.842 | 102 | 3.92 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.377 | 32,768 | 0.584 | — | 0.099 | 10,144 | 3.87 | 0.926 | 0.922 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 4T | 0.009 | 0.013 | 108,316 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.034 | 0.053 | 29,238 | 2.51 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T | 0.029 | 0.041 | 33,688 | 2.46 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.097 | 0.107 | 10,185 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T | 0.051 | 0.061 | 19,305 | 1.03 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.057 | 0.064 | 17,404 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.050 | 0.062 | 19,345 | 2.65 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 4T | 0.066 | 0.074 | 15,014 | 2.68 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.411 | 0.423 | 2,431 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (4T) | 4T | 0.107 | 0.120 | 9,337 | 1.01 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 0.675 | 0.738 | 1,477 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.289 | 0.343 | 3,463 | 2.14 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 4T | 0.667 | 0.797 | 1,482 | 2.03 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 8.064 | 8.457 | 124 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (4T) | 4T | 0.211 | 0.250 | 4,813 | 1.86 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 4T | 8.137 | 9.772 | 121 | 3.99 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.443 | 0.565 | 2,244 | 2.77 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 4T | 7.131 | 7.966 | 139 | 2.41 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 23.080 | 24.236 | 43 | 3.73 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T | 1.855 | 2.351 | 532 | 3.66 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 22.07 | 21.5–22.4 (n=3) | 34.27 | 8.5 | 630.9 | 630.9 | 22.1 | 617.3 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 202.83 | 201.0–205.6 (n=3) | 15.42 | 622.9 | 16.5 | 16.5 | 636.4 | 3.0 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 32.27 | 31.5–32.9 (n=3) | 8.18 | 175.3 | 35.2 | 310.7 | 178.6 | 307.4 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 40.99 | 39.3–41.3 (n=3) | 6.07 | 184.6 | 25.8 | 295.3 | 188.2 | 291.7 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 27.58 | 26.1–30.1 (n=3) | 45.19 | 21.6 | 655.2 | 655.2 | 57.6 | 619.2 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 30.60 | 29.9–32.9 (n=3) | 2717.15 | 646.7 | 38.1 | 38.1 | 60.9 | 623.9 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 22.11 | 21.7–22.5 (n=3) | 16.11 | 8.3 | 170.1 | 170.1 | 22.1 | 156.3 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 71.89 | 71.8–73.2 (n=3) | 4.50 | 161.9 | 16.5 | 16.5 | 175.6 | 2.7 | 100.0 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 15.15 | 13.7–15.4 (n=3) | 4.31 | 45.7 | 70.8 | 80.5 | 49.0 | 77.2 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 23.49 | 23.5–23.5 (n=3) | 6.69 | 55.1 | 50.7 | 81.5 | 58.6 | 78.0 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 28.16 | 25.6–31.3 (n=3) | 12.62 | 21.5 | 194.1 | 194.1 | 57.5 | 158.1 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 31.27 | 30.8–32.7 (n=3) | 1650.64 | 180.5 | 38.1 | 38.1 | 58.3 | 160.4 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 19.65 | 17.4–22.5 (n=3) | 41.12 | 11.8 | 528.8 | 528.8 | 22.1 | 518.5 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 166.46 | 164.8–177.8 (n=3) | 22.05 | 523.8 | 16.7 | 16.7 | 534.0 | 6.5 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_index_mmap | 33.08 | 30.6–33.5 (n=3) | 11.20 | 161.0 | 62.4 | 259.5 | 164.2 | 256.3 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 129.57 | 123.2–130.0 (n=3) | 4.20 | 250.6 | 64.6 | 269.7 | 254.0 | 266.3 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 40.64 | 40.6–45.8 (n=3) | 44.08 | 47.8 | 577.0 | 577.0 | 100.6 | 524.2 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 49.50 | 48.9–54.3 (n=3) | 14690.91 | 600.6 | 38.1 | 38.1 | 97.9 | 540.8 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 81.4 | 4.146 | 0.185 | 0.012 | 0.012 | 0.003 |
| ultrafine (every_op) | 83.3 | 1.665 | 0.176 | 1.059 | 1.034 | 0.986 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 878.62 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 3.43 | 4.04 | 288.1 |
| Qdrant 1.20 delete (gRPC) | 0.93 | 3.25 | 843.8 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.526 | 82.0 | 0.636 | 0.674 | 0.684 | 0.741 | 1.535 | 1.971 |
| every_op | 1.595 | 81.9 | 0.654 | 2.640 | 0.711 | 0.770 | 5.341 | 5.907 |
| group_commit | 1.954 | 82.6 | 0.728 | 2.016 | 0.687 | 0.782 | 5.325 | 5.917 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 4.84 | 0.621 | 0.867 | 0.853 | 0.4017 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 4.84 | 2.865 | 3.444 | 0.972 | 0.4074 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 1.96 | 1.142 | 1.411 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 1.96 | 0.793 | 1.065 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 4.84 | 0.399 | 0.626 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 1.96 | 0.250 | 0.414 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.53 | 0.176 | 0.216 | 0.983 | 0.7209 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.53 | 0.236 | 0.276 | 0.987 | 0.7220 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.20 | 0.216 | 0.260 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 0.20 | 0.213 | 0.262 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.53 | 0.064 | 0.107 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.20 | 0.044 | 0.077 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.13 | 0.17 | 7,643 | 1.000 | 1.12 | 1.60 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.16 | 0.29 | 5,795 | 1.000 | 1.19 | 1.92 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.18 | 0.31 | 4,978 | 1.000 | 1.14 | 1.36 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.31 | 0.71 | 23,659 | 1.000 | 1.26 | 2.10 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.42 | 0.96 | 17,689 | 1.000 | 1.38 | 2.77 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.69 | 1.36 | 11,238 | 1.000 | 1.92 | 3.05 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.43 | 0.55 | 2,301 | 1.000 | 1.37 | 1.89 |
| 10% | 1 | rig-qdrant exact (FP32) | 1.71 | 2.08 | 609 | 1.000 | 1.93 | 2.04 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.29 | 0.56 | 3,161 | 0.990 | 1.37 | 1.60 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.91 | 2.04 | 8,175 | 1.000 | 1.63 | 2.12 |
| 10% | 8 | rig-qdrant exact (FP32) | 4.11 | 8.44 | 1,860 | 1.000 | 3.38 | 5.29 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 1.30 | 2.84 | 5,844 | 0.990 | 2.00 | 2.27 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.46 | 0.55 | 2,184 | 0.980 | 1.42 | 1.58 |
| none | 1 | rig-qdrant exact (FP32) | 9.69 | 12.53 | 102 | 1.000 | 1.69 | 2.03 |
| none | 1 | rig-ultrafine (mmap, coal) | 1.39 | 1.87 | 693 | 1.000 | 2.40 | 2.84 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.09 | 2.48 | 6,816 | 0.980 | 1.75 | 2.21 |
| none | 8 | rig-qdrant exact (FP32) | 35.51 | 54.76 | 233 | 1.000 | 3.11 | 4.85 |
| none | 8 | rig-ultrafine (mmap, coal) | 3.13 | 4.43 | 2,590 | 1.000 | 2.61 | 3.67 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 115 | — | 348 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 38.83 | 31.36 | 23.05 | 9.85 | 104.6 | 61.8 | 349 | 72 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 23 | — | 72 / 3.2 | none (in-memory; save writes a snapshot) | 61.12 | 70.68 | 299.58 | 69.51 | 353.3 | 502.5 | 507 | 52 | — | 0/0 |
| Mem0 Qdrant (server) | 1,584 | — | 4755 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.29 | 1.92 | 3.10 | 2.91 | 7.1 | 14.1 | 21 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 12,467 | — | 37404 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.38 | 0.14 | 0.10 | 0.10 | 0.9 | 2.1 | 101 | 8 | 5 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,749 | — | 5250 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.20 | 3.87 | 4.40 | 4.30 | 0.5 | 8.6 | 43 | 0 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 3,642 | — | 10929 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.31 | 2.03 | 1.54 | 1.32 | 0.6 | 3.3 | 104 | 4 | 2 | 0/0 |
| UltrafineMem0VectorStore (none) | 9,044 | — | 27135 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.50 | 0.13 | 0.08 | 0.10 | 2.0 | 0.3 | 107 | 6 | 4 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 21.021 | 21.535 | 48 | 1.000 |
| 10,000 | Mem0 Qdrant | 1.181 | 2.903 | 684 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.127 | 0.237 | 7,384 | 1.000 |
| 50,000 | Mem0 ChromaDB | 98.269 | 166.811 | 9 | 1.000 |
| 50,000 | Mem0 Qdrant | 2.416 | 5.748 | 381 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.331 | 0.616 | 2,738 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 9856.06 | 9779.63 | 97.796 | 1.01x | 1.000 |
| Mem0 Qdrant | 338.95 | 64.13 | 0.641 | 5.29x | 1.000 |
| UltrafineMem0VectorStore | 34.05 | 9.21 | 0.092 | 3.70x | 0.990 |

## INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.30GHz (4c, x86_64) (x86_64, 4 cores, 29 GB, Linux 7.0)

### Core Budget: `t1`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 307.2 | 0.16 | 19.359 | 20.247 | 52 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 76.8 | 0.15 | 3.860 | 5.345 | 255 | 1.01 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 307.2 | 0.53 | 1.612 | 5.042 | 552 | 0.99 | 0.9960 | 0.960 | 0.960 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 76.8 | 0.54 | 0.666 | 1.425 | 1,420 | 1.01 | 0.9780 | 0.670 | 0.780 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 384.0 | 10.34 | 0.274 | 0.363 | 3,597 | 1.01 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 88.0 | 1.59 | 2.975 | 4.387 | 330 | 0.99 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 88.0 | 2.25 | 3.090 | 3.308 | 323 | 1.02 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 422.4 | 12.40 | 0.228 | 0.301 | 4,350 | 1.00 | 0.9930 | 0.950 | 0.950 | No (heuristic) |

**arxiv_1m_768d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 3072.0 | 1.55 | 210.866 | 218.827 | 5 | 1.00 | 1.0000 | 1.000 | 0.995 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 768.0 | 1.44 | 127.159 | 135.362 | 8 | 1.00 | 1.0000 | 1.000 | 0.995 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 3072.0 | 7.86 | 18.055 | 43.323 | 51 | 1.00 | 0.9925 | 0.935 | 0.925 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 768.0 | 7.96 | 5.017 | 14.459 | 177 | 1.00 | 0.9725 | 0.660 | 0.745 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 3840.0 | 296.61 | 0.825 | 0.942 | 1,233 | 0.99 | 0.9950 | 0.970 | 0.965 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 880.0 | 16.55 | 60.344 | 73.143 | 16 | 1.00 | 0.9995 | 0.990 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 4194.7 | 220.61 | 0.392 | 0.543 | 2,539 | 1.02 | 0.9890 | 0.930 | 0.925 | No (heuristic) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 244.47 | 3.669 | 4.175 | 277 | 0.99 | 0.9975 | 0.985 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 1T | 614.4 | 0.31 | 41.580 | 45.938 | 24 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 153.6 | 0.29 | 18.409 | 20.495 | 55 | 1.00 | 1.0000 | 1.000 | 1.000 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 614.4 | 1.00 | 2.999 | 9.799 | 287 | 1.02 | 0.9970 | 0.970 | 0.970 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 153.6 | 0.99 | 1.120 | 2.568 | 845 | 1.00 | 0.9880 | 0.830 | 0.880 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 768.0 | 19.53 | 0.490 | 0.633 | 2,076 | 1.02 | 0.9960 | 0.970 | 0.970 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 1T | 174.4 | 3.22 | 9.464 | 10.273 | 105 | 1.00 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 1T | 174.4 | 4.63 | 9.429 | 11.079 | 106 | 1.01 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 805.3 | 26.23 | 0.448 | 0.624 | 2,253 | 1.00 | 0.9960 | 0.970 | 0.970 | No (heuristic) |

**sift_1m_128d_l2**

*Track `1t_q1`, 1 core*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 1T | 512.0 | 0.26 | 41.239 | 45.197 | 24 | 1.00 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| FAISS SQ8 + 3x rescore (top-30) | 1T | 128.0 | 0.21 | 17.609 | 20.978 | 58 | 1.00 | 0.9990 | 1.000 | 0.988 | No (heuristic) |
| PDX IVF F32 all probes | 1T | 512.0 | 2.05 | 6.425 | 11.764 | 146 | 1.00 | 0.9978 | 0.988 | 0.978 | No (ADSampling) |
| PDX IVF SQ8 all probes | 1T | 128.0 | 2.09 | 2.321 | 3.376 | 416 | 1.01 | 0.9688 | 0.696 | 0.698 | No (ADSampling) |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 1T | 640.0 | 57.42 | 0.203 | 0.242 | 5,004 | 1.00 | 0.9920 | 0.936 | 0.928 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 1T | 160.0 | 3.65 | 7.283 | 9.358 | 134 | 1.00 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |
| zvec HNSW+INT8 (ef=128, refine=3x) | 1T | 988.4 | 66.12 | 0.179 | 0.283 | 5,627 | 1.03 | 0.9920 | 0.934 | 0.926 | No (heuristic) |

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 4.188 | 256 | 4.413 | — | 4.194 | 238 | 1.00 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 3.569 | 256 | 3.744 | — | 3.557 | 281 | 1.00 | 0.980 | 1.000 |

**arxiv768_1m — filter: `none`**

*Track `1t_q1`, 1 core*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 208.860 | 256 | 215.634 | — | 209.172 | 5 | 1.00 | 1.000 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 59.952 | 256 | 64.187 | — | 60.207 | 17 | 1.00 | 0.992 | 1.000 |

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `1t_q1`, 1 core*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 1T | 0.014 | 0.020 | 73,435 | 1.02 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.045 | 0.055 | 22,386 | 1.01 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 1T | 0.042 | 0.051 | 23,682 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector HNSW (efS=128, iterative) | srv | 0.192 | 0.219 | 5,095 | 0.99 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.189 | 0.216 | 5,245 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (1T) | 1T | 0.064 | 0.079 | 15,359 | 1.01 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 1T | 0.107 | 0.122 | 9,175 | 1.02 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.109 | 0.123 | 9,102 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 1T | 0.196 | 0.215 | 5,028 | 1.03 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector HNSW (efS=128, iterative) | srv | 0.775 | 0.833 | 1,289 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.820 | 0.882 | 1,217 | 0.99 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (1T) | 1T | 0.165 | 0.190 | 6,011 | 1.03 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 1T | 0.995 | 1.023 | 1,005 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.562 | 0.677 | 1,784 | 1.01 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 1T | 1.541 | 1.579 | 652 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector HNSW (efS=128, iterative) | srv | 3.628 | 7.678 | 253 | 1.00 | 0.992 | 0.940 | 0.930 |
| 10% | pgvector exact (FP32) | srv | 6.205 | 6.325 | 162 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (1T) | 1T | 0.558 | 0.607 | 1,793 | 0.99 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 1T | 19.726 | 20.470 | 51 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 1T | 0.643 | 0.747 | 1,579 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 1T | 24.367 | 25.557 | 41 | 1.01 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector HNSW (efS=128, iterative) | srv | 3.206 | 4.563 | 309 | 1.00 | 0.999 | 0.990 | 0.990 |
| 100% | pgvector exact (FP32) | srv | 75.777 | 81.673 | 13 | 1.00 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (1T) | 1T | 2.848 | 3.057 | 351 | 1.02 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

### Core Budget: `t4`

#### Standalone Recall / Latency Pareto

**arxiv_100k_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 307.2 | 0.16 | 11.533 | 14.083 | 85 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 384.0 | 9.22 | 0.284 | 0.376 | 3,461 | 2.66 | 0.9990 | 0.990 | 0.990 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 88.0 | 0.64 | 0.939 | 1.275 | 1,042 | 3.46 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 88.0 | 1.25 | 0.960 | 1.153 | 1,026 | 3.45 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**arxiv_1m_768d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 3072.0 | 1.57 | 116.495 | 128.743 | 9 | 3.99 | 0.9995 | 0.995 | 0.990 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 3840.0 | 189.77 | 0.781 | 1.505 | 1,268 | 3.59 | 0.9985 | 0.985 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 880.0 | 7.03 | 16.378 | 18.149 | 61 | 3.87 | 0.9995 | 0.990 | 1.000 | Exact INT16 (Lean spec) |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | srv | 3840.0 | 244.47 | 2.061 | 2.417 | 465 | 1.74 | 0.9975 | 0.985 | 0.975 | No (heuristic) |

**dbpedia_100k_1536d**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatIP (FP32) | 4T | 614.4 | 0.32 | 24.674 | 29.400 | 40 | 3.99 | 1.0000 | 1.000 | 1.000 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 768.0 | 17.52 | 0.526 | 0.655 | 1,923 | 2.54 | 0.9980 | 0.980 | 0.980 | No (heuristic) |
| ultrafine VerifiedIndex (ord, mmap) | 4T | 174.4 | 1.24 | 2.354 | 3.658 | 416 | 3.72 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |
| ultrafine VerifiedStore (cosine, mmap) | 4T | 174.4 | 2.52 | 2.403 | 3.137 | 411 | 3.68 | 1.0000 | 1.000 | 1.000 | Exact INT16 (Lean spec) |

**sift_1m_128d_l2**

*Track `nt_q1`, 4 cores*

| Engine | Threads | RAM MB | Build s | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 | Guarantee |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IndexFlatL2 (FP32) | 4T | 512.0 | 0.26 | 29.940 | 36.126 | 33 | 3.99 | 1.0000 | 1.000 | 0.998 | Exact FP32 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 4T | 640.0 | 46.47 | 0.223 | 0.276 | 4,503 | 2.83 | 0.9968 | 0.978 | 0.966 | No (heuristic) |
| ultrafine VerifiedStore (l2, mmap) | 4T | 160.0 | 2.53 | 2.028 | 2.664 | 486 | 3.78 | 0.9998 | 0.998 | 1.000 | Exact INT16 (Lean spec) |

Only in the 1-core tables: FAISS SQ8 + 3x rescore (top-30), PDX IVF F32 all probes, PDX IVF SQ8 all probes, zvec HNSW+INT8 (ef=128, refine=3x). Reason: one query runs on one thread (no intra-query parallelism).

Qdrant HNSW graphs in this section. arxiv_100k_768d, dbpedia_100k_1536d, sift_1m_128d_l2: plain, no payload index; arxiv_1m_768d: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Batch Throughput

Batch p99 is a dash below 100 timed batches. Batch max is a dash where the run did not record it.

**arxiv768_1m — filter: `1%`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 3.981 | 256 | 4.236 | — | 3.990 | 251 | 1.00 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.281 | 2,048 | 0.477 | — | 0.302 | 3,308 | 3.10 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 1 | none | 0.478 | 1,024 | 0.839 | — | 0.508 | 1,967 | 3.41 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 1.102 | 1,024 | 1.285 | — | 1.108 | 903 | 1.46 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 | none | 1.455 | 512 | 1.674 | — | 1.458 | 686 | 1.65 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 | none | 1.087 | 512 | 1.858 | — | 1.184 | 845 | 3.08 | 0.980 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 8.483 | 64 | — | — | 1.070 | 934 | 4.03 | 1.000 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 271.234 | 2 | — | — | 1.060 | 944 | 3.91 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.988 | 256 | 2.416 | — | 0.251 | 3,988 | 4.00 | 0.027 | 0.027 |
| FAISS HNSW efS128 | 256 | native | 57.548 | 12 | — | — | 0.226 | 4,421 | 4.00 | 0.027 | 0.027 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 0.920 | 512 | 1.684 | — | 0.121 | 8,269 | 3.13 | 1.000 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 23.615 | 20 | — | — | 0.092 | 10,827 | 3.19 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 8 | native | 1.756 | 256 | 3.339 | — | 0.234 | 4,270 | 3.37 | 1.000 | 0.992 |
| Qdrant Edge exact (FP32) | 256 | native | 48.458 | 10 | — | — | 0.190 | 5,269 | 3.55 | 1.000 | 0.992 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 5.540 | 128 | 5.905 | — | 0.691 | 1,447 | 1.29 | 0.996 | 0.988 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 147.670 | 4 | — | — | 0.628 | 1,593 | 1.33 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 8 | native | 6.200 | 96 | — | — | 0.749 | 1,336 | 1.58 | 1.000 | 0.992 |
| Qdrant exact (FP32, gRPC) | 256 | native | 142.971 | 4 | — | — | 0.603 | 1,657 | 1.73 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 8 | native | 1.793 | 288 | 2.818 | — | 0.233 | 4,297 | 3.05 | 0.980 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 20.123 | 22 | — | — | 0.089 | 11,250 | 2.57 | 0.980 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 3.997 | 256 | 5.139 | — | 0.475 | 2,107 | 2.94 | 1.000 | 0.992 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 118.965 | 8 | — | — | 0.463 | 2,158 | 2.97 | 1.000 | 0.992 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 4.108 | 3,072 | 4.483 | — | 1.070 | 935 | 3.87 | 1.000 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 4.100 | 3,072 | 4.385 | — | 1.068 | 936 | 3.86 | 1.000 | 0.992 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.880 | 16,384 | 1.306 | — | 0.224 | 4,467 | 3.95 | 0.027 | 0.027 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 2.135 | 8,192 | 4.170 | — | 0.566 | 1,766 | 2.93 | 0.996 | 0.988 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 2.902 | 4,096 | 5.702 | — | 0.774 | 1,292 | 3.24 | 1.000 | 0.992 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 3.615 | 4,096 | 6.357 | — | 0.918 | 1,090 | 3.81 | 0.980 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 3.566 | 4,096 | 4.081 | — | 0.901 | 1,110 | 3.92 | 0.980 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 1.619 | 8,192 | 3.679 | — | 0.469 | 2,133 | 2.89 | 1.000 | 0.992 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

**arxiv768_1m — filter: `none`**

*Track `nt_q1`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 | none | 116.659 | 256 | 126.071 | — | 116.984 | 9 | 3.99 | 0.996 | 0.992 |
| Qdrant Edge HNSW+INT8 3x | 1 | none | 0.794 | 1,024 | 1.592 | — | 0.817 | 1,224 | 3.55 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 1 | none | 70.070 | 256 | 101.764 | — | 70.783 | 14 | 3.91 | 0.996 | 0.996 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 | none | 2.046 | 1,024 | 2.398 | — | 2.003 | 499 | 1.80 | 0.984 | 0.977 |
| Qdrant exact (FP32, gRPC) | 1 | none | 93.942 | 256 | 102.665 | — | 94.507 | 11 | 2.93 | 0.996 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 | none | 16.549 | 256 | 18.518 | — | 16.588 | 60 | 3.85 | 0.992 | 1.000 |

*Track `nt_batch`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 8 | native | 185.076 | 32 | — | — | 23.179 | 43 | 3.99 | 0.996 | 0.992 |
| FAISS Flat (exact FP32) | 256 | native | 2838.268 | 1 | — | 2838.268 | 11.087 | 90 | 3.96 | 0.996 | 0.992 |
| FAISS HNSW efS128 | 8 | native | 1.991 | 256 | 4.546 | — | 0.264 | 3,786 | 3.94 | 0.910 | 0.906 |
| FAISS HNSW efS128 | 256 | native | 55.863 | 12 | — | — | 0.219 | 4,568 | 3.97 | 0.910 | 0.906 |
| Qdrant Edge HNSW+INT8 3x | 8 | native | 5.878 | 128 | 7.584 | — | 0.742 | 1,347 | 3.77 | 0.980 | 0.977 |
| Qdrant Edge HNSW+INT8 3x | 256 | native | 183.487 | 4 | — | — | 0.716 | 1,396 | 3.85 | 0.980 | 0.977 |
| Qdrant Edge exact (FP32) | 8 | native | 183.604 | 32 | — | — | 22.986 | 44 | 3.95 | 0.996 | 0.996 |
| Qdrant Edge exact (FP32) | 256 | native | 4306.193 | 1 | — | 4306.193 | 16.821 | 59 | 3.95 | 0.996 | 0.996 |
| Qdrant HNSW+INT8 3x (gRPC) | 8 | native | 10.460 | 128 | 13.385 | — | 1.332 | 751 | 2.37 | 0.984 | 0.977 |
| Qdrant HNSW+INT8 3x (gRPC) | 256 | native | 278.261 | 4 | — | — | 1.089 | 919 | 2.79 | 0.984 | 0.977 |
| Qdrant exact (FP32, gRPC) | 8 | native | 241.185 | 32 | — | — | 30.206 | 33 | 2.93 | 0.996 | 0.996 |
| Qdrant exact (FP32, gRPC) | 256 | native | 5515.777 | 1 | — | 5515.777 | 21.546 | 46 | 2.94 | 0.996 | 0.996 |
| ultrafine VerifiedStore (mmap) | 8 | native | 25.565 | 32 | — | — | 3.221 | 310 | 3.83 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap) | 256 | native | 597.301 | 1 | — | 597.301 | 2.333 | 429 | 3.90 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 8 | thread_pool | 1.122 | 512 | 1.835 | — | 0.144 | 6,934 | 3.08 | 0.926 | 0.922 |
| zvec HNSW+INT8 ef128 3x | 256 | thread_pool | 30.242 | 20 | — | — | 0.119 | 8,412 | 3.63 | 0.926 | 0.922 |

*Track `nt_concurrent`, 4 cores*

| Engine | Q | Batch Mode | Batch p50 ms | Timed batches | Batch p99 ms | Batch max ms | ms/q | QPS | Active Cores | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS Flat (exact FP32) | 1 x4 callers | none | 467.022 | 1,024 | 520.274 | — | 116.097 | 9 | 3.98 | 0.996 | 0.992 |
| FAISS Flat (exact FP32), threads=1 | 1 x4 callers | none | 221.528 | 1,024 | 237.598 | — | 55.594 | 18 | 3.98 | 1.000 | 0.996 |
| FAISS HNSW efS128 | 1 x4 callers | none | 0.880 | 16,384 | 1.374 | — | 0.225 | 4,443 | 3.95 | 0.910 | 0.906 |
| Qdrant HNSW+INT8 3x (gRPC) | 1 x4 callers | none | 3.929 | 4,096 | 7.928 | — | 1.027 | 974 | 3.53 | 0.984 | 0.977 |
| Qdrant exact (FP32, gRPC) | 1 x4 callers | none | 279.964 | 1,024 | 371.846 | — | 70.582 | 14 | 3.98 | 0.996 | 0.996 |
| ultrafine VerifiedStore (mmap) | 1 x4 callers | none | 49.347 | 1,024 | 316.459 | — | 16.295 | 61 | 3.93 | 0.992 | 1.000 |
| ultrafine VerifiedStore (mmap), threads=1 | 1 x4 callers | none | 65.868 | 1,024 | 70.945 | — | 16.471 | 61 | 3.99 | 0.992 | 1.000 |
| zvec HNSW+INT8 ef128 3x | 1 x4 callers | none | 0.412 | 28,672 | 0.580 | — | 0.108 | 9,278 | 3.81 | 0.926 | 0.922 |

Not timed with callers: Qdrant Edge and PDX. Their Python bindings hold the GIL during a query, so callers in one process run one at a time.

Qdrant HNSW graphs in this section. arxiv768_1m: payload-indexed on `g`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Filter Selectivity Cliff (Systems)

Corpus: arXiv 100k x 768d. Filter: `bucket < 10 S` at S%, with `bucket = row % 1000`, so the allowed rows are runs of 10 S consecutive rows, one run per 1,000 rows. Date and tenant / category conditions are also evaluated; every row meets them. Not comparable with the Selectivity Sweep at equal selectivity: its allowed rows are scattered.

*Track `nt_q1`, 4 cores*

| Selectivity | Engine | Threads | p50 ms | p99 ms | QPS | Active Cores | Recall | ExSet | ExSet INT16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1% | FAISS IndexFlatIP + IDSelector | 4T | 0.014 | 0.020 | 72,848 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.053 | 0.087 | 17,097 | 2.14 | 1.000 | 1.000 | 1.000 |
| 0.1% | Qdrant Edge exact (FP32) | 4T | 0.050 | 0.079 | 18,125 | 2.03 | 1.000 | 1.000 | 1.000 |
| 0.1% | pgvector exact (FP32) | srv | 0.151 | 0.169 | 6,509 | 1.00 | 1.000 | 1.000 | 1.000 |
| 0.1% | ultrafine VerifiedStore (4T) | 4T | 0.063 | 0.078 | 15,595 | 0.99 | 1.000 | 1.000 | 1.000 |
| 1% | FAISS IndexFlatIP + IDSelector | 4T | 0.101 | 0.114 | 9,792 | 1.01 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.086 | 0.117 | 11,307 | 2.34 | 1.000 | 1.000 | 0.980 |
| 1% | Qdrant Edge exact (FP32) | 4T | 0.112 | 0.142 | 8,753 | 2.22 | 1.000 | 1.000 | 0.980 |
| 1% | pgvector exact (FP32) | srv | 0.679 | 0.712 | 1,474 | 0.97 | 1.000 | 1.000 | 0.980 |
| 1% | ultrafine VerifiedStore (4T) | 4T | 0.166 | 0.191 | 5,981 | 0.99 | 0.998 | 0.980 | 1.000 |
| 10% | FAISS IndexFlatIP + IDSelector | 4T | 0.932 | 0.995 | 1,067 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.427 | 0.504 | 2,353 | 2.02 | 1.000 | 1.000 | 0.990 |
| 10% | Qdrant Edge exact (FP32) | 4T | 0.770 | 0.835 | 1,287 | 2.03 | 1.000 | 1.000 | 0.990 |
| 10% | pgvector exact (FP32) | srv | 5.900 | 6.071 | 169 | 1.00 | 1.000 | 1.000 | 0.990 |
| 10% | ultrafine VerifiedStore (4T) | 4T | 0.318 | 0.426 | 3,031 | 1.97 | 0.999 | 0.990 | 1.000 |
| 100% | FAISS IndexFlatIP + IDSelector | 4T | 11.056 | 13.969 | 89 | 3.99 | 1.000 | 1.000 | 1.000 |
| 100% | Qdrant Edge HNSW+INT8 (3x) | 4T | 0.543 | 0.678 | 1,839 | 2.66 | 0.999 | 0.990 | 0.990 |
| 100% | Qdrant Edge exact (FP32) | 4T | 11.965 | 12.885 | 83 | 2.03 | 1.000 | 1.000 | 1.000 |
| 100% | pgvector exact (FP32) | srv | 28.408 | 35.003 | 35 | 3.78 | 1.000 | 1.000 | 1.000 |
| 100% | ultrafine VerifiedStore (4T) | 4T | 0.933 | 1.212 | 1,038 | 3.40 | 1.000 | 1.000 | 1.000 |

Qdrant HNSW graphs in this section. arXiv 100k: payload-indexed on `bucket`, `category`, `created_ts`, `tenant`. Payload indexes add graph links, so filtered search keeps its recall and unfiltered search visits more points: slower, with higher recall. Compare unfiltered rows only between graphs of one kind.

#### Fresh-Process Open & RSS (median of runs)

Δ is growth over the process's RSS before the open. Δ Anon (heap) cannot be reclaimed; Δ File is page cache mapped by the process, which the kernel can reclaim. 1q / 100q: after 1 query / after 100 distinct queries. Cached: share of the engine's files in the page cache before the runs (— = not measured).

| Corpus | Engine | Load ms | Load range | First Q ms | Δ Anon MB | Δ File MB (1q) | Δ File MB (100q) | Δ RSS open MB | Δ RSS queries MB | Cached % | Cache |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100k_1536d | faiss_mmap | 24.44 | 24.4–24.6 (n=3) | 47.12 | 7.9 | 630.4 | 630.4 | 21.8 | 616.5 | 100.0 | warm page cache |
| 100k_1536d | faiss_ram | 393.50 | 391.2–393.5 (n=3) | 25.49 | 622.3 | 15.9 | 15.9 | 636.1 | 2.1 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_index_mmap | 75.32 | 74.9–78.7 (n=3) | 3.87 | 175.3 | 35.2 | 310.8 | 178.6 | 307.4 | 100.0 | warm page cache |
| 100k_1536d | ultrafine_store_mmap | 87.13 | 86.3–89.1 (n=3) | 3.66 | 184.6 | 25.8 | 295.3 | 188.2 | 291.7 | 100.0 | warm page cache |
| 100k_1536d | zvec_mmap | 37.04 | 34.3–38.5 (n=3) | 62.00 | 21.6 | 655.1 | 655.1 | 57.5 | 619.2 | 100.0 | warm page cache |
| 100k_1536d | zvec_ram | 40.51 | 40.3–43.1 (n=3) | 2768.11 | 646.7 | 38.1 | 38.1 | 60.9 | 623.9 | 100.0 | warm page cache |
| 100k_384d | faiss_mmap | 24.23 | 24.1–24.3 (n=3) | 21.33 | 7.9 | 169.6 | 169.6 | 21.8 | 155.7 | 100.0 | warm page cache |
| 100k_384d | faiss_ram | 119.08 | 117.6–119.6 (n=3) | 6.86 | 161.5 | 15.9 | 15.9 | 175.3 | 2.1 | 100.0 | warm page cache |
| 100k_384d | ultrafine_index_mmap | 27.14 | 25.1–27.4 (n=3) | 7.58 | 45.7 | 70.8 | 80.5 | 49.0 | 77.2 | 100.0 | warm page cache |
| 100k_384d | ultrafine_store_mmap | 39.77 | 38.7–39.9 (n=3) | 3.07 | 55.1 | 50.8 | 81.5 | 58.6 | 78.0 | 100.0 | warm page cache |
| 100k_384d | zvec_mmap | 36.25 | 36.1–36.5 (n=3) | 16.57 | 21.5 | 194.0 | 194.0 | 57.5 | 158.1 | 100.0 | warm page cache |
| 100k_384d | zvec_ram | 38.96 | 37.9–40.5 (n=3) | 1622.23 | 180.6 | 38.1 | 38.1 | 58.2 | 160.5 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_mmap | 24.47 | 24.4–24.6 (n=3) | 48.53 | 11.9 | 528.5 | 528.5 | 21.8 | 518.6 | 100.0 | warm page cache |
| 1M_128d_sift | faiss_ram | 332.71 | 332.5–335.5 (n=3) | 31.35 | 523.9 | 16.4 | 16.4 | 533.7 | 6.6 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_index_mmap | 73.75 | 72.9–75.4 (n=3) | 4.01 | 161.0 | 62.4 | 259.6 | 164.2 | 256.3 | 100.0 | warm page cache |
| 1M_128d_sift | ultrafine_store_mmap | 214.31 | 212.7–216.2 (n=3) | 3.66 | 250.6 | 64.6 | 269.7 | 254.0 | 266.3 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_mmap | 63.79 | 63.6–65.7 (n=3) | 55.86 | 47.8 | 577.0 | 577.0 | 100.5 | 524.2 | 100.0 | warm page cache |
| 1M_128d_sift | zvec_ram | 74.67 | 71.8–78.1 (n=3) | 14312.11 | 600.6 | 38.1 | 38.1 | 97.8 | 540.9 | 100.0 | warm page cache |

zvec_ram opens lazily: its first query copies the vectors into private memory (Δ Anon). Its time to readiness is Load ms + First Q ms, not Load ms.

#### Churn, Compaction & Deletes

| Mode | Compact ms | Search p99 during compact ms | Search p50 ms | Upsert p50 ms | Update p50 ms | Delete p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| ultrafine (batched) | 100.1 | 2.374 | 0.313 | 0.017 | 0.017 | 0.004 |
| ultrafine (every_op) | 99.0 | 4.041 | 0.311 | 0.991 | 0.956 | 0.902 |

| Competitor Delete | p50 ms | p99 ms | QPS |
| --- | --- | --- | --- |
| FAISS HNSW delete (full rebuild) | 1272.83 | — | — |
| FAISS IndexIDMap2(FlatIP) delete | 4.45 | 5.93 | 222.2 |
| Qdrant 1.20 delete (gRPC) | 1.16 | 4.13 | 705.8 |

#### Reader Latency Under Writes & Compaction

| fsync | Write svc p99 ms | Compact ms | Steady p99 | Steady max | Writes p99 | Writes max | Compact p99 | Compact max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batched | 1.663 | 100.6 | 0.892 | 1.099 | 0.952 | 0.980 | 7.574 | 7.826 |
| every_op | 1.521 | 100.8 | 0.913 | 2.835 | 0.981 | 1.028 | 7.431 | 7.618 |
| group_commit | 1.636 | 98.9 | 0.899 | 2.494 | 0.972 | 1.055 | 7.928 | 8.133 |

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
| fiqa | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 6.85 | 0.792 | 1.094 | 0.853 | 0.4021 |
| fiqa | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 6.85 | 3.999 | 6.864 | 0.968 | 0.4062 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 2.67 | 1.531 | 1.823 | 0.989 | 0.4060 |
| fiqa | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 2.67 | 1.029 | 1.345 | 0.989 | 0.4060 |
| fiqa | sparse | Qdrant Edge sparse (inverted index) | 4T | 6.85 | 0.505 | 0.788 | 1.000 | 0.3478 |
| fiqa | sparse | ultrafine search_sparse (exact int) | 1T | 2.67 | 0.392 | 0.633 | 0.992 | 0.3478 |
| scifact | hybrid | Qdrant Edge RRF (dense HNSW+INT8 3x) | 4T | 0.67 | 0.303 | 0.370 | 0.983 | 0.7192 |
| scifact | hybrid | Qdrant Edge RRF (dense exact FP32) | 4T | 0.67 | 0.455 | 0.508 | 0.987 | 0.7219 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 1T | 0.28 | 0.325 | 0.387 | 0.997 | 0.7216 |
| scifact | hybrid | ultrafine dense + sparse + rrf_fuse | 4T | 0.28 | 0.320 | 0.387 | 0.997 | 0.7216 |
| scifact | sparse | Qdrant Edge sparse (inverted index) | 4T | 0.67 | 0.091 | 0.147 | 1.000 | 0.7024 |
| scifact | sparse | ultrafine search_sparse (exact int) | 1T | 0.28 | 0.062 | 0.105 | 1.000 | 0.7024 |

#### Concurrent Async Benchmark

| Filter | Conc | Engine | p50 ms | p99 ms | QPS | ExSet | Heartbeat p99 ms | Heartbeat Max ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.30 | 0.46 | 3,285 | 1.000 | 1.24 | 1.62 |
| 1% | 1 | rig-qdrant exact (FP32) | 0.47 | 0.77 | 2,088 | 1.000 | 1.52 | 1.74 |
| 1% | 1 | rig-ultrafine (mmap, coal) | 0.40 | 0.55 | 2,484 | 1.000 | 1.29 | 1.51 |
| 1% | 8 | rig-qdrant HNSW+INT8 (3x) | 0.59 | 1.29 | 12,673 | 1.000 | 1.41 | 1.73 |
| 1% | 8 | rig-qdrant exact (FP32) | 0.90 | 1.94 | 8,299 | 1.000 | 1.59 | 2.42 |
| 1% | 8 | rig-ultrafine (mmap, coal) | 0.84 | 1.61 | 9,291 | 1.000 | 1.95 | 2.24 |
| 10% | 1 | rig-qdrant HNSW+INT8 (3x) | 0.68 | 0.84 | 1,456 | 1.000 | 1.53 | 1.60 |
| 10% | 1 | rig-qdrant exact (FP32) | 2.87 | 4.32 | 336 | 1.000 | 1.88 | 1.96 |
| 10% | 1 | rig-ultrafine (mmap, coal) | 0.41 | 0.56 | 2,413 | 0.990 | 1.22 | 1.71 |
| 10% | 8 | rig-qdrant HNSW+INT8 (3x) | 1.40 | 2.98 | 5,375 | 1.000 | 1.91 | 3.33 |
| 10% | 8 | rig-qdrant exact (FP32) | 6.12 | 10.88 | 1,269 | 1.000 | 3.21 | 4.69 |
| 10% | 8 | rig-ultrafine (mmap, coal) | 1.35 | 2.85 | 5,664 | 0.990 | 1.98 | 2.46 |
| none | 1 | rig-qdrant HNSW+INT8 (3x) | 0.68 | 0.86 | 1,453 | 0.990 | 1.60 | 1.69 |
| none | 1 | rig-qdrant exact (FP32) | 25.37 | 26.53 | 39 | 1.000 | 1.58 | 1.88 |
| none | 1 | rig-ultrafine (mmap, coal) | 0.96 | 1.20 | 1,023 | 1.000 | 1.92 | 2.03 |
| none | 8 | rig-qdrant HNSW+INT8 (3x) | 1.58 | 3.32 | 4,774 | 0.990 | 2.02 | 3.10 |
| none | 8 | rig-qdrant exact (FP32) | 55.09 | 84.27 | 145 | 1.000 | 2.05 | 5.00 |
| none | 8 | rig-ultrafine (mmap, coal) | 2.77 | 3.81 | 2,817 | 1.000 | 2.34 | 2.73 |

#### Memory Store Integration — Concurrent Churn

| Engine | Ops/s | Ops/s range (runs) | Ops / s window | Durability | Search p50 | Insert p50 | Update p50 | Delete p50 | Search p99 | Write p99 (worst op) | Max ms | Ops >50 ms | Ckpt + compact | Err/Resurr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 97 | — | 294 / 3.0 | no full barrier per write (1.15 ms): kill -9 safe | 52.64 | 36.48 | 26.39 | 10.19 | 115.2 | 62.3 | 123 | 84 | — | 0/0 |
| Mem0 FAISS (mutex O(N) rebuild) | 20 | — | 64 / 3.1 | none (in-memory; save writes a snapshot) | 12.13 | 243.77 | 275.54 | 197.65 | 648.7 | 651.4 | 661 | 44 | — | 0/0 |
| Mem0 Qdrant (server) | 1,509 | — | 4530 / 3.0 | page cache per write, WAL flushed every 5 s: kill -9 safe | 1.79 | 2.07 | 3.18 | 3.13 | 6.1 | 13.0 | 17 | 0 | — | 0/0 |
| UltrafineMem0VectorStore (batched) | 6,396 | — | 19191 / 3.0 | page cache per write, barrier every 64 ops / flush: kill -9 safe | 0.69 | 0.34 | 0.28 | 0.31 | 1.4 | 2.3 | 127 | 4 | 3 | 0/0 |
| UltrafineMem0VectorStore (every_op) | 1,885 | — | 5658 / 3.0 | full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe | 0.40 | 2.95 | 4.10 | 4.08 | 0.5 | 5.7 | 51 | 4 | 1 | 0/0 |
| UltrafineMem0VectorStore (group_commit) | 3,002 | — | 9009 / 3.0 | barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes | 0.59 | 1.48 | 2.26 | 1.43 | 1.0 | 3.4 | 120 | 5 | 2 | 0/0 |
| UltrafineMem0VectorStore (none) | 6,160 | — | 18485 / 3.0 | WAL appended per write, never synced by the store: no power-loss guarantee | 0.72 | 0.34 | 0.29 | 0.33 | 1.4 | 0.5 | 121 | 4 | 3 | 0/0 |

Mem0 Qdrant (server) flushes its WAL every 5 s and the window is 3.0 s, so its times may include no flush.

#### Memory Store Integration — Temporal Filters

| Docs | Engine | p50 ms | p99 ms | QPS | ExSet |
| --- | --- | --- | --- | --- | --- |
| 10,000 | Mem0 ChromaDB | 22.997 | 24.826 | 43 | 1.000 |
| 10,000 | Mem0 Qdrant | 1.478 | 3.138 | 554 | 1.000 |
| 10,000 | UltrafineMem0VectorStore | 0.271 | 0.355 | 3,621 | 1.000 |
| 50,000 | Mem0 ChromaDB | 131.521 | 177.810 | 7 | 1.000 |
| 50,000 | Mem0 Qdrant | 2.968 | 9.820 | 310 | 1.000 |
| 50,000 | UltrafineMem0VectorStore | 0.749 | 1.090 | 1,310 | 1.000 |

#### Memory Store Integration — Batch Search

| Engine | Seq ms | Batch ms | ms/q | Speedup | ExSet |
| --- | --- | --- | --- | --- | --- |
| Mem0 ChromaDB | 13104.31 | 13215.97 | 132.160 | 0.99x | 1.000 |
| Mem0 Qdrant | 284.86 | 75.91 | 0.759 | 3.75x | 1.000 |
| UltrafineMem0VectorStore | 75.31 | 10.66 | 0.107 | 7.07x | 0.990 |
