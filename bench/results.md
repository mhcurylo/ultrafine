# Benchmark results — ultrafine 0.5.0-rc.1

Published `0.5.0-rc.1` wheel and crates, bench commit `b91602f` (2026-12-28).
Protocol: [`benchmark.md`](benchmark.md) · Raw tables, without the tenant runs: [`bench_summary.md`](bench_summary.md) · Diff vs. 0.4.1: [`report-0.5.0.md`](report-0.5.0.md).

All 38 steps completed with 0 failures and 38/38 core-budget checks passing.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-28T0330Z-x86-c4-b91602fe8b` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-28T0149Z-x86-c4d-b91602fe8b` |
| ARM `c4a-standard-8` | Google Axion (Neoverse V2) | 8 | `runs/2026-12-28T0146Z-arm64-c4a-b91602fe8b` |

**Reading these tables**

- Bold marks the fastest engine in each column: the lowest time or the highest throughput, whichever engine it is. Equal values are all bold. The summary is marked per row, the store-opening table per corpus. Bold says nothing about accuracy: read it together with `ExSet`. RAM, `ExSet` and tables without a comparison of engines have no bold.
- Each machine ran once. Small gaps are not significant.
- Tables per machine show Intel open, with AMD and ARM in collapsed blocks below.
- Rows of sections 1 to 6 keep one order: ultrafine, exact FP32 engines, then heuristic and ANN engines.
- "All cores" is 4 threads on Intel and AMD and 8 on ARM.
- `ExSet` is the share of queries whose top-10 set equals FP32 brute force. ultrafine makes a different promise: exact relative to INT16 brute force. All 350 ultrafine rows graded against that, SIFT (L2) included, have ExSet 1.000. For ultrafine, an `ExSet` below 1.000 against FP32 comes from the `f32` to `INT16` quantization at ingest, not from the search. For HNSW and PDX it comes from the approximate search.
- RAM is the engine's own index size.
- Qdrant server runs its own thread pool, limited to the same cores.
- Compare engines within one machine's table. An earlier run used other VMs, and VMs of one type differ in speed.

---

## Summary (Intel 4c, all cores)

| Workload | ultrafine | Fastest exact peer | Fastest ANN peer | Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| arXiv 1M, unfiltered, Q=1 (p50) | 12.69 ms | 63.01 ms (Qdrant Edge) | **0.33** ms (zvec, 1 core) | HNSW is 38x faster; ultrafine is 5.0x faster than the fastest exact peer. 880 MB vs 3.1–4.2 GB (FAISS SQ8: 768 MB) |
| arXiv 1M, 1% filter, Q=1 (p50) | **0.255** ms | 0.482 ms (Qdrant Edge) | 0.265 ms (Qdrant Edge) | Level with Qdrant Edge HNSW on Intel; on AMD Qdrant Edge HNSW is 1.4x faster |
| arXiv 1M, 1% filter, Q=8 / Q=256 (ms/q) | **0.060** / **0.032** | 0.198 / 0.158 (Qdrant Edge) | 0.104 / 0.078 (Qdrant Edge) | ultrafine is the fastest engine in batches on all 3 CPUs |
| arXiv 1M, tenant 4k / 65k (`cluster_by`, p50) | 0.117 / 0.587 ms | 0.177 / 2.792 ms (Qdrant Edge) | **0.085** / **0.469** ms (Qdrant Edge) | 1.5x–4.8x faster than Qdrant Edge exact across the five sizes; Qdrant Edge HNSW is 1.4x / 1.3x faster at these two |
| arXiv 1M, unfiltered, 4 concurrent callers (p99) | 59.90 ms | 222.83 ms (FAISS Flat) | **0.81** ms (zvec) | Both exact engines with `threads=1`; the default pool of ultrafine has a p99 of 237.58 ms |
| Rig 100k, 1% filter, 8 callers (QPS) | **34,837** | 9,194 (rig-qdrant exact) | 14,004 (rig-qdrant HNSW) | In-process + request coalescing |
| Mem0 churn, 10k × 768d (ops/s) | **7,880** | 23 (FAISS) | 1,521 (Qdrant srv) | `batched`; `group_commit` 3,532, `every_op` 1,685 |

Across all three machines:

- Without a filter, ultrafine is faster than the FP32 exact scans of FAISS Flat, Qdrant and pgvector. On arXiv 1M with all cores it is 3.5x (Qdrant Edge, AMD) to 13x (Qdrant server, ARM) faster for one query at a time, and 4.3x to 8.5x faster than FAISS Flat alone. In batches of 8 it is 4.9x to 37x faster, in batches of 256 2.7x to 20x. It uses 29% of the RAM of FAISS Flat. pgvector was measured at 100k only.
- Without a filter, HNSW indexes are much faster than ultrafine for one query at a time on arXiv 1M: from 3.0x (Qdrant server, ARM, all cores) to 141x (zvec, Intel, one core). In batches they are faster too, except Qdrant server at Q=8 on ARM and at Q=256 on AMD.
- With a 1% filter over scattered rows (every 100th) at 1M, ultrafine is the fastest exact engine: 1.9x to 2.8x faster than Qdrant Edge exact for one query at a time, 3.3x to 8.0x in batches. Qdrant Edge HNSW is 1.4x faster than ultrafine for one query on AMD, level on Intel and 1.6x slower on ARM. In batches of 8 and 256 ultrafine is faster than every HNSW engine on all three machines: 1.7x to 5.4x against Qdrant Edge, 3.9x to 13x against zvec.
- With filters that allow runs of consecutive rows at 100k, one core, ultrafine is 1.2x to 2.1x faster than Qdrant Edge HNSW at 0.1%, 1% and 10%. At 100% Qdrant Edge HNSW is 3.3x to 4.5x faster.
- One tenant's rows in insertion order: ultrafine is faster than Qdrant Edge exact at 256, 16,384 and 65,536 rows; at 1,024 and 4,096 rows it depends on the machine. After `cluster_by("tenant")` ultrafine is the fastest exact engine at every size. Qdrant Edge HNSW is faster than that at 4,096 rows on Intel and AMD and at 65,536 on Intel.
- With as many callers as cores, ultrafine's p99 is 6x to 26x its p50 unless each caller passes `threads=1`, which costs about 10% of the throughput on Intel and ARM and doubles it on AMD.

---

## 1. Unfiltered search, arXiv 1M × 768

One query (Q=1): p50 and p99 from `standalone_pareto` over 200 queries; for Qdrant Edge exact and Qdrant server exact from `batch_competitors` over 256 queries. The p99 is for all cores. Batches of 8 and 256: ms per query from `batch_competitors`, all cores. A dash: not measured, or the engine runs one query on one core. ultrafine is `VerifiedStore`, here and in all sections.

`ExSet` belongs to the one-query runs. For Qdrant exact, FAISS HNSW and the all-cores value of zvec it comes from the batches of 256. Qdrant Edge has one segment per core, so its 1-core and all-cores graphs differ.

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Engine | Type | Q=1 p50, 1 core (ms) | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet, 1 core | ExSet, all cores | RAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | 46.882 | 12.692 | 13.448 | 2.174 | 1.429 | 0.995 | 0.995 | 880 |
| Qdrant Edge exact | Exact FP32 | — | 63.009 | 65.619 | 19.844 | 13.893 | — | 0.996 | — |
| Qdrant server exact | Exact FP32 | — | 77.597 | 83.123 | 23.844 | 16.206 | — | 1.000 | — |
| FAISS Flat | Exact FP32 | 197.761 | 107.497 | 110.550 | 20.510 | 9.162 | 1.000 | 0.995 | 3,072 |
| FAISS SQ8 (3× rescore) | Heuristic | 112.939 | — | — | — | — | 1.000 | — | 768 |
| PDX IVF FP32 (all probes) | ANN | 13.677 | — | — | — | — | 0.935 | — | 3,072 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.693 | **0.690** | **1.351** | 0.677 | 0.649 | 0.945 | 0.985 | 3,840 |
| Qdrant server HNSW+INT8 (3×) | ANN | 3.116 | 1.730 | 2.033 | 1.135 | 0.909 | 0.980 | 0.980 | 3,840 |
| zvec HNSW+INT8 (3×) | ANN | **0.332** | — | — | **0.130** | **0.105** | 0.920 | 0.918 | 4,195 |
| FAISS HNSW (`ef=128`) | ANN | — | — | — | 0.236 | 0.203 | — | 0.910 | — |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Engine | Type | Q=1 p50, 1 core (ms) | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet, 1 core | ExSet, all cores | RAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | 18.908 | 16.512 | 16.865 | 2.419 | 0.813 | 0.995 | 0.995 | 880 |
| Qdrant Edge exact | Exact FP32 | — | 57.441 | 58.563 | 11.951 | 10.451 | — | 0.996 | — |
| Qdrant server exact | Exact FP32 | — | 61.042 | 62.002 | 14.088 | 12.290 | — | 1.000 | — |
| FAISS Flat | Exact FP32 | 68.587 | 70.337 | 74.227 | 12.735 | 7.350 | 1.000 | 1.000 | 3,072 |
| FAISS SQ8 (3× rescore) | Heuristic | 27.982 | — | — | — | — | 1.000 | — | 768 |
| PDX IVF FP32 (all probes) | ANN | 8.915 | — | — | — | — | 0.945 | — | 3,072 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.497 | **0.660** | **1.093** | 0.680 | 0.661 | 0.950 | 0.985 | 3,840 |
| Qdrant server HNSW+INT8 (3×) | ANN | 2.257 | 1.225 | 1.494 | 1.092 | 0.891 | 0.970 | 0.970 | 3,840 |
| zvec HNSW+INT8 (3×) | ANN | **0.209** | — | — | **0.094** | **0.084** | 0.930 | 0.926 | 4,195 |
| FAISS HNSW (`ef=128`) | ANN | — | — | — | 0.233 | 0.212 | — | 0.910 | — |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Engine | Type | Q=1 p50, 1 core (ms) | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet, 1 core | ExSet, all cores | RAM (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | 25.556 | 4.225 | 4.775 | 1.054 | 0.996 | 0.995 | 0.995 | 880 |
| Qdrant Edge exact | Exact FP32 | — | 34.403 | 35.134 | 22.940 | 20.157 | — | 0.996 | — |
| Qdrant server exact | Exact FP32 | — | 55.407 | 56.306 | 39.218 | 12.669 | — | 1.000 | — |
| FAISS Flat | Exact FP32 | 135.494 | 35.015 | 37.308 | 5.901 | 2.640 | 1.000 | 1.000 | 3,072 |
| FAISS SQ8 (3× rescore) | Heuristic | 157.164 | — | — | — | — | 1.000 | — | 768 |
| PDX IVF FP32 (all probes) | ANN | 14.088 | — | — | — | — | 0.940 | — | 3,072 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.981 | **0.930** | **1.124** | 0.825 | 0.785 | 0.955 | 0.975 | 3,840 |
| Qdrant server HNSW+INT8 (3×) | ANN | 3.555 | 1.422 | 1.616 | 1.354 | 0.632 | 0.975 | 0.975 | 3,840 |
| zvec HNSW+INT8 (3×) | ANN | **0.469** | — | — | **0.116** | **0.088** | 0.930 | 0.926 | 4,195 |
| FAISS HNSW (`ef=128`) | ANN | — | — | — | 0.146 | 0.105 | — | 0.914 | — |

</details>

- At one core FAISS SQ8 with 3x rescoring takes 1.5x (AMD) to 6.2x (ARM) the time of ultrafine, with ExSet 1.000 on these 200 queries and no guarantee. Its index is smaller: 768 MB against 880 MB.
- PDX IVF with all probes is 1.8x to 3.4x faster than ultrafine at one core, with ExSet 0.935 to 0.945.
- From 1 to 4 cores ultrafine gains 1.1x on AMD and 3.7x on Intel; from 1 to 8 cores on ARM, 6.0x.
- The AMD VM scales poorly for one query on 4 cores: on the four corpora of `standalone_pareto` ultrafine gains 1.1x to 1.4x and FAISS Flat 0.65x to 1.2x, with all cores busy. Compare engines within the AMD tables, not AMD with other machines.

---

## 2. Filtered search (1% scattered), arXiv 1M × 768, all cores

`batch_competitors`. The 1% filter allows every 100th row (10,000 matching rows). One query is p50 and p99; batches are ms per query. A dash: the engine runs one query on one core.

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Engine | Type | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | **0.255** | **0.366** | **0.060** | **0.032** | 0.992 |
| Qdrant Edge exact | Exact FP32 | 0.482 | 0.770 | 0.198 | 0.158 | 1.000 |
| Qdrant server exact | Exact FP32 | 1.289 | 1.482 | 0.623 | 0.433 | 1.000 |
| FAISS Flat | Exact FP32 | 1.170 | 1.190 | 0.869 | 0.379 | 1.000 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.265 | 0.409 | 0.104 | 0.078 | 1.000 |
| Qdrant server HNSW+INT8 (3×) | ANN | 0.870 | 1.028 | 0.459 | 0.350 | 1.000 |
| zvec HNSW+INT8 (3×) | ANN | — | — | 0.423 | 0.425 | 1.000 |
| FAISS HNSW (`ef=128`) | ANN | — | — | 0.240 | 0.202 | 0.027 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Engine | Type | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | 0.157 | **0.203** | **0.044** | **0.027** | 0.992 |
| Qdrant Edge exact | Exact FP32 | 0.438 | 0.666 | 0.173 | 0.134 | 1.000 |
| Qdrant server exact | Exact FP32 | 1.068 | 1.313 | 0.524 | 0.391 | 1.000 |
| FAISS Flat | Exact FP32 | 0.802 | 0.965 | 0.669 | 0.297 | 1.000 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | **0.110** | 0.213 | 0.088 | 0.068 | 1.000 |
| Qdrant server HNSW+INT8 (3×) | ANN | 0.471 | 0.608 | 0.380 | 0.338 | 1.000 |
| zvec HNSW+INT8 (3×) | ANN | — | — | 0.236 | 0.234 | 1.000 |
| FAISS HNSW (`ef=128`) | ANN | — | — | 0.239 | 0.215 | 0.027 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Engine | Type | Q=1 p50 (ms) | Q=1 p99 (ms) | Q=8 (ms/q) | Q=256 (ms/q) | ExSet |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | **0.197** | **0.268** | **0.059** | **0.030** | 0.992 |
| Qdrant Edge exact | Exact FP32 | 0.500 | 0.575 | 0.312 | 0.240 | 1.000 |
| Qdrant server exact | Exact FP32 | 1.501 | 1.844 | 0.864 | 0.453 | 1.000 |
| FAISS Flat | Exact FP32 | 1.961 | 2.381 | 0.403 | 0.216 | 1.000 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.322 | 0.374 | 0.188 | 0.163 | 1.000 |
| Qdrant server HNSW+INT8 (3×) | ANN | 1.060 | 1.210 | 0.691 | 0.416 | 1.000 |
| zvec HNSW+INT8 (3×) | ANN | — | — | 0.231 | 0.230 | 1.000 |
| FAISS HNSW (`ef=128`) | ANN | — | — | 0.159 | 0.106 | 0.027 |

</details>

- FAISS HNSW at the 1% filter returns the exact top-10 set for 2.7% of queries; its recall falls from 0.99 to 0.65. The recall of Qdrant, Qdrant Edge and zvec does not fall.
- On AMD, Qdrant Edge HNSW is 1.4x faster than ultrafine at the p50 of one query (0.110 against 0.157 ms); their p99 is within 5%.

---

## 3. Filter selectivity sweep, arXiv 100k × 768, 1 core

`standalone_systems`, p50 ms over 100 queries. Allowed rows are runs of consecutive rows (`bucket < 10*S` where `bucket = row % 1000`).

<details open>
<summary>Intel Xeon Platinum 8581C (1 core)</summary>

| Engine | Type | 0.1% (ms) | 1% (ms) | 10% (ms) | 100% (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | **0.020** | **0.057** | **0.364** | 2.285 |
| Qdrant Edge exact | Exact FP32 | 0.034 | 0.161 | 1.265 | 21.104 |
| FAISS Flat + column filter | Exact FP32 | 0.037 | 0.148 | 1.063 | 17.506 |
| pgvector exact | Exact FP32 | 0.161 | 0.681 | 5.162 | 63.240 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.037 | 0.089 | 0.451 | **0.509** |
| pgvector HNSW (`ef=128`, iterative) | ANN | 0.158 | 0.650 | 2.971 | 2.623 |

</details>

<details>
<summary>AMD EPYC 9B45 (1 core)</summary>

| Engine | Type | 0.1% (ms) | 1% (ms) | 10% (ms) | 100% (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | **0.016** | **0.053** | **0.197** | 1.752 |
| Qdrant Edge exact | Exact FP32 | 0.027 | 0.103 | 1.123 | 7.586 |
| FAISS Flat + column filter | Exact FP32 | 0.029 | 0.083 | 0.723 | 7.056 |
| pgvector exact | Exact FP32 | 0.124 | 0.465 | 5.961 | 50.579 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.029 | 0.073 | 0.334 | **0.438** |
| pgvector HNSW (`ef=128`, iterative) | ANN | 0.126 | 0.435 | 2.697 | 2.307 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (1 core)</summary>

| Engine | Type | 0.1% (ms) | 1% (ms) | 10% (ms) | 100% (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ultrafine | Exact INT16 | **0.023** | **0.075** | **0.321** | 2.449 |
| Qdrant Edge exact | Exact FP32 | 0.045 | 0.186 | 1.665 | 13.034 |
| FAISS Flat + column filter | Exact FP32 | 0.047 | 0.175 | 1.510 | 13.533 |
| pgvector exact | Exact FP32 | 0.252 | 0.837 | 7.249 | 55.738 |
| Qdrant Edge HNSW+INT8 (3×) | ANN | 0.047 | 0.136 | 0.609 | **0.745** |
| pgvector HNSW (`ef=128`, iterative) | ANN | 0.255 | 0.782 | 4.031 | 3.698 |

</details>

- At 100%, where every row passes, Qdrant Edge HNSW is 4.5x (Intel), 4.0x (AMD) and 3.3x (ARM) faster than ultrafine.

---

## 4. Tenant filters, arXiv 1M × 768, all cores

`tenants`, one query at a time, p50 ms by rows in the tenant. The corpus holds 2,000 tenants with Zipf sizes.

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Engine | Type | 256 rows | 1,024 rows | 4,096 rows | 16,384 rows | 65,536 rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine (`cluster_by`) | Exact INT16 | **0.019** | **0.043** | 0.117 | **0.204** | 0.587 |
| ultrafine (insertion order) | Exact INT16 | 0.027 | 0.065 | 0.194 | 0.358 | 1.108 |
| Qdrant Edge exact (`is_tenant`) | Exact FP32 | 0.038 | 0.066 | 0.177 | 0.821 | 2.792 |
| Qdrant server exact (`is_tenant`) | Exact FP32 | 0.465 | 0.549 | 0.729 | 2.057 | 5.351 |
| FAISS Flat + column filter | Exact FP32 | 0.046 | 0.155 | 0.604 | 3.995 | 13.161 |
| Qdrant Edge HNSW+INT8 (`is_tenant`) | ANN | 0.041 | 0.053 | **0.085** | 0.390 | **0.469** |
| Qdrant server HNSW+INT8 (`is_tenant`) | ANN | 0.465 | 0.525 | 0.616 | 1.118 | 1.600 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Engine | Type | 256 rows | 1,024 rows | 4,096 rows | 16,384 rows | 65,536 rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine (`cluster_by`) | Exact INT16 | **0.013** | **0.024** | 0.078 | **0.208** | **0.606** |
| ultrafine (insertion order) | Exact INT16 | 0.017 | 0.041 | 0.153 | 0.400 | 1.237 |
| Qdrant Edge exact (`is_tenant`) | Exact FP32 | 0.023 | 0.036 | 0.231 | 0.870 | 3.353 |
| Qdrant server exact (`is_tenant`) | Exact FP32 | 0.271 | 0.300 | 0.520 | 1.271 | 4.346 |
| FAISS Flat + column filter | Exact FP32 | 0.031 | 0.119 | 0.580 | 2.430 | 7.940 |
| Qdrant Edge HNSW+INT8 (`is_tenant`) | ANN | 0.026 | 0.033 | **0.066** | 0.518 | 0.624 |
| Qdrant server HNSW+INT8 (`is_tenant`) | ANN | 0.282 | 0.306 | 0.371 | 1.009 | 1.326 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Engine | Type | 256 rows | 1,024 rows | 4,096 rows | 16,384 rows | 65,536 rows |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine (`cluster_by`) | Exact INT16 | **0.021** | **0.044** | **0.114** | **0.155** | **0.374** |
| ultrafine (insertion order) | Exact INT16 | 0.029 | 0.078 | 0.280 | 0.327 | 0.899 |
| Qdrant Edge exact (`is_tenant`) | Exact FP32 | 0.086 | 0.119 | 0.239 | 0.640 | 2.356 |
| Qdrant server exact (`is_tenant`) | Exact FP32 | 0.558 | 0.600 | 0.792 | 1.530 | 4.462 |
| FAISS Flat + column filter | Exact FP32 | 0.055 | 0.204 | 1.307 | 5.646 | 20.343 |
| Qdrant Edge HNSW+INT8 (`is_tenant`) | ANN | 0.092 | 0.108 | 0.170 | 0.694 | 0.760 |
| Qdrant server HNSW+INT8 (`is_tenant`) | ANN | 0.557 | 0.603 | 0.671 | 1.581 | 1.602 |

</details>

- The two ultrafine rows differ in layout. In insertion order a tenant's rows are scattered; `cluster_by("tenant")` stores them next to
  each other and is 1.3x to 2.5x faster.
- In insertion order ultrafine is 1.4x to 3.0x faster than Qdrant Edge exact at 256 rows and 2.0x to 2.7x at 16,384 and 65,536. At
  1,024 rows it is level on Intel, 1.1x slower on AMD and 1.5x faster on ARM; at 4,096 1.1x slower on Intel, 1.5x faster on AMD and
  1.2x slower on ARM.
- With `cluster_by`, ultrafine is 1.5x to 6.3x faster than Qdrant Edge exact, at every size. Qdrant Edge HNSW with `is_tenant` is
  1.2x to 1.4x faster than that at 4,096 rows on Intel and AMD and at 65,536 on Intel, level at 65,536 on AMD, and slower elsewhere.
- `cluster_by` orders rows by one field. A filter on an unrelated field (`cat < 10`) took the same time in both layouts. A range over
  insertion order, such as a time range, loses its contiguous rows; that was not measured.
- In insertion order Qdrant Edge HNSW with `is_tenant` is faster than ultrafine at 4,096 and 65,536 rows on all three machines, by 1.2x to 2.4x, and at 1,024 rows by 1.2x on Intel and AMD.

---

## 5. Concurrent callers, arXiv 1M × 768, unfiltered

`batch_competitors`, Q=1, one caller per core. The recorded mean agrees with callers / QPS to within 9%, for Qdrant server HNSW on AMD to within 18%. Qdrant Edge is left out: its Python binding holds the GIL during a query.

<details open>
<summary>Intel Xeon Platinum 8581C (4 callers, 4 cores)</summary>

| Engine | Type | p50 (ms) | p99 (ms) | QPS |
| :--- | :--- | ---: | ---: | ---: |
| ultrafine (`threads=1`) | Exact INT16 | 55.873 | 59.895 | 71 |
| ultrafine (default pool) | Exact INT16 | 36.909 | 237.582 | 80 |
| Qdrant server exact | Exact FP32 | 253.005 | 327.822 | 16 |
| FAISS Flat (`threads=1`) | Exact FP32 | 214.795 | 222.831 | 19 |
| FAISS Flat (default) | Exact FP32 | 401.026 | 457.987 | 10 |
| Qdrant server HNSW+INT8 (3×) | ANN | 3.422 | 7.035 | 1,106 |
| zvec HNSW+INT8 (3×) | ANN | **0.375** | **0.814** | **10,186** |
| FAISS HNSW (`ef=128`) | ANN | 0.786 | 1.134 | 4,990 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 callers, 4 cores)</summary>

| Engine | Type | p50 (ms) | p99 (ms) | QPS |
| :--- | :--- | ---: | ---: | ---: |
| ultrafine (`threads=1`) | Exact INT16 | 32.290 | 39.037 | 122 |
| ultrafine (default pool) | Exact INT16 | 49.518 | 282.488 | 61 |
| Qdrant server exact | Exact FP32 | 228.987 | 301.931 | 17 |
| FAISS Flat (`threads=1`) | Exact FP32 | 120.716 | 174.203 | 32 |
| FAISS Flat (default) | Exact FP32 | 285.254 | 321.731 | 14 |
| Qdrant server HNSW+INT8 (3×) | ANN | 2.374 | 5.443 | 1,304 |
| zvec HNSW+INT8 (3×) | ANN | **0.306** | **0.451** | **12,832** |
| FAISS HNSW (`ef=128`) | ANN | 0.823 | 1.233 | 4,774 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 callers, 8 cores)</summary>

| Engine | Type | p50 (ms) | p99 (ms) | QPS |
| :--- | :--- | ---: | ---: | ---: |
| ultrafine (`threads=1`) | Exact INT16 | 34.785 | 35.276 | 230 |
| ultrafine (default pool) | Exact INT16 | 11.917 | 311.811 | 256 |
| Qdrant server exact | Exact FP32 | 147.134 | 206.997 | 54 |
| FAISS Flat (`threads=1`) | Exact FP32 | 147.615 | 158.043 | 54 |
| FAISS Flat (default) | Exact FP32 | 277.007 | 338.016 | 29 |
| Qdrant server HNSW+INT8 (3×) | ANN | 4.419 | 9.235 | 1,719 |
| zvec HNSW+INT8 (3×) | ANN | **0.519** | **0.903** | **14,849** |
| FAISS HNSW (`ef=128`) | ANN | 0.867 | 1.369 | 8,911 |

</details>

ultrafine's callers share one Rayon pool, and a worker waiting for its own scan can start another caller's, so the tail grows. With as many callers as cores, pass `threads=1`, or use `search_batch` or the Rig adapter, which batches unfiltered queries.

`threads=1` makes the calls even: p99 is then 1.01x to 1.21x the p50. It costs throughput where one query scales well over the cores: 71 instead of 80 QPS on Intel and 230 instead of 256 on ARM. On AMD it doubles the QPS, from 61 to 122.

HNSW engines serve 1,106 to 14,849 QPS on this unfiltered load, ultrafine 61 to 256.

---

## 6. Rig async adapter, arXiv 100k × 768, all cores

`rig_competitors`, at 1 and 8 concurrent requests. `rig-ultrafine` runs in the process; `rig-qdrant` calls a local Qdrant server over gRPC, so its times include the call. "Coalesced": concurrent requests with the same filter, or with none, share one batch.

### 1% filter

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | **0.086** | **0.221** | **0.431** | **34,837** |
| rig-qdrant exact | Exact FP32 | 0.416 | 0.812 | 1.785 | 9,194 |
| rig-qdrant HNSW+INT8 (3×) | ANN | 0.263 | 0.529 | 1.192 | 14,004 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | **0.054** | **0.164** | **0.313** | **47,006** |
| rig-qdrant exact | Exact FP32 | 0.159 | 0.410 | 0.925 | 18,020 |
| rig-qdrant HNSW+INT8 (3×) | ANN | 0.125 | 0.298 | 0.699 | 24,459 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | **0.105** | **0.246** | **0.417** | **32,156** |
| rig-qdrant exact | Exact FP32 | 0.416 | 0.752 | 1.477 | 10,024 |
| rig-qdrant HNSW+INT8 (3×) | ANN | 0.331 | 0.593 | 1.187 | 12,711 |

</details>

### Unfiltered

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | 0.927 | 2.145 | **3.039** | 3,704 |
| rig-qdrant exact | Exact FP32 | 23.337 | 51.172 | 77.105 | 156 |
| rig-qdrant HNSW+INT8 (3×) | ANN | **0.599** | **1.406** | 3.058 | **5,348** |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | 1.276 | 2.936 | 4.313 | 2,769 |
| rig-qdrant exact | Exact FP32 | 7.732 | 30.477 | 49.880 | 263 |
| rig-qdrant HNSW+INT8 (3×) | ANN | **0.449** | **1.058** | **2.392** | **7,086** |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Engine | Type | 1 req p50 (ms) | 8 req p50 (ms) | 8 req p99 (ms) | 8 req QPS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | Exact INT16 | **0.523** | **1.616** | **2.075** | **4,858** |
| rig-qdrant exact | Exact FP32 | 8.958 | 15.002 | 23.725 | 520 |
| rig-qdrant HNSW+INT8 (3×) | ANN | 0.808 | 1.657 | 3.488 | 4,538 |

</details>

Without a filter, rig-qdrant HNSW is faster than rig-ultrafine on Intel and AMD: 1.5x and 2.8x at the p50 of one request, 1.4x and 2.6x in QPS at 8 requests. On ARM rig-ultrafine is 1.5x faster for one request and has 1.07x the QPS at 8.

---

## 7. Store lifecycle, writes & Mem0 churn

### Fresh-process open & first query (warm page cache, median of 3 runs)

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| Corpus | Engine | Open (ms) | First query (ms) |
| :--- | :--- | ---: | ---: |
| `100k_384d` | ultrafine (mmap) | 29.8 | **2.69** |
| `100k_384d` | FAISS Flat (mmap) | **20.8** | 21.02 |
| `100k_384d` | FAISS Flat (RAM) | 100.8 | 6.16 |
| `100k_384d` | zvec (mmap) | 30.0 | 13.02 |
| `100k_1536d` | ultrafine (mmap) | 66.5 | **3.12** |
| `100k_1536d` | FAISS Flat (mmap) | **20.3** | 45.49 |
| `100k_1536d` | FAISS Flat (RAM) | 345.0 | 23.01 |
| `100k_1536d` | zvec (mmap) | 30.3 | 55.01 |
| `1M_128d_sift` | ultrafine (mmap) | 182.4 | **2.54** |
| `1M_128d_sift` | FAISS Flat (mmap) | **20.7** | 50.31 |
| `1M_128d_sift` | FAISS Flat (RAM) | 291.5 | 28.45 |
| `1M_128d_sift` | zvec (mmap) | 55.5 | 51.16 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| Corpus | Engine | Open (ms) | First query (ms) |
| :--- | :--- | ---: | ---: |
| `100k_384d` | ultrafine (mmap) | 19.6 | **1.51** |
| `100k_384d` | FAISS Flat (mmap) | **16.9** | 9.34 |
| `100k_384d` | FAISS Flat (RAM) | 64.5 | 3.96 |
| `100k_384d` | zvec (mmap) | 24.5 | 13.15 |
| `100k_1536d` | ultrafine (mmap) | 35.1 | **4.30** |
| `100k_1536d` | FAISS Flat (mmap) | **17.2** | 29.13 |
| `100k_1536d` | FAISS Flat (RAM) | 201.3 | 14.77 |
| `100k_1536d` | zvec (mmap) | 26.3 | 44.35 |
| `1M_128d_sift` | ultrafine (mmap) | 121.8 | **3.48** |
| `1M_128d_sift` | FAISS Flat (mmap) | **17.1** | 33.61 |
| `1M_128d_sift` | FAISS Flat (RAM) | 173.8 | 23.99 |
| `1M_128d_sift` | zvec (mmap) | 41.1 | 42.63 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| Corpus | Engine | Open (ms) | First query (ms) |
| :--- | :--- | ---: | ---: |
| `100k_384d` | ultrafine (mmap) | 22.1 | **1.02** |
| `100k_384d` | FAISS Flat (mmap) | **20.3** | 2.50 |
| `100k_384d` | FAISS Flat (RAM) | 69.9 | 2.39 |
| `100k_384d` | zvec (mmap) | 26.3 | 12.31 |
| `100k_1536d` | ultrafine (mmap) | 36.8 | **1.94** |
| `100k_1536d` | FAISS Flat (mmap) | **19.8** | 13.91 |
| `100k_1536d` | FAISS Flat (RAM) | 192.2 | 7.37 |
| `100k_1536d` | zvec (mmap) | 26.3 | 51.03 |
| `1M_128d_sift` | ultrafine (mmap) | 134.9 | **1.57** |
| `1M_128d_sift` | FAISS Flat (mmap) | **19.5** | 16.99 |
| `1M_128d_sift` | FAISS Flat (RAM) | 162.5 | 10.80 |
| `1M_128d_sift` | zvec (mmap) | 45.4 | 48.75 |

</details>

ultrafine opens slower than FAISS mmap on every corpus: 1.1x to 1.4x on `100k_384d`, 1.9x to 3.3x on `100k_1536d` and 6.9x to 8.8x on `1M_128d_sift`. Its first query is the fastest in every row.

### Reader latency under writes & compaction (50k × 384d)

One thread makes 1,000 writes, one per ms (two upserts, then a delete), and then compacts. The store holds 50,000 rows of 384 dimensions, drawn from SciFact; one reader starts a search every 2 ms with `threads=1`. The compaction column rests on 43 to 50 searches per cell, so its p99 is close to the slowest one.

<details open>
<summary>Intel Xeon Platinum 8581C (4 cores)</summary>

| `fsync` policy | No writes p99 (ms) | During writes p99 (ms) | During compaction p99 (ms) | Slowest write (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.72 | 0.79 | 0.84 | 2.6 |
| `group_commit` | 0.76 | 0.81 | 1.46 | 80.2 |
| `every_op` | 0.72 | 0.75 | 0.94 | 22.8 |

</details>

<details>
<summary>AMD EPYC 9B45 (4 cores)</summary>

| `fsync` policy | No writes p99 (ms) | During writes p99 (ms) | During compaction p99 (ms) | Slowest write (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.54 | 0.55 | 0.82 | 2.3 |
| `group_commit` | 0.50 | 0.51 | 0.75 | 285.2 |
| `every_op` | 0.55 | 0.57 | 1.06 | 162.7 |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 cores)</summary>

| `fsync` policy | No writes p99 (ms) | During writes p99 (ms) | During compaction p99 (ms) | Slowest write (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.67 | 0.75 | 0.85 | 2.0 |
| `group_commit` | 0.67 | 0.75 | 1.41 | 49.4 |
| `every_op` | 0.66 | 0.73 | 0.91 | 62.9 |

</details>

### Mem0 concurrent churn (10k × 768d, 1 thread/core)

Mem0 adapter, mixed operations (50% filtered search, 20% insert, 20% update, 10% delete) for 3 s or 40,000 operations, on 10,000 memories of 768 dimensions with one thread per core. Each cell is from the run with the median operations/s of 5 repeats; every repeat runs the stores in a new shuffled order. No store returned an error or a deleted memory. Qdrant flushes its WAL every 5 s, so its times may include no flush.

<details open>
<summary>Intel Xeon Platinum 8581C (4 threads)</summary>

| Store | Throughput (ops/s) | Slowest op (ms) |
| :--- | ---: | ---: |
| ultrafine (`batched`) | 7,880 | 89 |
| ultrafine (`group_commit`) | 3,532 | 87 |
| ultrafine (`every_op`) | 1,685 | 38 |
| ultrafine (`none`) | **7,933** | 86 |
| Mem0 FAISS (mutex rebuild) | 23 | 791 |
| Mem0 ChromaDB | 101 | 159 |
| Mem0 Qdrant (server) | 1,521 | **25** |

</details>

<details>
<summary>AMD EPYC 9B45 (4 threads)</summary>

| Store | Throughput (ops/s) | Slowest op (ms) |
| :--- | ---: | ---: |
| ultrafine (`batched`) | **14,941** | 77 |
| ultrafine (`group_commit`) | 3,353 | 87 |
| ultrafine (`every_op`) | 1,659 | 32 |
| ultrafine (`none`) | 11,173 | 79 |
| Mem0 FAISS (mutex rebuild) | 23 | 542 |
| Mem0 ChromaDB | 119 | 337 |
| Mem0 Qdrant (server) | 1,745 | **29** |

</details>

<details>
<summary>ARM Google Axion / Neoverse V2 (8 threads)</summary>

| Store | Throughput (ops/s) | Slowest op (ms) |
| :--- | ---: | ---: |
| ultrafine (`batched`) | **8,721** | 75 |
| ultrafine (`group_commit`) | 5,909 | 78 |
| ultrafine (`every_op`) | 1,797 | 38 |
| ultrafine (`none`) | 8,573 | 91 |
| Mem0 FAISS (mutex rebuild) | 19 | 1,038 |
| Mem0 ChromaDB | 74 | 1,234 |
| Mem0 Qdrant (server) | 2,465 | **10** |

</details>

- `none` and `batched` are within 2% on Intel and ARM. On AMD `none` is 25% slower than `batched`, and slower in every repeat; the cause was not traced.
- Qdrant has the lowest slowest operation on every machine: 10 to 29 ms, against 32 to 38 ms for ultrafine with `every_op` and 75 to 91 ms with the other policies.

---

## 8. Certificate pruning work per query

`standalone_systems`, $k = 10$ (identical across all three machines).

| Corpus | INT16 rows read (mean) | INT16 rows read (max) | Rows pruned |
| :--- | ---: | ---: | ---: |
| `scifact_384d` (5,183) | 35.0 | 69 | 99.32% |
| `nfcorpus_384d` (3,633) | 33.9 | 66 | 99.07% |
| `arxiv_100k_768d` (100,000) | 38.1 | 70 | 99.96% |
| `dbpedia_100k_1536d` (100,000) | 18.0 | 35 | 99.98% |

---

## 9. Release delta: 0.5.0-rc.1 vs. 0.4.1

Both versions built and run on the same machine, four rounds, arXiv 1M × 768, p50. Speed of 0.5.0-rc.1 relative to 0.4.1; above 1.00x it is faster.

| Workload | Threads | Intel | AMD | ARM |
| :--- | :--- | ---: | ---: | ---: |
| 1% filter, Q=1 | 1 | 5.8x | 10.7x | 6.4x |
| 1% filter, Q=1 | all | 3.4x | 8.0x | 3.3x |
| 1% filter, Q=8 | all | 3.3x | 4.9x | 2.6x |
| Tenant 4k scattered, Q=1 | all | 9.8x | 6.7x | 5.2x |
| Tenant 65k scattered, Q=1 | all | 7.7x | 5.5x | 3.8x |
| Unfiltered, Q=1 | 1 | 1.01x | 1.07x | 1.35x |
| Unfiltered, Q=1 | all | 0.97x | 1.02x | 1.25x |
| Unfiltered, Q=8 | all | 1.12x | 0.99x | 1.17x |
| Unfiltered, Q=256 | all | 1.19x | 1.31x | 1.18x |
| Unfiltered, 1 caller/core | all | 0.96x | 1.02x | 1.26x |

Of 78 searches, 7 are slower in all four rounds on Intel (1%–5%), 3 on AMD (1%–2%), and none on ARM. All of them are unfiltered. Every search: [`report-0.5.0.md`](report-0.5.0.md).

---

## Reproducing

```sh
UF_VERSION=0.5.0-rc.1 BUNDLE_REF=b91602f bench/cloud/run_fleet.sh     # all three machines
ONLY=batch_competitors bench/cloud/run_stage4.sh                       # one step on a VM
```

Locally: `bench/.venv/bin/python bench/run.py <suite> --cores 4` (suites: `pareto`, `batch`, `filtered`, `systems`, `tenants`, `gate`).
