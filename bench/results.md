# Benchmark results, ultrafine 0.5.0-rc.1

Published 0.5.0-rc.1 wheel and crates, bench code `b91602f`, 2026-12-28. Protocol: [`benchmark.md`](benchmark.md).
0.5.0-rc.1 against 0.4.1 on one machine: [`report-0.5.0.md`](report-0.5.0.md).
All 38 steps finished without a failure and all 38 core-budget checks read `ok`.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-28T0330Z-x86-c4-b91602fe8b` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-28T0149Z-x86-c4d-b91602fe8b` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-28T0146Z-arm64-c4a-b91602fe8b` |

- Each machine ran once. Small gaps are not significant.
- "All cores" is 4 threads on Intel and AMD and 8 on arm. A dash: the engine runs one query on one core.
- `ExSet` is the share of queries whose top-10 set equals FP32 brute force. ultrafine makes a different promise: exact
  relative to INT16 brute force. All 350 ultrafine rows graded against that, SIFT (L2) included, have ExSet 1.000. An ExSet below
  1.000 against FP32 comes from the `f32` to `INT16` quantization at ingest, not from the search.
- RAM is the engine's own index size.
- Qdrant server runs its own thread pool, limited to the same cores.
- Every table: [`bench_summary.md`](bench_summary.md).

## Summary

- Without a filter, ultrafine is faster than the FP32 exact scans of FAISS Flat, Qdrant and pgvector. On arXiv 1M with
  all cores it is 3.5x (Qdrant Edge, AMD) to 14x (Qdrant server, arm) faster for one query at a time (section 2), and 4.3x to 8.5x
  faster than FAISS Flat alone (section 1). In batches of 8 it is 4.9x to 37x faster, in batches of 256 2.7x to 20x.
  It uses 29% of the RAM of FAISS Flat. pgvector was measured at 100k only.
- HNSW indexes are much faster on arXiv 1M without a filter: from 2.6x (Qdrant server, arm, all cores) to 141x (zvec, Intel,
  one core).
- With a 1% filter over scattered rows (every 100th) at 1M, ultrafine is the fastest exact engine: 1.9x to 2.8x faster than Qdrant
  Edge exact for one query at a time, 3.3x to 8.0x in batches. Qdrant Edge HNSW is 1.4x faster than ultrafine for one query on AMD, level on
  Intel and 1.6x slower on arm. In batches of 8 and 256 ultrafine is faster than every HNSW engine on all three machines: 1.7x to 5.4x
  against Qdrant Edge, 3.9x to 13x against zvec (section 4).
- With filters that allow runs of consecutive rows at 100k, one core, ultrafine is 1.2x to 2.1x faster than Qdrant Edge HNSW at 0.1%, 1% and
  10% (section 3).
- One tenant's rows in insertion order: ultrafine is faster than Qdrant Edge exact at 256, 16,384 and 65,536 rows; at 1,024 and 4,096
  rows it depends on the machine. After `cluster_by("tenant")` ultrafine is the fastest exact engine at every size.
- With as many callers as cores, ultrafine's p99 is 6x to 26x its p50 unless each caller passes `threads=1`, which costs about 10%
  of the throughput on Intel and arm and doubles it on AMD.
- Compare engines within one machine's table. An earlier run used other VMs, and VMs of one type differ in speed.

## 1. One query at a time, arXiv 1M x 768

`standalone_pareto`, p50 ms over 200 queries. ultrafine is `VerifiedStore`, here and in all sections.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 46.882 | 12.692 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 197.761 | 107.497 | 1.000 | 0.995 | 3072 |
| FAISS SQ8, 3x rescore | 112.939 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 13.677 | — | 0.935 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.332 | — | 0.920 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.693 | 0.690 | 0.945 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.116 | 1.730 | 0.980 | 0.980 | 3840 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 18.908 | 16.512 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 68.587 | 70.337 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 27.982 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 8.915 | — | 0.945 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.209 | — | 0.930 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.497 | 0.660 | 0.950 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 2.257 | 1.225 | 0.970 | 0.970 | 3840 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 25.556 | 4.225 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 135.494 | 35.015 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 157.164 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 14.088 | — | 0.940 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.469 | — | 0.930 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.981 | 0.930 | 0.955 | 0.975 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.555 | 1.422 | 0.975 | 0.975 | 3840 |

</details>

- At one core FAISS SQ8 with 3x rescoring takes 1.5x (AMD) to 6.2x (arm) the time of ultrafine, with ExSet 1.000 on these 200 queries
  and no guarantee.
- PDX IVF with all probes is 1.8x to 3.4x faster than ultrafine at one core, with ExSet 0.935 to 0.945.
- From 1 to 4 cores ultrafine gains 1.1x on AMD and 3.7x on Intel; from 1 to 8 cores on arm, 6.0x.
- The AMD VM scales poorly for one query on 4 cores: on the four corpora of `standalone_pareto` ultrafine gains 1.1x to 1.4x and
  FAISS Flat 0.65x to 1.2x, with all cores busy. Compare engines within the AMD tables, not AMD with other machines.

## 2. One query at a time with a filter, arXiv 1M x 768, all cores

`batch_competitors`, Q=1, ms over 256 queries. The 1% filter allows every 100th row.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 12.695 | 13.524 | 0.255 | 0.366 |
| FAISS Flat, FP32 | 106.634 | 110.047 | 1.170 | 1.190 |
| Qdrant server exact | 77.597 | 83.123 | 1.289 | 1.482 |
| Qdrant Edge exact | 63.009 | 65.619 | 0.482 | 0.770 |
| Qdrant server HNSW+INT8, 3x | 1.790 | 2.096 | 0.870 | 1.028 |
| Qdrant Edge HNSW+INT8, 3x | 0.706 | 1.410 | 0.265 | 0.409 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 16.470 | 17.141 | 0.157 | 0.203 |
| FAISS Flat, FP32 | 70.108 | 73.529 | 0.802 | 0.965 |
| Qdrant server exact | 61.042 | 62.002 | 1.068 | 1.313 |
| Qdrant Edge exact | 57.441 | 58.563 | 0.438 | 0.666 |
| Qdrant server HNSW+INT8, 3x | 1.219 | 1.458 | 0.471 | 0.608 |
| Qdrant Edge HNSW+INT8, 3x | 0.655 | 1.112 | 0.110 | 0.213 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 4.069 | 4.661 | 0.197 | 0.268 |
| FAISS Flat, FP32 | 35.302 | 37.973 | 1.961 | 2.381 |
| Qdrant server exact | 55.407 | 56.306 | 1.501 | 1.844 |
| Qdrant Edge exact | 34.403 | 35.134 | 0.500 | 0.575 |
| Qdrant server HNSW+INT8, 3x | 1.538 | 1.750 | 1.060 | 1.210 |
| Qdrant Edge HNSW+INT8, 3x | 0.916 | 1.120 | 0.322 | 0.374 |

</details>

## 3. Filter selectivity, arXiv 100k x 768, 1 core

`standalone_systems`, p50 ms by share of rows allowed, 100 queries. Allowed rows are runs of consecutive rows.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.020 | 0.057 | 0.364 | 2.285 |
| FAISS Flat + column filter | 0.037 | 0.148 | 1.063 | 17.506 |
| Qdrant Edge exact | 0.034 | 0.161 | 1.265 | 21.104 |
| pgvector exact | 0.161 | 0.681 | 5.162 | 63.240 |
| Qdrant Edge HNSW+INT8, 3x | 0.037 | 0.089 | 0.451 | 0.509 |
| pgvector HNSW, ef 128 | 0.158 | 0.650 | 2.971 | 2.623 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.016 | 0.053 | 0.197 | 1.752 |
| FAISS Flat + column filter | 0.029 | 0.083 | 0.723 | 7.056 |
| Qdrant Edge exact | 0.027 | 0.103 | 1.123 | 7.586 |
| pgvector exact | 0.124 | 0.465 | 5.961 | 50.579 |
| Qdrant Edge HNSW+INT8, 3x | 0.029 | 0.073 | 0.334 | 0.438 |
| pgvector HNSW, ef 128 | 0.126 | 0.435 | 2.697 | 2.307 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.023 | 0.075 | 0.321 | 2.449 |
| FAISS Flat + column filter | 0.047 | 0.175 | 1.510 | 13.533 |
| Qdrant Edge exact | 0.045 | 0.186 | 1.665 | 13.034 |
| pgvector exact | 0.252 | 0.837 | 7.249 | 55.738 |
| Qdrant Edge HNSW+INT8, 3x | 0.047 | 0.136 | 0.609 | 0.745 |
| pgvector HNSW, ef 128 | 0.255 | 0.782 | 4.031 | 3.698 |

</details>

## 4. Batches, arXiv 1M x 768, all cores

`batch_competitors`, ms per query in batches of 8 and of 256.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 2.174 | 1.429 | 0.996 | 0.060 | 0.032 | 0.992 |
| FAISS Flat, FP32 | 20.510 | 9.162 | 0.996 | 0.869 | 0.379 | 1.000 |
| Qdrant server exact | 23.844 | 16.206 | 1.000 | 0.623 | 0.433 | 1.000 |
| Qdrant Edge exact | 19.844 | 13.893 | 0.996 | 0.198 | 0.158 | 1.000 |
| FAISS HNSW, ef 128 | 0.236 | 0.203 | 0.910 | 0.240 | 0.202 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.135 | 0.909 | 0.984 | 0.459 | 0.350 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.677 | 0.649 | 0.984 | 0.104 | 0.078 | 1.000 |
| zvec HNSW+INT8, 3x | 0.130 | 0.105 | 0.918 | 0.423 | 0.425 | 1.000 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 2.419 | 0.813 | 0.996 | 0.044 | 0.027 | 0.992 |
| FAISS Flat, FP32 | 12.735 | 7.350 | 1.000 | 0.669 | 0.297 | 1.000 |
| Qdrant server exact | 14.088 | 12.290 | 1.000 | 0.524 | 0.391 | 1.000 |
| Qdrant Edge exact | 11.951 | 10.451 | 0.996 | 0.173 | 0.134 | 1.000 |
| FAISS HNSW, ef 128 | 0.233 | 0.212 | 0.910 | 0.239 | 0.215 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.092 | 0.891 | 0.973 | 0.380 | 0.338 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.680 | 0.661 | 0.980 | 0.088 | 0.068 | 1.000 |
| zvec HNSW+INT8, 3x | 0.094 | 0.084 | 0.926 | 0.236 | 0.234 | 1.000 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 1.054 | 0.996 | 0.996 | 0.059 | 0.030 | 0.992 |
| FAISS Flat, FP32 | 5.901 | 2.640 | 1.000 | 0.403 | 0.216 | 1.000 |
| Qdrant server exact | 39.218 | 12.669 | 1.000 | 0.864 | 0.453 | 1.000 |
| Qdrant Edge exact | 22.940 | 20.157 | 0.996 | 0.312 | 0.240 | 1.000 |
| FAISS HNSW, ef 128 | 0.146 | 0.105 | 0.914 | 0.159 | 0.106 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.354 | 0.632 | 0.973 | 0.691 | 0.416 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.825 | 0.785 | 0.980 | 0.188 | 0.163 | 1.000 |
| zvec HNSW+INT8, 3x | 0.116 | 0.088 | 0.926 | 0.231 | 0.230 | 1.000 |

</details>

FAISS HNSW at the 1% filter returns the exact top-10 set for 2.7% of queries; its recall falls from 0.99 to 0.65. The recall of Qdrant,
Qdrant Edge and zvec does not fall.

## 5. Tenant filters, arXiv 1M x 768, all cores

`tenants`, one query at a time, p50 ms by rows in the tenant. The corpus holds 2,000 tenants with Zipf sizes.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.027 | 0.065 | 0.194 | 0.358 | 1.108 |
| ultrafine, `cluster_by` | 0.019 | 0.043 | 0.117 | 0.204 | 0.587 |
| FAISS Flat + column filter | 0.046 | 0.155 | 0.604 | 3.995 | 13.161 |
| Qdrant server exact, `is_tenant` | 0.465 | 0.549 | 0.729 | 2.057 | 5.351 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.465 | 0.525 | 0.616 | 1.118 | 1.600 |
| Qdrant Edge exact, `is_tenant` | 0.038 | 0.066 | 0.177 | 0.821 | 2.792 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.041 | 0.053 | 0.085 | 0.390 | 0.469 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.017 | 0.041 | 0.153 | 0.400 | 1.237 |
| ultrafine, `cluster_by` | 0.013 | 0.024 | 0.078 | 0.208 | 0.606 |
| FAISS Flat + column filter | 0.031 | 0.119 | 0.580 | 2.430 | 7.940 |
| Qdrant server exact, `is_tenant` | 0.271 | 0.300 | 0.520 | 1.271 | 4.346 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.282 | 0.306 | 0.371 | 1.009 | 1.326 |
| Qdrant Edge exact, `is_tenant` | 0.023 | 0.036 | 0.231 | 0.870 | 3.353 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.026 | 0.033 | 0.066 | 0.518 | 0.624 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.029 | 0.078 | 0.280 | 0.327 | 0.899 |
| ultrafine, `cluster_by` | 0.021 | 0.044 | 0.114 | 0.155 | 0.374 |
| FAISS Flat + column filter | 0.055 | 0.204 | 1.307 | 5.646 | 20.343 |
| Qdrant server exact, `is_tenant` | 0.558 | 0.600 | 0.792 | 1.530 | 4.462 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.557 | 0.603 | 0.671 | 1.581 | 1.602 |
| Qdrant Edge exact, `is_tenant` | 0.086 | 0.119 | 0.239 | 0.640 | 2.356 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.092 | 0.108 | 0.170 | 0.694 | 0.760 |

</details>

- The two ultrafine rows differ in layout. In insertion order a tenant's rows are scattered; `cluster_by("tenant")` stores them next to
  each other and is 1.3x to 2.5x faster.
- In insertion order ultrafine is 1.4x to 3.0x faster than Qdrant Edge exact at 256 rows and 2.0x to 2.7x at 16,384 and 65,536. At
  1,024 rows it is level on Intel, 1.1x slower on AMD and 1.5x faster on arm; at 4,096 1.1x slower on Intel, 1.5x faster on AMD and
  1.2x slower on arm.
- With `cluster_by`, ultrafine is 1.5x to 6.3x faster than Qdrant Edge exact, at every size. Qdrant Edge HNSW with `is_tenant` is
  1.2x to 1.4x faster than that at 4,096 rows on Intel and AMD and at 65,536 on Intel, level at 65,536 on AMD, and slower elsewhere.
- `cluster_by` orders rows by one field. A filter on an unrelated field (`cat < 10`) took the same time in both layouts. A range over
  insertion order, such as a time range, loses its contiguous rows; that was not measured.

## 6. Concurrent callers, arXiv 1M x 768, no filter

`batch_competitors`, Q=1, one caller per core. The recorded mean agrees with callers / QPS to within 9%, for Qdrant server
HNSW on AMD to within 18%. Qdrant Edge is left out:
its Python binding holds the GIL during a query.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 36.909 | 237.582 | 80 |
| ultrafine, `threads=1` | 55.873 | 59.895 | 71 |
| FAISS Flat, FP32 | 401.026 | 457.987 | 10 |
| FAISS Flat, `threads=1` | 214.795 | 222.831 | 19 |
| Qdrant server exact | 253.005 | 327.822 | 16 |
| FAISS HNSW, ef 128 | 0.786 | 1.134 | 4,990 |
| Qdrant server HNSW+INT8, 3x | 3.422 | 7.035 | 1,106 |
| zvec HNSW+INT8, 3x | 0.375 | 0.814 | 10,186 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 49.518 | 282.488 | 61 |
| ultrafine, `threads=1` | 32.290 | 39.037 | 122 |
| FAISS Flat, FP32 | 285.254 | 321.731 | 14 |
| FAISS Flat, `threads=1` | 120.716 | 174.203 | 32 |
| Qdrant server exact | 228.987 | 301.931 | 17 |
| FAISS HNSW, ef 128 | 0.823 | 1.233 | 4,774 |
| Qdrant server HNSW+INT8, 3x | 2.374 | 5.443 | 1,304 |
| zvec HNSW+INT8, 3x | 0.306 | 0.451 | 12,832 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine, 8 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 11.917 | 311.811 | 256 |
| ultrafine, `threads=1` | 34.785 | 35.276 | 230 |
| FAISS Flat, FP32 | 277.007 | 338.016 | 29 |
| FAISS Flat, `threads=1` | 147.615 | 158.043 | 54 |
| Qdrant server exact | 147.134 | 206.997 | 54 |
| FAISS HNSW, ef 128 | 0.867 | 1.369 | 8,911 |
| Qdrant server HNSW+INT8, 3x | 4.419 | 9.235 | 1,719 |
| zvec HNSW+INT8, 3x | 0.519 | 0.903 | 14,849 |

</details>

ultrafine's callers share one Rayon pool, and a worker waiting for its own scan can start another caller's, so the tail
grows. With as many callers as cores, pass `threads=1`, or use `search_batch` or the Rig adapter, which batches unfiltered queries.

`threads=1` makes the calls even: p99 is then at most 1.2x the p50. It costs throughput where one query scales well over the cores:
71 instead of 80 QPS on Intel and 230 instead of 256 on arm. On AMD it doubles the QPS, from 61 to 122.

## 7. Rig, arXiv 100k x 768, all cores

`rig_competitors`, ms and queries per second at 1 and 8 concurrent requests. `rig-ultrafine` runs in the process; `rig-qdrant` calls a
local Qdrant server over gRPC, so its times include the call. "Coalesced": concurrent requests with the same filter, or with none, share one
batch.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | none | 0.927 | 2.145 | 3.039 | 3,704 |
| rig-ultrafine (mmap, coalesced) | 1% | 0.086 | 0.221 | 0.431 | 34,837 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.599 | 1.406 | 3.058 | 5,348 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.263 | 0.529 | 1.192 | 14,004 |
| rig-qdrant exact (FP32) | none | 23.337 | 51.172 | 77.105 | 156 |
| rig-qdrant exact (FP32) | 1% | 0.416 | 0.812 | 1.785 | 9,194 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | none | 1.276 | 2.936 | 4.313 | 2,769 |
| rig-ultrafine (mmap, coalesced) | 1% | 0.054 | 0.164 | 0.313 | 47,006 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.449 | 1.058 | 2.392 | 7,086 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.125 | 0.298 | 0.699 | 24,459 |
| rig-qdrant exact (FP32) | none | 7.732 | 30.477 | 49.880 | 263 |
| rig-qdrant exact (FP32) | 1% | 0.159 | 0.410 | 0.925 | 18,020 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coalesced) | none | 0.523 | 1.616 | 2.075 | 4,858 |
| rig-ultrafine (mmap, coalesced) | 1% | 0.105 | 0.246 | 0.417 | 32,156 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.808 | 1.657 | 3.488 | 4,538 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.331 | 0.593 | 1.187 | 12,711 |
| rig-qdrant exact (FP32) | none | 8.958 | 15.002 | 23.725 | 520 |
| rig-qdrant exact (FP32) | 1% | 0.416 | 0.752 | 1.477 | 10,024 |

</details>

## 8. Store

Cells read Intel / AMD / arm, all cores.

Opening a store in a fresh process, files in the page cache, median of 3 runs:

| Corpus | Engine | open ms | first query ms |
| :--- | :--- | ---: | ---: |
| 100k_384d | ultrafine `VerifiedStore` | 29.8 / 19.6 / 22.1 | 2.69 / 1.51 / 1.02 |
| 100k_384d | FAISS Flat, mmap | 20.8 / 16.9 / 20.3 | 21.02 / 9.34 / 2.50 |
| 100k_384d | FAISS Flat, RAM | 100.8 / 64.5 / 69.9 | 6.16 / 3.96 / 2.39 |
| 100k_384d | zvec, mmap | 30.0 / 24.5 / 26.3 | 13.02 / 13.15 / 12.31 |
| 100k_1536d | ultrafine `VerifiedStore` | 66.5 / 35.1 / 36.8 | 3.12 / 4.30 / 1.94 |
| 100k_1536d | FAISS Flat, mmap | 20.3 / 17.2 / 19.8 | 45.49 / 29.13 / 13.91 |
| 100k_1536d | FAISS Flat, RAM | 345.0 / 201.3 / 192.2 | 23.01 / 14.77 / 7.37 |
| 100k_1536d | zvec, mmap | 30.3 / 26.3 / 26.3 | 55.01 / 44.35 / 51.03 |
| 1M_128d_sift | ultrafine `VerifiedStore` | 182.4 / 121.8 / 134.9 | 2.54 / 3.48 / 1.57 |
| 1M_128d_sift | FAISS Flat, mmap | 20.7 / 17.1 / 19.5 | 50.31 / 33.61 / 16.99 |
| 1M_128d_sift | FAISS Flat, RAM | 291.5 / 173.8 / 162.5 | 28.45 / 23.99 / 10.80 |
| 1M_128d_sift | zvec, mmap | 55.5 / 41.1 / 45.4 | 51.16 / 42.63 / 48.75 |

Reader latency in ms while another thread makes 1,000 writes, one per ms (two upserts, then a delete), and then compacts. The store holds
50,000 rows of 384 dimensions, drawn from SciFact; one reader starts a search every 2 ms with `threads=1`. The compaction column rests on 43
to 50 searches per cell, so its p99 is close to the slowest one:

| fsync policy | no writes, p99 | during writes, p99 | during compaction, p99 | slowest write |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.72 / 0.54 / 0.67 | 0.79 / 0.55 / 0.75 | 0.84 / 0.82 / 0.85 | 2.6 / 2.3 / 2.0 |
| `group_commit` | 0.76 / 0.50 / 0.67 | 0.81 / 0.51 / 0.75 | 1.46 / 0.75 / 1.41 | 80.2 / 285.2 / 49.4 |
| `every_op` | 0.72 / 0.55 / 0.66 | 0.75 / 0.57 / 0.73 | 0.94 / 1.06 / 0.91 | 22.8 / 162.7 / 62.9 |

Mem0 adapter, mixed operations (50% filtered search, 20% insert, 20% update, 10% delete) for 3 s or 40,000 operations, on 10,000 memories
of 768 dimensions with one thread per core (4 / 4 / 8). Each cell is from the run with the median operations/s of 5 repeats; every repeat
runs the stores in a new shuffled order. No store returned an error. Qdrant flushes its WAL every 5 s, so its times may include no flush:

| Store | operations/s | slowest operation, ms |
| :--- | ---: | ---: |
| ultrafine (every_op) | 1,685 / 1,659 / 1,797 | 38 / 32 / 38 |
| ultrafine (group_commit) | 3,532 / 3,353 / 5,909 | 87 / 87 / 78 |
| ultrafine (batched) | 7,880 / 14,941 / 8,721 | 89 / 77 / 75 |
| ultrafine (none) | 7,933 / 11,173 / 8,573 | 86 / 79 / 91 |
| Mem0 ChromaDB | 101 / 119 / 74 | 159 / 337 / 1234 |
| Mem0 Qdrant (server) | 1,521 / 1,745 / 2,465 | 25 / 29 / 10 |
| Mem0 FAISS (mutex O(N) rebuild) | 23 / 23 / 19 | 791 / 542 / 1038 |

`none` and `batched` are within 2% on Intel and arm. On AMD `none` is 25% slower than `batched`, and slower in every repeat; the cause was not
traced.

## 9. Exact work per query

`standalone_systems`, k = 10, the same on all three machines.

| Corpus | INT16 rows read, mean | max | Rows skipped |
| :--- | ---: | ---: | ---: |
| scifact_384d (5,183) | 35.0 | 69 | 99.32% |
| nfcorpus_384d (3,633) | 33.9 | 66 | 99.07% |
| arxiv_100k_768d (100,000) | 38.1 | 70 | 99.96% |
| dbpedia_100k_1536d (100,000) | 18.0 | 35 | 99.98% |

## 10. Against 0.4.1

Both versions built and run on the same machine, four rounds, arXiv 1M x 768, p50. Speed of 0.5.0-rc.1 relative to 0.4.1; above 1.00x it is
faster:

| Workload | Threads | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: |
| 1% filter, one query | 1 | 5.8x | 10.7x | 6.4x |
| | all | 3.4x | 8.0x | 3.3x |
| 1% filter, batches of 8 | all | 3.3x | 4.9x | 2.6x |
| Tenant of 4k scattered rows, one query | all | 9.8x | 6.7x | 5.2x |
| Tenant of 65k scattered rows, one query | all | 7.7x | 5.5x | 3.8x |
| Unfiltered, one query | 1 | 1.01x | 1.07x | 1.35x |
| | all | 0.97x | 1.02x | 1.25x |
| Unfiltered, batches of 8 | all | 1.12x | 0.99x | 1.17x |
| Unfiltered, batches of 256 | all | 1.19x | 1.31x | 1.18x |
| Unfiltered, one caller per core | all | 0.96x | 1.02x | 1.26x |

Of 78 searches, 7 are slower in all four rounds on Intel (1% to 5%), 3 on AMD (1% to 2%) and none on arm. All of them are unfiltered. Every
search: [`report-0.5.0.md`](report-0.5.0.md).

## Reproducing

```sh
UF_VERSION=0.5.0-rc.1 BUNDLE_REF=b91602f bench/cloud/run_fleet.sh     # all three machines
ONLY=batch_competitors bench/cloud/run_stage4.sh                 # one step on a VM
```

Locally: `bench/.venv/bin/python bench/run.py <suite> --cores 4` (suites: pareto, batch, filtered, systems, tenants, gate).
