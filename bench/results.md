# Benchmark results, ultrafine 0.4.1

Published 0.4.1 wheel and crates, bench code `09e75ed`, 2026-12-24. Protocol: [`benchmark.md`](benchmark.md).
0.4.1 against 0.4.0 on one machine: [`report-0.4.1.md`](report-0.4.1.md).
All 38 steps finished without a failure and all 38 core-budget checks read `ok`.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-24T1602Z-x86-c4-09e75ed47e` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-24T1414Z-x86-c4d-09e75ed47e` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-24T1222Z-arm64-c4a-09e75ed47e` |

- Each machine ran once. Small gaps are not significant; section 10 shows how far two runs can differ.
- "All cores" is 4 threads on Intel and AMD and 8 on arm. A dash: the engine runs one query on one core.
- `ExSet` is the share of queries whose top-10 set equals FP32 brute force. ultrafine makes a different promise: exact
  relative to INT16 brute force. All 364 ultrafine rows graded against that, SIFT (L2) included, have ExSet 1.000. An ExSet below
  1.000 against FP32 comes from the `f32` to `INT16` quantization at ingest, not from the search.
- The ExSet grader of this run failed some correct answers on Intel and AMD, because the score of a row depended on its position in
  the answer. ultrafine and the Qdrant exact rows below are corrected. An x86 ExSet below 1.000 of any other engine is a lower bound.
- RAM is the engine's own index size.
- Qdrant server runs its own thread pool, limited to the same cores.
- Every table: [`bench_summary.md`](bench_summary.md).

## Summary

- Without a filter, ultrafine is faster than the FP32 exact scans of FAISS Flat, Qdrant and pgvector. On arXiv 1M with
  all cores it is 3.6x (Qdrant Edge, AMD) to 10x (Qdrant server, arm) faster for one query at a time (section 2), and 4.5x to 7.1x
  faster than FAISS Flat alone (section 1). In batches of 8 it is 4.8x to 30x faster, in batches of 256 2.2x to 17x.
  It uses 29% of the RAM of FAISS Flat. pgvector was measured at 100k only.
- HNSW indexes are much faster on arXiv 1M without a filter: from 3.4x (Qdrant server, arm, all cores) to 154x (zvec, Intel,
  one core).
- With a 1% filter over scattered rows (every 100th) at 1M, Qdrant Edge is faster than ultrafine for one query at a time, exact mode
  included. The same holds for tenant filters in insertion order. After `cluster_by("tenant")` ultrafine is the fastest exact engine
  for tenants of 16,384 and 65,536 rows.
- With as many callers as cores, ultrafine's p99 is 6x to 33x its p50 unless each caller passes `threads=1`.
- The AMD and Intel VMs were slower than those of the 0.4.0 run, for the other engines too. Compare engines within this run, not this
  run with an earlier one (section 10).

## 1. One query at a time, arXiv 1M x 768

`standalone_pareto`, p50 ms over 200 queries. ultrafine is `VerifiedIndex`; sections 2 and 4 to 6 time `VerifiedStore`, which takes
16.5 / 18.9 / 5.4 ms (Intel / AMD / arm) for the same scan on all cores.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 60.344 | 16.378 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 210.866 | 116.495 | 1.000 | 0.995 | 3072 |
| FAISS SQ8, 3x rescore | 127.159 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 18.055 | — | 0.935 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.392 | — | 0.930 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.825 | 0.781 | 0.970 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.669 | 2.061 | 0.985 | 0.985 | 3840 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 20.868 | 19.024 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 84.464 | 85.461 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 26.273 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 9.620 | — | 0.945 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.261 | — | 0.930 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.579 | 0.857 | 0.950 | 0.970 | 3840 |
| Qdrant server HNSW+INT8, 3x | 2.420 | 1.408 | 0.995 | 0.990 | 3840 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 36.298 | 5.676 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 140.829 | 36.028 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 157.169 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 14.786 | — | 0.940 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.503 | — | 0.935 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 1.094 | 0.974 | 0.970 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 4.615 | 1.511 | 0.980 | 0.980 | 3840 |

</details>

- FAISS SQ8 with 3x rescoring takes 1.3x (AMD) to 4.3x (arm) the time of ultrafine, with ExSet 1.000 on these 200 queries and no
  guarantee.
- PDX IVF with all probes is 2.2x to 3.3x faster than ultrafine at one core, with ExSet 0.935 to 0.945.
- From 1 to 4 cores ultrafine gains 1.1x on AMD and 3.7x on Intel; from 1 to 8 cores on arm, 6.4x. On the AMD VM of the
  side-by-side run it was 1.2x.
- The AMD VM scales poorly for one query on 4 cores: on the four corpora of `standalone_pareto` ultrafine gains 0.89x to 1.17x and
  FAISS Flat 0.53x to 1.03x, with all cores busy. On the AMD VMs of three earlier runs ultrafine gained 1.4x to 1.9x and FAISS Flat
  0.6x to 1.3x. Compare engines within the AMD tables, not AMD with other machines.

## 2. One query at a time with a filter, arXiv 1M x 768, all cores

`batch_competitors`, Q=1, ms over 256 queries. The 1% filter allows every 100th row. ultrafine is `VerifiedStore`.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 16.549 | 18.518 | 1.087 | 1.858 |
| FAISS Flat, FP32 | 116.659 | 126.071 | 3.981 | 4.236 |
| Qdrant server exact | 93.942 | 102.665 | 1.455 | 1.674 |
| Qdrant Edge exact | 70.070 | 101.764 | 0.478 | 0.839 |
| Qdrant server HNSW+INT8, 3x | 2.046 | 2.398 | 1.102 | 1.285 |
| Qdrant Edge HNSW+INT8, 3x | 0.794 | 1.592 | 0.281 | 0.477 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 18.945 | 20.784 | 1.481 | 1.932 |
| FAISS Flat, FP32 | 90.122 | 100.692 | 3.729 | 4.040 |
| Qdrant server exact | 73.680 | 95.581 | 1.361 | 1.800 |
| Qdrant Edge exact | 67.261 | 77.309 | 0.448 | 0.838 |
| Qdrant server HNSW+INT8, 3x | 1.388 | 1.771 | 0.541 | 0.711 |
| Qdrant Edge HNSW+INT8, 3x | 0.765 | 1.211 | 0.112 | 0.230 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 5.420 | 6.111 | 0.648 | 1.006 |
| FAISS Flat, FP32 | 35.511 | 38.493 | 3.624 | 4.110 |
| Qdrant server exact | 54.303 | 55.339 | 1.738 | 2.017 |
| Qdrant Edge exact | 34.399 | 35.466 | 0.548 | 0.764 |
| Qdrant server HNSW+INT8, 3x | 1.611 | 1.852 | 1.045 | 1.189 |
| Qdrant Edge HNSW+INT8, 3x | 0.964 | 1.177 | 0.329 | 0.384 |

</details>

## 3. Filter selectivity, arXiv 100k x 768, 1 core

`standalone_systems`, p50 ms by share of rows allowed, 100 queries. Allowed rows are runs of consecutive rows.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.064 | 0.165 | 0.558 | 2.848 |
| FAISS Flat + IDSelector | 0.014 | 0.107 | 0.995 | 19.726 |
| Qdrant Edge exact | 0.042 | 0.196 | 1.541 | 24.367 |
| pgvector exact | 0.189 | 0.820 | 6.205 | 75.777 |
| Qdrant Edge HNSW+INT8, 3x | 0.045 | 0.109 | 0.562 | 0.643 |
| pgvector HNSW, ef 128 | 0.192 | 0.775 | 3.628 | 3.206 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.051 | 0.105 | 0.295 | 2.442 |
| FAISS Flat + IDSelector | 0.009 | 0.056 | 0.631 | 8.687 |
| Qdrant Edge exact | 0.027 | 0.100 | 1.226 | 7.737 |
| pgvector exact | 0.123 | 0.462 | 8.092 | 47.438 |
| Qdrant Edge HNSW+INT8, 3x | 0.029 | 0.072 | 0.353 | 0.439 |
| pgvector HNSW, ef 128 | 0.125 | 0.427 | 2.927 | 2.546 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.059 | 0.148 | 0.478 | 3.713 |
| FAISS Flat + IDSelector | 0.019 | 0.120 | 1.288 | 14.009 |
| Qdrant Edge exact | 0.046 | 0.188 | 2.491 | 13.533 |
| pgvector exact | 0.246 | 0.871 | 8.472 | 56.966 |
| Qdrant Edge HNSW+INT8, 3x | 0.048 | 0.140 | 0.670 | 0.763 |
| pgvector HNSW, ef 128 | 0.254 | 0.811 | 4.854 | 4.278 |

</details>

## 4. Batches, arXiv 1M x 768, all cores

`batch_competitors`, ms per query in batches of 8 and of 256.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 3.221 | 2.333 | 0.996 | 0.233 | 0.089 | 0.992 |
| FAISS Flat, FP32 | 23.179 | 11.087 | 0.996 | 1.070 | 1.060 | 1.000 |
| Qdrant server exact | 30.206 | 21.546 | 1.000 | 0.749 | 0.603 | 1.000 |
| Qdrant Edge exact | 22.986 | 16.821 | 1.000 | 0.234 | 0.190 | 1.000 |
| FAISS HNSW, ef 128 | 0.264 | 0.219 | 0.910 | 0.251 | 0.226 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.332 | 1.089 | 0.984 | 0.691 | 0.628 | 0.996 |
| Qdrant Edge HNSW+INT8, 3x | 0.742 | 0.716 | 0.980 | 0.121 | 0.092 | 1.000 |
| zvec HNSW+INT8, 3x | 0.144 | 0.119 | 0.926 | 0.475 | 0.463 | 1.000 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 2.622 | 1.093 | 0.996 | 0.250 | 0.085 | 0.992 |
| FAISS Flat, FP32 | 13.981 | 7.379 | 1.000 | 1.043 | 0.999 | 1.000 |
| Qdrant server exact | 15.284 | 12.669 | 1.000 | 0.636 | 0.499 | 1.000 |
| Qdrant Edge exact | 12.457 | 10.436 | 0.996 | 0.179 | 0.135 | 1.000 |
| FAISS HNSW, ef 128 | 0.278 | 0.262 | 0.910 | 0.290 | 0.268 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.169 | 0.992 | 0.992 | 0.430 | 0.379 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.742 | 0.787 | 0.965 | 0.095 | 0.070 | 1.000 |
| zvec HNSW+INT8, 3x | 0.121 | 0.102 | 0.926 | 0.345 | 0.307 | 1.000 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter, Q=8 | Q=256 | ExSet, Q=256 | 1% filter, Q=8 | Q=256 | ExSet, Q=256 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 1.252 | 1.184 | 0.996 | 0.145 | 0.065 | 0.992 |
| FAISS Flat, FP32 | 5.952 | 2.643 | 1.000 | 0.427 | 0.382 | 1.000 |
| Qdrant server exact | 37.234 | 12.699 | 1.000 | 0.912 | 0.503 | 1.000 |
| Qdrant Edge exact | 23.250 | 20.132 | 1.000 | 0.330 | 0.240 | 1.000 |
| FAISS HNSW, ef 128 | 0.145 | 0.105 | 0.914 | 0.139 | 0.105 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 1.336 | 0.652 | 0.984 | 0.668 | 0.435 | 0.996 |
| Qdrant Edge HNSW+INT8, 3x | 0.834 | 0.800 | 0.988 | 0.189 | 0.164 | 1.000 |
| zvec HNSW+INT8, 3x | 0.115 | 0.086 | 0.930 | 0.226 | 0.226 | 1.000 |

</details>

FAISS HNSW at the 1% filter returns the exact top-10 set for 2.7% of queries.

## 5. Tenant filters, arXiv 1M x 768, all cores

`tenants`, one query at a time, p50 ms by rows in the tenant. The corpus holds 2,000 tenants with Zipf sizes.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.141 | 0.435 | 2.027 | 2.306 | 8.465 |
| ultrafine, `cluster_by` | 0.049 | 0.090 | 0.226 | 0.359 | 0.981 |
| FAISS Flat + IDSelector | 2.671 | 2.936 | 4.764 | 9.263 | 21.638 |
| Qdrant server exact, `is_tenant` | 0.522 | 0.608 | 0.939 | 2.210 | 5.551 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.555 | 0.589 | 0.690 | 1.352 | 1.820 |
| Qdrant Edge exact, `is_tenant` | 0.041 | 0.072 | 0.181 | 0.906 | 3.463 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.045 | 0.059 | 0.094 | 0.465 | 0.503 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.092 | 0.334 | 1.115 | 2.476 | 7.078 |
| ultrafine, `cluster_by` | 0.035 | 0.062 | 0.155 | 0.385 | 1.074 |
| FAISS Flat + IDSelector | 2.120 | 2.708 | 4.014 | 7.485 | 14.277 |
| Qdrant server exact, `is_tenant` | 0.279 | 0.326 | 0.567 | 1.356 | 5.157 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.292 | 0.327 | 0.388 | 1.054 | 1.664 |
| Qdrant Edge exact, `is_tenant` | 0.023 | 0.038 | 0.284 | 1.119 | 4.677 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.029 | 0.035 | 0.074 | 0.572 | 0.804 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.122 | 0.421 | 1.478 | 0.995 | 3.231 |
| ultrafine, `cluster_by` | 0.044 | 0.082 | 0.190 | 0.244 | 0.570 |
| FAISS Flat + IDSelector | 1.769 | 2.190 | 4.090 | 9.373 | 25.389 |
| Qdrant server exact, `is_tenant` | 0.546 | 0.582 | 0.796 | 1.523 | 4.517 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.541 | 0.565 | 0.660 | 1.568 | 1.716 |
| Qdrant Edge exact, `is_tenant` | 0.076 | 0.111 | 0.237 | 0.652 | 2.396 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.083 | 0.100 | 0.161 | 0.787 | 0.890 |

</details>

- The two ultrafine rows differ in layout. In insertion order a tenant's rows are scattered, and Qdrant Edge exact is 1.4x to 11x
  faster at every size. `cluster_by("tenant")` stores them next to each other and is 2.6x to 9x faster than insertion order.
- With `cluster_by`, ultrafine is 2.5x to 4.4x faster than the next exact engine at 16,384 and 65,536 rows. Below that, Qdrant Edge
  exact is faster on Intel, and on AMD up to 1,024 rows. Qdrant Edge HNSW with `is_tenant` is faster on Intel and AMD at every size
  but 16,384, and on arm at 4,096.
- `cluster_by` orders rows by one field. A filter on an unrelated field (`cat < 10`) took the same time in both layouts. A range over
  insertion order, such as a time range, loses its contiguous rows; that was not measured.

## 6. Concurrent callers, arXiv 1M x 768, no filter

`batch_competitors`, Q=1, one caller per core. The recorded mean agrees with callers / QPS to within 7%. Qdrant Edge is left out:
its Python binding holds the GIL during a query.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 49.347 | 316.459 | 61 |
| ultrafine, `threads=1` | 65.868 | 70.945 | 61 |
| FAISS Flat, FP32 | 467.022 | 520.274 | 9 |
| FAISS Flat, `threads=1` | 221.528 | 237.598 | 18 |
| Qdrant server exact | 279.964 | 371.846 | 14 |
| FAISS HNSW, ef 128 | 0.880 | 1.374 | 4,443 |
| Qdrant server HNSW+INT8, 3x | 3.929 | 7.928 | 974 |
| zvec HNSW+INT8, 3x | 0.412 | 0.580 | 9,278 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 56.409 | 337.063 | 53 |
| ultrafine, `threads=1` | 41.447 | 65.634 | 102 |
| FAISS Flat, FP32 | 319.980 | 363.044 | 12 |
| FAISS Flat, `threads=1` | 195.381 | 270.879 | 21 |
| Qdrant server exact | 271.977 | 387.644 | 15 |
| FAISS HNSW, ef 128 | 1.048 | 1.656 | 3,734 |
| Qdrant server HNSW+INT8, 3x | 3.154 | 6.352 | 1,207 |
| zvec HNSW+INT8, 3x | 0.377 | 0.584 | 10,144 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine, 8 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 16.813 | 561.015 | 191 |
| ultrafine, `threads=1` | 36.780 | 38.254 | 217 |
| FAISS Flat, FP32 | 276.948 | 341.989 | 29 |
| FAISS Flat, `threads=1` | 149.115 | 154.941 | 53 |
| Qdrant server exact | 151.994 | 220.999 | 52 |
| FAISS HNSW, ef 128 | 0.857 | 1.353 | 8,991 |
| Qdrant server HNSW+INT8, 3x | 4.701 | 9.795 | 1,616 |
| zvec HNSW+INT8, 3x | 0.525 | 0.952 | 14,605 |

</details>

ultrafine's callers share one Rayon pool, and a worker waiting for its own scan can start another caller's, so the tail
grows. With as many callers as cores, pass `threads=1`, or use `search_batch` or the Rig adapter, which batches unfiltered queries.

On Intel `threads=1` raises p50 and leaves throughput level (61 QPS). With the default the calls are uneven: the median is
49 ms, the mean 64 ms and the p99 316 ms. With `threads=1` every call takes about one single-core scan: 60 ms alone, 66 ms with
4 callers. On AMD `threads=1` gives 1.9x the QPS, on arm 1.1x.

## 7. Rig, arXiv 100k x 768, all cores

`rig_competitors`, ms and queries per second at 1 and 8 concurrent requests.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 0.964 | 2.769 | 3.805 | 2,817 |
| rig-ultrafine (mmap, coal) | 1% | 0.396 | 0.842 | 1.612 | 9,291 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.682 | 1.577 | 3.319 | 4,774 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.295 | 0.586 | 1.292 | 12,673 |
| rig-qdrant exact (FP32) | none | 25.375 | 55.089 | 84.275 | 145 |
| rig-qdrant exact (FP32) | 1% | 0.466 | 0.900 | 1.944 | 8,299 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 1.391 | 3.135 | 4.429 | 2,590 |
| rig-ultrafine (mmap, coal) | 1% | 0.185 | 0.691 | 1.363 | 11,238 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.455 | 1.093 | 2.485 | 6,816 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.128 | 0.308 | 0.710 | 23,659 |
| rig-qdrant exact (FP32) | none | 9.692 | 35.508 | 54.760 | 233 |
| rig-qdrant exact (FP32) | 1% | 0.160 | 0.416 | 0.955 | 17,689 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 0.565 | 1.691 | 2.087 | 4,658 |
| rig-ultrafine (mmap, coal) | 1% | 0.278 | 0.636 | 1.063 | 12,202 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.783 | 1.598 | 3.378 | 4,705 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.298 | 0.557 | 1.144 | 13,480 |
| rig-qdrant exact (FP32) | none | 8.649 | 14.963 | 21.027 | 528 |
| rig-qdrant exact (FP32) | 1% | 0.368 | 0.701 | 1.344 | 10,810 |

</details>

## 8. Store

Cells read Intel / AMD / arm, all cores.

Opening a store in a fresh process, files in the page cache, median of 3 runs:

| Corpus | Engine | open ms | first query ms |
| :--- | :--- | ---: | ---: |
| 100k_384d | ultrafine `VerifiedStore` | 39.8 / 23.5 / 27.0 | 3.07 / 6.69 / 1.08 |
| 100k_384d | ultrafine `VerifiedIndex` | 27.1 / 15.2 / 15.7 | 7.58 / 4.31 / 0.99 |
| 100k_384d | FAISS Flat, mmap | 24.2 / 22.1 / 21.7 | 21.33 / 16.11 / 2.43 |
| 100k_384d | FAISS Flat, RAM | 119.1 / 71.9 / 68.5 | 6.86 / 4.50 / 2.35 |
| 100k_384d | zvec, mmap | 36.3 / 28.2 / 28.4 | 16.57 / 12.62 / 12.60 |
| 100k_1536d | ultrafine `VerifiedStore` | 87.1 / 41.0 / 50.1 | 3.66 / 6.07 / 1.84 |
| 100k_1536d | ultrafine `VerifiedIndex` | 75.3 / 32.3 / 38.9 | 3.87 / 8.18 / 1.83 |
| 100k_1536d | FAISS Flat, mmap | 24.4 / 22.1 / 21.1 | 47.12 / 34.27 / 12.12 |
| 100k_1536d | FAISS Flat, RAM | 393.5 / 202.8 / 194.4 | 25.49 / 15.42 / 7.42 |
| 100k_1536d | zvec, mmap | 37.0 / 27.6 / 28.2 | 62.00 / 45.19 / 53.57 |
| 1M_128d_sift | ultrafine `VerifiedStore` | 214.3 / 129.6 / 146.6 | 3.66 / 4.20 / 1.70 |
| 1M_128d_sift | ultrafine `VerifiedIndex` | 73.8 / 33.1 / 38.7 | 4.01 / 11.20 / 2.40 |
| 1M_128d_sift | FAISS Flat, mmap | 24.5 / 19.6 / 21.7 | 48.53 / 41.12 / 14.80 |
| 1M_128d_sift | FAISS Flat, RAM | 332.7 / 166.5 / 160.4 | 31.35 / 22.05 / 10.64 |
| 1M_128d_sift | zvec, mmap | 63.8 / 40.6 / 46.4 | 55.86 / 44.08 / 48.97 |

Reader latency in ms while another thread writes 1,000 records and then compacts:

| fsync policy | no writes, p99 | during writes, p99 | during compaction, p99 | slowest write |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.89 / 0.64 / 0.86 | 0.95 / 0.68 / 0.88 | 7.57 / 1.54 / 1.86 | 2.6 / 1.8 / 2.3 |
| `group_commit` | 0.90 / 0.73 / 0.89 | 0.97 / 0.69 / 0.95 | 7.93 / 5.32 / 1.85 | 26.5 / 75.4 / 99.6 |
| `every_op` | 0.91 / 0.65 / 0.87 | 0.98 / 0.71 / 0.92 | 7.43 / 5.34 / 2.67 | 11.0 / 21.7 / 109.3 |

Mem0 adapter, 3 s of mixed operations (50% filtered search, 20% insert, 20% update, 10% delete). No store returned an error.
Qdrant flushes its WAL every 5 s, so its times may include no flush:

| Store | operations/s | slowest operation, ms |
| :--- | ---: | ---: |
| ultrafine (every_op) | 1,885 / 1,749 / 1,694 | 51 / 43 / 51 |
| ultrafine (group_commit) | 3,002 / 3,642 / 5,357 | 120 / 104 / 117 |
| ultrafine (batched) | 6,396 / 12,467 / 8,721 | 127 / 101 / 117 |
| ultrafine (none) | 6,160 / 9,044 / 8,303 | 121 / 107 / 110 |
| Mem0 ChromaDB | 97 / 115 / 73 | 123 / 349 / 417 |
| Mem0 Qdrant (server) | 1,509 / 1,584 / 2,387 | 17 / 21 / 18 |
| Mem0 FAISS (mutex O(N) rebuild) | 20 / 23 / 19 | 661 / 507 / 549 |

Each store ran once, in the order shown, so small gaps are not results. In 8 shuffled repeats on fresh VMs `none` and `batched`
were within 1% on Intel and arm; on AMD `none` was 7% slower than `batched`.

## 9. Exact work per query

`standalone_systems`, k = 10, the same on all three machines.

| Corpus | INT16 rows read, mean | max | Rows skipped |
| :--- | ---: | ---: | ---: |
| scifact_384d (5,183) | 35.0 | 69 | 99.32% |
| nfcorpus_384d (3,633) | 33.9 | 66 | 99.07% |
| arxiv_100k_768d (100,000) | 38.1 | 70 | 99.96% |
| dbpedia_100k_1536d (100,000) | 18.0 | 35 | 99.98% |

## 10. Against the 0.4.0 run

Both versions side by side on one machine, arm and AMD: [`report-0.4.1.md`](report-0.4.1.md). That is the comparison to use. The table
below compares this run with the 0.4.0 run (`runs/2026-12-23T0316Z-x86-c4-c4545acc4a`, `runs/2026-12-23T0130Z-x86-c4d-c4545acc4a`,
`runs/2026-12-23T0131Z-arm64-c4a-c4545acc4a`), each on its own VM, and shows how much the machines differ. FAISS Flat is the same version
in both. arXiv 1M x 768, all cores, p50 ms per call. Rows are `VerifiedStore` unless named.

| Machine | Workload | ultrafine 0.4.0 | 0.4.1 | Change | FAISS Flat, old run | new run | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel | no filter, Q=1 | 19.93 | 16.55 | -17% | 104.62 | 116.66 | +12% |
| Intel | no filter, Q=256 | 674.36 | 597.30 | -11% | 2338.09 | 2838.27 | +21% |
| Intel | 1% filter, Q=1 | 0.95 | 1.09 | +14% | 3.31 | 3.98 | +20% |
| Intel | 1% filter, Q=256 | 18.31 | 20.12 | +10% | 227.91 | 271.23 | +19% |
| Intel | no filter, Q=1, `VerifiedIndex` | 22.21 | 16.38 | -26% | 115.60 | 116.49 | +1% |
| AMD | no filter, Q=1 | 17.34 | 18.94 | +9% | 69.74 | 90.12 | +29% |
| AMD | no filter, Q=256 | 380.72 | 279.89 | -26% | 1936.67 | 1888.98 | -2% |
| AMD | 1% filter, Q=1 | 1.08 | 1.48 | +37% | 3.71 | 3.73 | +1% |
| AMD | 1% filter, Q=256 | 16.50 | 16.39 | -1% | 260.60 | 255.74 | -2% |
| AMD | no filter, Q=1, `VerifiedIndex` | 17.34 | 19.02 | +10% | 70.24 | 85.46 | +22% |
| arm | no filter, Q=1 | 5.39 | 5.42 | +1% | 34.87 | 35.51 | +2% |
| arm | no filter, Q=256 | 360.23 | 303.16 | -16% | 675.79 | 676.53 | 0% |
| arm | 1% filter, Q=1 | 0.68 | 0.65 | -5% | 3.31 | 3.62 | +10% |
| arm | 1% filter, Q=256 | 16.38 | 15.21 | -7% | 96.03 | 98.25 | +2% |
| arm | no filter, Q=1, `VerifiedIndex` | 5.27 | 5.68 | +8% | 34.90 | 36.03 | +3% |

- AMD: for one unfiltered query on all cores, the exact scans of FAISS Flat, Qdrant and Qdrant Edge took 18% to 29% longer than in the
  0.4.0 run. Side by side on one VM, 0.4.1 is 1.04x as fast as 0.4.0 without a filter and 0.96x with the 1% filter, so the code accounts
  for about 4% of the +37% in the table.
- Intel: the other engines took 5% to 33% longer in `batch_competitors` on all cores. ultrafine is faster without a filter all the same. The two versions were
  not measured side by side on Intel.
- arm: 31 of the 36 `batch_competitors` rows of the other engines are within 5% of the 0.4.0 run.

## Reproducing

```sh
UF_VERSION=0.4.1 BUNDLE_REF=09e75ed bench/cloud/run_fleet.sh     # all three machines
ONLY=batch_competitors bench/cloud/run_stage4.sh                 # one step on a VM
```

Locally: `bench/.venv/bin/python bench/run.py <suite> --cores 4` (suites: pareto, batch, filtered, systems, tenants, gate).
