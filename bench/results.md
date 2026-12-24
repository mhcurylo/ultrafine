# Benchmark results, ultrafine 0.4.0

Published 0.4.0 wheel and crates, bench code `c4545ac`, 2026-12-23. Protocol: [`benchmark.md`](benchmark.md).
What 0.4.1 changes, measured against 0.4.0: [`report-0.4.1.md`](report-0.4.1.md).
All 38 steps finished without a failure and all 38 core-budget checks read `ok`.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-23T0316Z-x86-c4-c4545acc4a` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-23T0130Z-x86-c4d-c4545acc4a` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-23T0131Z-arm64-c4a-c4545acc4a` |

- Each machine ran once. Small gaps are not significant; section 10 shows how far two runs can differ.
- "All cores" is 4 threads on Intel and AMD and 8 on arm. A dash: the engine runs one query on one core.
- `ExSet` is the share of queries whose top-10 set equals FP32 brute force. ultrafine makes a different promise: exact
  relative to INT16 brute force. All 356 ultrafine rows graded against that, SIFT (L2) included, have ExSet 1.000. An ExSet below
  1.000 against FP32 comes from the `f32` to `INT16` quantization at ingest, not from the search.
- RAM is the engine's own index size.
- Qdrant server runs its own thread pool, limited to the same cores.
- Every table: [`bench_summary.md`](bench_summary.md), with names in [`bench_key.md`](bench_key.md).

## Summary

- Without a filter, ultrafine is faster than the FP32 exact scans of FAISS Flat, Qdrant and pgvector. On arXiv 1M with
  all cores it is 3.1x (Qdrant Edge, Intel) to 9.3x (Qdrant server, arm) faster for one query at a time (section 2), and 4.0x to 6.6x
  faster than FAISS Flat alone (section 1). In batches of 256 it is 1.9x to 14x faster. It uses 29% of the RAM of FAISS Flat. pgvector was measured at 100k
  only.
- HNSW indexes are much faster on arXiv 1M without a filter: from 3.4x (Qdrant server, arm, all cores) to 223x (zvec, Intel,
  one core).
- With a 1% filter over scattered rows (every 100th) at 1M, Qdrant Edge is faster than ultrafine for one query at a time, exact mode
  included. The same holds for tenant filters in insertion order. After `cluster_by("tenant")` ultrafine is the fastest exact engine
  for tenants of 16,384 and 65,536 rows.
- With as many callers as cores, ultrafine's p99 is 5x to 25x its p50 unless each caller passes `threads=1`.
- On Intel, unfiltered search was 8% to 24% slower than in the 0.3.2 run. The VM is the likely cause: engines
  that did not change slowed down there too (section 10).

## 1. One query at a time, arXiv 1M x 768

`standalone_pareto`, p50 ms over 200 queries. ultrafine is `VerifiedIndex`; sections 2 and 4 to 6 time `VerifiedStore`, which takes
19.9 / 17.3 / 5.4 ms (Intel / AMD / arm) for the same scan on all cores.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 74.018 | 22.207 | 0.990 | 0.990 | 880 |
| FAISS Flat, FP32 | 192.864 | 115.600 | 1.000 | 0.995 | 3072 |
| FAISS SQ8, 3x rescore | 108.862 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 13.470 | — | 0.935 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.332 | — | 0.930 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.703 | 0.709 | 0.960 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.123 | 1.728 | 0.985 | 0.990 | 3840 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 25.072 | 17.343 | 0.990 | 0.990 | 880 |
| FAISS Flat, FP32 | 74.877 | 70.243 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 25.880 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 8.402 | — | 0.945 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.199 | — | 0.935 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.482 | 0.657 | 0.945 | 0.990 | 3840 |
| Qdrant server HNSW+INT8, 3x | 2.196 | 1.224 | 0.980 | 0.980 | 3840 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 1 core | All cores | ExSet, 1 core | ExSet, all | RAM MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 34.789 | 5.274 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 135.011 | 34.896 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 157.040 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 14.316 | — | 0.940 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.469 | — | 0.920 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.888 | 0.919 | 0.930 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.715 | 1.480 | 0.970 | 0.970 | 3840 |

</details>

- FAISS SQ8 with 3x rescoring is close to ultrafine on AMD, with ExSet 1.000 on these 200 queries and no guarantee. On
  Intel it took 109 ms here and 64 ms in the 0.3.2 run.
- PDX IVF with all probes is 2.4x to 5.5x faster than ultrafine at one core, with ExSet 0.935 to 0.945.
- From 1 to 4 cores ultrafine gains 1.4x on AMD and 3.3x on Intel; from 1 to 8 cores on arm, 6.6x.

## 2. One query at a time with a filter, arXiv 1M x 768, all cores

`batch_competitors`, Q=1, ms over 256 queries. The 1% filter allows every 100th row. ultrafine is `VerifiedStore`.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 19.931 | 21.022 | 0.951 | 1.677 |
| FAISS Flat, FP32 | 104.617 | 107.942 | 3.312 | 4.125 |
| Qdrant server exact | 85.587 | 92.294 | 1.273 | 1.445 |
| Qdrant Edge exact | 62.542 | 68.650 | 0.403 | 0.740 |
| Qdrant server HNSW+INT8, 3x | 1.802 | 2.066 | 0.914 | 1.058 |
| Qdrant Edge HNSW+INT8, 3x | 0.698 | 1.377 | 0.209 | 0.385 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 17.344 | 17.908 | 1.082 | 1.867 |
| FAISS Flat, FP32 | 69.737 | 93.984 | 3.705 | 3.771 |
| Qdrant server exact | 59.889 | 61.327 | 1.038 | 1.317 |
| Qdrant Edge exact | 57.049 | 57.517 | 0.438 | 0.653 |
| Qdrant server HNSW+INT8, 3x | 1.194 | 1.429 | 0.459 | 0.608 |
| Qdrant Edge HNSW+INT8, 3x | 0.697 | 1.049 | 0.109 | 0.212 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 5.387 | 6.418 | 0.681 | 0.952 |
| FAISS Flat, FP32 | 34.869 | 37.242 | 3.309 | 3.661 |
| Qdrant server exact | 49.851 | 52.825 | 1.675 | 2.049 |
| Qdrant Edge exact | 34.627 | 36.427 | 0.496 | 0.710 |
| Qdrant server HNSW+INT8, 3x | 1.582 | 1.846 | 1.040 | 1.217 |
| Qdrant Edge HNSW+INT8, 3x | 0.918 | 1.114 | 0.333 | 0.381 |

</details>

## 3. Filter selectivity, arXiv 100k x 768, 1 core

`standalone_systems`, p50 ms by share of rows allowed, 100 queries. Allowed rows are runs of consecutive rows.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.053 | 0.139 | 0.442 | 2.284 |
| FAISS Flat + IDSelector | 0.011 | 0.086 | 0.807 | 17.261 |
| Qdrant Edge exact | 0.034 | 0.161 | 1.257 | 20.987 |
| pgvector exact | 0.160 | 0.686 | 5.135 | 61.568 |
| Qdrant Edge HNSW+INT8, 3x | 0.036 | 0.089 | 0.449 | 0.508 |
| pgvector HNSW, ef 128 | 0.158 | 0.647 | 2.836 | 2.508 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.054 | 0.103 | 0.266 | 2.565 |
| FAISS Flat + IDSelector | 0.009 | 0.057 | 0.618 | 8.853 |
| Qdrant Edge exact | 0.027 | 0.102 | 1.088 | 7.341 |
| pgvector exact | 0.124 | 0.457 | 5.780 | 47.255 |
| Qdrant Edge HNSW+INT8, 3x | 0.028 | 0.072 | 0.337 | 0.423 |
| pgvector HNSW, ef 128 | 0.126 | 0.423 | 2.567 | 2.232 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.064 | 0.146 | 0.447 | 3.483 |
| FAISS Flat + IDSelector | 0.019 | 0.117 | 1.215 | 13.489 |
| Qdrant Edge exact | 0.046 | 0.186 | 2.004 | 13.145 |
| pgvector exact | 0.246 | 0.815 | 7.395 | 55.584 |
| Qdrant Edge HNSW+INT8, 3x | 0.048 | 0.141 | 0.612 | 0.740 |
| pgvector HNSW, ef 128 | 0.252 | 0.773 | 4.416 | 3.863 |

</details>

## 4. Batches, arXiv 1M x 768, Q=256, all cores

`batch_competitors`, ms per query.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 2.634 | 0.992 | 0.080 | 0.980 |
| FAISS Flat, FP32 | 9.133 | 0.996 | 0.890 | 1.000 |
| Qdrant server exact | 17.999 | 1.000 | 0.500 | 1.000 |
| Qdrant Edge exact | 13.943 | 0.996 | 0.155 | 1.000 |
| FAISS HNSW, ef 128 | 0.197 | 0.910 | 0.195 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 0.991 | 0.988 | 0.471 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.633 | 0.980 | 0.076 | 1.000 |
| zvec HNSW+INT8, 3x | 0.103 | 0.926 | 0.408 | 1.000 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 1.487 | 0.992 | 0.072 | 0.980 |
| FAISS Flat, FP32 | 7.565 | 1.000 | 1.018 | 1.000 |
| Qdrant server exact | 12.900 | 0.996 | 0.442 | 1.000 |
| Qdrant Edge exact | 10.858 | 0.996 | 0.133 | 1.000 |
| FAISS HNSW, ef 128 | 0.209 | 0.910 | 0.212 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 0.870 | 0.980 | 0.349 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.654 | 0.984 | 0.068 | 1.000 |
| zvec HNSW+INT8, 3x | 0.082 | 0.930 | 0.234 | 1.000 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 1.407 | 0.996 | 0.075 | 0.992 |
| FAISS Flat, FP32 | 2.640 | 1.000 | 0.375 | 1.000 |
| Qdrant server exact | 11.954 | 0.996 | 0.489 | 1.000 |
| Qdrant Edge exact | 20.181 | 1.000 | 0.240 | 1.000 |
| FAISS HNSW, ef 128 | 0.106 | 0.914 | 0.105 | 0.027 |
| Qdrant server HNSW+INT8, 3x | 0.684 | 0.973 | 0.459 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.802 | 0.988 | 0.163 | 1.000 |
| zvec HNSW+INT8, 3x | 0.084 | 0.918 | 0.223 | 1.000 |

</details>

FAISS HNSW at the 1% filter returns the exact top-10 set for 2.7% of queries.

## 5. Tenant filters, arXiv 1M x 768, all cores

`tenants`, one query at a time, p50 ms by rows in the tenant. The corpus holds 2,000 tenants with Zipf sizes.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.122 | 0.371 | 1.868 | 2.404 | 7.706 |
| ultrafine, `cluster_by` | 0.043 | 0.073 | 0.171 | 0.282 | 0.777 |
| FAISS Flat + IDSelector | 2.211 | 2.370 | 3.276 | 8.060 | 18.638 |
| Qdrant server exact, `is_tenant` | 0.447 | 0.541 | 0.673 | 1.710 | 4.417 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.461 | 0.502 | 0.581 | 1.022 | 1.372 |
| Qdrant Edge exact, `is_tenant` | 0.037 | 0.059 | 0.151 | 0.814 | 2.746 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.041 | 0.050 | 0.080 | 0.357 | 0.421 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.080 | 0.402 | 1.419 | 1.887 | 6.560 |
| ultrafine, `cluster_by` | 0.037 | 0.058 | 0.135 | 0.318 | 0.872 |
| FAISS Flat + IDSelector | 2.033 | 2.269 | 2.972 | 5.936 | 13.731 |
| Qdrant server exact, `is_tenant` | 0.267 | 0.304 | 0.509 | 1.258 | 4.271 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.283 | 0.297 | 0.366 | 1.113 | 1.562 |
| Qdrant Edge exact, `is_tenant` | 0.023 | 0.034 | 0.202 | 0.849 | 3.294 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.026 | 0.033 | 0.061 | 0.525 | 0.627 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.163 | 0.484 | 1.933 | 1.239 | 3.399 |
| ultrafine, `cluster_by` | 0.047 | 0.083 | 0.193 | 0.245 | 0.569 |
| FAISS Flat + IDSelector | 1.739 | 2.142 | 3.996 | 8.950 | 24.768 |
| Qdrant server exact, `is_tenant` | 0.526 | 0.584 | 0.774 | 1.523 | 4.520 |
| Qdrant server HNSW+INT8, `is_tenant` | 0.540 | 0.546 | 0.661 | 1.505 | 1.624 |
| Qdrant Edge exact, `is_tenant` | 0.077 | 0.111 | 0.239 | 0.638 | 2.369 |
| Qdrant Edge HNSW+INT8, `is_tenant` | 0.082 | 0.099 | 0.158 | 0.709 | 0.832 |

</details>

- The two ultrafine rows differ in layout. In insertion order a tenant's rows are scattered, and Qdrant Edge exact is 1.4x to 12x
  faster at every size. `cluster_by("tenant")` stores them next to each other and is 2x to 11x faster than insertion order.
- With `cluster_by`, ultrafine is 2.6x to 4.2x faster than the next exact engine at 16,384 and 65,536 rows. Below that, Qdrant Edge
  exact is faster on Intel, and on AMD up to 1,024 rows. Qdrant Edge HNSW with `is_tenant` is faster on Intel and AMD at every size
  but 16,384, and on arm at 4,096.
- `cluster_by` orders rows by one field. A filter on an unrelated field (`cat < 10`) took the same time in both layouts. A range over
  insertion order, such as a time range, loses its contiguous rows; that was not measured.

## 6. Concurrent callers, arXiv 1M x 768, no filter

`batch_competitors`, Q=1, one caller per core. The recorded mean agrees with callers / QPS to within 18%. Qdrant Edge is left out:
its Python binding holds the GIL during a query.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 58.960 | 334.425 | 51 |
| ultrafine, `threads=1` | 80.151 | 81.238 | 50 |
| FAISS Flat, FP32 | 410.005 | 452.773 | 10 |
| FAISS Flat, `threads=1` | 212.635 | 213.957 | 19 |
| Qdrant server exact | 251.995 | 318.004 | 16 |
| FAISS HNSW, ef 128 | 0.769 | 1.121 | 5,078 |
| Qdrant server HNSW+INT8, 3x | 3.430 | 6.801 | 1,110 |
| zvec HNSW+INT8, 3x | 0.367 | 0.508 | 10,545 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 51.889 | 275.994 | 58 |
| ultrafine, `threads=1` | 34.263 | 51.994 | 113 |
| FAISS Flat, FP32 | 282.083 | 313.763 | 14 |
| FAISS Flat, `threads=1` | 172.642 | 227.944 | 22 |
| Qdrant server exact | 225.994 | 301.829 | 18 |
| FAISS HNSW, ef 128 | 0.815 | 1.267 | 4,818 |
| Qdrant server HNSW+INT8, 3x | 2.330 | 5.425 | 1,310 |
| zvec HNSW+INT8, 3x | 0.301 | 0.445 | 12,814 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine, 8 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 16.234 | 402.975 | 193 |
| ultrafine, `threads=1` | 36.647 | 40.095 | 215 |
| FAISS Flat, FP32 | 273.940 | 336.028 | 29 |
| FAISS Flat, `threads=1` | 145.844 | 151.422 | 54 |
| Qdrant server exact | 147.992 | 202.977 | 54 |
| FAISS HNSW, ef 128 | 0.855 | 1.368 | 9,045 |
| Qdrant server HNSW+INT8, 3x | 4.627 | 9.423 | 1,656 |
| zvec HNSW+INT8, 3x | 0.510 | 0.978 | 14,964 |

</details>

ultrafine's callers share one Rayon pool, and a worker waiting for its own scan can start another caller's, so the tail
grows. With as many callers as cores, pass `threads=1`, or use `search_batch` or the Rig adapter, which batches unfiltered queries.

On Intel `threads=1` raises p50 and leaves throughput level (51 and 50 QPS). With the default the calls are uneven: the median is
59 ms, the mean 76 ms and the p99 334 ms. With `threads=1` every call takes about one single-core scan: 74 ms alone, 80 ms with
4 callers. On AMD `threads=1` doubles the QPS, on arm it adds 11%.

## 7. Rig, arXiv 100k x 768, all cores

`rig_competitors`, ms and queries per second at 1 and 8 concurrent requests.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 0.796 | 2.814 | 4.451 | 2,786 |
| rig-ultrafine (mmap, coal) | 1% | 0.322 | 0.739 | 1.446 | 10,530 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.578 | 1.274 | 2.797 | 5,919 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.265 | 0.504 | 1.108 | 14,775 |
| rig-qdrant exact (FP32) | none | 24.665 | 52.987 | 80.303 | 151 |
| rig-qdrant exact (FP32) | 1% | 0.428 | 0.781 | 1.760 | 9,487 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 1.344 | 3.280 | 4.089 | 2,453 |
| rig-ultrafine (mmap, coal) | 1% | 0.297 | 0.743 | 1.448 | 10,409 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.444 | 1.047 | 2.289 | 7,164 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.125 | 0.296 | 0.691 | 24,737 |
| rig-qdrant exact (FP32) | none | 7.599 | 30.709 | 46.713 | 253 |
| rig-qdrant exact (FP32) | 1% | 0.157 | 0.401 | 0.924 | 18,370 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | Filter | p50, 1 request | p50, 8 requests | p99, 8 | QPS, 8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| rig-ultrafine (mmap, coal) | none | 0.610 | 2.574 | 3.274 | 3,081 |
| rig-ultrafine (mmap, coal) | 1% | 0.289 | 0.717 | 1.207 | 10,863 |
| rig-qdrant HNSW+INT8 (3x) | none | 0.771 | 1.631 | 3.404 | 4,630 |
| rig-qdrant HNSW+INT8 (3x) | 1% | 0.302 | 0.552 | 1.103 | 13,639 |
| rig-qdrant exact (FP32) | none | 8.619 | 15.017 | 22.897 | 523 |
| rig-qdrant exact (FP32) | 1% | 0.377 | 0.704 | 1.387 | 10,709 |

</details>

## 8. Store

Cells read Intel / AMD / arm, all cores.

Opening a store in a fresh process, files in the page cache, median of 3 runs:

| Corpus | Engine | open ms | first query ms |
| :--- | :--- | ---: | ---: |
| 100k_384d | ultrafine `VerifiedStore` | 32.6 / 20.9 / 24.9 | 3.79 / 1.95 / 1.13 |
| 100k_384d | ultrafine `VerifiedIndex` | 19.4 / 12.5 / 15.4 | 1.94 / 1.65 / 1.25 |
| 100k_384d | FAISS Flat, mmap | 20.6 / 17.5 / 19.9 | 15.75 / 16.00 / 2.45 |
| 100k_384d | FAISS Flat, RAM | 101.7 / 63.5 / 64.9 | 6.28 / 3.79 / 2.31 |
| 100k_384d | zvec, mmap | 29.2 / 24.8 / 26.3 | 12.83 / 11.42 / 12.98 |
| 100k_1536d | ultrafine `VerifiedStore` | 73.0 / 37.4 / 47.5 | 3.55 / 7.68 / 1.72 |
| 100k_1536d | ultrafine `VerifiedIndex` | 61.9 / 28.7 / 37.7 | 6.18 / 7.95 / 1.99 |
| 100k_1536d | FAISS Flat, mmap | 20.5 / 17.2 / 19.6 | 51.45 / 32.22 / 14.46 |
| 100k_1536d | FAISS Flat, RAM | 345.6 / 196.8 / 191.1 | 23.16 / 14.67 / 7.45 |
| 100k_1536d | zvec, mmap | 33.3 / 24.5 / 27.3 | 55.61 / 42.73 / 53.08 |
| 1M_128d_sift | ultrafine `VerifiedStore` | 188.9 / 123.7 / 143.6 | 4.48 / 4.33 / 1.95 |
| 1M_128d_sift | ultrafine `VerifiedIndex` | 66.1 / 30.7 / 37.4 | 4.84 / 8.34 / 2.41 |
| 1M_128d_sift | FAISS Flat, mmap | 20.8 / 17.1 / 19.9 | 53.59 / 43.17 / 16.70 |
| 1M_128d_sift | FAISS Flat, RAM | 290.3 / 164.7 / 158.6 | 28.13 / 22.31 / 10.52 |
| 1M_128d_sift | zvec, mmap | 52.2 / 40.4 / 44.8 | 52.34 / 44.44 / 48.18 |

Reader latency in ms while another thread writes 1,000 records and then compacts:

| fsync policy | no writes, p99 | during writes, p99 | during compaction, p99 | slowest write |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.89 / 0.51 / 0.83 | 0.96 / 0.56 / 0.90 | 2.59 / 3.88 / 4.26 | 2.6 / 1.9 / 2.1 |
| `group_commit` | 0.88 / 0.51 / 1.05 | 0.95 / 0.58 / 0.88 | 8.23 / 4.79 / 4.92 | 4.5 / 89.6 / 42.6 |
| `every_op` | 0.89 / 0.53 / 0.83 | 0.96 / 0.55 / 0.94 | 2.45 / 5.40 / 5.58 | 82.6 / 87.9 / 29.0 |

Mem0 adapter, 3 s of mixed operations (50% filtered search, 20% insert, 20% update, 10% delete). No store returned an error:

| Store | operations/s | slowest operation, ms |
| :--- | ---: | ---: |
| ultrafine (every_op) | 1,941 / 1,784 / 1,874 | 46 / 43 / 47 |
| ultrafine (group_commit) | 3,124 / 3,674 / 5,708 | 109 / 109 / 110 |
| ultrafine (batched) | 7,420 / 12,453 / 8,853 | 115 / 113 / 109 |
| ultrafine (none) | 6,724 / 11,270 / 8,305 | 118 / 96 / 105 |
| Mem0 ChromaDB | 104 / 129 / 74 | 171 / 440 / 671 |
| Mem0 Qdrant (server) | 1,566 / 1,832 / 2,559 | 16 / 33 / 11 |
| Mem0 FAISS (mutex O(N) rebuild) | 23 / 23 / 19 | 569 / 478 / 537 |

The slowest ultrafine operation took 3.0 to 3.4 s in the 0.3.2 run.

## 9. Exact work per query

`standalone_systems`, k = 10, the same on all three machines.

| Corpus | INT16 rows read, mean | max | Rows skipped |
| :--- | ---: | ---: | ---: |
| scifact_384d (5,183) | 35.0 | 69 | 99.32% |
| nfcorpus_384d (3,633) | 33.9 | 66 | 99.07% |
| arxiv_100k_768d (100,000) | 38.1 | 70 | 99.96% |
| dbpedia_100k_1536d (100,000) | 18.0 | 35 | 99.98% |

## 10. Against 0.3.2

arXiv 1M x 768, all cores, p50 ms per call. Runs of 0.3.2: `runs/2026-12-22T0934Z-x86-c4-a9f5609763`, `runs/2026-12-22T0309Z-x86-c4d-a9f5609763`,
`runs/2026-12-21T1544Z-arm64-c4a-a9f5609763`. The bench code changed between the runs, and each version ran once
on its own VM, so FAISS Flat is shown as a control. Rows are `VerifiedStore` unless named.

| Machine | Workload | ultrafine 0.3.2 | 0.4.0 | Change | FAISS Flat, old run | new run | Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel | no filter, Q=1 | 17.92 | 19.93 | +11% | 120.15 | 104.62 | -13% |
| Intel | no filter, Q=256 | 626.74 | 674.36 | +8% | 2284.31 | 2338.09 | +2% |
| Intel | 1% filter, Q=1 | 1.15 | 0.95 | -17% | 3.58 | 3.31 | -7% |
| Intel | 1% filter, Q=256 | 20.27 | 18.31 | -10% | 255.17 | 227.91 | -11% |
| Intel | no filter, Q=1, `VerifiedIndex` | 17.89 | 22.21 | +24% | 112.77 | 115.60 | +3% |
| AMD | no filter, Q=1 | 17.28 | 17.34 | 0% | 69.66 | 69.74 | 0% |
| AMD | no filter, Q=256 | 379.20 | 380.72 | 0% | 1873.85 | 1936.67 | +3% |
| AMD | 1% filter, Q=1 | 1.08 | 1.08 | 0% | 3.31 | 3.71 | +12% |
| AMD | 1% filter, Q=256 | 17.58 | 16.50 | -6% | 243.68 | 260.60 | +7% |
| AMD | no filter, Q=1, `VerifiedIndex` | 17.29 | 17.34 | 0% | 69.82 | 70.24 | +1% |
| arm | no filter, Q=1 | 5.63 | 5.39 | -4% | 35.09 | 34.87 | -1% |
| arm | no filter, Q=256 | 356.18 | 360.23 | +1% | 671.55 | 675.79 | +1% |
| arm | 1% filter, Q=1 | 0.77 | 0.68 | -11% | 3.78 | 3.31 | -12% |
| arm | 1% filter, Q=256 | 17.06 | 16.38 | -4% | 98.16 | 96.03 | -2% |
| arm | no filter, Q=1, `VerifiedIndex` | 5.60 | 5.27 | -6% | 35.77 | 34.90 | -2% |

- AMD and arm are level or faster.
- Intel is slower without a filter in all three rows. FAISS Flat on arXiv did not slow down to match, but other engines at the
  same version did, one query at a time with all cores: Qdrant server exact 66.0 to 85.6 ms, Qdrant Edge exact 54.8 to 62.5 ms,
  FAISS Flat on SIFT 1M 20.6 to 28.6 ms. On AMD and arm those rows are within 5%. This points to the VM. A small regression is not
  excluded: that needs both versions on one Intel VM. More in [`report-0.4.0.md`](report-0.4.0.md).

## Reproducing

```sh
UF_VERSION=0.4.0 BUNDLE_REF=c4545ac bench/cloud/run_fleet.sh     # all three machines
ONLY=batch_competitors bench/cloud/run_stage4.sh                 # one step on a VM
```

Locally: `bench/.venv/bin/python bench/run.py <suite> --cores 4` (suites: pareto, batch, filtered, systems, tenants, gate).
