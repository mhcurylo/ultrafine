# ultrafine 0.4.0 benchmark, fleet run v040

Published 0.4.0 wheel and crates, bench code `c4545ac`, 2026-12-23, Google Cloud VMs. Each machine ran once.
All 38 steps finished without a failure and all 38 core-budget log lines read `ok`.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-23T0316Z-x86-c4-c4545acc4a` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-23T0130Z-x86-c4d-c4545acc4a` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-23T0131Z-arm64-c4a-c4545acc4a` |

Every table of the runs: [`bench_summary.md`](bench_summary.md), written by `report.py`, with names in
[`bench_key.md`](bench_key.md). Rig, store opening and Mem0 tables: [`results.md`](results.md).

## Findings

- All 356 ultrafine rows graded against INT16 brute force have ExSet 1.000, SIFT (L2) included.
- One unfiltered query on arXiv 1M, all cores: ultrafine is 3.1x to 9.3x faster than the exact scans of FAISS Flat, Qdrant
  server and Qdrant Edge, and 4.0x to 6.6x faster than FAISS Flat alone. In batches of 256 the range is 1.9x (FAISS Flat, arm) to
  14x (Qdrant Edge, arm).
- HNSW is faster still without a filter: 3.4x (Qdrant server, arm, 8 cores) to 223x (zvec, Intel, 1 core), with ExSet 0.920 to
  0.990.
- One query with a 1% filter over scattered rows (every 100th): Qdrant Edge exact is 1.4x to 2.5x faster than ultrafine on every
  machine. In batches of 256 ultrafine is 1.9x to 3.2x faster than Qdrant Edge exact.
- With one Python caller per core, pass `threads=1`: without a filter p99 is 40 to 81 ms, against 276 to 403 ms with the
  default. See "Concurrent callers".
- The slower unfiltered search on Intel is probably the VM and not 0.4.0. Qdrant's exact scans, at the same version in both
  runs, slowed down by 14% to 31% there, one query at a time. See "Against 0.3.2".

## What can be used

From checking the raw rows. The first group lists the defects of the 0.3.2 run, the second what remains.

| Results | Verdict | What was checked |
| :--- | :--- | :--- |
| Peak cores | Fixed | 5 of 1,868 rows read above 1.05x their budget, all at 1 core, the highest 1.07. In the 0.3.2 run it was 384 of 1,188 |
| Qdrant Edge with several callers | Removed | The binding holds the GIL, so these rows are no longer run |
| Active cores of pgvector | Fixed | An unfiltered exact scan shows 3.7 to 4.7 cores |
| Opening a store | Fixed | Files were 100% in the page cache on every row. `zvec_ram` holds its data in anonymous memory, unlike `zvec_mmap` |
| Mem0 operations per second | Fixed | Only operations inside the 3 s window count. ultrafine runs end within 9 ms of it |
| Rig latency | Fixed | Every cell runs for at least 2 s |
| Qdrant HNSW on arXiv 1M | Fixed | Both suites use one build with the same payload index |
| Recorded latency with several callers | Usable | The recorded mean is 0.82 to 1.00 of callers / QPS over 392 rows |
| Intel against 0.3.2 | Don't use | The two VMs differ. See "Against 0.3.2" |
| AMD against 0.3.2 | With care | The canary (FAISS Flat, 1 core) drifted by 21%. `benchmark.md` allows 5% |
| Slowest write, `group_commit` and `every_op` | Don't use | It measures the queue of the load generator. See "Writes" |
| Index MB | With care | Computed, not measured. For FAISS SQ8 it leaves out the FP32 vectors it rescores on. See "Memory" |
| Qdrant Edge exact on arm | With care | It kept about 4 of 8 cores busy, with 8 segments and 8 search threads. The cause is not known |
| Reader p99 during compaction | With care | 50 or 51 reads per cell, so it is close to the maximum |
| Mem0, `none` against `batched` | Not explained | `none` syncs less but was 6% to 10% slower on all three machines |
| Gaps below about 10% | Don't use | One run per machine. The unfiltered arXiv 1M scan of ultrafine on Intel took 19.7 to 22.2 ms in different steps |

ExSet is the share of queries whose top-10 set equals FP32 brute force. Over 200 to 256 queries its standard error is about
0.02 at 0.93, so small differences between HNSW rows mean nothing.

## Against 0.3.2

p50 ms, one query at a time, no filter. Competitor versions are the same in both runs. The bench code changed.

| Workload | Engine | Intel 0.3.2 run, ms | Intel 0.4.0 run, ms | Intel | AMD | arm |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| arXiv 1M, all cores | Qdrant server exact | 66.017 | 85.587 | +30% | 0% | -5% |
| arXiv 1M, all cores | Qdrant Edge exact | 54.836 | 62.542 | +14% | -1% | -2% |
| arXiv 1M, all cores | FAISS Flat, batch step | 120.147 | 104.617 | -13% | 0% | -1% |
| arXiv 1M, all cores | FAISS Flat, single-query step | 112.769 | 115.600 | +3% | +1% | -2% |
| arXiv 1M, all cores | ultrafine `VerifiedStore` | 17.918 | 19.931 | +11% | 0% | -4% |
| arXiv 1M, all cores | ultrafine `VerifiedIndex` | 17.887 | 22.207 | +24% | 0% | -6% |
| SIFT 1M, all cores | FAISS Flat | 20.566 | 28.597 | +39% | +1% | -3% |
| SIFT 1M, all cores | ultrafine `VerifiedStore` | 3.030 | 3.680 | +21% | +10% | -7% |
| arXiv 1M, 1 core | FAISS SQ8, 3x rescore | 64.365 | 108.862 | +69% | -7% | 0% |
| arXiv 1M, 1 core | ultrafine `VerifiedIndex` | 69.523 | 74.018 | +6% | +4% | 0% |
| arXiv 100k, 1 core | FAISS SQ8, 3x rescore | 4.139 | 2.999 | -28% | +9% | +3% |
| arXiv 100k, 1 core | ultrafine `VerifiedIndex` | 3.470 | 2.258 | -35% | 0% | -4% |

- AMD and arm: ultrafine is within 4% of the 0.3.2 run or faster, except SIFT on AMD with 4 cores (+10%).
- Intel: engines that did not change moved as much as ultrafine did. With all cores on 1M rows most got slower; on
  100k rows at 1 core ultrafine and FAISS SQ8 got faster. On AMD the all-core rows of Qdrant exact and FAISS Flat stayed
  within 1%, so the new bench code does not explain it.
- The AVX-512 scan kernel is the same in 0.3.2 and 0.4.0, and AMD runs it too.
- This points to a different host with faster cores and slower memory. It is an inference: no hardware counters were read,
  and FAISS Flat on arXiv 1M does not fit the pattern. A small regression in 0.4.0 is not excluded.
- The canary missed it. It runs at 1 core and moved by 1% on Intel.

## One query at a time, arXiv 1M x 768

p50 ms over 200 queries. A dash: the engine runs one query on one core. ultrafine is `VerifiedIndex`. Qdrant
server is called over gRPC on localhost.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 1 core | 4 cores | ExSet, 1 core | ExSet, 4 cores | Index MB |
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

| Engine | 1 core | 4 cores | ExSet, 1 core | ExSet, 4 cores | Index MB |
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

| Engine | 1 core | 8 cores | ExSet, 1 core | ExSet, 8 cores | Index MB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 34.789 | 5.274 | 0.995 | 0.995 | 880 |
| FAISS Flat, FP32 | 135.011 | 34.896 | 1.000 | 1.000 | 3072 |
| FAISS SQ8, 3x rescore | 157.040 | — | 1.000 | — | 768 |
| PDX IVF FP32, all probes | 14.316 | — | 0.940 | — | 3072 |
| zvec HNSW+INT8, 3x refine | 0.469 | — | 0.920 | — | 4195 |
| Qdrant Edge HNSW+INT8, 3x | 0.888 | 0.919 | 0.930 | 0.985 | 3840 |
| Qdrant server HNSW+INT8, 3x | 3.715 | 1.480 | 0.970 | 0.970 | 3840 |

</details>

- FAISS SQ8 with 3x rescoring is level with ultrafine on AMD at 1 core, with ExSet 1.000 on these 200 queries and no guarantee.
- PDX with all probes prunes by probability. It is 2.4x to 5.5x faster than ultrafine at 1 core, with ExSet 0.935 to 0.945.
- ultrafine gains 3.3x from 4 cores on Intel, 1.4x on AMD, and 6.6x from 8 cores on arm. On AMD, ultrafine, FAISS Flat and
  Qdrant Edge all read 44 to 54 GB/s with one caller, which fits a memory limit. Four callers with `threads=1` reach twice the
  scan rate of one caller, but they can share cached rows, so this does not settle it.

## One query at a time with a filter, arXiv 1M x 768, all cores

ms over 256 queries. The 1% filter allows every 100th row. ultrafine is `VerifiedStore`. FAISS Flat runs a filtered query on one
core.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 | Cores used, 1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 19.931 | 21.022 | 0.951 | 1.677 | 3.1 |
| FAISS Flat, FP32 | 104.617 | 107.942 | 3.312 | 4.125 | 1.0 |
| Qdrant server exact | 85.587 | 92.294 | 1.273 | 1.445 | 1.6 |
| Qdrant Edge exact | 62.542 | 68.650 | 0.403 | 0.740 | 3.3 |
| Qdrant server HNSW+INT8, 3x | 1.802 | 2.066 | 0.914 | 1.058 | 1.4 |
| Qdrant Edge HNSW+INT8, 3x | 0.698 | 1.377 | 0.209 | 0.385 | 3.1 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 | Cores used, 1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 17.344 | 17.908 | 1.082 | 1.867 | 3.3 |
| FAISS Flat, FP32 | 69.737 | 93.984 | 3.705 | 3.771 | 1.0 |
| Qdrant server exact | 59.889 | 61.327 | 1.038 | 1.317 | 1.8 |
| Qdrant Edge exact | 57.049 | 57.517 | 0.438 | 0.653 | 3.3 |
| Qdrant server HNSW+INT8, 3x | 1.194 | 1.429 | 0.459 | 0.608 | 1.6 |
| Qdrant Edge HNSW+INT8, 3x | 0.697 | 1.049 | 0.109 | 0.212 | 3.1 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter p50 | p99 | 1% filter p50 | p99 | Cores used, 1% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine | 5.387 | 6.418 | 0.681 | 0.952 | 5.4 |
| FAISS Flat, FP32 | 34.869 | 37.242 | 3.309 | 3.661 | 1.0 |
| Qdrant server exact | 49.851 | 52.825 | 1.675 | 2.049 | 2.0 |
| Qdrant Edge exact | 34.627 | 36.427 | 0.496 | 0.710 | 4.2 |
| Qdrant server HNSW+INT8, 3x | 1.582 | 1.846 | 1.040 | 1.217 | 1.9 |
| Qdrant Edge HNSW+INT8, 3x | 0.918 | 1.114 | 0.333 | 0.381 | 4.2 |

</details>

The allowed rows are scattered here: each one sits in a different 16-row tile. D-144 and D-147 propose fixes; neither is
measured on these machines.

## Filter selectivity, arXiv 100k x 768, 1 core

p50 ms by share of rows allowed. Allowed rows are runs of consecutive rows.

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

FAISS Flat and Qdrant Edge exact are faster than ultrafine at 0.1%, and FAISS Flat at 1% too. ultrafine is the fastest exact engine at 10% and 100%.

## Tenant filters, arXiv 1M x 768, all cores

p50 ms by rows in the tenant, one query at a time. Qdrant rows use `is_tenant`. The largest size has a single tenant.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.122 | 0.371 | 1.868 | 2.404 | 7.706 |
| ultrafine, `cluster_by` | 0.043 | 0.073 | 0.171 | 0.282 | 0.777 |
| FAISS Flat + IDSelector | 2.211 | 2.370 | 3.276 | 8.060 | 18.638 |
| Qdrant server exact | 0.447 | 0.541 | 0.673 | 1.710 | 4.417 |
| Qdrant Edge exact | 0.037 | 0.059 | 0.151 | 0.814 | 2.746 |
| Qdrant server HNSW+INT8, 3x | 0.461 | 0.502 | 0.581 | 1.022 | 1.372 |
| Qdrant Edge HNSW+INT8, 3x | 0.041 | 0.050 | 0.080 | 0.357 | 0.421 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.080 | 0.402 | 1.419 | 1.887 | 6.560 |
| ultrafine, `cluster_by` | 0.037 | 0.058 | 0.135 | 0.318 | 0.872 |
| FAISS Flat + IDSelector | 2.033 | 2.269 | 2.972 | 5.936 | 13.731 |
| Qdrant server exact | 0.267 | 0.304 | 0.509 | 1.258 | 4.271 |
| Qdrant Edge exact | 0.023 | 0.034 | 0.202 | 0.849 | 3.294 |
| Qdrant server HNSW+INT8, 3x | 0.283 | 0.297 | 0.366 | 1.113 | 1.562 |
| Qdrant Edge HNSW+INT8, 3x | 0.026 | 0.033 | 0.061 | 0.525 | 0.627 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 256 | 1,024 | 4,096 | 16,384 | 65,536 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine, insertion order | 0.163 | 0.484 | 1.933 | 1.239 | 3.399 |
| ultrafine, `cluster_by` | 0.047 | 0.083 | 0.193 | 0.245 | 0.569 |
| FAISS Flat + IDSelector | 1.739 | 2.142 | 3.996 | 8.950 | 24.768 |
| Qdrant server exact | 0.526 | 0.584 | 0.774 | 1.523 | 4.520 |
| Qdrant Edge exact | 0.077 | 0.111 | 0.239 | 0.638 | 2.369 |
| Qdrant server HNSW+INT8, 3x | 0.540 | 0.546 | 0.661 | 1.505 | 1.624 |
| Qdrant Edge HNSW+INT8, 3x | 0.082 | 0.099 | 0.158 | 0.709 | 0.832 |

</details>

- The two ultrafine rows differ in layout. In insertion order a tenant's rows are scattered, and Qdrant Edge exact is 1.4x to 12x
  faster at every size. `cluster_by("tenant")` stores them next to each other and is 2x to 11x faster than insertion order.
- With `cluster_by`, ultrafine is 2.6x to 4.2x faster than the next exact engine at 16,384 and 65,536 rows. Below that, Qdrant Edge
  exact is faster on Intel, and on AMD up to 1,024 rows. Qdrant Edge HNSW with `is_tenant` is faster on Intel and AMD at every size
  but 16,384, and on arm at 4,096.
- `cluster_by` orders rows by one field. A filter on an unrelated field (`cat < 10`) took the same time in both layouts. A range over
  insertion order, such as a time range, loses its contiguous rows; that was not measured.
- On arm in insertion order, 4,096 rows take longer than 16,384: below 8,192 rows a scan runs on one thread.

## Batches, arXiv 1M x 768, Q=256, all cores

ms per query.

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

- With a 1% filter ultrafine is within 5% of Qdrant Edge HNSW on Intel and AMD and 2.2x faster on arm.
- FAISS HNSW filters after the graph search and finds the exact top-10 set for 2.7% of the filtered queries. Its filtered
  latency is not comparable.

## Concurrent callers, arXiv 1M x 768, no filter, Q=1

One caller per core. Qdrant Edge is not run. An application that searches from many Python threads should pass `threads=1`, so
that row is ultrafine's result. The default is for one caller.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine, `threads=1` | 80.151 | 81.238 | 50 |
| ultrafine, default | 58.960 | 334.425 | 51 |
| FAISS Flat, `threads=1` | 212.635 | 213.957 | 19 |
| FAISS Flat, default | 410.005 | 452.773 | 10 |
| Qdrant server exact | 251.995 | 318.004 | 16 |
| FAISS HNSW, ef 128 | 0.769 | 1.121 | 5,078 |
| Qdrant server HNSW+INT8, 3x | 3.430 | 6.801 | 1,110 |
| zvec HNSW+INT8, 3x | 0.367 | 0.508 | 10,545 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine, `threads=1` | 34.263 | 51.994 | 113 |
| ultrafine, default | 51.889 | 275.994 | 58 |
| FAISS Flat, `threads=1` | 172.642 | 227.944 | 22 |
| FAISS Flat, default | 282.083 | 313.763 | 14 |
| Qdrant server exact | 225.994 | 301.829 | 18 |
| FAISS HNSW, ef 128 | 0.815 | 1.267 | 4,818 |
| Qdrant server HNSW+INT8, 3x | 2.330 | 5.425 | 1,310 |
| zvec HNSW+INT8, 3x | 0.301 | 0.445 | 12,814 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine, 8 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine, `threads=1` | 36.647 | 40.095 | 215 |
| ultrafine, default | 16.234 | 402.975 | 193 |
| FAISS Flat, `threads=1` | 145.844 | 151.422 | 54 |
| FAISS Flat, default | 273.940 | 336.028 | 29 |
| Qdrant server exact | 147.992 | 202.977 | 54 |
| FAISS HNSW, ef 128 | 0.855 | 1.368 | 9,045 |
| Qdrant server HNSW+INT8, 3x | 4.627 | 9.423 | 1,656 |
| zvec HNSW+INT8, 3x | 0.510 | 0.978 | 14,964 |

</details>

With `threads=1` ultrafine's p99 is 1.0x to 1.5x its p50, and it has 2.6x to 5.1x the QPS of FAISS Flat with `threads=1`. With the
default, every query fans out over the one Rayon pool that all callers share: p99 is 5x to 25x p50, and QPS is level on Intel,
10% lower on arm and 49% lower on AMD. When the queries arrive together, `search_batch` is faster than both.

On Intel `threads=1` raises p50 and leaves throughput level (51 and 50 QPS). With the default the calls are uneven: the median is
59 ms, the mean 76 ms and the p99 334 ms. With `threads=1` every call takes about one single-core scan: 74 ms alone, 80 ms with
4 callers.

ultrafine with a 1% filter, same callers, Intel / AMD / arm:

| `threads` | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| `1` | 3.344 / 4.668 / 3.406 | 3.847 / 5.314 / 4.139 | 1,164 / 858 / 2,318 |
| default | 3.180 / 3.763 / 3.602 | 6.042 / 7.629 / 9.206 | 1,241 / 1,029 / 1,985 |

Here `threads=1` lowers p99 by 30% to 55%, but it costs QPS on Intel (6%) and AMD (17%) and gains 17% on arm.

The LangChain, LlamaIndex and Mem0 adapters have no `threads` option. LlamaIndex takes a store opened with `threads=1` as
`verified_store`. This matters there because `aquery` runs each search on its own thread.

## Sparse and hybrid search

Cells read Intel / AMD / arm, all cores unless named. ExSet is relative to the exact float ranking.

| Corpus | Engine | p50 ms | p99 ms | ExSet | nDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SciFact | ultrafine `search_sparse`, 1 core | 0.051 / 0.036 / 0.060 | 0.088 / 0.060 / 0.102 | 1.000 / 1.000 / 1.000 | 0.702 / 0.702 / 0.702 |
| SciFact | Qdrant Edge sparse | 0.078 / 0.060 / 0.107 | 0.133 / 0.111 / 0.179 | 1.000 / 1.000 / 1.000 | 0.702 / 0.702 / 0.702 |
| SciFact | ultrafine dense + sparse, RRF | 0.287 / 0.216 / 0.333 | 0.351 / 0.260 / 0.400 | 0.997 / 0.997 / 0.997 | 0.722 / 0.722 / 0.722 |
| SciFact | Qdrant Edge RRF, dense exact | 0.393 / 0.231 / 0.444 | 0.439 / 0.265 / 0.532 | 0.987 / 0.990 / 0.983 | 0.722 / 0.720 / 0.723 |
| SciFact | Qdrant Edge RRF, dense HNSW+INT8 | 0.230 / 0.163 / 0.362 | 0.281 / 0.237 / 0.439 | 0.987 / 0.983 / 0.987 | 0.720 / 0.721 / 0.720 |
| FiQA | ultrafine `search_sparse`, 1 core | 0.315 / 0.213 / 0.362 | 0.507 / 0.349 / 0.587 | 0.992 / 0.992 / 0.992 | 0.348 / 0.348 / 0.348 |
| FiQA | Qdrant Edge sparse | 0.434 / 0.381 / 0.605 | 0.675 / 0.596 / 0.988 | 1.000 / 1.000 / 1.000 | 0.348 / 0.348 / 0.348 |
| FiQA | ultrafine dense + sparse, RRF | 0.849 / 0.698 / 0.897 | 1.078 / 0.938 / 1.178 | 0.989 / 0.989 / 0.989 | 0.406 / 0.406 / 0.406 |
| FiQA | Qdrant Edge RRF, dense exact | 3.518 / 2.764 / 4.712 | 4.216 / 3.036 / 5.220 | 0.978 / 0.969 / 0.985 | 0.407 / 0.406 / 0.406 |
| FiQA | Qdrant Edge RRF, dense HNSW+INT8 | 0.680 / 0.599 / 0.955 | 0.966 / 0.836 / 1.334 | 0.843 / 0.866 / 0.850 | 0.404 / 0.402 / 0.404 |

For one corpus, mode and machine, nDCG@10 differs by at most 0.004 between engines.

## Writes

One writer offers 1,000 writes/s to a store while a reader searches it. Cells read Intel / AMD / arm, in ms.

| fsync policy | service p50 | service p99 | service max | slowest write, with queue |
| :--- | ---: | ---: | ---: | ---: |
| `batched` | 0.02 / 0.01 / 0.02 | 1.41 / 1.37 / 1.44 | 2.58 / 1.87 / 2.00 | 2.64 / 1.93 / 2.05 |
| `group_commit` | 0.90 / 1.07 / 0.98 | 1.44 / 1.66 / 1.82 | 2.66 / 2.57 / 3.11 | 4.50 / 89.63 / 42.65 |
| `every_op` | 1.03 / 1.03 / 0.99 | 2.28 / 2.06 / 1.62 | 3.17 / 3.09 / 2.87 | 82.64 / 87.86 / 29.02 |

One synced write takes about 1 ms, so the offered load is the limit of `every_op` and `group_commit` with a single writer. Writes
queue, for up to 90 ms. The service time is the cost of one write.

## Memory

- The `Index MB` column is computed from the layout or reported by the library, not measured. For zvec it is the size on disk.
- ultrafine's INT16 rows are not counted: they are memory-mapped from disk and need not be resident. The timings are with a warm
  page cache; a cold one was not measured.
- FAISS SQ8 rescores on FP32 vectors that this harness holds in RAM: 3,072 MB at 1M x 768, not counted in its 768 MB.
- Measured after 1,000 queries on 100k x 1536: ultrafine `VerifiedIndex` 520 MB resident, of which 175 MB is anonymous and the rest
  is file pages that the kernel can drop. FAISS Flat in RAM: 666 MB, 622 MB anonymous.
- `zvec_ram`, which `results.md` leaves out, loads its data at the first query: 1.5 to 3.1 s on the 100k corpora and 14 to 15 s
  on SIFT 1M.

## Before the next run

1. Run the 0.3.2 and 0.4.0 wheels in turns on one Intel VM. Only this separates a regression from the host.
2. Add an all-core canary, such as Qdrant Edge exact on arXiv 1M.
3. Offer fewer writes than the disk can sync, or report the service time.
4. Run each machine three times, on separate VMs, and report the spread.
5. Find out why Qdrant Edge exact uses half the cores on arm.
