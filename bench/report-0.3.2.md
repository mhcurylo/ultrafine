# ultrafine 0.3.2 benchmark, fleet run v032r3

Internal draft. Do not quote these figures: the harness had the defects listed below, and nothing has been rerun.

Published 0.3.2 wheel and crates, bench code `a9f5609`, 2026-12-21 to 2026-12-22, one Google Cloud VM at a time.
All 94 steps finished without a failure and all 188 core-budget log lines read `ok`.

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 (SMT off) | `runs/2026-12-22T0934Z-x86-c4-a9f5609763` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 (SMT off) | `runs/2026-12-22T0309Z-x86-c4d-a9f5609763` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-21T1544Z-arm64-c4a-a9f5609763` |

Full tables: [`bench_summary.md`](bench_summary.md), with engine and machine names in [`bench_key.md`](bench_key.md).

## What can be used

Counts cover the widest pass on each machine, except the Rig cells, which cover every pass. The list comes from the
commits after `a9f5609` and from checking the raw rows; it may not be complete.

| Results | Verdict | What is wrong | State |
| :--- | :--- | :--- | :--- |
| Qdrant Edge latency with several callers | Don't use | Time spent waiting for the Python GIL was not recorded. 226 of 288 rows understate the mean wait by more than 10%, the worst by 36 times. Queries per second are not affected. | Fixed, `58dab75` |
| Peak cores with several callers | Don't use | 384 of 1,188 rows exceed their core budget, up to 4,301 cores on an 8-core machine. The report does not show this column. | Open |
| Active cores for pgvector | Don't use | Postgres starts worker processes per query, and their CPU time was missed. An exact scan spread over several cores shows as about 0.9 cores. | Fixed, `58dab75` |
| Opening a store: `zvec_ram` | Don't use | It was memory-mapped, the same as `zvec_mmap`. The two rows measure one setup. | Fixed, `e07fee8` |
| Opening a store: all other rows | With care | The files were assumed to be in the page cache. Nobody checked. | Fixed, `e07fee8` |
| Mem0 churn: operations per second | Don't use | Operations that ran past the 3-second window were counted, along with their time. The ultrafine `none` and `group_commit` runs lasted up to 5.8 seconds. | Fixed, `e07fee8` |
| Rig async benchmark | With care | 202 of 252 cells ran for less than 2 seconds, too short for a steady p99. Runtime lag has only a maximum. | Fixed, `1954549` |
| Qdrant HNSW without a filter | With care | Some sections build the graph with payload indexes and some without, which changes both speed and recall. Compare only inside one section. | Footnoted in the report |
| SIFT 1M exactness | With care | L2 results were compared with a floating-point reference only, not with INT16. | Fixed, `4a024ac` |
| `VerifiedStore` index size | With care | 4 bytes per row were left out: SIFT's 156 MB should be 160. `VerifiedIndex` sizes are correct. | Fixed, `e07fee8` |
| Single-query and batch latency | For direction | No known defect. Each machine ran once, and scores rest on 100 to 500 queries per dataset, so small gaps mean little. | Rerun needed |

Recorded and actual mean wait per query, Qdrant Edge HNSW+INT8, arXiv 100k, 1% filter, callers = cores.
Actual is callers / QPS.

| Machine | Recorded ms | Actual ms |
| :--- | ---: | ---: |
| Intel Xeon Platinum 8581C | 0.097 | 0.570 |
| AMD EPYC 9B45 | 0.039 | 0.257 |
| arm Google Axion (Neoverse V2) | 0.106 | 1.441 |

## One query at a time, arXiv 1M x 768

p50 ms over 200 queries. A dash: the engine runs one query on one core. ExSet is the share of queries whose top-10 set
equals FP32 brute force. RAM is the engine's index size.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 1 core | 4 cores | ExSet | RAM MB |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 69.523 | 17.887 | 0.990 | 880.0 |
| FAISS Flat, FP32 | 204.882 | 112.769 | 1.000 | 3072.0 |
| FAISS SQ8, 3x rescore | 64.365 | — | 1.000 | 768.0 |
| zvec Flat, FP32 | 183.605 | — | 0.995 | 3125.1 |
| USearch HNSW f32, ef 128 | 1.902 | — | 0.935 | 4823.1 |
| zvec HNSW+INT8, 3x refine | 0.412 | — | 0.925 | 4188.6 |
| Qdrant Edge HNSW+INT8, 3x | 0.443 | 0.493 | 0.940 | 3840.0 |
| Qdrant server HNSW+INT8, 3x | 2.380 | 1.321 | 0.955 | 3840.0 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 1 core | 4 cores | ExSet | RAM MB |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 24.120 | 17.287 | 0.990 | 880.0 |
| FAISS Flat, FP32 | 68.404 | 69.820 | 1.000 | 3072.0 |
| FAISS SQ8, 3x rescore | 27.699 | — | 1.000 | 768.0 |
| zvec Flat, FP32 | 76.510 | — | 0.995 | 3125.1 |
| USearch HNSW f32, ef 128 | 1.582 | — | 0.935 | 4823.1 |
| zvec HNSW+INT8, 3x refine | 0.196 | — | 0.930 | 4188.6 |
| Qdrant Edge HNSW+INT8, 3x | 0.248 | 0.346 | 0.925 | 3840.0 |
| Qdrant server HNSW+INT8, 3x | 1.405 | 0.779 | 0.950 | 3840.0 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 1 core | 8 cores | ExSet | RAM MB |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 34.961 | 5.598 | 0.995 | 880.0 |
| FAISS Flat, FP32 | 136.354 | 35.773 | 1.000 | 3072.0 |
| FAISS SQ8, 3x rescore | 157.373 | — | 1.000 | 768.0 |
| zvec Flat, FP32 | 137.527 | — | 1.000 | 3125.1 |
| USearch HNSW f32, ef 128 | 2.191 | — | 0.925 | 4823.1 |
| zvec HNSW+INT8, 3x refine | 0.482 | — | 0.915 | 4188.6 |
| Qdrant Edge HNSW+INT8, 3x | 0.467 | 0.558 | 0.945 | 3840.0 |
| Qdrant server HNSW+INT8, 3x | 2.204 | 1.097 | 0.955 | 3840.0 |

</details>

- ultrafine is faster than the FP32 exact scans on all three machines. The HNSW rows are at least 15x faster than
  ultrafine at 1 core, with ExSet 0.915 to 0.955.
- FAISS SQ8 with 3x rescoring is faster than ultrafine on Intel (64.4 against 69.5 ms) and close on AMD (27.7 against
  24.1 ms), with ExSet 1.000 on these 200 queries and no guarantee. On arm it takes 4.5x as long.
- From 1 to 4 cores ultrafine gains 1.4x on AMD, 3.9x on Intel and 3.5x on arm. FAISS Flat gains nothing on AMD. Memory
  bandwidth would explain it; that is untested.

## Batches, arXiv 1M x 768, Q=256, all cores

ms per query. The 1% filter allows every 100th row. Qdrant HNSW graphs here have payload-index links; do not compare
their unfiltered rows with the previous section.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 2.456 | 0.989 | 0.080 | 0.987 |
| FAISS Flat, FP32 | 8.928 | 0.999 | 0.997 | 1.000 |
| Qdrant server exact | 14.960 | 1.000 | 0.433 | 1.000 |
| Qdrant Edge exact | 13.328 | 1.000 | 0.150 | 1.000 |
| FAISS HNSW, ef 128 | 0.214 | 0.926 | 0.212 | 0.046 |
| Qdrant server HNSW+INT8, 3x | 1.047 | 0.991 | 0.390 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 1.046 | 0.991 | 0.076 | 1.000 |
| zvec HNSW+INT8, 3x | 0.132 | 0.944 | 0.467 | 1.000 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 1.481 | 0.989 | 0.069 | 0.987 |
| FAISS Flat, FP32 | 7.321 | 1.000 | 0.939 | 1.000 |
| Qdrant server exact | 13.358 | 1.000 | 0.429 | 1.000 |
| Qdrant Edge exact | 10.378 | 1.000 | 0.132 | 1.000 |
| FAISS HNSW, ef 128 | 0.209 | 0.926 | 0.215 | 0.046 |
| Qdrant server HNSW+INT8, 3x | 1.024 | 0.993 | 0.473 | 1.000 |
| Qdrant Edge HNSW+INT8, 3x | 0.795 | 0.992 | 0.071 | 1.000 |
| zvec HNSW+INT8, 3x | 0.097 | 0.945 | 0.259 | 1.000 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | No filter | ExSet | 1% filter | ExSet |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 1.393 | 0.993 | 0.067 | 0.995 |
| FAISS Flat, FP32 | 2.623 | 1.000 | 0.391 | 1.000 |
| Qdrant server exact | 12.201 | 1.000 | 0.508 | 1.000 |
| Qdrant Edge exact | 20.273 | 1.000 | 0.242 | 1.000 |
| FAISS HNSW, ef 128 | 0.112 | 0.927 | 0.115 | 0.046 |
| Qdrant server HNSW+INT8, 3x | 0.703 | 0.991 | 0.470 | 0.999 |
| Qdrant Edge HNSW+INT8, 3x | 0.995 | 0.990 | 0.166 | 1.000 |
| zvec HNSW+INT8, 3x | 0.098 | 0.943 | 0.253 | 1.000 |

</details>

## Filter selectivity, arXiv 100k x 768, 1 core

p50 ms by share of rows allowed. Allowed rows are runs of consecutive rows.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.054 | 0.176 | 0.590 | 3.485 |
| FAISS Flat + IDSelector | 0.011 | 0.110 | 1.065 | 18.027 |
| Qdrant server exact | 0.648 | 0.828 | 2.190 | 19.265 |
| Qdrant Edge exact | 0.033 | 0.186 | 1.510 | 19.030 |
| pgvector exact | 0.167 | 0.752 | 5.552 | 56.773 |
| Qdrant server HNSW+INT8, 3x | 0.648 | 0.737 | 1.221 | 1.216 |
| Qdrant Edge HNSW+INT8, 3x | 0.037 | 0.093 | 0.524 | 0.592 |
| pgvector HNSW, ef 128 | 0.169 | 0.708 | 3.097 | 2.725 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.053 | 0.102 | 0.265 | 2.488 |
| FAISS Flat + IDSelector | 0.009 | 0.057 | 0.622 | 9.039 |
| Qdrant server exact | 0.458 | 0.543 | 1.749 | 8.040 |
| Qdrant Edge exact | 0.027 | 0.098 | 1.085 | 7.278 |
| pgvector exact | 0.125 | 0.463 | 5.670 | 49.035 |
| Qdrant server HNSW+INT8, 3x | 0.462 | 0.526 | 0.817 | 0.853 |
| Qdrant Edge HNSW+INT8, 3x | 0.029 | 0.073 | 0.345 | 0.437 |
| pgvector HNSW, ef 128 | 0.129 | 0.431 | 2.484 | 2.152 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine | 0.1% | 1% | 10% | 100% |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine | 0.069 | 0.162 | 0.521 | 4.184 |
| FAISS Flat + IDSelector | 0.019 | 0.123 | 1.416 | 14.767 |
| Qdrant server exact | 0.772 | 0.969 | 4.258 | 15.325 |
| Qdrant Edge exact | 0.047 | 0.196 | 2.565 | 13.559 |
| pgvector exact | 0.261 | 0.860 | 8.265 | 55.827 |
| Qdrant server HNSW+INT8, 3x | 0.777 | 0.933 | 2.249 | 2.540 |
| Qdrant Edge HNSW+INT8, 3x | 0.049 | 0.142 | 0.682 | 0.766 |
| pgvector HNSW, ef 128 | 0.256 | 0.786 | 4.365 | 3.880 |

</details>

## Concurrent callers, arXiv 1M x 768, unfiltered, Q=1

One caller per core. In these rows the recorded mean latency agrees with callers / QPS to within 7%. Qdrant Edge holds
the GIL during a call, so its rows describe the Python binding.

<details open>
<summary>Intel Xeon Platinum 8581C, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 53.241 | 318.345 | 56 |
| FAISS Flat, FP32 | 441.986 | 492.145 | 9 |
| Qdrant server exact | 195.879 | 266.876 | 20 |
| Qdrant Edge exact | 161.234 | 699.943 | 19 |
| FAISS HNSW, ef 128 | 0.845 | 1.253 | 4,541 |
| Qdrant server HNSW+INT8, 3x | 4.172 | 8.122 | 905 |
| Qdrant Edge HNSW+INT8, 3x | 1.153 | 35.960 | 852 |
| zvec HNSW+INT8, 3x | 0.429 | 0.625 | 8,922 |

</details>

<details>
<summary>AMD EPYC 9B45, 4 cores</summary>

| Engine, 4 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 51.692 | 302.283 | 59 |
| FAISS Flat, FP32 | 289.999 | 358.854 | 14 |
| Qdrant server exact | 228.869 | 285.579 | 18 |
| Qdrant Edge exact | 175.531 | 633.414 | 17 |
| FAISS HNSW, ef 128 | 0.832 | 1.285 | 4,693 |
| Qdrant server HNSW+INT8, 3x | 3.348 | 6.706 | 1,118 |
| Qdrant Edge HNSW+INT8, 3x | 0.861 | 32.274 | 1,158 |
| zvec HNSW+INT8, 3x | 0.300 | 0.462 | 12,756 |

</details>

<details>
<summary>arm Google Axion (Neoverse V2), 8 cores</summary>

| Engine, 8 callers | p50 ms | p99 ms | QPS |
| :--- | ---: | ---: | ---: |
| ultrafine | 17.348 | 475.286 | 185 |
| FAISS Flat, FP32 | 275.002 | 338.986 | 29 |
| Qdrant server exact | 150.883 | 157.865 | 53 |
| Qdrant Edge exact | 249.415 | 1049.102 | 28 |
| FAISS HNSW, ef 128 | 0.902 | 2.177 | 8,031 |
| Qdrant server HNSW+INT8, 3x | 5.241 | 11.025 | 1,428 |
| Qdrant Edge HNSW+INT8, 3x | 1.197 | 82.165 | 829 |
| zvec HNSW+INT8, 3x | 0.552 | 1.066 | 13,567 |

</details>

ultrafine's p99 is 5.8x to 27x its p50: the callers' scans share one Rayon pool, and a worker waiting for its own scan
can start another caller's. With as many callers as cores, pass `threads=1` or use `search_batch`.

## ultrafine itself

- All 283 ultrafine rows graded against INT16 brute force have ExSet 1.000. SIFT (L2) was not graded against INT16.
- Mem0 churn: the slowest ultrafine operation took 3.0 to 3.4 s on every machine. A quadratic merge of small Delta parts
  held the writer mutex. Fixed in `e07fee8`; 0.3.2 has it.

## Before the rerun

1. Fix `observed_cores_peak` on `nt_concurrent` rows.
2. Pass `run.py gate` on the new commit. It checks recorded latency against callers / QPS.
3. Pin the commit with `BUNDLE_REF`, and do not edit the fleet scripts while they run.
4. Rerun all three machines. The engine has changed since 0.3.2; do not mix old and new rows.
