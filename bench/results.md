# Benchmark results

All numbers come from three Google Cloud VMs in europe-west4-a, one VM at a time, run by
[`cloud/run_stage4.sh`](cloud/run_stage4.sh). Protocol: [`benchmark.md`](benchmark.md).

| Machine | CPU | Cores | Run directory |
| :--- | :--- | :--- | :--- |
| Intel `c4-standard-8` | Xeon Platinum 8581C | 4 physical (SMT off) | `runs/2026-12-15T0840Z-x86-c4-3bf5de5b6d` |
| AMD `c4d-standard-8` | EPYC 9B45 | 4 physical (SMT off) | `runs/2026-12-15T1743Z-x86-c4d-b2585af4da` |
| arm `c4a-standard-8` | Axion (Neoverse V2) | 8 | `runs/2026-12-15T0049Z-arm64-c4a-bafc2938f5`, `batch_competitors` from `runs/2026-12-15T1649Z-arm64-c4a-b2585af4da` |

- Cells read **Intel / AMD / arm**. `1T` is one engine thread; "wide" is 4T / 4T / 8T.
- `ExSet` is the share of queries whose top-10 set equals FP32 brute force (FAISS/NumPy); a range spans the three machines.
  ultrafine is exact relative to INT16 brute force; against an f64 reference on arXiv 1M it scores 0.993, and every miss is a near-tie (f64 gap 5e-7 to 4e-5).
- RAM is the engine's own index size. Build times include ingest.

## 1. Single query, 1M rows (`standalone_pareto`, p50 over 200 queries, 1T)

arXiv 1M × 768, cosine:

| Engine | p50 ms 1T | ExSet | RAM MB | build s 1T |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine VerifiedIndex (ord, mmap) | 81.3 / 25.5 / 35.6 | 0.990–0.995 | 880 | 13.2 / 11.1 / 4.80 |
| FAISS IndexFlatIP (FP32) | 206 / 79.2 / 136 | 0.995–1.000 | 3072 | 1.44 / 0.605 / 0.756 |
| FAISS SQ8 + 3x rescore (top-30) | 119 / 25.9 / 156 | 0.995 | 768 | 2.10 / 1.24 / 0.952 |
| USearch HNSW-f32 (M=32, efS=128) | 2.28 / 1.71 / 2.19 | 0.930–0.940 | 4823 | 2033 / 397 / 535 |
| USearch HNSW-i8 (M=32, efS=128) | 1.11 / 0.942 / 1.25 | 0.195 | 1602 | 957 / 174 / 245 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 0.428 / 0.288 / — | 0.920–0.925 | 3840 | 410 / 121 / — |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | 73.6 / 27.3 / 25.6 | 0.950–0.965 | 768 | 247 / 100 / 147 |

DBpedia 500k × 1536, cosine:

| Engine | p50 ms 1T | ExSet | RAM MB | build s 1T |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine VerifiedIndex (ord, mmap) | 79.5 / 25.0 / 34.9 | 0.995 | 872 | 13.0 / 11.1 / 4.82 |
| FAISS IndexFlatIP (FP32) | 204 / 76.9 / 141 | 1.000 | 3072 | 1.42 / 0.596 / 0.748 |
| FAISS SQ8 + 3x rescore (top-30) | 115 / 28.3 / 157 | 1.000 | 768 | 2.03 / 1.23 / 0.955 |
| USearch HNSW-f32 (M=32, efS=128) | 3.47 / 2.49 / 3.48 | 0.900–0.915 | 4551 | 1872 / 332 / 475 |
| USearch HNSW-i8 (M=32, efS=128) | 1.66 / 1.06 / 1.47 | 0.420–0.435 | 1329 | 729 / 118 / 155 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 0.675 / 0.481 / — | 0.895–0.905 | 3840 | 325 / 105 / — |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | 76.9 / 21.5 / 26.6 | 0.940–0.980 | 768 | 212 / 90.8 / 189 |

SIFT 1M × 128, L2 (official ground truth):

| Engine | p50 ms 1T | ExSet | RAM MB | build s 1T |
| :--- | ---: | ---: | ---: | ---: |
| ultrafine VerifiedStore (l2, mmap) | 15.1 / 5.38 / 7.97 | 0.992 | 156 | 4.22 / 3.22 / 3.53 |
| FAISS IndexFlatL2 (FP32) | 40.0 / 13.1 / 22.8 | 0.994 | 512 | 0.240 / 0.100 / 0.132 |
| FAISS SQ8 + 3x rescore (top-30) | 17.5 / 5.23 / 20.9 | 0.994–0.996 | 128 | 0.335 / 0.199 / 0.161 |
| USearch HNSW-f32 (M=32, efS=128) | 0.607 / 0.495 / 1.32 | 0.930–0.938 | 1065 | 381 / 89.3 / 198 |
| USearch HNSW-i8 (M=32, efS=128) | 0.319 / 0.266 / 0.468 | 0.302–0.304 | 797 | 178 / 43.3 / 63.2 |
| Qdrant Edge HNSW+INT8 (rescore=3x) | 0.209 / 0.161 / — | 0.928–0.932 | 640 | 181 / 45.2 / — |
| Qdrant 1.20 HNSW+INT8 (rescore=3x) | 11.5 / 6.04 / 1.81 | 0.914–0.962 | 128 | 172 / 65.8 / 99.8 |
| pgvector HNSW (m=32, efS=128) | 3.41 / 2.52 / 4.25 | 0.970 | 1622 | 1014 / 795 / 313 |

ultrafine p50 at wide threads: arXiv 1M 21.2 / 17.5 / 6.27 ms, DBpedia 500k 24.6 / 17.5 / 5.42 ms, SIFT 1M 2.98 / 3.25 / 1.34 ms.

(*) arm: the 1T pass of this step hit its 3 h timeout, so arm cells are the single-thread rows of its 4T pass; Qdrant Edge has none.
(*) Qdrant 1.20 server HNSW rows at 500k–1M (21–77 ms) disagree with the same collection settings in §2 (2–8 ms at Q=1); not trusted.

## 2. Batches and filters, arXiv 1M (`batch_competitors`, ms per query, 1024 queries)

1% = every 100th row (strided); 1% clustered = the first 10,000 rows. 1T:

| Filter | Engine | Q=1 ms/q | Q=256 ms/q | ExSet |
| :--- | :--- | ---: | ---: | ---: |
| none | ultrafine VerifiedStore | 80.5 / 26.0 / 36.5 | 15.8 / 9.59 / 12.6 | 0.993 |
| none | FAISS Flat (exact FP32) | 207 / 63.4 / 141 | 36.8 / 29.1 / 20.7 | 1.000 |
| none | FAISS HNSW efS128 | 0.867 / 0.465 / 0.884 | 0.842 / 0.464 / 0.794 | 0.927 |
| none | USearch HNSW f32 efS128 | 2.06 / 1.56 / 2.26 | 2.05 / 1.64 / 2.29 | 0.934–0.944 |
| none | Qdrant exact (FP32, gRPC) | 258 / 99.9 / 145 | 54.8 / 38.9 / 82.8 | 0.999 |
| none | Qdrant HNSW+INT8 3x (gRPC) | 8.16 / 2.15 / 4.95 | 5.32 / 1.73 / 3.43 | 0.987–0.996 |
| 1% | ultrafine VerifiedStore | 3.43 / 3.23 / 3.39 | 0.813 / 0.758 / 1.20 | 0.995 |
| 1% | FAISS Flat (exact FP32) | 3.66 / 2.90 / 3.82 | 3.67 / 3.42 / 3.82 | 1.000 |
| 1% | FAISS HNSW efS128 | 0.861 / 0.483 / 0.898 | 0.843 / 0.474 / 0.805 | 0.047 |
| 1% | Qdrant exact (FP32, gRPC) | 4.04 / 3.59 / 7.02 | 0.942 / 0.723 / 1.29 | 1.000 |
| 1% | Qdrant HNSW+INT8 3x (gRPC) | 1.76 / 1.42 / 2.35 | 0.679 / 0.654 / 0.967 | 0.999 |
| 1% clustered | ultrafine VerifiedStore | — / 0.189 / 0.341 | — / 0.146 / 0.214 | 0.996 |
| 1% clustered | FAISS Flat (exact FP32) | — / 1.85 / 2.78 | — / 1.94 / 2.73 | 1.000 |
| 1% clustered | FAISS HNSW efS128 | — / 0.473 / 0.880 | — / 0.466 / 0.821 | 0.040 |
| 1% clustered | Qdrant exact (FP32, gRPC) | — / 1.36 / 2.52 | — / 0.647 / 1.22 | 1.000 |
| 1% clustered | Qdrant HNSW+INT8 3x (gRPC) | — / 0.796 / 2.27 | — / 0.456 / 0.854 | 0.999 |

Wide threads, Q=256:

| Filter | Engine | Q=256 ms/q | ExSet |
| :--- | :--- | ---: | ---: |
| none | ultrafine VerifiedStore | 4.13 / 2.46 / 1.68 | 0.992 |
| none | FAISS Flat (exact FP32) | 9.41 / 7.31 / 2.62 | 1.000 |
| none | FAISS HNSW efS128 | 0.215 / 0.209 / 0.108 | 0.927 |
| none | USearch HNSW f32 efS128 | 0.493 / 0.400 / 0.271 | 0.934–0.939 |
| none | Qdrant exact (FP32, gRPC) | 16.7 / 10.7 / 13.1 | 0.999 |
| none | Qdrant HNSW+INT8 3x (gRPC) | 0.798 / 0.889 / 0.770 | 0.984–0.994 |
| 1% | ultrafine VerifiedStore | 0.266 / 0.266 / 0.281 | 0.995 |
| 1% | FAISS Flat (exact FP32) | 0.935 / 0.928 / 0.373 | 1.000 |
| 1% | FAISS HNSW efS128 | 0.200 / 0.214 / 0.104 | 0.047 |
| 1% | Qdrant exact (FP32, gRPC) | 0.490 / 0.454 / 0.538 | 1.000 |
| 1% | Qdrant HNSW+INT8 3x (gRPC) | 0.417 / 0.376 / 0.445 | 0.999 |
| 1% clustered | ultrafine VerifiedStore | — / 0.069 / 0.070 | 0.996 |
| 1% clustered | FAISS Flat (exact FP32) | — / 0.520 / 0.338 | 1.000 |
| 1% clustered | FAISS HNSW efS128 | — / 0.216 / 0.112 | 0.040 |
| 1% clustered | Qdrant exact (FP32, gRPC) | — / 0.435 / 0.550 | 1.000 |
| 1% clustered | Qdrant HNSW+INT8 3x (gRPC) | — / 0.327 / 0.413 | 0.999 |

(*) Intel ran before the clustered filter existed.

## 3. Filter selectivity, arXiv 100k × 768 (`standalone_systems`, p50 ms, 1T)

Share of rows allowed by the filter:

| Engine | 0.1% | 1% | 10% | 100% | ExSet (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ultrafine VerifiedStore (1T) | 0.066 / 0.051 / 0.073 | 0.157 / 0.089 / 0.137 | 0.550 / 0.269 / 0.462 | 3.24 / 2.60 / 3.64 | 0.98 |
| FAISS IndexFlatIP + IDSelector (1T) | 0.010 / 0.008 / 0.016 | 0.091 / 0.054 / 0.115 | 0.889 / 0.595 / 1.18 | 20.6 / 7.57 / 13.8 | 1.00 |
| FAISS HNSW + IDSelector (efS=64) | 0.430 / 0.262 / 0.416 | 0.795 / 0.614 / 0.952 | 4.14 / 3.67 / 5.27 | 20.4 / 18.2 / 28.4 | 0.00 |
| FAISS HNSW + IDSelector (efS=128) | 0.727 / 0.461 / 0.727 | 1.40 / 1.07 / 1.54 | 7.19 / 6.31 / 8.96 | 34.3 / 30.8 / 47.0 | 0.00 |
| Qdrant 1.20 HNSW+INT8 (3x) | 0.841 / 0.597 / 0.939 | 0.936 / 0.645 / 1.05 | 1.88 / 1.51 / 2.45 | 3.34 / 2.76 / 3.77 | 0.99 |
| Qdrant 1.20 exact=True (FP32) | 0.840 / 0.579 / 0.878 | 0.989 / 0.659 / 1.08 | 2.33 / 2.00 / 3.71 | 27.6 / 8.33 / 15.0 | 1.00 |
| Qdrant Edge HNSW+INT8 (3x) | 0.057 / 0.040 / 0.064 | 0.122 / 0.089 / 0.159 | 0.533 / 0.368 / 0.665 | 0.581 / 0.450 / 0.754 | 0.98 |
| Qdrant Edge exact (FP32) | 0.047 / 0.037 / 0.061 | 0.208 / 0.119 / 0.214 | 1.42 / 1.14 / 2.24 | 25.5 / 7.42 / 13.3 | 1.00 |
| pgvector exact (FP32) | 0.085 / 0.064 / 0.145 | 0.585 / 0.364 / 0.684 | 5.43 / 6.02 / 7.72 | 79.3 / 49.1 / 56.8 | 1.00 |
| pgvector HNSW (efS=128, iterative) | 0.090 / 0.064 / 0.152 | 0.577 / 0.364 / 0.696 | 3.23 / 2.32 / 4.34 | 2.94 / 2.06 / 3.83 | 0.94 |
| LanceDB Flat (SQL prefilter) | 306 / 127 / 167 | 308 / 126 / 169 | 330 / 132 / 182 | 346 / 133 / 179 | 1.00 |
| LanceDB IVF_HNSW_SQ (prefilter) | 4.04 / 2.96 / 5.07 | 4.16 / 3.12 / 5.32 | 16.4 / 14.0 / 14.0 | 5.81 / 5.53 / 9.49 | 0.56 |
| Chroma 1.5 HNSW (where) | 232 / 179 / 233 | 230 / 194 / 234 | 232 / 205 / 238 | 1.85 / 1.06 / 2.73 | 0.96 |
| sqlite-vec (vec0 metadata, exact) | 119 / 71.4 / 116 | 124 / 75.4 / 119 | 129 / 78.6 / 124 | 114 / 67.5 / 103 | 1.00 |

## 4. Exact work per query (`standalone_systems`, k=10)

The INT8 intervals certify the "sure winners"; the boundary rows are read as exact INT16.
Machine-independent; from the AMD run.

| Corpus | sure winners | boundary | exact reads mean / p95 / max | pruned |
| :--- | ---: | ---: | ---: | ---: |
| scifact_384d (5,183) | 3.3 | 31.8 | 35.1 / 60 / 69 | 99.32% |
| nfcorpus_384d (3,633) | 3.3 | 30.6 | 33.9 / 60 / 66 | 99.07% |
| arxiv_100k_768d (100,000) | 2.6 | 35.5 | 38.1 / 62 / 70 | 99.96% |
| dbpedia_100k_1536d (100,000) | 5.7 | 12.3 | 18.0 / 25 / 35 | 99.98% |

## 5. Opening a store (`standalone_systems`, fresh process, warm page cache, 1T)

| Corpus | Engine | open ms | first query ms | RSS after 1k q, MB (AMD) |
| :--- | :--- | ---: | ---: | ---: |
| 100k_384d | ultrafine_store_mmap | 31.3 / 14.8 / 17.2 | 3.78 / 1.70 / 2.23 | 141 |
| 100k_384d | ultrafine_index_mmap | 21.6 / 8.51 / 9.02 | 5.43 / 1.71 / 2.09 | 124 |
| 100k_384d | faiss_mmap | 83.9 / 33.1 / 40.3 | 10.3 / 4.18 / 6.88 | 155 |
| 100k_384d | faiss_ram | 84.9 / 33.1 / 40.2 | 10.3 / 3.33 / 8.85 | 155 |
| 100k_384d | lancedb | 1.98 / 1.71 / 1.90 | 220 / 104 / 129 | 308 |
| 100k_384d | chromadb | 59.2 / 54.6 / 42.2 | 165 / 89.6 / 136 | 232 |
| 100k_1536d | ultrafine_store_mmap | 81.5 / 34.9 / 35.6 | 15.6 / 5.26 / 7.45 | 498 |
| 100k_1536d | ultrafine_index_mmap | 73.1 / 28.3 / 27.3 | 16.3 / 5.40 / 7.54 | 484 |
| 100k_1536d | faiss_mmap | 327 / 130 / 153 | 39.9 / 19.7 / 28.0 | 615 |
| 100k_1536d | faiss_ram | 327 / 130 / 154 | 40.4 / 14.2 / 28.1 | 615 |
| 100k_1536d | lancedb | 1.99 / 1.70 / 1.87 | 1053 / 505 / 615 | 804 |
| 100k_1536d | chromadb | 58.7 / 55.3 / 42.2 | 420 / 224 / 323 | 691 |
| 1M_128d_sift | ultrafine_store_mmap | 190 / 101 / 117 | 18.3 / 6.51 / 8.64 | 592 |
| 1M_128d_sift | faiss_mmap | 272 / 110 / 128 | 41.5 / 12.9 / 23.0 | 513 |
| 1M_128d_sift | faiss_ram | 273 / 110 / 130 | 39.6 / 11.4 / 23.6 | 513 |
| 1M_128d_sift | lancedb | 2.13 / 1.76 / 1.88 | 664 / 320 / 412 | 622 |

## 6. Concurrent serving through Rig (`bench_rig_concurrent --sweep`, arXiv, mmap store)

Q queries share one scan. ExSet is against ultrafine's sequential answers: batching never changes a result.

| Corpus | threads | Q=1 ms/q | Q=8 ms/q | ExSet vs sequential |
| :--- | :--- | ---: | ---: | ---: |
| arXiv 1m | 1T | 83.6 / 25.2 / 35.5 | 24.9 / 9.71 / 16.0 | 1.000 |
| arXiv 1m | 4T / 4T / 8T | 21.4 / 17.8 / 5.69 | 6.37 / 2.72 / 2.39 | 1.000 |
| arXiv 100k | 1T | 4.32 / 2.71 / 3.95 | 2.68 / 1.19 / 1.98 | 1.000 |
| arXiv 100k | 4T / 4T / 8T | 0.983 / 1.48 / 0.777 | 0.594 / 0.406 / 0.368 | 1.000 |

### Limit: concurrent unfiltered callers on a large store

When several threads each call `search` on one store with its default thread budget, their scans share one Rayon pool, and a worker waiting for its own scan can start another caller's. The first caller then waits for both. Throughput holds, but the tail grows. arXiv 1M, unfiltered, Q=1, arm `c4a-standard-8`, callers = cores (`runs/2026-12-21T1544Z-arm64-c4a-a9f5609763`, track `nt_concurrent`):

| Cores = callers | p50 ms | p99 ms |
| :--- | ---: | ---: |
| 4 | 31.3 | 172 |
| 8 | 17.3 | 475 |

With as many callers as cores, pass `threads=1` per call, or combine queries with `search_batch` or the Rig adapter, which batches unfiltered queries.

## Reproducing

```sh
bench/cloud/drive.sh <vm> <machine type> <image> <label> stage4 bench/cloud/run_stage4.sh   # full run on a fresh VM
ONLY=batch_competitors bench/cloud/run_stage4.sh                                              # one step
python3 bench/runs.py archive bench/cache/cloud/<label>/stage4 <arch>
```

Locally: `bench/.venv/bin/python bench/run.py <suite> --cores 4` (suites: pareto, batch, filtered, systems, gate); other scripts `bench/.venv/bin/python bench/<bench>.py --cores 4`. Qdrant and Postgres are started by [`harness/adapters`](harness/adapters).
