# Benchmark results

This is a sketch from one round of runs on 2026-12-12/13 under the protocol in §1, made before the crate is published. The JSON for each section is in `bench/cache/` and is named under the section's heading. Rows not in a JSON are marked as scratch runs. The reference benchmark will be run against the published crate.

## 1. Setup

- **Machine:** Apple M5, 16 GB RAM, macOS arm64, internal NVMe. Linux x86_64 and aarch64 end-to-end numbers have not been measured.
- **Cores:** every script runs with `--cores 4` ([`_cores.py`](_cores.py), D-032). macOS has no affinity API, so the process tree runs at QoS `USER_INTERACTIVE` (P cores) and every thread pool is capped at 4: Rayon, OpenMP/BLAS, FAISS `omp_set_num_threads`, Lance, Tokio, Chroma `hnsw:num_threads`, USearch `threads`, and the Qdrant search/optimizer/worker limits. Competitor servers (Qdrant, Postgres) are capped the same way ([`_competitors.py`](_competitors.py)).
- **Budget check:** a sampler measures the CPU time of the benchmark and all its children in 1 s windows. Most runs stayed within budget. Three went over in a few windows: `standalone_systems` peaked at 4.40 cores (5 of 645 windows), `standalone_pareto` at 4.89 (14 of 3062), and `integrations_mem0` at 4.35 (1 of 46). The overruns fall in Postgres and Qdrant index builds (autovacuum, parallel build, the Qdrant optimizer), not in query loops. The numbers are reported as measured.
- **Latency:** one query per call for every engine. Batch APIs have their own labelled rows. `1T`/`4T` is the engine's thread count inside the 4-core budget. Each table states whether its cells are mean or p50 latency.
- **Durability:** [`durability_probe.py`](durability_probe.py) measures what each system does per write. No competitor issues a full barrier (`F_FULLFSYNC`) per write. Write benchmarks therefore show ultrafine once per durability level: without a barrier (survives `kill -9`), and with `every_op` or `group_commit` (survive power loss).
- **Exactness metric:** `ExSet@10` is the fraction of queries whose top-10 *set* equals the reference set. "vs FP32" uses FP32 brute force as the reference. "vs ref" uses ultrafine's INT16 reference vectors, against which ultrafine is exact by construction. For SIFT-1M the reference is the dataset's official ground truth.
- **Datasets:** BEIR scifact (5,183 × 384) and nfcorpus (3,633 × 384) with `bge-small-en-v1.5`; arXiv 100k/1M × 768; DBpedia 100k/500k × 1536 (OpenAI embeddings); SIFT-1M × 128 (L2); SPLADE weights for scifact and fiqa (58k docs).

## 2. How fast is an exact query, and where does HNSW win?

`v2_standalone_pareto.json` · chart: [`docs/charts/chart1_pareto_exact_island.png`](docs/charts/chart1_pareto_exact_island.png)

Mean ms per query at k=10. ExSet is vs FP32 unless marked. RAM is the vector data each engine holds; for approximate rows it is given after the latency.

| Corpus | ultrafine 1T / 4T | RAM | FAISS Flat FP32 1T / 4T | RAM | Fastest approximate row (ExSet) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| scifact 5k × 384 | 0.041 (0.99; 1.0 vs ref) | 2.3 MB | 0.093 | 8 MB | Qdrant server 0.26; Edge exact 0.139; pgvector exact 0.459 |
| arXiv 100k × 768 | 1.12 / 1.14 | 88 MB | 3.9 / 2.5 | 307 MB | Qdrant Edge HNSW+3× rescore 0.20, 384 MB (0.98); USearch HNSW efS128 1.23, 588 MB (0.97); pgvector HNSW efS128 1.26, 822 MB (0.99) |
| DBpedia 100k × 1536 | 3.29* / 2.25 | 174 MB | 13.8 / 6.6 | 614 MB | Qdrant Edge HNSW+3× 0.68, 768 MB (0.97) |
| DBpedia 500k × 1536 | 13.9 / 10.5 | 872 MB | 54 / 29 | 3 GB | Qdrant Edge HNSW+3× 0.92, 3.8 GB; USearch HNSW-i8 efS128 0.90, 1.3 GB |
| SIFT 1M × 128, L2 | 3.78 / 2.70 (0.992 vs GT) | 156 MB | 8.8 / 10.7 (0.994 vs GT) | 512 MB | HNSW rows 0.1–1.35 ms at 0.93–0.97 |
| arXiv 1M × 768 | 14.7 / 11.4 | 880 MB | 53 / 28.6 | 3 GB | HNSW rows 0.25–2.5 ms at 0.92–0.96; builds 94–642 s vs ultrafine 1.4 s |

What the table shows:

- Among exact scans, ultrafine is 2–4× faster than FAISS Flat at 3.5× less RAM. Qdrant exact and Qdrant Edge exact are 4–5× slower at 100k, and pgvector exact is about 15× slower. pgvector rows exist only for corpora of 512 MB or less.
- Up to about 100k vectors, ultrafine's exact scan costs about the same as HNSW at efSearch 128 (1.1 ms vs 1.2 ms on arXiv 100k). Qdrant Edge HNSW is still 5× faster there, at ExSet 0.98.
- At 1M vectors, HNSW is 5–40× faster than any exact scan. The price is ExSet 0.92–0.97 and builds of minutes instead of about a second.
- At 100k rows, extra threads do not help ultrafine (arXiv 1.12 → 1.14 ms, DBpedia about 2.25 ms at both): the scan is memory-bound at that size. At 500k and 1M rows, 4 threads help 1.3–1.4×.
- \* The DBpedia 100k 1T cell is slow in this run (p50 3.19 ms). The PDX run below measures the same `VerifiedIndex` at 2.24 ms. Two fresh builds in a scratch run gave 1T means of 2.27 and 3.20 ms with p50 2.26 and 2.35 ms, so a tail of slow queries, cause not identified, moves the 1T mean between runs.
- FAISS SQ8 is slower than FP32 on this machine (7–80 ms), because `faiss-cpu` on arm64 dequantizes SQ8 with scalar code.
- FAISS Flat FP32 is not deterministic across thread counts. On arXiv 1M it scores ExSet 1.0 at 1T and 0.995 at 4T, because the parallel reduction changes the float sums. ultrafine returns the same bytes at every thread count.

### PDX (`v3_pdx_head_to_head.json`)

A separate run, 1 thread per engine unless marked. Mean ms per query at k=10, ExSet vs FP32. PDX's "exhaustive" rows visit every IVF cluster but prune dimensions with ADSampling, a probabilistic test, so they are not exact scans. PDX RAM is its own `in_memory_size_bytes`. Its process RSS grew further (1.0 GB on arXiv 100k).

| Corpus | ultrafine 1T | PDX F32 exhaustive | PDX SQ8 exhaustive | PDX SQ8 nprobe 64 |
| :--- | ---: | ---: | ---: | ---: |
| scifact 5k × 384 | 0.041 (0.99), 2.3 MB | 0.076 (0.99), 57 MB | 0.040 (0.84), 15 MB | 0.024 (0.80) |
| arXiv 100k × 768 | 1.13 (1.0), 88 MB | 0.94 (0.96), 525 MB | 0.39 (0.77), 134 MB | 0.11 (0.61) |
| DBpedia 100k × 1536 | 2.24 (1.0), 174 MB | 1.49 (0.98), 1081 MB | 0.61 (0.89), 274 MB | 0.17 (0.72) |
| SIFT 1M × 128, L2 | 3.53 (0.992), 156 MB | 3.73 (0.98), 695 MB | 1.70 (0.69), 186 MB | 0.088 (0.52) |

- On the 100k corpora, PDX F32 is 1.2–1.5× faster than ultrafine at 3–6× the RAM, and misses the exact top-10 on 2–4% of queries.
- On SIFT-1M at 1 thread the two tie (3.53 vs 3.73 ms). ultrafine at 4T takes 2.15 ms in this run, against 2.70 ms in the §2 run; the two runs differ by that much.
- PDX SQ8 is 2–3× faster than ultrafine at similar RAM, at ExSet 0.69–0.89. Partial probing is 10–40× faster at ExSet 0.5–0.8.

## 3. How much exact work does a query do?

`v2_standalone_systems.json` (`certificate_histogram`), `rust_engine_results.json` · chart: [`docs/charts/chart4_exact_reads_scaling.png`](docs/charts/chart4_exact_reads_scaling.png)

The INT8 intervals rarely settle the top-10 on their own. At k=10 the boundary set is non-empty for every query on three corpora and for 99% on DBpedia (`SearchCertificate.boundary_empty`). Only 2.6–5.7 of the 10 winners are certain from the intervals alone. The rest of the exact work is a small boundary set. Means over all queries:

| Corpus | Mean INT16 rows read (p95 / max) | Sure winners of 10 | Docs never read |
| :--- | ---: | ---: | ---: |
| nfcorpus 3.6k | 33.9 (60 / 66) | 3.3 | 99.07% |
| scifact 5.2k | 35.1 (60 / 69) | 3.3 | 99.32% |
| arXiv 100k × 768 | 38.1 (62 / 70) | 2.6 | 99.96% |
| DBpedia 100k × 1536 | 18.0 (25 / 35) | 5.7 | 99.98% |

The rows read include the sure winners, which are always rescored to report exact scores, so even a query with an empty boundary reads k rows. The count depends on k, not on corpus size: on 384-dim synthetic corpora it is 36.3 at 100k and 35.1 at 1M. It also grows with k. At k=1, 44–48% of queries have an empty boundary and read only the winner, with a mean of 3–6 rows. At k=5 the mean is 21–24 rows.

## 4. What happens under metadata filters?

`v2_standalone_systems.json` (`filter_selectivity_cliff`) · chart: [`docs/charts/chart2_filter_selectivity_cliff.png`](docs/charts/chart2_filter_selectivity_cliff.png)

arXiv 100k × 768, k=10, compound filter, payload indexes built. Columns are the fraction of the corpus that passes the filter. Cells are p50 ms; ExSet vs FP32 is given in parentheses where it falls below 98%.

| Engine | 0.1% | 1% | 5% | 10% | 25% | 50% | 100% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine 1T | 0.033 | 0.059 | 0.130 | 0.202 | 0.415 | 0.816 | 1.21 |
| ultrafine 4T | 0.034 | 0.060 | 0.129 | 0.174 | 0.333 | 0.729 | 1.15 |
| FAISS Flat + IDSelector | 0.007 | 0.041 | 0.192 | 0.383 | 0.991 | 2.03 | 4.06 |
| Qdrant Edge exact | 0.040 | 0.107 | 0.428 | 1.03 | 3.26 | 5.81 | 4.58 |
| Qdrant server exact | 0.354 | 0.393 | 0.683 | 1.11 | 7.08 | 8.84 | 4.24 |
| pgvector exact | 0.046 | 0.237 | 1.17 | 2.64 | 6.80 | 13.5 | 13.3 |
| Qdrant Edge HNSW+INT8 3× | 0.039 | 0.080 | 0.259 | 0.291 | 0.369 | 0.470 | 0.333 |
| Qdrant server HNSW+INT8 3× | 0.378 | 0.404 | 0.520 | 0.605 | 0.886 | 0.834 | 0.682 |
| pgvector HNSW efS128, iterative | 0.041 | 0.235 | 2.71 (92) | 1.75 (94) | 1.45 | 1.29 | 1.32 |
| FAISS HNSW efS128 + IDSelector | 0.434 (0) | 0.956 (9) | 3.27 (64) | 6.16 (84) | 13.2 (84) | 22.3 (92) | 29.4 |
| LanceDB IVF_HNSW_SQ | 1.56 (56) | 1.59 (82) | 1.82 (93) | 3.99 (93) | 4.93 (97) | 4.91 | 1.89 (97) |
| LanceDB flat | 28.6 | 29.3 | 31.5 | 33.5 | 34.4 | 36.8 | 31.6 |
| sqlite-vec | 60.9 | 61.8 | 63.3 | 65.3 | 71.3 | 81.1 | 73.9 |
| Chroma | 197 | 185 | 170 | 169 | 184 | 215 | 1.86 (97) |

ultrafine's ExSet is 98–100% here, against FP32.

- The filter is resolved against payload indexes into an allowed-id bitmap, and the scan cost then tracks the number of allowed ids. Range filters on fields with many distinct values (timestamps) are evaluated over whichever side of the bound holds fewer keys, so a tight range costs as little as a tight equality.
- At 0.1–1% selectivity, FAISS IDSelector is faster (0.007 and 0.041 ms). ultrafine is next, level with Qdrant Edge and pgvector at 0.1% and ahead of them at 1%.
- From 5% up, ultrafine is the fastest exact engine, and 1.9–3.4× faster than FAISS IDSelector from 10% up. From 0.1% to 10% it is also faster than every approximate engine, and at 25% ultrafine 4T (0.333 ms) is ahead of Qdrant Edge HNSW (0.369 ms).
- At 50% and 100%, Qdrant Edge HNSW is faster (0.47 and 0.33 ms) at ExSet 98–100%.
- FAISS HNSW with an IDSelector loses the true neighbours under tight filters (ExSet 0% at 0.1%). Qdrant and pgvector's iterative scan avoid this, except pgvector at 5–10%.

## 5. How fast does a store open?

`v2_standalone_systems.json`, `v2_integration_*.json` (`cold_start`)

All opens below are fresh-process opens with a warm page cache. The standalone rows are the median of 3 opens; the integration rows are one timing each; all three are measured after the binary state file (D-052).

- **100k × 384:** the ultrafine index loads in 5.3 ms and the store in 8.2 ms, and both answer the first query in 0.7–0.8 ms. FAISS loads in 16 ms and answers its first query in 3.0 ms. LanceDB and Chroma load in 1–21 ms, but their first query takes 22–54 ms.
- **100k × 1536:** the ultrafine index loads in 20 ms and the store in 29 ms, with a first query of 2.2–2.4 ms. FAISS loads in 71–72 ms with a first query of 8.8–9.1 ms. LanceDB and Chroma take 108–140 ms for their first query.
- **SIFT-1M:** the ultrafine store opens in 51 ms against FAISS's 53 ms, using 348 MB against 512 MB, and answers its first query in 2.7 ms against FAISS's 14 ms. (With the earlier JSON state file and eagerly built id maps the open took 292 ms.) The id index is built on the first id lookup, write or id-scoped search instead (14 ms at 1M ids); searches, including payload-filtered ones, never build it.
- **LangChain (10k / 50k):** ultrafine mmap opens in 2.4 / 17 ms. FAISS takes 149 / 470 ms, and Qdrant local mode 362 / 2,004 ms.
- **LlamaIndex (10k / 50k):** ultrafine opens in 1.9 / 12 ms. FAISS takes 0.9 / 5.0 s, SimpleVectorStore 13 / 68 s, and Chroma 19 / 22 ms (but its first query takes 11 / 52 ms).
- **Rig (50k):** ultrafine mmap opens in 4.2 ms (in process, median of 3 runs) with a first query of 0.54 ms. The in-memory store's JSON reload takes 619 ms with a first query of 15.3 ms.

## 6. What do writes and deletes cost?

`v2_standalone_systems.json` (`churn`), `v2_integration_mem0.json`

- **Tombstones:** with `fsync_policy="batched"`, search p50 goes from 0.26 ms to 0.37 ms after 5,000 deletes. After `compact` (88 ms) it is 0.22 ms.
- **Full barrier per write:** `every_op` with `F_FULLFSYNC` costs about 4 ms per write, about 256 writes/s on this disk. No competitor offers this mode. Qdrant, for example, flushes its WAL every 5 s.
- **Mem0 concurrent churn:** 4 threads on 10k memories. Ops are 50% search filtered by `user_id` and `agent_id`, 20% insert, 20% update and 10% delete. Each run lasts 2.5–3.8 s (160–40,000 ops). Latencies are p50.

| Engine | ops/s | search | insert | update | Survives |
| :--- | ---: | ---: | ---: | ---: | :--- |
| ultrafine `every_op`, fsync off (`set_fsync_enabled(False)`) | 16,097 | 0.23 ms | 0.17 ms | 0.19 ms | `kill -9` |
| Qdrant server | 2,201 | 1.65 ms | 1.36 ms | 1.27 ms | `kill -9` (WAL flushed every 5 s) |
| ultrafine `group_commit` | 1,048 | 0.57 ms | 6.9 ms | 4.8 ms | power loss |
| ultrafine `every_op` | 490 | 0.52 ms | 14.2 ms | 15.9 ms | power loss |
| Chroma | 228 | 23.1 ms | 3.5 ms | 7.5 ms | `kill -9` |
| FAISS (Mem0 adapter) | 42 | 1.75 ms | 88 ms | 231 ms | not probed |

  All rows had 0 errors and 0 resurrected deletes. Half the ops write, so `every_op` at 490 ops/s is 245 barriers/s, at the disk's limit. The ultrafine adapter indexes `user_id`, `agent_id` and `run_id` as keyword payloads, and holds its own lock only to look up the store, so searches do not wait behind writes. `group_commit` syncs after releasing the store lock, so concurrent writers share one `F_FULLFSYNC`. The Mem0 FAISS adapter rebuilds its index under a mutex on every write.

## 7. Sparse and hybrid search

`v4_sparse_hybrid.json`

| | ultrafine | Qdrant server | Qdrant Edge |
| :--- | ---: | ---: | ---: |
| scifact sparse, p50 ms | 0.042 (ExSet 100%) | 0.216 | 0.058 |
| fiqa 58k sparse, p50 ms | 0.324 (ExSet 99.23%) | 0.319 (100%) | 0.256 (100%) |
| scifact hybrid, p50 ms (ExSet) | 0.169 (99.67%) | 0.43 (98.33–98.67%) | 0.15–0.20 (97.67–98.33%) |
| fiqa hybrid, p50 ms (ExSet) | 0.80 (97.84%) | 0.57–1.63 (94.14–97.53%) | 0.40–1.61 (86.57–97.22%) |

- Sparse search scores every posting of every query term term-at-a-time into one integer accumulator per document. On fiqa that is about 465k postings per query.
- On fiqa, sparse search ties Qdrant server and is 1.3× slower than Qdrant Edge. On scifact it is the fastest.
- Under a filter, sparse search scores the allowed documents' stored rows by a merge with the query when that reads less than the posting lists. On fiqa with an integer filter the p50 is 0.029 ms at 0.1%, 0.275 ms at 1% and 0.49–0.70 ms from 5% to 50% (scratch run).
- The 0.77% sparse ExSet loss on fiqa comes from rounding the weights to u16. It is exact relative to the stored weights, not to the float weights.
- nDCG@10 is the same within noise for all engines: about 0.70–0.72 on scifact and 0.40–0.41 on fiqa.
- ultrafine hybrid is dense search plus sparse search plus `rrf_fuse`, each exact over its stored values. ExSet is below 100% because the reference uses FP32 dense and float sparse weights, while the store holds INT16 dense and u16 sparse weights. The fusion is not approximate. Qdrant fuses its prefetched lists server-side.

### Exact linear hybrid (`search_hybrid`)

`search_hybrid` ranks every candidate by `w_dense·cos + w_sparse·sparse` as one exact integer key. It does not fuse two truncated lists. `v4_linear_hybrid.json` (`bench/gate_linear_hybrid.py --cores 4`), k=10, p50 at one engine thread. `w` is the share of `w·cos + (1-w)·sparse/C`, where C is the median top-1 sparse score. The weights were tuned on the test qrels.

| | exact reads, mean | p50 ms | nDCG@10 |
| :--- | ---: | ---: | ---: |
| scifact dense `search` | 35.1 | 0.045 | 0.7129 |
| scifact sparse `search_sparse` | | 0.040 | |
| scifact hybrid, w = 0.9 / 0.7 / 0.5 | 28.1 / 17.2 / 13.3 | 0.067–0.071 | 0.7300 / 0.7311 / 0.7233 |
| fiqa dense `search` | 37.2 | 0.331 | 0.4035 |
| fiqa sparse `search_sparse` | | 0.346 | |
| fiqa hybrid, w = 0.9 / 0.7 / 0.5 | 31.2 / 18.1 / 13.7 | 0.573–0.588 | 0.4175 / 0.4047 / 0.3832 |

- The sparse offset never adds exact reads. It removes up to 63% of them, because it separates documents the dense bounds could not.
- The latency is about dense plus sparse. Every record's sparse score is computed once, then the dense scan carries it as a known offset.
- RRF (dense top-50 + sparse top-50) on the same encoders scores nDCG@10 0.7216 on scifact and 0.4060 on fiqa. Linear wins only with tuned weights, and the best weight differs per corpus. RRF stays the default that needs no tuning.

## 8. Batch API and more stores

`rust_dbs_comparison.json` (`bench_rust_dbs.py`)

A separate harness with 100 queries per corpus. It adds the batch APIs and the Chroma and LanceDB rows that §2 lacks. Mean ms per query at k=10. The single-query rows repeat §2 on fewer queries and differ from it by up to 0.5 ms; §2 is the reference for them.

| | scifact 5k | arXiv 100k (ExSet vs FP32) |
| :--- | ---: | :--- |
| ultrafine | 0.056 | 1.14 (1.0); batch API 0.357/q |
| FAISS Flat | 0.116 | 4.4 / 3.0 at 4T; batch API 0.150/q |
| FAISS HNSW | | 0.636 (0.98) |
| Qdrant server exact / HNSW+3× | 0.25–0.28 | 4.66 / 0.53 (1.0) |
| Chroma | 0.57 | 2.05 (0.97) |
| LanceDB flat / IVF_PQ | 0.93 | 32.7 / ExSet 0–0.22 |

## 9. Framework adapters

`v2_integration_langchain.json`, `v2_integration_llamaindex.json`, `v2_integration_rig.json` · chart: [`docs/charts/chart3_integrations_head_to_head.png`](docs/charts/chart3_integrations_head_to_head.png)

These rows measure each framework's default adapter, not the underlying engine.

- **LangChain, 10k (p50):** ultrafine filters at 0.057 ms (1%) and 0.159 ms (20%) with ExSet 1.0. The FAISS adapter's default `fetch_k=20` post-filter returns 0.2–3.9 of 10 hits. Chroma takes 3.2–4.9 ms. Qdrant "local mode" is the pure-Python client simulator, not the Qdrant engine, and takes 40 ms. MMR (k=10, fetch 50) takes 0.20 ms against FAISS 1.5 ms.
- **LangChain, 50k (p50):** ultrafine filters at 0.089 ms (1%) and 0.557 ms (20%) with ExSet 1.0, against FAISS 3.0 ms (ExSet 0) and Chroma 11.8–20.5 ms. The bench filters on keys with no payload index. The first filter on such a key builds its index, so the timed queries read bitmaps.
- **LlamaIndex, scifact / nfcorpus:** p50 is 0.137 / 0.124 ms vs FAISS 0.171 / 0.141 ms. nDCG@10 is equal. All 14 filter operators agree with SimpleVectorStore. `ANY` agrees on 96% of queries, the rest differing in list-membership semantics. Filtered queries are 16–91× faster than SimpleVectorStore's Python filter.
- **Rig (p50):** at 50k, ultrafine takes 0.285 ms vs brute force 14.4 ms, both with ExSet 1.0. The LSH store reaches ExSet 0.52–0.58 at 0.45 ms. Vector RAM is 22 MB vs 154 MB.
- **Mem0 temporal filters (p50):** at 10k, ultrafine takes 0.087 ms vs Qdrant 2.68 ms and Chroma 12.3 ms. At 50k it takes 0.185 ms vs 22.3 ms and 63.2 ms. All have ExSet 1.0.

## 10. Reproducing

```sh
python bench/fetch_datasets_v2.py && python bench/embed_beir.py && python bench/embed_splade.py
python bench/bench_standalone_pareto.py --cores 4     # §2
python bench/bench_pdx_head_to_head.py --cores 4      # §2 PDX
python bench/bench_standalone_systems.py --cores 4    # §3–§6
python bench/bench_sparse_hybrid.py --cores 4         # §7
python bench/gate_linear_hybrid.py --cores 4          # §7 search_hybrid
python bench/bench_rust_dbs.py --cores 4              # §8
python bench/bench_rust_engine.py --cores 4           # §3 exact-read scaling
python bench/bench_integrations_langchain.py --cores 4   # §5, §9; likewise _llamaindex and _mem0 (§6)
python bench/run_pinned.py --cores 4 -- cargo run --release -p rig-ultrafine --example bench_rig_vs_inmemory   # §9 Rig
uv run --no-project --with matplotlib --with numpy python bench/plot_presentation.py
```

Qdrant and Postgres are started by [`_competitors.py`](_competitors.py). [`check_cores.py`](check_cores.py) prints where every thread ran.
