# Benchmark results

Every number below comes from one round of runs on 2026-12-12/13 under the protocol in §1. The JSON for each section is in `bench/cache/` and is named under the section's heading. Earlier rounds used other core counts and are not comparable, so they were dropped.

## 1. Setup

- **Machine:** Apple M5, 16 GB RAM, macOS arm64, internal NVMe. Linux x86_64 and aarch64 end-to-end numbers have not been measured.
- **Cores:** every script runs with `--cores 4` ([`_cores.py`](_cores.py), D-032). macOS has no affinity API, so the process tree runs at QoS `USER_INTERACTIVE` (P cores) and every thread pool is capped at 4: Rayon, OpenMP/BLAS, FAISS `omp_set_num_threads`, Lance, Tokio, Chroma `hnsw:num_threads`, USearch `threads`, and the Qdrant search/optimizer/worker limits. Competitor servers (Qdrant, Postgres) are capped the same way ([`_competitors.py`](_competitors.py)).
- **Budget check:** a sampler measures the CPU time of the benchmark and all its children in 1 s windows. Most runs stayed within budget. Three went over in a few windows: `standalone_systems` peaked at 4.40 cores (5 of 645 windows), `standalone_pareto` at 4.89 (14 of 3062), and `integrations_mem0` at 4.45 (1 of 53). The overruns fall in Postgres and Qdrant index builds (autovacuum, parallel build, the Qdrant optimizer), not in query loops. The numbers are reported as measured.
- **Latency:** one query per call for every engine. Batch APIs have their own labelled rows. `1T`/`4T` is the engine's thread count inside the 4-core budget.
- **Durability:** [`durability_probe.py`](durability_probe.py) measures what each system does per write. No competitor issues a full barrier (`F_FULLFSYNC`) per write. Write benchmarks therefore run ultrafine with `fsync_policy="batched"`, which survives `kill -9`, and show `every_op`, which survives power loss, as a separate row.
- **Exactness metric:** `ExSet@10` is the fraction of queries whose top-10 *set* equals the reference set. "vs FP32" uses FP32 brute force as the reference. "vs ref" uses ultrafine's INT16 reference vectors, against which ultrafine is exact by construction. For SIFT-1M the reference is the dataset's official ground truth.
- **Datasets:** BEIR scifact (5,183 × 384) and nfcorpus (3,633 × 384) with `bge-small-en-v1.5`; arXiv 100k/1M × 768; DBpedia 100k/500k × 1536 (OpenAI embeddings); SIFT-1M × 128 (L2); SPLADE weights for scifact and fiqa (58k docs).

## 2. How fast is an exact query, and where does HNSW win?

`v2_standalone_pareto.json` · chart: [`docs/charts/chart1_pareto_exact_island.png`](docs/charts/chart1_pareto_exact_island.png)

Mean ms per query at k=10. ExSet is vs FP32 unless marked.

| Corpus | ultrafine 1T / 4T | RAM | FAISS Flat FP32 1T / 4T | RAM | Fastest approximate row (ExSet) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| scifact 5k × 384 | 0.041 (0.99; 1.0 vs ref) | 2.3 MB | 0.093 | 8 MB | Qdrant server 0.26; Edge exact 0.139; pgvector exact 0.459 |
| arXiv 100k × 768 | 1.12 / 1.14 | 88 MB | 3.9 / 2.5 | 307 MB | Qdrant Edge HNSW+3× rescore 0.20 (0.98); USearch HNSW efS128 1.23 (0.97); pgvector HNSW efS128 1.26 (0.99) |
| DBpedia 100k × 1536 | 3.29 / 2.25 | 174 MB | 13.8 / 6.6 | 614 MB | Qdrant Edge HNSW+3× 0.68 (0.97) |
| DBpedia 500k × 1536 | 13.9 / 10.5 | | 54 / 29 | | |
| SIFT 1M × 128, L2 | 3.78 / 2.70 (0.992 vs GT) | 156 MB | 8.8 / 10.7 (0.994 vs GT) | 512 MB | HNSW rows 0.1–1.35 ms at 0.93–0.97 |
| arXiv 1M × 768 | 14.7 / 11.4 | 880 MB | 53 / 28.6 | 3 GB | HNSW rows 0.25–2.5 ms at 0.92–0.96; builds 94–642 s vs ultrafine 1.4 s |

What the table shows:

- Among exact scans, ultrafine is 2–4× faster than FAISS Flat at 3.5× less RAM. Qdrant exact and Qdrant Edge exact are 4–5× slower at 100k, and pgvector exact is about 15× slower. pgvector rows exist only for corpora of 512 MB or less.
- Up to about 100k vectors, ultrafine's exact scan costs about the same as HNSW at efSearch 128 (1.1 ms vs 1.2 ms on arXiv 100k). Qdrant Edge HNSW is still 5× faster there, at ExSet 0.98.
- At 1M vectors, HNSW is 5–40× faster than any exact scan. The price is ExSet 0.92–0.97 and builds of minutes instead of about a second.
- At 100k × 768, extra threads do not help ultrafine (1.12 → 1.14 ms): the scan is memory-bound at that size. At 1536 dims and at 1M rows, 4 threads help 1.3–1.5×.
- FAISS SQ8 is slower than FP32 on this machine (7–80 ms), because `faiss-cpu` on arm64 dequantizes SQ8 with scalar code.
- FAISS Flat FP32 is not deterministic across thread counts. On arXiv 1M it scores ExSet 1.0 at 1T and 0.995 at 4T, because the parallel reduction changes the float sums. ultrafine returns the same bytes at every thread count.

### PDX (`v3_pdx_head_to_head.json`)

On 100k high-dimensional corpora, PDX's exhaustive IVF-F32 scan is faster than ultrafine: 0.94 ms vs 1.13 ms on arXiv, and 1.49 ms vs 2.2 ms on DBpedia. It reaches ExSet 0.96–0.98 vs FP32 rather than 1.0, and needs 525–1081 MB of RAM against 88–174 MB. On SIFT-1M at 4T, ultrafine is faster (2.15 ms vs PDX 3.7 ms at 1T exhaustive). PDX with partial probing is 5–60× faster at ExSet 0.33–0.79.

## 3. How much exact work does a query do?

`v2_standalone_systems.json` (`certificate_histogram`), `rust_engine_results.json` · chart: [`docs/charts/chart4_exact_reads_scaling.png`](docs/charts/chart4_exact_reads_scaling.png)

The INT8 intervals rarely settle the top-10 on their own. At k=10, every query read at least one INT16 row: `zero_read_pct` is 0% on three corpora and 1% on DBpedia. Only 2.6–5.7 of the 10 winners are certain from the intervals alone. The rest of the exact work is a small boundary set:

| Corpus | Mean INT16 rows read (p95 / max) | Sure winners of 10 | Docs never read |
| :--- | ---: | ---: | ---: |
| nfcorpus 3.6k | 33.9 (60 / 66) | 3.3 | 99.07% |
| scifact 5.2k | 35.1 (60 / 69) | 3.3 | 99.32% |
| arXiv 100k × 768 | 38.1 (62 / 70) | 2.6 | 99.96% |
| DBpedia 100k × 1536 | 18.0 (25 / 35) | 5.7 | 99.98% |

The rows read include the sure winners, which are rescored to report exact scores. The count depends on k, not on corpus size: on 384-dim synthetic corpora it is 36.3 at 100k and 35.1 at 1M. It also grows with k. At k=1, 44–48% of queries read nothing, with a mean of 3–6 rows. At k=5 the mean is 21–24 rows.

## 4. What happens under metadata filters?

`v2_standalone_systems.json` (`filter_selectivity_cliff`) · chart: [`docs/charts/chart2_filter_selectivity_cliff.png`](docs/charts/chart2_filter_selectivity_cliff.png)

arXiv 100k × 768, k=10, compound filter, payload indexes built. Columns are the fraction of the corpus that passes the filter. Cells are p50 ms; ExSet vs FP32 is given in parentheses where it falls below 98%.

| Engine | 0.1% | 1% | 5% | 10% | 25% | 50% | 100% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ultrafine 1T (4T is equal) | 0.118 | 0.146 | 0.322 | 0.527 | 0.809 | 1.19 | 1.17 |
| FAISS Flat + IDSelector | 0.015 | 0.069 | 0.249 | 0.404 | 0.978 | 2.02 | 4.31 |
| Qdrant Edge exact | 0.037 | 0.111 | 0.46 | 1.05 | 3.25 | 5.6 | 4.51 |
| Qdrant server exact | 0.40 | 0.45 | 0.73 | 1.13 | 7.65 | 9.76 | 4.6 |
| pgvector exact | 0.052 | 0.277 | 1.26 | 2.61 | 6.88 | 16.7 | 17.5 |
| Qdrant Edge HNSW+INT8 3× | 0.040 | 0.082 | 0.281 | 0.309 | 0.403 | 0.498 | 0.344 |
| Qdrant server HNSW+INT8 3× | 0.40 | 0.42 | 0.53 | 0.63 | 0.94 | 0.89 | 0.68 |
| pgvector HNSW efS128, iterative | 0.042 | 0.23 | 2.46 (92) | 1.45 (94) | 1.31 | 1.29 | 1.24 |
| FAISS HNSW efS128 + IDSelector | 0.73 (0) | 1.41 (9) | 3.61 (64) | 6.02 (84) | 13.1 (84) | 23.6 (92) | 30.3 |
| LanceDB IVF_HNSW_SQ | 2.12 (59) | 1.94 (85) | 2.19 (97) | 4.4 (97) | 5.56 | 5.51 (97) | 2.17 |
| LanceDB flat | 33.3 | 32.0 | 35.3 | 38.3 | 41.4 | 45.5 | 35.1 |
| sqlite-vec | 61.2 | 64.3 | 65.1 | 67.1 | 72.8 | 81.5 | 71.6 |
| Chroma | 197 | 184 | 170 | 171 | 190 | 223 | 1.92 (97) |

ultrafine's ExSet is 98–100% here, against FP32.

- At 0.1–10% selectivity, the exact engines that walk the allowed ids directly beat ultrafine: FAISS IDSelector by 1.3–8× and Qdrant Edge exact by up to 3×. ultrafine still makes a pass over the candidate mask.
- From 25% up, ultrafine is the fastest exact engine, and its cost stops growing at about 1.2 ms.
- Qdrant Edge HNSW is the fastest engine from 10% up, at 0.3–0.5 ms with ExSet 98–100%.
- FAISS HNSW with an IDSelector loses the true neighbours under tight filters (ExSet 0% at 0.1%). Qdrant and pgvector's iterative scan avoid this.
- `v3_filter_cliff.json` is an earlier run of the same suite on the same day. It is 10–50% slower for most engines and gives the same ordering.

## 5. How fast does a store open?

`v2_standalone_systems.json`, `v2_integration_*.json` (`cold_start`)

All opens below are fresh-process opens with a warm page cache.

- **100k × 384:** the ultrafine index loads in 5.7 ms and the store in 24 ms, and both answer the first query in 0.8 ms. FAISS loads in 16–25 ms and answers its first query in 3.0–3.6 ms. LanceDB and Chroma load in 8–23 ms, but their first query takes 36–58 ms.
- **100k × 1536:** the ultrafine index loads in 20 ms and the store in 49 ms, with a first query of 2.4–2.6 ms. FAISS loads in 61 ms with a first query of 8.8 ms. LanceDB and Chroma take 141–150 ms for their first query.
- **SIFT-1M:** the ultrafine store is slower to open than FAISS: 292 ms against 51–73 ms. Its first query takes 4.2 ms against FAISS's 14–18 ms.
- **LangChain (10k / 50k):** ultrafine mmap opens in 5 / 47 ms. FAISS takes 275 / 671 ms, and Qdrant local mode 578 / 5,265 ms.
- **LlamaIndex (10k / 50k):** ultrafine opens in 4.6 / 19 ms. FAISS takes 1.4 / 4.7 s, SimpleVectorStore 23 / 68 s, and Chroma 29 / 22 ms (but its first query takes 17 / 51 ms).
- **Rig (50k):** ultrafine mmap opens in 22 ms with a first query of 0.48 ms. The in-memory store's JSON reload takes 623 ms with a first query of 15.7 ms.

## 6. What do writes and deletes cost?

`v2_standalone_systems.json` (`churn`), `v2_integration_mem0.json`

- **Tombstones:** with batched durability, search p50 goes from 0.26 ms to 0.37 ms after 5,000 deletes. After `compact` (88 ms) it is 0.22 ms.
- **Full barrier per write:** `every_op` with `F_FULLFSYNC` costs about 4 ms per write, about 256 writes/s on this disk. No competitor offers this mode. Qdrant, for example, flushes its WAL every 5 s.
- **Mem0 concurrent churn (800 ops, 4 threads):**

| Engine | ops/s | search p50 | insert p50 |
| :--- | ---: | ---: | ---: |
| Qdrant server | 2199 | 1.7 ms | 1.3 ms |
| ultrafine (batched) | 251 | 22.9 ms | 9.5 ms |
| Chroma | 181 | 28.4 ms | 4.3 ms |
| ultrafine `every_op` | 177 | 26.1 ms | 19.0 ms |

  All rows had 0 errors and 0 resurrected deletes. The Mem0 FAISS adapter rebuilds its index under a mutex on every write (insert p50 115 ms), so it ran 160 ops instead of 800. Qdrant server is about 9× faster here. Its writes are asynchronous and skip the full barrier, and ultrafine's single-writer lock serializes the 4 threads.

## 7. Sparse and hybrid search

`v4_sparse_hybrid.json`

| | ultrafine | Qdrant server | Qdrant Edge |
| :--- | ---: | ---: | ---: |
| scifact sparse, ms | 0.122 (ExSet 100%) | 0.216 | 0.055 |
| fiqa 58k sparse, ms | 1.42 (ExSet 99.23%) | 0.336 (100%) | 0.287 (100%) |
| scifact hybrid ExSet | 99.67% | 98.33–98.67% | |
| fiqa hybrid ExSet | 97.84% | 93.98–97.07% | Edge HNSW 87.35% |

- Sparse search is exact but 4–5× slower than Qdrant on fiqa.
- The 0.77% sparse ExSet loss on fiqa comes from rounding the weights to u16. It is exact relative to the stored weights, not to the float weights.
- nDCG@10 is the same within noise for all engines: about 0.72 on scifact and 0.405 on fiqa.

## 8. Embedded Rust databases

`rust_dbs_comparison.json`

| | scifact 5k, ms | arXiv 100k, ms (ExSet) | Disk / RAM |
| :--- | ---: | :--- | :--- |
| ultrafine | 0.056 | 1.14 (1.0); batch API 0.357/q | 88 MB RAM |
| FAISS Flat | 0.116 | 4.4 / 3.0 at 4T; batch 0.150/q | |
| FAISS HNSW | | 0.636 (0.98) | |
| Qdrant exact / HNSW+3× | 0.25–0.28 | 4.66 / 0.53 (1.0) | 2–3.3 GB on disk |
| Chroma | 0.57 | 2.05 (0.97) | |
| LanceDB flat / IVF_PQ | 0.93 | 32.7 / ExSet 0–0.22 | |

## 9. Framework adapters

`v2_integration_langchain.json`, `v2_integration_llamaindex.json`, `v2_integration_rig.json` · chart: [`docs/charts/chart3_integrations_head_to_head.png`](docs/charts/chart3_integrations_head_to_head.png)

These rows measure each framework's default adapter, not the underlying engine.

- **LangChain, 10k:** ultrafine filters at 0.29 ms (1%) and 0.66 ms (20%) with ExSet 1.0. The FAISS adapter's default `fetch_k=20` post-filter returns 0.2–3.9 of 10 hits. Chroma takes 8–11 ms. Qdrant "local mode" is the pure-Python client simulator, not the Qdrant engine, and takes 64 ms. MMR (k=10, fetch 50) takes 0.31 ms against FAISS 2.2 ms.
- **LangChain, 50k:** filtered queries take 3.4–3.7 ms. Here the adapter's payload handling, not the scan, sets the cost, which is open work.
- **LlamaIndex, scifact / nfcorpus:** p50 is 0.137 / 0.124 ms vs FAISS 0.171 / 0.141 ms. nDCG@10 is equal. All 14 filter operators agree with SimpleVectorStore. `ANY` agrees on 96% of queries, the rest differing in list-membership semantics. Filtered queries are 16–91× faster than SimpleVectorStore's Python filter.
- **Rig:** at 50k, ultrafine takes 0.285 ms vs brute force 14.4 ms, both with ExSet 1.0. The LSH store reaches ExSet 0.52–0.58 at 0.45 ms. Vector RAM is 22 MB vs 154 MB.
- **Mem0 temporal filters:** at 10k, ultrafine takes 0.47 ms vs Qdrant 2.7 ms and Chroma 13 ms. At 50k it takes 2.1 ms vs 21.7 ms and 62.5 ms. All have ExSet 1.0.

## 10. Reproducing

```sh
python bench/fetch_datasets_v2.py && python bench/embed_beir.py && python bench/embed_splade.py
python bench/bench_standalone_pareto.py --cores 4
python bench/bench_standalone_systems.py --cores 4
python bench/bench_filtered.py --cores 4        # and the other bench_*.py scripts
uv run --no-project --with matplotlib --with numpy python bench/plot_presentation.py
```

Qdrant and Postgres are started by [`_competitors.py`](_competitors.py). [`check_cores.py`](check_cores.py) prints where every thread ran.
