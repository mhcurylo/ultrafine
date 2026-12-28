# Determinism and history invariance in RAG vector stores

Self-agreement of four engines under controlled perturbations: same corpus, same queries, same
`k`, one thing changed per pair of runs. This is not an accuracy benchmark (no ground truth, no
recall) and not a performance benchmark (no timing). A cell below 1.0 says an engine returned a
different top-`k` for the same logical input; it does not say which answer was better. Do not
read this as ultrafine being "more accurate"—relative to `f64` cosine "ground truth," its
`f32 → INT16` ingest quantization makes it slightly less precise than FAISS Flat FP32.

Suite: `bench/test_invariance.py` (logic in `bench/invariance/`).

## Hypotheses (what we expected)

Before scaling to 100k × 768, we chose these four engines to isolate four distinct
mechanisms that can break retrieval as a pure function of a set:

| engine | failure class | prediction before running |
|---|---|---|
| **ultrafine** | Total integer fold (control) | `1.0 / 1.0` everywhere with matching `state_hash` (`P0`–`P3post`), because per-vector `INT16` quantization and canonical `(exact_score desc, id asc)` ordering leave no room for history, thread, or batch dependence. |
| **FAISS Flat FP32** | Non-associative arithmetic & tie order | `self_set@10 = 1.0` everywhere, with `self_ord@10` drifting on near-ties when reduction paths change (`P1t` threads or `P1q` BLAS `sgemm` batching) or when storage order shifts (`P2`, `P3`, `P4`). |
| **Qdrant Edge HNSW** | Mutable proximity graph | Deterministic once built (`P1t`, `P1q = 1.0`), but drifting on `P2` (permutation), `P3` (churn/compaction), and `P4` (shard-merge) because HNSW edge topology depends on insertion history. |
| **PDX `IndexPDXIVF` (`nprobe=ALL`)** | Seeded clustering + probabilistic pruning | Exact replay (`P0 = 1.0`) when `seed` is pinned, yet still drifting on `P2` and `P4` even when scanning *every* cluster, because k-means centroids and ADSampling's dimension pruning depend on input order and partitioning. |

**Where reality matched—and where it surprised us:**
- All four failure classes separated cleanly at 100k × 768.
- On `scifact` (5,183 docs), the corpus was too small and sparse to trigger most of the
  predicted drift (Qdrant's ~1,300-point segments were nearly exhaustive at `hnsw_ef=128`,
  and FAISS had no sub-ULP near-duplicate cluster inside top-10).
- On `arXiv 100k`, FAISS `P1t` (1 vs 4 threads) stayed `1.0`, while `P1q` (`Q=1` vs `Q=256`)
  caught genuine 3–8 ULP BLAS `sgemm` arithmetic drift on one near-duplicate query (#181).
- Qdrant Edge drifted slightly even on `P0` (same-order, 1-thread replay: 2 of 1,000 queries)
  because Edge 0.9.0 does not expose an HNSW construction seed.

## Metrics

For two runs `A` and `B` over the same `n_q` distinct queries, each returning exactly `k` ids:

- `self_set@k`: mean over queries of `|R_A ∩ R_B| / k`. `1.0`: the same ids, in any order.
- `self_ord@k`: fraction of queries with `R_A = R_B` as sequences. `1.0`: the same ids in the
  same order.
- `state_hash` (ultrafine only): `VerifiedStore.state_hash(now_ms=0)` of both stores,
  shown as `same hash` or `hash differs`. `P4` has no hash entry because the two shards remain
  separate (no single-store hash applies); `P1t` and `P1q` compare the same loaded snapshot, so
  `same hash` confirms read-only searches did not mutate state.

Cells read `self_set@10 / self_ord@10`, plus `/ same hash` where hashes were compared and equal.

## Data and platform

| | arXiv 100k | scifact |
|---|---|---|
| source | `Qdrant/arxiv-abstracts-instructorxl-embeddings` (InstructorXL), file `arxiv768_1m.npz` | BEIR SciFact, `BAAI/bge-small-en-v1.5` |
| docs | first 100,000 rows of the 1M file | 5,183 (whole corpus) |
| dim | 768 | 384 |
| queries | the file's 1,000 held-out queries; all distinct, none in the slice (max cosine to a slice doc 0.988) | 300 test queries, distinct |
| exact-duplicate docs | one group of 3 byte-identical rows (after f32 normalisation) | none |

- Vectors are L2-normalised once in f32 by the CLI and written to one fixture, so every
  engine and every run reads the same bytes. Scoring is cosine (inner product on unit vectors).
- `k = 10` for every engine and cell, no tie-extension (`with_ties`) anywhere.
- Apple M5, 4 performance cores, macOS. The tables show one run per cell.
  A second run of the suite with the same versions gave the same ids everywhere except for Qdrant Edge
  on arXiv, whose cells differed by up to `0.0006 / 0.0030`. Qdrant Edge on `scifact` ran eleven
  times (see `P3pre` under Qdrant Edge HNSW).
- Versions: ultrafine-vec 0.5.0rc1 (PyPI wheel), faiss-cpu 1.16.1, qdrant-edge-py 0.9.0,
  pdxearch 0.5.

## Engines

| engine | configuration |
|---|---|
| ultrafine | `VerifiedStore` (cosine), f32 ingest, integer ids, ties in `(score desc, id asc)` order; scores are `raw_score` |
| FAISS Flat FP32 | `IndexIDMap2(IndexFlatIP)`; `omp_set_num_threads(threads)`; delete is `remove_ids` |
| Qdrant Edge HNSW | f32 HNSW, `m = 16`, `ef_construct = 128`, `hnsw_ef = 128`, no quantization, 4 segments (each built as a contiguous slice, `optimize()` after each; in `P4`, each half is built with 4 segments), `full_scan_threshold = 0`, `indexing_threshold = 1` KB, `deleted_threshold = 0.01`, `vacuum_min_vector_number = 1` |
| PDX `IndexPDXIVF` | `IndexPDXIVF(distance_metric="cosine", normalize=True, seed=42, n_threads=1)`, `nprobe = 0` (every cluster); scores are negated cosine distances |

The `indexing_threshold = 1` KB override is required: at Qdrant's 10 MB default every segment
here stays a plain segment and is searched by full scan, so the "HNSW" row would measure an
exact scan. The wrapper refuses to search unless all points are HNSW-indexed in exactly 4
segments.

## Perturbations

Every run executes in its own interpreter, pinned with `bench/harness/cores.py` before numpy or
any engine is imported (macOS has no CPU affinity: every library thread pool is capped through
its environment variable and the process runs at QoS user-interactive). "Clean" below means:
build in id order at 1 thread, search one query per call.

The five regimes separate two kinds of determinism:

- **Replay / execution determinism (`P0`, `P1`):** the same logical input built and searched
  the same way, or the same built index searched a different way. Drift here comes from
  unseeded randomness or from arithmetic that depends on thread count or call shape.
- **History invariance (`P2`, `P3`, `P4`):** the same logical set of vectors reached by a
  different history. Drift here comes from structures whose shape depends on insertion order,
  deletes, or partitioning (graphs, clusters, storage order).

| regime | pair compared | held fixed | changed |
|---|---|---|---|
| `P0` replay | clean vs clean, two processes | everything | the process (fresh PRNG state, fresh thread pools) |
| `P1t` threads | one snapshot, loaded and searched at 1 vs 4 threads | the built index | search thread count |
| `P1q` batch | first 256 queries, 256 single-query calls vs one native batch call, 1 thread | the built index, the thread count | call shape (Q = 1 vs Q = 256) |
| `P2` permutation | build in order `permutation(n, 1)` vs `permutation(n, 2)`, 1 thread | the vector set, ids | insertion order |
| `P3pre` churn | clean vs: clean build, delete 15% of ids (seed 3: 15,000 arXiv / 777 scifact), re-insert the same vectors under the same ids through the native insert | the final vector set, ids | history: delete + re-insert, before compaction |
| `P3post` churn | as `P3pre`, then native compaction | as `P3pre` | as `P3pre`, after compaction |
| `P4` shard-merge | clean vs: build two disjoint halves `A`, `B` (seed 4), search each for `k`, merge by `(score desc, id asc)` | the vector set, ids | partitioning into two indexes |

Native operations per engine:

| | build | delete | re-insert | compaction (`P3post`) |
|---|---|---|---|---|
| ultrafine | `upsert` | `delete` | `upsert` | `compact()` |
| FAISS | `add_with_ids` | `remove_ids` | `add_with_ids` | none: `remove_ids` shifts storage at delete time (N/A) |
| Qdrant Edge | `upsert_points` + `optimize()` per segment | `delete_points` (tombstones) | `upsert_points` | `optimize()` (vacuum) |
| PDX `IndexPDXIVF` | `build` (k-means) | `delete` (tombstones) | `append` under the deleted row id | `save` + `load`: `save` writes live rows only (see PDX below) |

`P1` snapshots: ultrafine `save` / `VerifiedStore.load(mmap=True)`, FAISS `write_index` /
`read_index`, Qdrant Edge flush + `EdgeShard.load(dir, config)` with `max_search_threads` 1 or 4.

## Results

arXiv 100k × 768, 1,000 queries, k = 10:

| engine | P0 | P1t | P1q | P2 | P3pre | P3post | P4 |
|---|---|---|---|---|---|---|---|
| ultrafine | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 |
| FAISS Flat FP32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 0.9961 | 1.0000 / 0.9990 | 1.0000 / 0.9990 | N/A | 1.0000 / 0.9990 |
| Qdrant Edge HNSW | 0.9999 / 0.9980 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9945 / 0.9540 | 0.9976 / 0.9790 | 0.9965 / 0.9720 | 0.9962 / 0.9700 |
| PDX `IndexPDXIVF` `nprobe=ALL` | 1.0000 / 1.0000 | N/A | N/A | 0.9967 / 0.9660 | 0.9999 / 0.9980 | 0.9999 / 0.9980 | 0.9971 / 0.9700 |

scifact 5,183 × 384, 300 queries, k = 10:

| engine | P0 | P1t | P1q | P2 | P3pre | P3post | P4 |
|---|---|---|---|---|---|---|---|
| ultrafine | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 / same hash | 1.0000 / 1.0000 |
| FAISS Flat FP32 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | N/A | 1.0000 / 1.0000 |
| Qdrant Edge HNSW | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9997 / 0.9967 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| PDX `IndexPDXIVF` `nprobe=ALL` | 1.0000 / 1.0000 | N/A | N/A | 0.9987 / 0.9867 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9983 / 0.9833 |

*Why `scifact` barely drifts:* At 5,183 docs, Qdrant's 4 segments hold ~1,300 points each, so
`hnsw_ef=128` searches a large enough fraction of every segment to behave almost exhaustively,
and `scifact` contains no sub-ULP near-duplicate cluster inside any query's top 10.

Notes on both runs:

- `P4` cut-off ties: 0 queries, for every engine on both datasets, had equal k-th and
  (k+1)-th merged scores. This counts ties at the cut-off only, not ties inside the top k.
- PDX build at `n_threads=4` vs `n_threads=1` (both `seed=42`): `1.0000 / 1.0000` on both
  datasets. This is a build-time replay check (`P0`), not query-time parallelism (`P1t`).
- PDX `seed=42` vs `seed=43`, arXiv 100k, otherwise identical builds: `0.9943 / 0.9460`.
- Every comparison against "clean" (`P3pre`, `P3post`, `P4`) includes that engine's `P0` replay
  drift. This matters for Qdrant only: its `P0` is below `1.0`.

## Takeaway

"Deterministic vector search" conflates two very different guarantees:

1. **Replay determinism (`P0`, `P1`):** Re-running the exact same event log with a pinned seed
   produces the same index and the same top-k. PDX achieves this with `seed=42` (even across
   1 and 4 build threads); fixed-point HNSW engines like Valori achieve this by sorting batch
   inserts and pinning the graph entry point.
2. **History / set invariance (`P2`, `P3`, `P4`):** Reaching the same logical set of vectors
   through a different insertion order, delete/re-insert churn, compaction, or sharding
   produces the exact same top-k.

The arXiv 100k table shows why the distinction matters in production:

- **Pinning a seed is not set invariance.** PDX replays identically (`P0 = 1.0000`), yet still
  changes rankings on 3.4% of queries under permutation (`P2`) and 3.0% under sharding (`P4`)—even
  with `nprobe=ALL`.
- **Approximate graphs carry history.** Qdrant Edge is completely reproducible once built
  (`P1t = P1q = 1.0000`), but ingestion order, churn, vacuum compaction, and sharding shift
  2.1%–4.6% of top-10 rankings.
- **Exact FP32 scans still leak storage order and BLAS kernels on near-duplicates.** FAISS Flat
  agrees on 999 of 1,000 queries and never drops a set member (`self_set@10 = 1.0000`), but a
  single near-duplicate cluster (#181) exposes both row-position tie-breaking (`P2`–`P4`) and
  a 3–8 ULP `Q=1` vs `Q=256` BLAS rounding shift (`P1q`).
- **Set invariance requires an integer contract + canonical tie-breaking.** `ultrafine` holds
  `1.0000 / 1.0000` across all seven cells (with matching `state_hash` on `P0`–`P3post`) because
  retrieval is a pure function of the committed `INT16` set ordered by `(exact_score desc, id asc)`.

## Reading the results

### ultrafine

`1.0 / 1.0` in every cell and equal state hashes in `P0` to `P3post`. The guarantee behind this
is narrower than "deterministic search": the top-k is exact relative to `INT16` brute force
over the stored codes, ordered by `(exact integer score desc, id asc)`. Each vector is
normalised in `f64` and quantized on its own (`round_ties_even(x / ‖x‖ · 32767)`),
so the stored codes—and therefore the answer—do not depend on order, thread count, call shape,
deletes, compaction, or partitioning.

The result is not the f32 cosine ranking: `f32` → `INT16` quantization at ingest can order
two documents differently from FAISS. On query 181, `ultrafine` is not resolving the 6.6 × 10⁻⁸
`f64` gap better than `f32` (`INT16`'s coordinate step is ≈ 3.05 × 10⁻⁵, far
coarser than `f32`); rather, those near-duplicates collapse onto exact integer ties and are
ordered canonically by `id asc` instead of storage position or batch kernel. The suite does not
pit engines against each other.

### FAISS Flat FP32

The same set of ids in every cell (`self_set@10 = 1.0`). All order differences come from one
arXiv query of 1,000 (query 181); `scifact` shows none. Query 181's top 10 is one document
followed by nine near-duplicates: three byte-identical rows plus six that differ by at most
6.7 × 10⁻⁸ per coordinate. Their `f64` scores span 6.6 × 10⁻⁸, about one
`f32` step at 0.877, so in `f32` they fall into two groups of equal scores.

- `P2`, `P3pre`, `P4`: each document's score bits are identical on both sides; only the order
  inside a group of equal scores changes. FAISS has no canonical tie-break rule: it returns
  equal scores in an order that leaks internal storage position (already shown without
  `merge_topk` in `P2` and `P3pre`, so no stateless shard merger in `P4` can guarantee
  agreement with a single-shard FAISS index). This is tie-breaking, not arithmetic drift.
- `P1q`: the same document gets different score bits from a single-query call and from one
  256-query call (3 ULP on the top hit, up to 8 ULP on the near-duplicates), which reorders
  them. This is arithmetic drift between two reduction paths. Neither path is correctly rounded
  on these documents (the `f64` scores round to `3f6066da` / `3f6066db`; single-query returns
  `3f6066dc` / `3f6066dd`, batch `3f6066e1`–`3f6066e4`).
- `P1t` (1 vs 4 threads) shows no drift on either dataset.

FAISS Flat is exact at `f32` resolution. Any engine that ranks by `f32` scores has to order
documents whose true scores differ by less than one `f32` step somehow; FAISS's order depends
on storage position and call shape, which is what `P1q`, `P2`, `P3`, and `P4` detect.

### Qdrant Edge HNSW

- `P1t` and `P1q`: `1.0` on both datasets. Searching one built graph is reproducible across
  search thread counts and between `query` and `query_batch`.
- `P0`: 2 of 1,000 arXiv queries change between two builds of the same input in the same order at
  1 indexing thread: one only in order, the other in 1 of its 10 ids. Edge 0.9.0 exposes no seed for graph construction
  (`HnswIndexConfig` takes `m`, `ef_construct`, `full_scan_threshold`, `max_indexing_threads`,
  storage options). The cause was not traced.
- `P2`, `P3`, `P4`: set agreement `0.9945`–`0.9976` on arXiv (`0.9997` on `scifact` `P2`, `1.0`
  elsewhere); order agreement `0.954`–`0.979` on arXiv. An HNSW graph depends on insertion order
  and on which points were present when each edge was chosen, so a different history gives a
  different graph and, for some queries, a different approximate top-k. This is how proximity
  graphs work, not a defect, and the drift is mostly in order: on average fewer than 0.06 of 10
  ids change. These cells measure agreement with another build, not recall: no cell says which
  build was closer to the exact answer. `hnsw_ef` was not tuned.
- We had even worse results when forcing HNSW onto small segments: on `scifact` (about 1,300 points each, which Qdrant's
  defaults would scan), one of eleven `P3pre` runs gave `0.7797 / 0.1033`. After the delete, HNSW search returned none of
  one segment's untouched documents; `optimize()` restored them. The table shows the other ten runs.

### PDX `IndexPDXIVF`, `nprobe = ALL`

- `P0`: `1.0` on both datasets. Replay is exact because the seed is fixed. `pdxearch` 0.5's
  `IndexPDXIVF` defaults to `seed=42` (a build without the argument matched `seed=42` exactly);
  the suite passes `seed=42` explicitly. A different seed gives a different index: `seed=42` vs
  `seed=43` scored `0.9943 / 0.9460` on arXiv, about the size of the `P2` drift. Pass the seed
  explicitly to get reproducible builds; do not rely on the default staying 42.
- `P1t` and `P1q`: `N/A`, not passed. `pdxearch` 0.5's `IndexPDXIVF.search()` accepts one 1-D
  query and no thread parameter (`n_threads` is build-only), so there is no query-time thread
  switch (`P1t`) and no native batch call (`P1q`) to test. This describes that Python binding,
  not the PDX C++ library. As a separate build-time check (both with `seed=42`), building at 4
  threads vs 1 thread produced identical results (`1.0000 / 1.0000`) on both `scifact` and
  arXiv 100k.
- `P2`, `P4`: `0.997 / 0.966` and `0.997 / 0.970` on arXiv. A different insertion order or a
  half of the corpus gives k-means different input, hence different clusters. Even with every
  cluster scanned, results differ for some queries; this is consistent with ADSampling's
  dimension pruning depending on the clusters and their visit order. Not traced further.
- `P3`: `0.9999 / 0.9980` on arXiv (2 of 1,000 queries), `1.0` on `scifact`. Tombstone delete
  + `append` mostly preserves the clean build's clusters (unlike a full rebuild in `P2`/`P4`).
  `P3post`'s `save` / `load` is a real compaction: in a separate delete-only probe on `scifact`
  (deleting 777 of 5,183 rows without re-insert), saving shrinks the file from 8,204,323 to
  7,006,199 bytes (1,542 bytes per deleted row; an `f32` row is 1,536), saving the reloaded
  index gives the same 7,006,199 bytes, and after reload `delete()` returns `False` for a
  deleted id and `True` for a live one. The reloaded index holds only live rows and returns
  the same top-10 for all 300 queries; because clusters are not rebuilt, `P3post` adds no drift
  beyond `P3pre`.

## Failure conditions

The suite stops (non-zero exit) on:

- a run that returns a row without exactly `k` distinct ids, or whose scores increase along a
  row;
- fewer distinct queries than a regime needs (`P1q` needs 256; queries are never repeated);
- a Qdrant build in which HNSW does not cover every point or the segment count is not 4;
- any `ultrafine` cell other than `1.0 / 1.0`, or unequal `ultrafine` state hashes. This is
  the only cell-level failure, because `1.0` is what `ultrafine`'s contract promises.

Cells below `1.0` for FAISS, Qdrant Edge, and PDX are recorded as measurements, not failures.
The suite does not assume these engines promise the invariances tested. The drift in the table below
follows from how each engine works. The cause of the one bad `scifact` `P3pre` run was not traced:

| engine | drifts when | does not drift when (in these runs) |
|---|---|---|
| FAISS Flat FP32 | documents' scores differ by less than one `f32` step and either storage order (`P2`, `P3`, `P4`) or call shape (`P1q`) changes | thread count changes; no near-ties in the top k |
| Qdrant Edge HNSW | the graph is rebuilt, including a same-order rebuild (`P0`, `P2`, `P3`, `P4`) | the same graph is searched with other thread counts or as a batch |
| PDX `IndexPDXIVF` | k-means input changes (`P2`, `P4`), the seed changes, or (rarely: 2/1,000 on arXiv) churn mutates slots (`P3`) | the same seed and input are rebuilt at 1 or 4 build threads; compaction by `save` / `load` adds no drift beyond `P3pre` |

`N/A` cells are not passes: FAISS `P3post` (no separate compaction), PDX `P1t` and `P1q`
(`IndexPDXIVF.search()` has no thread parameter and no batch form).

## Limitations

- One machine (Apple M5, macOS), two runs per cell, eleven for Qdrant Edge on `scifact`. Linux
  `x86_64` and `aarch64` were not run, and their numbers may differ.
- Two datasets, k = 10 only. Corpora with more near-duplicates, larger graphs, or a smaller
  `hnsw_ef` were not measured.
- 1 and 4 threads only.
- Self-agreement only: no ground truth, no recall, no cross-engine comparison.

## Reproduce

```sh
bench/.venv/bin/python bench/test_invariance.py --dataset arxiv768_1m --limit 100000 -k 10 \
    --out target/invariance/arxiv768_1m-100k-k10 --sides
bench/.venv/bin/python bench/test_invariance.py --dataset scifact -k 10 \
    --out target/invariance/scifact-k10 --sides
```

`--sides` also writes every run's per-query ids and scores (`<out>.sides.json`), which the
FAISS query-181 analysis above used.
