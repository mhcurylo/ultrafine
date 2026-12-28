# File map

The path column is written from the group's root, given above each table. An entry `name :N` is line N of the file in its row. Line numbers are those of the sources at `5afa49d`.

- Core: a maintainer must understand it to change behaviour safely.
- Seam: it translates, wires or stores; read it when you touch that edge.
- Black box: trust its oracle, named in the row, and read it only to change it.

Files that only declare modules are grouped, as are the per-ISA files of one kernel.

## `rust/src/`

| Path | Job owned | Key entry point | Tier |
|---|---|---|---|
| `lib.rs` | Public exports, determinism contract | exports :131 | Core |
| `quant.rs` | Float to `i16` codes and Q20 norm | `prepare_unit_f64_padded` :166 | Core |
| `threads.rs` | Thread budgets, no fan-out under locks | `ThreadBudget::run` :169 | Core |
| `ttl.rs` | Clocks, expiry index and its layers | `ExpiryLayers` :243 | Core |
| `threshold.rs` | Exact comparison of a key with an `f64` threshold | `cosine_at_least` :99 | Core |
| `payload.rs` | `payloads.bin` frames, spans, changed slots | `PayloadStore` :115 | Seam |
| `record_payload.rs` | JSON-object payload type and limits | `validate_payload` :23 | Seam |
| `record_id.rs` | 128-bit ids, ids from names | `RecordId::from_name` :45 | Seam |
| `rrf.rs` | Exact reciprocal rank fusion | `rrf_fuse` :72 | Black box: `lean/Ultrafine/Guard/Rrf.lean` |
| `types.rs` | `S_REF`, `Metric`, `TiePolicy` | `Metric` :19 | Seam |
| `error.rs` | Error enum | `UltrafineError` :12 | Seam |
| `util/bitset.rs` | Chunked copy-on-write bitset | `ChunkedBitset` :12 | Seam |
| `util/cow_vec.rs` | Chunked copy-on-write vector and map | `ChunkedVec` :28 | Seam |
| `store/mod.rs` | Handle, its locks and their order | `VerifiedStore` :51 | Core |
| `store/version.rs` | Pin a version, write protocol, publish | `mutate` :272 | Core |
| `store/inner.rs` | One version's state; apply, checkpoint, compact | `StoreInner` :48 | Core |
| `store/write.rs` | Public writes: validate, plan, apply | `write_records` :154 | Core |
| `store/lifecycle.rs` | Checkpoint, folds, compact, save, backup, close | `checkpoint` :146 | Core |
| `store/chunks.rs` | Delta chunks, merge rule, disk fold, load | `chunk_plan` :132 | Core |
| `store/open.rs` | Open sequence and WAL replay | `open_locked` :123 | Core |
| `store/search.rs` | Candidates, id tie-break, exact scores, hits | `ranked_in` :482 | Core |
| `store/query.rs` | Dense, sparse, hybrid, batch and MMR search | `Searches` :93 | Core |
| `store/vectors.rs` | Main and Delta parts of the engine index | `Vectors::search` :387 | Core |
| `store/ids.rs` | Id to slot, Main and Delta, lazy build | `LazyIds` :293 | Core |
| `store/view.rs` | Snapshots; the read API shared with the store | `StoreView` :335 | Core |
| `store/options.rs` | Builder and the open variants | `open_or_create` :339 | Seam |
| `store/read.rs` | Get, list, count, state hash | `Reads` :13 | Seam |
| `store/admin.rs` | Info, metadata, verify, scrub, stats | `verify` :130 | Seam |
| `store/integrity.rs` | Offline checks of a directory | `verify_dir_unlocked` :100 | Seam |
| `store/maintenance.rs` | Retry policy of failed maintenance | `after_write` :134 | Seam |
| `store/manager.rs` | Many named stores in one directory | `StoreManager` :57 | Seam |
| `store/persist.rs` | Write and read one segment directory | `read_segment` :60 | Seam |
| `store/state_hash.rs` | BLAKE3 of the logical state | `StateHasher` :15 | Seam |
| `store/types.rs` | Records, options, reports | `SearchOptions` :223 | Seam |
| `engine/mod.rs` | Internal index type, limits, rounding up | `VerifiedIndex` :112 | Core |
| `engine/query.rs` | Quantized query and its error bounds | `prepare_query` :92 | Core |
| `engine/scan.rs` | Pass 1: masks, tiles, cutoff, fan-out | `scan_segments` :373 | Core |
| `engine/certify.rs` | Sure, boundary, pruned; streaming cutoff | `StreamingTopK` :189 | Core |
| `engine/finish.rs` | Refinement, pass 2, certificate | `finish_segments` :29 | Core |
| `engine/metric.rs` | Exact keys and interval maps per metric | `IntMap` :276 | Core |
| `engine/segments.rs` | One search over several parts | `search_segments` :58 | Seam |
| `engine/rows.rs` | Row codes and error norms in RAM | `QuantRows` :39 | Core |
| `engine/exact.rs` | `i16` rows, mapped or owned; prefetch | `ExactStore` :214 | Seam |
| `engine/ufv.rs` | `index.ufv` format | `load_checked` :439 | Seam |
| `engine/build.rs` | Build and append from `i16` rows | `push_i16_batch` :43 | Seam |
| `engine/compact.rs` | Gather live rows into a new index | `gather_to_dir` :140 | Seam |
| `engine/mmr.rs` | Greedy MMR selection | `mmr_select` :9 | Seam |
| `engine/api.rs` | Helpers for this crate's tests and benches only | `search_segments_f32` :210 | Seam |
| `disk/manifest.rs` | Manifest, staging and commit, orphan cleanup | `Staging` :256 | Core |
| `disk/durable.rs` | Every sync and rename, fault injection | `sync_all` :178 | Core |
| `disk/config.rs` | Store and fsync settings | `FsyncPolicy` :16 | Seam |
| `disk/segment.rs` | `segment.bin` format | `Segment` :45 | Seam |
| `disk/checksum.rs` | `checksums.bin`, block CRCs | `check_blocks` :493 | Seam |
| `disk/wal/writer.rs` | Append one call in one write | `append_batch` :159 | Core |
| `disk/wal/replay.rs` | Scan, torn tail, damage proof, rewrite at open | `scan_wal` :116 | Core |
| `disk/wal/sync.rs` | Shared syncs and poisoning | `wait_durable` :125 | Core |
| `disk/wal/lock.rs` | Directory lock | `DirLock` :10 | Seam |
| `disk/wal/frame.rs` | WAL frame format | `WalOp` :61 | Seam |
| `filter/expr.rs` | Filter language, matching one payload | `FilterExpr::matches` :366 | Core |
| `filter/value.rs` | Filter literal type | `FilterValue` :19 | Seam |
| `filter/index/layers.rs` | Main, frozen and active index layers | `MetaLayers` :123 | Core |
| `filter/index/eval.rs` | Definite and uncertain slots of a filter | `EvalPlan` :21 | Core |
| `filter/index/field.rs` | One field's index, choice of access path | `MetadataIndex` :623 | Seam |
| `filter/index/keyword.rs` | Keyword to slot sets | `KeywordKeys` :99 | Black box: `rust/src/filter/index/tests.rs` |
| `filter/index/ordered.rs` | Ordered keys for ranges | `SortedKeys` :174 | Black box: `rust/src/filter/index/tests.rs` |
| `sparse/layers.rs` | Sparse Main and Delta, exact dots | `SparseLayers` :31 | Core |
| `sparse/index.rs` | Postings, forward rows, `sparse.bin` | `SparseIndex` :125 | Black box: `rust/src/sparse/tests.rs` |
| `sparse/topk.rs` | Sparse top-k with ties | `collect_top_k` :66 | Seam |
| `sparse/vector.rs` | Sparse vector type, weight rounding | `quantize_weights` :101 | Seam |
| `simd/mod.rs` | CPU tier detection | `SimdTier::detect` :85 | Seam |
| `simd/rows/mod.rs` | Code layout, `i8 x u8` kernel dispatch | `RowCodes` :230 | Seam |
| `simd/rows/{avx2,avx512,neon,scalar}.rs` | Pass 1 kernels | `values` `simd/rows/scalar.rs:30` | Black box: `rust/tests/simd_parity.rs` |
| `simd/quantize/mod.rs` | Rounding constants, dispatch | `MAX_STEP` :25 | Seam |
| `simd/quantize/{avx2,avx512,neon,scalar}.rs` | Quantization kernels | `quantize_block` `simd/quantize/scalar.rs:8` | Black box: `rust/src/simd/quantize/tests.rs` |
| `simd/dot/mod.rs` | `i16 x i16` dot dispatch | `dot_i16_i16` :28 | Seam |
| `simd/dot/{avx2,avx512,neon,scalar}.rs` | `i16` dot kernels | `simd/dot/scalar.rs:5` | Black box: `rust/tests/simd_parity.rs` |
| `{disk,disk/wal,filter,filter/index,sparse,util}/mod.rs` | Module declarations | `sparse/mod.rs:20` | Seam |

## `python/src/`

| Path | Job owned | Key entry point | Tier |
|---|---|---|---|
| `lib.rs` | Module, exit hook, `rrf_fuse` | `_native` :88 | Seam |
| `store.rs` | `VerifiedStore` binding: open, writes, maintenance | `PyVerifiedStore` :64 | Core |
| `reads.rs` | Reads and searches of store and view | `read_methods!` :23 | Core |
| `errors.rs` | GIL release, panic catch, exception types | `detach_checked` :137 | Core |
| `convert.rs` | Arrays, filters, payloads into Rust | `extract_vectors_2d` :445 | Seam |
| `to_py.rs` | Results into Python objects | `search_result_to_py` :80 | Seam |
| `ids.rs` | Accepted and returned id types | `PyId` :11 | Seam |
| `certificate.rs` | `SearchCertificate` class | `PySearchCertificate` :9 | Seam |
| `results.rs` | Named result tuples | `named_tuple!` :8 | Seam |

## `python/ultrafine_vec/`

| Path | Job owned | Key entry point | Tier |
|---|---|---|---|
| `__init__.py` | Public names | `__all__` :82 | Seam |
| `_native.pyi` | Types and docs of the native module | `VerifiedStore` :187 | Seam |
| `types.py` | Typed dictionaries of filters and records | `CompareFilter` :98 | Seam |
| `texts.py` | Store from texts and an embedder | `store_from_texts` :14 | Seam |
| `__main__.py` | Command line `inspect` | `main` :103 | Seam |
| `integrations/langchain.py` | LangChain vector store | `UltrafineVectorStore` :56 | Seam |
| `integrations/llamaindex.py` | LlamaIndex vector store | class :98 | Seam |
| `integrations/mem0.py` | mem0 vector store | class :171 | Seam |
| `integrations/_ids.py` | String id to `RecordId` and back | `to_record_id` :31 | Seam |
| `integrations/_kwargs.py`, `integrations/__init__.py` | Refuse unknown keyword arguments | `integrations/_kwargs.py:8` | Seam |

## `lean/`

The oracle of every black box here is the Lean kernel; `lean/AllAxiomsCheck.lean:9` fails on any axiom.

| Path | Job owned | Key entry point | Tier |
|---|---|---|---|
| `Ultrafine/Spec.lean` | Index and trust boundary, start here | trust boundary :44 | Core |
| `Ultrafine/Spec/Basic.lean` | List predicates | `sorted_unique` :79 | Core |
| `Ultrafine/Spec/Interval.lean` | Score intervals and their order | `interval_order_sound` :102 | Core |
| `Ultrafine/Spec/Dot.lean` | Error bounds of quantized dots | `dot_l2_enclosure_both` :176 | Core |
| `Ultrafine/Spec/TopK.lean` | Sure, boundary, pruned, ties | `topk_pruned_sound` :254 | Core |
| `Ultrafine/Spec/Metric.lean` | Dot, L2 and hybrid keys | `l2_key_orders_by_distance` :428 | Core |
| `Ultrafine/Spec/Streaming.lean` | Scan in pieces, skips | `streaming_certificate` :170 | Core |
| `Ultrafine/Spec/Exact.lean` | Search equals brute force | `cosine_search_exact` :263 | Core |
| `Ultrafine/Spec/Layout.lean` | Main and Delta, folds, layered filters | `layout_fold` :244 | Core |
| `Ultrafine/Spec/Wal.lean` | Replay, checkpoint, compaction | `wal_crash_prefix` :145 | Core |
| `Ultrafine/Spec/Calls.lean` | Whole calls survive a cut | `calls_durable_survive` :87 | Core |
| `Ultrafine/Spec/Ttl.lean` | Expiry and purge | `wal_purge_sound` :76 | Core |
| `Ultrafine/Spec/Rrf.lean` | Rank fusion order and overflow | `rrf_no_overflow` :118 | Core |
| `Main.lean` | `ultrafine-guard`, compared with Rust | `main` :1199 | Seam |
| `AxiomCheck.lean`, `AllAxiomsCheck.lean` | Axiom audits | `lean/AllAxiomsCheck.lean:9` | Seam |
| `lakefile.lean`, `Ultrafine.lean`, `Ultrafine/{Arith,Guard,Wal}.lean`, `Blur.lean` | Build and import lists | `lean/Ultrafine.lean:1` | Seam |
| `Ultrafine/Guard/Interval.lean` | Interval order proofs | `intervalLt_intervalOrder` :100 | Black box |
| `Ultrafine/Guard/Dot.lean` | Per-block error proofs | `trackedDotBoth_sound` :165 | Black box |
| `Ultrafine/Guard/Vertical.lean` | Two-sided bound, shifted codes | `trackedDotBothL2_sound` :129 | Black box |
| `Ultrafine/Guard/Wrap.lean` | 32-bit wrap | `wrapAcc_exact` :139 | Black box |
| `Ultrafine/Guard/TopK.lean` | Cauchy-Schwarz, trichotomy | `certifyTopK_pruned_sound` :812 | Black box |
| `Ultrafine/Guard/TieClass.lean` | Ties at place `k` | `tie_class_survives` :35 | Black box |
| `Ultrafine/Guard/Shift.lean` | Division by a power of two | `shift_encloses` :97 | Black box |
| `Ultrafine/Guard/Metric.lean` | Metric interval maps | `l2_map_encloses` :69 | Black box |
| `Ultrafine/Guard/MetricCheck.lean` | Decidable checks of maps and block skips | `block_skip_implies_skip` :247 | Black box |
| `Ultrafine/Guard/Keys.lean` | L2 key is distance, ranges | `l2_key_order` :64 | Black box |
| `Ultrafine/Guard/Streaming.lean` | Piecewise scan equals the whole | `streaming_eq_certify` :1129 | Black box |
| `Ultrafine/Guard/Segments.lean` | Top-k over parts | `scanParts` :49 | Black box |
| `Ultrafine/Guard/Layers.lean` | Layered filter plans | `layeredPlan3_sound` :212 | Black box |
| `Ultrafine/Guard/Sorted.lean` | A sorted list is unique | `sortedBy_ext` :17 | Black box |
| `Ultrafine/Guard/Exact.lean` | Ranking and partition | `certify_partition` :652 | Black box |
| `Ultrafine/Guard/Search.lean` | Stages combined | `Staged.certifies` :97 | Black box |
| `Ultrafine/Guard/SearchCheck.lean` | Checked whole search | `searchRun_exact` :222 | Black box |
| `Ultrafine/Guard/Tight.lean` | Every value in an interval is possible | `map_contains` :30 | Black box |
| `Ultrafine/Guard/Rrf.lean` | Fraction order | `before_total` :99 | Black box |
| `Ultrafine/Wal/Model.lean` | Store as a list of slots | `crash_prefix_sound` :407 | Black box |
| `Ultrafine/Wal/Delta.lean` | Chunks and folds | `delta_chunks_sound` :188 | Black box |
| `Ultrafine/Wal/Calls.lean` | Call-end frames | `torn_call_dropped` :101 | Black box |
| `Ultrafine/Wal/Live.lean` | One live slot per id | `oneLive_replay` :86 | Black box |
| `Ultrafine/Wal/Ranking.lean` | Ranking depends on state only | `ranking_of_equiv` :129 | Black box |
| `Ultrafine/Arith/{Nat,Int}.lean` | Arithmetic glue without axioms | `lean/Ultrafine/Arith/Int.lean:38` | Black box |
| `Blur/Core.lean` | Order of finite resolution, the project's first idea | `blurLt` :26 | Core |
| `Blur/Semiorder.lean` | It is a semiorder | `blurLt_semiorder` :46 | Core |
| `Blur/PhaseTransition.lean` | When "indistinguishable" is transitive | `indiff_trans_threshold` :152 | Core |
| `Blur/DyadicAdd.lean` | Rounded addition is not associative | `dyadicAdd_not_assoc` :197 | Core |

No engine proof imports `Blur` (`lean/lakefile.lean:12`).
