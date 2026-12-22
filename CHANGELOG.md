# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

A breaking release. The Rust and Python APIs are stricter, writes are logged by default, and record ids are numbers or UUIDs. Stores from earlier releases must be migrated or rebuilt: see Upgrade below.

### Fixed
Search results:
- L2 distance thresholds kept the wrong records. `score_threshold` with `threshold_on_raw` kept records farther than the threshold, and could return nothing for a small `k`. It keeps records within the distance. LangChain's `score_threshold` on L2 stores had the same bug.
- A hit could fail a threshold equal to its own score; about half did. A hit is kept exactly when its reported score meets the threshold.
- Cosine scores that differed only slightly were reported as equal. Ranking was already exact.
- A filter with an unknown key ignored that key, so it could match too much. It is an error.
- Rust `search_mmr` ignored `score_threshold`, `threshold_on_raw` and `dedup_by_doc_id`.
- Rust: a NaN or infinite number in a filter became `null` and matched null fields. It is an error, as in Python.
- A NaN or infinite `score_threshold` was accepted. It is an error.
- `search_hybrid` could report a `dense_score` slightly above 1.
- The `sigma` of a certificate, and the counts that depend on it, could differ between runs of the same Dot, L2 or hybrid search on several threads. They are the same for any number of threads. Hits were always the same.

- `search_batch` with one filter per query read the clock once per group of equal filters, so a record that expired during the call could be in some results and not in others. One call uses one instant.
- The `k` of a certificate was the requested `k` when there were no candidates. It is 0, capped at the number of candidates like every other certificate's.

Data safety:
- `VerifiedIndex.save` into the directory whose `exact_i16.bin` the index maps wrote no vectors if another build had replaced that file, which paired the index with the other build's vectors. It writes its own.
- Building an empty `VerifiedIndex` over a vector file that a live index maps shortened that file, and the next search of the live index crashed the process. The file is replaced instead.
- Writes after `load(...)`, or to a Python `VerifiedStore` with a directory, were lost on close or crash unless you saved. They are logged by default.
- Creating a store in a directory that already held one started an empty store over it. It fails.
- When several threads or processes created a store in one directory at the same time, one could start an empty store over records that another had already stored. The directory is locked before it is checked. `create` on a store that another handle holds fails with `StoreLocked`.
- `backup` could overwrite a store that another process created in the destination at the same moment. It locks the destination and checks again that it is empty.
- `StoreManager.delete_collection` could delete the directory while another process had just opened it. It fails with `StoreLocked` and deletes nothing.
- Opening a store with the wrong `dim` or `metric` ignored the mismatch. It fails.
- `rig-ultrafine`: when replacing a document failed, for example on a vector of the wrong size, the old document was already deleted. It is kept, and searches no longer see a moment without it.
- `rig-ultrafine`: two documents with the same id in one insert could be stored as a mix of both. The last one is stored.
- `rig-ultrafine`: inserting a document with an integer `id` again added a copy. It replaces the document, as with a string `id`. Any other `id`, such as `7.5` or a list, is refused; a missing or null one still gets a random id.
- `StoreManager` accepted collection names such as `""` or `"../x"`: it could write outside its directory, and `delete_collection("")` deleted the whole directory. Such names are refused. Two collections with the same internal name no longer overwrite each other, and creating an existing collection with another `dim` or `metric` fails.
- A damaged `index.ufv` could load through `VerifiedIndex.load` and then return wrong results. The file carries a CRC32, and loading a damaged or truncated one fails. `exact_i16.bin` is still checked for its length only.
- Damage in the middle of a write-ahead log dropped every later write, even synced ones, and opening the store then deleted them from disk. Such a store is refused with `CorruptWal` (Python `CorruptIndexError`) and its files are left alone, and `verify` reports the log as corrupt. The error names the last sequence number that can be recovered with `open_readonly(path, at_seq=n).backup(new_path)`. Damage to the last synced writes still reads as a crash if nothing was written after them.
- A compaction or checkpoint that failed, for example on a full disk, blocked every later read and write until the store was reopened, although nothing had changed. The store stays usable and the call can be repeated. Only a failure that may leave memory and disk different still blocks it, such as a failed write to the log.
- A write returned an error when the compaction or checkpoint it triggered failed, although the write itself was stored. Repeating it could store records twice. It succeeds, `stats()` reports the failure as `maintenance_error`, and later writes try again at growing intervals.
- After a power loss during a checkpoint, `manifest.json` could name files that were missing, on file systems that reorder such changes. The new files are synced into the directory first. The directory entry of a new store is synced too.
- A record of 4 GiB or more was logged with a wrong length, which ended the log there. It is refused; with `durability="manual"`, at the checkpoint instead of the write.
- Closing a store from another thread while a checkpoint merged its files could change the directory after its lock was released, and that checkpoint could return an I/O error although it was written. `close` cancels the merge and waits until its files are gone.
- `StoreManager.delete_collection` during such a merge could fail with half the directory deleted, and the manager could then not open any collection of that base directory.
- `open_readonly` or `verify_dir` that waited while the store was deleted and created again could open the new store beside its writer. It fails with `StoreLocked`.
- `verify` and `scrub` on a closed store read the directory without its lock, and could report damage while another handle compacted it. They fail with `StoreClosed` (Python `StoreClosedError`), as `backup` does.
- Rust reads returned an empty payload or nothing for damaged data. They return an error.
- After a filter on an unindexed key failed on a damaged payload, later searches with that filter silently missed records. Each of them fails until the payload is replaced.
- Payloads that were not JSON objects were accepted. They are refused. The same holds for `rig-ultrafine` documents, such as a plain `String`.
- A payload nested more than 127 levels deep was accepted, but the store could not be opened again, or the record could not be read after a checkpoint. A payload may nest at most 64 objects and arrays, itself included (Rust `MAX_PAYLOAD_DEPTH`); a deeper one is refused with `InvalidParameter` (Python `UltrafineValueError`). In Python, a list that contains itself is refused the same way instead of crashing the process.
- Python (LangChain): a metadata entry named `"__ultrafine_page_content__"` was silently overwritten by the document text. `add_documents` and `add_texts` raise `ValueError`, as for `"__ultrafine_id__"`.
- `ultrafine-migrate`: records with `expires_at_ms == 0` in a `0.2.x` or `0.3.x` store were hidden from the source reader and silently dropped. Migration refuses such a store instead of dropping records.

Crashes and errors:
- A string that looks like a date with a non-ASCII UTC offset, such as `"2024-01-01T00:00+aéb"`, panicked in a filter or in the payload of an indexed key. It is compared as an ordinary string.
- A string repeated in one array, such as `{"tags": ["a", "a"]}`, under a keyword payload index made a later delete or overwrite of that record panic. The store could then not be opened again.
- An empty store with a dimension whose `index.ufv` was missing opened, and the next search or write panicked. It is refused with `CorruptIndex`.
- A `manifest.json` or log with sequence or generation numbers near the 64-bit limit wrapped them to 0: writes were accepted and the store could not be opened again. It is refused, or the write is, with `CorruptWal` or `CorruptIndex`.
- A store whose index file held out-of-range error bounds under valid checksums panicked during a search. It is refused when opened.
- Sparse search was slow when very many records tied at the `k`-th score. With a million ties and `k=1000` it takes about 6 ms instead of 26 ms, or instead of 257 ms when higher scores came last (M-series Mac).
- Rust: large `upsert` calls (256 records or more) made from tasks of the rayon pool that the store uses could wait for each other forever. A store does no parallel work while it holds its write lock: batches are quantized before it, and a compaction runs on the calling thread.
- `VerifiedIndex` compaction panicked on an invalid or repeated row number, and `StoreManager` after a panic in another thread.
- Writes made while searches or a checkpoint run could stop all other writes for seconds: merging many small in-memory parts quantized the same rows again and again. Each row is quantized at most once per merge.
- Batched-sync settings were ignored without `fsync_policy="batched"` (Python), and a batch size of 0 was accepted (Rust). Both are errors.
- Python: a two-dimensional array in Fortran order, such as `matrix.T`, was read in the wrong order, so other vectors were stored or searched. It raises `UltrafineValueError`: use `np.ascontiguousarray`.
- Python: `VerifiedIndex` read borrowed NumPy arrays and masks after releasing the GIL, so mutating them from another thread could race with building or searching an index. It copies them while holding the GIL; `VerifiedIndex.from_numpy` copies and quantizes in tile-aligned ~12 MiB row chunks instead of duplicating the full input matrix.
- Python: `bytes`, `bytearray` and `memoryview` in a payload, filter or nested numeric argument were treated as sequences of integers. They raise `TypeError`.
- Python: `True` and `False` were accepted as numbers, including inside vectors, sparse tuples, weights and cursors. They raise `TypeError`.
- Python: arrays of integers, bools or `float16` were converted as vectors. They raise `TypeError`: use `astype(np.float32)`.
- Python: `VerifiedStore(...)` without `path` ignored `durability`, `mmap`, `fsync_*` and `wal_*`. It raises `UltrafineValueError`.
- Python: out-of-range numbers raise `UltrafineValueError` instead of `OverflowError`.
- Python: payloads can be any mapping, and columns such as `payloads` any sequence, as the types promised.
- Python (mem0): `search_batch` failed with `ValueError` on a NumPy array of query vectors, and a filter with two aliases for the same logical operator (such as `AND` and `$and`) silently dropped one. `search_batch` accepts NumPy arrays, and duplicate operator aliases raise `ValueError`.
- A dimension above `MAX_DIM` (`16_777_216`) could overflow when rounded to the block size or truncate in a 32-bit index header, and an empty memory-mapped store allocated a full chunk buffer for its dimension. Dimensions above `MAX_DIM` are refused with `InvalidDim` (Python `UltrafineValueError`).
- `rig-ultrafine`: two or more concurrent queries with an empty vector failed with a closed coalescer channel instead of matching a single query.
- `ultrafine-migrate`: migrating a store whose `cluster_key` payload index had been dropped failed when setting the cluster key on the destination. The dropped cluster key is skipped.

### Changed
- Record ids are integers or UUIDs instead of strings, which takes less memory. `record_id_from_name(name)` (Rust `RecordId::from_name`) turns any string into an id. The LangChain, LlamaIndex and mem0 adapters still take and return any string.
- Equal scores are ordered by id as a number, not as text: 9 comes before 10.
- Stores use a new on-disk format. Older stores are refused with `UnsupportedFormat` (Python `UnsupportedFormatError`) and left untouched. Saved `VerifiedIndex` directories are refused as well, with `CorruptIndex` (`CorruptIndexError`).
- `durability="wal"` or `"manual"` (Rust `Durability`) replaces `auto_persist`. `mmap` is on by default.
- Python types: list and scrub cursors are their own types, and `list_page(with_vectors=True)` returns `ListPageWithVectors`, whose arrays are never `None`. Lists of NumPy vectors are accepted. All types are checked with mypy, Pyright, ty and Pyrefly.
- Python: options are keyword-only, also in the mem0 adapter, and the directory comes first and is called `path`.
- Python: searches return named results that still unpack as `hits, certificate`.
- The `payload` of a search hit is optional: `dict | None` in Python, `Option<Payload>` in Rust. It is `None` only for a search with `with_payload=False`. `get`, `get_many` and `list` always return a payload.
- Python: option names must match exactly: `metric="ip"` and `" COSINE "` are errors. Use `"dot"` and `"cosine"`. The mem0 adapter still takes `euclidean` and `inner_product`.
- Python: `update()` with neither `vector` nor `payload` is an error.
- Rust: a payload is a `Payload`, a JSON object by type. Build one with `payload!({"a": 1})`, from a `serde_json::Map`, or with `Payload::try_from(value)`. Indexing a missing key gives `null`, as with `serde_json::Value`. A NaN or infinite number inside `payload!` or `json!` still becomes `null`: `serde_json` converts it before this crate sees it.
- Rust: `update` takes a vector and a payload; `update_vector` and `update_payload` change one of them.
- Rust: `with_ties` takes a `TiePolicy` (`Cut`, `IncludeAll`, `IncludeUpTo(n)`), and `search_mmr` takes `MmrSearchOptions`.
- Rust: `ThreadBudget::Pool` holds a `ThreadPool` of this crate instead of rayon's, so a budget no longer takes a pool that you built, and the fields of `ListCursor` and `ScrubCursor` are private. Both convert to and from tuples of integers.
- Rust: `VerifiedStore::options()` replaces the separate constructors and `StoreConfig`. Reads return `Result`. `f32` and `f64` share one set of methods. Sparse and hybrid search have their own option types.
- Rust: most public structs and enums are `#[non_exhaustive]`, so later releases can add fields without breaking code.
- `score` and `raw_score` change in their last digits. `state_hash` changes for every store.

### Added
- Python: filters can be plain dicts. Type checkers catch a wrong `op`, key or value (`FilterDict`).
- Python: every type in the signatures can be imported from `ultrafine_vec`, `help()` shows the documentation, and paths can be `pathlib.Path`.
- Python: `search_batch` takes every option of `search`, and `search_mmr` takes thresholds and `dedup_by_doc_id`.
- Python: `VerifiedIndex` takes `float64` arrays as well as `float32`, without narrowing them, and `search_timed` returns a typed dict (`SearchTimings`).
- Python: filter values can be any sequence or mapping of JSON values, such as a `list[str]` variable (`JsonInput`), and type checkers refuse a `datetime` or a set there. Payload arguments stay `Mapping[str, object]`, so in a payload those are found only when the call runs, with `UltrafineValueError`. Type checkers accept `bytes` as a filter value, because it is a sequence of `int`; the call raises `TypeError`.
- Rust: `VerifiedIndex` has `f64` forms of every query method.
- Rust: `VerifiedIndexBuilder` (`in_memory` and `mmap`) builds a `VerifiedIndex` incrementally from tile-aligned `f32`/`f64` chunks (`TILE_DOCS = 16`) without materializing the full float matrix.
- Rust: filter constructors such as `FilterExpr::eq("tenant", "acme")`, combined with `and`, `or` and `!`.
- `store.view()` (`StoreView`): several reads that agree with each other while the store is written, for example a dense and a sparse search fused with `rrf_fuse`, then `get_many`.
- `with_payload=False` on every search returns hits without reading their payloads. `rig-ultrafine` uses it for `top_n_ids`.
- `replace_documents` stores a new version of a document that is split into several records, and deletes the records left over from the old one, in one write.
- Rust: `parse()` / `Display` for `Metric`, `FieldIndexType` and `FsyncPolicy`.
- Rust: every public item is documented, with the errors it returns.

### Upgrade
1. Convert every store into a new directory with `ultrafine-migrate`, which ships with this release and reads `0.2.x` and `0.3.x` stores, or rebuild it from its source data. To keep the exact vectors without the tool, export with `list_page(with_vectors=True)` under `0.3.2`, convert the ids, and import with `upsert_exact`.
2. Rebuild saved `VerifiedIndex` directories from their vectors and save them again.
3. Check L2 thresholds. `threshold_on_raw` on an L2 store, and LangChain's `score_threshold` there, return the near records instead of the far ones, without an error.
4. Convert ids. Results hold `int` or `uuid.UUID`. For other strings use `record_id_from_name(name)`, and keep the name in the payload if you need it back.
5. Check bulk writers. Each write is synced to disk by default. Use `durability="manual"` with `checkpoint()`, or a batched `fsync_policy`, for the earlier speed.
6. Wrap payloads that are not objects, for example `{"value": payload}`. With `rig-ultrafine`, insert structs with named fields instead of plain strings.
7. Recompute stored `state_hash` values, and do not compare scores bit for bit with `0.3.2`.

Python:

| `0.3.2` | This release |
|---|---|
| `store.search(q, 5)` | `store.search(q, k=5)` |
| `filter_json=`, `filters_json=` | `filter=`, `filters=` |
| `open_or_create("docs", d)` | `open_or_create(d, name="docs")` |
| `VerifiedStore("docs", persist_dir=d)` | `VerifiedStore(path=d, name="docs")` |
| `use_mmap=` (also in the mem0 adapter), `auto_persist=False` | `mmap=`, `durability="manual"` |
| `search_sparse(indices, weights)` | `search_sparse((indices, weights))` |
| `hits, cert, n = search_hybrid(q, indices, weights)` | `hits, cert = search_hybrid(q, (indices, weights))`, `n = cert.postings_scored` |
| `metric="ip"`, `"inner_product"`; `metric="euclidean"` | `metric="dot"`; `metric="l2"` |
| `search(q)` with an integer, bool or `float16` array | `search(q.astype(np.float32))` |
| `upsert(matrix.T)` | `upsert(np.ascontiguousarray(matrix.T))` |
| `VerifiedStore(fsync_policy=..)` without a directory | `VerifiedStore()`, or add `path=` |
| `update(id)` with no vector or payload | remove the call; `get(id) is not None` tells whether the record exists |

Rust:

| `0.3.2` | This release |
|---|---|
| `VerifiedStore::new(name, dim, metric, ..)` | `VerifiedStore::options().name(name).dim(dim).metric(metric).in_memory()` |
| `load(dir, mmap, ..)`, `open_or_create(name, dir, ..)` | `options().mmap(mmap).load(dir)`, `options().name(name).open_or_create(dir)` |
| `*_with_config(.., c)`, `with_threads(b)` | the settings of `c` on `options()`, `options().threads(b)` |
| `StoreConfig::default().with_fsync_policy(p)`, `with_wal_max_bytes(n)`, `with_wal_max_ops(n)`, `with_auto_compact(r)`, `with_sparse_scale(s)` | `options().fsync_policy(p)`, `wal_max_bytes(n)`, `wal_max_ops(n)`, `auto_compact_tombstone_ratio(r)`, `sparse_scale(s)` |
| `StoreManager::open(base_dir, mmap, auto_persist)` | `StoreManager::open(base_dir, options)` |
| `create_collection(name, dim, metric, auto_persist, mmap)` | `create_collection(name, dim, metric)`; the rest is on the manager's `options` |
| `rig-ultrafine` store constructors | take the same `options` |
| `get(id)`, `try_get(id)`, `get_sparse(id)` | `get(id)?`, `get(id)?`, `get_sparse(id)?` |
| `.with_id("a")` | `.with_id(1)` or `.with_id(RecordId::from_name("a"))` |
| `UpsertRecord { .. }`, `SearchOptions { .. }` | `UpsertRecord::new(vector)`, `SearchOptions::default()`, then `with_*` |
| `search_f64`, `UpsertRecordF64` | `search`, `UpsertRecord<f64>` |
| `search_batch(&rows, &opts)` | `search_batch(&rows.concat(), dim, &opts)` |
| `.with_payload(json!({..}))`, `.with_payload(value)` | `.with_payload(payload!({..}))`, `.with_payload(Payload::try_from(value)?)` |
| `update(id, Some(v), Some(p))`, `update(id, Some(v), None)`, `update(id, None, Some(p))` | `update(id, v, p)`, `update_vector(id, v)`, `update_payload(id, p)` |
| `SearchOptions { with_ties: true, .. }`, `{ with_ties: true, max_results: Some(n), .. }` | `.with_ties(TiePolicy::IncludeAll)`, `.with_ties(TiePolicy::IncludeUpTo(n))` |
| `search_mmr(&q, fetch_k, lambda, &opts)` | `search_mmr(&q, &MmrSearchOptions::default().with_fetch_k(fetch_k).with_lambda_mult(lambda))` |
| `search_sparse(&q, &SearchOptions)` | `search_sparse(&q, &SparseSearchOptions)` |
| `search_hybrid(&q, &s, w_dense, w_sparse, &opts)` | `search_hybrid(&q, &s, &HybridSearchOptions::default().with_weights(w_dense, w_sparse))` |
| `search_batch_filters(&rows, &filters, &opts)` | `search_batch_filters(&rows.concat(), dim, &filters, &opts)` |
| `Metric::from_str_name(s)`, also on `FieldIndexType` and `FsyncPolicy` | `s.parse::<Metric>()` |
| `StoreError` | `UltrafineError` |
| `ThreadBudget::Pool(Arc::new(pool))` | `ThreadBudget::new(NonZeroUsize::new(n))?` |
| `rig_ultrafine::rig_fastembed` | depend on `rig-fastembed` |

A Rust `match` on a public enum needs a `_ =>` arm, and destructuring a public struct needs `..`. These exports are gone without a replacement: `ExactStore`, `TopKPartition`, `search_segments_f32`, `ceilsqrt_u64`, `u_sq_bound`, `PayloadSpan`, `Manifest` and `ScrubProgress.has_checksums`.

## [0.3.2] - 2026-12-19

### Changed
- An `and` filter evaluates its terms from the smallest estimated match count, and checks a term whose estimate is at least 16 times the rows matched so far on those rows only, instead of building the term's full set and intersecting it. Filtered search, arXiv 1M × 768, one caller, Q = 1, p50 against `0.3.1` for `tenant AND cat < 10`: 256-row tenants 0.31–0.38×, 1,024-row tenants 0.43–0.58×, clustered 4,096-row tenants 0.65–0.68×, tenants of 16k rows and up 0.96–1.13× (GCP c4d-standard-8 at 4 threads, c4a-standard-8 at 8 threads). Results are unchanged.
- Integer, float and datetime payload indexes keep a slot-to-position column for that check: 4 bytes per slot (4 MB per field at 1M slots), when the field holds a value for at least a quarter of the slots. 1M rows with two indexed integer fields (Apple M5): open 3–4% slower, single-row updates about 3% slower in total.

## [0.3.1] - 2026-12-19

### Added
- `VerifiedStore::cluster_by(field)` and `cluster_key()` (Python `cluster_by` / `cluster_key`): every compaction orders live slots by the key of an indexed payload field (keywords by UTF-8 bytes, numbers and datetimes numerically, `false < true`; missing, `null`, array and other-typed values last; ties keep slot order), so a filter on that field scans contiguous rows. Rows written after a compaction follow in write order until the next one. Search results, `state_hash` and filter counts are unchanged; list cursors are invalidated, as by any compaction. `cluster_by(None)` clears the key; later compactions keep the current order.

### Changed
- Range leaves (`gt`, `gte`, `lt`, `lte`) on one integer, float, datetime or bool field inside an `and` evaluate as one two-sided range, instead of one one-sided range per leaf intersected after. At 1M unique integer keys, `t >= a AND t < a + 256` takes 0.003 ms instead of 3.6 ms (filter evaluation only, p50).
- Integer, float and datetime payload indexes hold their keys as `(key, slot)` arrays sorted by key, with writes since the last rebuild in a small per-key overlay. A range filter reads one contiguous slice of slots instead of one bitmap per key. At 1M unique integer keys (filter evaluation only, p50): `t >= n/2` (500k matches) 0.77 ms instead of 8.9 ms, a 62k-row range 0.10 ms instead of 12.9 ms; the index takes about 30% less memory. The arrays are rebuilt by a linear merge on compaction and once the overlay exceeds `max(base / 8, 4096)` entries: at 1M keys that write takes about 13 ms, once per about 64k single-row updates. Filter results are unchanged.

### On-disk format
- `manifest.json` gains an optional `cluster_key`. `0.3.0` ignores it: it opens a clustered store with its slots in clustered order and compacts without re-sorting, and the first manifest it writes drops the key.

### Fixed
- `VerifiedIndex` quantized `f32` / `f64` documents and queries as `round_ties_even(clamp(x, -1, 1) · 32767)`, while `VerifiedStore` divides each vector by its `f64` norm first. On vectors that are not unit-length the index clipped coordinates outside `[-1, 1]` and ranked by neither cosine nor dot product; on unit-length vectors the two rules differ where a ~1e-7 norm error moves a coordinate across a rounding step. The index now uses the store's rule (`unit = x / ‖x‖` in `f64`, then `round_ties_even(unit · 32767)`) for documents and queries, so it ranks by cosine, and `VerifiedIndex` and a `Cosine` `VerifiedStore` are exact relative to the same `INT16` reference. `from_i16_in_memory` is unchanged.
- `VerifiedIndex.from_numpy` / `from_f32_*` / `from_f64_in_memory` reject a row with `‖x‖ >= 2^20` (`NormOutOfRange`), as `VerifiedStore` does.
- `from_f32_mmap` (Python `from_numpy(mmap_path=...)`) writes the exact-vector file under a temporary name and renames it once every row is accepted: rejected input leaves an existing file at the path unchanged.

### Upgrade
- A `VerifiedIndex` saved by `0.3.0` or earlier holds codes from the old rule and loads as before; its queries are now quantized by the new rule. Rebuild it from the source vectors: the saved files do not keep the input norms, so they cannot be converted. Stores need no action.

## [0.3.0] - 2026-12-18

Searches no longer wait for writes, checkpoints write only what changed, the Rust public API is the crate root, and the Python RAG store is removed. Search results, tie-breaking and certificates are unchanged. The `rig-ultrafine` API is unchanged.

### Changed
- Rust: the public API of `ultrafine-vec` is the set of items re-exported at the crate root. Module paths (`ultrafine_vec::engine::…`, `::store::…`, `::simd::…`, `::wal::…`, `::sparse::…`, `::filter::…` and the rest) are no longer public; import from `ultrafine_vec::` instead. Items that are not re-exported at the root (SIMD kernels and `SimdTier`, `SparseIndex`, WAL, state-file and checksum internals) are no longer public API (`DECISIONS.md` D-110).
- Rust: newly re-exported at the root: `widen_f32`, `quantize_weights`, `DEFAULT_WAL_MAX_BYTES`, `DEFAULT_WAL_MAX_OPS`, `SparseSearchHit`, `SparseSearchResult`, `HybridSearchHit`, `HybridSearchResult`.
- `ScrubCursor` has a `chunk` field (Python: a 4-tuple `(main gen_id, chunk id or 0 for Main, file, block)`). `scrub` covers Main and every delta chunk.
- A failed sync, or a panic while applying or publishing a write, poisons the handle: searches and writes both return `StorePoisoned`.
- WAL replay stops at the first incomplete, impossibly long or CRC-failing frame and opens the store at that point, the rule SQLite, PostgreSQL and RocksDB use. A damaged frame before the end of the log no longer fails the open with `CorruptWal`.
- Package descriptions and API docs say "exact relative to `INT16` brute force" instead of "certified exact".

### Added
- Python: `store_from_texts(texts, embed, metadatas=, ids=, store=, text_key=, batch_size=)` embeds texts in chunks and upserts them into a `VerifiedStore`.
- Python: `UltrafineVectorStore.client`, the backing `VerifiedStore`.

### Removed
- Python: `UltrafineRAGStore`, `RetrievedDocument` (`ultrafine_vec.rag`) and the LangChain `UltrafineRetriever`. Use `store_from_texts` and `VerifiedStore`, or `UltrafineVectorStore.as_retriever()` for a LangChain retriever (`DECISIONS.md` D-111).

### On-disk format
- Stores gain `delta_NNNNNN/` chunk directories (`UFD1` state) and the manifest fields `main_gen` and `chunks`; `format_version` stays 1 (`DECISIONS.md` D-103, D-109).
- Upgrade: `0.3.0` opens stores written by `0.2.x` without conversion, including the WAL tail, and checkpoints, folds and compacts them; `rust/tests/component_store_upgrade.rs` checks this against a store written by `0.2.6`.
- Downgrade: `0.2.x` cannot open a store that `0.3.0` has checkpointed into delta chunks: it fails with an I/O `NotFound` error. No migration tool ships.

### Performance
- Searches run on a published snapshot of the store and never wait for a write, a checkpoint, a compaction or a fold. 1M × 768, 4 P cores, open loop, single-query searches every 50 ms, 8-query batches every 60 ms, one `fsync_policy="every_op"` single-row write every 10 ms: single-query p99 497.5 ms → 41.5 ms (39.9 ms with no writes), write p99 2,797.8 ms → 34.0 ms.
- Vectors are an immutable Main index plus an in-memory Delta, searched as one top-k. When Main holds at least 1,024 rows, a checkpoint writes the rows changed since the previous checkpoint into a `delta_NNNNNN/` chunk: 37 ms instead of a 1.2 s, 3.3 GB full rewrite at 1.26M rows; smaller stores rewrite the generation. Once the chunks exceed min(Main rows, 65,536) rows, the write that crosses that size rewrites Main; other writes and searches continue during the rewrite.
- A single-row write while searches run no longer copies the payload indexes, the TTL index or the sparse rows. 1M rows, 2 concurrent searches, p50 / p99: keyword index with unique values 52.7 / 65.1 ms → 0.025 / 0.051 ms, TTL 4.6 / 5.5 ms → 0.013 / 0.035 ms, sparse 5.3 / 6.1 ms → 0.034 / 0.063 ms. About once per 16,384 such writes, one write folds them back and takes longer: up to 200 ms for a unique-value keyword index at 1M rows.
- `compact()` and auto-compaction build the new generation while searches run; writes wait for the whole compaction. 50k × 384, 1 thread: in memory 4.1 ms → 5.3 ms, persisted with mmap 16 ms → 18 ms.
- `fsync_policy="every_op"`: a write is synced before it is applied, while searches keep running. A write is durable before any reader sees it.
- Opening a store checks `index.ufv` against its block CRC32s: cold open of SIFT-1M 34.1 ms → 35.9 ms.

### Fixed
- A write that fails on its input or on damaged stored data (a disk payload that fails its CRC, a full store) fails before anything is logged or applied, under every `fsync_policy`; previously a delete or overwrite could fail half-applied in memory, unlogged, with the store still open for writes. A failure while applying (an I/O fault after those checks) poisons the store.
- `fsync_policy="batched"`: the periodic WAL sync runs after the store lock is released, so searches and other writes no longer wait for it. The write that makes the sync due still returns only once it is durable, and a failed sync still poisons the store.

### Verification
- Lean (zero-axiom): the Main + Delta overlay, chunk merges and folds; masked top-k over Main and Delta parts; filters and TTL masks combined across payload-index and expiry layers; top-k with ties over the union of per-layer sparse candidates. `ultrafine-guard --mode sparse-layers` is compared against layered sparse search in `rust/tests/differential_lean.rs`.

## [0.2.6] - 2026-12-16

Performance and throughput release across the core engine, Python bindings, and `rig-ultrafine`. All search results, tie-breaking, and verification certificates remain bit-identical to `0.2.5`, with backward-compatible on-disk formats and no breaking API changes.

### Performance & Engine
- **Faster batch SIMD scans:** Improved `AVX-512 VNNI` batch scanning (`x86_64`) and single-pass `i8mm` batch scanning (Linux `aarch64`) for multi-query workloads.
- **Parallel bulk ingest and compaction:** Bulk `VerifiedStore` upserts (`>= 256` records) and `compact()` now run in parallel under the store's `ThreadBudget`.
- **Steady latency under deletes and TTL:** Unfiltered searches with sparse tombstones or TTL expirations (`>= 50%` live) now stay on the fast contiguous scan path with a dead-slot mask instead of falling back to sparse candidate lists before compaction.
- **Unique `doc_id` fast path:** `dedup_by_doc_id` searches skip over-fetching and post-deduplication when all live documents have unique `doc_id`s, with an optional hint cached in `manifest.json`.
- **Lower memory & filter overhead:** Eliminated redundant `f32`/`f64` copies in Python bulk `upsert`, cut peak RAM during index load/save (with transparent huge pages on Linux), avoided duplicate payload CRC checks on compaction, and sped up compound `AND` filters, `search_batch_filters`, and filtered sparse/hybrid search.

### Rig Adapter (`rig-ultrafine`)
- **Higher concurrent filtered throughput:** Increased the per-filter query coalescer cap (`MAX_FILTERED_BATCH_SIZE`) to `64` while keeping the unfiltered cap (`MAX_BATCH_SIZE`) at `8` to protect tail latency under moderate concurrency.

## [0.2.5] - 2026-12-16

Initial public release of `ultrafine-vec` (crates.io and PyPI) and `rig-ultrafine` (crates.io).

### Highlights
- **Core engine (`ultrafine-vec`):**
  - Exact top-k retrieval relative to an `INT16` (`S_REF = 32767`) reference using block-32 asymmetric `INT8` RAM codes + integer `L2` residual bounds and `mmap` fallback.
  - Cosine, dot product, and L2 metrics; arbitrary dimensions `dim >= 1`; deterministic tie-breaking by `id` ascending and `with_ties` / `max_results` policies; MMR re-ranking (cosine).
  - SIMD kernels for `aarch64` (`NEON`, `SDOT`, `i8mm` batch) and `x86_64` (`AVX2`, `AVX-512 VNNI`), bit-identical to scalar and verified against a zero-axiom Lean 4 oracle (`ultrafine-guard`).
  - Crash-safe `VerifiedStore` with `UFW1` WAL, selectable `FsyncPolicy` (`every_op`, `group_commit`, `batched`, `none`), atomic `manifest.json` checkpoints, `UFP1` disk-backed payloads, `roaring`/`BTreeMap` payload indexes (with auto-indexing), TTL expiry, point-in-time read-only opens, `verify_dir`, `scrub`, `snapshot`, `backup`, and BLAKE3 `state_hash`.
  - Exact TAAT sparse search (`UFS1`), exact rational `rrf_fuse`, and exact linear hybrid `search_hybrid`.
  - Two-level thread control (`ThreadBudget` on store/manager, `threads` cap per query).
- **Python package (`ultrafine-vec` on PyPI):**
  - Pure Rust/Python workspace split (`rust/` pure Rust, `python/` PyO3 `0.30` + `numpy 0.30` `abi3-py311` wheels for Python `>= 3.11`).
  - PEP 561 typing (`py.typed`, `_native.pyi`), CLI entrypoint (`ultrafine inspect`), and optional adapters for LangChain, LlamaIndex, and Mem0.
- **Rig adapter (`rig-ultrafine` on crates.io):**
  - Async `InsertDocuments` and `VectorStoreIndex` over `spawn_blocking` with automatic concurrent query batch coalescing (`MAX_BATCH_SIZE = 8`).

### Platform & format policy
- **Supported platforms:** Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`). Windows is not supported.
- **On-disk formats (`0.x`):** Format versions (`manifest.json`, `UFW1`, `UFV3`, `UFP1`, `store_state.bin`, `UFS1`) may change between `0.x` minor releases; any breaking format change will ship with a documented migration path (`list_page` + `upsert_exact` today; see `DECISIONS.md` D-084).
