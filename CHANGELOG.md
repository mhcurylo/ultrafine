# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### API redesign
- Writable directory stores log every write by default. `Durability::{Wal, Manual}` (Python `durability="wal" | "manual"`) replaces the `auto_persist` flag, and `Wal` is the default everywhere. Before this, `load` (Python `VerifiedStore.load`) and `VerifiedStore(persist_dir=...)` defaulted to `auto_persist=False`: writes were not logged, `close()` did not checkpoint, and every write after the last `checkpoint()` / `save()` was lost on close or crash. `Manual` keeps that behaviour as an explicit opt-in.
- Rust: `VerifiedStore::options()` returns a `StoreOptions` builder (`name`, `dim`, `metric`, `mmap`, `durability`, `config`, `threads`) with the terminals `in_memory`, `create`, `load`, `open_or_create`, `open_readonly` and `open_readonly_at`. It replaces `VerifiedStore::new`, `new_with_config`, `load`, `load_with_config`, `open_or_create`, `open_or_create_with_config`, `open_readonly`, `open_readonly_at` and `with_threads`. `VerifiedStore::in_memory(dim, metric)` remains as a shorthand.
- `mmap` (memory-map the `INT16` exact rows) defaults to `true` for every directory store. Python `VerifiedStore(...)` and `open_or_create` defaulted to `use_mmap=False`.
- `StoreOptions::create` (Python `VerifiedStore(path=...)`) fails with `Io` / `AlreadyExists` (Python `FileExistsError`) when the directory already holds a store. Before, it started an empty store over it.
- When opening an existing store, any `dim` or `metric` you pass must match the stored one. A mismatch fails with `DimMismatch` / `InvalidParameter` (Python `UltrafineValueError`); before, the stored settings were used silently. Python `open_or_create` defaults to `metric=None`, which checks nothing.
- `StoreManager::open(base_dir, options)` replaces `open(base_dir, use_mmap, auto_persist)` and `open_with_threads`. `create_collection(name, dim, metric)` applies the manager's options.
- Python: what a method acts on is positional-only and every option is keyword-only, on `VerifiedStore`, `VerifiedIndex`, `rrf_fuse` and `store_from_texts`. The directory comes first and is called `path`: `load(path, *, ...)`, `open_readonly(path, *, ...)`, `open_or_create(path, *, name="default", dim=None, metric=None, ...)` (was `open_or_create(name, dir_path, ...)`), `VerifiedStore(*, path=None, name="default", ...)` (was `persist_dir=`). `in_memory(*, name="memory", ...)`. `use_mmap` is `mmap` everywhere. `metric` is typed `Metric` (`Literal["cosine", "dot", "l2"]`; the aliases still parse at runtime), and the new `Durability` type is `Literal["wal", "manual"]`. A missing or occupied directory raises `FileNotFoundError` / `FileExistsError` (both `OSError` subclasses).
- Integrations take `durability=` and `mmap=` in place of `auto_persist=` and `use_mmap=`, with the same defaults: LangChain `UltrafineVectorStore(...)` and `.load(...)`, LlamaIndex `UltrafineLlamaIndexVectorStore(...)` and `.from_persist_path(...)`, mem0 `UltrafineMem0VectorStore(mmap=...)`. The mem0 constructor is keyword-only, as mem0 calls it.
- `rig-ultrafine`: `UltrafineVectorStore::in_memory(options, model)`, `open_or_create(options, dir, model)` and `load(options, dir, model)` take a `StoreOptions` instead of name, metric, bool and thread arguments.
- Rust: `VerifiedStore::get`, `get_many` and `list` return `Result` and fail on a payload that cannot be read or fails its CRC32 / JSON check, and on a poisoned store. The variants that returned `None`, a `null` payload or nothing in those cases are removed, and `try_get`, `try_get_many` and `try_list` are renamed to `get`, `get_many` and `list`. Python `get`, `get_many` and `list` already raised and are unchanged.
- Rust: `FilterExpr` is `#[non_exhaustive]`: a `match` on it needs a wildcard arm. Constructors `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `is_in`, `not_in`, `contains`, `icontains`, `any`, `all` and `is_empty` build the leaves, and `and`, `or` and `not` (also `!filter`) combine them; `and` / `or` flatten nested `And` / `Or` operands.
- Python: every filter argument takes a mapping such as `{"op": "eq", "key": "tenant", "value": "acme"}` or the same as a JSON string (type `FilterLike`). `filter_json=` is renamed `filter=` and `filters_json=` is renamed `filters=` on `search`, `search_batch`, `search_mmr`, `search_sparse`, `search_hybrid`, `count`, `list`, `list_page` and `delete_by_filter`. Any other type raises `TypeError`.
- Rust: `search_sparse(query, &SparseSearchOptions)` and `search_hybrid(query, sparse, &HybridSearchOptions)` take their own option types; `SearchOptions` is for the dense searches only. `SparseSearchOptions` holds `k`, `filter`, `allowed_ids`, `allowed_doc_ids`, `with_ties` and `max_results`; `HybridSearchOptions` adds `w_dense`, `w_sparse` (both default `1`) and `threads`. The options the sparse and hybrid searches rejected at run time (`score_threshold`, `dedup_by_doc_id`) are no longer fields there, and `search_hybrid` no longer takes the weights as arguments.
- Python: every `VerifiedStore` search returns a NamedTuple that unpacks as a 2-tuple: `SearchResult(hits, certificate)` from `search`, `search_mmr` and each row of `search_batch`, `SparseSearchResult(hits, stats)` from `search_sparse`, `HybridSearchResult(hits, certificate)` from `search_hybrid`. `search_hybrid` returned `(hits, cert, postings_scored)`; the count is `certificate.postings_scored` (`None` on dense certificates).
- Python: `search_sparse(query, *, k=10, ...)` takes the sparse query as one `(indices, weights)` tuple, the `SparseInput` shape `upsert(sparse=...)` already takes, and `search_hybrid(query, sparse, *, k=10, w_dense=1, w_sparse=1, ...)` likewise.
- Python: `search_batch` takes every option of `search` (`allowed_ids`, `allowed_doc_ids`, `threshold_on_raw` and `dedup_by_doc_id` were missing), plus `filters`; each row equals `search` on that query with the same options.
- Rust: the sealed trait `FloatElem` (`f32`, `f64`) types the coordinates of `search`, `search_batch`, `search_batch_filters`, `search_mmr`, `search_hybrid`, `upsert` and `update`, which replace `search_f64`, `search_batch_f64`, `search_batch_filters_f64`, `search_mmr_f64`, `search_hybrid_f64`, `upsert_f64` and `update_f64`. `UpsertRecord<T = f32>` replaces `UpsertRecordF64` (now `UpsertRecord<f64>`). Results are unchanged: both types widen exactly to `f64` before quantization.
- Rust: `search_batch(queries, dim, opts)` and `search_batch_filters(queries, dim, filters, opts)` take the queries as one row-major slice of rows `dim` wide, in place of `&[Vec<T>]`. An empty store returns one empty result per row. A slice that is not a whole number of rows fails with `InvalidParameter`, and `NonFiniteVector::index` counts from the start of the slice.
- Rust: `replace_payload(id, payload)` replaces a payload without touching the vector, as `update(id, None, Some(payload))` does; the generic `update` cannot infer its vector type from `None`.
- Rust: `Metric`, `FieldIndexType` and `FsyncPolicy` implement `FromStr` and `Display`, which replace `from_str_name`; `as_str` stays on `Metric` and `FieldIndexType`. `FsyncPolicy` reads and writes `every_op`, `group_commit`, `none`, `batched:<max_ops>` and `batched:<max_ops>:<max_ms>ms`.
- Python: `search_batch` copies a 2-D array into one buffer instead of one list per row. A `NaN` / `Inf` error names the value's index in the whole batch, and rows of width 0 raise `UltrafineValueError`.
- Rust: `UpsertRecord`, `ExactRecord`, `SearchOptions`, `SparseSearchOptions` and `HybridSearchOptions` are `#[non_exhaustive]`, so fields can be added without a breaking release. Outside the crate they are built with `UpsertRecord::new(vector)`, `ExactRecord::new(id, vector)` or `Default`, then `with_*` setters or assignment to the public fields; struct literals, including `..Default::default()`, no longer compile. `UpsertRecord::new` and `ExactRecord::new` set payload `{}` and no `doc_id` or sparse part. The setters of `Option` fields (`with_filter`, `with_max_results`, `with_score_threshold`, `with_sparse`) take a value or an `Option`; `with_allowed_ids` takes any iterator of `Into<RecordId>` and `with_allowed_doc_ids` any iterator of strings; `HybridSearchOptions::with_weights(w_dense, w_sparse)` sets both weights.
- Rust: the result types `StoreSearchHit`, `StoreSearchResult`, `SparseSearchHit`, `SparseSearchResult`, `HybridSearchHit`, `HybridSearchResult`, `SearchCertificate`, `SparseSearchStats`, `StoredRecord` and `ListPage` are `#[non_exhaustive]`. Field access is unchanged; a destructuring pattern needs `..`.
- Rust: the crate root no longer exports `ExactStore`, `TopKPartition`, `search_segments_f32`, `ceilsqrt_u64`, `u_sq_bound`, `PayloadSpan` or the `StoreError` alias of `UltrafineError`.
- `rig-ultrafine`: the `real-embed` feature no longer re-exports `rig_fastembed`; it only enables this crate's end-to-end embedding test.
- Rust: every public item of `ultrafine-vec` and `rig-ultrafine` is documented, and every public function returning `Result` lists its errors under `# Errors`; `missing_docs` and `clippy::missing_errors_doc` are enforced on the public surface.
- Rust: `get_sparse(id)` returns `Result<Option<SparseVector>>` and fails with `StorePoisoned` on a poisoned store, as `get` does; it returned `None` there. Python `get_sparse` raises `StorePoisonedError` in that case.
- Rust: the output types `StoreStats`, `VerifyReport`, `FileCheck`, `ScrubProgress`, `ScrubIssue`, `CollectionInfo`, `SearchResult`, `PassTimings` and `FusedHit`, and the enums `FsyncPolicy`, `FieldIndexType`, `CheckStatus` and `Metric`, are `#[non_exhaustive]`: a `match` on an enum needs a wildcard arm, and a destructuring pattern on a struct needs `..`. Types callers construct (`ExactVector`, `RankedList`, `ListCursor`, `ScrubCursor`) stay exhaustive. `Manifest` is no longer exported at the crate root.
- Rust: `StoreConfig::validate`, and so every open, rejects `FsyncPolicy::Batched { max_ops: 0, .. }` with `InvalidParameter`. Before, Rust synced on every write for it, while Python and `FromStr` rejected it.
- Rust: `StoreManager` collection names must be one path component: not empty, `.` or `..`, and without `/`, `\`, a drive prefix or NUL. `create_collection` rejects any other name with `InvalidParameter`, with or without a `base_dir`. Collections loaded from `base_dir` are keyed by their directory name, not the name in their manifest, and `collection_info(name).name` is that key. `open` fails with `InvalidParameter` for a store directory whose name is not a valid collection name. `create_collection` on an existing collection fails with `DimMismatch` or `InvalidParameter` when the given `dim` (if `Some`) or `metric` differs from the collection's; before, both were ignored. A poisoned manager lock is recovered instead of panicking.
- A payload is a JSON object. `upsert`, `upsert_exact`, `update` and `replace_payload` refuse any other value with `InvalidParameter` (Python: `TypeError` for anything but a mapping, also in `patch_payload`); it was stored, and Python returned it where the types promise a `dict`. `rig-ultrafine` still takes documents that do not serialize to an object, such as `String`, and returns them unchanged.
- A filter in JSON or dict form fails with `FilterError` (Python `UltrafineValueError`) if it has a key its `op` does not define. The key was ignored: `{"op": "eq", "key": "a", "value": 1, "and": [...]}` matched every record with `a = 1`.
- Python: a number out of an argument's range, such as `k=-1`, `dim=-1` or `w_dense=2**32`, raises `UltrafineValueError`; it raised `OverflowError`. So does an integer outside `-2**63..2**64` in a payload, a patch or a filter.
- `search_mmr` applies `score_threshold`, `threshold_on_raw` and `dedup_by_doc_id`: its candidates are the hits `search` returns for `k = max(fetch_k, k)` and the same options. Rust ignored the three options there; Python's `search_mmr` takes them as keyword arguments.
- On an L2 store, `score_threshold` with `threshold_on_raw` keeps the hits with `raw_score <= threshold`; a negative threshold keeps none. It kept `raw_score >= threshold`, the far records, and missed those when the nearest `4 * k` candidates were all closer. LangChain's `score_threshold` on `similarity_search_with_score` uses this option. Cosine, Dot and thresholds on `score` are unchanged.
- `rig-ultrafine`: `BatchStats` is `#[non_exhaustive]`.

### Record ids
- A record id is 16 bytes, a `u64` or a UUID, in place of a string: Rust `RecordId` (`From<u64>`, `From<Uuid>`, `FromStr`, `Display`), Python `int | uuid.UUID`. It is the id type of records, hits, options, `RankedList` and `FusedHit`. Python arguments also take the exact text of either form; `bool` raises `TypeError`, and a negative or `>= 2**64` integer or any other string raises `UltrafineValueError`. `doc_id` stays a string.
- `RecordId::from_name(name)` (Python `record_id_from_name(name)`) maps any string to its version 5 UUID under a fixed namespace, the value Python's `uuid.uuid5` gives.
- Exact-score ties, `rrf_fuse` ties and `state_hash` order ids by their 128-bit value; they ordered id strings by UTF-8 bytes (`"10"` before `"9"`).
- The nil UUID and the number `0` are the same id, which Python returns as `0`.
- `upsert` without an id still generates a random (version 4) UUID.
- LangChain, LlamaIndex and mem0 adapters still take and return any string id. An id that is not the exact text of a record id is stored under `record_id_from_name(id)`; LangChain and mem0 keep the original in the payload key `__ultrafine_id__`, which is reserved: metadata that uses it raises `ValueError`. `rig-ultrafine` stores chunk `idx` of a document under `RecordId::from_name("{doc_id}#{idx}")`; its results are unchanged.

### On-disk format
- Store format version 2. A build opens exactly one version: stores written by `0.3.x` or earlier fail with `UnsupportedFormat { found, supported }` (Python `UnsupportedFormatError`, also an `OSError`) and are left unchanged.
- One file type, `segment.bin`, holds the ids, norms, deletes and expiries of Main and of every delta chunk, in place of `store_state.bin` and `delta.bin`. Ids take 16 bytes in it and in the WAL. Every `manifest.json` field is required.
- `checksums.bin` is required: a generation without one fails with `CorruptIndex`. `ScrubProgress.has_checksums` is removed.
- `state_hash` values differ from `0.3.x` for every store, once: ids are hashed as 16 bytes and a record's sparse part together with the record.
- `VerifiedIndex` directories (`UFV3`) are unchanged and still load.

### Typing
- Python: the types in the signatures (`SearchHit`, `StoredRecord`, `FilterLike`, `Metric`, ...) existed only in the type stub and could not be imported. They are in `ultrafine_vec.types` and exported by `ultrafine_vec`, with `RecordId`, `RecordIdLike`, `VectorLike` and `MatrixLike`.
- Python: filters are typed as `FilterDict`, a union of one `TypedDict` per kind of `op`, so a type checker reports an unknown `op`, a missing or misspelled key and an operand of the wrong type. A filter built outside the call needs an annotation: `f: FilterDict = {...}`.
- Python: `help()` shows the stub's documentation for `VerifiedStore`, `VerifiedIndex`, `SearchCertificate` and the module's functions; it was empty for most of them.
- Python: paths take `str | os.PathLike[str]`; `payloads`, `ids`, `doc_ids` and `sparse` take any `Sequence`; `set_metadata` takes any `Mapping`. A tuple of payloads passed the type checker and raised `TypeError`; paths took `str` only.
- Python: `fsync_batch_size` and `fsync_batch_ms` raise `UltrafineValueError` unless `fsync_policy="batched"`; they were ignored.
- Python: `VerifiedStore`, `VerifiedIndex` and `SearchCertificate` are `@final` in the stub, as they are at runtime. The gate compares the stub with the built extension (`mypy.stubtest`) and requires a known type for every public symbol (`basedpyright --verifytypes`).

### Fixed
- `StoreManager::create_collection` and `delete_collection` took the collection name as a path unchecked: `""`, `"."`, `".."`, `"../x"` and an absolute path created a store outside `base_dir/<name>` (`""` and `".."` over `base_dir` itself or its parent), and `delete_collection("")` removed `base_dir`. Two directories whose stores held the same internal name overwrote each other in `list_collections`, so `delete_collection` could remove the wrong directory.
- `VerifiedIndex::compact_in_memory` and `compact_streaming_to_dir` panicked on a slot `>= len()`; they return `OutOfBoundsId`, and `DuplicateAllowedId` for a repeated slot, before writing anything.
- Python: a payload given as a mapping that is not a `dict` (such as `types.MappingProxyType`) failed with `UltrafineValueError("unsupported metadata value type")`, although the stubs accept `Mapping[str, object]`. It is converted as a `dict` is.
- `score_threshold` agrees with the scores it is compared to: a hit is kept exactly when its reported `score` (or `raw_score` with `threshold_on_raw`) is `>= threshold`, for an L2 distance `<= threshold`. Thresholds were and are decided on exact integers, but scores were rounded to the nearest `f64` or by a few roundings, so about half of all hits failed a threshold equal to their own score. `score` and `raw_score` are rounded down to `f64`, an L2 distance up; they move by at most four `f64` steps.
- `search_hybrid`: `dense_score` equals `raw_score` of `search`: rounded down and clamped to `[-1, 1]`. The hybrid `score` is unchanged.
- Python stubs: `SparseHit.payload` and `HybridHit.payload` were typed `dict[str, object]`; they are `dict[str, JsonValue]`, as on `SearchHit`.
- `VerifiedStore` cosine `score` / `raw_score` (`search`, `search_batch`, `search_mmr`; Python `score` / `raw_score`) were the exact value `D / S_REF^2` rounded to `f32`, then widened to `f64`, so exact dots up to one `f32` step apart (`2^-24` relative near 1) reported equal scores. They are now `D / S_REF^2` rounded down to `f64`, bit-identical on every target, so distinct dots report distinct scores. Hit order, `score_threshold` and certificates were already decided on the exact integer and are unchanged. `VerifiedIndex` scores stay `f32`.

### Upgrade
- L2 stores: check every `threshold_on_raw` call and every LangChain `score_threshold`. The same call returns the records within that distance, where it returned those beyond it, and raises no error.
- Wrap payloads that are not objects before writing them, for example `{"value": payload}`.
- Rebuild every store from its source data into a new directory; `0.4.0` does not open stores of earlier releases. To keep the exact codes, export with `list_page(with_vectors=True)` under `0.3.2`, convert the ids, and import with `upsert_exact` under `0.4.0`.
- Ids: pass integers or UUIDs. Decimal and hyphenated UUID strings keep working as Python arguments, but results are `int` or `uuid.UUID`: compare with those, or use `str(hit["id"])`. For other strings use `record_id_from_name(name)` / `RecordId::from_name(name)` and keep the name in the payload if you read it back. In Rust, `.with_id("a")` becomes `.with_id(1)` or `.with_id(RecordId::from_name("a"))`, and `delete(&["a"])` becomes `delete(&[id])`.
- Recompute any stored `state_hash`, and expect ties between equal scores in numeric instead of text order.
- Rust constructors: `new(name, dim, metric, None, ..)` becomes `VerifiedStore::options().name(name).dim(dim).metric(metric).in_memory()`. `load(dir, mmap, _)` becomes `options().mmap(mmap).load(dir)`. `open_or_create(name, dir, dim, metric, _, mmap)` becomes `options().name(name).dim(dim).metric(metric).mmap(mmap).open_or_create(dir)`. `open_readonly(dir, mmap)` becomes `options().mmap(mmap).open_readonly(dir)`. A `*_with_config(.., config)` call adds `.config(config)`, and `.with_threads(b)` becomes `.threads(b)` before the terminal. Where `auto_persist` was `false` and writes must stay unlogged, add `.durability(Durability::Manual)`.
- Python: writes after `load(d)` are now logged and synced per `fsync_policy` (`every_op` by default). A bulk writer that relied on unlogged writes passes `durability="manual"` and calls `save()` / `checkpoint()`, or picks a batched `fsync_policy`. Drop `auto_persist=True`, rename `use_mmap=` to `mmap=`, and pass options by keyword (`in_memory(dim=4, metric="dot")`).
- Rust reads: `try_get(id)` becomes `get(id)`, and a former `get(id)` becomes `get(id)?`; the same applies to `get_many` and `list`.
- Rust filters: add a `_ =>` arm to any `match` on `FilterExpr`.
- Python filters: rename `filter_json=` to `filter=` and `filters_json=` to `filters=`. `json.dumps` around the filter is optional.
- Rust sparse and hybrid search: `search_sparse(&q, &SearchOptions { k, .. })` becomes `search_sparse(&q, &SparseSearchOptions::default().with_k(k))`, and `search_hybrid(&q, &sq, w_dense, w_sparse, &opts)` becomes `search_hybrid(&q, &sq, &HybridSearchOptions::default().with_weights(w_dense, w_sparse))` plus the remaining options of `opts`.
- Python calls: pass every option by keyword, `k` included: `store.search(q, 5)` becomes `store.search(q, k=5)`, `store.count(f)` becomes `store.count(filter=f)`. `open_or_create("docs", d)` becomes `open_or_create(d, name="docs")`, and `VerifiedStore("docs", persist_dir=d)` becomes `VerifiedStore(path=d, name="docs")`. `store.search_sparse(indices, weights, ...)` becomes `store.search_sparse((indices, weights), ...)`. `hits, cert, postings = store.search_hybrid(q, indices, weights, ...)` becomes `hits, cert = store.search_hybrid(q, (indices, weights), ...)` with `postings = cert.postings_scored`. Code that indexes results (`res[0]`, `res[1]`) or unpacks `search` / `search_sparse` results is unchanged.
- Rust float types: drop the `_f64` suffix (`search_f64` becomes `search`, `upsert_f64` becomes `upsert`, and so on) and replace `UpsertRecordF64` with `UpsertRecord<f64>`. `update(id, None, Some(p))` becomes `replace_payload(id, p)`, and an empty `upsert(Vec::new())` needs its type: `upsert::<f32>(Vec::new())`.
- Rust batches: `search_batch(&rows, &opts)` over `rows: Vec<Vec<f32>>` becomes `search_batch(&rows.concat(), dim, &opts)`; `search_batch_filters` likewise.
- Rust names: `Metric::from_str_name(s)` becomes `s.parse::<Metric>()`, and the same for `FieldIndexType`. `FsyncPolicy::from_str_name("batched", n, ms)` becomes `FsyncPolicy::Batched { max_ops: n, max_ms: ms }` or `"batched:<n>".parse()`.
- Rust records and options: `UpsertRecord { id: Some(id), vector, payload, doc_id: None, sparse: None }` becomes `UpsertRecord::new(vector).with_id(id).with_payload(payload)`, and `SearchOptions { k: 5, filter: Some(f), ..Default::default() }` becomes `SearchOptions::default().with_k(5).with_filter(f)`. Assign an `Option` value for `id`, `doc_id`, `allowed_ids` or `allowed_doc_ids` to the field (`r.doc_id = doc_id;`). `ExactRecord { id, vector, .. }` becomes `ExactRecord::new(id, vector)` and the setters.
- Rust removed exports: replace `StoreError` with `UltrafineError`. The other removed items are internals of the index and payload file and have no public replacement.
- `rig-ultrafine`: code that used `rig_ultrafine::rig_fastembed` depends on `rig-fastembed` itself.
- Rust `get_sparse`: add `?` and handle the `Option` inside. Rust `match` on `FsyncPolicy`, `FieldIndexType`, `CheckStatus` or `Metric` needs a `_ =>` arm; destructuring a result or report struct needs `..`. Code that imported `ultrafine_vec::Manifest` reads `manifest.json` through the `disk` module of the `__internals` feature or not at all.
- Rust `StoreConfig` with `FsyncPolicy::Batched { max_ops: 0, .. }`: use `max_ops >= 1`.
- Rust `StoreManager`: rename any collection whose name is not a single path component (`a/b`, `..`, an absolute path), and move its directory to match. A collection directory under `base_dir` whose store holds another name is now addressed by the directory name.
- Cosine scores change in the bits below `f32` precision, Dot and L2 scores by at most four `f64` steps. Code that compares stored `0.3.2` scores bit for bit against new results sees differences.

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
