# Call map

Paths are relative to `rust/src/` unless they start with `rust/`, `python/`, `crates/` or `lean/`. Two short forms: `pyi:N` is line N of `python/ultrafine_vec/_native.pyi`, and `py/x.rs:N` is line N of `python/src/x.rs`. Line numbers are those of the sources at `5afa49d`.

## A. Python and Rust public API

A binding converts its arguments, releases the GIL (`py/errors.rs:142`) and calls the Rust method. The GIL is kept by the plain getters (such as py/store.rs:779), `in_memory` py/store.rs:384, `set_clock` py/store.rs:557 and `get_sparse` py/reads.rs:307.

### Open and lifecycle

| Python API | PyO3 binding | Rust public API | Internal entry point | Notes, asymmetries |
|---|---|---|---|---|
| `VerifiedStore(...)` pyi:224 | py/store.rs:272 | `StoreOptions::create` store/options.rs:294 | `create_with` store/open.rs:31 | Without a directory Python makes an in-memory store |
| `load` pyi:254 | py/store.rs:349 | `StoreOptions::load` store/options.rs:327 | `open_dir` store/open.rs:96 | |
| `in_memory` pyi:278 | py/store.rs:384 | `StoreOptions::in_memory` store/options.rs:278 | `create_with` store/open.rs:31 | Rust also has `VerifiedStore::in_memory` store/options.rs:119 |
| `open_readonly` pyi:287 | py/store.rs:407 | `open_readonly`, `open_readonly_at` store/options.rs:382, store/options.rs:399 | `readonly` store/options.rs:403 | One Python method with `at_seq=` for two Rust methods |
| `open_or_create` pyi:316 | py/store.rs:447 | `StoreOptions::open_or_create` store/options.rs:346 | `open_locked` store/open.rs:123 | |
| `close`, `closed` pyi:738, pyi:753 | py/store.rs:773, py/store.rs:779 | `close`, `is_closed` store/lifecycle.rs:361, store/mod.rs:127 | same | Python also closes open stores at exit py/lib.rs:97 |
| `read_only`, `dim`, `metric`, `gen_id`, `last_seq`, `is_payload_disk_backed`, `len()` pyi:756, pyi:798, pyi:778 | py/store.rs:785, py/store.rs:826 | getters store/mod.rs:121, store/mod.rs:139 | published version | |
| `is_mmap_backed` pyi:789 | py/store.rs:879 | `info().is_mmap` store/admin.rs:100 | same | No Rust getter |
| Functions `record_id_from_name`, `rrf_fuse`, `set_fsync_enabled`, `fsync_enabled` pyi:1050, pyi:1058, pyi:1038, pyi:1047 | py/ids.rs:113, py/lib.rs:40 | `RecordId::from_name`, `rrf_fuse`, `set_fsync_enabled`, `fsync_enabled` record_id.rs:45, rrf.rs:72, disk/durable.rs:22, disk/durable.rs:28 | same | Not methods of a store |
| none | none | `persist_dir`, `thread_budget`, `is_empty` store/mod.rs:133, store/mod.rs:115, store/mod.rs:145 | same | Rust only |

### Writes

| Python API | PyO3 binding | Rust public API | Internal entry point | Notes, asymmetries |
|---|---|---|---|---|
| `upsert` pyi:344 | py/store.rs:483 | `upsert` store/write.rs:105 | `write_records` store/write.rs:153 | Python takes arrays, Rust takes `UpsertRecord` store/types.rs:30 |
| `replace_documents` pyi:363 | py/store.rs:497 | `replace_documents` store/write.rs:135 | `write_records` store/write.rs:153 | |
| `upsert_exact` pyi:384 | py/store.rs:589 | `upsert_exact` store/write.rs:313 | `mutate` store/version.rs:272 | Takes stored codes, no rounding |
| `update` pyi:405 | py/store.rs:520 | `update`, `update_vector`, `update_payload` store/write.rs:397, store/write.rs:410, store/write.rs:482 | `mutate` store/version.rs:272 | One Python method for three |
| `patch_payload` pyi:604 | py/store.rs:689 | `patch_payload` store/write.rs:527 | `merge_json_patch` store/write.rs:74 | |
| `delete`, `delete_by_doc_id`, `delete_by_filter` pyi:419, pyi:431, pyi:433 | py/store.rs:543, py/store.rs:572, py/store.rs:579 | same names store/write.rs:623, store/write.rs:643, store/write.rs:663 | `tombstone_slots` store/inner.rs:793 | |
| `purge_expired`, `clear` pyi:421, pyi:547 | py/store.rs:550, py/store.rs:643 | same names store/write.rs:689, store/write.rs:707 | `clear_state` store/inner.rs:862 | `clear` keeps the dimension |
| `set_clock`, `now_ms` pyi:427, pyi:429 | py/store.rs:557, py/store.rs:566 | `set_clock`, `now_ms` store/admin.rs:88, store/admin.rs:94 | `Clock` ttl.rs:25 | Python sets a number, Rust an `Arc<dyn Clock>` |

### Search: dense, sparse, hybrid, MMR

| Python API | PyO3 binding | Rust public API | Internal entry point | Notes, asymmetries |
|---|---|---|---|---|
| `search` pyi:439 | py/reads.rs:89 | `search` store/view.rs:169 | `Searches::search` store/query.rs:114 | |
| `search_batch` pyi:475 | py/reads.rs:128 | `search_batch`, `search_batch_filters` store/view.rs:236, store/view.rs:255 | store/query.rs:304, store/query.rs:333 | One Python method for two |
| `search_mmr` pyi:506 | py/reads.rs:190 | `search_mmr` store/view.rs:279 | store/query.rs:502 | Cosine stores only store/query.rs:515 |
| `search_sparse` pyi:627 | py/reads.rs:239 | `search_sparse` store/view.rs:184 | store/query.rs:142 | |
| `search_hybrid` pyi:648 | py/reads.rs:270 | `search_hybrid` store/view.rs:204 | store/query.rs:181 | Cosine stores only store/query.rs:191 |
| `sparse_scale` pyi:625 | py/store.rs:718 | `sparse_scale` store/view.rs:215 | store/query.rs:291 | |
| none | py/store.rs:115 | `quantize_sparse` store/view.rs:224 | store/query.rs:295 | Python quantizes the weights inside each call |

### Reads, payload indexes, maintenance

| Python API | PyO3 binding | Rust public API | Internal entry point | Notes, asymmetries |
|---|---|---|---|---|
| `get`, `get_many` pyi:435, pyi:437 | py/reads.rs:29, py/reads.rs:39 | same names store/view.rs:80, store/view.rs:88 | store/read.rs:14, store/read.rs:28 | |
| `list`, `list_page` pyi:800, pyi:808 | py/reads.rs:50, py/reads.rs:66 | same names store/view.rs:96, store/view.rs:116 | `list_impl` store/read.rs:133 | The cursor is `ListCursor` store/types.rs:185 |
| `count`, `state_hash` pyi:622, pyi:677 | py/reads.rs:229, py/reads.rs:315 | same names store/view.rs:131, store/view.rs:148 | store/read.rs:181, store/read.rs:201 | |
| `get_sparse` pyi:675 | py/reads.rs:307 | `get_sparse` store/view.rs:156 | store/read.rs:242 | |
| `create_payload_index`, `drop_payload_index`, `list_payload_indexes` pyi:611, pyi:618, pyi:620 | py/store.rs:697, py/store.rs:705, py/store.rs:711 | same names store/write.rs:573, store/write.rs:596, store/write.rs:615 | `build_payload_index` store/search.rs:254 | A filter also builds a missing index store/version.rs:176 |
| `checkpoint`, `flush`, `compact` pyi:728, pyi:736, pyi:549 | py/store.rs:762, py/store.rs:768, py/store.rs:648 | same names store/lifecycle.rs:94, store/lifecycle.rs:189, store/lifecycle.rs:542 | tree 5 | |
| `cluster_by`, `cluster_key` pyi:556, pyi:571 | py/store.rs:655, py/store.rs:662 | same names store/lifecycle.rs:569, store/lifecycle.rs:595 | `compact_build` store/inner.rs:888 | |
| `save`, `snapshot`, `backup` pyi:573, pyi:585, pyi:594 | py/store.rs:668, py/store.rs:675, py/store.rs:682 | same names store/lifecycle.rs:396, store/lifecycle.rs:423, store/lifecycle.rs:449 | `write_copy` store/inner.rs:559, `backup_to` store/lifecycle.rs:453 | |
| `verify`, `verify_dir`, `scrub` pyi:688, pyi:718, pyi:703 | py/store.rs:729, py/store.rs:754, py/store.rs:738 | same names store/admin.rs:130, store/admin.rs:149, store/admin.rs:171 | `verify_dir_unlocked` store/integrity.rs:100 | |
| `stats`, `info`, `metadata`, `set_metadata` pyi:686, pyi:776, pyi:759, pyi:761 | py/store.rs:723, py/store.rs:821, py/store.rs:791, py/store.rs:797 | same names store/admin.rs:277, store/admin.rs:100, store/admin.rs:53, store/admin.rs:74 | `persist_metadata` store/inner.rs:710 | Metadata is not in the WAL |

### `StoreView` and `StoreManager`

| Python API | PyO3 binding | Rust public API | Internal entry point | Notes, asymmetries |
|---|---|---|---|---|
| `store.view()` pyi:535 | py/store.rs:637 | `VerifiedStore::view` store/view.rs:298 | `read_healthy` store/version.rs:220 | |
| `StoreView` reads and searches pyi:873, pyi:918 | py/reads.rs:23 | store/view.rs:407 | store/view.rs:358 | The store and the view share one macro, store/view.rs:73 |
| `StoreView.close`, `closed` pyi:1016, pyi:1019 | py/reads.rs:369, py/reads.rs:381 | none | drop of the `Arc` | Rust callers drop the value |
| none | none | `StoreManager::open`, `create_collection`, `get_collection`, `list_collections`, `delete_collection`, `collection_info`, `reset_collection` store/manager.rs:83, store/manager.rs:122, store/manager.rs:147, store/manager.rs:147, store/manager.rs:172, store/manager.rs:195, store/manager.rs:205 | `RwLock` over the collections store/manager.rs:59 | Rust only |

## B. Call trees

`[GIL-DROP]` the GIL is released, `[COPY]` vector or payload data is copied, `[LOCK:x]` lock x is taken, `[SNAP]` a version is pinned by cloning an `Arc`, `[RAYON]` work can run on the thread pool.

### 1. `store.open_or_create(...)`

```
py/store.rs:447 open_or_create
`- py/store.rs:476 detach [GIL-DROP]
   `- store/options.rs:346 StoreOptions::open_or_create
      |- store/options.rs:239 lock_dir: validate, create the directory
      |  `- disk/wal/lock.rs:32 DirLock::acquire [LOCK:.lock file]
      |- manifest exists: store/open.rs:123 open_locked
      |  |- disk/manifest.rs:213 read_manifest
      |  |- disk/wal/replay.rs:116 scan_wal [COPY], reads only
      |  |- disk/wal/replay.rs:56 check_damage: refuses before any file changes
      |  |- disk/manifest.rs:397 cleanup_at_open: files the manifest does not name
      |  |- store/chunks.rs:470 load_layout
      |  |  `- store/persist.rs:60 read_segment, block CRCs of index.ufv, sparse.bin and an unmapped exact_i16.bin
      |  |- store/search.rs:254 build_payload_index, from store/open.rs:153
      |  |- disk/wal/replay.rs:247 rewrite_wal: a log with a frame or tail goes to a new synced file, without the tail
      |  `- store/inner.rs:814 apply_wal_op, once per op, from store/open.rs:227
      |- store/options.rs:211 check_existing: name, dim and metric against the manifest
      `- no manifest: store/options.rs:255 create_store
         `- store/lifecycle.rs:94 checkpoint, from store/options.rs:364, WAL stores only
```

### 2. `store.upsert(...)`

```
py/store.rs:483 upsert -> py/store.rs:165 write_rows
|- py/convert.rs:445 extract_vectors_2d [COPY]
`- py/store.rs:187 detach [GIL-DROP]
   `- store/write.rs:105 upsert -> store/write.rs:153 write_records
      |- store/write.rs:173 dimension, store/write.rs:179 payload checks
      |- quant.rs:173 prepare_unit_f32_into, from store/write.rs:203 [RAYON] for 256 rows or more
      |- store/write.rs:56 NewRows::prepare: row columns of a bulk batch [RAYON]
      `- store/version.rs:272 mutate [LOCK:writer], no rayon from here on
         |- store/version.rs:286 read_inner [LOCK:inner] [SNAP]
         |- plan store/write.rs:245: capacity, prechecks, stale deletes, nothing changed yet
         |- store/inner.rs:169 append_frames [LOCK:wal] one write per call disk/wal/writer.rs:174
         |- EveryOp: disk/wal/sync.rs:125 wait_durable, from store/version.rs:334
         |- store/version.rs:145 write_inner: in place, or a copy if a reader holds the version
         |- apply store/write.rs:262: push rows, ids, payloads, indexes, tombstones [COPY]
         |- store/version.rs:327 publish [LOCK:inner]
         |- due: store/lifecycle.rs:313 compact_holding_writer, from store/version.rs:334
         |- due: store/lifecycle.rs:105 checkpoint_holding_writer, from store/version.rs:340
         `- store/version.rs:351 writer released
            |- GroupCommit, Batched: wait_durable, from store/version.rs:352
            |- due: store/lifecycle.rs:189 fold_disk [LOCK:fold] [LOCK:fold_io]
            `- due: store/lifecycle.rs:264 fold_deltas [LOCK:fold]
```

### 3. `store.search(...)` with a metadata filter

```
py/reads.rs:89 search
|- py/convert.rs:360 extract_vector_f32_or_f64 [COPY], py/convert.rs:497 parse_filter
|- py/reads.rs:120 detach [GIL-DROP]
|  `- store/view.rs:169 search -> store/query.rs:114 Searches::search
|     |- store/version.rs:230 read_filtered_many [LOCK:inner] [SNAP]
|     |  `- field without an index: store/version.rs:241 [LOCK:writer], build, publish
|     |- quant.rs:394 query to i16 codes and Q20 norm, from store/query.rs:134
|     `- threads.rs:169 ThreadBudget::run [RAYON]
|        `- store/search.rs:371 search_padded
|           |- store/search.rs:304 scan_candidates: live, expiry, ids, doc ids
|           |  `- store/search.rs:275 eval_filter_bitmap: indexes, then stored payloads
|           `- store/search.rs:425 search_padded_in
|              |- store/search.rs:482 ranked_in, repeats with a larger fetch if short
|              |  `- store/search.rs:651 run_metric_topk -> store/vectors.rs:376 search
|              |     |- engine/query.rs:92 prepare_query: i8 query, norms rounded up
|              |     |- pass 1: engine/scan.rs:373 scan_segments, i8 x u8 intervals [RAYON]
|              |     `- pass 2: engine/finish.rs:29 finish_segments, on the calling thread (a batch fans out engine/segments.rs:217)
|              |        |- engine/finish.rs:54 i16 query x u8 rows, over 64 candidates only
|              |        `- engine/finish.rs:129 dot_i16 on exact rows, rank by (key, id)
|              `- store/search.rs:459 read_hits: scores rounded, payloads read [COPY]
`- py/to_py.rs:80 search_result_to_py [COPY]
```

### 4. `store.search_hybrid(...)`

```
py/reads.rs:270 search_hybrid
|- py/convert.rs:360 dense query [COPY], py/store.rs:115 sparse_vector [COPY]
`- py/reads.rs:300 detach [GIL-DROP]
   `- store/view.rs:204 search_hybrid -> store/query.rs:181
      |- store/version.rs:230 read_filtered_many [LOCK:inner] [SNAP]
      |- store/search.rs:304 scan_candidates, on the calling thread
      |- sparse/layers.rs:302 scores_all or sparse/layers.rs:413 scores_for_bitmap: exact sparse dots
      |- threads.rs:169 ThreadBudget::run [RAYON]
      |  `- store/vectors.rs:376 search with the key w_d D + c S, engine/metric.rs:875
      `- store/search.rs:452 hit_payload, on the calling thread [COPY]
```

### 5. `store.compact()` and `store.checkpoint()`

```
py/store.rs:648 compact [GIL-DROP] -> store/lifecycle.rs:542 [LOCK:writer]
`- store/lifecycle.rs:313 compact_holding_writer
   |- store/lifecycle.rs:316 read_inner [LOCK:inner] [SNAP], searches go on
   |- store/inner.rs:888 compact_build: live rows to a new generation [COPY]
   |- store/lifecycle.rs:325 commit: manifest rename disk/manifest.rs:357
   `- store/inner.rs:988 compact_install, then old files removed store/lifecycle.rs:337

py/store.rs:762 checkpoint [GIL-DROP] -> store/lifecycle.rs:94 [LOCK:writer]
|- store/lifecycle.rs:105 checkpoint_holding_writer
|  |- store/lifecycle.rs:106 read_inner [LOCK:inner] [SNAP]
|  |- store/inner.rs:595 checkpoint_write
|  |  |- chunk: store/chunks.rs:184 write_chunk, rows since the last checkpoint
|  |  `- full: store/inner.rs:600, a new generation
|  |- store/lifecycle.rs:142 commit
|  `- store/inner.rs:627 checkpoint_install: new empty WAL, then old files removed store/lifecycle.rs:153
`- writer released store/lifecycle.rs:98, then store/lifecycle.rs:189 fold_disk if due
   |- store/lifecycle.rs:218 snapshot [SNAP]
   |- store/chunks.rs:343 fold_write without the writer mutex [LOCK:fold_io] [COPY]
   `- store/chunks.rs:381 fold_stage, commit, install [LOCK:writer]
```

### 6. `store.view()`

```
py/store.rs:637 view [GIL-DROP] -> store/view.rs:298
|- store/version.rs:220 read_healthy [LOCK:inner] [SNAP]
|- store/view.rs:300 clock frozen, store/view.rs:302 WAL handle dropped from the copy
|- reads: store/view.rs:358 Versioned for StoreView, the pinned version only
|  `- field without an index: store/view.rs:369 builds it in the view [LOCK:view]
|- meanwhile a write copies what it changes, store/version.rs:151
`- py/reads.rs:369 close, or drop: the last Arc frees rows and maps; no code of its own runs
```

A view stays readable after `close` of the store, and fails with `StorePoisoned` once a write of the store has failed (`store/view.rs:333`). After a compaction it is the only owner of the old index (`store/view.rs:329`).

## C. Adapters

Short forms for this table: `lc:N`, `li:N`, `mem0:N` and `ids:N` are lines of `langchain.py`, `llamaindex.py`, `mem0.py` and `_ids.py` in `python/ultrafine_vec/integrations/`; `rig:N` and `co:N` are lines of `lib.rs` and `coalesce.rs` in `crates/rig-ultrafine/src/`.

| Adapter | Opens with | `VerifiedStore` methods | Translation |
|---|---|---|---|
| LangChain lc:55 | `open_or_create` lc:77, `in_memory` lc:86, `load` lc:326 | `upsert` lc:131, `clear` lc:165, `delete` lc:167, `get_many` lc:171, `list` lc:182, `search` lc:207, `search_mmr` lc:271, `save` lc:315 | String id to `RecordId` ids:31, the original kept in the payload ids:37; dict filter to `eq`, `in`, `and` lc:41; a callable filter reads every record and passes `allowed_ids` lc:182; threshold on the raw score lc:213 |
| LlamaIndex li:96 | `open_or_create` li:144, `in_memory` li:153, `load` li:295 | `upsert` li:176, `delete_by_doc_id` li:186, `delete_by_filter` li:199, `list` li:202, `delete` li:204, `clear` li:207, `get_many` li:218, `search` li:247, `search_mmr` li:251, `save` li:283 | `ref_doc_id` becomes the doc id li:180; `MetadataFilters` to a filter expression li:74; empty `node_ids` means no restriction li:242; async methods run in a thread li:319 |
| mem0 mem0:170 | `open_or_create` mem0:230, one directory per collection, or `in_memory` mem0:239 | `create_payload_index` mem0:247, `upsert` mem0:266, `search` mem0:283, `search_batch` mem0:298, `delete` mem0:303, `update` mem0:318, `get` mem0:326, `info` mem0:358, `list` mem0:375, `close` mem0:347 | Keyword indexes on the session keys mem0:41; filters to a filter expression mem0:117; string ids as in LangChain mem0:269; `delete_col` closes the store and removes its directory mem0:352 |
| Rig rig:95 | `in_memory` rig:151, `open_or_create` rig:166, `load` rig:181 | `replace_documents` rig:321, `save` rig:205, `search` co:188, `search_batch` co:194 | Record id is the name `{doc_id}#{i}` rig:313; hits deduplicated by document rig:227; `Eq`, `Gt`, `Lt`, `And`, `Or` rig:79; concurrent queries share a batch, at most 8 without a filter rig:62 and 64 with the same filter rig:66 |
