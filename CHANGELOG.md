# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.2] - unreleased

A performance release. It is a drop-in replacement for `0.5.0` and `0.5.1`: the API and the on-disk formats are the same, and searches return the same hits, scores, certificates and `state_hash` values.

The figures below come from A/B runs of each change on Google Cloud (Intel `c4` on 4 threads, AMD `c4d` on 4 threads, arm `c4a` on 8 threads). Full release numbers will be added after `0.5.2-rc.2` is benchmarked.

### Faster
- **Filtered and allow-list searches with expired records:** when a filter or `allowed_ids` / `allowed_doc_ids` leaves fewer rows than have expired, expiry is checked only for those rows instead of collecting every expired row first. Measured on 1M × 768 with 50,000 expired records: 10 `allowed_ids` drops from 1.6–1.8 ms to 5–7 µs (246x to 291x), 0.01% filters are 52x to 139x faster, 1% filters 3.0x to 4.7x, and 10% numeric filters 1.3x to 1.6x. Unfiltered searches are unchanged.
- **Compound `and` filters with `in`, `nin`, `any` or `ne` on indexed numeric or datetime fields:** multiple values are checked in one pass over the remaining rows instead of once per value, and small matches are scanned directly. Measured on 1M rows with a 5% candidate set: `nin` with 50 values is 1.7x to 6.5x faster (768 dimensions); with 500 values, 10x to 39x faster (768 dimensions) and 29x to 43x faster (128 dimensions).
- **Equality filters on indexed integer, float or datetime fields, and all bitmap-filtered scans:** clean single-key `eq` filters scan the sorted slot slice directly without building a bitmap, and general bitmap scans extract matching row IDs in batches (`next_many`) instead of one at a time. Measured on 1M rows (128 and 768 dimensions, 1 thread and all cores): single-key `eq` is 1.12x to 1.34x faster at 768 dimensions (0.1% and 1% filters) and 1.12x to 1.98x faster at 128 dimensions; general bitmap scans (ranges, keywords, compound filters, dirty overlays) are 1.03x to 1.08x faster in geomean (up to 1.49x).
- **Multi-threaded searches with broad filters:** matching rows are streamed directly to worker threads instead of copied into a temporary list on one thread first. Measured on 1M rows with 10% and 50% scattered filters: single queries are 1.14x to 1.25x faster (up to 1.35x) at 768 dimensions and 1.53x to 1.77x (up to 2.22x) at 128 dimensions; batches of 2 to 8 queries are 1.11x to 1.31x faster at 768 dimensions and 1.36x to 1.73x at 128 dimensions; batches of 32 are 1.05x to 1.21x faster.
- **Unfiltered searches with deleted or expired records:** skips blocks of 128 dead rows without scoring them and checks dead rows with bitmasks. Measured on 1M rows (128 and 768 dimensions, cosine and L2): 1.40x to 1.47x faster (up to 1.97x) when a contiguous quarter of the store is dead, and 1.01x to 1.03x faster for 2% and 25% scattered dead rows. Stores with no dead rows are unchanged.
- **Multi-threaded `search_batch` (8 or more queries):** per-thread scan results are merged and finished per query in parallel instead of combined on one thread first. Measured on 1M × 768 cosine (batches of 8, 64 and 256, `k = 10` with and without `dedup_by_doc_id` and `k = 100`, unfiltered and 1% filter): 1.08x to 1.09x faster on Intel and AMD (1.10x to 1.11x from 64 queries up) and 1.14x to 1.15x faster on arm.
- **Searches with `k >= 16` or `dedup_by_doc_id`:** tracks candidate bounds in a binary heap instead of a sorted array once more than 16 entries are kept. Measured on 100k to 1M rows: 1.01x to 1.06x faster across `k = 10` with `dedup_by_doc_id`, `k = 50` and `k = 100`, and 1.08x to 1.16x faster for parallel batches of 8 at `k = 100`.
- **Unfiltered batches of 4 or more queries on arm:** prefetches each 4-row metadata block in one sweep. Measured on `c4a` across 128 to 1,536 dimensions: 1.01x to 1.05x faster (1.04x to 1.05x at 128 dimensions, batch of 4).
- **1-thread unfiltered queries on arm (`c4a`):** aligns the query and Stage-1 centre buffers to 1,024 bytes on `aarch64`, removing a Neoverse V2 stack-offset cache conflict that caused ~15% bimodal slowdowns across processes (`0/16` slow stack offsets across 100k × 768, 100k × 1,536 and 1M × 768; 20/20 fast ASLR runs at 1M × 768), and avoids parallel-only allocations on single-threaded scans.
- **Pass-2 exact rescoring on filtered queries:** prefetches the next boundary row into L1 while scoring the current one and detects the SIMD tier once per query. Measured on 1M × 768 with a 1% scattered filter: 1.05x to 1.06x faster on AMD (`c4d`) and 1.01x to 1.02x on Intel and arm at `k = 100`, and 1.01x to 1.02x at `k = 10` on x86, with no regressions on unfiltered scans.

### Upgrade
Nothing to migrate. `0.5.0`, `0.5.1` and `0.5.2` open each other's stores, so you can also go back.

## [0.5.1] - 2026-12-28

A bug fix release for crash safety. It is a drop-in replacement for `0.5.0`: the API and the on-disk formats are the same, and searches return the same hits, scores, certificates and `state_hash` values. The code of searches is unchanged, so it was not benchmarked again; the figures in the documentation are those of `0.5.0-rc.1`.

### Fixed
- **An acknowledged write could be lost after a failed sync.** When a sync of the write-ahead log failed, and the store was then closed, opened again without a reboot and written to, a power loss could remove the new writes, with `fsync_policy="every_op"` too. On ext4 the store then opened without an error. Now opening a store for writing copies the log to a new file, syncs it and puts it in place of the old one. With `0.5.0` and earlier, call `checkpoint()` directly after you open a store again that had failed with `StorePoisoned`.
- **An interrupted first save blocked its directory.** After a power loss or a killed process during the first save of a store, `open_or_create` and `create` could refuse the directory with `CorruptIndex` until its files were moved away, although no write had returned. They now start again there. A store that lost its `manifest.json` is refused as before, and so is a directory that `0.5.0` or earlier left this way. The first save of a store syncs its directory once more.
- **Documentation of `in` and `nin`:** on a list field they compare the elements of the list, not the list itself. `eq` compares the whole list. The documentation said that `in` does both.

### Added
- **Examples for `rig-ultrafine`:** the README shows an agent that uses the store, search and filters; `filtering` and `batching` run with a local embedding model.

### Changed
- **Opening a store for writing** takes longer when its write-ahead log holds writes, also after a clean `close()`: about 2 ms with one write in the log and 40 to 75 ms with a full log of 16 MiB (median, `c4d-standard-8`, 40 GB Hyperdisk Balanced with default throughput; the slowest of 84 opens with a full log took 0.4 s). It needs free disk space for the copy. A store that was checkpointed after its last write is opened as before, and so is every read-only store.

## [0.5.0] - 2026-12-28

Filtered search is several times faster. Searches return the same hits, scores, certificates and `state_hash` values as in `0.4.1`. The API is compatible, except that `VerifiedIndex` is no longer public.

**Before you upgrade:** `0.5.0` opens stores of `0.4.0` and `0.4.1` directly, but `0.4.1` cannot open a store once `0.5.0` has saved to it. Keep a copy if you may need to go back; see **How to upgrade**. If you use `VerifiedIndex`, read **Removed**.

Speed relative to `0.4.1` (2.0x: half the time), cosine, `k = 10`, all cores:

| | Zen 5 (`c4d`, 4 cores) | Zen 3 (`c2d`, 4 cores) | Intel (`c4`, 4 cores) | arm (`c4a`, 8 cores) | Mac (M5, 4 threads) |
|---|---|---|---|---|---|
| **With a filter** | | | | | |
| One query, 1% of 1M rows | 8.0x | 9.7x | 3.4x | 3.3x | 6.5x |
| Batch of 8, 1% of 1M rows | 4.9x | 3.5x | 3.3x | 2.6x | 4.9x |
| One query, a tenant with about 4,000 of 1M rows | 6.7x | 5.2x | 9.8x | 5.2x | 3.9x |
| One query, a tenant with about 65,000 of 1M rows | 5.5x | 4.3x | 7.7x | 3.8x | 4.6x |
| **Without a filter** | | | | | |
| One query, 1M rows | 1.02x | 1.02x | **0.97x** | 1.25x | 1.05x |
| Batch of 8, 1M rows | **0.99x** | **0.89x** | 1.12x | 1.17x | 1.08x |
| Batch of 8, 128 dimensions, L2 | 1.4x | 1.15x | 2.3x | 1.9x | 1.7x |
| **Other** | | | | | |
| Adding 1M rows to a store | 1.9x | 1.8x | 1.6x | 1.2x | not measured |

Rows have 768 dimensions unless the table says otherwise, and the tenants' rows are scattered over the store (no `cluster_by`). The row with 128 dimensions uses 1M rows, on the Mac 500k. The first six rows of `c4d`, `c4` and `c4a` are those of `0.5.0-rc.1`; all 78 searches measured on these machines are in [`bench/report-0.5.0.md`](bench/report-0.5.0.md). The other figures are of commit `db25efb`, loading from disk of a later one.

### Faster
- **Filters that match scattered rows** gain most, because the compressed vector of each row now lies in one piece in memory. Before, 16 rows were interleaved, and reading one meant loading parts of its neighbours. This helps most when you filter by tenant or category in a store that is not clustered by that field.
- **Filters with many values** (`in`, `nin`, `any` on an indexed field): evaluating 500 values over 1M rows takes 0.2 instead of 5.4 ms on text and 1.1 instead of 6.1 ms on numbers (Apple M5).
- **Batches without a filter, and single cosine queries,** skip 16 rows at once when none of them can reach the top `k`. Vectors with few dimensions gain most.
- **Building an index and adding rows:** converting vectors to the compressed form is faster. Adding 1M rows of 768 dimensions to a store takes 2.6 instead of 4.9 s on Zen 5, 4.4 instead of 6.9 s on Intel and 2.4 instead of 2.9 s on arm. One vector of 768 values takes 1.2 instead of 7.5 µs on AMD, 1.9 instead of 10.9 µs on Intel and 1.9 instead of 2.9 µs on arm.
- **Hybrid search:** 1.1x to 1.4x faster on the servers over 5,000 and 58,000 records.
- **Loading a saved index:** when the file is in the page cache, 1M rows of 768 dimensions load 1.1x faster on AMD, 1.2x on Intel and 1.4x on arm. From disk the time is the same as before.
- **Large filtered batches on Linux:** a memory-mapped store sends the kernel fewer read-ahead requests.

### Slower in some cases
- **One query without a filter over 1M rows on Intel, all cores:** 1% to 3% slower, and 3% to 5% with one caller per core. Batches are faster.
- **Batches of 8 without a filter over 1M rows on Zen 5:** 1% to 2% slower. Batches of 256 are 1.3x faster.
- **Batches without a filter on Zen 3,** which has no AVX-512: 11% slower at 1M rows of 768 dimensions, 6% with L2.
- **200 dimensions, no filter, 100k rows:** on Zen 3 all searches take 15% to 22% longer, for example 0.42 instead of 0.36 ms for one query on 4 threads. On arm one query on 8 threads takes 0.25 instead of 0.20 ms, and on Intel one query on one thread 0.99 instead of 0.77 ms. One reason is the padding described in **Changed**.
- **One query without a filter on one thread of an M5:** 8% slower at 100k rows of 1536 dimensions and 12% slower at 500k rows of 128 dimensions with L2. The servers are faster in these searches.
- **Batches of 8 without a filter at 1536 dimensions on Intel:** 12% slower with 500k rows. This compares only the old and the new memory layout, not the two releases.

### Changed
- **Memory at some vector sizes:** compressed vectors are padded to a multiple of 128 dimensions, before to a multiple of 32. Nothing changes at 128, 256, 384, 512, 768, 1024, 1536 and 3072 dimensions. Other sizes take more memory and disk space:

  | Dimensions | Bytes per row in `0.4.1` | Bytes per row in `0.5.0` |
  |---|---|---|
  | 64 | 88 | 160 |
  | 200 | 268 | 304 |
  | 300 | 376 | 448 |
  | 960 | 1,096 | 1,168 |

- **`cluster_by` matters less,** because searches in stores without it are so much faster. It still helps: one query over a tenant of 4,000 or 65,000 of 1M rows is 1.6x to 2.3x faster with it on the servers of `c4`, `c4d` and `c4a`, before 6x to 11x.
- **File formats:** stores are written as format version 3, with `index.ufv` version 5 and write-ahead log version 4. `UnsupportedFormat.supported` is the newest version that can be read. The log of a `0.4.x` store is read and continued as it is until the first checkpoint.
- **A forked child can only search a store it inherited.** Writes, checkpoints, compactions, checks, copies and `close` fail there with `ForkedStore` (`ReadOnlyStoreError` in Python), also with `threads=1` and for in-memory stores. Before, a child and its parent could overwrite each other's writes. Open the store in the child instead, after the parent closed it.
- **Rust version:** `ultrafine-vec` needs Rust 1.90, `rig-ultrafine` 1.97.1 and `ultrafine-migrate` 1.98, because their dependencies do. `0.4.1` declared 1.89, which was too low. The Python wheels need no Rust.
- **`snapshot` and `save` refuse a destination inside the store directory,** as `backup` does.

### Added
- **Python:** a `SearchCertificate` can be pickled and copied, and so can a whole search result. Certificates with equal fields are equal; before, only the same object was.
- **Python:** `VerifiedStore.in_memory` accepts `sparse_scale` and `auto_compact_tombstone_ratio`; `StoreView` exposes `sparse_scale`; `SparseIntInput` types the integer sparse weights of `upsert_exact`; the LangChain, LlamaIndex and Mem0 adapters accept `threads=` and support `close()` and `with` blocks.
- **Rust:** `VerifiedStore`, `StoreView` and `StoreManager` implement `Debug`; added `VerifiedStore::is_mmap_backed()` and `FilterExpr::wildcard()`.
- **`ultrafine-migrate`** also converts a directory written by `VerifiedIndex.save`, of any release up to `0.4.1`, to a store. See **Removed**.
- **Guide:** `PYTHON_LIBRARY.md` covers filters and auto-indexing, TTL (`expires_at_ms`), durability, recovery and admin calls, the exception hierarchy, `asyncio`, and notes for users of FAISS and Qdrant. It has examples for the LangChain, LlamaIndex and Mem0 adapters, and the test suite runs every Python example of the guide and the READMEs.

### Removed
- **`VerifiedIndex` is no longer public,** in Python and in Rust. It is still the engine inside every `VerifiedStore`. A cosine store with row numbers as ids gives the same hits in the same order:

  ```python
  store = VerifiedStore(dim=matrix.shape[1], metric="cosine")
  store.upsert(matrix, ids=range(len(matrix)))
  hits, certificate = store.search(query, k=10)             # was index.search
  hits, certificate = store.search(query, k=10, allowed_ids=rows)  # was index.search_filtered
  rows = [hit["id"] for hit in hits]
  cosines = [hit["raw_score"] for hit in hits]
  ```

  A directory written by `VerifiedIndex.save` cannot be opened any more. Convert it with `uvx ultrafine-migrate SRC DST`:

  - The result is a cosine store. The ids are the row numbers, the payloads are empty, and searches return the same rows in the same order.
  - The index did not keep the lengths of the vectors, so every record gets norm 1 (a zero vector 0).
  - An index with rows that are not unit vectors is refused, because its scores were not cosines. `0.3.0` and earlier stored vectors as they were given. Build a store from the original vectors instead.
- **What belonged to it:** in Python `SearchTimings` and `UltrafineIndexError`; in Rust `VerifiedIndexBuilder`, `PassTimings`, `SearchResult`, `TILE_DOCS`, `quantize_f32_to_i16_padded` and `quantize_f64_to_i16_padded` (`quantize_f32_to_i16` stays public). The Rust error variants `BufferLengthMismatch`, `MaskLengthMismatch`, `OutOfBoundsId` and `DuplicateAllowedId` are gone too: no store call returned them.

### Fixed
- **Relative paths:** a store opened by a relative path stays in its directory when the process changes its working directory. Before, the next checkpoint went to, and could replace, a store in the new one.
- **Damaged vectors are not copied:** `checkpoint`, `compact`, `snapshot` and `save` fail with `CorruptIndex` when a stored vector they copy does not match its checksum. Before, the copy got a valid checksum and `verify` no longer found the damage. Until such a store is restored from a backup it accepts writes, but not every checkpoint succeeds.
- **Damage found at open:** `sparse.bin` is checked at every open, and `exact_i16.bin` when it is read into memory (`mmap=False`).
- **Lost `manifest.json`:** opening or creating a store in a directory with the files of a store but no `manifest.json` fails with `CorruptIndex`. Before, `open_or_create` deleted those files.
- **`delete_collection`** that is interrupted no longer keeps the manager from opening the other collections. Creating the collection again removes what is left.
- **Write-ahead log:** a log that was cut inside its header, or that misses a write in the middle, is refused with `CorruptWal`. Before, the store opened without the lost writes. An interrupted write is no longer taken for damage because of the bytes in its `doc_id`.
- **A thread limit on one search** (`threads=` in Python, `with_threads` in Rust) holds for every store. Before, a store filled by many writes could use more threads than the limit, up to its whole pool.
- **The first filter on a field** no longer blocks other searches while the index of that field is built. This also holds for a `StoreView` and for `delete_by_filter`.
- **`search_batch(filters=...)` with one filter for all queries** uses all threads also when the filter matches fewer than 8,192 rows, as `filter=` does.
- **`rig-ultrafine`:** a search on a Tokio runtime that was shutting down, or outside of one, could leave every later search waiting forever. Now only that search fails. Concurrent searches with different thread limits no longer share a batch.
- **Documentation of `save()` and `snapshot()`:** they replace a store that is already in the target directory, and the documentation did not say so. `backup()` refuses a directory that is not empty.
- **Documentation of `SearchCertificate.k` in Python:** it is the size of the set the scan decided, which is more than the requested `k` with `dedup_by_doc_id` or `score_threshold`.
- Opening a directory that holds no store names the directory in the error. In Python it is still a `FileNotFoundError`, but without an `errno`, as for a missing directory.
- `store_from_texts` raises `UltrafineValueError` for its own checks. It is a `ValueError`, as before.
- The Python classes `VerifiedStore` and `SearchCertificate` name `ultrafine_vec` as their module, not `builtins`.
- `BLOCK_SIZE` and `S_REF` are typed `Final`, so mypy refuses to assign to them.
- **Python typing and runtime docstrings:** `VerifiedStore(...)` stubs reject directory-only options without `path`; `upsert_exact` requires integer sparse weights in its stub; `UltrafineLlamaIndexVectorStore` validates `metric` and `durability` as `Metric` and `Durability`; `help(VerifiedStore)` includes the constructor docstring and exception classes carry their full stub docstrings.
- A damaged sparse `index.ufv` that claims more rows than fit in memory now gives an error when it is loaded. Before, it could end the process.

### How to upgrade
1. **Make a copy if you may need to go back.** Close the store and copy its directory, or call `backup()` right after you open it with `0.5.0`: it copies the files as they are. `snapshot()` and `save()` to another directory write the new format.
2. **Install `0.5.0` and open your stores.** Nothing needs to be converted.
3. **Optional: call `compact()`.** Until then the old files are converted in memory every time the store is opened, which takes 0.2 to 0.4 s for 1M rows of 768 dimensions.

When does a store become unreadable for `0.4.1`? At its first checkpoint or compaction. Checkpoints also run on their own, by default after 4,096 operations or 16 MiB of changes, and whenever you create or drop a payload index. `0.4.1` then reports `UnsupportedFormatError` and leaves the store as it is.

Coming from `0.2.x` or `0.3.x`? Run `ultrafine-migrate` first, as before. It refuses stores of `0.4.0` and later, because they need no conversion.

Do you have directories written by `VerifiedIndex.save`? Convert them with `ultrafine-migrate`, also those of `0.4.x`; see **Removed**.

## [0.4.1] - 2026-12-24

A speed and memory release. It is a drop-in replacement for `0.4.0`: the API and the on-disk formats are the same, and searches return the same hits, scores, certificates and `state_hash` values. A few searches are slower; they are listed under **Slower in some cases**.

Speed relative to `0.4.0` on Google Cloud (1.40x: 40% more queries per second). Each cell compares builds on the same machine:

| Search | arm (`c4a`) | AMD (`c4d`) | Intel (`c4`) |
|---|---|---|---|
| Batch of 8, no filter, 1M rows, 1 thread | 1.50x | 1.79x | 1.56x |
| Batch of 8, no filter, 1M rows, all cores | 1.45x | 1.15x | 1.49x |
| One query, random 1% filter, 1M rows, 1 thread | 1.40x | 1.44x | 1.13x |
| One query, random 1% filter, 1M rows, all cores | 1.40x | **0.92x** | 1.16x |
| One query, L2, SIFT 1M, 1 thread | 1.38x | 1.47x | 1.62x |
| One query, Dot, SIFT 1M, 1 thread | 1.22x | 1.36x | 1.47x |

Rows have 768 dimensions (arXiv) except SIFT, which has 128. Each row was measured when its change was made. The finished release against `0.4.0`, 82 searches on one arm and one AMD machine: [`bench/report-0.4.1.md`](bench/report-0.4.1.md).

### Faster
- **Batches:** `search_batch` without a filter has 15% to 79% higher throughput in batches of 8, at 100k and 1M rows. Apple chips with `i8mm` gain from 4 queries up.
- **One query without a filter on AVX-512 VNNI CPUs:** At 1M rows on Intel, p50 falls from 81.1 to 58.2 ms on one thread and from 21.3 to 15.8 ms on four. On AMD it is about 20% lower on one thread and unchanged on four.
- **One query with a filter that matches scattered rows:** The table has a random 1% filter. For one tenant's rows in a store that is not clustered by tenant, the gain on arm with 8 threads is 1.46x at about 4,000 rows and 1.10x at about 65,000. When the filter matches every 100th row exactly, it is only about 1.05x on arm.
- **L2 and Dot without a filter:** The scan skips 16 rows at once when their norms show that none can reach the top `k`. SIFT gains are in the table; L2 at 768 dimensions gains 3% to 11%. This takes 250 KB of memory per 1M rows.
- **Sparse search with a filter:** Up to twice as fast. With 58 query terms over 57,638 records on one thread, a search that keeps 300 records takes 230 instead of 448 µs on AMD and 264 instead of 447 µs on arm.
- **`eq` filters on indexed keyword and boolean fields:** Searches and `count` read the index in place instead of copying the matching row set.

### Smaller
- **Keyword indexes:** An index over 1M distinct 36-byte strings takes 52 to 70 MB instead of 614 MB. With 1M records over 100k strings it takes 82 MB instead of 164 MB. The longest write that folds pending index changes falls from 212 to 5 ms in memory, and `in` filters over 100 strings are about 30% faster (Apple M5).

### Slower in some cases
- **One query with a 1% or 5% filter at 1M rows, all 4 AMD cores busy:** 5% to 8% slower. On one thread the 1% filter is 1.44x faster.
- **Batches of 2:** up to 6% slower at 1M rows on 4 AMD cores, and about 12% slower on Intel with a 10% filter at 100k rows.
- **L2 where norms vary widely between neighbouring rows:** 10% slower on AMD with one thread and 6% slower on Intel on all cores, with norms scaled by 0.5 to 1.5.
- **Sparse search without a filter:** 4% to 5% slower on arm with one thread (0.360 to 0.379 ms over 57,638 records). Hybrid search over the same records is 2% slower on 8 threads and unchanged on one. On AMD with one thread, 0.4.1 is 12% slower than the published `0.4.0` wheel, but 15% faster than `0.4.0` built on the same machine.
- **Very short tenant searches in a clustered store, 8 callers at once on arm:** 1 to 2 µs slower (24 to 26 µs).
- **Writes to a keyword index in memory:** about once per 125k changes, one write rebuilds the index arrays, which takes about 17 ms at 1M distinct strings.

### Changed
- **`postings_scored`:** A filtered `search_sparse` reads only the postings between the first and the last allowed row, so this count can differ from `0.4.0`.

### Fixed
- **Searches in forked processes no longer hang.** A process forked after its parent had started a thread pool waited forever on its first parallel call. In the child, stores and indexes of that pool now work on the calling thread, with the same results. A child that is forked before the pool starts, or that opens its own store with `threads=n`, still runs in parallel.
  - Two cases remain unsafe: forking while another thread is in a call on the store, and forking a Rust program that started rayon's global pool itself and had not yet used this crate (see `ThreadBudget::Global`).

### Upgrade
Nothing to migrate. `0.4.0` and `0.4.1` open each other's stores, so you can also go back.

## [0.4.0] - 2026-12-23

A breaking release. The Rust and Python APIs are stricter, directory stores are WAL-logged by default, record IDs are integers or UUIDs, and the on-disk store and index formats have been upgraded. Existing `0.2.x` and `0.3.x` stores can be migrated with `ultrafine-migrate` or rebuilt—see **Upgrade** below.

### Added
- **`ultrafine-migrate`:** Migration crate and CLI for converting `0.2.x` and `0.3.x` stores to the `0.4.0` format (expired records that were not purged are kept; a store with a record whose `expires_at_ms` is 0 is refused).
- **Consistent read views (`store.view()` / `StoreView`):** Run multiple reads—such as dense + sparse searches fused with `rrf_fuse` followed by `get_many`—against one consistent snapshot while writers continue.
- **Payload-free search (`with_payload=False` / `.with_payload(false)`):** Skip reading payloads during search when only IDs and scores are needed (used by `rig-ultrafine` for `top_n_ids`).
- **Atomic multi-chunk replacement (`replace_documents`):** Upsert a new version of a multi-record document and remove leftover chunks from the previous version in one write.
- **Non-fatal maintenance visibility (`StoreStats::maintenance_error`):** Exposes failed automatic compaction, checkpoint, or disk-fold errors until cleared by a subsequent success.
- **Python ergonomics & typing:** Plain-dict filters (`FilterDict` with `JsonInput` values), `pathlib.Path` arguments, full top-level type exports with `help()` docstrings, `search_batch` option parity, `search_mmr` thresholds and `dedup_by_doc_id`, native `float64` support on `VerifiedIndex`, and a typed `SearchTimings` return dict for `search_timed`.
- **Rust ergonomics:** `f64` query methods on `VerifiedIndex`, `FilterExpr` constructors (`eq`, `and`, `or`, `!`) with `FilterValue`, `FromStr`/`Display` for `Metric`, `FieldIndexType`, and `FsyncPolicy`, and full public API documentation.

### Changed
- **Integer and UUID record IDs:** Record IDs are now `u64` integers or UUIDs instead of arbitrary strings, reducing memory usage and breaking score ties numerically (`9` before `10`). Use `record_id_from_name(name)` (`RecordId::from_name`) to hash arbitrary strings; the LangChain, LlamaIndex, and Mem0 adapters continue to accept and return any string.
- **On-disk formats:** Store format v2, WAL v3 (records `durable_seq` per frame and refuses damaged synced frames with `CorruptWal` instead of silently truncating), and `index.ufv` v4 (CRC32 trailer verified on `VerifiedIndex::load`). Older stores are refused untouched with `UnsupportedFormat` (`UnsupportedFormatError`); older standalone `VerifiedIndex` directories fail with `CorruptIndex` (`CorruptIndexError`).
- **Durability and mmap defaults:** `durability="wal"` (default) or `"manual"` (`Durability` in Rust) replaces `auto_persist`. `mmap` is enabled by default.
- **Scoped poisoning & maintenance backoff:** Failed pre-commit compactions, checkpoints, and disk folds leave the store usable and retry with automatic backoff instead of poisoning the handle; only failures where RAM and disk may have diverged poison the store.
- **Stricter input validation:**
  - Payloads must be JSON objects (`Payload` / `payload!` in Rust), capped at 64 nesting levels; dimensions are bounded to `1..=16_777_216`.
  - Python option names match exactly (`"dot"` and `"cosine"`, not `"ip"` or `" COSINE "`; Mem0 still accepts `"euclidean"` and `"inner_product"`).
  - Python rejects `bool` as a number and `bytes`/`bytearray`/`memoryview` as integer sequences or JSON at any nesting depth, enforces C-contiguous `float32`/`float64` NumPy arrays, rejects disk-only options when `path` is omitted, and rejects empty `update()` calls.
  - Adapters reject reserved metadata keys (`"__ultrafine_id__"`, `"__ultrafine_page_content__"`) and duplicate logical filter aliases in Mem0 (`AND` + `$and`, etc.).
- **Python API & type-checker parity:** Options are keyword-only (including Mem0), `path` is the first positional argument, search results are named tuples (still unpacking as `(hits, certificate)`), search hit `payload` is `None` when `with_payload=False`, cursors and `ListPageWithVectors` are typed, and stubs are verified across `mypy`, `basedpyright`, `ty`, and `pyrefly`.
- **Rust API & SemVer hardening:** `VerifiedStore::options()` replaces separate constructors and `StoreConfig`; all reads return `Result`; `f32`/`f64` share generic methods; `update` splits into `update`, `update_vector`, and `update_payload`; `TiePolicy`, `SparseSearchOptions`, `HybridSearchOptions`, and `MmrSearchOptions` replace loose option combinations; `ThreadPool`, `ListCursor`, and `ScrubCursor` are opaque; and public structs/enums are `#[non_exhaustive]`.
- **Scores & hashes:** `score` and `raw_score` can differ in their last digits from `0.3.2`, and `state_hash` values change for every store.

### Fixed
- **L2 thresholds:** `threshold_on_raw` on L2 stores and LangChain's `score_threshold` on L2 stores now return near records (`<= distance`) instead of far records.
- **NumPy buffer safety & layout:** Fortran-ordered (`matrix.T`) and non-C-contiguous arrays now raise a clear error instead of silently reading vectors in the wrong order, and `VerifiedIndex` copies borrowed NumPy buffers under the GIL (streaming `from_numpy` in 12 MiB chunks) instead of reading Python memory after releasing the GIL.
- **Locking & closed handles:** Locked target directories before manifest/emptiness checks on `create()` and `backup()`, added inode verification to shared read-only locks (`acquire_shared`), made `verify()` and `scrub()` fail with `StoreClosed` on closed handles, and prevented Rayon fan-out while holding the writer lock.
- **Indexing, payloads & persistence edge cases:** Deduplicated repeated array values in keyword payload indexes, rejected self-referential Python payloads cleanly instead of crashing, handled non-ASCII UTC offsets safely in datetime filters, used atomic temp-file renames for empty mmap builds and device/inode checks in `save()`, and evaluated batch filter groups against one consistent clock reading.
- **Adapters:** Fixed Mem0 `search_batch` crashing on `numpy.ndarray` inputs and `rig-ultrafine` coalescing when multiple empty (`dim == 0`) queries arrive together.

### Upgrade
1. Migrate existing `0.2.x`/`0.3.x` stores into a new directory with `ultrafine-migrate`, or rebuild from source data (to preserve exact vectors without the CLI, export via `list_page(with_vectors=True)` under `0.3.2`, convert IDs, and import via `upsert_exact`).
2. Rebuild saved standalone `VerifiedIndex` directories from their vectors and save them again.
3. Review L2 `threshold_on_raw` and LangChain `score_threshold` usage now that near records are returned.
4. Update ID handling for `int` / `uuid.UUID` results (use `record_id_from_name` for arbitrary strings and store the original string in the payload if needed back).
5. Review bulk write workloads: writes sync to disk by default; use `durability="manual"` with `checkpoint()`, or a batched `fsync_policy`, for bulk ingest speed.
6. Wrap non-object payloads (e.g. `{"value": payload}`); in `rig-ultrafine`, insert structs with named fields rather than bare strings.
7. Recompute any stored `state_hash` values and do not compare floating-point scores bit-for-bit against `0.3.2`.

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
