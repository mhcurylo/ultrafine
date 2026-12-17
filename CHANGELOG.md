# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- `compact()` and auto-compaction build the new generation while searches keep running; searches wait only while it is swapped in (manifest rename and WAL rotation). Writes still wait for the whole compaction.
- `fsync_policy="every_op"`: a write is synced before it is applied, while searches keep running; searches no longer wait for the sync. A write is still durable before any reader sees it, and a failed sync still poisons the store, now with the write not applied.

### Fixed
- A write that fails on its input or on damaged stored data (a disk payload that fails its CRC, a full store) fails before anything is logged or applied, under every `fsync_policy`; previously a delete or overwrite could fail half-applied in memory, unlogged, with the store still open for writes. A failure while applying (an I/O fault after those checks) poisons the store.
- `fsync_policy="batched"`: the periodic WAL sync runs after the store lock is released, so searches and other writes no longer wait for it. The write that makes the sync due still returns only once it is durable, and a failed sync still poisons the store.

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
