# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
