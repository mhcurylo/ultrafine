# rig-ultrafine

[![crates.io](https://img.shields.io/badge/crates.io-rig--ultrafine-e6822a?logo=rust)](https://crates.io/crates/rig-ultrafine)
[![docs.rs](https://img.shields.io/badge/docs.rs-rig--ultrafine-66c2a5?logo=docsdotrs)](https://docs.rs/rig-ultrafine)
[![Rust >=1.97.1](https://img.shields.io/badge/rust-%3E%3D1.97.1-orange?logo=rust)](https://github.com/mhcurylo/ultrafine/blob/main/Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

[Rig](https://github.com/0xPlaygrounds/rig) `VectorStoreIndex` and `InsertDocuments` adapter for [`ultrafine-vec`](https://github.com/mhcurylo/ultrafine), a deterministic embedded vector database.

For the same documents and query vector, `top_n` returns the same hits in the same order, whatever the insertion order, thread count or batching. Give each document an `id`: without one it gets a random id, and equal scores can then come back in another order after a rebuild.

Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` unlocks Rig's blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations. Blocking store operations run in `tokio::task::spawn_blocking`, and concurrent `top_n` / `top_n_ids` queries are coalesced into shared `search_batch` scans: up to 8 unfiltered queries, or up to 64 with an identical filter.

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Rust: `>= 1.97.1`, as `rig-core` requires
- Windows is not supported.

## Install

```sh
cargo add rig-ultrafine
```

## Quickstart

```rust,no_run
use std::sync::Arc;
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use rig_ultrafine::UltrafineVectorStore;
use ultrafine_vec::{Metric, VerifiedStore};

// Wrap an in-memory or persisted VerifiedStore with a Rig embedding model:
let store = Arc::new(VerifiedStore::in_memory(None, Metric::Cosine)?);
let vs = UltrafineVectorStore::new(store, embedding_model);
vs.insert_documents(documents).await?;
let hits = vs.top_n::<MyDoc>(request).await?;
```

See the runnable examples in [`crates/rig-ultrafine/examples/`](https://github.com/mhcurylo/ultrafine/tree/main/crates/rig-ultrafine/examples) and [`crates/rig-ultrafine/tests/`](https://github.com/mhcurylo/ultrafine/tree/main/crates/rig-ultrafine/tests).

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormat`, leaving the directory unchanged. `0.5.0` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST`, `pip install ultrafine-migrate` or `cargo install --locked ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores. `VerifiedStore::list_page` and `VerifiedStore::upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: search cost grows linearly with the corpus. From about 100k vectors, HNSW indexes are faster, but approximate and dependent on insertion history.
- Results are exact relative to the `INT16` reference vectors, not the original floats.

## Links

- Source & documentation: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Core crate: [`ultrafine-vec`](https://crates.io/crates/ultrafine-vec)
- Benchmarks: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)
- Determinism: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
- Issues: [github.com/mhcurylo/ultrafine/issues](https://github.com/mhcurylo/ultrafine/issues)
