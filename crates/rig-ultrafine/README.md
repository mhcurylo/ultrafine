# rig-ultrafine

[![crates.io](https://img.shields.io/crates/v/rig-ultrafine.svg)](https://crates.io/crates/rig-ultrafine)
[![docs.rs](https://img.shields.io/docsrs/rig-ultrafine)](https://docs.rs/rig-ultrafine)
[![Rust >=1.89](https://img.shields.io/badge/rust-%3E%3D1.89-orange?logo=rust)](https://github.com/mhcurylo/ultrafine/blob/main/Cargo.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/mhcurylo/ultrafine/ci.yml?branch=main&label=CI)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/mhcurylo/ultrafine)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
[![Rust coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmhcurylo%2Fultrafine%2Fbadges%2Frust.json)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

[Rig](https://github.com/0xPlaygrounds/rig) `VectorStoreIndex` and `InsertDocuments` adapter for [`ultrafine-vec`](https://github.com/mhcurylo/ultrafine), a deterministic embedded vector database.

For the same documents and query vector, `top_n` returns the same hits in the same order, whatever the insertion order, thread count or batching. Give each document an `id`: without one it gets a random id, and equal scores can then come back in another order after a rebuild.

Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` unlocks Rig's blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations. Blocking store operations run in `tokio::task::spawn_blocking`, and concurrent `top_n` / `top_n_ids` queries are coalesced into shared `search_batch` scans: up to 8 unfiltered queries, or up to 64 with an identical filter.

## Supported platforms

- Linux: `x86_64`, `aarch64`
- macOS: Apple Silicon (`arm64`), Intel (`x86_64`)
- Rust: `>= 1.89`
- Windows is not supported.

## Install

```sh
cargo add rig-ultrafine
```

## Usage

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

During `0.x`, on-disk store formats may change between minor releases. A build opens one format version and refuses any other with `UnsupportedFormat`, leaving the directory unchanged; `0.4.0` writes version 2 and does not open stores written by `0.3.x` or earlier. A migration tool, `ultrafine-migrate`, will ship with `0.4.0`: it converts `0.2.x` and `0.3.x` stores. `VerifiedStore::list_page` and `VerifiedStore::upsert_exact` provide logical export and import.

## Links

- Repository: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Core crate: [`ultrafine-vec`](https://crates.io/crates/ultrafine-vec)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
