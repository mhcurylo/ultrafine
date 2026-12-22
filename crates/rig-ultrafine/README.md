# rig-ultrafine

[![crates.io](https://img.shields.io/crates/v/rig-ultrafine.svg)](https://crates.io/crates/rig-ultrafine)
[![docs.rs](https://img.shields.io/docsrs/rig-ultrafine)](https://docs.rs/rig-ultrafine)
[![Rust >=1.89](https://img.shields.io/badge/rust-%3E%3D1.89-orange?logo=rust)](https://github.com/mhcurylo/ultrafine/blob/main/Cargo.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/mhcurylo/ultrafine/ci.yml?branch=main&label=CI)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/mhcurylo/ultrafine)](https://github.com/mhcurylo/ultrafine/blob/main/LICENSE)
[![Rust coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmhcurylo%2Fultrafine%2Fbadges%2Frust.json)](https://github.com/mhcurylo/ultrafine/actions/workflows/ci.yml)
![AI: Claude/Gemini](https://img.shields.io/badge/AI-Claude%2FGemini-8A2BE2)

[Rig](https://github.com/0xPlaygrounds/rig) `VectorStoreIndex` and `InsertDocuments` adapter for [`ultrafine-vec`](https://github.com/mhcurylo/ultrafine).

Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` unlocks Rig's blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations. Blocking store operations run in `tokio::task::spawn_blocking`, and concurrent `top_n` / `top_n_ids` queries with matching filters are coalesced into shared `search_batch` scans of up to 8 queries.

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

During `0.x`, on-disk store formats may change between minor releases, and a release that changes the format ships a tool that converts stores of the previous one. A build opens one format version and refuses any other with `UnsupportedFormat`, leaving the directory unchanged; `0.4.0` writes version 2 and does not open stores written by `0.3.x` or earlier. [`ultrafine-migrate`](https://github.com/mhcurylo/ultrafine/tree/main/crates/ultrafine-migrate) converts those (`cargo install --git https://github.com/mhcurylo/ultrafine --tag v0.4.0 ultrafine-migrate`, then `ultrafine-migrate SRC DST`); it leaves `SRC` unchanged and compares every record. `VerifiedStore::list_page` and `VerifiedStore::upsert_exact` provide logical export and import.

## Links

- Repository: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Core crate: [`ultrafine-vec`](https://crates.io/crates/ultrafine-vec)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
