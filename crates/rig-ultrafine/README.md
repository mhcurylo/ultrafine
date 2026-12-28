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
cargo add rig-ultrafine ultrafine-vec serde_json
cargo add rig-core@0.47 --features derive
cargo add rig-agent@0.47
cargo add serde --features derive
cargo add tokio --features macros,rt-multi-thread
```

## Quickstart

`embedder` is any Rig embedding model, for example one from `rig-fastembed`, and `llm` any completion model. Inserts and searches must run inside a Tokio runtime.

```rust,no_run
use rig_agent::AgentBuilder;
use rig_core::embeddings::EmbeddingsBuilder;
use rig_core::operation::{Completion, Embedding};
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use rig_core::{DynModel, Embed};
use rig_ultrafine::UltrafineVectorStore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use ultrafine_vec::{Metric, VerifiedStore};

#[derive(Clone, Serialize, Deserialize, Embed)]
struct Note {
    id: String,
    team: String,
    year: i32,
    #[embed]
    text: String,
}

async fn quickstart(
    embedder: DynModel<Embedding>,
    llm: DynModel<Completion>,
    notes: Vec<Note>,
) -> Result<(), Box<dyn std::error::Error>> {
    let options = VerifiedStore::options().metric(Metric::Cosine);
    let store = UltrafineVectorStore::in_memory(options, embedder.clone())?;
    // or on disk, in a directory that is created if needed:
    // let store = UltrafineVectorStore::open_or_create(options, "./db", embedder.clone())?;

    // insert
    let embedded = EmbeddingsBuilder::new(embedder).documents(notes)?.build().await?;
    store.insert_documents(embedded).await?;

    // agent: every prompt gets the 5 best documents as context
    let agent = AgentBuilder::new(llm.clone())
        .dynamic_context(5, store.clone())
        .build();
    println!("{}", agent.prompt("Where do backups go?").await?.output());

    // agent: the store is a tool, and the model decides when to search and for what
    let agent = AgentBuilder::new(llm).tool(store.clone()).build();
    println!("{}", agent.prompt("Who replaces the disks?").await?.output());

    // search
    let request = VectorSearchRequest::builder()
        .query("Where do backups go?")
        .samples(5)
        .build();
    for hit in store.top_n::<Note>(request).await? {
        println!("{:.3} {} {}", hit.score, hit.id, hit.document.text);
    }

    // search with a filter
    let filter = Filter::eq("team", json!("storage")).and(Filter::gt("year", json!(2024)));
    let request = VectorSearchRequest::builder()
        .query("Where do backups go?")
        .samples(5)
        .filter(filter)
        .build();
    for hit in store.top_n::<Note>(request).await? {
        println!("{:.3} {} {}", hit.score, hit.id, hit.document.text);
    }
    Ok(())
}
```

- **Inserts:** a document must serialize to a JSON object. One with an `id` that is already stored replaces that document. One `insert_documents` call is one atomic write.
- **Filters:** `eq`, `gt` and `lt`, combined with `and` and `or`, on the fields of the document (`a.b` for nested ones). The result is the exact top `samples` of the matching documents. A missing field or a value of another JSON type does not match. For `in`, `not` and others, search `store.store()` with an `ultrafine_vec::FilterExpr`.
- **Concurrent searches**, such as the requests of a server, share scans without extra code: those that arrive while a scan runs share the next one if they have the same `samples`, threshold and filter. To search a list of queries at once, see [`examples/batching.rs`](https://github.com/mhcurylo/ultrafine/blob/main/crates/rig-ultrafine/examples/batching.rs).

## Runnable examples

In a checkout of the [repository](https://github.com/mhcurylo/ultrafine/tree/main/crates/rig-ultrafine/examples), with a local embedding model that the first run downloads:

```sh
cargo run -p rig-ultrafine --features real-embed --example filtering
cargo run -p rig-ultrafine --features real-embed --example batching
```

## Performance

Queries per second at 8 concurrent requests, arXiv 100k × 768, k = 10, `rig-ultrafine` 0.5.0-rc.1 (same code as 0.5.0) against `rig-qdrant` 0.47 with a local Qdrant 1.20 server. Cells read Intel Xeon 8581C, 4 cores / AMD EPYC 9B45, 4 cores / arm Axion, 8 cores:

| Engine | No filter | 10% filter | 1% filter | Exact |
| :--- | ---: | ---: | ---: | :--- |
| **`rig-ultrafine`** | 3,704 / 2,769 / 4,858 | 11,764 / 14,105 / 12,664 | 34,837 / 47,006 / 32,156 | `INT16` |
| `rig-qdrant` exact | 156 / 263 / 520 | 1,421 / 1,972 / 2,076 | 9,194 / 18,020 / 10,024 | `FP32` |
| `rig-qdrant` HNSW+INT8 | 5,348 / 7,086 / 4,538 | 6,137 / 8,400 / 5,191 | 14,004 / 24,459 / 12,711 | no |

- **With a filter**, fewer rows are left to scan, so searches get faster and stay exact: `rig-ultrafine` serves 1.7x to 2.5x the queries of HNSW.
- **Without a filter**, concurrent queries share one pass over `INT8` codes, about 3.5x smaller than `FP32` vectors: 9x to 24x the queries of the exact `FP32` search. HNSW serves 1.4x as many as `rig-ultrafine` on Intel and 2.6x on AMD, and slightly fewer on arm. Its lead grows with the corpus, because `rig-ultrafine` scans all of it.

`rig-ultrafine` runs in the process; `rig-qdrant` calls the server over gRPC. One run per machine. Latencies: [`README.md`](https://github.com/mhcurylo/ultrafine/blob/main/README.md#rig).

## Format stability (`0.x`)

During `0.x`, on-disk store formats may change between minor releases. A build refuses a version it does not read with `UnsupportedFormat`, leaving the directory unchanged. `0.5.0` writes version 3 and also opens version 2 (`0.4.x`); its first checkpoint or compaction makes the store version 3, which `0.4.x` does not open. Stores written by `0.3.x` or earlier are not opened. A migration tool, `ultrafine-migrate` (`uvx ultrafine-migrate SRC DST`, `pip install ultrafine-migrate` or `cargo install --locked ultrafine-migrate`), converts `0.2.x` and `0.3.x` stores. `VerifiedStore::list_page` and `VerifiedStore::upsert_exact` provide logical export and import.

## Limits

- Single node, single writer, local filesystems only (advisory file lock).
- Exact scan: search cost grows linearly with the corpus. From about 100k vectors, HNSW indexes are usually faster on unfiltered queries.
- Results are exact relative to the `INT16` reference vectors, not the original floats.

## Links

- Source & documentation: [github.com/mhcurylo/ultrafine](https://github.com/mhcurylo/ultrafine)
- Core crate: [`ultrafine-vec`](https://crates.io/crates/ultrafine-vec)
- Benchmarks: [`bench/results.md`](https://github.com/mhcurylo/ultrafine/blob/main/bench/results.md)
- Determinism: [`DETERMINISM.md`](https://github.com/mhcurylo/ultrafine/blob/main/DETERMINISM.md)
- Changelog: [`CHANGELOG.md`](https://github.com/mhcurylo/ultrafine/blob/main/CHANGELOG.md)
- Issues: [github.com/mhcurylo/ultrafine/issues](https://github.com/mhcurylo/ultrafine/issues)
