//! Filtered search: equality, ranges, `and` / `or`, and a score threshold.
//!
//! ```sh
//! cargo run -p rig-ultrafine --features real-embed --example filtering
//! ```
//!
//! The first run downloads the BGE-small model to `.fastembed_cache/`.

use rig_core::Embed;
use rig_core::embeddings::EmbeddingsBuilder;
use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use rig_fastembed::{Fastembed, FastembedModel};
use rig_ultrafine::UltrafineVectorStore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use ultrafine_vec::{FilterExpr, Metric, SearchOptions, VerifiedStore};

#[derive(Debug, Clone, Serialize, Deserialize, Embed)]
struct Note {
    id: String,
    team: String,
    year: i32,
    #[embed]
    text: String,
}

fn note(id: &str, team: &str, year: i32, text: &str) -> Note {
    Note {
        id: id.into(),
        team: team.into(),
        year,
        text: text.into(),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Fastembed::load(&FastembedModel::BGESmallENV15)?
        .embedding(&FastembedModel::BGESmallENV15, None)?
        .erase();

    let notes = vec![
        note("n1", "storage", 2024, "The nightly backup writes to tape."),
        note("n2", "storage", 2026, "Backups go to object storage."),
        note(
            "n3",
            "storage",
            2026,
            "Disks are replaced after five years.",
        ),
        note(
            "n4",
            "network",
            2026,
            "Router configs are backed up hourly.",
        ),
        note(
            "n5",
            "network",
            2023,
            "The office VPN needs a hardware key.",
        ),
    ];
    let embedded = EmbeddingsBuilder::new(model.clone())
        .documents(notes)?
        .build()
        .await?;
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().metric(Metric::Cosine),
        model.clone(),
    )?;
    store.insert_documents(embedded).await?;

    let query = "Where do backups go?";
    let year_from_2025 = || Filter::gt("year", json!(2024));
    let filters = [
        ("team = storage", Filter::eq("team", json!("storage"))),
        (
            "team = storage and year > 2024",
            Filter::eq("team", json!("storage")).and(year_from_2025()),
        ),
        (
            "year < 2024 or team = network",
            Filter::lt("year", json!(2024)).or(Filter::eq("team", json!("network"))),
        ),
    ];
    for (label, filter) in filters {
        let request = VectorSearchRequest::builder()
            .query(query)
            .samples(3)
            .filter(filter)
            .build();
        println!("{label}");
        for hit in store.top_n::<Note>(request).await? {
            println!("  {:.3}  {}  {}", hit.score, hit.id, hit.document.text);
        }
    }

    // A threshold drops low scores, so fewer than `samples` hits can come back.
    let request = VectorSearchRequest::builder()
        .query(query)
        .samples(5)
        .threshold(0.7)
        .filter(year_from_2025())
        .build();
    println!("year > 2024, score at least 0.7");
    for hit in store.top_n_ids(request).await? {
        println!("  {:.3}  {}", hit.score, hit.id);
    }

    // Rig filters have no `in` or `not`; the wrapped store does. Its search blocks.
    let query = model.embed_text(query).await?.vec;
    let options = SearchOptions::default()
        .with_k(3)
        .with_dedup_by_doc_id(true) // one hit per document, as `top_n` returns
        .with_filter(Some(FilterExpr::is_in("year", [2023, 2024])));
    let inner = store.store().clone();
    let result = tokio::task::spawn_blocking(move || inner.search(&query, &options)).await??;
    println!("year in [2023, 2024], on the wrapped store");
    for hit in result.hits {
        println!("  {:.3}  {}", hit.raw_score, hit.doc_id.unwrap_or_default());
    }
    Ok(())
}
