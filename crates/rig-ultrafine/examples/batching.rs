//! Batched inserts, a batch of searches in one scan, and concurrent searches.
//!
//! ```sh
//! cargo run -p rig-ultrafine --features real-embed --example batching
//! ```
//!
//! The first run downloads the BGE-small model to `.fastembed_cache/`.

use rig_core::Embed;
use rig_core::embeddings::EmbeddingsBuilder;
use rig_core::vector_store::request::VectorSearchRequest;
use rig_core::vector_store::{InsertDocuments, VectorStoreIndex};
use rig_fastembed::{Fastembed, FastembedModel};
use rig_ultrafine::UltrafineVectorStore;
use serde::{Deserialize, Serialize};
use ultrafine_vec::{FilterExpr, Metric, SearchOptions, VerifiedStore};

const ANIMALS: [&str; 8] = [
    "otter", "falcon", "beetle", "salmon", "gecko", "badger", "heron", "octopus",
];
const FACTS: [&str; 4] = ["habitat", "diet", "lifespan", "predators"];

#[derive(Debug, Clone, Serialize, Deserialize, Embed)]
struct Entry {
    id: String,
    fact: String,
    #[embed]
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Fastembed::load(&FastembedModel::BGESmallENV15)?
        .embedding(&FastembedModel::BGESmallENV15, None)?
        .erase();
    let store = UltrafineVectorStore::in_memory(
        VerifiedStore::options().metric(Metric::Cosine),
        model.clone(),
    )?;

    // One `insert_documents` call is one atomic write, however many documents it holds.
    let entries: Vec<Entry> = ANIMALS
        .iter()
        .flat_map(|animal| {
            FACTS.iter().map(move |fact| Entry {
                id: format!("{animal}-{fact}"),
                fact: (*fact).into(),
                text: format!("The {fact} of the {animal}."),
            })
        })
        .collect();
    for chunk in entries.chunks(16) {
        let embedded = EmbeddingsBuilder::new(model.clone())
            .documents(chunk.to_vec())?
            .build()
            .await?;
        store.insert_documents(embedded).await?;
    }
    println!("{} documents", store.store().len());

    let queries: Vec<String> = ANIMALS
        .iter()
        .map(|animal| format!("What does the {animal} eat?"))
        .collect();

    // A list of queries: one embedding call, then one shared scan per `search_batch`.
    let embeddings = model.call(queries.clone()).await?.embeddings;
    let dim = embeddings[0].vec.len();
    let rows: Vec<f64> = embeddings.into_iter().flat_map(|e| e.vec).collect();
    let all = SearchOptions::default()
        .with_k(1)
        .with_dedup_by_doc_id(true); // one hit per document, as `top_n` returns
    let habitats = all
        .clone()
        .with_filter(Some(FilterExpr::eq("fact", "habitat")));
    let inner = store.store().clone();
    let (unfiltered, filtered) = tokio::task::spawn_blocking(move || {
        let unfiltered = inner.search_batch(&rows, dim, &all)?;
        let filtered = inner.search_batch(&rows, dim, &habitats)?;
        Ok::<_, ultrafine_vec::UltrafineError>((unfiltered, filtered))
    })
    .await??;
    for (i, query) in queries.iter().enumerate() {
        let best = unfiltered[i].hits[0].doc_id.as_deref();
        let habitat = filtered[i].hits[0].doc_id.as_deref();
        println!(
            "{query}  {}, with the filter {}",
            best.unwrap_or_default(),
            habitat.unwrap_or_default()
        );
    }

    // Independent requests, as in a server: searches that arrive while a scan runs share the
    // next one. How many do depends on timing; on a store this small, few.
    let mut requests = tokio::task::JoinSet::new();
    for query in queries {
        let store = store.clone();
        requests.spawn(async move {
            let request = VectorSearchRequest::builder()
                .query(query)
                .samples(1)
                .build();
            store.top_n_ids(request).await
        });
    }
    while let Some(hits) = requests.join_next().await {
        hits??;
    }
    let stats = store.batch_stats();
    println!(
        "{} concurrent queries in {} scans",
        stats.queries, stats.scans
    );
    Ok(())
}
