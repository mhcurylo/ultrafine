//! Rig [`VectorStoreIndex`] and [`InsertDocuments`] integration backed by `ultrafine-vec`,
//! a deterministic embedded vector database.
//!
//! For the same documents and query vector, `top_n` returns the same hits in the same order,
//! whatever the insertion order, thread count or batching. Give each document an `id`: without one
//! it gets a random id, and equal scores can then come back in another order after a rebuild.
//!
//! Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` automatically unlocks
//! `rig-core`'s blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations.
//!
//! Store work never runs on a Tokio worker: searches and inserts run in
//! `spawn_blocking` after the query is embedded. Concurrent unfiltered `top_n` calls are always
//! coalesced into shared `search_batch` scans of up to [`MAX_BATCH_SIZE`] queries, so memory
//! traffic per query falls as load rises. The store's thread budget
//! ([`ultrafine_vec::ThreadBudget`], set with [`StoreOptions::threads`] when the store is
//! opened) is the one knob: every scan runs on it, except a filtered wave that starts while a
//! batch holds the pool, which takes one thread beside it. Filtered calls coalesce the same way
//! among calls with an identical filter, in their own queue of up to [`MAX_FILTERED_BATCH_SIZE`]
//! queries.
//!
//! # Example
//!
//! A filtered search:
//!
//! ```no_run
//! use rig_core::vector_store::request::{Filter, SearchFilter, VectorSearchRequest};
//! use rig_core::vector_store::{VectorStoreError, VectorStoreIndex};
//! use rig_ultrafine::UltrafineVectorStore;
//! use serde_json::json;
//!
//! # async fn example(store: UltrafineVectorStore) -> Result<(), VectorStoreError> {
//! let filter = Filter::eq("team", json!("storage")).and(Filter::gt("year", json!(2024)));
//! let request = VectorSearchRequest::builder()
//!     .query("Where do backups go?")
//!     .samples(5)
//!     .filter(filter)
//!     .build();
//! for hit in store.top_n_ids(request).await? {
//!     println!("{:.3} {}", hit.score, hit.id);
//! }
//! # Ok(())
//! # }
//! ```

#![allow(clippy::result_large_err)]
#![warn(missing_docs, clippy::missing_errors_doc)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use rig_core::Embed;
use rig_core::driver::DynModel;
use rig_core::embeddings::Embedding;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::request::{Filter, VectorSearchRequest};
use rig_core::vector_store::{
    InsertDocuments, VectorSearchIdResult, VectorSearchResult, VectorStoreError, VectorStoreIndex,
};
use rig_core::wasm_compat::WasmCompatSend;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use ultrafine_vec::FilterExpr;
use ultrafine_vec::{
    Metric, Payload, RecordId, SearchOptions, StoreOptions, StoreSearchHit, UpsertRecord,
    VerifiedStore,
};
use uuid::Uuid;

mod coalesce;
pub use coalesce::BatchStats;
use coalesce::Coalescer;

// Only the `real-embed` test uses this optional dependency (Cargo has no optional
// dev-dependencies); this marks it used in the library target.
#[cfg(feature = "real-embed")]
use rig_fastembed as _;

/// Compiles the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Default maximum sample count accepted by `UltrafineVectorStore`.
pub const DEFAULT_MAX_SAMPLES: u64 = u32::MAX as u64;

/// Queries per coalesced scan, at most. On 4 threads a scan of 8 queries costs 2.1 ms against
/// 1.1 ms for one (arXiv 100k x 768, Apple M5): nearly free, at an eighth of the traffic.
pub const MAX_BATCH_SIZE: usize = 8;

/// Queries per coalesced filtered scan, at most. Filtered waves amortize filter bitmap
/// evaluation and gather/pack overhead across up to 64 concurrent queries sharing one filter.
pub const MAX_FILTERED_BATCH_SIZE: usize = 64;

/// Run blocking store work off the Tokio workers.
async fn blocking<R: Send + 'static>(
    f: impl FnOnce() -> R + Send + 'static,
) -> Result<R, VectorStoreError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(VectorStoreError::datastore)
}

/// Translate a canonical `rig-core` [`Filter<Value>`] into an `ultrafine-vec` [`FilterExpr`].
#[must_use]
pub fn rig_filter_to_expr(filter: &Filter<Value>) -> FilterExpr {
    match filter {
        Filter::Eq(key, value) => FilterExpr::eq(key.clone(), value.clone()),
        Filter::Gt(key, value) => FilterExpr::gt(key.clone(), value.clone()),
        Filter::Lt(key, value) => FilterExpr::lt(key.clone(), value.clone()),
        Filter::And(lhs, rhs) => FilterExpr::And {
            filters: vec![rig_filter_to_expr(lhs), rig_filter_to_expr(rhs)],
        },
        Filter::Or(lhs, rhs) => FilterExpr::Or {
            filters: vec![rig_filter_to_expr(lhs), rig_filter_to_expr(rhs)],
        },
    }
}

/// Rig vector store wrapping a shared thread-safe [`VerifiedStore`] and query embedding model.
#[derive(Clone)]
pub struct UltrafineVectorStore {
    store: Arc<VerifiedStore>,
    model: DynModel<EmbeddingOp>,
    max_samples: u64,
    batcher: Arc<Coalescer>,
    /// One coalescer per distinct filter (keyed by its JSON): concurrent queries with the same
    /// filter share a scan, and different filters never wait for each other.
    filtered: Arc<Mutex<HashMap<String, Arc<Coalescer>>>>,
}

/// Idle per-filter coalescers are dropped once the map holds more than this many.
const MAX_IDLE_FILTERS: usize = 64;

impl UltrafineVectorStore {
    /// Wrap an existing [`VerifiedStore`] paired with a Rig embedding model; searches use the
    /// store's own thread budget.
    pub fn new(store: Arc<VerifiedStore>, model: impl Into<DynModel<EmbeddingOp>>) -> Self {
        Self {
            store,
            model: model.into(),
            max_samples: DEFAULT_MAX_SAMPLES,
            batcher: Arc::new(Coalescer::new(MAX_BATCH_SIZE)),
            filtered: Arc::default(),
        }
    }

    /// Scans run and queries answered by the batcher. Every scan reads the whole code table
    /// once, so `queries / scans` is the memory-traffic saving. Clones share one batcher.
    #[must_use]
    pub fn batch_stats(&self) -> BatchStats {
        self.batcher.stats()
    }

    /// [`Self::batch_stats`] of the per-filter batchers, summed over the filters still held
    /// (idle ones are dropped past 64 distinct filters).
    #[must_use]
    pub fn filtered_batch_stats(&self) -> BatchStats {
        let map = self.filtered.lock().unwrap_or_else(PoisonError::into_inner);
        map.values().fold(BatchStats::default(), |acc, c| {
            let st = c.stats();
            BatchStats {
                scans: acc.scans + st.scans,
                queries: acc.queries + st.queries,
            }
        })
    }

    /// An in-memory store built from `options` (its directory settings do not apply).
    ///
    /// # Errors
    /// `VectorStoreError::DatastoreError` wrapping the [`ultrafine_vec::UltrafineError`] of
    /// [`StoreOptions::in_memory`].
    pub fn in_memory(
        options: StoreOptions,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = options.in_memory().map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// The store in `dir`, created there if it holds none ([`StoreOptions::open_or_create`]).
    ///
    /// # Errors
    /// `VectorStoreError::DatastoreError` wrapping the [`ultrafine_vec::UltrafineError`] of
    /// [`StoreOptions::open_or_create`].
    pub fn open_or_create(
        options: StoreOptions,
        dir: impl AsRef<Path>,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = options
            .open_or_create(dir)
            .map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// The existing store in `dir` ([`StoreOptions::load`]).
    ///
    /// # Errors
    /// `VectorStoreError::DatastoreError` wrapping the [`ultrafine_vec::UltrafineError`] of
    /// [`StoreOptions::load`].
    pub fn load(
        options: StoreOptions,
        dir: impl AsRef<Path>,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = options.load(dir).map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// Override the maximum `samples` count permitted per search request.
    #[must_use]
    pub fn with_max_samples(mut self, max_samples: u64) -> Self {
        self.max_samples = max_samples.min(usize::MAX as u64);
        self
    }

    /// Borrow the underlying [`VerifiedStore`].
    #[must_use]
    pub fn store(&self) -> &Arc<VerifiedStore> {
        &self.store
    }

    /// Atomically persist the store to `dir`. Blocking: from async code, call it inside
    /// `tokio::task::spawn_blocking`.
    ///
    /// # Errors
    /// `VectorStoreError::DatastoreError` wrapping the [`ultrafine_vec::UltrafineError`] of
    /// [`VerifiedStore::save`].
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<(), VectorStoreError> {
        self.store.save(dir).map_err(VectorStoreError::datastore)
    }

    async fn search_hits(
        &self,
        req: &VectorSearchRequest<Filter<Value>>,
        with_payload: bool,
    ) -> Result<Vec<StoreSearchHit>, VectorStoreError> {
        if req.samples() > self.max_samples {
            return Err(VectorStoreError::SamplesOutOfRange {
                requested: req.samples(),
                max: self.max_samples,
            });
        }
        let k = req.samples() as usize;
        let prompt_embedding = self.model.embed_text(req.query()).await?;
        let use_raw = self.store.metric() != Metric::L2;
        let opts = SearchOptions::default()
            .with_k(k)
            .with_filter(req.filter().map(rig_filter_to_expr))
            .with_score_threshold(req.threshold())
            .with_threshold_on_raw(use_raw)
            .with_dedup_by_doc_id(true)
            .with_payload(with_payload);
        let query = prompt_embedding.vec;
        if opts.filter.is_none() {
            return self.batcher.search(&self.store, query, opts).await;
        }
        // A filtered wave never waits behind the unfiltered batch and decides `INLINE` vs the
        // full budget when the wave starts. Queries with the same filter coalesce among
        // themselves (one user's or tenant's concurrent calls usually share it).
        let key = serde_json::to_string(&opts.filter).map_err(VectorStoreError::JsonError)?;
        let coalescer = self.filter_coalescer(key);
        coalescer.search(&self.store, query, opts).await
    }

    fn filter_coalescer(&self, key: String) -> Arc<Coalescer> {
        let mut map = self.filtered.lock().unwrap_or_else(PoisonError::into_inner);
        if map.len() > MAX_IDLE_FILTERS && !map.contains_key(&key) {
            map.retain(|_, c| c.is_active());
        }
        Arc::clone(map.entry(key).or_insert_with(|| {
            Arc::new(Coalescer::yielding_to(
                MAX_FILTERED_BATCH_SIZE,
                Arc::clone(&self.batcher),
            ))
        }))
    }

    fn hit_score(&self, hit: &StoreSearchHit) -> f64 {
        if self.store.metric() == Metric::L2 {
            hit.score
        } else {
            hit.raw_score
        }
    }
}

fn invalid_document(message: String) -> VectorStoreError {
    VectorStoreError::datastore(ultrafine_vec::UltrafineError::InvalidParameter(message))
}

/// A document is stored as the payload of its embeddings, so it must serialize to a JSON object:
/// a struct or a map, not a `String` or a number. Its `id` field, if present and not null, must be
/// a string or an integer. `insert_documents` fails with [`VectorStoreError::DatastoreError`] for
/// any other document.
///
/// A document with an id replaces the stored document of that id, with all its embeddings; one
/// without is added under a random UUID. Ids are kept as strings: the integer `7` and the string
/// `"7"` are the same id. The document itself is stored as given. Of several documents with one id
/// in a call, the last is stored. One call is one write: if it fails, the stored documents are
/// unchanged.
impl InsertDocuments for UltrafineVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let mut docs = Vec::with_capacity(documents.len());
        let mut last = HashMap::with_capacity(documents.len());
        for (doc, embeddings) in documents {
            let json_doc = Payload::try_from(serde_json::to_value(&doc)?).map_err(|_| {
                invalid_document(
                    "a document must serialize to a JSON object, such as a struct with named fields"
                        .to_string(),
                )
            })?;
            let doc_id = match json_doc.get("id") {
                Some(Value::String(id)) => id.clone(),
                Some(Value::Number(id)) if id.is_i64() || id.is_u64() => id.to_string(),
                None | Some(Value::Null) => Uuid::new_v4().to_string(),
                Some(id) => {
                    return Err(invalid_document(format!(
                        "a document's `id` must be a string or an integer, got {id}"
                    )));
                }
            };
            last.insert(doc_id.clone(), docs.len());
            docs.push((doc_id, json_doc, embeddings));
        }
        let mut records = Vec::new();
        for (i, (doc_id, json_doc, embeddings)) in docs.into_iter().enumerate() {
            if last[&doc_id] != i {
                continue;
            }
            for (idx, emb) in embeddings.into_iter().enumerate() {
                records.push(
                    UpsertRecord::<f64>::new(emb.vec)
                        .with_id(RecordId::from_name(&format!("{doc_id}#{idx}")))
                        .with_doc_id(doc_id.clone())
                        .with_payload(json_doc.clone()),
                );
            }
        }
        let doc_ids: Vec<String> = last.into_keys().collect();
        let store = Arc::clone(&self.store);
        blocking(move || store.replace_documents(&doc_ids, records).map(drop))
            .await?
            .map_err(VectorStoreError::datastore)
    }
}

impl VectorStoreIndex for UltrafineVectorStore {
    type Filter = Filter<Value>;

    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        let hits = self.search_hits(&req, true).await?;
        hits.into_iter()
            .map(|h| {
                let score = self.hit_score(&h);
                let id = h.doc_id.unwrap_or_else(|| h.id.to_string());
                let document = serde_json::from_value(h.payload.unwrap_or_default().into())?;
                Ok(VectorSearchResult {
                    score,
                    id,
                    document,
                })
            })
            .collect()
    }

    async fn top_n_ids(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        let hits = self.search_hits(&req, false).await?;
        Ok(hits
            .into_iter()
            .map(|h| {
                let score = self.hit_score(&h);
                let id = h.doc_id.unwrap_or_else(|| h.id.to_string());
                VectorSearchIdResult { score, id }
            })
            .collect())
    }
}
