//! Rig [`VectorStoreIndex`] and [`InsertDocuments`] integration backed by `ultrafine-vec`.
//!
//! Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` automatically unlocks
//! `rig-core`'s blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations.
//!
//! Store work never runs on a Tokio worker: searches and inserts run in
//! `spawn_blocking` after the query is embedded. Concurrent unfiltered `top_n` calls are always
//! coalesced into shared `search_batch` scans of up to [`MAX_BATCH_SIZE`] queries, so memory
//! traffic per query falls as load rises. The store's thread budget
//! ([`ultrafine_vec::ThreadBudget`], set with [`VerifiedStore::with_threads`] before wrapping
//! it) is the one knob: every scan runs on it, except a filtered query that arrives while a
//! batch holds the pool, which takes one thread beside it. Filtered calls coalesce the same way
//! among calls with an identical filter, in their own queue of up to [`MAX_FILTERED_BATCH_SIZE`]
//! queries.

#![allow(clippy::result_large_err)]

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
use ultrafine_vec::filter::FilterExpr;
use ultrafine_vec::store::{Metric, SearchOptions, StoreSearchHit, UpsertRecordF64, VerifiedStore};
use ultrafine_vec::{INLINE, ThreadBudget, Threads};
use uuid::Uuid;

mod coalesce;
pub use coalesce::BatchStats;
use coalesce::Coalescer;

#[cfg(feature = "real-embed")]
pub use rig_fastembed;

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
        Filter::Eq(key, value) => FilterExpr::Eq {
            key: key.clone(),
            value: value.clone(),
        },
        Filter::Gt(key, value) => FilterExpr::Gt {
            key: key.clone(),
            value: value.clone(),
        },
        Filter::Lt(key, value) => FilterExpr::Lt {
            key: key.clone(),
            value: value.clone(),
        },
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

    /// Wrap `store` with a thread budget of `threads` (`None`: rayon's global pool, `Some(1)`:
    /// the caller's thread only).
    fn with_budget(
        store: VerifiedStore,
        threads: Threads,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let budget = ThreadBudget::new(threads).map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store.with_threads(budget)), model))
    }

    /// Create an in-memory `UltrafineVectorStore` with the given collection name and metric.
    /// `threads` is how many cores search may use (`None`: all of rayon's global pool).
    pub fn in_memory(
        name: impl Into<String>,
        metric: Metric,
        threads: Threads,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::new(name, None, metric, None, false, false)
            .map_err(VectorStoreError::datastore)?;
        Self::with_budget(store, threads, model)
    }

    /// Open an existing directory-backed store or create a new one under `dir`.
    pub fn open_or_create(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
        threads: Threads,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::open_or_create(name, dir, None, metric, auto_persist, use_mmap)
            .map_err(VectorStoreError::datastore)?;
        Self::with_budget(store, threads, model)
    }

    /// Load a persisted [`VerifiedStore`] from `dir`.
    pub fn load(
        dir: impl AsRef<Path>,
        use_mmap: bool,
        auto_persist: bool,
        threads: Threads,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::load(dir, use_mmap, auto_persist)
            .map_err(VectorStoreError::datastore)?;
        Self::with_budget(store, threads, model)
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
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<(), VectorStoreError> {
        self.store.save(dir).map_err(VectorStoreError::datastore)
    }

    async fn search_hits(
        &self,
        req: &VectorSearchRequest<Filter<Value>>,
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
        let mut opts = SearchOptions {
            k,
            filter: req.filter().map(rig_filter_to_expr),
            score_threshold: req.threshold(),
            threshold_on_raw: use_raw,
            dedup_by_doc_id: true,
            ..Default::default()
        };
        let query = prompt_embedding.vec;
        if opts.filter.is_none() {
            return match self.batcher.search(&self.store, query, opts).await {
                Some(hits) => hits.map_err(VectorStoreError::datastore),
                None => Err(VectorStoreError::datastore(std::io::Error::other(
                    "coalesced search dropped its result",
                ))),
            };
        }
        // A filtered query never waits behind the unfiltered batch and takes one thread while
        // a batch holds the pool. Queries with the same filter coalesce among themselves (one
        // user's or tenant's concurrent calls usually share it).
        if self.batcher.is_active() {
            opts.threads = INLINE;
        }
        let key = serde_json::to_string(&opts.filter).map_err(VectorStoreError::JsonError)?;
        let coalescer = self.filter_coalescer(key);
        match coalescer.search(&self.store, query, opts).await {
            Some(hits) => hits.map_err(VectorStoreError::datastore),
            None => Err(VectorStoreError::datastore(std::io::Error::other(
                "coalesced search dropped its result",
            ))),
        }
    }

    fn filter_coalescer(&self, key: String) -> Arc<Coalescer> {
        let mut map = self.filtered.lock().unwrap_or_else(PoisonError::into_inner);
        if map.len() > MAX_IDLE_FILTERS && !map.contains_key(&key) {
            map.retain(|_, c| c.is_active());
        }
        Arc::clone(
            map.entry(key)
                .or_insert_with(|| Arc::new(Coalescer::new(MAX_FILTERED_BATCH_SIZE))),
        )
    }

    fn hit_score(&self, hit: &StoreSearchHit) -> f64 {
        if self.store.metric() == Metric::L2 {
            hit.score
        } else {
            hit.raw_score
        }
    }
}

impl InsertDocuments for UltrafineVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let mut records = Vec::new();
        let mut doc_ids = Vec::new();
        for (doc, embeddings) in documents {
            let json_doc = serde_json::to_value(&doc)?;
            let doc_id = json_doc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            doc_ids.push(doc_id.clone());
            for (idx, emb) in embeddings.into_iter().enumerate() {
                records.push(UpsertRecordF64 {
                    id: Some(format!("{doc_id}#{idx}")),
                    doc_id: Some(doc_id.clone()),
                    vector: emb.vec,
                    payload: json_doc.clone(),
                    sparse: None,
                });
            }
        }
        let store = Arc::clone(&self.store);
        blocking(move || {
            for doc_id in doc_ids {
                store.delete_by_doc_id(&doc_id)?;
            }
            if !records.is_empty() {
                store.upsert_f64(records)?;
            }
            Ok::<(), ultrafine_vec::UltrafineError>(())
        })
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
        let hits = self.search_hits(&req).await?;
        hits.into_iter()
            .map(|h| {
                let score = self.hit_score(&h);
                let id = h.doc_id.unwrap_or(h.id);
                let document = serde_json::from_value(h.payload)?;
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
        let hits = self.search_hits(&req).await?;
        Ok(hits
            .into_iter()
            .map(|h| {
                let score = self.hit_score(&h);
                let id = h.doc_id.unwrap_or(h.id);
                VectorSearchIdResult { score, id }
            })
            .collect())
    }
}
