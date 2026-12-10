//! Rig [`VectorStoreIndex`] and [`InsertDocuments`] integration backed by `ultrafine-vec`.
//!
//! Implementing `VectorStoreIndex<Filter = Filter<serde_json::Value>>` automatically unlocks
//! `rig-core`'s blanket `Tool`, `DynamicSearchFilter`, and `RetrieveAdapter` integrations.

#![allow(clippy::result_large_err)]

use std::path::Path;
use std::sync::Arc;

use rig_core::driver::DynModel;
use rig_core::embeddings::Embedding;
use rig_core::operation::Embedding as EmbeddingOp;
use rig_core::vector_store::request::{Filter, VectorSearchRequest};
use rig_core::vector_store::{
    InsertDocuments, VectorSearchIdResult, VectorSearchResult, VectorStoreError, VectorStoreIndex,
};
use rig_core::wasm_compat::WasmCompatSend;
use rig_core::Embed;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;
use ultrafine_vec::filter::FilterExpr;
use ultrafine_vec::store::{Metric, SearchOptions, StoreSearchHit, UpsertRecordF64, VerifiedStore};
use uuid::Uuid;

#[cfg(feature = "real-embed")]
pub use rig_fastembed;

/// Default maximum sample count accepted by `UltrafineVectorStore`.
pub const DEFAULT_MAX_SAMPLES: u64 = u32::MAX as u64;

/// Translate a canonical `rig-core` [`Filter<Value>`] into an `ultrafine-vec` [`FilterExpr`].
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
}

impl UltrafineVectorStore {
    /// Wrap an existing [`VerifiedStore`] paired with a Rig embedding model.
    pub fn new(store: Arc<VerifiedStore>, model: impl Into<DynModel<EmbeddingOp>>) -> Self {
        Self {
            store,
            model: model.into(),
            max_samples: DEFAULT_MAX_SAMPLES,
        }
    }

    /// Create an in-memory `UltrafineVectorStore` with the given collection name and metric.
    pub fn in_memory(
        name: impl Into<String>,
        metric: Metric,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::new(name, None, metric, None, false, false)
            .map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// Open an existing directory-backed store or create a new one under `dir`.
    pub fn open_or_create(
        name: impl Into<String>,
        dir: impl AsRef<Path>,
        metric: Metric,
        auto_persist: bool,
        use_mmap: bool,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::open_or_create(name, dir, None, metric, auto_persist, use_mmap)
            .map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// Load a persisted [`VerifiedStore`] from `dir`.
    pub fn load(
        dir: impl AsRef<Path>,
        use_mmap: bool,
        auto_persist: bool,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> Result<Self, VectorStoreError> {
        let store = VerifiedStore::load(dir, use_mmap, auto_persist)
            .map_err(VectorStoreError::datastore)?;
        Ok(Self::new(Arc::new(store), model))
    }

    /// Override the maximum `samples` count permitted per search request.
    pub fn with_max_samples(mut self, max_samples: u64) -> Self {
        self.max_samples = max_samples;
        self
    }

    /// Borrow the underlying [`VerifiedStore`].
    pub fn store(&self) -> &Arc<VerifiedStore> {
        &self.store
    }

    /// Atomically persist the store to `dir`.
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
        let k =
            usize::try_from(req.samples()).map_err(|_| VectorStoreError::SamplesOutOfRange {
                requested: req.samples(),
                max: usize::MAX as u64,
            })?;
        let prompt_embedding = self.model.embed_text(req.query()).await?;
        let use_raw = self.store.metric() != Metric::L2;
        let opts = SearchOptions {
            k,
            filter: req.filter().map(rig_filter_to_expr),
            score_threshold: req.threshold(),
            threshold_on_raw: use_raw,
            dedup_by_doc_id: true,
            ordered: true,
            parallel: true,
            ..Default::default()
        };
        let res = self
            .store
            .search_f64(&prompt_embedding.vec, &opts)
            .map_err(VectorStoreError::datastore)?;
        Ok(res.hits)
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
        for (doc, embeddings) in documents {
            let json_doc = serde_json::to_value(&doc)?;
            let doc_id = json_doc
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            self.store
                .delete_by_doc_id(&doc_id)
                .map_err(VectorStoreError::datastore)?;
            for (idx, emb) in embeddings.into_iter().enumerate() {
                records.push(UpsertRecordF64 {
                    id: Some(format!("{doc_id}#{idx}")),
                    doc_id: Some(doc_id.clone()),
                    vector: emb.vec,
                    payload: json_doc.clone(),
                });
            }
        }
        if !records.is_empty() {
            self.store
                .upsert_f64(records)
                .map_err(VectorStoreError::datastore)?;
        }
        Ok(())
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
