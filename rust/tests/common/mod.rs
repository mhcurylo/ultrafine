//! Helpers shared by the integration tests.

#![allow(dead_code)]

use ultrafine_vec::{HybridSearchOptions, SearchOptions, SparseSearchOptions};

/// Sparse options with the `k`, candidate scope and tie options of dense `o`.
pub fn sparse_of(o: &SearchOptions) -> SparseSearchOptions {
    SparseSearchOptions {
        k: o.k,
        filter: o.filter.clone(),
        allowed_ids: o.allowed_ids.clone(),
        allowed_doc_ids: o.allowed_doc_ids.clone(),
        with_ties: o.with_ties,
        max_results: o.max_results,
    }
}

/// Hybrid options with weights `w_dense`, `w_sparse` and the `k`, candidate scope, threads and
/// tie options of dense `o`.
pub fn hybrid_of(o: &SearchOptions, w_dense: u32, w_sparse: u32) -> HybridSearchOptions {
    HybridSearchOptions {
        k: o.k,
        filter: o.filter.clone(),
        allowed_ids: o.allowed_ids.clone(),
        allowed_doc_ids: o.allowed_doc_ids.clone(),
        w_dense,
        w_sparse,
        threads: o.threads,
        with_ties: o.with_ties,
        max_results: o.max_results,
    }
}
