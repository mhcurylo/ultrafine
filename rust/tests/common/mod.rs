//! Helpers shared by the integration tests.

#![allow(dead_code)]

use ultrafine_vec::{
    FilterExpr, FloatElem, HybridSearchOptions, Result, SearchOptions, SparseSearchOptions,
    StoreSearchResult, VerifiedStore,
};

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

/// [`VerifiedStore::search_batch`] / [`VerifiedStore::search_batch_filters`] over a slice of
/// equal-width rows, flattened row-major.
pub trait SearchRows {
    fn search_rows<T: FloatElem, R: AsRef<[T]>>(
        &self,
        rows: &[R],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>>;

    fn search_rows_filters<T: FloatElem, R: AsRef<[T]>>(
        &self,
        rows: &[R],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>>;
}

/// `rows` as one row-major buffer and the row width (`0` for no rows).
pub fn flatten<T: Copy, R: AsRef<[T]>>(rows: &[R]) -> (Vec<T>, usize) {
    let dim = rows.first().map_or(0, |r| r.as_ref().len());
    assert!(
        rows.iter().all(|r| r.as_ref().len() == dim),
        "test batch rows differ in width"
    );
    (
        rows.iter()
            .flat_map(|r| r.as_ref().iter().copied())
            .collect(),
        dim,
    )
}

impl SearchRows for VerifiedStore {
    fn search_rows<T: FloatElem, R: AsRef<[T]>>(
        &self,
        rows: &[R],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        let (flat, dim) = flatten(rows);
        self.search_batch(&flat, dim, opts)
    }

    fn search_rows_filters<T: FloatElem, R: AsRef<[T]>>(
        &self,
        rows: &[R],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        let (flat, dim) = flatten(rows);
        self.search_batch_filters(&flat, dim, filters, opts)
    }
}
