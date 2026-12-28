//! Helpers shared by the integration tests.

#![allow(dead_code)]

pub mod ids;
pub mod model;
pub mod rows;
pub mod threads;
pub mod ufv4;

use proptest::prelude::ProptestConfig;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::engine::lean_bridge;
use ultrafine_vec::{
    FilterExpr, FloatElem, HybridSearchOptions, Metric, MmrSearchOptions, Result, SearchOptions,
    SparseSearchOptions, StoreSearchResult, VerifiedStore,
};

/// The CRC32 of a WAL frame whose bytes before the CRC are `covered`, in a version 4 file that
/// starts with `header`.
pub fn wal_frame_crc(header: &[u8], covered: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(&header[16..24]);
    h.update(covered);
    h.finalize()
}

/// `n` proptest cases, or `PROPTEST_CASES`.
pub fn cases(n: u32) -> ProptestConfig {
    let mut c = ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        c.cases = n;
    }
    c
}

/// Tiles that an unfiltered Dot or L2 scan of `rows` (`i16` codes and Q20.20 norm, in slot order)
/// drops for query `q` at `k`: evidence that a test's data reaches the tile reject.
pub fn dropped_tiles(
    metric: Metric,
    rows: &[(&[i16], u64)],
    q: &(Vec<i16>, u64),
    k: usize,
) -> usize {
    let codes: Vec<i16> = rows.iter().flat_map(|r| r.0).copied().collect();
    let idx = VerifiedIndex::from_i16_in_memory(q.0.len(), codes).unwrap();
    let scores = idx.tracked_scores_i16(&q.0).unwrap();
    let docs: Vec<(u64, u32)> = rows
        .iter()
        .map(|(c, n)| {
            let u: i64 = c.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
            (*n, u32::try_from(u).unwrap())
        })
        .collect();
    let a = i64::try_from(2 * q.1).unwrap();
    match metric {
        Metric::Dot => lean_bridge::dropped_tiles(false, 1, &docs, &scores, k),
        Metric::L2 => lean_bridge::dropped_tiles(true, a, &docs, &scores, k),
        _ => 0,
    }
}

/// Sparse options with the `k`, candidate scope and tie options of dense `o`.
pub fn sparse_of(o: &SearchOptions) -> SparseSearchOptions {
    let mut s = SparseSearchOptions::default()
        .with_k(o.k)
        .with_filter(o.filter.clone())
        .with_ties(o.ties);
    s.allowed_ids.clone_from(&o.allowed_ids);
    s.allowed_doc_ids.clone_from(&o.allowed_doc_ids);
    s
}

/// Hybrid options with weights `w_dense`, `w_sparse` and the `k`, candidate scope, threads and
/// tie options of dense `o`.
pub fn hybrid_of(o: &SearchOptions, w_dense: u32, w_sparse: u32) -> HybridSearchOptions {
    let mut h = HybridSearchOptions::default()
        .with_k(o.k)
        .with_filter(o.filter.clone())
        .with_weights(w_dense, w_sparse)
        .with_threads(o.threads)
        .with_ties(o.ties);
    h.allowed_ids.clone_from(&o.allowed_ids);
    h.allowed_doc_ids.clone_from(&o.allowed_doc_ids);
    h
}

/// MMR options over the `fetch_k` nearest candidates, with the `k`, candidate scope, post-filters,
/// threads and payload option of dense `o`.
pub fn mmr_of(o: &SearchOptions, fetch_k: usize, lambda_mult: f32) -> MmrSearchOptions {
    let mut m = MmrSearchOptions::default()
        .with_k(o.k)
        .with_fetch_k(fetch_k)
        .with_lambda_mult(lambda_mult)
        .with_filter(o.filter.clone())
        .with_score_threshold(o.score_threshold)
        .with_threshold_on_raw(o.threshold_on_raw)
        .with_dedup_by_doc_id(o.dedup_by_doc_id)
        .with_threads(o.threads)
        .with_payload(o.with_payload);
    m.allowed_ids.clone_from(&o.allowed_ids);
    m.allowed_doc_ids.clone_from(&o.allowed_doc_ids);
    m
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
