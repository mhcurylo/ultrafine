//! Dense, sparse, hybrid, batch and MMR search entry points of `VerifiedStore`.

use super::VerifiedStore;
use super::search::{ById, OwnedCandidates, cosine_value, empty_cert};
use super::types::{
    HybridSearchHit, HybridSearchResult, SearchOptions, SparseSearchHit, SparseSearchResult,
    StoreSearchHit, StoreSearchResult,
};
use super::vectors::VectorPart;
#[cfg(doc)]
use crate::disk::config::StoreConfig;
use crate::engine::{HybridMapSpec, Identity, SCAN_PAR_MIN_DOCS, SearchCertificate, mmr_select};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::quant::{
    prepare_unit_f32_padded, prepare_unit_f64_padded, validate_finite_f32, validate_finite_f64,
};
use crate::sparse::{SlotScores, SparseVector};
use crate::threads::{INLINE, Threads};
use crate::types::{Metric, S_REF, TiePolicy};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub(super) struct SearchTelemetry {
    pub(super) total_queries: AtomicU64,
    pub(super) total_candidates_scanned: AtomicU64,
    pub(super) total_exact_reads: AtomicU64,
    pub(super) total_pruned: AtomicU64,
}

impl SearchTelemetry {
    fn record(&self, cert: &SearchCertificate) {
        self.total_queries.fetch_add(1, Ordering::Relaxed);
        self.total_candidates_scanned
            .fetch_add(cert.total_docs as u64, Ordering::Relaxed);
        self.total_exact_reads
            .fetch_add(cert.exact_reads_performed as u64, Ordering::Relaxed);
        self.total_pruned
            .fetch_add(cert.pruned_count as u64, Ordering::Relaxed);
    }
}

/// A unit query padded to the index width, with its integer norm.
pub(super) type PaddedQuery = (Vec<i16>, u64);

/// Queries sharing one filter: the filter and their positions in the batch.
type FilterGroup<'a> = (Option<&'a FilterExpr>, Vec<usize>);

fn prepare_batch_queries<T>(
    queries: &[Vec<T>],
    dim: usize,
    padded_dim: usize,
    prepare: fn(&[T], usize) -> Result<PaddedQuery>,
) -> Result<(Vec<Vec<i16>>, Vec<u64>)> {
    queries
        .iter()
        .map(|q| {
            if q.len() != dim {
                return Err(UltrafineError::DimMismatch {
                    expected: dim,
                    got: q.len(),
                });
            }
            prepare(q, padded_dim)
        })
        .collect::<Result<Vec<_>>>()
        .map(|pairs| pairs.into_iter().unzip())
}

impl VerifiedStore {
    fn empty_batch_results<T>(
        &self,
        queries: &[Vec<T>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
    ) -> Result<Vec<StoreSearchResult>> {
        for q in queries {
            validate(q)?;
        }
        let out: Vec<StoreSearchResult> = queries
            .iter()
            .map(|_| {
                let res = StoreSearchResult {
                    hits: Vec::new(),
                    cert: empty_cert(opts.k, 0),
                };
                self.telemetry.record(&res.cert);
                res
            })
            .collect();
        Ok(out)
    }

    /// Top-k for one `f32` query, exact relative to `INT16` brute force.
    pub fn search(&self, query: &[f32], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            validate_finite_f32(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f32_padded(query, padded_dim)?;
        let res = self.threads.run(opts.threads, |t| {
            guard.search_padded(&q_padded, q_norm, opts, t)
        })?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Exact sparse top-`k`: `Σ q_j·w_j` over the records' sparse parts, only
    /// records scoring > 0 (so fewer than `k` may come back), ordered by (score desc, id asc)
    /// and equal to brute force. Honours `k`, `filter`, `allowed_ids`, `allowed_doc_ids` and
    /// TTL; the dense-only options `score_threshold` and `dedup_by_doc_id` are rejected.
    pub fn search_sparse(
        &self,
        query: &SparseVector,
        opts: &SearchOptions,
    ) -> Result<SparseSearchResult> {
        if opts.score_threshold.is_some() || opts.dedup_by_doc_id {
            return Err(UltrafineError::InvalidParameter(
                "search_sparse supports k, filter, allowed_ids and allowed_doc_ids only"
                    .to_string(),
            ));
        }
        let policy = opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let cands = guard.scan_candidates(opts)?;
        let ids = &guard.slot_to_id;
        let (cand_slots, expired) = match &cands {
            OwnedCandidates::All => (None, None),
            OwnedCandidates::DeadMask { expired, .. } => (None, expired.as_ref()),
            OwnedCandidates::Slots(slots) => (Some(slots.as_slice()), None),
        };
        let mask_live = matches!(cands, OwnedCandidates::DeadMask { .. });
        let (top, stats) = guard.sparse.search_by(
            query,
            opts.k,
            cand_slots,
            |slot| {
                !mask_live
                    || (!guard.tombstones.get(slot)
                        && expired.is_none_or(|e| !e.contains(slot as u32)))
            },
            |slot| ids[slot].as_deref(),
            policy,
        );
        let mut hits = Vec::with_capacity(top.len());
        for (slot, score) in top {
            hits.push(SparseSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score,
                payload: guard.payloads.read_value(slot)?,
            });
        }
        Ok(SparseSearchResult { hits, stats })
    }

    /// Exact linear hybrid top-`k` (cosine stores only): records ranked by
    /// `w_dense·cos + w_sparse·S`, where `cos` is the exact `INT16`-ref cosine `search` returns
    /// and `S` the exact integer score `search_sparse` returns (`0` for a record without a
    /// shared term). Computed as the exact integer key `w_dense·D + w_sparse·S_REF²·S` over the
    /// whole candidate set, not by fusing two truncated lists; ties by id. Honours `k`,
    /// `filter`, `allowed_ids`, `allowed_doc_ids`, TTL and `with_ties` / `max_results`.
    ///
    /// # Errors
    /// `InvalidParameter` for a non-cosine store or `score_threshold` / `dedup_by_doc_id`;
    /// `DimMismatch`. Every weight pair is valid: the exact key stays below `2^127`.
    pub fn search_hybrid(
        &self,
        query: &[f32],
        sparse: &SparseVector,
        w_dense: u32,
        w_sparse: u32,
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        self.search_hybrid_with(
            query.len(),
            || validate_finite_f32(query),
            |pd| prepare_unit_f32_padded(query, pd),
            sparse,
            [w_dense, w_sparse],
            opts,
        )
    }

    /// [`Self::search_hybrid`] for an `f64` query.
    pub fn search_hybrid_f64(
        &self,
        query: &[f64],
        sparse: &SparseVector,
        w_dense: u32,
        w_sparse: u32,
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        self.search_hybrid_with(
            query.len(),
            || validate_finite_f64(query),
            |pd| prepare_unit_f64_padded(query, pd),
            sparse,
            [w_dense, w_sparse],
            opts,
        )
    }

    fn search_hybrid_with(
        &self,
        query_len: usize,
        validate: impl FnOnce() -> Result<()>,
        prepare: impl FnOnce(usize) -> Result<(Vec<i16>, u64)>,
        sparse: &SparseVector,
        [w_dense, w_sparse]: [u32; 2],
        opts: &SearchOptions,
    ) -> Result<HybridSearchResult> {
        let bad = |m: &str| Err(UltrafineError::InvalidParameter(m.to_string()));
        if opts.score_threshold.is_some() || opts.dedup_by_doc_id {
            return bad("search_hybrid does not support score_threshold or dedup_by_doc_id");
        }
        let policy = opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        if guard.metric != Metric::Cosine {
            return bad("search_hybrid needs a cosine store");
        }
        let Some(dim) = guard.dim else {
            validate()?;
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
                postings_scored: 0,
            });
        };
        if query_len != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query_len,
            });
        }
        let vectors = guard
            .vectors
            .as_ref()
            .expect("vectors initialized when dim is set");
        let (q_padded, n_q) = prepare(vectors.padded_dim())?;
        let (scores, sparse_max, postings_scored) = guard.sparse.scores_all(sparse);
        let cands = guard.scan_candidates(opts)?;
        let total = cands.len(vectors.len());
        if total == 0 || opts.k == 0 {
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total),
                postings_scored,
            });
        }
        let tie = ById::new(&guard.slot_to_id, policy);
        let k = opts.k.min(total);
        let (q, mask) = (&q_padded, cands.as_mask(&guard.tombstones));
        let res = self.threads.run(opts.threads, |par| match &scores {
            SlotScores::U32(v) => {
                let spec = |p, b| HybridMapSpec {
                    sparse: &v[b..b + VectorPart::len(p)],
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
            SlotScores::U64(v) => {
                let spec = |p, b| HybridMapSpec {
                    sparse: &v[b..b + VectorPart::len(p)],
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
        });
        let s_ref_sq = (S_REF as f64) * (S_REF as f64);
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, dot) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let s = scores.get(slot);
            let key = i128::from(w_dense) * i128::from(dot)
                + i128::from(w_sparse) * i128::from(S_REF) * i128::from(S_REF) * i128::from(s);
            hits.push(HybridSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: key as f64 / s_ref_sq,
                dense_score: dot as f64 / s_ref_sq,
                sparse_score: s,
                payload: guard.payloads.read_value(slot)?,
            });
        }
        self.telemetry.record(&res.cert);
        Ok(HybridSearchResult {
            hits,
            cert: res.cert,
            postings_scored,
        })
    }

    /// The collection's sparse weight scale (set by [`StoreConfig::with_sparse_scale`]).
    #[must_use]
    pub fn sparse_scale(&self) -> Option<u32> {
        self.read_inner().sparse_scale
    }

    /// Quantize float sparse weights with the collection's scale (documents and queries alike):
    /// `round_ties_even(w·scale)` → `u16`, rejecting non-finite, negative or overflowing weights.
    ///
    /// # Errors
    /// `InvalidParameter` when the store has no `sparse_scale`, or on a bad weight.
    pub fn quantize_sparse(&self, indices: Vec<u32>, weights: &[f64]) -> Result<SparseVector> {
        let scale = self.sparse_scale().ok_or_else(|| {
            UltrafineError::InvalidParameter(
                "the store has no sparse_scale (StoreConfig::with_sparse_scale)".to_string(),
            )
        })?;
        crate::sparse::quantize_weights(indices, weights, scale)
    }

    /// Top-k for one `f64` query, exact relative to `INT16` brute force.
    pub fn search_f64(&self, query: &[f64], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            validate_finite_f64(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = prepare_unit_f64_padded(query, padded_dim)?;
        let res = self.threads.run(opts.threads, |t| {
            guard.search_padded(&q_padded, q_norm, opts, t)
        })?;
        self.telemetry.record(&res.cert);
        Ok(res)
    }

    /// Batch search across multiple `f32` queries.
    pub fn search_batch(
        &self,
        queries: &[Vec<f32>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_with(queries, opts, validate_finite_f32, prepare_unit_f32_padded)
    }

    /// Batch search across multiple `f64` queries: each result equals [`Self::search_f64`].
    pub fn search_batch_f64(
        &self,
        queries: &[Vec<f64>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_with(queries, opts, validate_finite_f64, prepare_unit_f64_padded)
    }

    /// Batch search where query `i` carries its own filter, `filters[i]` (`None`: unfiltered);
    /// `opts.filter` must be `None`. Queries with equal filters share one
    /// [`Self::search_batch`] scan. A group holding more than its share of the work (allowed
    /// records x queries, over the budget's threads) runs alone on the whole budget, if it is
    /// big enough to fan out; the other groups run side by side, one thread each. Each result equals [`Self::search`] with `opts` and that query's filter;
    /// all groups read one snapshot.
    ///
    /// # Errors
    /// `InvalidParameter` if `filters` and `queries` differ in length or `opts.filter` is set;
    /// otherwise as [`Self::search_batch`].
    pub fn search_batch_filters(
        &self,
        queries: &[Vec<f32>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_grouped(
            queries,
            filters,
            opts,
            validate_finite_f32,
            prepare_unit_f32_padded,
        )
    }

    /// [`Self::search_batch_filters`] for `f64` queries.
    ///
    /// # Errors
    /// As [`Self::search_batch_filters`].
    pub fn search_batch_filters_f64(
        &self,
        queries: &[Vec<f64>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        self.search_batch_grouped(
            queries,
            filters,
            opts,
            validate_finite_f64,
            prepare_unit_f64_padded,
        )
    }

    fn search_batch_grouped<T>(
        &self,
        queries: &[Vec<T>],
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<Vec<StoreSearchResult>> {
        if filters.len() != queries.len() {
            return Err(UltrafineError::InvalidParameter(format!(
                "{} filters for {} queries",
                filters.len(),
                queries.len()
            )));
        }
        if opts.filter.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "per-query filters replace opts.filter".into(),
            ));
        }
        opts.tie_policy()?;

        let mut groups: Vec<FilterGroup> = Vec::new();
        let mut none_idx: Option<usize> = None;
        let mut by_json: HashMap<String, usize> = HashMap::new();
        for (i, f) in filters.iter().enumerate() {
            match f.as_ref() {
                None => match none_idx {
                    Some(g) => groups[g].1.push(i),
                    None => {
                        none_idx = Some(groups.len());
                        groups.push((None, vec![i]));
                    }
                },
                Some(expr) => {
                    let key = serde_json::to_string(expr)
                        .expect("FilterExpr serialization is infallible");
                    if let Some(&g) = by_json.get(&key) {
                        groups[g].1.push(i);
                    } else {
                        by_json.insert(key, groups.len());
                        groups.push((Some(expr), vec![i]));
                    }
                }
            }
        }

        let guard = self.read_filtered_many(groups.iter().filter_map(|(f, _)| *f))?;
        let Some(dim) = guard.dim else {
            return self.empty_batch_results(queries, opts, validate);
        };
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim, prepare)?;
        let mut query_slots: Vec<Option<Vec<i16>>> = padded.into_iter().map(Some).collect();

        struct PreparedGroup {
            ix: Vec<usize>,
            padded: Vec<Vec<i16>>,
            q_norms: Vec<u64>,
            opts: SearchOptions,
            cands: OwnedCandidates,
        }

        // (scan_len, work, group), work = allowed records x queries. A group more than its fair
        // share of the total (and big enough for the engine to fan out) runs alone on the whole
        // budget; the rest run side by side, one thread each.
        let mut sized = Vec::with_capacity(groups.len());
        for (f, ix) in groups {
            let group_opts = SearchOptions {
                filter: f.cloned(),
                ..opts.clone()
            };
            let cands = guard.scan_candidates(&group_opts)?;
            let mask = cands.as_mask(&guard.tombstones);
            let m = mask.candidate_count(guard.tombstones.len());
            let scan_len = mask.scan_len(guard.tombstones.len());
            let work = m.max(1) * ix.len();
            let group_padded = ix
                .iter()
                .map(|&i| query_slots[i].take().expect("every query is in one group"))
                .collect();
            let group_norms = ix.iter().map(|&i| q_norms[i]).collect();
            sized.push((
                scan_len,
                work,
                PreparedGroup {
                    ix,
                    padded: group_padded,
                    q_norms: group_norms,
                    opts: group_opts,
                    cands,
                },
            ));
        }

        let run = |g: &PreparedGroup, threads: Threads| {
            guard
                .search_batch_padded_in(
                    &g.padded,
                    &g.q_norms,
                    &g.opts,
                    threads,
                    g.cands.as_mask(&guard.tombstones),
                )
                .map(|rs| g.ix.iter().copied().zip(rs).collect::<Vec<_>>())
        };

        let total: usize = sized.iter().map(|s| s.1).sum();
        let (wide_done, small_done) = self.threads.run(opts.threads, |t| {
            let pool = rayon::current_num_threads();
            let workers = t.map_or(pool, |n| n.get().min(pool));
            let (mut small, mut large) = (Vec::new(), Vec::new());
            for (m, work, g) in &sized {
                if *m >= SCAN_PAR_MIN_DOCS && *work * workers > total {
                    large.push(g);
                } else {
                    small.push((*work, g));
                }
            }
            // Longest work first onto the least-loaded worker.
            small.sort_by_key(|g| std::cmp::Reverse(g.0));

            let wide_done = large.iter().map(|g| run(g, t)).collect::<Result<Vec<_>>>();
            let n = workers.min(small.len()).max(1);
            let mut buckets: Vec<(usize, Vec<&PreparedGroup>)> =
                (0..n).map(|_| (0, Vec::new())).collect();
            for (w, g) in &small {
                let b = buckets.iter_mut().min_by_key(|b| b.0).unwrap();
                b.0 += *w;
                b.1.push(*g);
            }
            let per_bucket = |b: &(usize, Vec<&PreparedGroup>)| -> Result<Vec<_>> {
                let parts =
                    b.1.iter()
                        .map(|g| run(g, INLINE))
                        .collect::<Result<Vec<_>>>()?;
                Ok(parts.into_iter().flatten().collect())
            };
            let small_done: Result<Vec<Vec<(usize, StoreSearchResult)>>> = if n == 1 {
                buckets.iter().map(per_bucket).collect()
            } else {
                use rayon::prelude::*;
                buckets.par_iter().map(per_bucket).collect()
            };
            (wide_done, small_done)
        });

        let mut out: Vec<Option<StoreSearchResult>> = queries.iter().map(|_| None).collect();
        for (i, r) in wide_done?.into_iter().chain(small_done?).flatten() {
            out[i] = Some(r);
        }
        Ok(out
            .into_iter()
            .map(|r| {
                let res = r.expect("every query is in one group");
                self.telemetry.record(&res.cert);
                res
            })
            .collect())
    }

    fn search_batch_with<T>(
        &self,
        queries: &[Vec<T>],
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<Vec<StoreSearchResult>> {
        opts.tie_policy()?;
        let guard = self.read_filtered(opts.filter.as_ref())?;
        let Some(dim) = guard.dim else {
            return self.empty_batch_results(queries, opts, validate);
        };
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim, prepare)?;
        let results = self.threads.run(opts.threads, |t| {
            guard.search_batch_padded(&padded, &q_norms, opts, t)
        })?;
        for res in &results {
            self.telemetry.record(&res.cert);
        }
        Ok(results)
    }

    /// Exact `i16` Maximal Marginal Relevance (MMR) search, on cosine stores only.
    ///
    /// Relevance and redundancy are both cosine, so `lambda_mult` weighs two quantities on the
    /// same [-1, 1] scale. Dot / L2 stores are rejected rather than silently ranked by cosine.
    ///
    /// # Errors
    /// `InvalidParameter` on a Dot or L2 store, with `with_ties` / `max_results`, or for
    /// `lambda_mult` outside `[0, 1]`; `DimMismatch` for a query of the wrong length.
    pub fn search_mmr(
        &self,
        query: &[f32],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        self.search_mmr_with(
            query,
            fetch_k,
            lambda_mult,
            opts,
            validate_finite_f32,
            prepare_unit_f32_padded,
        )
    }

    /// [`Self::search_mmr`] with an `f64` query (same result as `f32` for the same values).
    pub fn search_mmr_f64(
        &self,
        query: &[f64],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
    ) -> Result<StoreSearchResult> {
        self.search_mmr_with(
            query,
            fetch_k,
            lambda_mult,
            opts,
            validate_finite_f64,
            prepare_unit_f64_padded,
        )
    }

    fn search_mmr_with<T>(
        &self,
        query: &[T],
        fetch_k: usize,
        lambda_mult: f32,
        opts: &SearchOptions,
        validate: fn(&[T]) -> Result<()>,
        prepare: fn(&[T], usize) -> Result<PaddedQuery>,
    ) -> Result<StoreSearchResult> {
        if opts.with_ties || opts.max_results.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr re-ranks with its own k: with_ties / max_results are not supported"
                    .to_string(),
            ));
        }
        let guard = self.read_filtered(opts.filter.as_ref())?;
        if guard.metric != Metric::Cosine {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr needs a cosine store".to_string(),
            ));
        }
        let Some(dim) = guard.dim else {
            validate(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, 0),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let vectors = guard.vectors.as_ref().unwrap();
        let (q_padded, _) = prepare(query, vectors.padded_dim())?;
        let cands = guard.scan_candidates(opts)?;
        let total_candidates = cands.len(vectors.len());
        if total_candidates == 0 || opts.k == 0 {
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: empty_cert(opts.k, total_candidates),
            };
            self.telemetry.record(&res.cert);
            return Ok(res);
        }
        let tie = ById::new(&guard.slot_to_id, TiePolicy::Cut);
        let mask = cands.as_mask(&guard.tombstones);
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let fetch = fetch_k.max(opts.k);
        let base = self.threads.run(opts.threads, |t| {
            vectors.search(mask, |_, _| Identity, &q_padded, 0, fetch, t, &tie)
        });
        let mut scratch = vec![0i16; vectors.padded_dim()];
        let res = mmr_select(base, opts.k, lambda_mult, |slot| {
            vectors.exact_row(slot, &mut scratch).to_vec()
        });
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, d) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let cos = cosine_value(d).clamp(-1.0, 1.0);
            let payload = guard.payloads.read_value(slot)?;
            hits.push(StoreSearchHit {
                id: guard.slot_to_id[slot].clone().unwrap_or_default(),
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: cos.clamp(0.0, 1.0),
                raw_score: cos,
                payload,
            });
        }
        self.telemetry.record(&res.cert);
        Ok(StoreSearchResult {
            hits,
            cert: res.cert,
        })
    }
}
