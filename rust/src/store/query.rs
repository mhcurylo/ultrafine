//! Dense, sparse, hybrid, batch and MMR search entry points of `VerifiedStore`.

use super::search::{ById, OwnedCandidates, cosine_score};
use super::types::{
    HybridSearchHit, HybridSearchOptions, HybridSearchResult, MmrSearchOptions, SearchOptions,
    SparseSearchHit, SparseSearchOptions, SparseSearchResult, StoreSearchResult,
};
use super::vectors::VectorPart;
use super::view::Versioned;
use crate::engine::{
    HybridMapSpec, OffsetScores, SCAN_PAR_MIN_DOCS, SearchCertificate, SparsePairs, mmr_select,
};
use crate::error::{Result, UltrafineError};
use crate::filter::FilterExpr;
use crate::quant::{FloatElem, in_row};
use crate::sparse::{HybridScores, SparseVector};
use crate::threads::{INLINE, Threads, fan_out};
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

/// Queries sharing one filter: the filter and their positions in the batch.
type FilterGroup<'a> = (Option<&'a FilterExpr>, Vec<usize>);

/// Rows of a flat row-major batch of `dim`-wide queries; an empty batch has zero rows for any
/// `dim`.
fn batch_rows<T>(queries: &[T], dim: usize) -> Result<usize> {
    if queries.is_empty() {
        return Ok(0);
    }
    if dim == 0 || !queries.len().is_multiple_of(dim) {
        return Err(UltrafineError::InvalidParameter(format!(
            "{} query values are not a whole number of rows of dim {dim}",
            queries.len()
        )));
    }
    Ok(queries.len() / dim)
}

/// `DimMismatch` unless the batch's row width is the store's dimension.
fn check_batch_dim(dim: usize, store_dim: usize) -> Result<()> {
    if dim != store_dim {
        return Err(UltrafineError::DimMismatch {
            expected: store_dim,
            got: dim,
        });
    }
    Ok(())
}

/// Each `dim`-wide row of `queries` as a unit query padded to `padded_dim` in one flat buffer; a
/// `NonFiniteVector` index counts from the start of `queries`.
fn prepare_batch_queries<T: FloatElem>(
    queries: &[T],
    dim: usize,
    padded_dim: usize,
) -> Result<(Vec<i16>, Vec<u64>)> {
    let n = queries.len() / dim;
    let mut padded = vec![0i16; n * padded_dim];
    let mut norms = Vec::with_capacity(n);
    for (row, (q, dst)) in queries
        .chunks_exact(dim)
        .zip(padded.chunks_exact_mut(padded_dim))
        .enumerate()
    {
        let norm = T::prepare_unit_into(q, dst).map_err(|e| in_row(e, row, dim))?;
        norms.push(norm);
    }
    Ok((padded, norms))
}

/// The bodies of the searches that [`read_api!`](super::view) puts on a store and a view.
pub(super) trait Searches: Versioned {
    fn empty_batch_results<T: FloatElem>(
        &self,
        queries: &[T],
        n: usize,
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        T::validate_finite(queries)?;
        let out: Vec<StoreSearchResult> = (0..n)
            .map(|_| {
                let res = StoreSearchResult {
                    hits: Vec::new(),
                    cert: SearchCertificate::empty(opts.k, 0),
                };
                self.telemetry().record(&res.cert);
                res
            })
            .collect();
        Ok(out)
    }

    fn search<T: FloatElem>(&self, query: &[T], opts: &SearchOptions) -> Result<StoreSearchResult> {
        opts.checked_ties()?;
        opts.post_filter().check()?;
        let guard = self.version_for(opts.filter.iter())?;
        let Some(dim) = guard.dim else {
            T::validate_finite(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: SearchCertificate::empty(opts.k, 0),
            };
            self.telemetry().record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (q_padded, q_norm) = T::prepare_unit_padded(query, padded_dim)?;
        let res = self.budget().run(opts.threads, |t| {
            guard.search_padded(&q_padded, q_norm, opts, t)
        })?;
        self.telemetry().record(&res.cert);
        Ok(res)
    }

    fn search_sparse(
        &self,
        query: &SparseVector,
        opts: &SparseSearchOptions,
    ) -> Result<SparseSearchResult> {
        let policy = opts.checked_ties()?;
        let guard = self.version_for(opts.filter.iter())?;
        let cands = guard.scan_candidates(opts.scope(), guard.clock.now_ms())?;
        let ids = &guard.slot_to_id;
        let slice_bm;
        let (cand_bm, expired) = match &cands {
            OwnedCandidates::All => (None, None),
            OwnedCandidates::DeadMask { expired, .. } => (None, expired.as_ref()),
            OwnedCandidates::Slice(slots) => {
                slice_bm = roaring::RoaringBitmap::from_sorted_iter(slots.iter().copied())
                    .expect("slice slots ascend strictly");
                (Some(&slice_bm), None)
            }
            OwnedCandidates::Bitmap(bm) => (Some(bm.as_ref()), None),
        };
        let mask_live = matches!(cands, OwnedCandidates::DeadMask { .. });
        let (top, stats) = guard.sparse.search_by_bitmap(
            query,
            opts.k,
            cand_bm,
            |slot| {
                !mask_live
                    || (!guard.tombstones.get(slot)
                        && expired.is_none_or(|e| !e.contains(slot as u32)))
            },
            |slot| ids[slot],
            policy,
        );
        let mut hits = Vec::with_capacity(top.len());
        for (slot, score) in top {
            hits.push(SparseSearchHit {
                id: guard.slot_to_id[slot],
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score,
                payload: guard.hit_payload(slot, opts.with_payload)?,
            });
        }
        Ok(SparseSearchResult { hits, stats })
    }

    fn search_hybrid<T: FloatElem>(
        &self,
        query: &[T],
        sparse: &SparseVector,
        opts: &HybridSearchOptions,
    ) -> Result<HybridSearchResult> {
        let bad = |m: &str| Err(UltrafineError::InvalidParameter(m.to_string()));
        let (w_dense, w_sparse) = (opts.w_dense, opts.w_sparse);
        let policy = opts.checked_ties()?;
        let guard = self.version_for(opts.filter.iter())?;
        if guard.metric != Metric::Cosine {
            return bad("search_hybrid needs a cosine store");
        }
        let Some(dim) = guard.dim else {
            T::validate_finite(query)?;
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: SearchCertificate::empty(opts.k, 0),
                postings_scored: 0,
            });
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let vectors = guard
            .vectors
            .as_ref()
            .expect("vectors initialized when dim is set");
        let (q_padded, n_q) = T::prepare_unit_padded(query, vectors.padded_dim())?;
        let cands = guard.scan_candidates(opts.scope(), guard.clock.now_ms())?;
        let total = cands.len(vectors.len());
        if total == 0 || opts.k == 0 {
            return Ok(HybridSearchResult {
                hits: Vec::new(),
                cert: SearchCertificate::empty(opts.k, total),
                postings_scored: 0,
            });
        }
        let (scores, sparse_max, postings_scored) = match &cands {
            OwnedCandidates::Bitmap(bm) => guard.sparse.scores_for_bitmap(sparse, bm),
            OwnedCandidates::Slice(slots) => {
                let bm = roaring::RoaringBitmap::from_sorted_iter(slots.iter().copied())
                    .expect("slice slots ascend strictly");
                guard.sparse.scores_for_bitmap(sparse, &bm)
            }
            OwnedCandidates::All | OwnedCandidates::DeadMask { .. } => {
                guard.sparse.scores_all_hybrid(sparse)
            }
        };
        let tie = ById::new(&guard.slot_to_id, policy);
        let k = opts.k.min(total);
        let (q, mask) = (&q_padded, cands.as_mask(&guard.tombstones));
        let res = self.budget().run(opts.threads, |par| match &scores {
            HybridScores::DenseU32 {
                base,
                scores: v,
                tile_max,
            } => {
                let spec = |p, b| HybridMapSpec {
                    sparse: OffsetScores::for_segment(v, tile_max, *base, b, VectorPart::len(p)),
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
            HybridScores::DenseU64 {
                base,
                scores: v,
                tile_max,
            } => {
                let spec = |p, b| HybridMapSpec {
                    sparse: OffsetScores::for_segment(v, tile_max, *base, b, VectorPart::len(p)),
                    sparse_max,
                    w_dense,
                    w_sparse,
                };
                vectors.search(mask, spec, q, n_q, k, par, &tie)
            }
            HybridScores::Sparse(pairs) => {
                let spec = |p, b| HybridMapSpec {
                    sparse: SparsePairs::for_segment(pairs, b, VectorPart::len(p)),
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
                id: guard.slot_to_id[slot],
                doc_id: guard.slot_to_doc_id[slot].clone(),
                score: key as f64 / s_ref_sq,
                dense_score: cosine_score(dot),
                sparse_score: s,
                payload: guard.hit_payload(slot, opts.with_payload)?,
            });
        }
        self.telemetry().record(&res.cert);
        Ok(HybridSearchResult {
            hits,
            cert: res.cert,
            postings_scored,
        })
    }

    fn sparse_scale(&self) -> Option<u32> {
        self.current().sparse_scale
    }

    fn quantize_sparse(&self, indices: Vec<u32>, weights: &[f64]) -> Result<SparseVector> {
        let scale = self.sparse_scale().ok_or_else(|| {
            UltrafineError::InvalidParameter(
                "the store has no sparse_scale (set it when opening the store)".to_string(),
            )
        })?;
        crate::sparse::quantize_weights(indices, weights, scale)
    }

    fn search_batch<T: FloatElem>(
        &self,
        queries: &[T],
        dim: usize,
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        opts.checked_ties()?;
        opts.post_filter().check()?;
        let n = batch_rows(queries, dim)?;
        let guard = self.version_for(opts.filter.iter())?;
        let Some(store_dim) = guard.dim else {
            return self.empty_batch_results(queries, n, opts);
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        check_batch_dim(dim, store_dim)?;
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim)?;
        let q_slices: Vec<&[i16]> = padded.chunks_exact(padded_dim).collect();
        let results = self.budget().run(opts.threads, |t| {
            guard.search_batch_padded(&q_slices, &q_norms, opts, t)
        })?;
        for res in &results {
            self.telemetry().record(&res.cert);
        }
        Ok(results)
    }

    fn search_batch_filters<T: FloatElem>(
        &self,
        queries: &[T],
        dim: usize,
        filters: &[Option<FilterExpr>],
        opts: &SearchOptions,
    ) -> Result<Vec<StoreSearchResult>> {
        let n = batch_rows(queries, dim)?;
        if filters.len() != n {
            return Err(UltrafineError::InvalidParameter(format!(
                "{} filters for {n} queries",
                filters.len(),
            )));
        }
        if opts.filter.is_some() {
            return Err(UltrafineError::InvalidParameter(
                "per-query filters replace opts.filter".into(),
            ));
        }
        opts.checked_ties()?;
        opts.post_filter().check()?;

        for expr in filters.iter().flatten() {
            expr.check_operands()?;
        }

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
                        .expect("a filter with checked operands serializes");
                    if let Some(&g) = by_json.get(&key) {
                        groups[g].1.push(i);
                    } else {
                        by_json.insert(key, groups.len());
                        groups.push((Some(expr), vec![i]));
                    }
                }
            }
        }

        let guard = self.version_for(groups.iter().filter_map(|(f, _)| *f))?;
        let Some(store_dim) = guard.dim else {
            return self.empty_batch_results(queries, n, opts);
        };
        if n == 0 {
            return Ok(Vec::new());
        }
        check_batch_dim(dim, store_dim)?;
        let padded_dim = guard.vectors.as_ref().unwrap().padded_dim();
        let (padded, q_norms) = prepare_batch_queries(queries, dim, padded_dim)?;

        struct PreparedGroup<'a, 'q> {
            ix: Vec<usize>,
            padded: Vec<&'q [i16]>,
            q_norms: Vec<u64>,
            opts: SearchOptions,
            cands: OwnedCandidates<'a>,
        }

        // (scan_len, work, group), work = allowed records x queries. A group more than its fair
        // share of the total (and big enough for the engine to fan out) runs alone on the whole
        // budget; the rest run side by side, one thread each. An only group has the whole budget
        // too: the engine decides whether to fan out, as in `search_batch`.
        let mut sized = Vec::with_capacity(groups.len());
        let now_ms = guard.clock.now_ms();
        for (f, ix) in groups {
            let group_opts = SearchOptions {
                filter: f.cloned(),
                ..opts.clone()
            };
            let cands = guard.scan_candidates(group_opts.scope(), now_ms)?;
            let mask = cands.as_mask(&guard.tombstones);
            let m = mask.candidate_count(guard.tombstones.len());
            let scan_len = mask.scan_len(guard.tombstones.len());
            let work = m.max(1) * ix.len();
            let group_padded = ix
                .iter()
                .map(|&i| &padded[i * padded_dim..(i + 1) * padded_dim])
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

        let run = |g: &PreparedGroup<'_, '_>, threads: Threads| {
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
        let (wide_done, small_done) = self.budget().run(opts.threads, |t| {
            let workers = fan_out(t).unwrap_or(1);
            let (mut small, mut large) = (Vec::new(), Vec::new());
            for (m, work, g) in &sized {
                if sized.len() == 1 || (*m >= SCAN_PAR_MIN_DOCS && *work * workers > total) {
                    large.push(g);
                } else {
                    small.push((*work, g));
                }
            }
            // Longest work first onto the least-loaded worker.
            small.sort_by_key(|g| std::cmp::Reverse(g.0));

            let wide_done = large.iter().map(|g| run(g, t)).collect::<Result<Vec<_>>>();
            let n = workers.min(small.len()).max(1);
            let mut buckets: Vec<(usize, Vec<&PreparedGroup<'_, '_>>)> =
                (0..n).map(|_| (0, Vec::new())).collect();
            for (w, g) in &small {
                let b = buckets.iter_mut().min_by_key(|b| b.0).unwrap();
                b.0 += *w;
                b.1.push(*g);
            }
            let per_bucket = |b: &(usize, Vec<&PreparedGroup<'_, '_>>)| -> Result<Vec<_>> {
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

        let mut out: Vec<Option<StoreSearchResult>> = (0..n).map(|_| None).collect();
        for (i, r) in wide_done?.into_iter().chain(small_done?).flatten() {
            out[i] = Some(r);
        }
        Ok(out
            .into_iter()
            .map(|r| {
                let res = r.expect("every query is in one group");
                self.telemetry().record(&res.cert);
                res
            })
            .collect())
    }

    fn search_mmr<T: FloatElem>(
        &self,
        query: &[T],
        opts: &MmrSearchOptions,
    ) -> Result<StoreSearchResult> {
        let post = opts.post_filter().check()?;
        let lambda_mult = opts.lambda_mult;
        if !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let guard = self.version_for(opts.filter.iter())?;
        if guard.metric != Metric::Cosine {
            return Err(UltrafineError::InvalidParameter(
                "search_mmr needs a cosine store".to_string(),
            ));
        }
        let Some(dim) = guard.dim else {
            T::validate_finite(query)?;
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: SearchCertificate::empty(opts.k, 0),
            };
            self.telemetry().record(&res.cert);
            return Ok(res);
        };
        if query.len() != dim {
            return Err(UltrafineError::DimMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let vectors = guard.vectors.as_ref().unwrap();
        let (q_padded, q_norm) = T::prepare_unit_padded(query, vectors.padded_dim())?;
        let cands = guard.scan_candidates(opts.scope(), guard.clock.now_ms())?;
        let total_candidates = cands.len(vectors.len());
        if total_candidates == 0 || opts.k == 0 {
            let res = StoreSearchResult {
                hits: Vec::new(),
                cert: SearchCertificate::empty(opts.k, total_candidates),
            };
            self.telemetry().record(&res.cert);
            return Ok(res);
        }
        let mask = cands.as_mask(&guard.tombstones);
        let fetch = opts.fetch_k.max(opts.k);
        let (pool, cert) = self.budget().run(opts.threads, |t| {
            guard.ranked_in(
                &q_padded,
                q_norm,
                post,
                fetch,
                TiePolicy::Cut,
                t,
                mask,
                None,
            )
        });
        let dots: Vec<i64> = pool.iter().map(|h| h.exact.cosine_dot()).collect();
        let mut scratch = vec![0i16; vectors.padded_dim()];
        let selected = mmr_select(&dots, opts.k, lambda_mult, |pos| {
            vectors.exact_row(pool[pos].slot, &mut scratch).to_vec()
        });
        let res = StoreSearchResult {
            hits: guard.read_hits(
                selected.iter().map(|&p| pool[p].clone()).collect(),
                opts.with_payload,
            )?,
            cert: cert.for_mmr(selected.len()),
        };
        self.telemetry().record(&res.cert);
        Ok(res)
    }
}

impl<V: Versioned> Searches for V {}
