//! Segmented and single-index search drivers over a map spec and tie order.

use super::certify::{BySlot, SearchCertificate, StreamingPartition, TieOrder};
use super::metric::{Identity, MapBounds, MapSpec};
use super::query::PreparedQuery;
use super::scan::{
    SCAN_PAR_MIN_DOCS, ScanMask, Seg, batch_split_min_docs, batch_split_min_work, clustered_rule,
    finish_par_min_docs,
};
use super::{PassTimings, SearchResult, VerifiedIndex};
#[cfg(feature = "__internals")]
use crate::error::{Result, UltrafineError};
use crate::simd::SimdTier;
use crate::threads::{INLINE, Threads, fan_out};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSlice,
};
use std::time::Instant;

/// One part of a segmented search: an index, its candidates, its map spec, and the global doc
/// of its local doc 0. Parts are in ascending `doc_base` order with disjoint doc ranges, all of
/// one padded dimension.
pub(crate) struct Segment<'a, S> {
    pub(crate) index: &'a VerifiedIndex,
    pub(crate) mask: ScanMask<'a>,
    pub(crate) spec: &'a S,
    pub(crate) doc_base: usize,
}

/// Bounds shared by every part, and each part's candidate count and scan offset.
fn seg_layout<S>(parts: &[Segment<'_, S>]) -> (MapBounds, usize, Vec<usize>) {
    debug_assert!(parts.windows(2).all(|w| {
        w[0].index.padded_dim == w[1].index.padded_dim
            && w[0].doc_base + w[0].index.n_docs <= w[1].doc_base
    }));
    let mut bounds = parts[0].index.map_bounds();
    let mut m = 0usize;
    let mut pos_bases = Vec::with_capacity(parts.len());
    let mut pos = 0usize;
    for p in parts {
        bounds = bounds.union(p.index.map_bounds());
        m += p.mask.candidate_count(p.index.n_docs);
        pos_bases.push(pos);
        pos += p.mask.pos_span(p.index.n_docs);
    }
    (bounds, m, pos_bases)
}

fn empty_result(k: usize, m: usize) -> SearchResult {
    SearchResult {
        indices: Vec::new(),
        scores: Vec::new(),
        raw_scores_i64: Vec::new(),
        cert: SearchCertificate::empty(k, m),
    }
}

/// Top-`k` over the union of `parts` (non-empty): one query preparation, one
/// Stage-1 scan of every part (largest first is the caller's order) into one partition with one
/// shared cutoff, one finish. Identical in indices and scores to one index holding every part's
/// docs at their global doc ids, under the same spec and tie order.
pub(crate) fn search_segments<S: MapSpec, T: TieOrder>(
    parts: &[Segment<'_, S>],
    q_padded: &[i16],
    n_q: u64,
    k: usize,
    threads: Threads,
    tie: &T,
) -> SearchResult {
    let (bounds, m, pos_bases) = seg_layout(parts);
    if m == 0 || k == 0 {
        return empty_result(k, m);
    }
    let eff_k = k.min(m);
    let prepared = parts[0].index.prepare_query(q_padded);
    let tier = SimdTier::detect();
    let maps: Vec<S::Map> = parts
        .iter()
        .map(|p| p.spec.build(bounds, &prepared, n_q))
        .collect();
    let segs: Vec<Seg<'_, S::Map>> = parts
        .iter()
        .zip(&maps)
        .zip(&pos_bases)
        .map(|((p, map), &pos_base)| Seg {
            index: p.index,
            mask: p.mask,
            maps: std::slice::from_ref(map),
            pos_base,
            doc_base: p.doc_base,
        })
        .collect();
    let part = VerifiedIndex::scan_segments(&segs, &prepared, tier, eff_k, m, threads);
    VerifiedIndex::finish_segments(q_padded, &prepared, &segs, 0, eff_k, m, part, None, tie)
}

/// Batched [`search_segments`]: each result is identical to `search_segments` on that query.
pub(crate) fn search_segments_batch<S: MapSpec, T: TieOrder>(
    parts: &[Segment<'_, S>],
    queries: &[&[i16]],
    n_q: &[u64],
    k: usize,
    threads: Threads,
    tie: &T,
) -> Vec<SearchResult> {
    debug_assert!(queries.iter().all(|q| q.len() == parts[0].index.padded_dim));
    debug_assert_eq!(queries.len(), n_q.len());
    let (bounds, m, pos_bases) = seg_layout(parts);
    let single = |q: &[i16], n: u64| {
        if let [p] = parts {
            p.index
                .search_indexed_i16_timed(q, p.mask, k, threads, None, p.spec, n, tie)
        } else {
            search_segments(parts, q, n, k, threads, tie)
        }
    };
    if m == 0 || k == 0 || queries.len() <= 1 {
        // Nothing to share: single-query searches, which the batch must match exactly anyway.
        return queries
            .iter()
            .zip(n_q)
            .map(|(q, &n)| single(q, n))
            .collect();
    }
    // Below `SCAN_PAR_MIN_DOCS` the scan runs inline for small `m`. Clustered filters use
    // zero-merge query fan-out; non-clustered filters fan out over `MAX_BATCH_Q`-aligned query
    // strips only when `m < BATCH_SPLIT_MIN_DOCS` or the strips use more than half the `n`
    // workers, otherwise falling through to `scan_chunk_size_batch` (`m`-split).
    let scan_len: usize = parts.iter().map(|p| p.mask.scan_len(p.index.n_docs)).sum();
    if scan_len < SCAN_PAR_MIN_DOCS
        && m * queries.len() >= batch_split_min_work()
        && let Some(n) = fan_out(threads)
    {
        let clustered_filter = match parts {
            [p] if clustered_rule() != 0 => match p.mask {
                ScanMask::Slots(ids) => {
                    ids.len() >= 16
                        && ids[0] < ids[ids.len() / 2]
                        && ids[ids.len() / 2] < ids[ids.len() - 1]
                        && ids[ids.len() - 1] - ids[0] < ids.len() * 4
                }
                ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } => {
                    count >= 16 && {
                        let lo = base as u32;
                        let hi = (base + p.index.n_docs) as u32;
                        let mut it = bitmap.range(lo..hi);
                        it.next()
                            .zip(it.next_back())
                            .is_some_and(|(first, last)| ((last - first) as usize) < count * 4)
                    }
                }
                ScanMask::All | ScanMask::DeadMask { .. } => false,
            },
            _ => false,
        };
        let mut chunk = queries.len().div_ceil(n);
        if !clustered_filter {
            chunk = chunk.next_multiple_of(crate::simd::rows::MAX_BATCH_Q);
        }
        let use_query_fanout = chunk < queries.len()
            && (clustered_filter
                || m < batch_split_min_docs()
                || queries.len().div_ceil(chunk) * 2 > n);
        if use_query_fanout {
            let parts_out: Vec<Vec<SearchResult>> = queries
                .par_chunks(chunk)
                .zip(n_q.par_chunks(chunk))
                .map(|(qs, ns)| search_segments_batch(parts, qs, ns, k, INLINE, tie))
                .collect();
            return parts_out.into_iter().flatten().collect();
        }
    }
    let eff_k = k.min(m);
    let tier = SimdTier::detect();
    let prepared: Vec<PreparedQuery> = queries
        .iter()
        .map(|q| parts[0].index.prepare_query(q))
        .collect();
    let maps: Vec<Vec<S::Map>> = parts
        .iter()
        .map(|p| {
            prepared
                .iter()
                .zip(n_q)
                .map(|(pq, &n)| p.spec.build(bounds, pq, n))
                .collect()
        })
        .collect();
    let segs: Vec<Seg<'_, S::Map>> = parts
        .iter()
        .zip(&maps)
        .zip(&pos_bases)
        .map(|((p, maps), &pos_base)| Seg {
            index: p.index,
            mask: p.mask,
            maps,
            pos_base,
            doc_base: p.doc_base,
        })
        .collect();
    let parts_scanned =
        VerifiedIndex::scan_segments_batch(&segs, &prepared, tier, eff_k, m, threads);
    let finish = |(i, part): (usize, StreamingPartition)| {
        VerifiedIndex::finish_segments(
            queries[i],
            &prepared[i],
            &segs,
            i,
            eff_k,
            m,
            part,
            None,
            tie,
        )
    };
    // Finishing a query over a handful of candidates takes microseconds: below
    // `FINISH_PAR_MIN_DOCS` a rayon fan-out costs more than it saves (0.6-0.7x at m = 107, 5T).
    let workers = (m >= finish_par_min_docs())
        .then(|| fan_out(threads))
        .flatten();
    if let Some(n) = workers {
        // At most `n` pieces, so at most `n` threads.
        let min_len = parts_scanned.len().div_ceil(n);
        parts_scanned
            .into_par_iter()
            .enumerate()
            .with_min_len(min_len)
            .map(finish)
            .collect()
    } else {
        parts_scanned.into_iter().enumerate().map(finish).collect()
    }
}

/// Segmented search over `indexes` (doc `d` of `indexes[i]` is global doc `d` plus the lengths
/// of the earlier indexes), each optionally restricted to `allowed[i]`, for `Q` row-major `f32`
/// queries under cosine. Results are identical in indices and scores to one index holding
/// every row in that order. Errors: empty `indexes`, a dimension mismatch, `allowed` of the
/// wrong length, or an invalid allowed id.
#[cfg(feature = "__internals")]
pub fn search_segments_f32(
    indexes: &[&VerifiedIndex],
    allowed: Option<&[&[usize]]>,
    queries: &[f32],
    k: usize,
    threads: Threads,
) -> Result<Vec<SearchResult>> {
    let Some(first) = indexes.first() else {
        return Err(UltrafineError::InvalidParameter(
            "search_segments_f32 needs at least one index".to_string(),
        ));
    };
    if let Some(ix) = indexes
        .iter()
        .find(|ix| ix.logical_dim != first.logical_dim)
    {
        return Err(UltrafineError::DimMismatch {
            expected: first.logical_dim,
            got: ix.logical_dim,
        });
    }
    if allowed.is_some_and(|a| a.len() != indexes.len()) {
        return Err(UltrafineError::InvalidParameter(
            "allowed must hold one id list per index".to_string(),
        ));
    }
    let padded = first.pad_float_batch(queries)?;
    let q_slices: Vec<&[i16]> = padded.chunks_exact(first.padded_dim).collect();
    let mut parts = Vec::with_capacity(indexes.len());
    let mut doc_base = 0usize;
    for (i, ix) in indexes.iter().enumerate() {
        let mask = match allowed {
            Some(a) => {
                ix.validate_allowed_ids(a[i])?;
                ScanMask::Slots(a[i])
            }
            None => ScanMask::All,
        };
        parts.push(Segment {
            index: ix,
            mask,
            spec: &Identity,
            doc_base,
        });
        doc_base += ix.n_docs;
    }
    let n_q = vec![0u64; q_slices.len()];
    Ok(search_segments_batch(
        &parts, &q_slices, &n_q, k, threads, &BySlot,
    ))
}

impl VerifiedIndex {
    /// Cosine search of `Q` row-major `f32` queries over the docs of `ids`, the way a store runs a
    /// filtered search once its filter is evaluated.
    ///
    /// # Errors
    /// As [`Self::search_batch_f32`]; `OutOfBoundsId` for an id `>= len()`.
    #[cfg(feature = "__internals")]
    pub fn search_batch_bitmap_f32(
        &self,
        queries: &[f32],
        ids: &roaring::RoaringBitmap,
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        if let Some(id) = ids.max().map(|id| id as usize)
            && id >= self.n_docs
        {
            let n_docs = self.n_docs;
            return Err(UltrafineError::OutOfBoundsId { id, n_docs });
        }
        let padded = self.pad_float_batch(queries)?;
        let mask = ScanMask::Bitmap {
            bitmap: ids,
            base: 0,
            count: ids.len() as usize,
        };
        let q_slices: Vec<&[i16]> = padded.chunks_exact(self.padded_dim).collect();
        let n_q = vec![0u64; q_slices.len()];
        Ok(self.search_batch_mapped(&q_slices, &n_q, mask, k, threads, &Identity, &BySlot))
    }

    /// Pre-padded search under a [`MapSpec`] (`n_q`: the query's Q20.20 norm); `mask` must be
    /// pre-validated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_padded_mapped<S: MapSpec, T: TieOrder>(
        &self,
        q_padded: &[i16],
        n_q: u64,
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        spec: &S,
        tie: &T,
    ) -> SearchResult {
        debug_assert_eq!(q_padded.len(), self.padded_dim);
        self.search_indexed_i16_timed(q_padded, mask, k, threads, None, spec, n_q, tie)
    }

    /// Core Top-k search shared across full-corpus and subset-filtered scans.
    pub(super) fn search_indexed_i16(
        &self,
        q_padded: &[i16],
        allowed_ids: Option<&[usize]>,
        k: usize,
        threads: Threads,
    ) -> SearchResult {
        self.search_indexed_i16_timed(
            q_padded,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            threads,
            None,
            &Identity,
            0,
            &BySlot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_indexed_i16_timed<S: MapSpec, T: TieOrder>(
        &self,
        q_padded: &[i16],
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        mut timing: Option<(&mut PassTimings, Instant)>,
        spec: &S,
        n_q: u64,
        tie: &T,
    ) -> SearchResult {
        let mut mark = |field: fn(&mut PassTimings) -> &mut u64| {
            if let Some((t, last)) = timing.as_mut() {
                let now = Instant::now();
                *field(t) = now.duration_since(*last).as_nanos() as u64;
                *last = now;
            }
        };
        let m = mask.candidate_count(self.n_docs);

        if m == 0 || k == 0 {
            return empty_result(k, m);
        }

        let eff_k = k.min(m);
        let prepared = self.prepare_query(q_padded);
        let tier = SimdTier::detect();
        mark(|t| &mut t.prepare_ns);

        let map = spec.build(self.map_bounds(), &prepared, n_q);
        let segs = [Seg {
            index: self,
            mask,
            maps: std::slice::from_ref(&map),
            pos_base: 0,
            doc_base: 0,
        }];
        let part = Self::scan_segments(&segs, &prepared, tier, eff_k, m, threads);
        mark(|t| &mut t.scan_ns);
        Self::finish_segments(q_padded, &prepared, &segs, 0, eff_k, m, part, timing, tie)
    }

    pub(super) fn search_batch_indexed_i16(
        &self,
        queries: &[&[i16]],
        allowed_ids: Option<&[usize]>,
        k: usize,
        threads: Threads,
    ) -> Vec<SearchResult> {
        let n_q = vec![0u64; queries.len()];
        self.search_batch_mapped(
            queries,
            &n_q,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            threads,
            &Identity,
            &BySlot,
        )
    }

    /// Batch search under a [`MapSpec`] (`n_q[i]`: query `i`'s Q20.20 norm). Each result is
    /// identical to the single-query search of that query under the same spec.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_batch_mapped<S: MapSpec, T: TieOrder>(
        &self,
        queries: &[&[i16]],
        n_q: &[u64],
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        spec: &S,
        tie: &T,
    ) -> Vec<SearchResult> {
        let part = [Segment {
            index: self,
            mask,
            spec,
            doc_base: 0,
        }];
        search_segments_batch(&part, queries, n_q, k, threads, tie)
    }
}
