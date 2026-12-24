//! Stage-1 scan over candidate slots: masks, chunking, and segment scans.

use super::VerifiedIndex;
use super::certify::{StreamingPartition, StreamingTopK};
use super::finish::FINISH_PAR_MIN_DOCS;
use super::metric::ScoreMap;
use super::query::PreparedQuery;
use crate::simd::rows::{BatchBufs, Docs, GATHER_AHEAD, MAX_BATCH_Q, MAX_DOCS, RowBatch};
use crate::simd::{SimdTier, TILE_DOCS};
use crate::threads::{Threads, fan_out};
use crate::util::bitset::ChunkedBitset;
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use roaring::RoaringBitmap;
use std::sync::atomic::AtomicI64;

/// Exact rows hinted (`madvise(WILLNEED)`) ahead of the second-pass reads.
pub(super) const PREFETCH_WINDOW: usize = 256;

pub(crate) const STREAM_BATCH_DOCS: usize = MAX_DOCS;

const _: () = assert!(STREAM_BATCH_DOCS.is_multiple_of(TILE_DOCS));

/// Which slots of an index participate in a scan.
#[derive(Clone, Copy)]
pub(crate) enum ScanMask<'a> {
    /// Every slot `0..n_docs` is live and visible.
    All,
    /// Unfiltered scan over `0..n_docs` skipping dead slots: doc `d` is slot `base + d` of
    /// `tombstones` and `expired`.
    DeadMask {
        tombstones: &'a ChunkedBitset,
        base: usize,
        expired: Option<&'a RoaringBitmap>,
        visible_count: usize,
    },
    /// Arbitrary subset of slot indices.
    Slots(&'a [usize]),
    /// Sorted subset of local slots `0..n_docs` stored at offset `base` in `bitmap`.
    Bitmap {
        bitmap: &'a RoaringBitmap,
        base: usize,
        count: usize,
    },
}

impl<'a> ScanMask<'a> {
    #[inline]
    pub(crate) fn candidate_count(self, n_docs: usize) -> usize {
        match self {
            Self::All => n_docs,
            Self::DeadMask { visible_count, .. } => visible_count,
            Self::Slots(ids) => ids.len(),
            Self::Bitmap { count, .. } => count,
        }
    }

    #[inline]
    pub(crate) fn scan_len(self, n_docs: usize) -> usize {
        match self {
            Self::All | Self::DeadMask { .. } => n_docs,
            Self::Slots(ids) => ids.len(),
            Self::Bitmap { count, .. } => count,
        }
    }

    /// Width reserved in the global position space for this segment so `resolve(pos)` maps back
    /// to `(si, local_doc)` in `O(1)`.
    #[inline]
    pub(crate) fn pos_span(self, n_docs: usize) -> usize {
        match self {
            Self::All | Self::DeadMask { .. } | Self::Bitmap { .. } => n_docs,
            Self::Slots(ids) => ids.len(),
        }
    }

    #[inline]
    pub(crate) fn allowed_ids(self) -> Option<&'a [usize]> {
        match self {
            Self::All | Self::DeadMask { .. } | Self::Bitmap { .. } => None,
            Self::Slots(ids) => Some(ids),
        }
    }
}

/// Dead flags of docs `pos..pos + count` (slots `base + pos..`): deleted or expired.
#[inline]
fn window_dead_mask<'a>(
    tombstones: &ChunkedBitset,
    base: usize,
    expired: Option<&RoaringBitmap>,
    pos: usize,
    count: usize,
    scratch: &'a mut [bool; STREAM_BATCH_DOCS],
) -> &'a [bool] {
    let dst = &mut scratch[..count];
    let lo = base + pos;
    tombstones.copy_window(lo, dst);
    if let Some(exp) = expired {
        for slot in exp.range(lo as u32..(lo + count) as u32) {
            dst[slot as usize - lo] = true;
        }
    }
    dst
}

/// Pass 1 runs inline below this many candidates.
pub(crate) const SCAN_PAR_MIN_DOCS: usize = 8192;

/// Single-query Pass-1 fan-out threshold for `__internals` builds (benches sweep it); release
/// builds read the constant [`SCAN_PAR_MIN_DOCS`].
#[cfg(feature = "__internals")]
pub static SCAN_PAR_MIN_DOCS_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(SCAN_PAR_MIN_DOCS);

#[cfg(feature = "__internals")]
#[inline]
fn scan_par_min_docs() -> usize {
    SCAN_PAR_MIN_DOCS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(feature = "__internals"))]
#[inline(always)]
const fn scan_par_min_docs() -> usize {
    SCAN_PAR_MIN_DOCS
}

/// `__internals` switch (benches set it): a single query with an id-list mask never fans out.
/// Batches and unfiltered single queries keep the release rule.
#[cfg(feature = "__internals")]
pub static SCAN_FILTERED_INLINE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Single-query Pass-1 chunk size: [`scan_chunk_size`], or inline when a bench set
/// `SCAN_FILTERED_INLINE` and `segs` carry an id list.
#[inline]
fn single_chunk_size<M>(segs: &[Seg<'_, M>], threads: Threads, scan_len: usize) -> Option<usize> {
    #[cfg(feature = "__internals")]
    if SCAN_FILTERED_INLINE.load(std::sync::atomic::Ordering::Relaxed)
        && segs
            .iter()
            .any(|s| matches!(s.mask, ScanMask::Slots(_) | ScanMask::Bitmap { .. }))
    {
        return None;
    }
    #[cfg(not(feature = "__internals"))]
    let _ = segs;
    scan_chunk_size(threads, scan_len)
}

/// Minimum candidate count for `m`-split parallelism in batched scans.
pub(super) const BATCH_SPLIT_MIN_DOCS: usize = 512;

/// Pass-1 chunk size over `m` candidates, or `None` to scan inline. With the whole pool the
/// chunks are fine-grained (~4 per thread) for work stealing across asymmetric cores; with a
/// cap `k` below the pool size there are exactly `k` contiguous chunks, so at most `k` threads
/// work. Results do not depend on the chunking (ties break by slot).
fn scan_chunk_size(threads: Threads, m: usize) -> Option<usize> {
    if m < scan_par_min_docs() {
        return None;
    }
    let n = fan_out(threads)?;
    let size = if n < rayon::current_num_threads() || m < n * 4 * 1024 {
        m.div_ceil(n)
    } else {
        (m / (n * 4)).min(4096)
    };
    Some(size.next_multiple_of(TILE_DOCS))
}

/// Pass-1 chunk size for batched scans: matches [`scan_chunk_size`] above `SCAN_PAR_MIN_DOCS`,
/// and splits medium batches (`m >= BATCH_SPLIT_MIN_DOCS`, `m * nq >= FINISH_PAR_MIN_DOCS`) evenly
/// across `n` threads so each thread reads its slice once and scores all queries together.
fn scan_chunk_size_batch(threads: Threads, m: usize, nq: usize) -> Option<usize> {
    if m >= SCAN_PAR_MIN_DOCS {
        return scan_chunk_size(threads, m);
    }
    if m >= BATCH_SPLIT_MIN_DOCS && m * nq >= FINISH_PAR_MIN_DOCS {
        let n = fan_out(threads)?;
        return Some(m.div_ceil(n).next_multiple_of(TILE_DOCS));
    }
    None
}

/// A [`Segment`] as the scan sees it: one built map per query and where its scan positions
/// start in the shared position space.
pub(crate) struct Seg<'s, M> {
    pub(super) index: &'s VerifiedIndex,
    pub(super) mask: ScanMask<'s>,
    pub(super) maps: &'s [M],
    pub(super) pos_base: usize,
    pub(super) doc_base: usize,
}

impl<M: ScoreMap> Seg<'_, M> {
    /// Score docs `pos..pos + count` of an unfiltered or dead-masked scan and push them through
    /// [`ScoreMap::push_tiles`]. A function of its own, so that its lines are not counted as
    /// missed in the scan of a map without `TILE_REJECT`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_tiles(
        &self,
        acc: &mut StreamingTopK,
        tier: SimdTier,
        prepared: &PreparedQuery,
        pos: usize,
        count: usize,
        e_max: i64,
        (vals, dead): (
            &mut [i64; STREAM_BATCH_DOCS],
            &mut [bool; STREAM_BATCH_DOCS],
        ),
    ) {
        let vals = &mut vals[..count];
        self.index
            .rows
            .view()
            .values(tier, &prepared.codes, pos, vals);
        let dead = match self.mask {
            ScanMask::DeadMask {
                tombstones,
                base,
                expired,
                ..
            } => Some(window_dead_mask(
                tombstones, base, expired, pos, count, dead,
            )),
            _ => None,
        };
        let at = self.pos_base + pos;
        let errs = |d: usize, out: &mut [u64]| self.index.stage1_errs(prepared, d, out);
        self.maps[0].push_tiles(acc, at, pos, dead, vals, e_max, errs);
    }
}

impl<M> Seg<'_, M> {
    #[inline]
    pub(super) fn scan_len(&self) -> usize {
        self.mask.scan_len(self.index.n_docs)
    }

    /// Local doc at local scan position `pos`.
    #[inline]
    pub(super) fn doc_at(&self, pos: usize) -> usize {
        self.mask.allowed_ids().map_or(pos, |ids| ids[pos])
    }
}

/// `(segment, start, end)` of chunk `ci` when each segment's scan is cut into `chunk_size`
/// pieces, segments in order. `ci` is below the total chunk count.
fn chunk_at<M>(segs: &[Seg<'_, M>], chunk_size: usize, mut ci: usize) -> (usize, usize, usize) {
    let mut si = 0;
    loop {
        let len = segs[si].scan_len();
        let n = len.div_ceil(chunk_size);
        if ci < n || si + 1 == segs.len() {
            let start = ci * chunk_size;
            return (si, start.min(len), (start + chunk_size).min(len));
        }
        ci -= n;
        si += 1;
    }
}

/// Cosine (`M::IDENTITY`) lazy error-skip threshold; `i64::MIN` (disabled) for other metrics.
#[inline(always)]
fn lazy_v_skip<M: ScoreMap>(acc: &StreamingTopK, e_max: u128) -> i64 {
    if M::IDENTITY {
        acc.cosine_lazy_v_thresh(e_max)
    } else {
        i64::MIN
    }
}

impl VerifiedIndex {
    /// Stage 1: stream every candidate of every segment's tracked score into one certified
    /// partition (single query, `maps[0]` of each segment). Chunks of all segments share one
    /// pruning cutoff; positions are global (`pos_base + local position`).
    pub(super) fn scan_segments<M: ScoreMap>(
        segs: &[Seg<'_, M>],
        prepared: &PreparedQuery,
        tier: SimdTier,
        eff_k: usize,
        m: usize,
        threads: Threads,
    ) -> StreamingPartition {
        let scan_len: usize = segs.iter().map(Seg::scan_len).sum();
        let scan_range = |seg: &Seg<'_, M>,
                          acc: &mut StreamingTopK,
                          start: usize,
                          end: usize,
                          shared: Option<&AtomicI64>,
                          bm_u32: &[u32]| {
            let map = &seg.maps[0];
            let rows = seg.index.rows.view();
            let (max_r, max_dh) = seg.index.max_rd();
            let e_max = u128::from(prepared.q_res_l2) * u128::from(max_dh)
                + u128::from(prepared.q_l2) * u128::from(max_r);
            let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
            let mut vals = [0i64; STREAM_BATCH_DOCS];
            let mut dead_scratch = [false; STREAM_BATCH_DOCS];
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + GATHER_AHEAD];
            let e_max_i64 = i64::try_from(e_max).unwrap_or(i64::MAX);
            let tile_reject = M::TILE_REJECT && e_max_i64 < 1 << 40;
            let mut pos = start;
            while pos < end {
                if let Some(shared) = shared {
                    acc.sync_cutoff(shared);
                }
                let count = (end - pos).min(STREAM_BATCH_DOCS);
                let buf = &mut batch[..count];
                match seg.mask {
                    ScanMask::All | ScanMask::DeadMask { .. } if tile_reject => {
                        let bufs = (&mut vals, &mut dead_scratch);
                        seg.push_tiles(acc, tier, prepared, pos, count, e_max_i64, bufs);
                    }
                    ScanMask::Bitmap { .. } => {
                        let lookahead = (end - pos).min(STREAM_BATCH_DOCS + GATHER_AHEAD);
                        let ids = &mut id_buf[..lookahead];
                        for (dst, &s) in ids.iter_mut().zip(&bm_u32[pos..pos + lookahead]) {
                            *dst = s as usize;
                        }
                        let v_skip = lazy_v_skip::<M>(acc, e_max);
                        rows.score_ids(tier, &prepared.codes, v_skip, ids, buf);
                        map.push_range(acc, |j| seg.pos_base + ids[j], |j| ids[j], buf);
                    }
                    ScanMask::All => {
                        rows.score(tier, &prepared.codes, pos, buf);
                        let at = seg.pos_base + pos;
                        map.push_range(acc, |j| at + j, |j| pos + j, buf);
                    }
                    ScanMask::DeadMask {
                        tombstones,
                        base,
                        expired,
                        ..
                    } => {
                        rows.score(tier, &prepared.codes, pos, buf);
                        let dead = window_dead_mask(
                            tombstones,
                            base,
                            expired,
                            pos,
                            count,
                            &mut dead_scratch,
                        );
                        map.push_range_masked(acc, seg.pos_base + pos, pos, dead, buf);
                    }
                    ScanMask::Slots(ids) => {
                        let v_skip = lazy_v_skip::<M>(acc, e_max);
                        rows.score_ids(tier, &prepared.codes, v_skip, &ids[pos..end], buf);
                        let at = seg.pos_base + pos;
                        map.push_range(acc, |j| at + j, |j| ids[pos + j], buf);
                    }
                }
                pos += count;
            }
        };
        let acc = if let Some(chunk_size) = single_chunk_size(segs, threads, scan_len) {
            let par_u32: Vec<Vec<u32>> = segs
                .iter()
                .map(|seg| match seg.mask {
                    ScanMask::Bitmap {
                        bitmap,
                        base,
                        count,
                    } => {
                        let lo = base as u32;
                        let hi = (base + seg.index.n_docs) as u32;
                        let mut v = Vec::with_capacity(count);
                        v.extend(bitmap.range(lo..hi).map(|s| s - lo));
                        v
                    }
                    _ => Vec::new(),
                })
                .collect();
            let n_chunks: usize = segs.iter().map(|s| s.scan_len().div_ceil(chunk_size)).sum();
            let shared = AtomicI64::new(i64::MIN);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || StreamingTopK::new(eff_k, m),
                    |mut acc, ci| {
                        let (si, start, end) = chunk_at(segs, chunk_size, ci);
                        scan_range(&segs[si], &mut acc, start, end, Some(&shared), &par_u32[si]);
                        acc
                    },
                )
                .reduce(
                    || StreamingTopK::new(eff_k, m),
                    |mut a, b| {
                        a.merge(b);
                        a
                    },
                )
        } else {
            let mut acc = StreamingTopK::new(eff_k, m);
            let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + GATHER_AHEAD];
            for seg in segs {
                if let ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } = seg.mask
                {
                    if count == 0 {
                        continue;
                    }
                    let map = &seg.maps[0];
                    let (max_r, max_dh) = seg.index.max_rd();
                    let e_max = u128::from(prepared.q_res_l2) * u128::from(max_dh)
                        + u128::from(prepared.q_l2) * u128::from(max_r);
                    let lo = base as u32;
                    let hi = (base + seg.index.n_docs) as u32;
                    let mut it = bitmap.range(lo..hi);
                    let mut buffered = 0usize;
                    loop {
                        while buffered < STREAM_BATCH_DOCS + GATHER_AHEAD {
                            let Some(s) = it.next() else { break };
                            id_buf[buffered] = (s - lo) as usize;
                            buffered += 1;
                        }
                        if buffered == 0 {
                            break;
                        }
                        let n = buffered.min(STREAM_BATCH_DOCS);
                        let v_skip = lazy_v_skip::<M>(&acc, e_max);
                        let ids = &id_buf[..buffered];
                        let buf = &mut batch[..n];
                        seg.index
                            .rows
                            .view()
                            .score_ids(tier, &prepared.codes, v_skip, ids, buf);
                        map.push_range(&mut acc, |j| seg.pos_base + ids[j], |j| ids[j], buf);
                        let rem = buffered - n;
                        id_buf.copy_within(n..buffered, 0);
                        buffered = rem;
                    }
                } else {
                    scan_range(seg, &mut acc, 0, seg.scan_len(), None, &[]);
                }
            }
            acc
        };
        acc.finalize(m)
    }

    /// Stage 1 for many queries over `segs` (`maps[i]` of each segment for query `i`): the same
    /// chunking as [`Self::scan_segments`], but each `STREAM_BATCH_DOCS` candidates are scored for
    /// every query, [`MAX_BATCH_Q`] at a time, while their codes are in cache.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_segments_batch<M: ScoreMap>(
        segs: &[Seg<'_, M>],
        prepared: &[PreparedQuery],
        tier: SimdTier,
        eff_k: usize,
        m: usize,
        threads: Threads,
    ) -> Vec<StreamingPartition> {
        let nq = prepared.len();
        let scan_len: usize = segs.iter().map(Seg::scan_len).sum();
        // Bounds every row the kernels score.
        let max_d_hat = segs.iter().map(|s| s.index.max_rd().1).max().unwrap_or(0);
        let groups: Vec<RowBatch<'_>> = prepared
            .chunks(MAX_BATCH_Q)
            .map(|qs| RowBatch::new(tier, qs.iter().map(|q| &q.codes), max_d_hat))
            .collect();
        // Materialize bitmap segments once across all `Q` queries in the batch.
        let bm_ids: Vec<Vec<usize>> = segs
            .iter()
            .map(|s| match s.mask {
                ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } => {
                    let lo = base as u32;
                    let hi = (base + s.index.n_docs) as u32;
                    let mut v = Vec::with_capacity(count);
                    v.extend(bitmap.range(lo..hi).map(|x| (x - lo) as usize));
                    v
                }
                _ => Vec::new(),
            })
            .collect();
        let seg_ids = |si: usize| -> Option<&[usize]> {
            segs[si]
                .mask
                .allowed_ids()
                .or_else(|| matches!(segs[si].mask, ScanMask::Bitmap { .. }).then_some(&bm_ids[si]))
        };
        let new_accs =
            || -> Vec<StreamingTopK> { (0..nq).map(|_| StreamingTopK::new(eff_k, m)).collect() };
        // One cutoff per query shared by the fold pieces; `None` when the scan is serial.
        let shared: Vec<AtomicI64> = (0..nq).map(|_| AtomicI64::new(i64::MIN)).collect();
        let sync = |accs: &mut [StreamingTopK], shared: Option<&[AtomicI64]>| {
            if let Some(shared) = shared {
                for (acc, s) in accs.iter_mut().zip(shared) {
                    acc.sync_cutoff(s);
                }
            }
        };
        let scan_range = |si: usize,
                          accs: &mut Vec<StreamingTopK>,
                          start: usize,
                          end: usize,
                          shared: Option<&[AtomicI64]>| {
            let seg = &segs[si];
            let rows = seg.index.rows.view();
            let is_bitmap = matches!(seg.mask, ScanMask::Bitmap { .. });
            let allowed_ids = seg_ids(si);
            let mut bufs = BatchBufs::new();
            let mut dead_scratch = [false; STREAM_BATCH_DOCS];
            let mut pos = start;
            while pos < end {
                sync(accs, shared);
                let count = (end - pos).min(STREAM_BATCH_DOCS);
                let dead = match seg.mask {
                    ScanMask::DeadMask {
                        tombstones,
                        base,
                        expired,
                        ..
                    } => Some(window_dead_mask(
                        tombstones,
                        base,
                        expired,
                        pos,
                        count,
                        &mut dead_scratch,
                    )),
                    ScanMask::All | ScanMask::Slots(_) | ScanMask::Bitmap { .. } => None,
                };
                let ids = allowed_ids.map(|ids| &ids[pos..end]);
                let docs = ids.map_or(Docs::From(pos), Docs::Ids);
                let queries = accs
                    .chunks_mut(MAX_BATCH_Q)
                    .zip(seg.maps.chunks(MAX_BATCH_Q));
                for (group, (accs, maps)) in groups.iter().zip(queries) {
                    let scores = group.score(&rows, docs, count, &mut bufs);
                    for ((acc, map), buf) in accs.iter_mut().zip(maps).zip(scores) {
                        let buf = &buf[..count];
                        let at = seg.pos_base + pos;
                        if let Some(dead) = dead {
                            map.push_range_masked(acc, at, pos, dead, buf);
                        } else if let Some(ids) = ids {
                            let pos_of = |j| {
                                if is_bitmap {
                                    seg.pos_base + ids[j]
                                } else {
                                    at + j
                                }
                            };
                            map.push_range(acc, pos_of, |j| ids[j], buf);
                        } else {
                            map.push_range(acc, |j| at + j, |j| pos + j, buf);
                        }
                    }
                }
                pos += count;
            }
        };
        let accs = if let Some(chunk_size) = scan_chunk_size_batch(threads, scan_len, nq) {
            let n_chunks: usize = segs.iter().map(|s| s.scan_len().div_ceil(chunk_size)).sum();
            (0..n_chunks)
                .into_par_iter()
                .fold(new_accs, |mut accs, ci| {
                    let (si, start, end) = chunk_at(segs, chunk_size, ci);
                    scan_range(si, &mut accs, start, end, Some(&shared));
                    accs
                })
                .reduce(new_accs, |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        x.merge(y);
                    }
                    a
                })
        } else {
            let mut accs = new_accs();
            for (si, seg) in segs.iter().enumerate() {
                scan_range(si, &mut accs, 0, seg.scan_len(), None);
            }
            accs
        };
        accs.into_iter().map(|a| a.finalize(m)).collect()
    }
}
