//! Stage-1 scan over candidate slots: masks, chunking, and segment scans.

use super::VerifiedIndex;
use super::certify::{StreamingPartition, StreamingTopK};
use super::finish::FINISH_PAR_MIN_DOCS;
use super::metric::ScoreMap;
use super::query::PreparedQuery;
use crate::simd::{
    BatchQuery, BatchQueryPack, EpilogueWidth, MAX_BATCH_Q, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
    TOPS_FROM_VALUES, TileCentres, WINDOW_TILES, pack_doc_into_scratch_tile, prefetch_doc_in_tile,
    tile_top,
};
use crate::threads::{Threads, fan_out};
use crate::util::bitset::ChunkedBitset;
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use roaring::RoaringBitmap;
use std::sync::atomic::AtomicI64;

/// Exact rows hinted (`madvise(WILLNEED)`) ahead of the second-pass reads.
pub(super) const PREFETCH_WINDOW: usize = 256;

pub(crate) const STREAM_BATCH_DOCS: usize = TILE_DOCS * WINDOW_TILES;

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
/// across `n` threads so each thread packs its slice once and scores all queries together.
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

/// Filtered batches switch to masked tile scoring at `m / n_docs >= .0 / .1` (see
/// `scan_segments_batch`).
const DENSE_BATCH_MIN_FRAC: (usize, usize) = (3, 10);

/// A [`Segment`] as the scan sees it: one built map per query and where its scan positions
/// start in the shared position space.
pub(crate) struct Seg<'s, M> {
    pub(super) index: &'s VerifiedIndex,
    pub(super) mask: ScanMask<'s>,
    pub(super) maps: &'s [M],
    pub(super) pos_base: usize,
    pub(super) doc_base: usize,
}

/// Tiles are dropped only when the largest error bound is below this, so that a centre plus the
/// bound cannot overflow and block keys stay in `i128`.
const E_MAX_LIMIT: i64 = 1 << 40;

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
        let vals = &mut vals[..count.next_multiple_of(TILE_DOCS)];
        let mut tops = [i64::MIN; WINDOW_TILES];
        let tops = &mut tops[..vals.len() / TILE_DOCS];
        self.index
            .score_values_into(tier, prepared, pos, vals, tops);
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
        let top = |t: usize| {
            if TOPS_FROM_VALUES {
                tops[t]
            } else {
                tile_top(&vals.as_chunks().0[t])
            }
        };
        self.maps[0].push_tiles(acc, at, pos, dead, &vals[..count], top, e_max, errs);
    }

    /// Score docs `pos..pos + buf.len()` of an unfiltered or dead-masked scan and push them one by
    /// one. A function of its own, so that its lines are not counted as missed in the scan of a map
    /// with `TILE_REJECT`.
    #[inline(always)]
    fn push_docs(
        &self,
        acc: &mut StreamingTopK,
        tier: SimdTier,
        prepared: &PreparedQuery,
        pos: usize,
        buf: &mut [(i64, u64)],
        dead: &mut [bool; STREAM_BATCH_DOCS],
    ) {
        let count = buf.len();
        self.index
            .score_candidates_into(tier, prepared, None, pos, count, buf);
        let at = self.pos_base + pos;
        if let ScanMask::DeadMask {
            tombstones,
            base,
            expired,
            ..
        } = self.mask
        {
            let dead = window_dead_mask(tombstones, base, expired, pos, count, dead);
            self.maps[0].push_range_masked(acc, at, pos, dead, buf);
        } else {
            self.maps[0].push_range(acc, |j| at + j, |j| pos + j, buf);
        }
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

/// Tile-layout arrays the batch kernel reads: an index's own, or a one-tile scratch pack.
#[derive(Clone, Copy)]
struct TileArrays<'a> {
    codes: &'a [i8],
    zps: &'a [i16],
    steps: &'a [u16],
    r_l2: &'a [u32],
    d_hat_l2: &'a [u32],
}

impl<'a> TileArrays<'a> {
    fn of(ix: &'a VerifiedIndex) -> Self {
        Self {
            codes: &ix.tile_codes,
            zps: &ix.tile_zps,
            steps: &ix.tile_steps,
            r_l2: &ix.r_l2,
            d_hat_l2: &ix.d_hat_l2,
        }
    }
}

/// Scores the first `valid` docs of tiles `tile0..tile0 + n_tiles` for every query, one kernel
/// call per `MAX_BATCH_Q` group, then calls `push(i, scores)` for each query `i` of the group.
#[inline(always)]
fn score_tiles_all_queries(
    groups: &[BatchQueryPack<'_>],
    bufs: &mut [[(i64, u64); STREAM_BATCH_DOCS]; MAX_BATCH_Q],
    (tile0, n_tiles, valid): (usize, usize, usize),
    tiles: TileArrays<'_>,
    mut push: impl FnMut(usize, &[(i64, u64)]),
) {
    for (gi, group) in groups.iter().enumerate() {
        let g = group.len();
        let [b0, b1, b2, b3, b4, b5, b6, b7] = &mut *bufs;
        let mut outs: [&mut [(i64, u64)]; MAX_BATCH_Q] = [
            &mut b0[..valid],
            &mut b1[..valid],
            &mut b2[..valid],
            &mut b3[..valid],
            &mut b4[..valid],
            &mut b5[..valid],
            &mut b6[..valid],
            &mut b7[..valid],
        ];
        group.score_tiles_tracked(
            tile0,
            n_tiles,
            valid,
            tiles.codes,
            tiles.zps,
            tiles.steps,
            tiles.r_l2,
            tiles.d_hat_l2,
            &mut outs[..g],
        );
        for (j, buf) in bufs[..g].iter().enumerate() {
            push(gi * MAX_BATCH_Q + j, &buf[..valid]);
        }
    }
}

/// `map.stage` of a tracked score, skipped for identity maps.
#[inline(always)]
fn staged<M: ScoreMap>(map: &M, doc: usize, (v, e): (i64, u64)) -> (i64, u64) {
    if M::IDENTITY {
        (v, e)
    } else {
        map.stage(doc, v, e)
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
            let (max_r, max_dh) = seg.index.max_rd();
            let width = EpilogueWidth::for_query(prepared.q_l2, prepared.q_res_l2, max_dh);
            let e_max = u128::from(prepared.q_res_l2) * u128::from(max_dh)
                + u128::from(prepared.q_l2) * u128::from(max_r);
            let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
            let mut vals = [0i64; STREAM_BATCH_DOCS];
            let mut dead_scratch = [false; STREAM_BATCH_DOCS];
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + 4];
            let e_max_i64 = i64::try_from(e_max).unwrap_or(i64::MAX);
            let tile_reject = M::TILE_REJECT && e_max_i64 < E_MAX_LIMIT;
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
                        let lookahead = (end - pos).min(STREAM_BATCH_DOCS + 4);
                        let ids = &mut id_buf[..lookahead];
                        for (dst, &s) in ids.iter_mut().zip(&bm_u32[pos..pos + lookahead]) {
                            *dst = s as usize;
                        }
                        let v_skip = lazy_v_skip::<M>(acc, e_max);
                        seg.index
                            .score_filtered_into(tier, prepared, width, v_skip, ids, 0, count, buf);
                        map.push_range(acc, |j| seg.pos_base + ids[j], |j| ids[j], buf);
                    }
                    ScanMask::All | ScanMask::DeadMask { .. } => {
                        seg.push_docs(acc, tier, prepared, pos, buf, &mut dead_scratch);
                    }
                    ScanMask::Slots(ids) => {
                        let v_skip = lazy_v_skip::<M>(acc, e_max);
                        seg.index.score_filtered_into(
                            tier,
                            prepared,
                            width,
                            v_skip,
                            &ids[..end],
                            pos,
                            count,
                            buf,
                        );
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
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + 4];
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
                    let width = EpilogueWidth::for_query(prepared.q_l2, prepared.q_res_l2, max_dh);
                    let e_max = u128::from(prepared.q_res_l2) * u128::from(max_dh)
                        + u128::from(prepared.q_l2) * u128::from(max_r);
                    let lo = base as u32;
                    let hi = (base + seg.index.n_docs) as u32;
                    let mut it = bitmap.range(lo..hi);
                    let mut buffered = 0usize;
                    loop {
                        while buffered < STREAM_BATCH_DOCS + 4 {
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
                            .score_filtered_into(tier, prepared, width, v_skip, ids, 0, n, buf);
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

    /// Stage 1 for many queries over `segs` (`maps[i]` of each segment for query `i`): the
    /// same chunking as [`Self::scan_segments`], but each
    /// `STREAM_BATCH_DOCS` slice of candidates is scored for every query while its codes are
    /// cache-resident. Unfiltered slices use the batch tile kernel (kernel groups of
    /// `MAX_BATCH_Q`); filtered slices (`allowed_ids`) run the single-query filtered kernel per
    /// query on the shared slice, so later queries gather the same codes from cache.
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
        let n_blocks = segs[0].index.n_blocks;
        let views: Vec<BatchQuery<'_>> = prepared
            .iter()
            .map(|p| BatchQuery {
                q_i8: p.q_i8(),
                q_quads: p.q_quads.as_slice(),
                q_scales: p.q_scales.as_slice(),
                qhat_sums: p.qhat_sums.as_slice(),
                bias_128: p.bias_128.as_slice(),
                q_l2: p.q_l2,
                q_res_l2: p.q_res_l2,
            })
            .collect();
        // Bounds every row a kernel call scores: the segments' own tiles and scratch packs of them.
        let max_d_hat = segs.iter().map(|s| s.index.max_rd().1).max().unwrap_or(0);
        let groups: Vec<BatchQueryPack<'_>> = views
            .chunks(MAX_BATCH_Q)
            .map(|chunk| {
                let width = EpilogueWidth::for_norms(chunk, max_d_hat);
                BatchQueryPack::new(tier, width, n_blocks, chunk)
            })
            .collect();
        let e_max = |p: &PreparedQuery, (max_r, max_dh): (u32, u32)| {
            let e = u128::from(p.q_res_l2) * u128::from(max_dh)
                + u128::from(p.q_l2) * u128::from(max_r);
            i64::try_from(e).unwrap_or(i64::MAX)
        };
        // The kernel groups whose tiles can be dropped in every segment.
        let tile_reject: Vec<bool> = prepared
            .chunks(MAX_BATCH_Q)
            .map(|group| {
                let fits = |s: &Seg<'_, M>| {
                    let max_rd = s.index.max_rd();
                    group.iter().all(|p| e_max(p, max_rd) < E_MAX_LIMIT)
                };
                M::TILE_REJECT && segs.iter().all(fits)
            })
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
        // Dense sorted filters: score each `STREAM_BATCH_DOCS` window holding candidates with the
        // batch tile kernel and keep the candidate lanes. Above `DENSE_BATCH_MIN_FRAC` that beats
        // per-tile packing (1M x 768d, 5T Q = 100: F = 0.35 328 -> 393 QPS, F = 0.5 325 -> 390;
        // F = 0.25 loses, 404 -> 395).
        let dense: Vec<Option<&[usize]>> = segs
            .iter()
            .enumerate()
            .map(|(si, s)| {
                seg_ids(si).filter(|ids| {
                    ids.len() * DENSE_BATCH_MIN_FRAC.1 >= s.index.n_docs * DENSE_BATCH_MIN_FRAC.0
                        && (matches!(s.mask, ScanMask::Bitmap { .. })
                            || ids.windows(2).all(|w| w[0] < w[1]))
                })
            })
            .collect();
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
        let tile_run_len = |ids: &[usize], idx: usize, end: usize| -> usize {
            let tile = ids[idx] / TILE_DOCS;
            let mut r = 1usize;
            while idx + r < end && (ids[idx + r] / TILE_DOCS) == tile {
                r += 1;
            }
            r
        };
        let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
        let tile_meta_stride = n_blocks * TILE_DOCS;
        let scan_range = |si: usize,
                          accs: &mut Vec<StreamingTopK>,
                          start: usize,
                          end: usize,
                          shared: Option<&[AtomicI64]>| {
            let seg = &segs[si];
            let ix = seg.index;
            let tiles = TileArrays::of(ix);
            let maps = seg.maps;
            let base = seg.pos_base;
            let mask = seg.mask;
            let is_bitmap = matches!(mask, ScanMask::Bitmap { .. });
            let pos_of = |pp: usize, id: usize| base + if is_bitmap { id } else { pp };
            let allowed_ids = seg_ids(si);
            let mut bufs = Box::new([[(0i64, 0u64); STREAM_BATCH_DOCS]; MAX_BATCH_Q]);
            if let Some(ids) = dense[si] {
                let mut p = start;
                while p < end {
                    sync(accs, shared);
                    let doc0 = ids[p] / TILE_DOCS * TILE_DOCS;
                    let count = (ix.n_docs - doc0).min(STREAM_BATCH_DOCS);
                    let doc_end = doc0 + count;
                    let mut q = p;
                    while q < end && ids[q] < doc_end {
                        q += 1;
                    }
                    let span = (doc0 / TILE_DOCS, count.div_ceil(TILE_DOCS), count);
                    score_tiles_all_queries(&groups, &mut bufs, span, tiles, |qi, buf| {
                        let (acc, map) = (&mut accs[qi], &maps[qi]);
                        for (pp, &id) in (p..q).zip(&ids[p..q]) {
                            let (v, e) = staged(map, id, buf[id - doc0]);
                            acc.push(pos_of(pp, id), v, e);
                        }
                    });
                    p = q;
                }
                return;
            }
            if let Some(ids) = allowed_ids {
                const SPARSE_PACK_MIN_Q: usize = 3;
                struct ScratchTile {
                    codes: Vec<i8>,
                    zps: Vec<i16>,
                    steps: Vec<u16>,
                    r_l2: [u32; TILE_DOCS],
                    d_hat_l2: [u32; TILE_DOCS],
                }
                let mut scratch: Option<ScratchTile> = None;
                let mut p = start;
                let mut next_sync = start;
                while p < end {
                    if p >= next_sync {
                        sync(accs, shared);
                        next_sync = p + STREAM_BATCH_DOCS;
                    }
                    let run = tile_run_len(ids, p, end);
                    if run >= 4 {
                        let tile0 = ids[p] / TILE_DOCS;
                        let mut q = p + run;
                        let mut n_tiles = 1usize;
                        while q < end && n_tiles < STREAM_BATCH_DOCS / TILE_DOCS {
                            let next_tile = ids[q] / TILE_DOCS;
                            if next_tile != tile0 + n_tiles {
                                break;
                            }
                            let next_run = tile_run_len(ids, q, end);
                            if next_run < 4 {
                                break;
                            }
                            q += next_run;
                            n_tiles += 1;
                        }
                        let doc0 = tile0 * TILE_DOCS;
                        let valid = (ix.n_docs - doc0).min(n_tiles * TILE_DOCS);
                        let span = (tile0, n_tiles, valid);
                        score_tiles_all_queries(&groups, &mut bufs, span, tiles, |qi, buf| {
                            let (acc, map) = (&mut accs[qi], &maps[qi]);
                            for (pp, &id) in (p..q).zip(&ids[p..q]) {
                                let (v, e) = staged(map, id, buf[id - doc0]);
                                acc.push(pos_of(pp, id), v, e);
                            }
                        });
                        p = q;
                    } else if nq < SPARSE_PACK_MIN_Q {
                        let max_sparse = (end - p).min(STREAM_BATCH_DOCS);
                        let mut n_sparse = 0usize;
                        while n_sparse < max_sparse {
                            let r = tile_run_len(ids, p + n_sparse, end);
                            if r >= 4 {
                                break;
                            }
                            n_sparse += r;
                        }
                        n_sparse = n_sparse.min(max_sparse);
                        let buf = &mut bufs[0][..n_sparse];
                        let (max_r, max_dh) = ix.max_rd();
                        for ((pq, acc), map) in prepared.iter().zip(accs.iter_mut()).zip(maps) {
                            let width = EpilogueWidth::for_query(pq.q_l2, pq.q_res_l2, max_dh);
                            let e_max = u128::from(pq.q_res_l2) * u128::from(max_dh)
                                + u128::from(pq.q_l2) * u128::from(max_r);
                            let v_skip = lazy_v_skip::<M>(acc, e_max);
                            ix.score_filtered_into(
                                tier,
                                pq,
                                width,
                                v_skip,
                                &ids[..end],
                                p,
                                n_sparse,
                                buf,
                            );
                            for (j, &ve) in buf.iter().enumerate() {
                                let id = ids[p + j];
                                let (v, e) = staged(map, id, ve);
                                acc.push(pos_of(p + j, id), v, e);
                            }
                        }
                        p += n_sparse;
                    } else {
                        let sc = scratch.get_or_insert_with(|| ScratchTile {
                            codes: vec![0i8; tile_code_stride],
                            zps: vec![0i16; tile_meta_stride],
                            steps: vec![1u16; tile_meta_stride],
                            r_l2: [0u32; TILE_DOCS],
                            d_hat_l2: [0u32; TILE_DOCS],
                        });
                        const PF: usize = 2;
                        let mut n_pack = 0usize;
                        while p + n_pack < end && n_pack < TILE_DOCS {
                            if n_pack > 0 && tile_run_len(ids, p + n_pack, end) >= 4 {
                                break;
                            }
                            let id = ids[p + n_pack];
                            if p + n_pack + PF < end {
                                prefetch_doc_in_tile(
                                    ix.n_blocks,
                                    tile_code_stride,
                                    tile_meta_stride,
                                    &ix.tile_codes,
                                    &ix.tile_zps,
                                    &ix.tile_steps,
                                    id / TILE_DOCS,
                                    ids[p + n_pack + PF],
                                );
                            }
                            pack_doc_into_scratch_tile(
                                ix.n_blocks,
                                tile_code_stride,
                                tile_meta_stride,
                                &ix.tile_codes,
                                &ix.tile_zps,
                                &ix.tile_steps,
                                id,
                                n_pack,
                                &mut sc.codes,
                                &mut sc.zps,
                                &mut sc.steps,
                            );
                            sc.r_l2[n_pack] = ix.r_l2[id];
                            sc.d_hat_l2[n_pack] = ix.d_hat_l2[id];
                            n_pack += 1;
                        }
                        let packed = TileArrays {
                            codes: &sc.codes,
                            zps: &sc.zps,
                            steps: &sc.steps,
                            r_l2: &sc.r_l2,
                            d_hat_l2: &sc.d_hat_l2,
                        };
                        score_tiles_all_queries(
                            &groups,
                            &mut bufs,
                            (0, 1, n_pack),
                            packed,
                            |qi, buf| {
                                let (acc, map) = (&mut accs[qi], &maps[qi]);
                                for ((j, &id), &ve) in
                                    ids[p..p + n_pack].iter().enumerate().zip(buf)
                                {
                                    let (v, e) = staged(map, id, ve);
                                    acc.push(pos_of(p + j, id), v, e);
                                }
                            },
                        );
                        p += n_pack;
                    }
                }
                return;
            }
            let mut centres = Box::new([TileCentres::ZERO; MAX_BATCH_Q]);
            let max_rd = ix.max_rd();
            let mut dead_scratch = [false; STREAM_BATCH_DOCS];
            let mut pos = start;
            while pos < end {
                sync(accs, shared);
                let count = (end - pos).min(STREAM_BATCH_DOCS);
                let dead_slice = match mask {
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
                let span = (pos / TILE_DOCS, count.div_ceil(TILE_DOCS), count);
                for (gi, group) in groups.iter().enumerate() {
                    let q0 = gi * MAX_BATCH_Q;
                    let centres = &mut centres[..group.len()];
                    if tile_reject[gi]
                        && group.score_tile_centres(
                            span.0,
                            span.1,
                            span.2,
                            tiles.codes,
                            tiles.zps,
                            tiles.steps,
                            centres,
                        )
                    {
                        for (qi, c) in (q0..).zip(&*centres) {
                            let p = &prepared[qi];
                            maps[qi].push_tiles(
                                &mut accs[qi],
                                base + pos,
                                pos,
                                dead_slice,
                                &c.vals.as_flattened()[..count],
                                |t| c.tops[t],
                                e_max(p, max_rd),
                                |d, out| ix.stage1_errs(p, d, out),
                            );
                        }
                        continue;
                    }
                    let group = std::slice::from_ref(group);
                    score_tiles_all_queries(group, &mut bufs, span, tiles, |j, buf| {
                        let (acc, map) = (&mut accs[q0 + j], &maps[q0 + j]);
                        if let Some(dead) = dead_slice {
                            map.push_range_masked(acc, base + pos, pos, dead, buf);
                        } else {
                            // Unfiltered: position == doc.
                            map.push_range(acc, |j| base + pos + j, |j| pos + j, buf);
                        }
                    });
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

#[cfg(test)]
mod tests {
    use super::super::metric::Identity;
    use super::super::query::ERR_DOCS;
    use super::*;
    use crate::threads::INLINE;
    use crate::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

    /// Whether the batch kernel of this machine finds each tile's largest centre.
    fn batch_kernel_has_tops() -> bool {
        #[cfg(target_arch = "aarch64")]
        return SimdTier::detect().kind() == crate::simd::TierKind::NeonI8mm;
        #[cfg(target_arch = "x86_64")]
        return SimdTier::detect().kind() == crate::simd::TierKind::Avx512Vnni;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        false
    }

    /// Unfiltered searches drop most tiles of a store whose nearest docs come first: dropped
    /// tiles need no error bounds. Results do not show this.
    #[test]
    fn unfiltered_searches_drop_tiles() {
        const N: usize = 4096;
        const DIM: usize = 64;
        let mut x = 3u64;
        let mut noise = || {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let recs: Vec<_> = (0..N)
            .map(|i| {
                let near = if i < STREAM_BATCH_DOCS { 1.0 } else { -1.0 };
                UpsertRecord::new((0..DIM).map(|_| near + noise()).collect::<Vec<f32>>())
            })
            .collect();
        let qs: Vec<Vec<f32>> = (0..MAX_BATCH_Q)
            .map(|_| (0..DIM).map(|_| 1.0 + noise()).collect())
            .collect();
        let opts = SearchOptions::default().with_k(5).with_threads(INLINE);
        for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
            let s = VerifiedStore::in_memory(Some(DIM), metric).unwrap();
            s.upsert(recs.clone()).unwrap();
            ERR_DOCS.set(0);
            s.search(&qs[0], &opts).unwrap();
            let n = ERR_DOCS.replace(0);
            assert!(0 < n && n < N / 4, "{metric:?}: bounds of {n} docs");
            s.search_batch(&qs.concat(), DIM, &opts).unwrap();
            let n = ERR_DOCS.replace(0);
            if batch_kernel_has_tops() {
                let all = N * qs.len();
                assert!(0 < n && n < all / 4, "{metric:?} batch: bounds of {n} docs");
            } else {
                assert_eq!(n, 0, "{metric:?} batch");
            }
        }
    }

    /// The bench switch keeps a single query with an id list on one thread, and no other.
    #[test]
    fn the_inline_switch_applies_to_id_lists_only() {
        use std::sync::atomic::Ordering::Relaxed;
        let index = VerifiedIndex::from_i16_in_memory(4, vec![1; 4]).unwrap();
        let ids = RoaringBitmap::from_iter([0]);
        let bitmap = ScanMask::Bitmap {
            bitmap: &ids,
            base: 0,
            count: 1,
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build();
        let fans_out = |mask| {
            let seg = Seg {
                index: &index,
                mask,
                maps: &[Identity],
                pos_base: 0,
                doc_base: 0,
            };
            single_chunk_size(&[seg], None, SCAN_PAR_MIN_DOCS).is_some()
        };
        pool.unwrap().install(|| {
            let got = || [ScanMask::All, ScanMask::Slots(&[0]), bitmap].map(fans_out);
            assert_eq!(got(), [true; 3]);
            SCAN_FILTERED_INLINE.store(true, Relaxed);
            assert_eq!(got(), [true, false, false]);
            SCAN_FILTERED_INLINE.store(false, Relaxed);
        });
    }
}
