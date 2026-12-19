//! Stage-1 scan over candidate slots: masks, chunking, and segment scans.

use super::VerifiedIndex;
use super::certify::{StreamingPartition, StreamingTopK};
use super::finish::FINISH_PAR_MIN_DOCS;
use super::metric::ScoreMap;
use super::query::PreparedQuery;
use crate::simd::{
    BatchQuery, BatchQueryPack, MAX_BATCH_Q, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
    pack_doc_into_scratch_tile, prefetch_doc_in_tile,
};
use crate::threads::{Threads, fan_out};
use crate::util::bitset::ChunkedBitset;
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use roaring::RoaringBitmap;
use std::sync::atomic::AtomicI64;

/// Exact rows hinted (`madvise(WILLNEED)`) ahead of the second-pass reads.
pub(super) const PREFETCH_WINDOW: usize = 256;

pub(crate) const STREAM_BATCH_DOCS: usize = TILE_DOCS * 8;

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
}

impl<'a> ScanMask<'a> {
    #[inline]
    pub(crate) fn candidate_count(self, n_docs: usize) -> usize {
        match self {
            Self::All => n_docs,
            Self::DeadMask { visible_count, .. } => visible_count,
            Self::Slots(ids) => ids.len(),
        }
    }

    #[inline]
    pub(crate) fn scan_len(self, n_docs: usize) -> usize {
        match self {
            Self::All | Self::DeadMask { .. } => n_docs,
            Self::Slots(ids) => ids.len(),
        }
    }

    #[inline]
    pub(crate) fn allowed_ids(self) -> Option<&'a [usize]> {
        match self {
            Self::All | Self::DeadMask { .. } => None,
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

/// Pass 1 runs inline below this many candidates (batches) or this much [`scan_work`] (single
/// queries).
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

/// `__internals` solo gate (benches set it): `[lo, hi]` in distinct `TILE_DOCS`-doc tiles. A
/// single filtered query touching fewer than `lo` tiles scans inline, at least `hi` fans out,
/// and in between fans out only when no other Pass-1 scan (single or batch) is in flight.
/// `lo = 0` keeps the release rule, as do unfiltered single queries. The in-flight count is read
/// once at the start of Pass 1.
#[cfg(feature = "__internals")]
pub static SCAN_SOLO_TILES: [std::sync::atomic::AtomicUsize; 2] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

#[cfg(feature = "__internals")]
static SCANS_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A Pass-1 scan counted in [`SCANS_IN_FLIGHT`] while the solo gate is on; released on drop.
#[cfg(feature = "__internals")]
pub(super) struct InFlight(bool);

#[cfg(feature = "__internals")]
impl Drop for InFlight {
    fn drop(&mut self) {
        if self.0 {
            SCANS_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[cfg(not(feature = "__internals"))]
pub(super) struct InFlight;

#[cfg(feature = "__internals")]
fn enter_scan() -> InFlight {
    use std::sync::atomic::Ordering::Relaxed;
    if SCAN_SOLO_TILES[0].load(Relaxed) == 0 {
        return InFlight(false);
    }
    SCANS_IN_FLIGHT.fetch_add(1, Relaxed);
    InFlight(true)
}

#[cfg(not(feature = "__internals"))]
#[inline(always)]
fn enter_scan() -> InFlight {
    InFlight
}

/// Distinct `TILE_DOCS`-doc tiles `segs` touch, saturated at `limit`; an unsorted id list counts
/// each change of tile.
#[cfg(feature = "__internals")]
fn scan_tiles<M>(segs: &[Seg<'_, M>], limit: usize) -> usize {
    let mut tiles = 0usize;
    for seg in segs {
        match seg.mask.allowed_ids() {
            None => tiles += seg.index.n_docs.div_ceil(TILE_DOCS),
            Some(ids) => {
                let mut last = usize::MAX;
                for &id in ids {
                    let t = id / TILE_DOCS;
                    if t != last {
                        last = t;
                        tiles += 1;
                        if tiles >= limit {
                            return limit;
                        }
                    }
                }
            }
        }
        if tiles >= limit {
            return limit;
        }
    }
    tiles
}

/// Single-query Pass-1 chunk size: the release rule ([`scan_work`] against
/// `scan_par_min_docs`), or the solo gate when a bench turned it on.
fn single_chunk_size<M>(segs: &[Seg<'_, M>], threads: Threads, scan_len: usize) -> Option<usize> {
    #[cfg(feature = "__internals")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let lo = SCAN_SOLO_TILES[0].load(Relaxed);
        // The solo gate decides filtered scans only; an unfiltered single query keeps the
        // release rule.
        if lo > 0 && segs.iter().any(|s| s.mask.allowed_ids().is_some()) {
            let hi = SCAN_SOLO_TILES[1].load(Relaxed);
            let tiles = scan_tiles(segs, hi);
            // The caller's own scan is one of the in-flight count.
            if tiles < lo || (tiles < hi && SCANS_IN_FLIGHT.load(Relaxed) > 1) {
                return None;
            }
            return split_size(threads, scan_len);
        }
    }
    // A clustered run fans out at about 8x the candidates of a scattered set: the gate
    // compares single-doc gathers, not candidates.
    (scan_work(segs, scan_par_min_docs()) >= scan_par_min_docs())
        .then(|| scan_chunk_size(threads, scan_len))
        .flatten()
}

/// Single-doc gathers one candidate tile costs when the filtered kernel scores it in one pass
/// (two or more candidates in it): a clustered candidate costs about 1/8 of a scattered one.
const TILE_WORK: usize = 2;

/// Pass-1 work of `segs` in single-doc gathers, saturated at `limit`: a dense mask counts
/// every doc, an id list its [`slots_work`].
fn scan_work<M>(segs: &[Seg<'_, M>], limit: usize) -> usize {
    let mut work = 0usize;
    for seg in segs {
        work += match seg.mask.allowed_ids() {
            None => seg.index.n_docs,
            Some(ids) => slots_work(ids, limit.saturating_sub(work)),
        };
        if work >= limit {
            return limit;
        }
    }
    work
}

/// `min(candidates in the tile, TILE_WORK)` summed over runs of `ids` in one `TILE_DOCS`-doc
/// tile, saturated at `limit`: a contiguous run of `m` ids counts about `m / 8`, scattered ids
/// one each. When `first <= last` the span `[first, last]` bounds the sum without reading the
/// ids. That bound holds for ascending ids (every store filter); for an unsorted list it may
/// count low, which only keeps the scan inline. Otherwise the ids are read until `limit`.
fn slots_work(ids: &[usize], limit: usize) -> usize {
    let (Some(&first), Some(&last)) = (ids.first(), ids.last()) else {
        return 0;
    };
    if first <= last {
        let bound = ids
            .len()
            .min((last / TILE_DOCS - first / TILE_DOCS + 1) * TILE_WORK);
        if bound < limit {
            return bound;
        }
    }
    let (mut work, mut tile, mut in_tile) = (0usize, usize::MAX, 0usize);
    for &id in ids {
        let t = id / TILE_DOCS;
        if t != tile {
            (tile, in_tile) = (t, 0);
        }
        if in_tile < TILE_WORK {
            in_tile += 1;
            work += 1;
            if work >= limit {
                return limit;
            }
        }
    }
    work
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
    split_size(threads, m)
}

/// [`scan_chunk_size`] without the size gate.
#[inline]
fn split_size(threads: Threads, m: usize) -> Option<usize> {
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
                          shared: Option<&AtomicI64>| {
            let map = &seg.maps[0];
            let allowed_ids = seg.mask.allowed_ids();
            let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
            let mut dead_scratch = [false; STREAM_BATCH_DOCS];
            let mut pos = start;
            while pos < end {
                if let Some(shared) = shared {
                    acc.sync_cutoff(shared);
                }
                let count = (end - pos).min(STREAM_BATCH_DOCS);
                let buf = &mut batch[..count];
                seg.index
                    .score_candidates_into(tier, prepared, allowed_ids, pos, count, buf);
                let at = seg.pos_base + pos;
                match seg.mask {
                    ScanMask::All => map.push_range(acc, at, |j| pos + j, buf),
                    ScanMask::DeadMask {
                        tombstones,
                        base,
                        expired,
                        ..
                    } => {
                        let dead = window_dead_mask(
                            tombstones,
                            base,
                            expired,
                            pos,
                            count,
                            &mut dead_scratch,
                        );
                        map.push_range_masked(acc, at, pos, dead, buf);
                    }
                    ScanMask::Slots(ids) => map.push_range(acc, at, |j| ids[pos + j], buf),
                }
                pos += count;
            }
        };
        let _in_flight = enter_scan();
        let chunks = single_chunk_size(segs, threads, scan_len);
        let acc = if let Some(chunk_size) = chunks {
            let n_chunks: usize = segs.iter().map(|s| s.scan_len().div_ceil(chunk_size)).sum();
            let shared = AtomicI64::new(i64::MIN);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || StreamingTopK::new(eff_k, m),
                    |mut acc, ci| {
                        let (si, start, end) = chunk_at(segs, chunk_size, ci);
                        scan_range(&segs[si], &mut acc, start, end, Some(&shared));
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
            for seg in segs {
                scan_range(seg, &mut acc, 0, seg.scan_len(), None);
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
        let _in_flight = enter_scan();
        let nq = prepared.len();
        let scan_len: usize = segs.iter().map(Seg::scan_len).sum();
        let n_blocks = segs[0].index.n_blocks;
        let views: Vec<BatchQuery<'_>> = prepared
            .iter()
            .map(|p| BatchQuery {
                q_i8: &p.q_i8,
                q_quads: &p.q_quads,
                q_scales: &p.q_scales,
                qhat_sums: &p.qhat_sums,
                bias_128: &p.bias_128,
                q_l2: p.q_l2,
                q_res_l2: p.q_res_l2,
            })
            .collect();
        let groups: Vec<BatchQueryPack<'_>> = views
            .chunks(MAX_BATCH_Q)
            .map(|chunk| BatchQueryPack::new(tier, n_blocks, chunk))
            .collect();
        // Dense sorted filters: score each `STREAM_BATCH_DOCS` window holding candidates with the
        // batch tile kernel and keep the candidate lanes. Above `DENSE_BATCH_MIN_FRAC` that beats
        // per-tile packing (1M x 768d, 5T Q = 100: F = 0.35 328 -> 393 QPS, F = 0.5 325 -> 390;
        // F = 0.25 loses, 404 -> 395).
        let dense: Vec<Option<&[usize]>> = segs
            .iter()
            .map(|s| {
                s.mask.allowed_ids().filter(|ids| {
                    ids.len() * DENSE_BATCH_MIN_FRAC.1 >= s.index.n_docs * DENSE_BATCH_MIN_FRAC.0
                        && ids.windows(2).all(|w| w[0] < w[1])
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
            let allowed_ids = mask.allowed_ids();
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
                            acc.push(base + pp, v, e);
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
                                acc.push(base + pp, v, e);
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
                        for ((pq, acc), map) in prepared.iter().zip(accs.iter_mut()).zip(maps) {
                            ix.score_candidates_into(tier, pq, Some(ids), p, n_sparse, buf);
                            for (j, &ve) in buf.iter().enumerate() {
                                let (v, e) = staged(map, ids[p + j], ve);
                                acc.push(base + p + j, v, e);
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
                                    acc.push(base + p + j, v, e);
                                }
                            },
                        );
                        p += n_pack;
                    }
                }
                return;
            }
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
                    ScanMask::All | ScanMask::Slots(_) => None,
                };
                let span = (pos / TILE_DOCS, count.div_ceil(TILE_DOCS), count);
                score_tiles_all_queries(&groups, &mut bufs, span, tiles, |qi, buf| {
                    let (acc, map) = (&mut accs[qi], &maps[qi]);
                    if let Some(dead) = dead_slice {
                        map.push_range_masked(acc, base + pos, pos, dead, buf);
                    } else {
                        // Unfiltered: position == doc.
                        map.push_range(acc, base + pos, |j| pos + j, buf);
                    }
                });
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
    use super::{TILE_DOCS, slots_work};

    /// A contiguous run counts `TILE_WORK` per tile, scattered ids one each up to `limit`, and
    /// an unsorted list is read rather than bounded by its ends.
    #[test]
    fn slots_work_counts_tiles() {
        assert_eq!(slots_work(&[], 8192), 0);
        assert_eq!(slots_work(&[5], 8192), 1);
        let run: Vec<usize> = (100..100 + 16_384).collect();
        assert_eq!(slots_work(&run, 8192), 1025 * 2);
        let block: Vec<usize> = (0..65_536).collect();
        assert_eq!(slots_work(&block, 8192), 8192);
        let scattered: Vec<usize> = (0..9_000).map(|i| i * TILE_DOCS).collect();
        assert_eq!(slots_work(&scattered, 8192), 8192);
        assert_eq!(slots_work(&scattered[..100], 8192), 100);
        let mut unsorted = scattered.clone();
        unsorted.reverse();
        assert_eq!(slots_work(&unsorted, 8192), 8192);
        // Runs in one tile count at most two.
        assert_eq!(slots_work(&[48, 47, 33, 32], 8192), 3);
        assert_eq!(slots_work(&[35, 34, 33], 8192), 2);
    }
}
