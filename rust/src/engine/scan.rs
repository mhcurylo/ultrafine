//! Stage-1 scan over candidate slots: masks, chunking, and segment scans.

use super::VerifiedIndex;
use super::certify::{StreamingPartition, StreamingTopK};
use super::metric::ScoreMap;
use super::query::PreparedQuery;
use crate::simd::rows::{
    BatchBufs, Docs, GATHER_AHEAD, MAX_BATCH_Q, MAX_DOCS, RowBatch, tile_tops,
};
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
    /// Sorted subset of local slots `0..n_docs` stored at offset `base` in `slots`.
    Slice { slots: &'a [u32], base: usize },
    /// Sorted subset of local slots `0..n_docs` stored at offset `base` in `bitmap`.
    Bitmap {
        bitmap: &'a RoaringBitmap,
        base: usize,
        count: usize,
    },
}

impl ScanMask<'_> {
    #[inline]
    pub(crate) fn candidate_count(self, n_docs: usize) -> usize {
        match self {
            Self::All => n_docs,
            Self::DeadMask { visible_count, .. } => visible_count,
            Self::Slice { slots, .. } => slots.len(),
            Self::Bitmap { count, .. } => count,
        }
    }

    #[inline]
    pub(crate) fn scan_len(self, n_docs: usize) -> usize {
        match self {
            Self::All | Self::DeadMask { .. } => n_docs,
            Self::Slice { slots, .. } => slots.len(),
            Self::Bitmap { count, .. } => count,
        }
    }
}

/// Per-tile `u16` dead bitmasks of docs `pos..pos + count` (slots `base + pos..`): bit `l` of
/// element `t` is set when doc `t * TILE_DOCS + l` is deleted, expired, or past `count`.
/// Returns `(masks, all_dead)` where `all_dead` is true when every doc in the window is dead.
#[inline]
fn window_dead_mask(
    tombstones: &ChunkedBitset,
    base: usize,
    expired: Option<&RoaringBitmap>,
    pos: usize,
    count: usize,
) -> ([u16; STREAM_BATCH_DOCS / TILE_DOCS], bool) {
    let lo = base + pos;
    let mut bits = tombstones.copy_bits_128(lo, count);
    if let Some(exp) = expired {
        for slot in exp.range(lo as u32..(lo + count) as u32) {
            bits |= 1u128 << (slot as usize - lo);
        }
    }
    if count < STREAM_BATCH_DOCS {
        bits |= !0u128 << count;
    }
    let all_dead = bits == !0u128;
    let mut out = [0u16; STREAM_BATCH_DOCS / TILE_DOCS];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = (bits >> (i * TILE_DOCS)) as u16;
    }
    (out, all_dead)
}

/// Pass 1 runs inline below this many candidates.
pub(crate) const SCAN_PAR_MIN_DOCS: usize = 8192;

/// Minimum candidate count for `m`-split parallelism in batched scans.
pub(super) const BATCH_SPLIT_MIN_DOCS: usize = 512;

/// Minimum `candidates * queries` for splitting a batched scan of fewer than
/// [`SCAN_PAR_MIN_DOCS`] candidates.
pub(super) const BATCH_SPLIT_MIN_WORK: usize = 4096;

/// A split limit: release builds read the constant, `__internals` builds a static of the same
/// default, which benches sweep.
macro_rules! split_limit {
    ($get:ident, $over:ident, $default:expr) => {
        #[cfg(feature = "__internals")]
        #[allow(missing_docs)]
        pub static $over: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new($default);

        #[inline(always)]
        pub(super) fn $get() -> usize {
            #[cfg(feature = "__internals")]
            return $over.load(std::sync::atomic::Ordering::Relaxed);
            #[cfg(not(feature = "__internals"))]
            $default
        }
    };
}
split_limit!(
    scan_par_min_docs,
    SCAN_PAR_MIN_DOCS_OVERRIDE,
    SCAN_PAR_MIN_DOCS
);
split_limit!(
    batch_split_min_docs,
    BATCH_SPLIT_MIN_DOCS_OVERRIDE,
    BATCH_SPLIT_MIN_DOCS
);
split_limit!(
    batch_split_min_work,
    BATCH_SPLIT_MIN_WORK_OVERRIDE,
    BATCH_SPLIT_MIN_WORK
);
// 1: a batch over a clustered filter fans out over its queries; 0: it follows the general rule.
split_limit!(clustered_rule, CLUSTERED_RULE_OVERRIDE, 1);

/// `__internals` switch (benches set it): a single query with an id-list mask never fans out.
/// Batches and unfiltered single queries keep the release rule.
#[cfg(feature = "__internals")]
pub static SCAN_FILTERED_INLINE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Single-query Pass-1 chunk size: [`scan_chunk_size`], or inline when a bench set
/// `SCAN_FILTERED_INLINE` and `segs` carry an id set.
#[inline]
fn single_chunk_size<M>(segs: &[Seg<'_, M>], threads: Threads, scan_len: usize) -> Option<usize> {
    #[cfg(feature = "__internals")]
    if SCAN_FILTERED_INLINE.load(std::sync::atomic::Ordering::Relaxed)
        && segs
            .iter()
            .any(|s| matches!(s.mask, ScanMask::Bitmap { .. } | ScanMask::Slice { .. }))
    {
        return None;
    }
    #[cfg(not(feature = "__internals"))]
    let _ = segs;
    scan_chunk_size(threads, scan_len)
}

/// Pass-1 chunk size over `m` candidates, or `None` to scan inline. With the whole pool the
/// chunks are fine-grained (~4 per thread) for work stealing across asymmetric cores; with a
/// cap `k` below the pool size there are at most `k` contiguous chunks, however many segments they
/// cross ([`chunk_pieces`]), so at most `k` threads work. Results do not depend on the chunking
/// (ties break by slot).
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
/// and splits medium batches (`m >= BATCH_SPLIT_MIN_DOCS`, `m * nq >= BATCH_SPLIT_MIN_WORK`) evenly
/// across `n` threads so each thread reads its slice once and scores all queries together.
fn scan_chunk_size_batch(threads: Threads, m: usize, nq: usize) -> Option<usize> {
    if m >= scan_par_min_docs() {
        return scan_chunk_size(threads, m);
    }
    if m >= batch_split_min_docs() && m * nq >= batch_split_min_work() {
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
        vals: &mut [i64; STREAM_BATCH_DOCS],
    ) {
        let dead_buf;
        let dead = match self.mask {
            ScanMask::DeadMask {
                tombstones,
                base,
                expired,
                ..
            } => {
                let (masks, all_dead) = window_dead_mask(tombstones, base, expired, pos, count);
                if all_dead {
                    return;
                }
                dead_buf = masks;
                Some(&dead_buf[..count.div_ceil(TILE_DOCS)])
            }
            _ => None,
        };
        let vals = &mut vals[..count];
        self.index
            .rows
            .view()
            .values(tier, &prepared.codes, self.index.max_rd().1, pos, vals);
        let tops = tile_tops(tier, vals);
        let at = self.pos_base + pos;
        let errs = |d: usize, out: &mut [u64]| self.index.stage1_errs(prepared, d, out);
        self.maps[0].push_tiles(acc, at, pos, dead, vals, |t| tops[t], e_max, errs);
    }

    /// Score the first `count` of the docs `ids` and push them through [`ScoreMap::push_ids`];
    /// later ids are hints.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_ids(
        &self,
        acc: &mut StreamingTopK,
        tier: SimdTier,
        prepared: &PreparedQuery,
        ids: &[usize],
        count: usize,
        e_max: i64,
        vals: &mut [i64; STREAM_BATCH_DOCS],
    ) {
        let vals = &mut vals[..count];
        let rows = self.index.rows.view();
        rows.gather_values(tier, &prepared.codes, self.index.max_rd().1, ids, vals);
        let tops = tile_tops(tier, vals);
        let err = |d| self.index.stage1_err(prepared, d);
        let pos_of = |j| self.pos_base + ids[j];
        self.maps[0].push_ids(acc, pos_of, ids, vals, |t| tops[t], e_max, err);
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
    ) {
        let count = buf.len();
        let at = self.pos_base + pos;
        if let ScanMask::DeadMask {
            tombstones,
            base,
            expired,
            ..
        } = self.mask
        {
            let (dead, all_dead) = window_dead_mask(tombstones, base, expired, pos, count);
            if all_dead {
                return;
            }
            self.index
                .rows
                .view()
                .score(tier, &prepared.codes, self.index.max_rd().1, pos, buf);
            self.maps[0].push_range_masked(acc, at, pos, &dead[..count.div_ceil(TILE_DOCS)], buf);
        } else {
            self.index
                .rows
                .view()
                .score(tier, &prepared.codes, self.index.max_rd().1, pos, buf);
            self.maps[0].push_range(acc, |j| at + j, |j| pos + j, buf);
        }
    }
}

impl<M> Seg<'_, M> {
    #[inline]
    pub(super) fn scan_len(&self) -> usize {
        self.mask.scan_len(self.index.n_docs)
    }
}

/// The `(segment, start, end)` pieces of chunk `ci` when the scans of all segments, laid end to
/// end, are cut every `chunk_size` candidates. Each cut moves down to a multiple of [`TILE_DOCS`]
/// within its segment, so the chunks partition the scan and a piece starts at a tile.
fn chunk_pieces<'a, M>(
    segs: &'a [Seg<'_, M>],
    chunk_size: usize,
    ci: usize,
) -> impl Iterator<Item = (usize, usize, usize)> + 'a {
    let (from, to) = (ci * chunk_size, (ci + 1) * chunk_size);
    let mut base = 0;
    segs.iter().enumerate().filter_map(move |(si, seg)| {
        let len = seg.scan_len();
        let cut = |at: usize| match at.saturating_sub(base) {
            pos if pos >= len => len,
            pos => pos - pos % TILE_DOCS,
        };
        let (start, end) = (cut(from), cut(to));
        base += len;
        (start < end).then_some((si, start, end))
    })
}

/// First local doc when a `ScanMask::Bitmap` or `ScanMask::Slice` is a single contiguous run
/// inside a segment of `seg_n_docs` docs (`count > 0` and `last - first + 1 == count`).
#[inline]
fn contiguous_bitmap_start(seg_n_docs: usize, mask: ScanMask<'_>) -> Option<usize> {
    match mask {
        ScanMask::Slice { slots, base } => {
            let first = *slots.first()?;
            let last = *slots.last()?;
            ((last - first) as usize + 1 == slots.len()).then_some((first - base as u32) as usize)
        }
        ScanMask::Bitmap {
            bitmap,
            base,
            count,
        } => {
            let lo = base as u32;
            let hi = (base + seg_n_docs) as u32;
            let mut it = bitmap.range(lo..hi);
            let first = it.next()?;
            let last = it.next_back().unwrap_or(first);
            ((last - first) as usize + 1 == count).then_some((first - lo) as usize)
        }
        _ => None,
    }
}

/// Window length at `doc_start` (with `rem` docs left) so that every 16-doc tile stays inside one
/// `BOUND_DOCS` block: unaligned starts peel up to the next `TILE_DOCS` boundary first.
#[inline(always)]
fn aligned_window(doc_start: usize, rem: usize) -> usize {
    let rem_tile = doc_start % TILE_DOCS;
    if rem_tile != 0 {
        rem.min(TILE_DOCS - rem_tile)
    } else {
        rem.min(STREAM_BATCH_DOCS)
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

/// Starting rank of each non-contiguous bitmap segment within `bitmap`, needed only when parallel
/// chunking splits a segment mid-bitmap with `RoaringBitmap::select`.
fn segment_base_ranks<M: ScoreMap>(segs: &[Seg<'_, M>], bm_run: &[Option<usize>]) -> Vec<u64> {
    segs.iter()
        .zip(bm_run)
        .map(|(seg, &run)| match seg.mask {
            ScanMask::Bitmap {
                bitmap,
                base,
                count,
            } if run.is_none() && count > 0 && base > 0 => bitmap.range_cardinality(0..base as u32),
            _ => 0,
        })
        .collect()
}

/// 1024-byte-aligned Stage-1 centre buffer on `aarch64` to avoid the 1024-byte stack-offset
/// L2-refill conflict with `codes`/`metas` on Neoverse V2 (`values_i8mm`).
#[cfg_attr(target_arch = "aarch64", repr(align(1024)))]
struct AlignedVals([i64; STREAM_BATCH_DOCS]);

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
        let bm_run: Vec<Option<usize>> = segs
            .iter()
            .map(|seg| contiguous_bitmap_start(seg.index.n_docs, seg.mask))
            .collect();
        let scan_range = |seg: &Seg<'_, M>,
                          run_start: Option<usize>,
                          base_rank: u64,
                          acc: &mut StreamingTopK,
                          start: usize,
                          end: usize,
                          shared: Option<&AtomicI64>| {
            let map = &seg.maps[0];
            let rows = seg.index.rows.view();
            let (max_r, max_dh) = seg.index.max_rd();
            let e_max = u128::from(prepared.q_res_l2) * u128::from(max_dh)
                + u128::from(prepared.q_l2) * u128::from(max_r);
            let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
            let mut vals = AlignedVals([0i64; STREAM_BATCH_DOCS]);
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + GATHER_AHEAD];
            let e_top = i64::try_from(e_max).unwrap_or(i64::MAX);
            let fits = e_top < E_MAX_LIMIT;
            let (tile_reject, push_ids) = (M::TILE_REJECT && fits, M::PUSH_IDS_ONE && fits);
            let score_scattered = |acc: &mut StreamingTopK,
                                   vals: &mut AlignedVals,
                                   batch: &mut [(i64, u64); STREAM_BATCH_DOCS],
                                   ids: &[usize],
                                   n: usize| {
                if push_ids {
                    seg.push_ids(acc, tier, prepared, ids, n, e_top, &mut vals.0);
                } else {
                    let v_skip = lazy_v_skip::<M>(acc, e_max);
                    let buf = &mut batch[..n];
                    rows.score_ids(tier, &prepared.codes, max_dh, v_skip, ids, buf);
                    map.push_range(acc, |j| seg.pos_base + ids[j], |j| ids[j], buf);
                }
            };
            if run_start.is_none()
                && let ScanMask::Slice { slots, base } = seg.mask
            {
                let lo = base as u32;
                let mut pos = start;
                while pos < end {
                    if let Some(shared) = shared {
                        acc.sync_cutoff(shared);
                    }
                    let fill_end = end.min(pos + STREAM_BATCH_DOCS + GATHER_AHEAD);
                    let len = fill_end - pos;
                    for (dst, &s) in id_buf[..len].iter_mut().zip(&slots[pos..fill_end]) {
                        *dst = (s - lo) as usize;
                    }
                    let n = len.min(STREAM_BATCH_DOCS);
                    score_scattered(acc, &mut vals, &mut batch, &id_buf[..len], n);
                    pos += n;
                }
                return;
            }
            if run_start.is_none()
                && let ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } = seg.mask
            {
                if start >= end || count == 0 {
                    return;
                }
                let lo = base as u32;
                let hi = (base + seg.index.n_docs) as u32;
                let slot_start = if start == 0 {
                    lo
                } else {
                    bitmap
                        .select((base_rank + start as u64) as u32)
                        .unwrap_or(hi)
                };
                let slot_end = if end >= count {
                    hi
                } else {
                    bitmap.select((base_rank + end as u64) as u32).unwrap_or(hi)
                };
                let mut it = bitmap.range(slot_start..slot_end);
                let mut buffered = 0usize;
                let mut u32_buf = [0u32; STREAM_BATCH_DOCS + GATHER_AHEAD];
                loop {
                    let need = STREAM_BATCH_DOCS + GATHER_AHEAD - buffered;
                    let got = it.next_many(&mut u32_buf[..need]);
                    for (dst, &s) in id_buf[buffered..buffered + got.len()]
                        .iter_mut()
                        .zip(got.iter())
                    {
                        *dst = (s - lo) as usize;
                    }
                    buffered += got.len();
                    if buffered == 0 {
                        break;
                    }
                    if let Some(shared) = shared {
                        acc.sync_cutoff(shared);
                    }
                    let n = buffered.min(STREAM_BATCH_DOCS);
                    score_scattered(acc, &mut vals, &mut batch, &id_buf[..buffered], n);
                    let rem = buffered - n;
                    id_buf.copy_within(n..buffered, 0);
                    buffered = rem;
                }
                return;
            }
            let mut pos = start;
            while pos < end {
                if let Some(shared) = shared {
                    acc.sync_cutoff(shared);
                }
                let (doc_pos, count) = match run_start {
                    Some(doc0) => (doc0 + pos, aligned_window(doc0 + pos, end - pos)),
                    None => (pos, (end - pos).min(STREAM_BATCH_DOCS)),
                };
                if tile_reject {
                    seg.push_tiles(acc, tier, prepared, doc_pos, count, e_top, &mut vals.0);
                } else {
                    let buf = &mut batch[..count];
                    seg.push_docs(acc, tier, prepared, doc_pos, buf);
                }
                pos += count;
            }
        };
        let acc = if let Some(chunk_size) = single_chunk_size(segs, threads, scan_len) {
            let bm_base_rank = segment_base_ranks(segs, &bm_run);
            let n_chunks = scan_len.div_ceil(chunk_size);
            let shared = AtomicI64::new(i64::MIN);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || StreamingTopK::new(eff_k, m),
                    |mut acc, ci| {
                        for (si, start, end) in chunk_pieces(segs, chunk_size, ci) {
                            scan_range(
                                &segs[si],
                                bm_run[si],
                                bm_base_rank[si],
                                &mut acc,
                                start,
                                end,
                                Some(&shared),
                            );
                        }
                        acc
                    },
                )
                .reduce_with(|mut a, b| {
                    a.merge(b);
                    a
                })
                .unwrap_or_else(|| StreamingTopK::new(eff_k, m))
        } else {
            let mut acc = StreamingTopK::new(eff_k, m);
            for (seg, &run) in segs.iter().zip(&bm_run) {
                scan_range(seg, run, 0, &mut acc, 0, seg.scan_len(), None);
            }
            acc
        };
        acc.finalize(m)
    }

    /// Stage 1 for many queries over `segs` (`maps[i]` of each segment for query `i`): the same
    /// chunking as [`Self::scan_segments`], but each `STREAM_BATCH_DOCS` candidates are scored for
    /// every query, [`MAX_BATCH_Q`] at a time, while their codes are in cache. Returns the first
    /// fold piece and any remaining fold pieces in chunk order so each query can merge, finalize,
    /// and finish in one parallel stage.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_segments_batch_pieces<M: ScoreMap>(
        segs: &[Seg<'_, M>],
        prepared: &[PreparedQuery],
        tier: SimdTier,
        eff_k: usize,
        m: usize,
        threads: Threads,
    ) -> (Vec<StreamingTopK>, Vec<Vec<StreamingTopK>>) {
        let nq = prepared.len();
        let scan_len: usize = segs.iter().map(Seg::scan_len).sum();
        // Bounds every row the kernels score.
        let max_d_hat = segs.iter().map(|s| s.index.max_rd().1).max().unwrap_or(0);
        let groups: Vec<RowBatch<'_>> = prepared
            .chunks(MAX_BATCH_Q)
            .map(|qs| RowBatch::new(tier, qs.iter().map(|q| &q.codes), max_d_hat))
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
        let bm_run: Vec<Option<usize>> = segs
            .iter()
            .map(|s| contiguous_bitmap_start(s.index.n_docs, s.mask))
            .collect();
        let new_accs =
            || -> Vec<StreamingTopK> { (0..nq).map(|_| StreamingTopK::new(eff_k, m)).collect() };
        let sync = |accs: &mut [StreamingTopK], shared: Option<&[AtomicI64]>| {
            if let Some(shared) = shared {
                for (acc, s) in accs.iter_mut().zip(shared) {
                    acc.sync_cutoff(s);
                }
            }
        };
        let scan_range = |si: usize,
                          base_rank: u64,
                          accs: &mut Vec<StreamingTopK>,
                          bufs: &mut BatchBufs,
                          start: usize,
                          end: usize,
                          shared: Option<&[AtomicI64]>| {
            let seg = &segs[si];
            let rows = seg.index.rows.view();
            let run = bm_run[si];
            let max_rd = seg.index.max_rd();
            let mut id_buf = [0usize; STREAM_BATCH_DOCS + GATHER_AHEAD];
            let score_window = |accs: &mut Vec<StreamingTopK>,
                                bufs: &mut BatchBufs,
                                doc_pos: usize,
                                count: usize,
                                dead: Option<&[u16]>,
                                ids: Option<&[usize]>| {
                let docs = ids.map_or(Docs::From(doc_pos), Docs::Ids);
                let at = seg.pos_base + doc_pos;
                for (gi, group) in groups.iter().enumerate() {
                    let q0 = gi * MAX_BATCH_Q;
                    if tile_reject[gi] && (ids.is_none() || M::PUSH_IDS_BATCH) {
                        let (centres, tops) = group.values(&rows, docs, count, bufs);
                        for (qi, (vals, tops)) in (q0..).zip(centres.iter().zip(tops)) {
                            let (p, vals) = (&prepared[qi], &vals[..count]);
                            if let Some(ids) = ids {
                                let pos_of = |j| seg.pos_base + ids[j];
                                let err = |d| seg.index.stage1_err(p, d);
                                let e_max = e_max(p, max_rd);
                                let (acc, map) = (&mut accs[qi], &seg.maps[qi]);
                                map.push_ids(acc, pos_of, ids, vals, |t| tops[t], e_max, err);
                                continue;
                            }
                            seg.maps[qi].push_tiles(
                                &mut accs[qi],
                                at,
                                doc_pos,
                                dead,
                                vals,
                                |t| tops[t],
                                e_max(p, max_rd),
                                |d, out| seg.index.stage1_errs(p, d, out),
                            );
                        }
                        continue;
                    }
                    let scores = group.score(&rows, docs, count, bufs);
                    for (qi, buf) in (q0..).zip(scores) {
                        let (acc, map, buf) = (&mut accs[qi], &seg.maps[qi], &buf[..count]);
                        if let Some(dead) = dead {
                            map.push_range_masked(acc, at, doc_pos, dead, buf);
                        } else if let Some(ids) = ids {
                            let pos_of = |j| seg.pos_base + ids[j];
                            map.push_range(acc, pos_of, |j| ids[j], buf);
                        } else {
                            map.push_range(acc, |j| at + j, |j| doc_pos + j, buf);
                        }
                    }
                }
            };
            if run.is_none()
                && let ScanMask::Slice { slots, base } = seg.mask
            {
                let lo = base as u32;
                let mut pos = start;
                while pos < end {
                    sync(accs, shared);
                    let fill_end = end.min(pos + STREAM_BATCH_DOCS + GATHER_AHEAD);
                    let len = fill_end - pos;
                    for (dst, &s) in id_buf[..len].iter_mut().zip(&slots[pos..fill_end]) {
                        *dst = (s - lo) as usize;
                    }
                    let n = len.min(STREAM_BATCH_DOCS);
                    score_window(accs, bufs, 0, n, None, Some(&id_buf[..len]));
                    pos += n;
                }
                return;
            }
            if run.is_none()
                && let ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } = seg.mask
            {
                if start >= end || count == 0 {
                    return;
                }
                let lo = base as u32;
                let hi = (base + seg.index.n_docs) as u32;
                let slot_start = if start == 0 {
                    lo
                } else {
                    bitmap
                        .select((base_rank + start as u64) as u32)
                        .unwrap_or(hi)
                };
                let slot_end = if end >= count {
                    hi
                } else {
                    bitmap.select((base_rank + end as u64) as u32).unwrap_or(hi)
                };
                let mut it = bitmap.range(slot_start..slot_end);
                let mut buffered = 0usize;
                let mut u32_buf = [0u32; STREAM_BATCH_DOCS + GATHER_AHEAD];
                loop {
                    let need = STREAM_BATCH_DOCS + GATHER_AHEAD - buffered;
                    let got = it.next_many(&mut u32_buf[..need]);
                    for (dst, &s) in id_buf[buffered..buffered + got.len()]
                        .iter_mut()
                        .zip(got.iter())
                    {
                        *dst = (s - lo) as usize;
                    }
                    buffered += got.len();
                    if buffered == 0 {
                        break;
                    }
                    sync(accs, shared);
                    let n = buffered.min(STREAM_BATCH_DOCS);
                    score_window(accs, bufs, 0, n, None, Some(&id_buf[..buffered]));
                    let rem = buffered - n;
                    id_buf.copy_within(n..buffered, 0);
                    buffered = rem;
                }
                return;
            }
            let mut pos = start;
            while pos < end {
                sync(accs, shared);
                let (doc_pos, count) = if let Some(doc0) = run {
                    let dp = doc0 + pos;
                    (dp, aligned_window(dp, end - pos))
                } else {
                    (pos, (end - pos).min(STREAM_BATCH_DOCS))
                };
                let dead_buf;
                let dead = match seg.mask {
                    ScanMask::DeadMask {
                        tombstones,
                        base,
                        expired,
                        ..
                    } => {
                        let (masks, all_dead) =
                            window_dead_mask(tombstones, base, expired, pos, count);
                        if all_dead {
                            pos += count;
                            continue;
                        }
                        dead_buf = masks;
                        Some(&dead_buf[..count.div_ceil(TILE_DOCS)])
                    }
                    ScanMask::All | ScanMask::Bitmap { .. } | ScanMask::Slice { .. } => None,
                };
                score_window(accs, bufs, doc_pos, count, dead, None);
                pos += count;
            }
        };
        if let Some(chunk_size) = scan_chunk_size_batch(threads, scan_len, nq) {
            let bm_base_rank = segment_base_ranks(segs, &bm_run);
            let shared: Vec<AtomicI64> = (0..nq).map(|_| AtomicI64::new(i64::MIN)).collect();
            let n_chunks = scan_len.div_ceil(chunk_size);
            let pieces: Vec<Vec<StreamingTopK>> = (0..n_chunks)
                .into_par_iter()
                .fold(
                    || (new_accs(), BatchBufs::new()),
                    |(mut accs, mut bufs), ci| {
                        for (si, start, end) in chunk_pieces(segs, chunk_size, ci) {
                            scan_range(
                                si,
                                bm_base_rank[si],
                                &mut accs,
                                &mut bufs,
                                start,
                                end,
                                Some(&shared),
                            );
                        }
                        (accs, bufs)
                    },
                )
                .map(|(accs, _)| accs)
                .collect();
            let mut it = pieces.into_iter();
            let first = it.next().unwrap_or_else(new_accs);
            (first, it.collect())
        } else {
            let mut accs = new_accs();
            let mut bufs = BatchBufs::new();
            for (si, seg) in segs.iter().enumerate() {
                scan_range(si, 0, &mut accs, &mut bufs, 0, seg.scan_len(), None);
            }
            (accs, Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::metric::Identity;
    use super::super::query::ERR_DOCS;
    use super::*;
    use crate::threads::INLINE;
    use crate::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

    /// The chunks cover every candidate of every segment once, in order, each piece from a tile
    /// boundary, and a cap below the pool size gives at most that many chunks.
    #[test]
    fn chunks_partition_the_segments_and_keep_to_the_cap() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build();
        let pool = pool.unwrap();
        for lens in [
            vec![40_000],
            vec![8191, 1, 17],
            vec![1; 9000],
            vec![5000; 8],
            vec![0, 30_001, 0, 4999, 5003, 0],
        ] {
            let of = |&n: &usize| VerifiedIndex::from_i16_in_memory(4, vec![1; 4 * n]).unwrap();
            let indexes: Vec<_> = lens.iter().map(of).collect();
            let seg = |index| Seg {
                index,
                mask: ScanMask::All,
                maps: &[Identity],
                pos_base: 0,
                doc_base: 0,
            };
            let segs: Vec<_> = indexes.iter().map(seg).collect();
            let m: usize = lens.iter().sum();
            for cap in [2, 3, 7, 8] {
                let threads = std::num::NonZeroUsize::new(cap);
                let size = pool.install(|| scan_chunk_size(threads, m)).unwrap();
                let n_chunks = m.div_ceil(size);
                assert!(cap == 8 || n_chunks <= cap, "{n_chunks} chunks for {cap}");
                let mut done = vec![0; lens.len()];
                for (si, start, end) in (0..n_chunks).flat_map(|c| chunk_pieces(&segs, size, c)) {
                    assert_eq!((start, start % TILE_DOCS), (done[si], 0));
                    assert!(start < end && done[si + 1..].iter().all(|&d| d == 0));
                    done[si] = end;
                }
                assert_eq!(done, lens);
            }
        }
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
            let all = N * qs.len();
            assert!(0 < n && n < all / 4, "{metric:?} batch: bounds of {n} docs");
        }

        // Hybrid unfiltered search also drops tiles via `HybridMap::push_tiles`.
        use crate::{HybridSearchOptions, SparseVector};
        let hy_recs: Vec<_> = recs
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                if i < 16 {
                    r.with_sparse(SparseVector::new(vec![1], vec![5]).unwrap())
                } else {
                    r
                }
            })
            .collect();
        let s = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
        s.upsert(hy_recs).unwrap();
        let sp = SparseVector::new(vec![1], vec![5]).unwrap();
        let hy_opts = HybridSearchOptions::default()
            .with_k(5)
            .with_threads(INLINE);
        ERR_DOCS.set(0);
        s.search_hybrid(&qs[0], &sp, &hy_opts).unwrap();
        let n = ERR_DOCS.replace(0);
        assert!(0 < n && n < N / 4, "hybrid: bounds of {n} docs");
    }

    /// As above for scattered docs, every third one: batches of cosine queries, single Dot and L2
    /// queries.
    #[test]
    fn filtered_searches_drop_tiles() {
        const N: usize = 4096;
        const DIM: usize = 64;
        let mut x = 5u64;
        let mut noise = || {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let recs: Vec<_> = (0..N as u64)
            .map(|i| {
                let near = if i < 256 { 1.0 } else { -1.0 };
                let v: Vec<f32> = (0..DIM).map(|_| near + noise()).collect();
                UpsertRecord::new(v).with_id(i)
            })
            .collect();
        let qs: Vec<Vec<f32>> = (0..MAX_BATCH_Q)
            .map(|_| (0..DIM).map(|_| 1.0 + noise()).collect())
            .collect();
        let ids: Vec<u64> = (0..N as u64).step_by(3).collect();
        let opts = SearchOptions::default()
            .with_k(5)
            .with_threads(INLINE)
            .with_allowed_ids(ids.iter().copied());
        for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
            let s = VerifiedStore::in_memory(Some(DIM), metric).unwrap();
            s.upsert(recs.clone()).unwrap();
            ERR_DOCS.set(0);
            let all = if metric == Metric::Cosine {
                s.search_batch(&qs.concat(), DIM, &opts).unwrap();
                ids.len() * qs.len()
            } else {
                s.search(&qs[0], &opts).unwrap();
                ids.len()
            };
            let n = ERR_DOCS.replace(0);
            assert!(0 < n && n < all / 3, "{metric:?}: bounds of {n} docs");
        }
    }

    /// The bench switch keeps a single query with an id set on one thread, and no other.
    #[test]
    fn the_inline_switch_applies_to_id_sets_only() {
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
            let got = || [ScanMask::All, bitmap].map(fans_out);
            assert_eq!(got(), [true; 2]);
            SCAN_FILTERED_INLINE.store(true, Relaxed);
            assert_eq!(got(), [true, false]);
            SCAN_FILTERED_INLINE.store(false, Relaxed);
        });
    }

    /// Contiguous filtered bitmaps (both aligned and unaligned starts across 128-doc block
    /// boundaries) match `allowed_ids` exact results across Cosine, Dot, L2, and Hybrid, for
    /// single queries and batches.
    #[test]
    fn contiguous_bitmap_matches_brute_force_across_metrics() {
        use crate::{FilterExpr, HybridSearchOptions, Payload, SparseVector};
        const N: usize = 400;
        const DIM: usize = 64;
        let mut x = 11u64;
        let mut next = || {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let recs: Vec<_> = (0..N)
            .map(|i| {
                // Group "b" is [7..311): unaligned start spanning 3 `BOUND_DOCS` blocks.
                let grp = if i < 7 {
                    "a"
                } else if i < 311 {
                    "b"
                } else {
                    "c"
                };
                let scale = 1.0 + (i % 5) as f32 * 0.25;
                let v: Vec<f32> = (0..DIM).map(|_| next() * scale).collect();
                let payload = Payload::try_from(serde_json::json!({ "grp": grp })).unwrap();
                UpsertRecord::new(v)
                    .with_id(i as u64)
                    .with_payload(payload)
                    .with_sparse(
                        SparseVector::new(vec![(i % 4) as u32], vec![(i % 10 + 1) as u16]).unwrap(),
                    )
            })
            .collect();
        let qs: Vec<Vec<f32>> = (0..4).map(|_| (0..DIM).map(|_| next()).collect()).collect();
        let filter = FilterExpr::eq("grp", "b");
        let b_ids: Vec<u64> = (7..311).collect();
        for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
            let s = VerifiedStore::in_memory(Some(DIM), metric).unwrap();
            s.create_payload_index("grp", crate::FieldIndexType::Keyword)
                .unwrap();
            s.upsert(recs.clone()).unwrap();
            let opts = SearchOptions::default()
                .with_k(5)
                .with_filter(filter.clone());
            let r_single = s.search(&qs[0], &opts).unwrap();
            let r_batch = s.search_batch(&qs.concat(), DIM, &opts).unwrap();
            let r_ref = s
                .search(
                    &qs[0],
                    &SearchOptions::default()
                        .with_k(5)
                        .with_allowed_ids(b_ids.clone()),
                )
                .unwrap();
            assert_eq!(r_single.hits.len(), 5);
            assert_eq!(r_single.hits, r_ref.hits, "{metric:?}");
            assert_eq!(r_single.hits, r_batch[0].hits, "{metric:?}");
            for h in &r_single.hits {
                assert_eq!(
                    h.payload.as_ref().unwrap(),
                    &serde_json::json!({ "grp": "b" })
                );
            }
            if metric == Metric::Cosine {
                let sp = SparseVector::new(vec![1], vec![10u16]).unwrap();
                let hy = HybridSearchOptions::default()
                    .with_k(5)
                    .with_filter(filter.clone());
                let hr = s.search_hybrid(&qs[0], &sp, &hy).unwrap();
                assert_eq!(hr.hits.len(), 5);
                // Empty filter short-circuits before scoring sparse postings.
                let empty_hy = HybridSearchOptions::default()
                    .with_k(5)
                    .with_filter(FilterExpr::eq("grp", "missing"));
                let empty_r = s.search_hybrid(&qs[0], &sp, &empty_hy).unwrap();
                assert!(empty_r.hits.is_empty());
                assert_eq!(empty_r.postings_scored, 0);
            }
        }
    }

    /// Without `TILE_REJECT`, `DeadMask` skips all-dead 128-doc windows (`push_docs` and batch
    /// scan) and all-dead 16-doc tiles (`push_range_masked`), matching `Identity` with
    /// `TILE_REJECT` on both single-query and batched scans.
    #[test]
    fn dead_mask_without_tile_reject_skips_dead_windows_and_tiles() {
        struct Plain;
        impl ScoreMap for Plain {
            const IDENTITY: bool = true;
            fn push_tiles(
                &self,
                acc: &mut StreamingTopK,
                pos0: usize,
                doc0: usize,
                dead: Option<&[u16]>,
                vals: &[i64],
                top: impl Fn(usize) -> i64,
                e_max: i64,
                errs_of: impl Fn(usize, &mut [u64]),
            ) {
                Identity.push_tiles(acc, pos0, doc0, dead, vals, top, e_max, errs_of);
            }
            fn stage(&self, _doc: usize, v: i64, e: u64) -> (i64, u64) {
                (v, e)
            }
            fn exact(&self, _doc: usize, dot: i64) -> i128 {
                i128::from(dot)
            }
        }
        assert_eq!(Plain.exact(0, 5), 5);
        Plain.push_tiles(
            &mut StreamingTopK::new(1, 1),
            0,
            0,
            None,
            &[],
            |_| 0,
            0,
            |_, _| {},
        );

        const N: usize = 300;
        const DIM: usize = 16;
        let mut raw = Vec::with_capacity(N * DIM);
        for i in 0..N {
            for j in 0..DIM {
                raw.push((((i * 31 + j * 17) % 200) as i16) * 100 - 10_000);
            }
        }
        let index = VerifiedIndex::from_i16_in_memory(DIM, raw).unwrap();
        // Full 128-doc dead window [0..128), full 16-doc dead tile [128..144), scattered dead.
        let mut dead_bits = vec![false; N];
        dead_bits[..144].fill(true);
        for d in [150, 200, 250] {
            dead_bits[d] = true;
        }
        let tombstones = ChunkedBitset::from_bools(&dead_bits);
        let visible = N - tombstones.count_ones();
        let mask = ScanMask::DeadMask {
            tombstones: &tombstones,
            base: 0,
            expired: None,
            visible_count: visible,
        };
        let tier = SimdTier::detect();
        let qs: Vec<PreparedQuery> = (0..2)
            .map(|q| {
                let v: Vec<i16> = (0..DIM)
                    .map(|j| (((q * 13 + j * 29) % 200) as i16) * 100 - 10_000)
                    .collect();
                index.prepare_query(&v)
            })
            .collect();
        let seg_plain = Seg {
            index: &index,
            mask,
            maps: &[Plain, Plain],
            pos_base: 0,
            doc_base: 0,
        };
        let seg_id = Seg {
            index: &index,
            mask,
            maps: &[Identity, Identity],
            pos_base: 0,
            doc_base: 0,
        };
        let got_one = VerifiedIndex::scan_segments(&[seg_plain], &qs[0], tier, 10, visible, INLINE);
        let want_one = VerifiedIndex::scan_segments(&[seg_id], &qs[0], tier, 10, visible, INLINE);
        assert_eq!(got_one.sure_winners, want_one.sure_winners);
        assert_eq!(got_one.boundary, want_one.boundary);

        let seg_plain_b = Seg {
            index: &index,
            mask,
            maps: &[Plain, Plain],
            pos_base: 0,
            doc_base: 0,
        };
        let seg_id_b = Seg {
            index: &index,
            mask,
            maps: &[Identity, Identity],
            pos_base: 0,
            doc_base: 0,
        };
        let (got_first, got_rest) = VerifiedIndex::scan_segments_batch_pieces(
            &[seg_plain_b],
            &qs,
            tier,
            10,
            visible,
            INLINE,
        );
        let (want_first, want_rest) =
            VerifiedIndex::scan_segments_batch_pieces(&[seg_id_b], &qs, tier, 10, visible, INLINE);
        let got_b: Vec<_> = got_first
            .into_iter()
            .enumerate()
            .map(|(i, a)| a.finalize_with_rest(&got_rest, i, visible))
            .collect();
        let want_b: Vec<_> = want_first
            .into_iter()
            .enumerate()
            .map(|(i, a)| a.finalize_with_rest(&want_rest, i, visible))
            .collect();
        for (g, w) in got_b.iter().zip(&want_b) {
            assert_eq!(g.sure_winners, w.sure_winners);
            assert_eq!(g.boundary, w.boundary);
        }
    }
}
