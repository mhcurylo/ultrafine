//! Core verified index, quantization, `mmap` exact-fallback store, and Top-k engine.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use memmap2::Mmap;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::bitset::ChunkedBitset;
use crate::error::{Result, UltrafineError};
pub use crate::quant::{
    quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded,
    validate_finite_f32, validate_finite_f64,
};
use crate::simd::{
    QUADS_PER_BLOCK, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS, dot_i16_i16, dot_i16_le_bytes,
    pack_doc_into_scratch_tile, prefetch_doc_in_tile, score_doc_in_tile_i16,
    score_filtered_tracked_with_tier, score_tiles_tracked_with_tier, tile_code_offset,
};
use crate::threads::{INLINE, Threads, fan_out};

mod certify;
mod exact;
mod metric;
mod ufv;

pub(crate) use certify::{BySlot, StreamingPartition, StreamingTopK, TieOrder};
pub use certify::{
    SearchCertificate, TiePolicy, TopKPartition, certify_topk_scores, partition_with_thresholds,
};
pub use exact::ExactStore;
use exact::open_exact_file;
#[doc(hidden)]
pub use metric::lean_bridge;
pub use metric::u_sq_bound;
pub(crate) use metric::{
    DocRec, HybridMapSpec, Identity, IntMapSpec, MapBounds, MapSpec, ScoreMap,
};
use ufv::{create_parent_dir, temp_sibling_path, write_ufv3_file};

/// Fixed block size for asymmetric blockwise INT8 quantization (`32` dims/block).
pub const BLOCK_SIZE: usize = 32;

/// Fixed-point integer scale for reference vectors (`i16::MAX = 32767`, guarantees
/// `[-1.0, 1.0]` fits strictly inside `[-32767, 32767]` with zero overflow).
pub const S_REF: i64 = 32767;

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization
const STAGE15_REFINE_THRESHOLD: usize = 64;
/// Exact rows hinted (`madvise(WILLNEED)`) ahead of the second-pass reads.
const PREFETCH_WINDOW: usize = 256;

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

/// Compute `padded_dim = logical_dim.next_multiple_of(BLOCK_SIZE)` with validation.
#[inline]
#[must_use = "returns the validated padded dimension"]
pub fn padded_dim_for(logical_dim: usize) -> Result<usize> {
    if logical_dim == 0 {
        return Err(UltrafineError::InvalidDim { dim: 0 });
    }
    Ok(logical_dim.next_multiple_of(BLOCK_SIZE))
}

/// Exact integer ceiling square root: `ceilsqrt_u64(n)` is the smallest `s` with `s * s >= n`.
#[inline]
#[must_use]
pub fn ceilsqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let m = n - 1;
    let s = m.isqrt() + 1;
    debug_assert!((s as u128) * (s as u128) >= n as u128);
    debug_assert!(((s - 1) as u128) * ((s - 1) as u128) < n as u128);
    s
}

/// Wall time per search pass, from [`VerifiedIndex::search_f32_timed`] (nanoseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassTimings {
    /// Query padding/quantization and per-query precomputation.
    pub prepare_ns: u64,
    /// Pass 1: the streaming quantized scan over all candidates (in-RAM codes).
    pub scan_ns: u64,
    /// Stage 1.5: in-RAM exact-query refinement of survivors (0 when it does not trigger).
    pub refine_ns: u64,
    /// Pass 2: exact `INT16` reads of boundary and winner rows.
    pub exact_ns: u64,
    /// End to end, including result assembly.
    pub total_ns: u64,
}

fn elapsed_ns(t0: Instant) -> u64 {
    t0.elapsed().as_nanos() as u64
}

/// Search output: exact Top-k indices, exact (or lower-bound) scores, and mathematical certificate.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub indices: Vec<usize>,
    /// Exact `INT16`-ref cosine scores (`dot_i64 / S_REF^2`), best first.
    pub scores: Vec<f32>,
    /// Exact integer dot products, parallel to `indices`.
    pub raw_scores_i64: Vec<i64>,
    pub cert: SearchCertificate,
}

/// Certified `INT8-block32-asym` vertical micro-block (`UFV3`) + two-sided `L2` exact Top-k
/// vector index. A clone copies the in-RAM codes and shares an exact-row mapping.
#[derive(Clone)]
pub struct VerifiedIndex {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    n_tiles: usize,
    /// Vertically packed shifted `i8` codes (`c_u8 ^ 0x80`), `[n_tiles * n_blocks * 512]`.
    tile_codes: Vec<i8>,
    /// Vertically packed block zero-points `[n_tiles * n_blocks * TILE_DOCS]`.
    tile_zps: Vec<i16>,
    /// Vertically packed block steps `[n_tiles * n_blocks * TILE_DOCS]` (`>= 1`; padding lanes `1`).
    tile_steps: Vec<u16>,
    /// Whole-vector integer L2 residual norm `ceilsqrt(||d_ref - d_hat||_2^2)` per doc `[n_docs]`.
    r_l2: Vec<u32>,
    /// Whole-vector integer L2 norm `ceilsqrt(||d_hat||_2^2)` per doc `[n_docs]`.
    d_hat_l2: Vec<u32>,
    /// Exact squared norm `||u_d||_2^2` of the reference `i16` row per doc `[n_docs]` (the
    /// integer Dot / L2 map needs it; persisted so an mmap open never scans
    /// `exact_i16.bin`).
    u_sq: Vec<u64>,
    /// `(max r_l2, max d_hat_l2)` over all docs: bounds every Stage-1 error term, so the
    /// integer Dot / L2 map can size its per-query shift soundly. Computed on first use.
    max_rd: OnceLock<(u32, u32)>,
    /// Exact reference `i16` vectors (`mmap`, `mmap+delta`, or in-memory).
    exact: ExactStore,
}

/// Precomputed `i8` + `i16` query state for Stage-1 `SDOT` and Stage-1.5 exact-`q_i16` scoring.
pub(crate) struct PreparedQuery {
    pub(crate) q_sums_i16: Vec<i32>,
    pub(crate) q_i8: Vec<i8>,
    pub(crate) q_quads: Vec<i32>,
    pub(crate) q_scales: Vec<i32>,
    pub(crate) qhat_sums: Vec<i32>,
    pub(crate) bias_128: Vec<i32>,
    pub(crate) q_l2: u64,
    pub(crate) q_res_l2: u64,
}

/// Quantize one exact `i16` document vector into `INT8-block32-asym` + `(r_l2, d_hat_l2, u_sq)`.
fn quantize_doc_i16(
    doc: &[i16],
    n_blocks: usize,
    codes_out: &mut [u8],
    zps_out: &mut [i16],
    steps_out: &mut [u16],
) -> (u32, u32, u64) {
    let mut res_sq_sum: u64 = 0;
    let mut d_hat_sq_sum: u64 = 0;
    let mut u_sq: u64 = 0;
    for b in 0..n_blocks {
        let off = b * BLOCK_SIZE;
        let blk = &doc[off..off + BLOCK_SIZE];
        let mut mn = blk[0];
        let mut mx = blk[0];
        for &v in &blk[1..] {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let zp = mn as i32;
        let span = (mx as i32) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);
        let half = step / 2;

        zps_out[b] = mn;
        steps_out[b] = step as u16;

        let c_out = &mut codes_out[off..off + BLOCK_SIZE];
        for j in 0..BLOCK_SIZE {
            let x = blk[j] as i32;
            u_sq += (i64::from(x) * i64::from(x)) as u64;
            let dq = (x - zp + half) / step;
            debug_assert!((0..=255).contains(&dq));
            c_out[j] = dq as u8;
            let recon = zp + dq * step;
            let r = (x - recon) as i64;
            res_sq_sum += (r * r) as u64;
            let rh = recon as i64;
            d_hat_sq_sum += (rh * rh) as u64;
        }
    }
    (
        ceilsqrt_u64(res_sq_sum) as u32,
        ceilsqrt_u64(d_hat_sq_sum) as u32,
        u_sq,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_doc_to_tile(
    tile_codes: &mut [i8],
    tile_zps: &mut [i16],
    tile_steps: &mut [u16],
    n_blocks: usize,
    tile: usize,
    lane: usize,
    codes_u8: &[u8],
    zps: &[i16],
    steps: &[u16],
) {
    for b in 0..n_blocks {
        let meta_idx = (tile * n_blocks + b) * TILE_DOCS + lane;
        tile_zps[meta_idx] = zps[b];
        tile_steps[meta_idx] = steps[b];
        let blk_off = b * BLOCK_SIZE;
        for g in 0..QUADS_PER_BLOCK {
            let c_off = tile_code_offset(tile, n_blocks, b, lane, g);
            let q_off = blk_off + g * 4;
            for k in 0..4 {
                tile_codes[c_off + k] = (codes_u8[q_off + k] ^ 0x80) as i8;
            }
        }
    }
}

pub(crate) struct CompactedTiles {
    n_tiles: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
}

/// The part holding global slot `slot` and its slot within that part (`bases` as in
/// [`VerifiedIndex::gather_in_memory`]).
#[inline]
fn locate<'a>(
    parts: &[&'a VerifiedIndex],
    bases: &[usize],
    slot: usize,
) -> (&'a VerifiedIndex, usize) {
    let p = bases.partition_point(|&b| b <= slot) - 1;
    (parts[p], slot - bases[p])
}

/// A `Vec` of `n` copies of `fill` for a large RAM-resident array (the INT8 tile codes and
/// their per-block metadata). On Linux it is advised `MADV_HUGEPAGE` *before* its pages are
/// first touched, so they fault in as transparent hugepages where THP is in `madvise` mode
/// (the common default): the scan then takes far fewer TLB misses (1M x 768d, EPYC 7763:
/// 70.9 -> 45.5 ms per single-thread scan; neutral on Neoverse N2). Advisory only.
fn huge_vec<T: Copy>(n: usize, fill: T) -> Vec<T> {
    let mut v = Vec::with_capacity(n);
    advise_hugepages(&v);
    v.resize(n, fill);
    v
}

/// `madvise(MADV_HUGEPAGE)` over the 2 MiB-aligned interior of `v`'s allocation (Linux only;
/// errors ignored, results never depend on it).
#[inline]
fn advise_hugepages<T>(v: &Vec<T>) {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        let start = v.as_ptr() as usize;
        let end = start + v.capacity() * std::mem::size_of::<T>();
        let (a, b) = (start.next_multiple_of(HUGE), end / HUGE * HUGE);
        if a < b {
            // SAFETY: `[a, b)` lies inside `v`'s live allocation; MADV_HUGEPAGE only changes
            // how the kernel backs those pages, never their contents.
            unsafe {
                libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = v;
}

/// Minimum candidate count for finishing a query batch (stages 2-3) across rayon workers.
const FINISH_PAR_MIN_DOCS: usize = 4096;
/// Pass 1 runs inline below this many candidates.
pub(crate) const SCAN_PAR_MIN_DOCS: usize = 8192;
/// Minimum candidate count for `m`-split parallelism in batched scans.
const BATCH_SPLIT_MIN_DOCS: usize = 512;
/// Minimum document batch size for parallel bulk ingest and tile-parallel compaction.
pub(crate) const BULK_PAR_MIN_DOCS: usize = 256;

/// Pass-1 chunk size over `m` candidates, or `None` to scan inline. With the whole pool the
/// chunks are fine-grained (~4 per thread) for work stealing across asymmetric cores; with a
/// cap `k` below the pool size there are exactly `k` contiguous chunks, so at most `k` threads
/// work. Results do not depend on the chunking (ties break by slot).
fn scan_chunk_size(threads: Threads, m: usize) -> Option<usize> {
    if m < SCAN_PAR_MIN_DOCS {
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

impl VerifiedIndex {
    /// Create an empty index for `logical_dim >= 1`.
    pub fn empty(logical_dim: usize) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let n_blocks = padded_dim / BLOCK_SIZE;
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs: 0,
            n_tiles: 0,
            tile_codes: Vec::new(),
            tile_zps: Vec::new(),
            tile_steps: Vec::new(),
            r_l2: Vec::new(),
            d_hat_l2: Vec::new(),
            u_sq: Vec::new(),
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(Vec::new()),
        })
    }

    /// Build an in-memory index directly from exact `i16` reference vectors (shape `[n_docs * logical_dim]`).
    ///
    /// Note: if `logical_dim` is not a multiple of `BLOCK_SIZE`, each vector is zero-padded to
    /// `padded_dim = logical_dim.next_multiple_of(BLOCK_SIZE)`.
    pub fn from_i16_in_memory(logical_dim: usize, exact_i16: Vec<i16>) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !exact_i16.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: exact_i16.len(),
                dim: logical_dim,
            });
        }
        let n_docs = exact_i16.len() / logical_dim;
        let padded_exact = if padded_dim == logical_dim {
            exact_i16
        } else {
            let mut padded = vec![0i16; n_docs * padded_dim];
            for i in 0..n_docs {
                padded[i * padded_dim..i * padded_dim + logical_dim]
                    .copy_from_slice(&exact_i16[i * logical_dim..(i + 1) * logical_dim]);
            }
            padded
        };
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, padded_exact)
    }

    fn from_padded_i16_in_memory(
        logical_dim: usize,
        padded_dim: usize,
        padded_exact: Vec<i16>,
    ) -> Result<Self> {
        let n_docs = padded_exact.len() / padded_dim;
        let n_blocks = padded_dim / BLOCK_SIZE;
        let n_tiles = n_docs.div_ceil(TILE_DOCS);

        let mut tile_codes = huge_vec(n_tiles * n_blocks * TILE_BLOCK_BYTES, 0i8);
        let mut tile_zps = huge_vec(n_tiles * n_blocks * TILE_DOCS, 0i16);
        let mut tile_steps = huge_vec(n_tiles * n_blocks * TILE_DOCS, 1u16);
        let mut r_l2 = vec![0u32; n_docs];
        let mut d_hat_l2 = vec![0u32; n_docs];
        let mut u_sq = vec![0u64; n_docs];

        if n_docs > 0 {
            let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
            let tile_meta_stride = n_blocks * TILE_DOCS;
            tile_codes
                .par_chunks_mut(tile_code_stride)
                .zip(tile_zps.par_chunks_mut(tile_meta_stride))
                .zip(tile_steps.par_chunks_mut(tile_meta_stride))
                .zip(r_l2.par_chunks_mut(TILE_DOCS))
                .zip(d_hat_l2.par_chunks_mut(TILE_DOCS))
                .zip(u_sq.par_chunks_mut(TILE_DOCS))
                .zip(padded_exact.par_chunks(TILE_DOCS * padded_dim))
                .for_each(|((((((tc, tz), ts), r_out), dh_out), u_out), docs_chunk)| {
                    let lane_count = r_out.len();
                    let mut c_u8 = vec![0u8; padded_dim];
                    let mut z_loc = vec![0i16; n_blocks];
                    let mut s_loc = vec![0u16; n_blocks];
                    for lane in 0..lane_count {
                        let doc = &docs_chunk[lane * padded_dim..(lane + 1) * padded_dim];
                        let (r, dh, u) =
                            quantize_doc_i16(doc, n_blocks, &mut c_u8, &mut z_loc, &mut s_loc);
                        r_out[lane] = r;
                        dh_out[lane] = dh;
                        u_out[lane] = u;
                        write_doc_to_tile(tc, tz, ts, n_blocks, 0, lane, &c_u8, &z_loc, &s_loc);
                    }
                });
        }

        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            n_tiles,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            u_sq,
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(padded_exact),
        })
    }

    /// Build an in-memory index from `f32` vectors (`[n_docs * logical_dim]`).
    pub fn from_f32_in_memory(logical_dim: usize, docs_f32: &[f32]) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f32.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f32.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f32(docs_f32)?;
        let n_docs = docs_f32.len() / logical_dim;
        let mut exact_i16 = vec![0i16; n_docs * padded_dim];
        exact_i16
            .par_chunks_mut(padded_dim)
            .zip(docs_f32.par_chunks(logical_dim))
            .for_each(|(dst, src)| {
                let _ = quantize_f32_to_i16_padded(src, dst);
            });
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, exact_i16)
    }

    /// Build an in-memory index from `f64` vectors (`[n_docs * logical_dim]`).
    pub fn from_f64_in_memory(logical_dim: usize, docs_f64: &[f64]) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f64.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f64.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f64(docs_f64)?;
        let n_docs = docs_f64.len() / logical_dim;
        let mut exact_i16 = vec![0i16; n_docs * padded_dim];
        exact_i16
            .par_chunks_mut(padded_dim)
            .zip(docs_f64.par_chunks(logical_dim))
            .for_each(|(dst, src)| {
                let _ = quantize_f64_to_i16_padded(src, dst);
            });
        Self::from_padded_i16_in_memory(logical_dim, padded_dim, exact_i16)
    }

    /// Build an index from `f32` vectors, streaming exact `i16` vectors to `exact_path` on disk
    /// and opening them via read-only `mmap` (or `ExactStore::Memory([])` if `n_docs == 0`).
    pub fn from_f32_mmap(logical_dim: usize, docs_f32: &[f32], exact_path: &Path) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        if !docs_f32.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs_f32.len(),
                dim: logical_dim,
            });
        }
        validate_finite_f32(docs_f32)?;
        let n_docs = docs_f32.len() / logical_dim;
        let n_blocks = padded_dim / BLOCK_SIZE;
        let n_tiles = n_docs.div_ceil(TILE_DOCS);

        if n_docs == 0 {
            create_parent_dir(exact_path)?;
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(exact_path)?;
            crate::durable::sync_all(&file)?;
            return Self::empty(logical_dim);
        }

        let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
        let tile_meta_stride = n_blocks * TILE_DOCS;
        let mut tile_codes = huge_vec(n_tiles * tile_code_stride, 0i8);
        let mut tile_zps = huge_vec(n_tiles * tile_meta_stride, 0i16);
        let mut tile_steps = huge_vec(n_tiles * tile_meta_stride, 1u16);
        let mut r_l2 = vec![0u32; n_docs];
        let mut d_hat_l2 = vec![0u32; n_docs];
        let mut u_sq = vec![0u64; n_docs];

        create_parent_dir(exact_path)?;
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(exact_path)?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

        const CHUNK_DOCS: usize = 4096; // Exact multiple of TILE_DOCS (256 * 16)
        let mut chunk_i16: Vec<i16> = vec![0i16; CHUNK_DOCS * padded_dim];

        let mut offset = 0usize;
        while offset < n_docs {
            let count = (n_docs - offset).min(CHUNK_DOCS);
            let f32_slice = &docs_f32[offset * logical_dim..(offset + count) * logical_dim];
            let i16_slice = &mut chunk_i16[..count * padded_dim];
            let tile_start = offset / TILE_DOCS;
            let tile_end = tile_start + count.div_ceil(TILE_DOCS);

            i16_slice
                .par_chunks_mut(TILE_DOCS * padded_dim)
                .zip(f32_slice.par_chunks(TILE_DOCS * logical_dim))
                .zip(
                    tile_codes[tile_start * tile_code_stride..tile_end * tile_code_stride]
                        .par_chunks_mut(tile_code_stride),
                )
                .zip(
                    tile_zps[tile_start * tile_meta_stride..tile_end * tile_meta_stride]
                        .par_chunks_mut(tile_meta_stride),
                )
                .zip(
                    tile_steps[tile_start * tile_meta_stride..tile_end * tile_meta_stride]
                        .par_chunks_mut(tile_meta_stride),
                )
                .zip(r_l2[offset..offset + count].par_chunks_mut(TILE_DOCS))
                .zip(d_hat_l2[offset..offset + count].par_chunks_mut(TILE_DOCS))
                .zip(u_sq[offset..offset + count].par_chunks_mut(TILE_DOCS))
                .for_each(
                    |(((((((i16_blk, f32_blk), tc), tz), ts), r_out), dh_out), u_out)| {
                        let lane_count = r_out.len();
                        let mut c_u8 = vec![0u8; padded_dim];
                        let mut z_loc = vec![0i16; n_blocks];
                        let mut s_loc = vec![0u16; n_blocks];
                        for lane in 0..lane_count {
                            let doc_i16 = &mut i16_blk[lane * padded_dim..(lane + 1) * padded_dim];
                            let doc_f32 = &f32_blk[lane * logical_dim..(lane + 1) * logical_dim];
                            let _ = quantize_f32_to_i16_padded(doc_f32, doc_i16);
                            let (r, dh, u) = quantize_doc_i16(
                                doc_i16, n_blocks, &mut c_u8, &mut z_loc, &mut s_loc,
                            );
                            r_out[lane] = r;
                            dh_out[lane] = dh;
                            u_out[lane] = u;
                            write_doc_to_tile(tc, tz, ts, n_blocks, 0, lane, &c_u8, &z_loc, &s_loc);
                        }
                    },
                );

            ufv::write_le_slice(&mut writer, i16_slice)?;
            offset += count;
        }
        writer.flush()?;
        crate::durable::sync_all(&writer.into_inner().expect("flushed BufWriter"))?;

        let ro_file = File::open(exact_path)?;
        // SAFETY: file is read-only and owned by this index for its lifetime.
        let mmap = unsafe { Mmap::map(&ro_file)? };
        debug_assert_eq!(mmap.len(), n_docs * padded_dim * 2);

        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            n_tiles,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            u_sq,
            max_rd: OnceLock::new(),
            exact: ExactStore::Mmap {
                mmap: Arc::new(mmap),
                path: exact_path.to_path_buf(),
            },
        })
    }

    /// Append a contiguous batch of pre-padded `i16` vectors (`len == n * padded_dim`) and return
    /// the starting slot index. Pre-resizes tile arrays once and quantizes full aligned tiles in
    /// parallel when `rem >= BULK_PAR_MIN_DOCS` under `threads`.
    pub(crate) fn push_i16_batch(&mut self, padded_docs: &[i16], threads: Threads) -> usize {
        debug_assert!(padded_docs.len().is_multiple_of(self.padded_dim));
        let n = padded_docs.len() / self.padded_dim;
        debug_assert!(n > 0);

        let start_slot = self.n_docs;
        let new_n_docs = start_slot + n;
        let new_tiles = new_n_docs.div_ceil(TILE_DOCS);
        let n_blocks = self.n_blocks;
        let padded_dim = self.padded_dim;
        let code_stride = n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = n_blocks * TILE_DOCS;

        if new_tiles > self.n_tiles {
            let old_codes = self.tile_codes.as_ptr();
            self.tile_codes.resize(new_tiles * code_stride, 0);
            self.tile_zps.resize(new_tiles * meta_stride, 0);
            self.tile_steps.resize(new_tiles * meta_stride, 1);
            // Re-advise only when growth moved the buffer (amortized: one call per doubling).
            if self.tile_codes.as_ptr() != old_codes {
                advise_hugepages(&self.tile_codes);
                advise_hugepages(&self.tile_zps);
                advise_hugepages(&self.tile_steps);
            }
            self.n_tiles = new_tiles;
        }

        self.r_l2.resize(new_n_docs, 0);
        self.d_hat_l2.resize(new_n_docs, 0);
        self.u_sq.resize(new_n_docs, 0);

        let lane0 = start_slot % TILE_DOCS;
        let lead = if lane0 == 0 {
            0
        } else {
            (TILE_DOCS - lane0).min(n)
        };
        if lead > 0 {
            let tile0 = start_slot / TILE_DOCS;
            let mut c_u8 = vec![0u8; padded_dim];
            let mut z_loc = vec![0i16; n_blocks];
            let mut s_loc = vec![0u16; n_blocks];
            for i in 0..lead {
                let doc = &padded_docs[i * padded_dim..(i + 1) * padded_dim];
                let (r, dh, u) = quantize_doc_i16(doc, n_blocks, &mut c_u8, &mut z_loc, &mut s_loc);
                let slot = start_slot + i;
                self.r_l2[slot] = r;
                self.d_hat_l2[slot] = dh;
                self.u_sq[slot] = u;
                write_doc_to_tile(
                    &mut self.tile_codes,
                    &mut self.tile_zps,
                    &mut self.tile_steps,
                    n_blocks,
                    tile0,
                    lane0 + i,
                    &c_u8,
                    &z_loc,
                    &s_loc,
                );
            }
        }

        let rem = n - lead;
        if rem > 0 {
            let base_slot = start_slot + lead;
            let base_tile = base_slot / TILE_DOCS;
            let rem_docs = &padded_docs[lead * padded_dim..];
            let tc_tail = &mut self.tile_codes[base_tile * code_stride..];
            let tz_tail = &mut self.tile_zps[base_tile * meta_stride..];
            let ts_tail = &mut self.tile_steps[base_tile * meta_stride..];
            let r_tail = &mut self.r_l2[base_slot..];
            let dh_tail = &mut self.d_hat_l2[base_slot..];
            let u_tail = &mut self.u_sq[base_slot..];
            let tile_doc_elems = TILE_DOCS * padded_dim;
            let n_rem_tiles = rem.div_ceil(TILE_DOCS);

            let quantize_tile = |c_u8: &mut Vec<u8>,
                                 z_loc: &mut Vec<i16>,
                                 s_loc: &mut Vec<u16>,
                                 doc_blk: &[i16],
                                 tc: &mut [i8],
                                 tz: &mut [i16],
                                 ts: &mut [u16],
                                 r_out: &mut [u32],
                                 dh_out: &mut [u32],
                                 u_out: &mut [u64]| {
                for lane in 0..r_out.len() {
                    let doc = &doc_blk[lane * padded_dim..(lane + 1) * padded_dim];
                    let (r, dh, u) = quantize_doc_i16(doc, n_blocks, c_u8, z_loc, s_loc);
                    r_out[lane] = r;
                    dh_out[lane] = dh;
                    u_out[lane] = u;
                    write_doc_to_tile(tc, tz, ts, n_blocks, 0, lane, c_u8, z_loc, s_loc);
                }
            };

            if rem >= BULK_PAR_MIN_DOCS
                && let Some(nw) = fan_out(threads)
            {
                let min_len = n_rem_tiles.div_ceil(nw * 4).max(1);
                rem_docs
                    .par_chunks(tile_doc_elems)
                    .zip(tc_tail.par_chunks_mut(code_stride))
                    .zip(tz_tail.par_chunks_mut(meta_stride))
                    .zip(ts_tail.par_chunks_mut(meta_stride))
                    .zip(r_tail.par_chunks_mut(TILE_DOCS))
                    .zip(dh_tail.par_chunks_mut(TILE_DOCS))
                    .zip(u_tail.par_chunks_mut(TILE_DOCS))
                    .with_min_len(min_len)
                    .for_each_init(
                        || {
                            (
                                vec![0u8; padded_dim],
                                vec![0i16; n_blocks],
                                vec![0u16; n_blocks],
                            )
                        },
                        |(c_u8, z_loc, s_loc),
                         ((((((doc_blk, tc), tz), ts), r_out), dh_out), u_out)| {
                            quantize_tile(
                                c_u8, z_loc, s_loc, doc_blk, tc, tz, ts, r_out, dh_out, u_out,
                            );
                        },
                    );
            } else {
                let mut c_u8 = vec![0u8; padded_dim];
                let mut z_loc = vec![0i16; n_blocks];
                let mut s_loc = vec![0u16; n_blocks];
                for ((((((doc_blk, tc), tz), ts), r_out), dh_out), u_out) in rem_docs
                    .chunks(tile_doc_elems)
                    .zip(tc_tail.chunks_mut(code_stride))
                    .zip(tz_tail.chunks_mut(meta_stride))
                    .zip(ts_tail.chunks_mut(meta_stride))
                    .zip(r_tail.chunks_mut(TILE_DOCS))
                    .zip(dh_tail.chunks_mut(TILE_DOCS))
                    .zip(u_tail.chunks_mut(TILE_DOCS))
                {
                    quantize_tile(
                        &mut c_u8, &mut z_loc, &mut s_loc, doc_blk, tc, tz, ts, r_out, dh_out,
                        u_out,
                    );
                }
            }
        }

        if let Some(m) = self.max_rd.get_mut() {
            for i in start_slot..new_n_docs {
                m.0 = m.0.max(self.r_l2[i]);
                m.1 = m.1.max(self.d_hat_l2[i]);
            }
        }

        match &mut self.exact {
            ExactStore::Memory(buf) => buf.extend_from_slice(padded_docs),
            ExactStore::MmapPlusDelta { delta_i16, .. } => delta_i16.extend_from_slice(padded_docs),
            ExactStore::Mmap { .. } => {
                let old = std::mem::replace(&mut self.exact, ExactStore::Memory(Vec::new()));
                let ExactStore::Mmap { mmap, path } = old else {
                    unreachable!()
                };
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: mmap,
                    base_path: path,
                    base_docs: start_slot,
                    delta_i16: padded_docs.to_vec(),
                };
            }
        }
        self.n_docs = new_n_docs;
        start_slot
    }

    /// The quantized rows `live_slots` of `parts` laid end to end (part `i` holds global slots
    /// `bases[i]..bases[i] + parts[i].len()`), copied lane by lane: quantization parameters
    /// are per row, so no row is re-quantized. Pre: one `padded_dim`, `bases[0] == 0` and
    /// contiguous, `live_slots` ascending and below the total length.
    fn gather_quantized(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        threads: Threads,
    ) -> CompactedTiles {
        let n_live = live_slots.len();
        let n_tiles = n_live.div_ceil(TILE_DOCS);
        let n_blocks = parts[0].n_blocks;
        let code_stride = n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = n_blocks * TILE_DOCS;
        let mut tile_codes = huge_vec(n_tiles * code_stride, 0i8);
        let mut tile_zps = huge_vec(n_tiles * meta_stride, 0i16);
        let mut tile_steps = huge_vec(n_tiles * meta_stride, 1u16);
        let mut r_l2 = vec![0u32; n_live];
        let mut d_hat_l2 = vec![0u32; n_live];
        let mut u_sq = vec![0u64; n_live];

        let compact_tile = |old_chunk: &[usize],
                            dst_tc: &mut [i8],
                            dst_tz: &mut [i16],
                            dst_ts: &mut [u16],
                            dst_r: &mut [u32],
                            dst_dh: &mut [u32],
                            dst_u: &mut [u64]| {
            let (src, first) = locate(parts, bases, old_chunk[0]);
            let aligned_run = old_chunk.len() == TILE_DOCS
                && first.is_multiple_of(TILE_DOCS)
                && first + TILE_DOCS <= src.n_docs
                && old_chunk.windows(2).all(|w| w[1] == w[0] + 1);
            if aligned_run {
                let old_tile = first / TILE_DOCS;
                dst_tc.copy_from_slice(
                    &src.tile_codes[old_tile * code_stride..(old_tile + 1) * code_stride],
                );
                dst_tz.copy_from_slice(
                    &src.tile_zps[old_tile * meta_stride..(old_tile + 1) * meta_stride],
                );
                dst_ts.copy_from_slice(
                    &src.tile_steps[old_tile * meta_stride..(old_tile + 1) * meta_stride],
                );
                dst_r.copy_from_slice(&src.r_l2[first..first + TILE_DOCS]);
                dst_dh.copy_from_slice(&src.d_hat_l2[first..first + TILE_DOCS]);
                dst_u.copy_from_slice(&src.u_sq[first..first + TILE_DOCS]);
                return;
            }
            for (new_lane, &old) in old_chunk.iter().enumerate() {
                let (src, old_slot) = locate(parts, bases, old);
                let old_tile = old_slot / TILE_DOCS;
                let old_lane = old_slot % TILE_DOCS;
                for b in 0..n_blocks {
                    let old_meta = (old_tile * n_blocks + b) * TILE_DOCS + old_lane;
                    let new_meta = b * TILE_DOCS + new_lane;
                    dst_tz[new_meta] = src.tile_zps[old_meta];
                    dst_ts[new_meta] = src.tile_steps[old_meta];
                    for g in 0..QUADS_PER_BLOCK {
                        let src_off = tile_code_offset(old_tile, n_blocks, b, old_lane, g);
                        let dst_off = tile_code_offset(0, n_blocks, b, new_lane, g);
                        dst_tc[dst_off..dst_off + 4]
                            .copy_from_slice(&src.tile_codes[src_off..src_off + 4]);
                    }
                }
                dst_r[new_lane] = src.r_l2[old_slot];
                dst_dh[new_lane] = src.d_hat_l2[old_slot];
                dst_u[new_lane] = src.u_sq[old_slot];
            }
        };

        if n_live >= BULK_PAR_MIN_DOCS
            && let Some(nw) = fan_out(threads)
        {
            let min_len = n_tiles.div_ceil(nw * 4).max(1);
            live_slots
                .par_chunks(TILE_DOCS)
                .zip(tile_codes.par_chunks_mut(code_stride))
                .zip(tile_zps.par_chunks_mut(meta_stride))
                .zip(tile_steps.par_chunks_mut(meta_stride))
                .zip(r_l2.par_chunks_mut(TILE_DOCS))
                .zip(d_hat_l2.par_chunks_mut(TILE_DOCS))
                .zip(u_sq.par_chunks_mut(TILE_DOCS))
                .with_min_len(min_len)
                .for_each(|((((((oc, tc), tz), ts), r), dh), u)| {
                    compact_tile(oc, tc, tz, ts, r, dh, u);
                });
        } else {
            for ((((((oc, tc), tz), ts), r), dh), u) in live_slots
                .chunks(TILE_DOCS)
                .zip(tile_codes.chunks_mut(code_stride))
                .zip(tile_zps.chunks_mut(meta_stride))
                .zip(tile_steps.chunks_mut(meta_stride))
                .zip(r_l2.chunks_mut(TILE_DOCS))
                .zip(d_hat_l2.chunks_mut(TILE_DOCS))
                .zip(u_sq.chunks_mut(TILE_DOCS))
            {
                compact_tile(oc, tc, tz, ts, r, dh, u);
            }
        }

        CompactedTiles {
            n_tiles,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            u_sq,
        }
    }

    /// Compact live slots into a new in-memory `VerifiedIndex` without re-quantizing.
    pub fn compact_in_memory(&self, live_slots: &[usize]) -> Result<Self> {
        Self::gather_in_memory(&[self], &[0], live_slots, None)
    }

    /// One in-memory index of the rows `live_slots` of `parts` (laid out as in
    /// [`Self::gather_quantized`]), without re-quantizing.
    pub(crate) fn gather_in_memory(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        threads: Threads,
    ) -> Result<Self> {
        let first = parts[0];
        let c = Self::gather_quantized(parts, bases, live_slots, threads);
        let mut exact_buf = Vec::with_capacity(live_slots.len() * first.padded_dim);
        let mut scratch = vec![0i16; first.padded_dim];
        for &slot in live_slots {
            let (src, s) = locate(parts, bases, slot);
            exact_buf.extend_from_slice(src.exact_doc_slice(s, &mut scratch));
        }
        Ok(Self {
            logical_dim: first.logical_dim,
            padded_dim: first.padded_dim,
            n_blocks: first.n_blocks,
            n_docs: live_slots.len(),
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(exact_buf),
        })
    }

    /// Stream-compact live slots directly into `out_dir` (`index.ufv` + `exact_i16.bin`) using
    /// `O(padded_dim)` exact-vector scratch RAM and zero re-quantization.
    pub fn compact_streaming_to_dir(
        &self,
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
    ) -> Result<Self> {
        Self::gather_to_dir(&[self], &[0], live_slots, out_dir, use_mmap, None)
    }

    /// Write the rows `live_slots` of `parts` (laid out as in [`Self::gather_quantized`]) to
    /// `out_dir` (`index.ufv` + `exact_i16.bin`, each by temp file + `sync_all` + rename) with
    /// `O(padded_dim)` exact-row scratch and no re-quantization.
    pub(crate) fn write_gathered(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
        threads: Threads,
    ) -> Result<CompactedTiles> {
        let first = parts[0];
        fs::create_dir_all(out_dir)?;
        let c = Self::gather_quantized(parts, bases, live_slots, threads);
        write_ufv3_file(
            &out_dir.join("index.ufv"),
            first.logical_dim,
            first.padded_dim,
            live_slots.len(),
            &c.tile_codes,
            &c.tile_zps,
            &c.tile_steps,
            &c.r_l2,
            &c.d_hat_l2,
            &c.u_sq,
        )?;
        let exact_path = out_dir.join("exact_i16.bin");
        let exact_tmp = temp_sibling_path(&exact_path);
        {
            let ef = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&exact_tmp)?;
            let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
            let mut scratch = vec![0i16; first.padded_dim];
            for &slot in live_slots {
                let (src, s) = locate(parts, bases, slot);
                ufv::write_le_slice(&mut ew, src.exact_doc_slice(s, &mut scratch))?;
            }
            ew.flush()?;
            crate::durable::sync_all(&ew.into_inner().expect("flushed BufWriter"))?;
        }
        fs::rename(&exact_tmp, &exact_path)?;
        Ok(c)
    }

    /// [`Self::write_gathered`], then the written index, its exact rows mapped when `use_mmap`.
    pub(crate) fn gather_to_dir(
        parts: &[&Self],
        bases: &[usize],
        live_slots: &[usize],
        out_dir: &Path,
        use_mmap: bool,
        threads: Threads,
    ) -> Result<Self> {
        let first = parts[0];
        let n_live = live_slots.len();
        let c = Self::write_gathered(parts, bases, live_slots, out_dir, threads)?;
        let expected_exact_bytes = n_live * first.padded_dim * 2;
        let exact = open_exact_file(
            out_dir.join("exact_i16.bin"),
            n_live,
            expected_exact_bytes,
            use_mmap,
        )?;
        Ok(Self {
            logical_dim: first.logical_dim,
            padded_dim: first.padded_dim,
            n_blocks: first.n_blocks,
            n_docs: n_live,
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            exact,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.logical_dim
    }

    #[must_use]
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.n_docs
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.n_docs == 0
    }

    /// Resident RAM bytes used by the compressed quantized index (`tile_codes + tile_zps + tile_steps + r_l2 + d_hat_l2 + u_sq`).
    #[must_use]
    pub fn quantized_ram_bytes(&self) -> usize {
        self.tile_codes.len()
            + self.tile_zps.len() * 2
            + self.tile_steps.len() * 2
            + self.r_l2.len() * 4
            + self.d_hat_l2.len() * 4
            + self.u_sq.len() * 8
    }

    /// Size of the exact `i16` fallback store (on disk if `mmap`, in RAM if `Memory`).
    #[must_use]
    pub fn exact_store_bytes(&self) -> usize {
        self.exact.byte_len()
    }

    #[must_use]
    pub fn is_mmap_backed(&self) -> bool {
        self.exact.is_mmap()
    }

    #[inline]
    /// `(max r_l2, max d_hat_l2)` over all docs (cached; `push` keeps it current).
    pub(crate) fn max_rd(&self) -> (u32, u32) {
        *self.max_rd.get_or_init(|| {
            (
                self.r_l2.iter().copied().max().unwrap_or(0),
                self.d_hat_l2.iter().copied().max().unwrap_or(0),
            )
        })
    }

    /// Exact `||u_d||_2^2` of doc `doc_idx`'s reference `i16` row (persisted, no exact read).
    #[must_use]
    pub fn u_sq(&self, doc_idx: usize) -> u64 {
        self.u_sq[doc_idx]
    }

    pub(crate) fn exact_doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        self.exact.doc_slice(doc_idx, self.padded_dim, scratch)
    }

    /// Exact `INT16`-ref dot products for a batch of document indices (used for exact rescoring).
    pub fn rescore_exact_i16(
        &self,
        q_i16: &[i16],
        doc_indices: &[usize],
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut out = Vec::with_capacity(doc_indices.len());
        for &doc_idx in doc_indices {
            if doc_idx >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id: doc_idx,
                    n_docs: self.n_docs,
                });
            }
            out.push((
                doc_idx,
                self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
            ));
        }
        Ok(out)
    }

    /// Validate that every `id` in `allowed_ids` is `< self.n_docs` and appears at most once.
    fn validate_allowed_ids(&self, allowed_ids: &[usize]) -> Result<()> {
        // Fast path: strictly increasing ids below `n_docs` are in range and duplicate-free (one
        // sequential pass; filters from a bitmap or `np.flatnonzero` are sorted). The bitmap
        // check below costs ~1.7 ms at m = 1M.
        if allowed_ids.windows(2).all(|w| w[0] < w[1])
            && allowed_ids.last().is_none_or(|&last| last < self.n_docs)
        {
            return Ok(());
        }
        let words = self.n_docs.div_ceil(64);
        let mut seen = vec![0u64; words];
        for &id in allowed_ids {
            if id >= self.n_docs {
                return Err(UltrafineError::OutOfBoundsId {
                    id,
                    n_docs: self.n_docs,
                });
            }
            let word = id >> 6;
            let bit = 1u64 << (id & 63);
            if (seen[word] & bit) != 0 {
                return Err(UltrafineError::DuplicateAllowedId { id });
            }
            seen[word] |= bit;
        }
        Ok(())
    }

    fn pad_i16_query(&self, q_i16: &[i16]) -> Result<Vec<i16>> {
        if q_i16.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: q_i16.len(),
            });
        }
        let mut padded = vec![0i16; self.padded_dim];
        padded[..self.logical_dim].copy_from_slice(q_i16);
        Ok(padded)
    }

    fn pad_f32_query(&self, query_f32: &[f32]) -> Result<Vec<i16>> {
        if query_f32.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f32.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f32_to_i16_padded(query_f32, &mut q_i16)?;
        Ok(q_i16)
    }

    fn pad_f64_query(&self, query_f64: &[f64]) -> Result<Vec<i16>> {
        if query_f64.len() != self.logical_dim {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: query_f64.len(),
            });
        }
        let mut q_i16 = vec![0i16; self.padded_dim];
        quantize_f64_to_i16_padded(query_f64, &mut q_i16)?;
        Ok(q_i16)
    }

    /// Compute the exact-`q_i16` `(val, err)` tracked score for `doc_idx` in `UFV3` tiles.
    #[inline]
    pub(crate) fn score_doc_i16_tracked(
        &self,
        doc_idx: usize,
        q_padded: &[i16],
        prepared: &PreparedQuery,
    ) -> (i64, u64) {
        let tile = doc_idx / TILE_DOCS;
        let lane = doc_idx % TILE_DOCS;
        let code_stride = self.n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = self.n_blocks * TILE_DOCS;
        let tc = &self.tile_codes[tile * code_stride..(tile + 1) * code_stride];
        let tz = &self.tile_zps[tile * meta_stride..(tile + 1) * meta_stride];
        let ts = &self.tile_steps[tile * meta_stride..(tile + 1) * meta_stride];
        let val = score_doc_in_tile_i16(
            self.n_blocks,
            tc,
            tz,
            ts,
            lane,
            q_padded,
            &prepared.q_sums_i16,
        );
        let err = prepared.q_l2 * (self.r_l2[doc_idx] as u64);
        (val, err)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn score_candidates_into(
        &self,
        tier: SimdTier,
        prepared: &PreparedQuery,
        allowed_ids: Option<&[usize]>,
        base: usize,
        count: usize,
        out: &mut [(i64, u64)],
    ) {
        match allowed_ids {
            None => {
                debug_assert!(base.is_multiple_of(TILE_DOCS));
                let start_tile = base / TILE_DOCS;
                let n_tiles = count.div_ceil(TILE_DOCS);
                score_tiles_tracked_with_tier(
                    tier,
                    start_tile,
                    n_tiles,
                    count,
                    self.n_blocks,
                    &self.tile_codes,
                    &self.tile_zps,
                    &self.tile_steps,
                    &self.r_l2,
                    &self.d_hat_l2,
                    &prepared.q_i8,
                    &prepared.q_quads,
                    &prepared.q_scales,
                    &prepared.qhat_sums,
                    &prepared.bias_128,
                    prepared.q_l2,
                    prepared.q_res_l2,
                    out,
                );
            }
            Some(ids) => {
                score_filtered_tracked_with_tier(
                    tier,
                    ids,
                    base,
                    count,
                    self.n_blocks,
                    &self.tile_codes,
                    &self.tile_zps,
                    &self.tile_steps,
                    &self.r_l2,
                    &self.d_hat_l2,
                    &prepared.q_i8,
                    &prepared.q_quads,
                    &prepared.q_scales,
                    &prepared.qhat_sums,
                    &prepared.bias_128,
                    prepared.q_l2,
                    prepared.q_res_l2,
                    out,
                );
            }
        }
    }

    /// Compute all Stage-1 `(val, err)` scores for an exact `i16` query (used for Lean differential tests).
    pub fn tracked_scores_i16(&self, q_i16: &[i16]) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let prepared = self.prepare_query(&q_padded);
        let mut out = vec![(0i64, 0u64); self.n_docs];
        self.score_candidates_into(
            SimdTier::detect(),
            &prepared,
            None,
            0,
            self.n_docs,
            &mut out,
        );
        Ok(out)
    }

    /// Compute Stage-1 `(val, err)` scores strictly on `allowed_ids` (used for Lean differential tests).
    pub fn tracked_scores_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
    ) -> Result<Vec<(i64, u64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let prepared = self.prepare_query(&q_padded);
        let mut out = vec![(0i64, 0u64); allowed_ids.len()];
        self.score_candidates_into(
            SimdTier::detect(),
            &prepared,
            Some(allowed_ids),
            0,
            allowed_ids.len(),
            &mut out,
        );
        Ok(out)
    }

    #[inline]
    pub(crate) fn prepare_query(&self, q_padded: &[i16]) -> PreparedQuery {
        let mut q_sums_i16 = vec![0i32; self.n_blocks];
        let mut q_i8 = vec![0i8; self.padded_dim];
        let mut q_quads = Vec::with_capacity(self.n_blocks * QUADS_PER_BLOCK);
        let mut q_scales = vec![1i32; self.n_blocks];
        let mut qhat_sums = vec![0i32; self.n_blocks];
        let mut bias_128 = vec![0i32; self.n_blocks];
        let mut q_sq: u64 = 0;
        let mut q_res_sq: u64 = 0;

        for b in 0..self.n_blocks {
            let off = b * BLOCK_SIZE;
            let q_blk = &q_padded[off..off + BLOCK_SIZE];
            let mut s_i16: i32 = 0;
            let mut max_abs: i32 = 0;
            for &v in q_blk {
                let vi = v as i32;
                s_i16 += vi;
                let vl = vi as i64;
                q_sq += (vl * vl) as u64;
                let a = vi.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            q_sums_i16[b] = s_i16;

            let q_scale = ((max_abs + 126) / 127).max(1);
            let half = q_scale / 2;
            q_scales[b] = q_scale;

            let mut qs_sum: i32 = 0;
            let qi8_blk = &mut q_i8[off..off + BLOCK_SIZE];
            for (dst, &v) in qi8_blk.iter_mut().zip(q_blk.iter()) {
                let x = v as i32;
                let qs = if x >= 0 {
                    (x + half) / q_scale
                } else {
                    -((-x + half) / q_scale)
                };
                debug_assert!((-127..=127).contains(&qs));
                *dst = qs as i8;
                qs_sum += qs;
                let r = (x - qs * q_scale) as i64;
                q_res_sq += (r * r) as u64;
            }
            qhat_sums[b] = q_scale * qs_sum;
            bias_128[b] = 128 * qs_sum;

            for g in 0..QUADS_PER_BLOCK {
                let g_off = g * 4;
                let bytes = [
                    qi8_blk[g_off] as u8,
                    qi8_blk[g_off + 1] as u8,
                    qi8_blk[g_off + 2] as u8,
                    qi8_blk[g_off + 3] as u8,
                ];
                q_quads.push(i32::from_ne_bytes(bytes));
            }
        }

        PreparedQuery {
            q_sums_i16,
            q_i8,
            q_quads,
            q_scales,
            qhat_sums,
            bias_128,
            q_l2: ceilsqrt_u64(q_sq),
            q_res_l2: ceilsqrt_u64(q_res_sq),
        }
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

    /// Certified 100%-exact Top-k search from an `f32` query vector.
    pub fn search_f32(
        &self,
        query_f32: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// Certified 100%-exact Top-k search from an `f64` query vector.
    pub fn search_f64(
        &self,
        query_f64: &[f64],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// [`Self::search_f32`] that also reports wall time per pass (benchmarking aid; the result
    /// is identical to `search_f32`).
    pub fn search_f32_timed(
        &self,
        query_f32: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<(SearchResult, PassTimings)> {
        let t0 = Instant::now();
        let q_padded = self.pad_f32_query(query_f32)?;
        let mut t = PassTimings::default();
        let res = self.search_indexed_i16_timed(
            &q_padded,
            ScanMask::All,
            k,
            threads,
            Some((&mut t, t0)),
            &Identity,
            0,
            &BySlot,
        );
        t.total_ns = elapsed_ns(t0);
        Ok((res, t))
    }

    /// Core certified Top-k search shared across full-corpus and subset-filtered scans.
    fn search_indexed_i16(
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
    fn search_indexed_i16_timed<S: MapSpec, T: TieOrder>(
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
            return SearchResult {
                indices: Vec::new(),
                scores: Vec::new(),
                raw_scores_i64: Vec::new(),
                cert: SearchCertificate {
                    k,
                    total_docs: m,
                    sure_winners_count: 0,
                    boundary_rescore_count: 0,
                    exact_reads_performed: 0,
                    pruned_count: m,
                    boundary_empty: true,
                    tau: 0,
                    sigma: 0,
                    ties_beyond_k: 0,
                },
            };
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

    /// Stage 1: stream every candidate of every segment's tracked score into one certified
    /// partition (single query, `maps[0]` of each segment). Chunks of all segments share one
    /// pruning cutoff (D-076); positions are global (`pos_base + local position`).
    fn scan_segments<M: ScoreMap>(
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
        let acc = if let Some(chunk_size) = scan_chunk_size(threads, scan_len) {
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

    /// Stage 1.5 (in-RAM `i16` refine) and Stage 2 (exact reads) for query `qi`'s partition over
    /// `segs` (`maps[qi]` of each). Returned indices are global docs; ties order by global doc.
    #[allow(clippy::too_many_arguments)]
    fn finish_segments<M: ScoreMap, T: TieOrder>(
        q_padded: &[i16],
        prepared: &PreparedQuery,
        segs: &[Seg<'_, M>],
        qi: usize,
        eff_k: usize,
        m: usize,
        part: StreamingPartition,
        mut timing: Option<(&mut PassTimings, Instant)>,
        tie: &T,
    ) -> SearchResult {
        let mut mark = |field: fn(&mut PassTimings) -> &mut u64| {
            if let Some((t, last)) = timing.as_mut() {
                let now = Instant::now();
                *field(t) = now.duration_since(*last).as_nanos() as u64;
                *last = now;
            }
        };
        let padded_dim = segs[0].index.padded_dim;
        // `(segment, local doc)` of a global scan position.
        let resolve = |pos: usize| -> (usize, usize) {
            let si = segs.partition_point(|s| s.pos_base <= pos) - 1;
            (si, segs[si].doc_at(pos - segs[si].pos_base))
        };
        let StreamingPartition {
            mut sure_winners,
            mut boundary,
            mut tau,
            mut sigma,
            mut pruned_count,
        } = part;

        // Stage-1.5: In-RAM exact-`q_i16` refinement when Stage-1 `q_i8` leaves > 64 boundary docs.
        if boundary.len() > STAGE15_REFINE_THRESHOLD {
            let mut survivors_pos = Vec::with_capacity(sure_winners.len() + boundary.len());
            for &(pos, _) in &sure_winners {
                survivors_pos.push(pos);
            }
            survivors_pos.extend_from_slice(&boundary);

            let mut refined: Vec<(i64, u64)> = Vec::with_capacity(survivors_pos.len());
            for &pos in &survivors_pos {
                let (si, doc) = resolve(pos);
                let seg = &segs[si];
                let (v, e) = seg.index.score_doc_i16_tracked(doc, q_padded, prepared);
                refined.push(seg.maps[qi].stage(doc, v, e));
            }

            let part2 = certify_topk_scores(eff_k, &refined);
            sure_winners = part2
                .sure_winners
                .into_iter()
                .map(|ri| (survivors_pos[ri], refined[ri].0))
                .collect();
            boundary = part2
                .boundary
                .into_iter()
                .map(|ri| survivors_pos[ri])
                .collect();
            pruned_count += part2.pruned_count;
            tau = part2.tau;
            sigma = part2.sigma;
        }
        mark(|t| &mut t.refine_ns);

        let mut exact_reads = 0usize;

        // Read the exact INT16 rows in ascending global doc order (segments are in doc order):
        // monotone forward I/O for the mmap (readahead / NVMe queues / prefetchers). The ranking
        // below is by (score, doc), so the read order cannot change any result. Equal keys are
        // ordered by `tie`.
        let located = |pos: usize| {
            let (si, doc) = resolve(pos);
            (segs[si].doc_base + doc, si, doc)
        };
        let mut boundary_docs: Vec<(usize, usize, usize)> =
            boundary.iter().map(|&pos| located(pos)).collect();
        boundary_docs.sort_unstable();
        let mut winner_docs: Vec<(usize, usize, usize)> =
            sure_winners.iter().map(|&(pos, _)| located(pos)).collect();
        winner_docs.sort_unstable();
        // Every exact row in read order; page-ins are hinted a rolling window ahead of the reads
        // so a degenerate many-survivor query never issues thousands of hints up front.
        let read_order: Vec<(usize, usize, usize)> =
            boundary_docs.iter().chain(&winner_docs).copied().collect();
        let mut hinted = 0usize;
        let mut hint_ahead = |read_idx: usize| {
            if read_idx + PREFETCH_WINDOW / 2 >= hinted && hinted < read_order.len() {
                let upto = (read_idx + PREFETCH_WINDOW).min(read_order.len());
                let mut run = hinted;
                while run < upto {
                    let si = read_order[run].1;
                    let len = read_order[run..upto]
                        .iter()
                        .take_while(|r| r.1 == si)
                        .count();
                    let exact = &segs[si].index.exact;
                    if exact.is_mmap() {
                        let docs: Vec<usize> =
                            read_order[run..run + len].iter().map(|r| r.2).collect();
                        exact.prefetch_rows(&docs, padded_dim);
                    }
                    run += len;
                }
                hinted = upto;
            }
        };
        // `(global doc, dot, key)`: ranked by the exact key, reported by the dot.
        let keyed = |(gdoc, si, doc): (usize, usize, usize)| {
            let seg = &segs[si];
            let dot = seg.index.exact.dot_i16(doc, padded_dim, q_padded);
            (gdoc, dot, seg.maps[qi].exact(doc, dot))
        };
        let by_key = |a: &(usize, i64, i128), b: &(usize, i64, i128)| {
            b.2.cmp(&a.2).then_with(|| tie.tie_cmp(a.0, b.0))
        };
        let mut boundary_scored: Vec<(usize, i64, i128)> = Vec::with_capacity(boundary_docs.len());
        for (i, &d) in boundary_docs.iter().enumerate() {
            hint_ahead(i);
            boundary_scored.push(keyed(d));
            exact_reads += 1;
        }
        boundary_scored.sort_unstable_by(by_key);

        let need = eff_k.saturating_sub(sure_winners.len());
        let mut final_pairs: Vec<(usize, i64, i128)> = Vec::with_capacity(eff_k);

        // Sure winners are read exactly too, so every returned score is exact.
        let nb = boundary_docs.len();
        for (i, &d) in winner_docs.iter().enumerate() {
            hint_ahead(nb + i);
            final_pairs.push(keyed(d));
            exact_reads += 1;
        }
        final_pairs.extend(boundary_scored.iter().take(need).copied());
        final_pairs.sort_unstable_by(by_key);

        // The rest of the `k`-th key's tie class. A pruned doc has `k` keys strictly above
        // it and a sure winner at `key_k` makes the class fit inside the top `k` (Lean
        // `tie_class_survives` / `tie_class_complete`), so the class beyond the cut is exactly
        // the equal-key prefix of the boundary after `need`, already read and in tie order.
        let mut ties_beyond_k = 0usize;
        if eff_k > 0 && final_pairs.len() == eff_k {
            let key_k = final_pairs[eff_k - 1].2;
            let rest = boundary_scored.get(need..).unwrap_or(&[]);
            let run = rest.iter().take_while(|p| p.2 == key_k).count();
            let take = match tie.policy() {
                TiePolicy::Cut => 0,
                TiePolicy::IncludeAll => run,
                TiePolicy::IncludeUpTo(cap) => run.min(cap.saturating_sub(eff_k)),
            };
            final_pairs.extend_from_slice(&rest[..take]);
            ties_beyond_k = run - take;
        }
        mark(|t| &mut t.exact_ns);

        let inv_scale_sq = 1.0f64 / ((S_REF as f64) * (S_REF as f64));
        let indices: Vec<usize> = final_pairs.iter().map(|&(i, _, _)| i).collect();
        let raw_scores_i64: Vec<i64> = final_pairs.iter().map(|&(_, s, _)| s).collect();
        let scores: Vec<f32> = raw_scores_i64
            .iter()
            .map(|&s| (s as f64 * inv_scale_sq) as f32)
            .collect();

        let cert = SearchCertificate {
            k: eff_k,
            total_docs: m,
            sure_winners_count: sure_winners.len(),
            boundary_rescore_count: boundary.len(),
            exact_reads_performed: exact_reads,
            pruned_count,
            boundary_empty: boundary.is_empty(),
            tau,
            sigma,
            ties_beyond_k,
        };

        SearchResult {
            indices,
            scores,
            raw_scores_i64,
            cert,
        }
    }

    /// Batched certified search: `queries` holds `Q` row-major `f32` queries of `dim()` values.
    /// Pass 1 scores up to [`crate::simd::MAX_BATCH_Q`] queries per read of each code tile; each
    /// result (ids, score bits, certificate) is identical to [`Self::search_f32`] on that query.
    pub fn search_batch_f32(
        &self,
        queries: &[f32],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_f32_batch(queries)?;
        Ok(self.search_batch_indexed_i16(&padded, None, k, threads))
    }

    /// [`Self::search_batch_f32`] restricted to `allowed_ids` (shared by every query); identical to
    /// [`Self::search_filtered_f32`] per query.
    pub fn search_batch_filtered_f32(
        &self,
        queries: &[f32],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_f32_batch(queries)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_batch_indexed_i16(&padded, Some(allowed_ids), k, threads))
    }

    fn pad_f32_batch(&self, queries: &[f32]) -> Result<Vec<Vec<i16>>> {
        if self.logical_dim == 0 || !queries.len().is_multiple_of(self.logical_dim) {
            return Err(UltrafineError::DimMismatch {
                expected: self.logical_dim,
                got: queries.len(),
            });
        }
        queries
            .chunks_exact(self.logical_dim)
            .map(|q| self.pad_f32_query(q))
            .collect()
    }

    fn search_batch_indexed_i16(
        &self,
        queries: &[Vec<i16>],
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
        queries: &[Vec<i16>],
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

    /// Stage 1 for many queries over `segs` (`maps[i]` of each segment for query `i`): the
    /// same chunking as [`Self::scan_segments`], but each
    /// `STREAM_BATCH_DOCS` slice of candidates is scored for every query while its codes are
    /// cache-resident. Unfiltered slices use the batch tile kernel (kernel groups of
    /// `MAX_BATCH_Q`); filtered slices (`allowed_ids`) run the single-query filtered kernel per
    /// query on the shared slice, so later queries gather the same codes from cache.
    #[allow(clippy::too_many_arguments)]
    fn scan_segments_batch<M: ScoreMap>(
        segs: &[Seg<'_, M>],
        prepared: &[PreparedQuery],
        tier: SimdTier,
        eff_k: usize,
        m: usize,
        threads: Threads,
    ) -> Vec<StreamingPartition> {
        use crate::simd::{BatchQuery, BatchQueryPack, MAX_BATCH_Q};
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
        // D-075: one cutoff per query shared by the fold pieces; `None` when the scan is serial.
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
                    for (gi, group) in groups.iter().enumerate() {
                        let g0 = gi * MAX_BATCH_Q;
                        let g = group.len();
                        let [b0, b1, b2, b3, b4, b5, b6, b7] = &mut *bufs;
                        let mut outs: [&mut [(i64, u64)]; MAX_BATCH_Q] = [
                            &mut b0[..count],
                            &mut b1[..count],
                            &mut b2[..count],
                            &mut b3[..count],
                            &mut b4[..count],
                            &mut b5[..count],
                            &mut b6[..count],
                            &mut b7[..count],
                        ];
                        group.score_tiles_tracked(
                            doc0 / TILE_DOCS,
                            count.div_ceil(TILE_DOCS),
                            count,
                            &ix.tile_codes,
                            &ix.tile_zps,
                            &ix.tile_steps,
                            &ix.r_l2,
                            &ix.d_hat_l2,
                            &mut outs[..g],
                        );
                        for ((acc, buf), map) in accs[g0..g0 + g]
                            .iter_mut()
                            .zip(&bufs[..g])
                            .zip(&maps[g0..g0 + g])
                        {
                            for (pp, &id) in (p..q).zip(&ids[p..q]) {
                                let (v, e) = buf[id - doc0];
                                let (v, e) = if M::IDENTITY {
                                    (v, e)
                                } else {
                                    map.stage(id, v, e)
                                };
                                acc.push(base + pp, v, e);
                            }
                        }
                    }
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
                        for (gi, group) in groups.iter().enumerate() {
                            let g0 = gi * MAX_BATCH_Q;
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
                                &ix.tile_codes,
                                &ix.tile_zps,
                                &ix.tile_steps,
                                &ix.r_l2,
                                &ix.d_hat_l2,
                                &mut outs[..g],
                            );
                            for ((acc, buf), map) in accs[g0..g0 + g]
                                .iter_mut()
                                .zip(&bufs[..g])
                                .zip(&maps[g0..g0 + g])
                            {
                                for (pp, &id) in (p..q).zip(&ids[p..q]) {
                                    let (v, e) = buf[id - doc0];
                                    let (v, e) = if M::IDENTITY {
                                        (v, e)
                                    } else {
                                        map.stage(id, v, e)
                                    };
                                    acc.push(base + pp, v, e);
                                }
                            }
                        }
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
                            for (j, &(v, e)) in buf.iter().enumerate() {
                                let (v, e) = if M::IDENTITY {
                                    (v, e)
                                } else {
                                    map.stage(ids[p + j], v, e)
                                };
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
                        for (gi, group) in groups.iter().enumerate() {
                            let g0 = gi * MAX_BATCH_Q;
                            let g = group.len();
                            let [b0, b1, b2, b3, b4, b5, b6, b7] = &mut *bufs;
                            let mut outs: [&mut [(i64, u64)]; MAX_BATCH_Q] = [
                                &mut b0[..n_pack],
                                &mut b1[..n_pack],
                                &mut b2[..n_pack],
                                &mut b3[..n_pack],
                                &mut b4[..n_pack],
                                &mut b5[..n_pack],
                                &mut b6[..n_pack],
                                &mut b7[..n_pack],
                            ];
                            group.score_tiles_tracked(
                                0,
                                1,
                                n_pack,
                                &sc.codes,
                                &sc.zps,
                                &sc.steps,
                                &sc.r_l2,
                                &sc.d_hat_l2,
                                &mut outs[..g],
                            );
                            for ((acc, buf), map) in accs[g0..g0 + g]
                                .iter_mut()
                                .zip(&bufs[..g])
                                .zip(&maps[g0..g0 + g])
                            {
                                for (j, &id) in ids[p..p + n_pack].iter().enumerate() {
                                    let (v, e) = buf[j];
                                    let (v, e) = if M::IDENTITY {
                                        (v, e)
                                    } else {
                                        map.stage(id, v, e)
                                    };
                                    acc.push(base + p + j, v, e);
                                }
                            }
                        }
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
                for (gi, group) in groups.iter().enumerate() {
                    let g0 = gi * MAX_BATCH_Q;
                    let g = group.len();
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = &mut *bufs;
                    let mut outs: [&mut [(i64, u64)]; MAX_BATCH_Q] = [
                        &mut b0[..count],
                        &mut b1[..count],
                        &mut b2[..count],
                        &mut b3[..count],
                        &mut b4[..count],
                        &mut b5[..count],
                        &mut b6[..count],
                        &mut b7[..count],
                    ];
                    group.score_tiles_tracked(
                        pos / TILE_DOCS,
                        count.div_ceil(TILE_DOCS),
                        count,
                        &ix.tile_codes,
                        &ix.tile_zps,
                        &ix.tile_steps,
                        &ix.r_l2,
                        &ix.d_hat_l2,
                        &mut outs[..g],
                    );
                    for ((acc, buf), map) in accs[g0..g0 + g]
                        .iter_mut()
                        .zip(&bufs[..g])
                        .zip(&maps[g0..g0 + g])
                    {
                        if let Some(dead) = dead_slice {
                            map.push_range_masked(acc, base + pos, pos, dead, &buf[..count]);
                        } else {
                            // Unfiltered: position == doc.
                            map.push_range(acc, base + pos, |j| pos + j, &buf[..count]);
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

    /// Certified 100%-exact Top-k search from an exact `i16` query vector (`len == logical_dim`).
    pub fn search_i16(&self, q_i16: &[i16], k: usize, threads: Threads) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, threads))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f32` query vector.
    pub fn search_filtered_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f64` query vector.
    pub fn search_filtered_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an exact `i16` query.
    pub fn search_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, threads))
    }

    /// Certified 100%-exact Top-k search restricted to a boolean mask `[n_docs]`.
    pub fn search_filtered_mask_f32(
        &self,
        query_f32: &[f32],
        allowed_mask: &[bool],
        k: usize,
        threads: Threads,
    ) -> Result<SearchResult> {
        if allowed_mask.len() != self.n_docs {
            return Err(UltrafineError::MaskLengthMismatch {
                expected: self.n_docs,
                got: allowed_mask.len(),
            });
        }
        let q_padded = self.pad_f32_query(query_f32)?;
        let allowed_ids: Vec<usize> = allowed_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| if keep { Some(i) } else { None })
            .collect();
        Ok(self.search_indexed_i16(&q_padded, Some(&allowed_ids), k, threads))
    }

    /// Maximal Marginal Relevance (MMR) search over `fetch_k` exact `i16`-rescored candidates.
    pub fn search_mmr_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        if let Some(ids) = allowed_ids {
            self.validate_allowed_ids(ids)?;
        }
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            fetch_k,
            lambda_mult,
            threads,
            &BySlot,
        )
    }

    /// MMR search from `f64` query vector.
    pub fn search_mmr_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        if let Some(ids) = allowed_ids {
            self.validate_allowed_ids(ids)?;
        }
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            fetch_k,
            lambda_mult,
            threads,
            &BySlot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_mmr_padded_i16<T: TieOrder>(
        &self,
        q_padded: &[i16],
        mask: ScanMask<'_>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
        tie: &T,
    ) -> Result<SearchResult> {
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let eff_fetch = fetch_k.max(k);
        let base_res = self
            .search_indexed_i16_timed(q_padded, mask, eff_fetch, threads, None, &Identity, 0, tie);
        let mut scratch = vec![0i16; self.padded_dim];
        Ok(mmr_select(base_res, k, lambda_mult, |idx| {
            self.exact
                .doc_slice(idx, self.padded_dim, &mut scratch)
                .to_vec()
        }))
    }

    /// Exact brute-force `INT16`-ref search (ground-truth oracle for verification/benchmarking).
    pub fn exact_brute_force_i16(&self, q_i16: &[i16], k: usize) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        let mut all: Vec<(usize, i64)> = (0..self.n_docs)
            .map(|i| (i, self.exact.dot_i16(i, self.padded_dim, &q_padded)))
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(self.n_docs));
        Ok(all)
    }

    /// Exact brute-force `INT16`-ref search restricted to `allowed_ids`.
    pub fn exact_brute_force_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
    ) -> Result<Vec<(usize, i64)>> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        let mut all: Vec<(usize, i64)> = allowed_ids
            .iter()
            .map(|&doc_idx| {
                (
                    doc_idx,
                    self.exact.dot_i16(doc_idx, self.padded_dim, &q_padded),
                )
            })
            .collect();
        all.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        all.truncate(k.min(allowed_ids.len()));
        Ok(all)
    }
}

/// One part of a segmented search: an index, its candidates, its map spec, and the global doc
/// of its local doc 0. Parts are in ascending `doc_base` order with disjoint doc ranges, all of
/// one padded dimension.
pub(crate) struct Segment<'a, S> {
    pub(crate) index: &'a VerifiedIndex,
    pub(crate) mask: ScanMask<'a>,
    pub(crate) spec: &'a S,
    pub(crate) doc_base: usize,
}

/// A [`Segment`] as the scan sees it: one built map per query and where its scan positions
/// start in the shared position space.
pub(crate) struct Seg<'s, M> {
    index: &'s VerifiedIndex,
    mask: ScanMask<'s>,
    maps: &'s [M],
    pos_base: usize,
    doc_base: usize,
}

impl<M> Seg<'_, M> {
    #[inline]
    fn scan_len(&self) -> usize {
        self.mask.scan_len(self.index.n_docs)
    }

    /// Local doc at local scan position `pos`.
    #[inline]
    fn doc_at(&self, pos: usize) -> usize {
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
        pos += p.mask.scan_len(p.index.n_docs);
    }
    (bounds, m, pos_bases)
}

fn empty_result(k: usize, m: usize) -> SearchResult {
    SearchResult {
        indices: Vec::new(),
        scores: Vec::new(),
        raw_scores_i64: Vec::new(),
        cert: SearchCertificate {
            k,
            total_docs: m,
            sure_winners_count: 0,
            boundary_rescore_count: 0,
            exact_reads_performed: 0,
            pruned_count: m,
            boundary_empty: true,
            tau: 0,
            sigma: 0,
            ties_beyond_k: 0,
        },
    }
}

/// Certified exact top-`k` over the union of `parts` (non-empty): one query preparation, one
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
    queries: &[Vec<i16>],
    n_q: &[u64],
    k: usize,
    threads: Threads,
    tie: &T,
) -> Vec<SearchResult> {
    debug_assert!(queries.iter().all(|q| q.len() == parts[0].index.padded_dim));
    debug_assert_eq!(queries.len(), n_q.len());
    let (bounds, m, pos_bases) = seg_layout(parts);
    let single = |q: &Vec<i16>, n: u64| {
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
        && m * queries.len() >= FINISH_PAR_MIN_DOCS
        && let Some(n) = fan_out(threads)
    {
        let clustered_filter = match parts {
            [p] => p.mask.allowed_ids().is_some_and(|ids| {
                ids.len() >= 16
                    && ids[0] < ids[ids.len() / 2]
                    && ids[ids.len() / 2] < ids[ids.len() - 1]
                    && ids[ids.len() - 1] - ids[0] < ids.len() * 4
            }),
            _ => false,
        };
        let mut chunk = queries.len().div_ceil(n);
        if !clustered_filter {
            chunk = chunk.next_multiple_of(crate::simd::MAX_BATCH_Q);
        }
        let use_query_fanout = chunk < queries.len()
            && (clustered_filter
                || m < BATCH_SPLIT_MIN_DOCS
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
            &queries[i],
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
    let workers = (m >= FINISH_PAR_MIN_DOCS)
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
#[doc(hidden)]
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
    let padded = first.pad_f32_batch(queries)?;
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
    let n_q = vec![0u64; padded.len()];
    Ok(search_segments_batch(
        &parts, &padded, &n_q, k, threads, &BySlot,
    ))
}

/// Maximal-marginal-relevance re-rank of `base_res` (candidates in score order) to `k` hits;
/// `row(i)` is the padded exact row of hit index `i`. `lambda_mult` must be in `[0, 1]`.
pub(crate) fn mmr_select(
    base_res: SearchResult,
    k: usize,
    lambda_mult: f32,
    mut row: impl FnMut(usize) -> Vec<i16>,
) -> SearchResult {
    if k == 0 || base_res.indices.is_empty() {
        return SearchResult {
            indices: Vec::new(),
            scores: Vec::new(),
            raw_scores_i64: Vec::new(),
            cert: SearchCertificate {
                k: 0,
                ties_beyond_k: 0,
                ..base_res.cert
            },
        };
    }

    let m = base_res.indices.len();
    let out_k = k.min(m);
    let mut cand_vecs: Vec<Vec<i16>> = Vec::with_capacity(m);
    let mut cand_norms: Vec<f64> = Vec::with_capacity(m);
    for &idx in &base_res.indices {
        let v = row(idx);
        let norm_sq = dot_i16_i16(&v, &v) as f64;
        cand_norms.push(norm_sq.sqrt());
        cand_vecs.push(v);
    }

    let lam = lambda_mult as f64;
    let mut selected: Vec<usize> = Vec::with_capacity(out_k);
    let mut used = vec![false; m];
    selected.push(0);
    used[0] = true;

    let mut max_sim_to_sel = vec![f64::NEG_INFINITY; m];
    while selected.len() < out_k {
        let last_sel = *selected.last().unwrap();
        let mut best_pos: Option<usize> = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for pos in 0..m {
            if used[pos] {
                continue;
            }
            let denom = cand_norms[pos] * cand_norms[last_sel];
            let sim_last = if denom == 0.0 {
                0.0
            } else {
                (dot_i16_i16(&cand_vecs[pos], &cand_vecs[last_sel]) as f64) / denom
            };
            if sim_last > max_sim_to_sel[pos] {
                max_sim_to_sel[pos] = sim_last;
            }
            let q_sim = base_res.scores[pos] as f64;
            let mmr = lam * q_sim - (1.0 - lam) * max_sim_to_sel[pos];
            if best_pos.is_none() || mmr > best_mmr {
                best_mmr = mmr;
                best_pos = Some(pos);
            }
        }
        let p = best_pos.expect("unselected MMR candidate must exist");
        used[p] = true;
        selected.push(p);
    }

    let mut indices = Vec::with_capacity(out_k);
    let mut scores = Vec::with_capacity(out_k);
    let mut raw_scores_i64 = Vec::with_capacity(out_k);
    for &pos in &selected {
        indices.push(base_res.indices[pos]);
        scores.push(base_res.scores[pos]);
        raw_scores_i64.push(base_res.raw_scores_i64[pos]);
    }

    SearchResult {
        indices,
        scores,
        raw_scores_i64,
        cert: SearchCertificate {
            k: out_k,
            // MMR re-ranks with its own `k` and has no score cut.
            ties_beyond_k: 0,
            ..base_res.cert
        },
    }
}
