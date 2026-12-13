//! Core verified index, quantization, `mmap` exact-fallback store, and Top-k engine.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::error::{Result, UltrafineError};
pub use crate::quant::{
    quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded,
    validate_finite_f32, validate_finite_f64,
};
use crate::simd::{
    dot_i16_i16, dot_i16_le_bytes, score_doc_in_tile_i16, score_filtered_tracked_with_tier,
    score_tile_sdot_with_tier, score_tiles_tracked_with_tier, tile_code_offset, SimdTier,
    QUADS_PER_BLOCK, TILE_BLOCK_BYTES, TILE_DOCS,
};

mod basis;
mod certify;
mod exact;
mod levels;
mod metric;
mod ufv;

use basis::scaled_norm;
pub use basis::{Basis, BASIS_SHIFT};
pub use certify::{
    certify_topk_scores, partition_with_thresholds, SearchCertificate, TiePolicy, TopKPartition,
};
pub(crate) use certify::{BySlot, StreamingPartition, StreamingTopK, TieOrder};
use exact::open_exact_file;
pub use exact::ExactStore;
pub use metric::u_sq_bound;
pub(crate) use metric::{DocRec, HybridMapSpec, Identity, IntMapSpec, MapSpec, ScoreMap};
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

/// Measured progressive-level scan of one index, from [`VerifiedIndex::estimate_levels`]
/// (per query, one thread).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelEstimate {
    /// Tile-levels scored over all tile-levels (`1.0`: nothing pruned).
    pub work_fraction: f64,
    /// Query preparation with the rotation, microseconds.
    pub prep_us: f64,
    /// Progressive-level Stage-1 scan, microseconds.
    pub levels_us: f64,
    /// Flat Stage-1 scan of the same codes, microseconds (what the index costs without a basis,
    /// less the unrotated query preparation).
    pub flat_us: f64,
}

impl LevelEstimate {
    /// Predicted Stage-1 speedup of the basis: `flat / (prep + levels)`.
    #[must_use]
    pub fn speedup(&self) -> f64 {
        self.flat_us / (self.prep_us + self.levels_us)
    }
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
/// vector index.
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
    /// D-046 integer PCA basis of the Stage-1 codes (`None`: codes of the rows themselves).
    /// The exact rows are never rotated; only the INT8 filter and its error terms change.
    basis: Option<std::sync::Arc<Basis>>,
    /// Per-level norms for progressive pruning (only with a basis), `[tile][level][2][16]`:
    /// `ceil(||R_d,<e|| / 2^S)` (prefix residual) then `ceil(||h_d,>=e|| / 2^S)` (suffix).
    lvl_norms: Vec<u32>,
    /// `max ||u_d||^2` (cached): sizes the basis defect term `gamma_err`.
    max_u_sq: OnceLock<u64>,
}

/// Blocks per progressive level (64 dims).
pub(crate) const LEVEL_BLOCKS: usize = 2;
/// Tiles per window of the progressive-level scan (see `scan_levels_range`).
const LEVEL_WINDOW: usize = 8;
/// Padded dimension from which a parallel search splits the query rotation across threads.
const PAR_ROTATE_MIN_DIM: usize = 512;

/// Precomputed `i8` + `i16` query state for Stage-1 `SDOT` and Stage-1.5 exact-`q_i16` scoring.
pub(crate) struct PreparedQuery {
    pub(crate) q_sums_i16: Vec<i32>,
    pub(crate) q_i8: Vec<i8>,
    pub(crate) q_quads: Vec<i32>,
    pub(crate) q_scales: Vec<i32>,
    pub(crate) qhat_sums: Vec<i32>,
    pub(crate) bias_128: Vec<i32>,
    /// `ceil(||h_q|| / 2^S)` (`||q||` without a basis).
    pub(crate) q_l2: u64,
    /// `ceil(||h_q - 2^S q_hat|| / 2^S)` (`||q - q_hat||` without a basis).
    pub(crate) q_res_l2: u64,
    /// The `i16` query in code space (`round(h_q / 2^S)`; the query itself without a basis).
    pub(crate) g_q: Vec<i16>,
    /// `ceil(||h_q - 2^S g_q|| / 2^S)`: Stage-1.5 rounding term (0 without a basis).
    pub(crate) refine_res: u64,
    /// `ceil(gamma ||q|| max||u|| / 2^(2S))`: the basis defect (0 without a basis).
    pub(crate) gamma_err: u64,
    /// Per level `(q_res prefix, h_q prefix, h_q suffix)` norms (only with a basis).
    pub(crate) lvl: Vec<[u64; 3]>,
}

impl PreparedQuery {
    /// Upper bound on every Stage-1 / Stage-1.5 error for docs with `r_l2 <= max_r` and
    /// `d_hat_l2 <= max_dh`.
    pub(crate) fn err_bound(&self, max_r: u32, max_dh: u32) -> u128 {
        let (r, dh) = (u128::from(max_r), u128::from(max_dh));
        let scan = u128::from(self.q_res_l2) * dh + u128::from(self.q_l2) * r;
        let refine = u128::from(self.q_l2) * r + u128::from(self.refine_res) * dh;
        scan.max(refine) + u128::from(self.gamma_err)
    }
}

/// Reusable per-thread buffers for [`quantize_doc`].
/// Software prefetch of one cache line into L2 (advisory; no-op off aarch64 / x86_64).
#[inline(always)]
fn prefetch_read(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint; it never faults, even on an invalid address.
    unsafe {
        std::arch::asm!("prfm pldl2keep, [{x}]", x = in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht1` is a hint; it never faults.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T1 }>(p.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Add each query's basis defect `gamma_err` to its batch-kernel errors (no-op without a basis).
fn add_gamma(outs: &mut [&mut [(i64, u64)]], prepared: &[PreparedQuery]) {
    for (o, p) in outs.iter_mut().zip(prepared) {
        if p.gamma_err > 0 {
            for x in o.iter_mut() {
                x.1 += p.gamma_err;
            }
        }
    }
}

struct DocScratch {
    h: Vec<i64>,
    g: Vec<i16>,
    codes: Vec<u8>,
    zps: Vec<i16>,
    steps: Vec<u16>,
}

impl DocScratch {
    fn new(padded_dim: usize, n_blocks: usize) -> Self {
        Self {
            h: vec![0; padded_dim],
            g: vec![0; padded_dim],
            codes: vec![0; padded_dim],
            zps: vec![0; n_blocks],
            steps: vec![0; n_blocks],
        }
    }
}

/// `round(h / 2^S)` clamped to the `i16` code range (any value is sound: the residual against
/// `h` is computed exactly afterwards).
#[inline]
fn shift_round_i16(h: i64) -> i16 {
    let half = 1i64 << (BASIS_SHIFT - 1);
    ((h + half) >> BASIS_SHIFT).clamp(-32767, 32767) as i16
}

/// Quantize one exact padded row into `sc.{codes, zps, steps}`. Without a basis this is
/// [`quantize_doc_i16`] (`lvl` is ignored). With one, the codes quantize `g = round(M u / 2^S)`
/// and `r_l2 = ceil(||M u - 2^S w_hat|| / 2^S)`; `lvl` (`2 * n_levels`) receives the per-level
/// prefix-residual and suffix norms. Returns `(r_l2, d_hat_l2, u_sq)`.
fn quantize_doc(
    doc: &[i16],
    basis: Option<&Basis>,
    n_blocks: usize,
    sc: &mut DocScratch,
    lvl: &mut [u32],
) -> (u32, u32, u64) {
    let Some(basis) = basis else {
        return quantize_doc_i16(doc, n_blocks, &mut sc.codes, &mut sc.zps, &mut sc.steps);
    };
    basis.apply(doc, &mut sc.h);
    for (g, &h) in sc.g.iter_mut().zip(&sc.h) {
        *g = shift_round_i16(h);
    }
    let (_, dh, _) = quantize_doc_i16(&sc.g, n_blocks, &mut sc.codes, &mut sc.zps, &mut sc.steps);
    let u_sq: u64 = doc
        .iter()
        .map(|&x| (i64::from(x) * i64::from(x)) as u64)
        .sum();
    let h_tot: u128 =
        sc.h.iter()
            .map(|&h| (h.unsigned_abs() as u128).pow(2))
            .sum();
    let n_levels = n_blocks.div_ceil(LEVEL_BLOCKS);
    let (mut r_pre, mut h_pre) = (0u128, 0u128);
    for l in 0..n_levels {
        let b_end = ((l + 1) * LEVEL_BLOCKS).min(n_blocks);
        for b in l * LEVEL_BLOCKS..b_end {
            let (zp, step) = (i64::from(sc.zps[b]), i64::from(sc.steps[b]));
            for j in b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE {
                let w = zp + i64::from(sc.codes[j]) * step;
                let r = sc.h[j] - (w << BASIS_SHIFT);
                r_pre += (r.unsigned_abs() as u128).pow(2);
                h_pre += (sc.h[j].unsigned_abs() as u128).pow(2);
            }
        }
        lvl[2 * l] = scaled_norm(r_pre, BASIS_SHIFT).min(u64::from(u32::MAX)) as u32;
        lvl[2 * l + 1] = scaled_norm(h_tot - h_pre, BASIS_SHIFT).min(u64::from(u32::MAX)) as u32;
    }
    // A saturated u32 would be an unsound *lower* bound for `r_l2`: refuse such rows upstream.
    // ||h|| / 2^S <= ||u|| (1 + 2^-10) < 2^15 sqrt(dim): far below u32::MAX for any dim.
    let r = u32::try_from(scaled_norm(r_pre, BASIS_SHIFT)).expect("r_l2 < 2^32");
    (r, dh, u_sq)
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

struct CompactedTiles {
    lvl_norms: Vec<u32>,
    n_tiles: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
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

/// Filtered batches switch to masked tile scoring at `m / n_docs >= .0 / .1` (see
/// `scan_partitions_batch`).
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
            basis: None,
            lvl_norms: Vec::new(),
            max_u_sq: OnceLock::new(),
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
            basis: None,
            lvl_norms: Vec::new(),
            max_u_sq: OnceLock::new(),
            exact: ExactStore::Memory(padded_exact),
        })
    }

    /// Opt in to D-046 progressive levels: fit the basis and requantize the codes under it
    /// (unchanged when the fit is rejected). Results are identical either way; see
    /// [`Self::estimate_levels`] for whether it pays on this index.
    #[must_use]
    pub fn with_fitted_basis(self) -> Self {
        let basis = self.fit_basis();
        self.with_basis(basis)
    }

    /// Measure the progressive-level scan on this index: `n_queries` evenly spaced docs as
    /// queries, top-`k`, one thread. `None` without a basis. The level scan wins when
    /// `prep_us + levels_us < flat_us`; `levels_us` is about `rho * work_fraction * flat_us`, with
    /// `rho` the per-tile-level overhead of the level kernel over the flat one.
    #[must_use]
    pub fn estimate_levels(&self, k: usize, n_queries: usize) -> Option<LevelEstimate> {
        if self.basis.is_none() || self.n_docs == 0 || k == 0 || n_queries == 0 {
            return None;
        }
        let (n, tier) = (self.n_docs, SimdTier::detect());
        let eff_k = k.min(n);
        let nq = n_queries.min(n);
        let mut scratch = vec![0i16; self.padded_dim];
        let (mut prep, mut lv, mut flat, mut work) = (0u128, 0u128, 0u128, 0u64);
        // Warm-up pass, then one timed pass per query.
        for pass in 0..2 {
            for j in 0..nq {
                let q = self.exact_doc_slice(j * n / nq, &mut scratch).to_vec();
                let t0 = Instant::now();
                let p = self.prepare_query(&q);
                let t1 = Instant::now();
                let mut acc = StreamingTopK::new(eff_k, n);
                let w = self.scan_levels_range(&p, tier, &mut acc, None, 0, n);
                std::hint::black_box(acc.finalize(n));
                let t2 = Instant::now();
                let part = self.scan_partition_flat(&p, tier, None, eff_k, n, false, &Identity.build(self, &p, 0));
                std::hint::black_box(part);
                let t3 = Instant::now();
                if pass == 1 {
                    prep += (t1 - t0).as_nanos();
                    lv += (t2 - t1).as_nanos();
                    flat += (t3 - t2).as_nanos();
                    work += w;
                }
            }
        }
        let per = |ns: u128| ns as f64 / 1e3 / nq as f64;
        Some(LevelEstimate {
            work_fraction: work as f64 / (nq * self.n_tiles * self.n_levels()) as f64,
            prep_us: per(prep),
            levels_us: per(lv),
            flat_us: per(flat),
        })
    }

    /// Fit the integer PCA basis of the exact rows (deterministic sample).
    #[must_use]
    pub fn fit_basis(&self) -> Option<Basis> {
        Basis::fit(self.padded_dim, self.n_docs, |i| {
            let mut scratch = vec![0i16; self.padded_dim];
            self.exact_doc_slice(i, &mut scratch).to_vec()
        })
    }

    /// Requantize every Stage-1 code under `basis` (`None`: the unrotated codes). The exact
    /// rows, and therefore every result, are unchanged.
    #[must_use]
    pub fn with_basis(mut self, basis: Option<Basis>) -> Self {
        if let Some(b) = &basis {
            assert_eq!(b.dim(), self.padded_dim, "basis dimension mismatch");
        }
        let basis = basis.map(std::sync::Arc::new);
        let (nb, pd) = (self.n_blocks, self.padded_dim);
        let nl = nb.div_ceil(LEVEL_BLOCKS);
        let lvl_stride = if basis.is_some() {
            nl * 2 * TILE_DOCS
        } else {
            0
        };
        let mut lvl_norms = vec![0u32; self.n_tiles * lvl_stride];
        let code_stride = nb * TILE_BLOCK_BYTES;
        let meta_stride = nb * TILE_DOCS;
        let this = &self;
        let bref = basis.as_deref();
        let per_tile: Vec<_> = (0..self.n_tiles)
            .into_par_iter()
            .map(|t| {
                let mut tc = vec![0i8; code_stride];
                let mut tz = vec![0i16; meta_stride];
                let mut ts = vec![1u16; meta_stride];
                let mut lv = vec![0u32; lvl_stride];
                let mut rdu = Vec::with_capacity(TILE_DOCS);
                let mut sc = DocScratch::new(pd, nb);
                let mut doc_lvl = vec![0u32; 2 * nl];
                let mut scratch = vec![0i16; pd];
                for lane in 0..(this.n_docs - t * TILE_DOCS).min(TILE_DOCS) {
                    let row = this.exact_doc_slice(t * TILE_DOCS + lane, &mut scratch);
                    let x = quantize_doc(row, bref, nb, &mut sc, &mut doc_lvl);
                    rdu.push(x);
                    write_doc_to_tile(
                        &mut tc, &mut tz, &mut ts, nb, 0, lane, &sc.codes, &sc.zps, &sc.steps,
                    );
                    if bref.is_some() {
                        for l in 0..nl {
                            lv[(l * 2) * TILE_DOCS + lane] = doc_lvl[2 * l];
                            lv[(l * 2 + 1) * TILE_DOCS + lane] = doc_lvl[2 * l + 1];
                        }
                    }
                }
                (tc, tz, ts, lv, rdu)
            })
            .collect();
        for (t, (tc, tz, ts, lv, rdu)) in per_tile.into_iter().enumerate() {
            self.tile_codes[t * code_stride..(t + 1) * code_stride].copy_from_slice(&tc);
            self.tile_zps[t * meta_stride..(t + 1) * meta_stride].copy_from_slice(&tz);
            self.tile_steps[t * meta_stride..(t + 1) * meta_stride].copy_from_slice(&ts);
            lvl_norms[t * lvl_stride..(t + 1) * lvl_stride].copy_from_slice(&lv);
            for (lane, (r, dh, _)) in rdu.into_iter().enumerate() {
                self.r_l2[t * TILE_DOCS + lane] = r;
                self.d_hat_l2[t * TILE_DOCS + lane] = dh;
            }
        }
        self.basis = basis;
        self.lvl_norms = lvl_norms;
        self.max_rd = OnceLock::new();
        self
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
        let mut chunk_bytes: Vec<u8> = vec![0u8; CHUNK_DOCS * padded_dim * 2];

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

            let bytes_out = &mut chunk_bytes[..count * padded_dim * 2];
            for (k, &v) in i16_slice.iter().enumerate() {
                let le = v.to_le_bytes();
                bytes_out[2 * k] = le[0];
                bytes_out[2 * k + 1] = le[1];
            }
            writer.write_all(bytes_out)?;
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
            basis: None,
            lvl_norms: Vec::new(),
            max_u_sq: OnceLock::new(),
            exact: ExactStore::Mmap {
                mmap,
                path: exact_path.to_path_buf(),
            },
        })
    }

    /// Append one pre-padded `i16` vector (`len == padded_dim`) and return its slot index.
    pub(crate) fn push_i16_padded(&mut self, padded_doc: &[i16]) -> usize {
        debug_assert_eq!(padded_doc.len(), self.padded_dim);
        let slot = self.n_docs;
        let tile = slot / TILE_DOCS;
        let lane = slot % TILE_DOCS;
        if lane == 0 {
            let new_tiles = tile + 1;
            let old_codes = self.tile_codes.as_ptr();
            self.tile_codes
                .resize(new_tiles * self.n_blocks * TILE_BLOCK_BYTES, 0);
            self.tile_zps
                .resize(new_tiles * self.n_blocks * TILE_DOCS, 0);
            self.tile_steps
                .resize(new_tiles * self.n_blocks * TILE_DOCS, 1);
            // Re-advise only when growth moved the buffer (amortized: one call per doubling).
            if self.tile_codes.as_ptr() != old_codes {
                advise_hugepages(&self.tile_codes);
                advise_hugepages(&self.tile_zps);
                advise_hugepages(&self.tile_steps);
            }
            self.n_tiles = new_tiles;
        }

        let nl = self.n_levels();
        let mut sc = DocScratch::new(self.padded_dim, self.n_blocks);
        let mut doc_lvl = vec![0u32; 2 * nl];
        let (r, dh, u) = quantize_doc(
            padded_doc,
            self.basis.as_deref(),
            self.n_blocks,
            &mut sc,
            &mut doc_lvl,
        );
        write_doc_to_tile(
            &mut self.tile_codes,
            &mut self.tile_zps,
            &mut self.tile_steps,
            self.n_blocks,
            tile,
            lane,
            &sc.codes,
            &sc.zps,
            &sc.steps,
        );
        if self.basis.is_some() {
            let stride = nl * 2 * TILE_DOCS;
            self.lvl_norms.resize(self.n_tiles * stride, 0);
            for l in 0..nl {
                self.lvl_norms[tile * stride + (l * 2) * TILE_DOCS + lane] = doc_lvl[2 * l];
                self.lvl_norms[tile * stride + (l * 2 + 1) * TILE_DOCS + lane] = doc_lvl[2 * l + 1];
            }
        }
        if let Some(m) = self.max_u_sq.get_mut() {
            *m = (*m).max(u);
        }
        self.r_l2.push(r);
        self.d_hat_l2.push(dh);
        self.u_sq.push(u);
        if let Some(m) = self.max_rd.get_mut() {
            *m = (m.0.max(r), m.1.max(dh));
        }

        match &mut self.exact {
            ExactStore::Memory(buf) => {
                buf.extend_from_slice(padded_doc);
            }
            ExactStore::MmapPlusDelta { delta_i16, .. } => {
                delta_i16.extend_from_slice(padded_doc);
            }
            ExactStore::Mmap { .. } => {
                let old = std::mem::replace(&mut self.exact, ExactStore::Memory(Vec::new()));
                let ExactStore::Mmap { mmap, path } = old else {
                    unreachable!()
                };
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: mmap,
                    base_path: path,
                    base_docs: slot,
                    delta_i16: padded_doc.to_vec(),
                };
            }
        }
        self.n_docs += 1;
        slot
    }

    fn compact_quantized_arrays(&self, live_slots: &[usize]) -> CompactedTiles {
        let n_live = live_slots.len();
        let n_tiles = n_live.div_ceil(TILE_DOCS);
        let mut tile_codes = huge_vec(n_tiles * self.n_blocks * TILE_BLOCK_BYTES, 0i8);
        let mut tile_zps = huge_vec(n_tiles * self.n_blocks * TILE_DOCS, 0i16);
        let mut tile_steps = huge_vec(n_tiles * self.n_blocks * TILE_DOCS, 1u16);
        let mut r_l2 = Vec::with_capacity(n_live);
        let mut d_hat_l2 = Vec::with_capacity(n_live);
        let mut u_sq = Vec::with_capacity(n_live);
        let lvl_stride = if self.basis.is_some() {
            self.n_levels() * 2 * TILE_DOCS
        } else {
            0
        };
        let mut lvl_norms = vec![0u32; n_tiles * lvl_stride];

        for (new_slot, &old_slot) in live_slots.iter().enumerate() {
            let old_tile = old_slot / TILE_DOCS;
            let old_lane = old_slot % TILE_DOCS;
            let new_tile = new_slot / TILE_DOCS;
            let new_lane = new_slot % TILE_DOCS;
            for b in 0..self.n_blocks {
                let old_meta = (old_tile * self.n_blocks + b) * TILE_DOCS + old_lane;
                let new_meta = (new_tile * self.n_blocks + b) * TILE_DOCS + new_lane;
                tile_zps[new_meta] = self.tile_zps[old_meta];
                tile_steps[new_meta] = self.tile_steps[old_meta];
                for g in 0..QUADS_PER_BLOCK {
                    let src_off = tile_code_offset(old_tile, self.n_blocks, b, old_lane, g);
                    let dst_off = tile_code_offset(new_tile, self.n_blocks, b, new_lane, g);
                    tile_codes[dst_off..dst_off + 4]
                        .copy_from_slice(&self.tile_codes[src_off..src_off + 4]);
                }
            }
            r_l2.push(self.r_l2[old_slot]);
            d_hat_l2.push(self.d_hat_l2[old_slot]);
            u_sq.push(self.u_sq[old_slot]);
            if lvl_stride > 0 {
                for i in 0..lvl_stride / TILE_DOCS {
                    lvl_norms[new_tile * lvl_stride + i * TILE_DOCS + new_lane] =
                        self.lvl_norms[old_tile * lvl_stride + i * TILE_DOCS + old_lane];
                }
            }
        }
        CompactedTiles {
            lvl_norms,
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
        let c = self.compact_quantized_arrays(live_slots);
        let mut exact_buf = Vec::with_capacity(live_slots.len() * self.padded_dim);
        let mut scratch = vec![0i16; self.padded_dim];
        for &slot in live_slots {
            let slice = self.exact_doc_slice(slot, &mut scratch);
            exact_buf.extend_from_slice(slice);
        }
        Ok(Self {
            logical_dim: self.logical_dim,
            padded_dim: self.padded_dim,
            n_blocks: self.n_blocks,
            n_docs: live_slots.len(),
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            basis: self.basis.clone(),
            lvl_norms: c.lvl_norms,
            max_u_sq: OnceLock::new(),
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
        fs::create_dir_all(out_dir)?;
        let n_live = live_slots.len();
        let c = self.compact_quantized_arrays(live_slots);
        write_ufv3_file(
            &out_dir.join("index.ufv"),
            self.logical_dim,
            self.padded_dim,
            n_live,
            &c.tile_codes,
            &c.tile_zps,
            &c.tile_steps,
            &c.r_l2,
            &c.d_hat_l2,
            &c.u_sq,
            self.basis.as_deref(),
            &c.lvl_norms,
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
            let mut scratch = vec![0i16; self.padded_dim];
            let mut row_bytes = Vec::with_capacity(self.padded_dim * 2);
            for &slot in live_slots {
                let slice = self.exact_doc_slice(slot, &mut scratch);
                row_bytes.clear();
                for &v in slice {
                    row_bytes.extend_from_slice(&v.to_le_bytes());
                }
                ew.write_all(&row_bytes)?;
            }
            ew.flush()?;
            crate::durable::sync_all(&ew.into_inner().expect("flushed BufWriter"))?;
        }
        fs::rename(&exact_tmp, &exact_path)?;

        let expected_exact_bytes = n_live * self.padded_dim * 2;
        let exact = open_exact_file(exact_path, n_live, expected_exact_bytes, use_mmap)?;

        Ok(Self {
            logical_dim: self.logical_dim,
            padded_dim: self.padded_dim,
            n_blocks: self.n_blocks,
            n_docs: n_live,
            n_tiles: c.n_tiles,
            tile_codes: c.tile_codes,
            tile_zps: c.tile_zps,
            tile_steps: c.tile_steps,
            r_l2: c.r_l2,
            d_hat_l2: c.d_hat_l2,
            u_sq: c.u_sq,
            max_rd: OnceLock::new(),
            basis: self.basis.clone(),
            lvl_norms: c.lvl_norms,
            max_u_sq: OnceLock::new(),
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
            + self.lvl_norms.len() * 4
            + self.basis.as_ref().map_or(0, |b| b.matrix().len() * 4)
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
            &prepared.g_q,
            &prepared.q_sums_i16,
        );
        // h_q.h_d - 2^2S g_q.w_hat = h_q.R_d + 2^S (h_q - 2^S g_q).w_hat (D-046 bridge; without
        // a basis `refine_res` and `gamma_err` are 0 and this is `||q|| ||u - w_hat||`).
        let err = prepared.q_l2 * (self.r_l2[doc_idx] as u64)
            + prepared.refine_res * (self.d_hat_l2[doc_idx] as u64)
            + prepared.gamma_err;
        let _ = q_padded;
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
        if prepared.gamma_err > 0 {
            for x in out.iter_mut() {
                x.1 += prepared.gamma_err;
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
        self.prepare_query_with(q_padded, false)
    }

    /// [`Self::prepare_query`]; `par_rotate` splits the basis rotation across rayon threads
    /// (worth it from ~512d, where the cold `4 d^2`-byte matrix read dominates preparation).
    pub(crate) fn prepare_query_with(&self, q_padded: &[i16], par_rotate: bool) -> PreparedQuery {
        let q_sq: u64 = q_padded
            .iter()
            .map(|&v| (i64::from(v) * i64::from(v)) as u64)
            .sum();
        let Some(basis) = self.basis.as_deref() else {
            return self.quantize_query(q_padded.to_vec(), q_sq);
        };
        let mut h = vec![0i64; self.padded_dim];
        if par_rotate {
            basis.apply_par(q_padded, &mut h);
        } else {
            basis.apply(q_padded, &mut h);
        }
        let g_q: Vec<i16> = h.iter().map(|&x| shift_round_i16(x)).collect();
        let mut p = self.quantize_query(g_q, q_sq);
        let sq = |x: i64| (x.unsigned_abs() as u128).pow(2);
        let (mut h_tot, mut rq_tot, mut rho_tot) = (0u128, 0u128, 0u128);
        let mut q_hat = vec![0i64; self.padded_dim];
        for b in 0..self.n_blocks {
            for j in b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE {
                q_hat[j] = i64::from(p.q_i8[j]) * i64::from(p.q_scales[b]);
            }
        }
        for j in 0..self.padded_dim {
            h_tot += sq(h[j]);
            rq_tot += sq(h[j] - (q_hat[j] << BASIS_SHIFT));
            rho_tot += sq(h[j] - (i64::from(p.g_q[j]) << BASIS_SHIFT));
        }
        let n_levels = self.n_levels();
        let (mut rq_pre, mut h_pre) = (0u128, 0u128);
        p.lvl = Vec::with_capacity(n_levels);
        for l in 0..n_levels {
            let d_end = ((l + 1) * LEVEL_BLOCKS * BLOCK_SIZE).min(self.padded_dim);
            for j in l * LEVEL_BLOCKS * BLOCK_SIZE..d_end {
                rq_pre += sq(h[j] - (q_hat[j] << BASIS_SHIFT));
                h_pre += sq(h[j]);
            }
            let lv = [
                scaled_norm(rq_pre, BASIS_SHIFT),
                scaled_norm(h_pre, BASIS_SHIFT),
                scaled_norm(h_tot - h_pre, BASIS_SHIFT),
            ];
            // The NEON level bound multiplies these as `u32`. Each is at most about
            // `||M q|| / 2^S <= ||q|| (1 + gamma / 2^(2S)) < 2^15 sqrt(dim) < 2^22`; a violation
            // would make the bound unsound, so it is checked, never truncated.
            assert!(
                lv.iter().all(|&x| x <= u64::from(u32::MAX)),
                "level norm exceeds u32"
            );
            p.lvl.push(lv);
        }
        p.q_l2 = scaled_norm(h_tot, BASIS_SHIFT);
        p.q_res_l2 = scaled_norm(rq_tot, BASIS_SHIFT);
        p.refine_res = scaled_norm(rho_tot, BASIS_SHIFT);
        // gamma ||q|| ||u|| / 2^(2S) <= gamma ceil||q|| ceil(max||u||) / 2^(2S).
        let un = ceilsqrt_u64(self.max_u_sq());
        let num = u128::from(basis.gamma()) * u128::from(ceilsqrt_u64(q_sq)) * u128::from(un);
        p.gamma_err = u64::try_from(num.div_ceil(1u128 << (2 * BASIS_SHIFT)))
            .expect("gamma <= 2^(2S-10) keeps the defect term small");
        p
    }

    /// Number of progressive levels (`LEVEL_BLOCKS` blocks each, the last may be shorter).
    #[inline]
    pub(crate) fn n_levels(&self) -> usize {
        self.n_blocks.div_ceil(LEVEL_BLOCKS)
    }

    /// `max ||u_d||^2` over all docs (cached; `push` keeps it current).
    pub(crate) fn max_u_sq(&self) -> u64 {
        *self
            .max_u_sq
            .get_or_init(|| self.u_sq.iter().copied().max().unwrap_or(0))
    }

    /// The fitted basis, if the Stage-1 codes are rotated (D-046).
    #[must_use]
    pub fn basis(&self) -> Option<&Basis> {
        self.basis.as_deref()
    }

    /// Per-block `i8` quantization of the code-space query `g_q` (`q_sq`: `||q||^2` of the
    /// original query). Without a basis this is the whole preparation.
    fn quantize_query(&self, g_q: Vec<i16>, q_sq: u64) -> PreparedQuery {
        let mut q_sums_i16 = vec![0i32; self.n_blocks];
        let mut q_i8 = vec![0i8; self.padded_dim];
        let mut q_quads = Vec::with_capacity(self.n_blocks * QUADS_PER_BLOCK);
        let mut q_scales = vec![1i32; self.n_blocks];
        let mut qhat_sums = vec![0i32; self.n_blocks];
        let mut bias_128 = vec![0i32; self.n_blocks];
        let mut q_res_sq: u64 = 0;

        for b in 0..self.n_blocks {
            let off = b * BLOCK_SIZE;
            let q_blk = &g_q[off..off + BLOCK_SIZE];
            let mut s_i16: i32 = 0;
            let mut max_abs: i32 = 0;
            for &v in q_blk {
                let vi = v as i32;
                s_i16 += vi;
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
            g_q,
            refine_res: 0,
            gamma_err: 0,
            lvl: Vec::new(),
        }
    }

    /// Fast pre-padded search used by `VerifiedStore` when `allowed_ids` are pre-validated slots.
    pub(crate) fn search_padded_i16_unchecked<T: TieOrder>(
        &self,
        q_padded: &[i16],
        allowed_ids: Option<&[usize]>,
        k: usize,
        parallel: bool,
        tie: &T,
    ) -> SearchResult {
        debug_assert_eq!(q_padded.len(), self.padded_dim);
        self.search_indexed_i16_timed(q_padded, allowed_ids, k, parallel, None, &Identity, 0, tie)
    }

    /// [`Self::search_padded_i16_unchecked`] under a [`MapSpec`] (`n_q`: the query's Q20.20 norm).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_padded_mapped<S: MapSpec, T: TieOrder>(
        &self,
        q_padded: &[i16],
        n_q: u64,
        allowed_ids: Option<&[usize]>,
        k: usize,
        parallel: bool,
        spec: &S,
        tie: &T,
    ) -> SearchResult {
        debug_assert_eq!(q_padded.len(), self.padded_dim);
        self.search_indexed_i16_timed(q_padded, allowed_ids, k, parallel, None, spec, n_q, tie)
    }

    /// Batched [`Self::search_padded_i16_unchecked`]: one shared scan for every padded query.
    pub(crate) fn search_batch_padded_i16_unchecked<T: TieOrder>(
        &self,
        queries: &[Vec<i16>],
        allowed_ids: Option<&[usize]>,
        k: usize,
        parallel: bool,
        tie: &T,
    ) -> Vec<SearchResult> {
        debug_assert!(queries.iter().all(|q| q.len() == self.padded_dim));
        let n_q = vec![0u64; queries.len()];
        self.search_batch_mapped(queries, &n_q, allowed_ids, k, parallel, &Identity, tie)
    }

    /// Certified 100%-exact Top-k search from an `f32` query vector.
    pub fn search_f32(&self, query_f32: &[f32], k: usize, parallel: bool) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, parallel))
    }

    /// Certified 100%-exact Top-k search from an `f64` query vector.
    pub fn search_f64(&self, query_f64: &[f64], k: usize, parallel: bool) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, parallel))
    }

    /// [`Self::search_f32`] that also reports wall time per pass (benchmarking aid; the result
    /// is identical to `search_f32`).
    pub fn search_f32_timed(
        &self,
        query_f32: &[f32],
        k: usize,
        parallel: bool,
    ) -> Result<(SearchResult, PassTimings)> {
        let t0 = Instant::now();
        let q_padded = self.pad_f32_query(query_f32)?;
        let mut t = PassTimings::default();
        let res = self.search_indexed_i16_timed(
            &q_padded,
            None,
            k,
            parallel,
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
        parallel: bool,
    ) -> SearchResult {
        self.search_indexed_i16_timed(
            q_padded,
            allowed_ids,
            k,
            parallel,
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
        allowed_ids: Option<&[usize]>,
        k: usize,
        parallel: bool,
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
        let m = allowed_ids.map_or(self.n_docs, <[usize]>::len);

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
        let prepared =
            self.prepare_query_with(q_padded, parallel && self.padded_dim >= PAR_ROTATE_MIN_DIM);
        let tier = SimdTier::detect();
        mark(|t| &mut t.prepare_ns);

        let map = spec.build(self, &prepared, n_q);
        let part = self.scan_partition(&prepared, tier, allowed_ids, eff_k, m, parallel, &map);
        mark(|t| &mut t.scan_ns);
        self.finish_search(
            q_padded,
            &prepared,
            allowed_ids,
            eff_k,
            m,
            part,
            timing,
            &map,
            tie,
        )
    }

    /// Stage 1: stream every candidate's tracked score into a certified partition (single query).
    #[allow(clippy::too_many_arguments)]
    fn scan_partition<M: ScoreMap>(
        &self,
        prepared: &PreparedQuery,
        tier: SimdTier,
        allowed_ids: Option<&[usize]>,
        eff_k: usize,
        m: usize,
        parallel: bool,
        map: &M,
    ) -> StreamingPartition {
        if M::IDENTITY && allowed_ids.is_none() && self.basis.is_some() && m > 0 {
            return self.scan_levels(prepared, tier, eff_k, m, parallel);
        }
        self.scan_partition_flat(prepared, tier, allowed_ids, eff_k, m, parallel, map)
    }

    /// [`Self::scan_partition`] without the progressive-level path: every candidate's Stage-1
    /// score in full.
    #[allow(clippy::too_many_arguments)]
    fn scan_partition_flat<M: ScoreMap>(
        &self,
        prepared: &PreparedQuery,
        tier: SimdTier,
        allowed_ids: Option<&[usize]>,
        eff_k: usize,
        m: usize,
        parallel: bool,
        map: &M,
    ) -> StreamingPartition {
        let push_slice = |acc: &mut StreamingTopK, pos: usize, buf: &[(i64, u64)]| match allowed_ids
        {
            None => map.push_range(acc, pos, |j| pos + j, buf),
            Some(ids) => map.push_range(acc, pos, |j| ids[pos + j], buf),
        };
        let part_acc = if parallel && m >= 8192 {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = ((m / (n_threads * 4)).clamp(1024, 4096)).next_multiple_of(TILE_DOCS);
            let n_chunks = m.div_ceil(chunk_size);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || StreamingTopK::new(eff_k, m),
                    |mut acc, ci| {
                        let chunk_start = ci * chunk_size;
                        let chunk_end = (chunk_start + chunk_size).min(m);
                        let mut batch = [(0i64, 0u64); STREAM_BATCH_DOCS];
                        let mut pos = chunk_start;
                        while pos < chunk_end {
                            let count = (chunk_end - pos).min(STREAM_BATCH_DOCS);
                            self.score_candidates_into(
                                tier,
                                prepared,
                                allowed_ids,
                                pos,
                                count,
                                &mut batch[..count],
                            );
                            push_slice(&mut acc, pos, &batch[..count]);
                            pos += count;
                        }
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
            let mut pos = 0usize;
            while pos < m {
                let count = (m - pos).min(STREAM_BATCH_DOCS);
                self.score_candidates_into(
                    tier,
                    prepared,
                    allowed_ids,
                    pos,
                    count,
                    &mut batch[..count],
                );
                push_slice(&mut acc, pos, &batch[..count]);
                pos += count;
            }
            acc
        };

        part_acc.finalize(m)
    }

    /// D-046 progressive Stage 1 (cosine, unfiltered, rotated codes): score each tile one level
    /// (`LEVEL_BLOCKS` blocks, leading PCA directions first) at a time and drop a lane as soon as
    /// `V_l + rad_l < cutoff`, where `rad_l` bounds the unscored suffix and the prefix
    /// quantization error (see `PreparedQuery::lvl`). A dropped doc has a sound upper bound below
    /// a cutoff that never exceeds the final one, so skipping it is the same as `push`'s own
    /// `hi < cutoff` skip. Survivors are pushed with the flat Stage-1 error.
    fn scan_levels(
        &self,
        prepared: &PreparedQuery,
        tier: SimdTier,
        eff_k: usize,
        m: usize,
        parallel: bool,
    ) -> StreamingPartition {
        use std::sync::atomic::AtomicI64;
        let shared = AtomicI64::new(i64::MIN);
        let acc = if parallel && m >= 8192 {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = ((m / (n_threads * 4)).clamp(1024, 4096)).next_multiple_of(TILE_DOCS);
            (0..m.div_ceil(chunk_size))
                .into_par_iter()
                .fold(
                    || StreamingTopK::new(eff_k, m),
                    |mut acc, ci| {
                        let start = ci * chunk_size;
                        self.scan_levels_range(
                            prepared,
                            tier,
                            &mut acc,
                            Some(&shared),
                            start,
                            (start + chunk_size).min(m),
                        );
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
            self.scan_levels_range(prepared, tier, &mut acc, None, 0, m);
            acc
        };
        acc.finalize(m)
    }

    /// Progressive-level scan of docs `start..end` (a tile multiple). Tiles are visited
    /// level-major inside a window of `LEVEL_WINDOW` tiles, so a lane whose upper bound
    /// `V_l + rad_l` falls below the cutoff never has its later levels read, while the window's
    /// next level is prefetched. Survivors are pushed with their full Stage-1 `(val, err)`.
    /// Returns the tile-levels scored (the work [`Self::estimate_levels`] counts).
    fn scan_levels_range(
        &self,
        p: &PreparedQuery,
        tier: SimdTier,
        acc: &mut StreamingTopK,
        shared: Option<&std::sync::atomic::AtomicI64>,
        start: usize,
        end: usize,
    ) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        const W: usize = LEVEL_WINDOW;
        debug_assert!(start.is_multiple_of(TILE_DOCS));
        let (nb, nl) = (self.n_blocks, self.n_levels());
        let code_stride = nb * TILE_BLOCK_BYTES;
        let meta_stride = nb * TILE_DOCS;
        let lvl_stride = nl * 2 * TILE_DOCS;
        let gamma = p.gamma_err;
        let (t_start, t_end) = (start / TILE_DOCS, end.div_ceil(TILE_DOCS));
        let pf = |t: usize, l: usize| {
            let c = t * code_stride + l * LEVEL_BLOCKS * TILE_BLOCK_BYTES;
            for o in (0..LEVEL_BLOCKS * TILE_BLOCK_BYTES).step_by(128) {
                prefetch_read(self.tile_codes.as_ptr().wrapping_add(c + o).cast());
            }
            let m = t * meta_stride + l * LEVEL_BLOCKS * TILE_DOCS;
            prefetch_read(self.tile_zps.as_ptr().wrapping_add(m).cast());
            prefetch_read(self.tile_steps.as_ptr().wrapping_add(m).cast());
            let n = t * lvl_stride + l * 2 * TILE_DOCS;
            prefetch_read(self.lvl_norms.as_ptr().wrapping_add(n).cast());
        };
        let mut work = 0u64;
        let mut vals = [[0i64; TILE_DOCS]; W];
        let mut alive = [0u32; W];
        let mut dhs = [[0u32; TILE_DOCS]; W];
        for t in t_start..(t_start + W).min(t_end) {
            pf(t, 0);
        }
        let mut w0 = t_start;
        while w0 < t_end {
            let w1 = (w0 + W).min(t_end);
            let nw = w1 - w0;
            for t in w1..(w1 + W).min(t_end) {
                pf(t, 0);
            }
            for i in 0..nw {
                let doc0 = (w0 + i) * TILE_DOCS;
                let valid = (end - doc0).min(TILE_DOCS);
                alive[i] = (1u32 << valid) - 1;
                vals[i] = [0; TILE_DOCS];
                dhs[i] = [0; TILE_DOCS];
                dhs[i][..valid].copy_from_slice(&self.d_hat_l2[doc0..doc0 + valid]);
            }
            for l in 0..nl {
                if l + 1 < nl {
                    for i in 0..nw {
                        if alive[i] != 0 {
                            pf(w0 + i, l + 1);
                        }
                    }
                }
                let cut = shared.map_or(acc.running_cutoff(), |s| {
                    acc.running_cutoff().max(s.load(Relaxed))
                });
                let mut any = 0u32;
                for i in 0..nw {
                    if alive[i] == 0 {
                        continue;
                    }
                    work += 1;
                    let t = w0 + i;
                    let ln = &self.lvl_norms[t * lvl_stride..(t + 1) * lvl_stride];
                    alive[i] =
                        self.score_level(p, tier, t, l, ln, &dhs[i], cut, alive[i], &mut vals[i]);
                    any |= alive[i];
                }
                if any == 0 {
                    break;
                }
            }
            for i in 0..nw {
                let mut a = alive[i];
                while a != 0 {
                    let lane = a.trailing_zeros() as usize;
                    a &= a - 1;
                    let d = (w0 + i) * TILE_DOCS + lane;
                    let e = p.q_res_l2 * u64::from(self.d_hat_l2[d])
                        + p.q_l2 * u64::from(self.r_l2[d])
                        + gamma;
                    acc.push(d, vals[i][lane], e);
                }
            }
            if let Some(s) = shared {
                let c = acc.running_cutoff();
                if c != i64::MIN {
                    s.fetch_max(c, Relaxed);
                }
            }
            w0 = w1;
        }
        work
    }

    /// Level `l` of tile `t`: `vals += ` the level's Stage-1 dot; then, unless `l` is the last
    /// level or there is no cutoff yet, drop the lanes whose upper bound `vals + rad_l` is below
    /// `cut`. `ln`: the tile's `[level][2][16]` norms, `dh`: its `d_hat_l2`. Returns the lanes
    /// still alive.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn score_level(
        &self,
        p: &PreparedQuery,
        tier: SimdTier,
        t: usize,
        l: usize,
        ln: &[u32],
        dh: &[u32; TILE_DOCS],
        cut: i64,
        mut alive: u32,
        vals: &mut [i64; TILE_DOCS],
    ) -> u32 {
        let (nb, nl) = (self.n_blocks, self.n_levels());
        let (b0, b1) = (l * LEVEL_BLOCKS, ((l + 1) * LEVEL_BLOCKS).min(nb));
        let c0 = t * nb * TILE_BLOCK_BYTES + b0 * TILE_BLOCK_BYTES;
        let m0 = t * nb * TILE_DOCS + b0 * TILE_DOCS;
        #[cfg(target_arch = "aarch64")]
        if tier.has_dotprod() {
            let args = levels::LevelArgs {
                codes: &self.tile_codes[c0..],
                zps: &self.tile_zps[m0..],
                steps: &self.tile_steps[m0..],
                n_blocks: b1 - b0,
                last: l + 1 == nl,
                q_quads: &p.q_quads[b0 * QUADS_PER_BLOCK..b1 * QUADS_PER_BLOCK],
                q_scales: &p.q_scales[b0..b1],
                qhat_sums: &p.qhat_sums[b0..b1],
                bias_128: &p.bias_128[b0..b1],
                lvl: p.lvl[l],
                gamma: p.gamma_err,
            };
            let ln = &ln[l * 2 * TILE_DOCS..(l + 1) * 2 * TILE_DOCS];
            // SAFETY: NEON + dotprod checked via `tier`; `args` slices cover the level's blocks.
            return unsafe { levels::level_neon(&args, ln, dh, cut, alive, vals) };
        }
        let mut part = [0i64; TILE_DOCS];
        score_tile_sdot_with_tier(
            tier,
            b1 - b0,
            &self.tile_codes[c0..],
            &self.tile_zps[m0..],
            &self.tile_steps[m0..],
            &p.q_i8[b0 * BLOCK_SIZE..b1 * BLOCK_SIZE],
            &p.q_quads[b0 * QUADS_PER_BLOCK..b1 * QUADS_PER_BLOCK],
            &p.q_scales[b0..b1],
            &p.qhat_sums[b0..b1],
            &p.bias_128[b0..b1],
            &mut part,
        );
        for (x, y) in vals.iter_mut().zip(&part) {
            *x += y;
        }
        if l + 1 == nl || cut == i64::MIN {
            return alive;
        }
        let [rq, hp, hs] = p.lvl[l];
        let nr = &ln[(l * 2) * TILE_DOCS..(l * 2 + 1) * TILE_DOCS];
        let nh = &ln[(l * 2 + 1) * TILE_DOCS..(l * 2 + 2) * TILE_DOCS];
        let mut a = alive;
        while a != 0 {
            let lane = a.trailing_zeros() as usize;
            a &= a - 1;
            let rad = rq * u64::from(dh[lane])
                + hp * u64::from(nr[lane])
                + hs * u64::from(nh[lane])
                + p.gamma_err;
            if vals[lane] + (rad as i64) < cut {
                alive &= !(1 << lane);
            }
        }
        alive
    }

    /// Stage 1.5 (in-RAM `i16` refine) and Stage 2 (exact reads) for one query's partition.
    #[allow(clippy::too_many_arguments)]
    fn finish_search<M: ScoreMap, T: TieOrder>(
        &self,
        q_padded: &[i16],
        prepared: &PreparedQuery,
        allowed_ids: Option<&[usize]>,
        eff_k: usize,
        m: usize,
        part: StreamingPartition,
        mut timing: Option<(&mut PassTimings, Instant)>,
        map: &M,
        tie: &T,
    ) -> SearchResult {
        let mut mark = |field: fn(&mut PassTimings) -> &mut u64| {
            if let Some((t, last)) = timing.as_mut() {
                let now = Instant::now();
                *field(t) = now.duration_since(*last).as_nanos() as u64;
                *last = now;
            }
        };
        let doc_at = |pos: usize| allowed_ids.map_or(pos, |ids| ids[pos]);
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
                let doc_idx = doc_at(pos);
                let (v, e) = self.score_doc_i16_tracked(doc_idx, q_padded, prepared);
                refined.push(map.stage(doc_idx, v, e));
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

        // Read the exact INT16 rows in ascending doc order: monotone forward I/O for the mmap
        // (readahead / NVMe queues / prefetchers). The ranking below is by (score, doc_idx),
        // so the read order cannot change any result. Equal keys are ordered by `tie`.
        let mut boundary_docs: Vec<usize> = boundary.iter().map(|&pos| doc_at(pos)).collect();
        boundary_docs.sort_unstable();
        let mut winner_docs: Vec<usize> =
            sure_winners.iter().map(|&(pos, _)| doc_at(pos)).collect();
        winner_docs.sort_unstable();
        // Every exact row in read order; page-ins are hinted a rolling window ahead of the reads
        // so a degenerate many-survivor query never issues thousands of hints up front.
        let read_order: Vec<usize> = boundary_docs.iter().chain(&winner_docs).copied().collect();
        let mut hinted = 0usize;
        let mut hint_ahead = |read_idx: usize| {
            if read_idx + PREFETCH_WINDOW / 2 >= hinted && hinted < read_order.len() {
                let upto = (read_idx + PREFETCH_WINDOW).min(read_order.len());
                self.exact
                    .prefetch_rows(&read_order[hinted..upto], self.padded_dim);
                hinted = upto;
            }
        };
        // `(doc, dot, key)`: ranked by the exact key, reported by the dot.
        let keyed = |doc_idx: usize, dot: i64| (doc_idx, dot, map.exact(doc_idx, dot));
        let by_key = |a: &(usize, i64, i128), b: &(usize, i64, i128)| {
            b.2.cmp(&a.2).then_with(|| tie.tie_cmp(a.0, b.0))
        };
        let mut boundary_scored: Vec<(usize, i64, i128)> = Vec::with_capacity(boundary_docs.len());
        for (i, &doc_idx) in boundary_docs.iter().enumerate() {
            hint_ahead(i);
            let exact_dot = self.exact.dot_i16(doc_idx, self.padded_dim, q_padded);
            boundary_scored.push(keyed(doc_idx, exact_dot));
            exact_reads += 1;
        }
        boundary_scored.sort_unstable_by(by_key);

        let need = eff_k.saturating_sub(sure_winners.len());
        let mut final_pairs: Vec<(usize, i64, i128)> = Vec::with_capacity(eff_k);

        // Sure winners are read exactly too, so every returned score is exact.
        let nb = boundary_docs.len();
        for (i, &doc_idx) in winner_docs.iter().enumerate() {
            hint_ahead(nb + i);
            let exact_dot = self.exact.dot_i16(doc_idx, self.padded_dim, q_padded);
            final_pairs.push(keyed(doc_idx, exact_dot));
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
        parallel: bool,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_f32_batch(queries)?;
        Ok(self.search_batch_indexed_i16(&padded, None, k, parallel))
    }

    /// [`Self::search_batch_f32`] restricted to `allowed_ids` (shared by every query); identical to
    /// [`Self::search_filtered_f32`] per query.
    pub fn search_batch_filtered_f32(
        &self,
        queries: &[f32],
        allowed_ids: &[usize],
        k: usize,
        parallel: bool,
    ) -> Result<Vec<SearchResult>> {
        let padded = self.pad_f32_batch(queries)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_batch_indexed_i16(&padded, Some(allowed_ids), k, parallel))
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
        parallel: bool,
    ) -> Vec<SearchResult> {
        let n_q = vec![0u64; queries.len()];
        self.search_batch_mapped(queries, &n_q, allowed_ids, k, parallel, &Identity, &BySlot)
    }

    /// Batch search under a [`MapSpec`] (`n_q[i]`: query `i`'s Q20.20 norm). Each result is
    /// identical to the single-query search of that query under the same spec.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_batch_mapped<S: MapSpec, T: TieOrder>(
        &self,
        queries: &[Vec<i16>],
        n_q: &[u64],
        allowed_ids: Option<&[usize]>,
        k: usize,
        parallel: bool,
        spec: &S,
        tie: &T,
    ) -> Vec<SearchResult> {
        debug_assert!(queries.iter().all(|q| q.len() == self.padded_dim));
        debug_assert_eq!(queries.len(), n_q.len());
        let m = allowed_ids.map_or(self.n_docs, <[usize]>::len);
        if m == 0 || k == 0 || queries.len() <= 1 {
            // Nothing to share: single-query searches, which the batch must match exactly anyway.
            return queries
                .iter()
                .zip(n_q)
                .map(|(q, &n)| {
                    self.search_indexed_i16_timed(q, allowed_ids, k, parallel, None, spec, n, tie)
                })
                .collect();
        }
        let eff_k = k.min(m);
        let tier = SimdTier::detect();
        // With a basis each preparation is a `d x d` rotation (~100 us at 1536d): spread it.
        let prepared: Vec<PreparedQuery> = if parallel && self.basis.is_some() {
            queries.par_iter().map(|q| self.prepare_query(q)).collect()
        } else {
            queries.iter().map(|q| self.prepare_query(q)).collect()
        };
        let maps: Vec<S::Map> = prepared
            .iter()
            .zip(n_q)
            .map(|(p, &n)| spec.build(self, p, n))
            .collect();
        let parts =
            self.scan_partitions_batch(&prepared, tier, allowed_ids, eff_k, m, parallel, &maps);
        let finish = |(i, part): (usize, StreamingPartition)| {
            self.finish_search(
                &queries[i],
                &prepared[i],
                allowed_ids,
                eff_k,
                m,
                part,
                None,
                &maps[i],
                tie,
            )
        };
        // Finishing a query over a handful of candidates takes microseconds: below
        // `FINISH_PAR_MIN_DOCS` a rayon fan-out costs more than it saves (0.6-0.7x at m = 107, 5T).
        if parallel && m >= FINISH_PAR_MIN_DOCS {
            parts.into_par_iter().enumerate().map(finish).collect()
        } else {
            parts.into_iter().enumerate().map(finish).collect()
        }
    }

    /// Stage 1 for many queries: the same chunking as [`Self::scan_partition`], but each
    /// `STREAM_BATCH_DOCS` slice of candidates is scored for every query while its codes are
    /// cache-resident. Unfiltered slices use the batch tile kernel (kernel groups of
    /// `MAX_BATCH_Q`); filtered slices (`allowed_ids`) run the single-query filtered kernel per
    /// query on the shared slice, so later queries gather the same codes from cache.
    #[allow(clippy::too_many_arguments)]
    fn scan_partitions_batch<M: ScoreMap>(
        &self,
        prepared: &[PreparedQuery],
        tier: SimdTier,
        allowed_ids: Option<&[usize]>,
        eff_k: usize,
        m: usize,
        parallel: bool,
        maps: &[M],
    ) -> Vec<StreamingPartition> {
        let doc_at = |pos: usize| allowed_ids.map_or(pos, |ids| ids[pos]);
        use crate::simd::{score_tiles_batch_tracked_with_tier, BatchQuery, MAX_BATCH_Q};
        let nq = prepared.len();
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
        // Dense sorted filters: score each `STREAM_BATCH_DOCS` window holding candidates with the
        // batch tile kernel and keep the candidate lanes. Above `DENSE_BATCH_MIN_FRAC` that beats
        // the per-query gather (1M x 768d, 5T Q = 100: F = 0.35 328 -> 393 QPS, F = 0.5 325 -> 390;
        // F = 0.25 loses, 404 -> 395).
        let dense_ids = allowed_ids.filter(|ids| {
            ids.len() * DENSE_BATCH_MIN_FRAC.1 >= self.n_docs * DENSE_BATCH_MIN_FRAC.0
                && ids.windows(2).all(|w| w[0] < w[1])
        });
        let new_accs =
            || -> Vec<StreamingTopK> { (0..nq).map(|_| StreamingTopK::new(eff_k, m)).collect() };
        let scan_range = |accs: &mut Vec<StreamingTopK>, start: usize, end: usize| {
            let mut bufs = vec![[(0i64, 0u64); STREAM_BATCH_DOCS]; MAX_BATCH_Q];
            if let Some(ids) = dense_ids {
                let mut p = start;
                while p < end {
                    let doc0 = ids[p] / TILE_DOCS * TILE_DOCS;
                    let count = (self.n_docs - doc0).min(STREAM_BATCH_DOCS);
                    let doc_end = doc0 + count;
                    let mut q = p;
                    while q < end && ids[q] < doc_end {
                        q += 1;
                    }
                    for g0 in (0..nq).step_by(MAX_BATCH_Q) {
                        let g = (nq - g0).min(MAX_BATCH_Q);
                        let mut outs: Vec<&mut [(i64, u64)]> =
                            bufs[..g].iter_mut().map(|b| &mut b[..count]).collect();
                        score_tiles_batch_tracked_with_tier(
                            tier,
                            doc0 / TILE_DOCS,
                            count.div_ceil(TILE_DOCS),
                            count,
                            self.n_blocks,
                            &self.tile_codes,
                            &self.tile_zps,
                            &self.tile_steps,
                            &self.r_l2,
                            &self.d_hat_l2,
                            &views[g0..g0 + g],
                            &mut outs,
                        );
                        add_gamma(&mut outs, &prepared[g0..g0 + g]);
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
                                acc.push(pp, v, e);
                            }
                        }
                    }
                    p = q;
                }
                return;
            }
            let mut pos = start;
            while pos < end {
                let count = (end - pos).min(STREAM_BATCH_DOCS);
                if allowed_ids.is_some() {
                    let buf = &mut bufs[0][..count];
                    for ((p, acc), map) in prepared.iter().zip(accs.iter_mut()).zip(maps) {
                        self.score_candidates_into(tier, p, allowed_ids, pos, count, buf);
                        for (j, &(v, e)) in buf.iter().enumerate() {
                            let (v, e) = if M::IDENTITY {
                                (v, e)
                            } else {
                                map.stage(doc_at(pos + j), v, e)
                            };
                            acc.push(pos + j, v, e);
                        }
                    }
                    pos += count;
                    continue;
                }
                for g0 in (0..nq).step_by(MAX_BATCH_Q) {
                    let g = (nq - g0).min(MAX_BATCH_Q);
                    let mut outs: Vec<&mut [(i64, u64)]> =
                        bufs[..g].iter_mut().map(|b| &mut b[..count]).collect();
                    score_tiles_batch_tracked_with_tier(
                        tier,
                        pos / TILE_DOCS,
                        count.div_ceil(TILE_DOCS),
                        count,
                        self.n_blocks,
                        &self.tile_codes,
                        &self.tile_zps,
                        &self.tile_steps,
                        &self.r_l2,
                        &self.d_hat_l2,
                        &views[g0..g0 + g],
                        &mut outs,
                    );
                    add_gamma(&mut outs, &prepared[g0..g0 + g]);
                    for ((acc, buf), map) in accs[g0..g0 + g]
                        .iter_mut()
                        .zip(&bufs[..g])
                        .zip(&maps[g0..g0 + g])
                    {
                        // Unfiltered: position == doc.
                        map.push_range(acc, pos, |j| pos + j, &buf[..count]);
                    }
                }
                pos += count;
            }
        };
        let accs = if parallel && m >= 8192 {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = ((m / (n_threads * 4)).clamp(1024, 4096)).next_multiple_of(TILE_DOCS);
            (0..m.div_ceil(chunk_size))
                .into_par_iter()
                .fold(new_accs, |mut accs, ci| {
                    let start = ci * chunk_size;
                    scan_range(&mut accs, start, (start + chunk_size).min(m));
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
            scan_range(&mut accs, 0, m);
            accs
        };
        accs.into_iter().map(|a| a.finalize(m)).collect()
    }

    /// Certified 100%-exact Top-k search from an exact `i16` query vector (`len == logical_dim`).
    pub fn search_i16(&self, q_i16: &[i16], k: usize, parallel: bool) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        Ok(self.search_indexed_i16(&q_padded, None, k, parallel))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f32` query vector.
    pub fn search_filtered_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: &[usize],
        k: usize,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, parallel))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an `f64` query vector.
    pub fn search_filtered_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: &[usize],
        k: usize,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, parallel))
    }

    /// Certified 100%-exact Top-k search restricted to `allowed_ids` from an exact `i16` query.
    pub fn search_filtered_i16(
        &self,
        q_i16: &[i16],
        allowed_ids: &[usize],
        k: usize,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_i16_query(q_i16)?;
        self.validate_allowed_ids(allowed_ids)?;
        Ok(self.search_indexed_i16(&q_padded, Some(allowed_ids), k, parallel))
    }

    /// Certified 100%-exact Top-k search restricted to a boolean mask `[n_docs]`.
    pub fn search_filtered_mask_f32(
        &self,
        query_f32: &[f32],
        allowed_mask: &[bool],
        k: usize,
        parallel: bool,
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
        Ok(self.search_indexed_i16(&q_padded, Some(&allowed_ids), k, parallel))
    }

    /// Maximal Marginal Relevance (MMR) search over `fetch_k` exact `i16`-rescored candidates.
    pub fn search_mmr_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids,
            k,
            fetch_k,
            lambda_mult,
            parallel,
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
        parallel: bool,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids,
            k,
            fetch_k,
            lambda_mult,
            parallel,
            &BySlot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_mmr_padded_i16<T: TieOrder>(
        &self,
        q_padded: &[i16],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        parallel: bool,
        tie: &T,
    ) -> Result<SearchResult> {
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let eff_fetch = fetch_k.max(k);
        let base_res = match allowed_ids {
            Some(ids) => {
                self.validate_allowed_ids(ids)?;
                self.search_indexed_i16_timed(
                    q_padded,
                    Some(ids),
                    eff_fetch,
                    parallel,
                    None,
                    &Identity,
                    0,
                    tie,
                )
            }
            None => self.search_indexed_i16_timed(
                q_padded, None, eff_fetch, parallel, None, &Identity, 0, tie,
            ),
        };
        if k == 0 || base_res.indices.is_empty() {
            return Ok(SearchResult {
                indices: Vec::new(),
                scores: Vec::new(),
                raw_scores_i64: Vec::new(),
                cert: SearchCertificate {
                    k: 0,
                    ties_beyond_k: 0,
                    ..base_res.cert
                },
            });
        }

        let m = base_res.indices.len();
        let out_k = k.min(m);
        let mut cand_vecs: Vec<Vec<i16>> = Vec::with_capacity(m);
        let mut cand_norms: Vec<f64> = Vec::with_capacity(m);
        let mut scratch = vec![0i16; self.padded_dim];
        for &idx in &base_res.indices {
            let v = self
                .exact
                .doc_slice(idx, self.padded_dim, &mut scratch)
                .to_vec();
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

        Ok(SearchResult {
            indices,
            scores,
            raw_scores_i64,
            cert: SearchCertificate {
                k: out_k,
                // MMR re-ranks with its own `k` and has no score cut.
                ties_beyond_k: 0,
                ..base_res.cert
            },
        })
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
