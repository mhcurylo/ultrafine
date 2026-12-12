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
use crate::simd::{
    dot_i16_i16, dot_i16_le_bytes, score_doc_in_tile_i16, score_filtered_tracked_with_tier,
    score_tiles_tracked_with_tier, tile_code_offset, SimdTier, QUADS_PER_BLOCK, TILE_BLOCK_BYTES,
    TILE_DOCS,
};

/// Fixed block size for asymmetric blockwise INT8 quantization (`32` dims/block).
pub const BLOCK_SIZE: usize = 32;

/// Fixed-point integer scale for reference vectors (`i16::MAX = 32767`, guarantees
/// `[-1.0, 1.0]` fits strictly inside `[-32767, 32767]` with zero overflow).
pub const S_REF: i64 = 32767;

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization
const STAGE15_REFINE_THRESHOLD: usize = 64;
/// Exact rows hinted (`madvise(WILLNEED)`) ahead of the second-pass reads.
const PREFETCH_WINDOW: usize = 256;
/// Order of two candidates whose exact keys are equal (roadmap 16c), applied only in Pass 2
/// (the boundary cut and the final sort). Pass 1 never decides a tie at the `k`-th key (a pruned
/// doc has `k` keys strictly above it, a sure winner at most `k` keys `≥` its own), so any
/// strict order here yields an exact top-`k` under `(key desc, tie)`.
///
/// It also carries the [`TiePolicy`] for the `k`-th key's tie class (16d), so every Pass-2 entry
/// point that takes a tie order takes the policy with it.
pub(crate) trait TieOrder: Sync {
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering;
    #[inline]
    fn policy(&self) -> TiePolicy {
        TiePolicy::Cut
    }
}

/// What a top-`k` search does with the tie class of the `k`-th exact key (roadmap 16d). Parsed
/// once at the boundary (`SearchOptions::tie_policy`); invalid combinations never get here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiePolicy {
    /// Exactly `k` hits under `(key desc, tie order)`.
    #[default]
    Cut,
    /// Every candidate whose key is `>= key_k`, unbounded.
    IncludeAll,
    /// [`TiePolicy::IncludeAll`] cut to this many hits in total (invariant: `> k`).
    IncludeUpTo(usize),
}

/// `VerifiedIndex` order: the slot is the identifier at this layer.
pub(crate) struct BySlot;

impl TieOrder for BySlot {
    #[inline]
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        a.cmp(&b)
    }
}

pub(crate) const STREAM_BATCH_DOCS: usize = TILE_DOCS * 8;
const UFV1_MAGIC: &[u8; 8] = b"UFV1\0\0\0\0";
const UFV2_MAGIC: &[u8; 8] = b"UFV2\0\0\0\0";
const UFV3_MAGIC: &[u8; 8] = b"UFV3\0\0\0\0";
const UFV1_VERSION: u32 = 1;
const UFV2_VERSION: u32 = 2;
const UFV3_VERSION: u32 = 3;
const UFV1_HEADER_LEN: usize = 36;
const UFV2_HEADER_LEN: usize = 40;
const UFV3_HEADER_LEN: usize = 44;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

/// Validate that all `f32` coordinates are finite.
#[inline]
pub fn validate_finite_f32(src: &[f32]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Validate that all `f64` coordinates are finite.
#[inline]
pub fn validate_finite_f64(src: &[f64]) -> Result<()> {
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
    }
    Ok(())
}

/// Quantize `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding trailing
/// elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f32_to_i16_padded(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped as f64 * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Quantize `f64` `src` (`logical_dim`) into `dst` (`padded_dim >= logical_dim`), zero-padding
/// trailing elements. Rejects any `NaN`/`Inf` coordinate.
#[inline]
pub fn quantize_f64_to_i16_padded(src: &[f64], dst: &mut [i16]) -> Result<()> {
    if dst.len() < src.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    for (idx, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(UltrafineError::NonFiniteVector { index: idx });
        }
        let clamped = x.clamp(-1.0, 1.0);
        let scaled = (clamped * (S_REF as f64)).round_ties_even() as i64;
        dst[idx] = scaled.clamp(-S_REF, S_REF) as i16;
    }
    dst[src.len()..].fill(0);
    Ok(())
}

/// Convert a single `f32` vector (typically L2-normalized in `[-1, 1]`) to exact `i16` reference.
/// Uses `round_ties_even` (`f32::round_ties_even` matches NumPy `np.rint`).
#[inline]
pub fn quantize_f32_to_i16(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(UltrafineError::DimMismatch {
            expected: src.len(),
            got: dst.len(),
        });
    }
    quantize_f32_to_i16_padded(src, dst)
}

/// Exact reference vector backing store (in-memory, disk-backed `mmap`, or hybrid `mmap + delta`).
pub enum ExactStore {
    Memory(Vec<i16>),
    Mmap {
        mmap: Mmap,
        path: PathBuf,
    },
    MmapPlusDelta {
        base_mmap: Mmap,
        base_path: PathBuf,
        base_docs: usize,
        delta_i16: Vec<i16>,
    },
}

impl ExactStore {
    #[inline]
    pub fn doc_slice<'a>(
        &'a self,
        doc_idx: usize,
        padded_dim: usize,
        scratch: &'a mut [i16],
    ) -> &'a [i16] {
        match self {
            ExactStore::Memory(buf) => {
                let start = doc_idx * padded_dim;
                &buf[start..start + padded_dim]
            }
            ExactStore::Mmap { mmap, .. } => {
                let byte_start = doc_idx * padded_dim * 2;
                let bytes = &mmap[byte_start..byte_start + padded_dim * 2];
                for (dst, chunk) in scratch.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                    *dst = i16::from_le_bytes(*chunk);
                }
                scratch
            }
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    let byte_start = doc_idx * padded_dim * 2;
                    let bytes = &base_mmap[byte_start..byte_start + padded_dim * 2];
                    for (dst, chunk) in scratch.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                        *dst = i16::from_le_bytes(*chunk);
                    }
                    scratch
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    &delta_i16[start..start + padded_dim]
                }
            }
        }
    }

    /// Hint the kernel to page in the exact rows `docs` (mmap-backed rows only) before they
    /// are read, so a cold-cache second pass overlaps its page faults instead of taking them
    /// one at a time. `madvise(MADV_WILLNEED)` per row; advisory, so errors are ignored and
    /// results never depend on it. Cold arxiv 1M: exact pass 3.36 ms -> 0.61 ms per query.
    pub fn prefetch_rows(&self, docs: &[usize], padded_dim: usize) {
        let (mmap, base_docs) = match self {
            ExactStore::Memory(_) => return,
            ExactStore::Mmap { mmap, .. } => (mmap, usize::MAX),
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                ..
            } => (base_mmap, *base_docs),
        };
        // Coalesce rows that touch the same or adjacent 4 KiB granule into one call (memmap2
        // page-aligns the start itself; 4 KiB never over-merges on 16 KiB-page systems).
        const GRANULE: usize = 4096;
        let row = padded_dim * 2;
        let flush = |start: usize, end: usize| {
            #[cfg(unix)]
            let _ = mmap.advise_range(memmap2::Advice::WillNeed, start, end - start);
            #[cfg(not(unix))]
            let _ = (mmap, start, end);
        };
        let mut cur: Option<(usize, usize)> = None;
        for &d in docs.iter().filter(|&&d| d < base_docs) {
            let (s, e) = (d * row, d * row + row);
            match cur {
                Some((cs, ce)) if s / GRANULE <= ce.div_ceil(GRANULE) && s >= cs => {
                    cur = Some((cs, ce.max(e)));
                }
                Some((cs, ce)) => {
                    flush(cs, ce);
                    cur = Some((s, e));
                }
                None => cur = Some((s, e)),
            }
        }
        if let Some((cs, ce)) = cur {
            flush(cs, ce);
        }
    }

    #[inline]
    pub fn dot_i16(&self, doc_idx: usize, padded_dim: usize, q_padded: &[i16]) -> i64 {
        match self {
            ExactStore::Memory(buf) => {
                let start = doc_idx * padded_dim;
                dot_i16_i16(q_padded, &buf[start..start + padded_dim])
            }
            ExactStore::Mmap { mmap, .. } => {
                let byte_start = doc_idx * padded_dim * 2;
                dot_i16_le_bytes(q_padded, &mmap[byte_start..byte_start + padded_dim * 2])
            }
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    let byte_start = doc_idx * padded_dim * 2;
                    dot_i16_le_bytes(
                        q_padded,
                        &base_mmap[byte_start..byte_start + padded_dim * 2],
                    )
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    dot_i16_i16(q_padded, &delta_i16[start..start + padded_dim])
                }
            }
        }
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            ExactStore::Memory(buf) => buf.len() * 2,
            ExactStore::Mmap { mmap, .. } => mmap.len(),
            ExactStore::MmapPlusDelta {
                base_mmap,
                delta_i16,
                ..
            } => base_mmap.len() + delta_i16.len() * 2,
        }
    }

    #[must_use]
    pub fn is_mmap(&self) -> bool {
        matches!(
            self,
            ExactStore::Mmap { .. } | ExactStore::MmapPlusDelta { .. }
        )
    }
}

/// Low-level Top-k trichotomy partition mirroring `Ultrafine.TopKGuardrail.TopKResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKPartition {
    pub sure_winners: Vec<usize>,
    pub boundary: Vec<usize>,
    pub tau: i64,
    pub sigma: i64,
    pub pruned_count: usize,
}

/// Per-query mathematical certificate emitted with every `search` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchCertificate {
    pub k: usize,
    pub total_docs: usize,
    pub sure_winners_count: usize,
    pub boundary_rescore_count: usize,
    pub exact_reads_performed: usize,
    pub pruned_count: usize,
    pub certified_zero_read: bool,
    pub tau: i64,
    pub sigma: i64,
    /// Candidates whose exact key equals the `k`-th returned key but that were not returned
    /// (16d). `0` when fewer than `k` candidates exist or under `TiePolicy::IncludeAll`.
    pub ties_beyond_k: usize,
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
    /// integer Dot / L2 map of step 17.2 needs it; persisted so an mmap open never scans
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

/// Maintain a small descending top-`cap` buffer of `i64` values (matches Lean `insertTopDesc`).
#[inline]
fn insert_top_desc(buf: &mut Vec<i64>, cap: usize, v: i64) {
    debug_assert!(cap > 0);
    if buf.len() == cap && v <= *buf.last().unwrap() {
        return;
    }
    let pos = buf.partition_point(|&x| x >= v);
    if buf.len() == cap {
        buf.pop();
    }
    buf.insert(pos, v);
}

#[inline]
fn merge_top_desc(dst: &mut Vec<i64>, src: &[i64], cap: usize) {
    for &v in src {
        insert_top_desc(dst, cap, v);
    }
}

/// Per-doc record of the integer Dot / L2 map (roadmap 17.2): one 16-byte stream per doc, so
/// Stage 1 touches one extra cache line per 4 docs, not two separate columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DocRec {
    /// Q20.20 norm `N_d` (`< 2^40`).
    pub(crate) norm_q20: u64,
    /// `U_d = ||u_d||^2` of the reference `i16` row (`<= u_sq_bound(dim) < 2^32`).
    pub(crate) u_sq: u32,
}

/// How Stage-1 dot intervals and exact dots become ranking keys. Cosine is the identity; Dot
/// and L2 are the exact integer maps of [`IntMap`]. Monomorphized, so the cosine scan compiles
/// to exactly the code it had before 17.2.
pub(crate) trait ScoreMap: Sync {
    /// `true` only for [`Identity`]: Stage-1 centres are then dot estimates themselves.
    const IDENTITY: bool;
    /// Map a tracked dot interval `D in [v - e, v + e]` of doc `doc` to a tracked `i64` key
    /// interval that encloses (a monotone image of) the doc's exact key.
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64);
    /// The exact ranking key of doc `doc` given its exact dot `D = <u_q, u_d>`.
    fn exact(&self, doc: usize, dot: i64) -> i128;
    /// Map and push one scored slice: `buf[j]` is position `pos0 + j`, doc `doc_of(j)`.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        for (j, &(v, e)) in buf.iter().enumerate() {
            let (v, e) = if Self::IDENTITY {
                (v, e)
            } else {
                self.stage(doc_of(j), v, e)
            };
            acc.push(pos0 + j, v, e);
        }
    }
}

/// Cosine: the key is the dot itself.
pub(crate) struct Identity;

impl ScoreMap for Identity {
    const IDENTITY: bool = true;
    #[inline(always)]
    fn stage(&self, _doc: usize, v: i64, e: u64) -> (i64, u64) {
        (v, e)
    }
    #[inline(always)]
    fn exact(&self, _doc: usize, dot: i64) -> i128 {
        i128::from(dot)
    }
}

/// Exact integer Dot / L2 keys over Q20.20 norms (no floats).
///
/// With `D = <u_q, u_d>` the exact `i16` dot, the keys are
/// - Dot: `K = N_d * D` (the query factor `N_q >= 0` is common to every doc),
/// - L2:  `K = 2 N_q N_d D - N_d^2 U_d` (`= -(||N_q u_q - N_d u_d||^2) + N_q^2 U_q`, so larger is
///   nearer),
///
/// both exact in `i128`. Stage 1 maps `D in [v - e, v + e]` to the exact interval
/// `[c - r, c + r]` and then shifts it by one per-query `s` so it fits the `i64`
/// `StreamingTopK`: centre `c >> s` (floor), radius `(r >> s) + 2`. Since
/// `floor(c / 2^s) - floor(r / 2^s) - 1 <= floor((c - r) / 2^s)` (and symmetrically above), the
/// shifted interval encloses `K >> s`, and `K_a >> s > K_b >> s` implies `K_a > K_b`: the
/// enclosure is exact, only coarser. Pass 2 ranks by the full `i128` `K`.
pub(crate) struct IntMap<'a, const L2: bool> {
    recs: &'a [DocRec],
    /// L2 only: `2 N_q` (`< 2^41`).
    a: i64,
    shift: u32,
}

/// What a store passes to build a per-query [`IntMap`] (`L2 = false`: Dot).
#[derive(Clone, Copy)]
pub(crate) struct IntMapSpec<'a, const L2: bool> {
    pub(crate) recs: &'a [DocRec],
    /// Upper bound on `N_d` over every doc (a running maximum is fine).
    pub(crate) max_norm_q20: u64,
}

/// Builds the per-query map once the query is prepared (the shift depends on its error terms).
pub(crate) trait MapSpec: Sync {
    type Map: ScoreMap;
    fn build(&self, idx: &VerifiedIndex, p: &PreparedQuery, n_q: u64) -> Self::Map;
}

impl MapSpec for Identity {
    type Map = Identity;
    fn build(&self, _idx: &VerifiedIndex, _p: &PreparedQuery, _n_q: u64) -> Identity {
        Identity
    }
}

impl<'a, const L2: bool> MapSpec for IntMapSpec<'a, L2> {
    type Map = IntMap<'a, L2>;
    fn build(&self, idx: &VerifiedIndex, p: &PreparedQuery, n_q: u64) -> IntMap<'a, L2> {
        // |D| <= sqrt(U_q U_d) <= U (both rows are quantized unit vectors), and every Stage-1 /
        // Stage-1.5 error is `e <= q_res_l2 * max d_hat_l2 + q_l2 * max r_l2`; soundness gives
        // |v| <= |D| + e, so |v| + e <= B = U + 2 e_max.
        let (max_r, max_dh) = idx.max_rd();
        let u = u128::from(u_sq_bound(idx.logical_dim));
        let e_max =
            u128::from(p.q_res_l2) * u128::from(max_dh) + u128::from(p.q_l2) * u128::from(max_r);
        let b = u + 2 * e_max;
        let n = u128::from(self.max_norm_q20);
        let a: u128 = if L2 { 2 * u128::from(n_q) } else { 1 };
        // |c| + r <= a n B + (L2) n^2 U = M  (~2^115 at the extremes: N < 2^40, B < 2^34).
        let m = a
            .checked_mul(n)
            .and_then(|x| x.checked_mul(b))
            .and_then(|x| x.checked_add(if L2 { n * n * u } else { 0 }))
            .expect("integer map bound fits u128");
        let shift = (128 - m.leading_zeros()).saturating_sub(61);
        IntMap {
            recs: self.recs,
            a: i64::try_from(a).expect("2 N_q < 2^41"),
            shift,
        }
    }
}

impl<const L2: bool> ScoreMap for IntMap<'_, L2> {
    const IDENTITY: bool = false;
    #[inline(always)]
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64) {
        self.stage_rec(self.recs[doc], v, e)
    }
    /// Lazy upper-bound pruning: the exact key is monotone non-decreasing in `D` (`a, N_d >= 0`),
    /// so `ub = key(v + e)` is its exact upper bound. A doc with `ub < cutoff * 2^s`, i.e.
    /// `floor(ub / 2^s) < cutoff`, is skipped before the full `(c, r)` map and both shifts; this
    /// prunes a superset of what the shifted `hi < cutoff` test in `push` would (`floor(ub/2^s)
    /// <= (c >> s) + (r >> s) + 1`) and is sound for the same reason: `cutoff * 2^s` is at most
    /// the exact key of a doc already held. Results are unchanged (exact); prune counts can only
    /// rise. `cutoff << s` is recomputed only when the running cutoff moves.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        // Live cutoffs are Stage-1 values (`|x| < 2^61 + 3`), so `x << s` stays below the `u128`
        // bound `M`; the not-yet-pruning sentinel maps to `i128::MIN`.
        let shl = |c: i64| {
            if c == i64::MIN {
                i128::MIN
            } else {
                i128::from(c) << self.shift
            }
        };
        let mut cut = acc.running_cutoff();
        let mut tau = shl(cut);
        for (j, &(v, e)) in buf.iter().enumerate() {
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = shl(c);
            }
            let rec = self.recs[doc_of(j)];
            if self.key(rec, v + e as i64) < tau {
                continue;
            }
            let (v, e) = self.stage_rec(rec, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    #[inline(always)]
    fn exact(&self, doc: usize, dot: i64) -> i128 {
        self.key(self.recs[doc], dot)
    }
}

impl<const L2: bool> IntMap<'_, L2> {
    /// The exact key at dot `d` (`|d| < 2^37`): Dot `N_d d`, L2 `N_d (a d - N_d U_d)`.
    #[inline(always)]
    fn key(&self, rec: DocRec, d: i64) -> i128 {
        let n = i128::from(rec.norm_q20);
        if L2 {
            (i128::from(self.a) * i128::from(d) - n * i128::from(rec.u_sq)) * n
        } else {
            n * i128::from(d)
        }
    }

    #[inline(always)]
    fn stage_rec(&self, rec: DocRec, v: i64, e: u64) -> (i64, u64) {
        let n = i128::from(rec.norm_q20);
        let (c, r) = if L2 {
            // `c = N_d (a v - N_d U_d)`, `r = N_d (a e)`: the inner terms are widening 64 x 64
            // products (`a < 2^41`, `|v|, e < 2^36`, `N_d < 2^40`, `U_d < 2^32`), leaving two
            // 128 x 64 products per doc. Same exact integers as `a N_d v - N_d^2 U_d`, `a N_d e`.
            let t = i128::from(self.a) * i128::from(v) - n * i128::from(rec.u_sq);
            let ae = i128::from(self.a) * i128::from(e);
            (t * n, ae * n)
        } else {
            // Widening 64 x 64 -> 128 products.
            (n * i128::from(v), n * i128::from(e))
        };
        // `|c| + r <= M < 2^s 2^61`, so both ends `(c >> s) -+ ((r >> s) + 2)` lie in
        // `(-2^61 - 4, 2^61 + 2)`: Lean `MetricGuardrail.shift_range`.
        ((c >> self.shift) as i64, ((r >> self.shift) as u64) + 2)
    }
}

pub(crate) struct StreamingPartition {
    pub(crate) sure_winners: Vec<(usize, i64)>,
    pub(crate) boundary: Vec<usize>,
    pub(crate) tau: i64,
    pub(crate) sigma: i64,
    pub(crate) pruned_count: usize,
}

pub(crate) struct StreamingTopK {
    eff_k: usize,
    allow_prune: bool,
    top_lo: Vec<i64>,
    top_hi: Vec<i64>,
    min_lo: i64,
    running_cutoff: i64,
    survivors: Vec<(usize, i64, u64)>,
}

impl StreamingTopK {
    #[inline]
    pub(crate) fn new(eff_k: usize, total_m: usize) -> Self {
        Self {
            eff_k,
            allow_prune: total_m > eff_k,
            top_lo: Vec::with_capacity(eff_k),
            top_hi: Vec::with_capacity(eff_k + 1),
            min_lo: i64::MAX,
            running_cutoff: i64::MIN,
            survivors: Vec::with_capacity((eff_k * 8).clamp(64, 1024)),
        }
    }

    /// `hi < running_cutoff` is pruned by [`Self::push`] (`i64::MIN` until pruning starts).
    #[inline(always)]
    pub(crate) fn running_cutoff(&self) -> i64 {
        self.running_cutoff
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, pos: usize, v: i64, e: u64) {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if hi < self.running_cutoff {
            return;
        }
        if lo < self.min_lo {
            self.min_lo = lo;
        }
        let mut updated = false;
        if self.top_lo.len() < self.eff_k || lo > *self.top_lo.last().unwrap() {
            insert_top_desc(&mut self.top_lo, self.eff_k, lo);
            updated = true;
        }
        if self.top_hi.len() < self.eff_k + 1 || hi > *self.top_hi.last().unwrap() {
            insert_top_desc(&mut self.top_hi, self.eff_k + 1, hi);
            updated = true;
        }
        if updated
            && self.allow_prune
            && self.top_lo.len() == self.eff_k
            && self.top_hi.len() == self.eff_k + 1
        {
            self.running_cutoff = (*self.top_lo.last().unwrap()).min(*self.top_hi.last().unwrap());
        }
        self.survivors.push((pos, v, e));
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        merge_top_desc(&mut self.top_lo, &other.top_lo, self.eff_k);
        merge_top_desc(&mut self.top_hi, &other.top_hi, self.eff_k + 1);
        if other.min_lo < self.min_lo {
            self.min_lo = other.min_lo;
        }
        if self.allow_prune
            && self.top_lo.len() == self.eff_k
            && self.top_hi.len() == self.eff_k + 1
        {
            self.running_cutoff = (*self.top_lo.last().unwrap()).min(*self.top_hi.last().unwrap());
        }
        let cutoff = self.running_cutoff;
        self.survivors.retain(|&(_, v, e)| v + e as i64 >= cutoff);
        self.survivors.extend(
            other
                .survivors
                .into_iter()
                .filter(|&(_, v, e)| v + e as i64 >= cutoff),
        );
    }

    #[inline]
    pub(crate) fn finalize(self, total_m: usize) -> StreamingPartition {
        let tau = *self.top_lo.last().unwrap_or(&0);
        let sigma = if total_m <= self.eff_k {
            self.min_lo - 1
        } else {
            *self.top_hi.last().unwrap_or(&0)
        };

        let mut count_lo_ge = 0usize;
        let mut count_hi_gt = 0usize;
        for &(_, v, e) in &self.survivors {
            let e_i = e as i64;
            if v - e_i >= tau {
                count_lo_ge += 1;
            }
            if v + e_i > sigma {
                count_hi_gt += 1;
            }
        }
        let use_tau = count_lo_ge >= self.eff_k;
        let use_sigma = count_hi_gt <= self.eff_k;

        let mut sure_winners = Vec::with_capacity(self.eff_k);
        let mut boundary = Vec::new();
        for &(pos, v, e) in &self.survivors {
            let e_i = e as i64;
            let lo = v - e_i;
            let hi = v + e_i;
            if use_sigma && lo > sigma {
                sure_winners.push((pos, v));
            } else if !(use_tau && hi < tau) {
                boundary.push(pos);
            }
        }
        let pruned_count = total_m - sure_winners.len() - boundary.len();
        StreamingPartition {
            sure_winners,
            boundary,
            tau,
            sigma,
            pruned_count,
        }
    }
}

/// Verified Top-k trichotomy matching `Ultrafine.TopKGuardrail.certifyTopK` bit-for-bit.
///
/// Validates `count(lo >= tau) >= k` and `count(hi > sigma) <= k` directly before classifying
/// any index as `sure_winners` (`W_sure`) or pruned (`L_sure`).
#[must_use]
pub fn certify_topk_scores(k: usize, scores: &[(i64, u64)]) -> TopKPartition {
    let n = scores.len();
    if n == 0 || k == 0 {
        return TopKPartition {
            sure_winners: Vec::new(),
            boundary: Vec::new(),
            tau: 0,
            sigma: 0,
            pruned_count: n,
        };
    }

    let mut top_lo: Vec<i64> = Vec::with_capacity(k);
    let mut top_hi: Vec<i64> = Vec::with_capacity(k + 1);
    let mut min_lo: i64 = i64::MAX;

    for &(v, e) in scores {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if lo < min_lo {
            min_lo = lo;
        }
        insert_top_desc(&mut top_lo, k, lo);
        insert_top_desc(&mut top_hi, k + 1, hi);
    }

    let tau = *top_lo.last().unwrap_or(&0);
    let sigma = if n <= k {
        min_lo - 1
    } else {
        *top_hi.last().unwrap_or(&0)
    };

    partition_with_thresholds(k, tau, sigma, scores)
}

/// Threshold-validated partitioner matching `Ultrafine.TopKGuardrail.certifyTopKWithThresholds`.
#[must_use]
pub fn partition_with_thresholds(
    k: usize,
    tau: i64,
    sigma: i64,
    scores: &[(i64, u64)],
) -> TopKPartition {
    let mut count_lo_ge: usize = 0;
    let mut count_hi_gt: usize = 0;
    for &(v, e) in scores {
        let e_i = e as i64;
        if v - e_i >= tau {
            count_lo_ge += 1;
        }
        if v + e_i > sigma {
            count_hi_gt += 1;
        }
    }
    let use_tau = count_lo_ge >= k;
    let use_sigma = count_hi_gt <= k;

    let mut sure_winners = Vec::with_capacity(k);
    let mut boundary = Vec::new();
    let mut pruned_count = 0usize;

    for (idx, &(v, e)) in scores.iter().enumerate() {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if use_sigma && lo > sigma {
            sure_winners.push(idx);
        } else if use_tau && hi < tau {
            pruned_count += 1;
        } else {
            boundary.push(idx);
        }
    }

    TopKPartition {
        sure_winners,
        boundary,
        tau,
        sigma,
        pruned_count,
    }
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

/// Upper bound on `||u||_2^2` for a unit vector quantized to `i16` at `dim` coordinates.
///
/// Each coordinate is `round(S_REF * x_i)` of an `f64` unit vector, so it is off by at most
/// `1/2 + eps`, giving `||u|| <= S_REF + sqrt(dim)/2 + eps`. With `h = ceil((isqrt(dim)+1)/2)`
/// (> `sqrt(dim)/2`) and one unit for `eps`, the bound is `(S_REF + h + 1)^2`. This is slightly
/// above `S_REF^2`, so the step 17.2 shift must use it (or the actual max), never `S_REF^2`.
#[must_use]
pub fn u_sq_bound(dim: usize) -> u64 {
    let h = ((dim as u64).isqrt() + 1).div_ceil(2);
    let n = S_REF as u64 + h + 1;
    n * n
}

/// Exact `||u||_2^2` of one `i16` row.
fn row_u_sq(row: &[i16]) -> u64 {
    row.iter()
        .map(|&x| (i64::from(x) * i64::from(x)) as u64)
        .sum()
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

fn pack_horizontal_to_tiles(
    n_docs: usize,
    padded_dim: usize,
    n_blocks: usize,
    codes_u8: &[u8],
    zps: &[i16],
    steps: &[u16],
) -> (usize, Vec<i8>, Vec<i16>, Vec<u16>, Vec<u32>) {
    let n_tiles = n_docs.div_ceil(TILE_DOCS);
    let mut tile_codes = huge_vec(n_tiles * n_blocks * TILE_BLOCK_BYTES, 0i8);
    let mut tile_zps = huge_vec(n_tiles * n_blocks * TILE_DOCS, 0i16);
    let mut tile_steps = huge_vec(n_tiles * n_blocks * TILE_DOCS, 1u16);
    let mut d_hat_l2 = vec![0u32; n_docs];

    for (doc_idx, dhat_out) in d_hat_l2.iter_mut().enumerate() {
        let code_base = doc_idx * padded_dim;
        let blk_base = doc_idx * n_blocks;
        let doc_codes = &codes_u8[code_base..code_base + padded_dim];
        let doc_zps = &zps[blk_base..blk_base + n_blocks];
        let doc_steps = &steps[blk_base..blk_base + n_blocks];

        let mut d_hat_sq_sum: u64 = 0;
        for b in 0..n_blocks {
            let zp = doc_zps[b] as i64;
            let step = doc_steps[b] as i64;
            let blk = &doc_codes[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
            for &c in blk {
                let recon = zp + step * (c as i64);
                d_hat_sq_sum += (recon * recon) as u64;
            }
        }
        *dhat_out = ceilsqrt_u64(d_hat_sq_sum) as u32;
        write_doc_to_tile(
            &mut tile_codes,
            &mut tile_zps,
            &mut tile_steps,
            n_blocks,
            doc_idx / TILE_DOCS,
            doc_idx % TILE_DOCS,
            doc_codes,
            doc_zps,
            doc_steps,
        );
    }

    (n_tiles, tile_codes, tile_zps, tile_steps, d_hat_l2)
}

fn create_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn temp_sibling_path(target: &Path) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = target
        .file_name()
        .expect("target path has file name")
        .to_string_lossy();
    target.with_file_name(format!(".{name}.tmp.{pid}.{id}"))
}

struct UfvLayout {
    n_docs: usize,
    n_blocks: usize,
    codes_bytes: usize,
    blk_elems: usize,
    zps_bytes: usize,
    r_bytes: usize,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
}

fn checked_n_docs(n_docs_u64: u64, padded_dim: usize) -> Result<usize> {
    let max_docs = (usize::MAX / (padded_dim * 2)).min((u64::MAX as usize) / padded_dim.max(1));
    if n_docs_u64 > max_docs as u64 {
        return Err(UltrafineError::CorruptIndex(
            "index size overflow".to_string(),
        ));
    }
    Ok(n_docs_u64 as usize)
}

fn checked_ufv_layout(header_len: usize, n_docs_u64: u64, padded_dim: usize) -> Result<UfvLayout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let n_docs = checked_n_docs(n_docs_u64, padded_dim)?;
    let codes_bytes = n_docs * padded_dim;
    let blk_elems = n_docs * n_blocks;
    let zps_bytes = blk_elems * 2;
    let r_bytes = n_docs * 4;
    let expected_ufv_len = (header_len as u64)
        .checked_add(codes_bytes as u64 + (zps_bytes as u64) * 2 + r_bytes as u64)
        .ok_or_else(|| UltrafineError::CorruptIndex("ufv file size overflow".to_string()))?;
    let expected_exact_bytes = codes_bytes * 2;
    Ok(UfvLayout {
        n_docs,
        n_blocks,
        codes_bytes,
        blk_elems,
        zps_bytes,
        r_bytes,
        expected_ufv_len,
        expected_exact_bytes,
    })
}

struct CompactedTiles {
    n_tiles: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
}

struct Ufv3Layout {
    n_docs: usize,
    n_blocks: usize,
    n_tiles: usize,
    tile_codes_bytes: usize,
    tile_meta_elems: usize,
    tile_meta_bytes: usize,
    r_bytes: usize,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
}

fn checked_ufv3_layout(n_docs_u64: u64, padded_dim: usize) -> Result<Ufv3Layout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let n_docs = checked_n_docs(n_docs_u64, padded_dim)?;
    let n_tiles = n_docs.div_ceil(TILE_DOCS);
    let tile_codes_bytes = n_tiles * n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_elems = n_tiles * n_blocks * TILE_DOCS;
    let tile_meta_bytes = tile_meta_elems * 2;
    let r_bytes = n_docs * 4;
    let expected_ufv_len = (UFV3_HEADER_LEN as u64)
        + tile_codes_bytes as u64
        + (tile_meta_bytes as u64) * 2
        + (r_bytes as u64) * 4;
    let expected_exact_bytes = n_docs * padded_dim * 2;
    Ok(Ufv3Layout {
        n_docs,
        n_blocks,
        n_tiles,
        tile_codes_bytes,
        tile_meta_elems,
        tile_meta_bytes,
        r_bytes,
        expected_ufv_len,
        expected_exact_bytes,
    })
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

        let mut c_u8 = vec![0u8; self.padded_dim];
        let mut z_loc = vec![0i16; self.n_blocks];
        let mut s_loc = vec![0u16; self.n_blocks];
        let (r, dh, u) =
            quantize_doc_i16(padded_doc, self.n_blocks, &mut c_u8, &mut z_loc, &mut s_loc);
        write_doc_to_tile(
            &mut self.tile_codes,
            &mut self.tile_zps,
            &mut self.tile_steps,
            self.n_blocks,
            tile,
            lane,
            &c_u8,
            &z_loc,
            &s_loc,
        );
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

    /// Persist the compressed index (`index.ufv` in `UFV3` format) and exact fallback vectors
    /// (`exact_i16.bin`) to `dir` atomically via temp-file + `fs::rename`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        write_ufv3_file(
            &dir.join("index.ufv"),
            self.logical_dim,
            self.padded_dim,
            self.n_docs,
            &self.tile_codes,
            &self.tile_zps,
            &self.tile_steps,
            &self.r_l2,
            &self.d_hat_l2,
            &self.u_sq,
        )?;
        let exact_path = dir.join("exact_i16.bin");

        // Check if exact_i16.bin is already identical (pure Mmap in same dir, no delta).
        let same_exact_file = match &self.exact {
            ExactStore::Mmap { path, .. } => {
                matches!(
                    (fs::canonicalize(&exact_path), fs::canonicalize(path)),
                    (Ok(a), Ok(b)) if a == b
                )
            }
            ExactStore::Memory(_) | ExactStore::MmapPlusDelta { .. } => false,
        };

        if !same_exact_file {
            let exact_tmp = temp_sibling_path(&exact_path);
            {
                let ef = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&exact_tmp)?;
                let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
                let mut buf = Vec::with_capacity(65536);
                match &self.exact {
                    ExactStore::Mmap { mmap, .. } => {
                        ew.write_all(&mmap[..])?;
                    }
                    ExactStore::MmapPlusDelta {
                        base_mmap,
                        delta_i16,
                        ..
                    } => {
                        ew.write_all(&base_mmap[..])?;
                        for chunk in delta_i16.chunks(32768) {
                            buf.clear();
                            for &v in chunk {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                            ew.write_all(&buf)?;
                        }
                    }
                    ExactStore::Memory(vec) => {
                        for chunk in vec.chunks(32768) {
                            buf.clear();
                            for &v in chunk {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                            ew.write_all(&buf)?;
                        }
                    }
                }
                ew.flush()?;
                crate::durable::sync_all(&ew.into_inner().expect("flushed BufWriter"))?;
            }
            fs::rename(&exact_tmp, &exact_path)?;
        }

        Ok(())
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
            exact,
        })
    }

    /// Load a persisted index from `dir` (`index.ufv` + `exact_i16.bin`) supporting `UFV1`,
    /// `UFV2`, and `UFV3` with strict header and body validation.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        let ufv_path = dir.join("index.ufv");
        let exact_path = dir.join("exact_i16.bin");

        let ufv_file = File::open(&ufv_path)?;
        let ufv_len = ufv_file.metadata()?.len();
        if ufv_len < UFV1_HEADER_LEN as u64 {
            return Err(UltrafineError::CorruptIndex(
                "index.ufv truncated header".to_string(),
            ));
        }

        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, ufv_file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;

        if &magic == UFV3_MAGIC {
            if ufv_len < UFV3_HEADER_LEN as u64 {
                return Err(UltrafineError::CorruptIndex(
                    "index.ufv truncated UFV3 header".to_string(),
                ));
            }
            let mut rest = [0u8; UFV3_HEADER_LEN - 8];
            reader.read_exact(&mut rest)?;
            let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
            if version != UFV3_VERSION {
                return Err(UltrafineError::CorruptIndex(format!(
                    "unsupported UFV3 version {version}"
                )));
            }
            let logical_dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
            let padded_dim = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
            let n_docs_u64 = u64::from_le_bytes(rest[12..20].try_into().unwrap());
            let block_size = u32::from_le_bytes(rest[20..24].try_into().unwrap()) as usize;
            let tile_docs = u32::from_le_bytes(rest[24..28].try_into().unwrap()) as usize;
            let s_ref = i64::from_le_bytes(rest[28..36].try_into().unwrap());
            if logical_dim == 0 || padded_dim != logical_dim.next_multiple_of(BLOCK_SIZE) {
                return Err(UltrafineError::CorruptIndex(format!(
                    "invalid UFV3 dims logical={logical_dim}, padded={padded_dim}"
                )));
            }
            if block_size != BLOCK_SIZE {
                return Err(UltrafineError::CorruptIndex(format!(
                    "block_size mismatch: got {block_size}, expected {BLOCK_SIZE}"
                )));
            }
            if tile_docs != TILE_DOCS {
                return Err(UltrafineError::CorruptIndex(format!(
                    "tile_docs mismatch: got {tile_docs}, expected {TILE_DOCS}"
                )));
            }
            if s_ref != S_REF {
                return Err(UltrafineError::CorruptIndex(format!(
                    "S_REF mismatch: got {s_ref}, expected {S_REF}"
                )));
            }

            let layout = checked_ufv3_layout(n_docs_u64, padded_dim)?;
            if ufv_len != layout.expected_ufv_len {
                return Err(UltrafineError::CorruptIndex(format!(
                    "index.ufv size mismatch: got {ufv_len}, expected {}",
                    layout.expected_ufv_len
                )));
            }

            let mut tile_codes = huge_vec(layout.tile_codes_bytes, 0i8);
            // SAFETY: `i8` and `u8` have identical layout (size 1, alignment 1).
            let raw_codes = unsafe {
                std::slice::from_raw_parts_mut(
                    tile_codes.as_mut_ptr().cast::<u8>(),
                    layout.tile_codes_bytes,
                )
            };
            reader.read_exact(raw_codes)?;

            let mut raw_zps = vec![0u8; layout.tile_meta_bytes];
            reader.read_exact(&mut raw_zps)?;
            let tile_zps: Vec<i16> = raw_zps
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect();

            let mut raw_steps = vec![0u8; layout.tile_meta_bytes];
            reader.read_exact(&mut raw_steps)?;
            let mut tile_steps = Vec::with_capacity(layout.tile_meta_elems);
            for c in raw_steps.as_chunks::<2>().0 {
                let s = u16::from_le_bytes(*c);
                if s == 0 {
                    return Err(UltrafineError::CorruptIndex(
                        "invalid zero step in index.ufv".to_string(),
                    ));
                }
                tile_steps.push(s);
            }

            let mut raw_r = vec![0u8; layout.r_bytes];
            reader.read_exact(&mut raw_r)?;
            let r_l2: Vec<u32> = raw_r
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();

            let mut raw_dh = vec![0u8; layout.r_bytes];
            reader.read_exact(&mut raw_dh)?;
            let d_hat_l2: Vec<u32> = raw_dh
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();

            let mut raw_u = vec![0u8; layout.r_bytes * 2];
            reader.read_exact(&mut raw_u)?;
            let u_sq: Vec<u64> = raw_u
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();

            let exact = open_exact_file(
                exact_path,
                layout.n_docs,
                layout.expected_exact_bytes,
                use_mmap,
            )?;

            return Ok(Self {
                logical_dim,
                padded_dim,
                n_blocks: layout.n_blocks,
                n_docs: layout.n_docs,
                n_tiles: layout.n_tiles,
                tile_codes,
                tile_zps,
                tile_steps,
                r_l2,
                d_hat_l2,
                u_sq,
                max_rd: OnceLock::new(),
                exact,
            });
        }

        let (header_len, logical_dim, padded_dim, n_docs_u64, block_size, s_ref) =
            if &magic == UFV1_MAGIC {
                let mut rest = [0u8; UFV1_HEADER_LEN - 8];
                reader.read_exact(&mut rest)?;
                let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
                if version != UFV1_VERSION {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "unsupported UFV1 version {version}"
                    )));
                }
                let dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                let n_docs = u64::from_le_bytes(rest[8..16].try_into().unwrap());
                let blk = u32::from_le_bytes(rest[16..20].try_into().unwrap()) as usize;
                let s_ref = i64::from_le_bytes(rest[20..28].try_into().unwrap());
                if dim == 0 || !dim.is_multiple_of(BLOCK_SIZE) {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "invalid UFV1 dim {dim}"
                    )));
                }
                (UFV1_HEADER_LEN, dim, dim, n_docs, blk, s_ref)
            } else if &magic == UFV2_MAGIC {
                if ufv_len < UFV2_HEADER_LEN as u64 {
                    return Err(UltrafineError::CorruptIndex(
                        "index.ufv truncated UFV2 header".to_string(),
                    ));
                }
                let mut rest = [0u8; UFV2_HEADER_LEN - 8];
                reader.read_exact(&mut rest)?;
                let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
                if version != UFV2_VERSION {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "unsupported UFV2 version {version}"
                    )));
                }
                let logical_dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
                let padded_dim = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
                let n_docs = u64::from_le_bytes(rest[12..20].try_into().unwrap());
                let blk = u32::from_le_bytes(rest[20..24].try_into().unwrap()) as usize;
                let s_ref = i64::from_le_bytes(rest[24..32].try_into().unwrap());
                if logical_dim == 0 || padded_dim != logical_dim.next_multiple_of(BLOCK_SIZE) {
                    return Err(UltrafineError::CorruptIndex(format!(
                        "invalid UFV2 dims logical={logical_dim}, padded={padded_dim}"
                    )));
                }
                (UFV2_HEADER_LEN, logical_dim, padded_dim, n_docs, blk, s_ref)
            } else {
                return Err(UltrafineError::CorruptIndex(
                    "invalid index.ufv magic".to_string(),
                ));
            };

        if block_size != BLOCK_SIZE {
            return Err(UltrafineError::CorruptIndex(format!(
                "block_size mismatch: got {block_size}, expected {BLOCK_SIZE}"
            )));
        }
        if s_ref != S_REF {
            return Err(UltrafineError::CorruptIndex(format!(
                "S_REF mismatch: got {s_ref}, expected {S_REF}"
            )));
        }

        let layout = checked_ufv_layout(header_len, n_docs_u64, padded_dim)?;
        if ufv_len != layout.expected_ufv_len {
            return Err(UltrafineError::CorruptIndex(format!(
                "index.ufv size mismatch: got {ufv_len}, expected {}",
                layout.expected_ufv_len
            )));
        }

        let mut codes = vec![0u8; layout.codes_bytes];
        reader.read_exact(&mut codes)?;

        let mut raw_zps = vec![0u8; layout.zps_bytes];
        reader.read_exact(&mut raw_zps)?;
        let zps: Vec<i16> = raw_zps
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();

        let mut raw_steps = vec![0u8; layout.zps_bytes];
        reader.read_exact(&mut raw_steps)?;
        let mut steps = Vec::with_capacity(layout.blk_elems);
        for c in raw_steps.as_chunks::<2>().0 {
            let s = u16::from_le_bytes(*c);
            if s == 0 {
                return Err(UltrafineError::CorruptIndex(
                    "invalid zero step in index.ufv".to_string(),
                ));
            }
            steps.push(s);
        }

        let mut raw_r = vec![0u8; layout.r_bytes];
        reader.read_exact(&mut raw_r)?;
        let r_l2: Vec<u32> = raw_r
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        let n_docs = layout.n_docs;
        let n_blocks = layout.n_blocks;
        let (n_tiles, tile_codes, tile_zps, tile_steps, d_hat_l2) =
            pack_horizontal_to_tiles(n_docs, padded_dim, n_blocks, &codes, &zps, &steps);
        let exact = open_exact_file(exact_path, n_docs, layout.expected_exact_bytes, use_mmap)?;
        // Legacy files carry no `u_sq`; this open already re-packs every tile, so one pass
        // over the exact rows is in character.
        let mut scratch = vec![0i16; padded_dim];
        let u_sq = (0..n_docs)
            .map(|d| row_u_sq(exact.doc_slice(d, padded_dim, &mut scratch)))
            .collect();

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
        // Records the time since the previous mark into one `PassTimings` field.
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
                    certified_zero_read: true,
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
        // Map and push one scored slice (positions `pos ..`; docs via `allowed_ids`).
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
        // so the read order cannot change any result. Equal keys are ordered by `tie` (16c).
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

        // Sure winners are read exactly too: every returned score is exact (16d removed the
        // zero-read set mode; it measured as noise warm).
        let nb = boundary_docs.len();
        for (i, &doc_idx) in winner_docs.iter().enumerate() {
            hint_ahead(nb + i);
            let exact_dot = self.exact.dot_i16(doc_idx, self.padded_dim, q_padded);
            final_pairs.push(keyed(doc_idx, exact_dot));
            exact_reads += 1;
        }
        final_pairs.extend(boundary_scored.iter().take(need).copied());
        final_pairs.sort_unstable_by(by_key);

        // 16d: the rest of the `k`-th key's tie class. A pruned doc has `k` keys strictly above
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
            certified_zero_read: boundary.is_empty(),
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
        let prepared: Vec<PreparedQuery> = queries.iter().map(|q| self.prepare_query(q)).collect();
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
                // MMR re-ranks with its own `k` and has no score cut (16d).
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

#[allow(clippy::too_many_arguments)]
fn write_ufv3_file(
    ufv_path: &Path,
    logical_dim: usize,
    padded_dim: usize,
    n_docs: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    u_sq: &[u64],
) -> Result<()> {
    let ufv_tmp = temp_sibling_path(ufv_path);
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&ufv_tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

        w.write_all(UFV3_MAGIC)?;
        w.write_all(&UFV3_VERSION.to_le_bytes())?;
        w.write_all(&(logical_dim as u32).to_le_bytes())?;
        w.write_all(&(padded_dim as u32).to_le_bytes())?;
        w.write_all(&(n_docs as u64).to_le_bytes())?;
        w.write_all(&(BLOCK_SIZE as u32).to_le_bytes())?;
        w.write_all(&(TILE_DOCS as u32).to_le_bytes())?;
        w.write_all(&S_REF.to_le_bytes())?;

        // SAFETY: `i8` and `u8` have identical layout (size 1, alignment 1).
        let raw_codes = unsafe {
            std::slice::from_raw_parts(tile_codes.as_ptr().cast::<u8>(), tile_codes.len())
        };
        w.write_all(raw_codes)?;
        let mut buf = Vec::with_capacity(65536);
        for chunk in tile_zps.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in tile_steps.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in r_l2.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in d_hat_l2.chunks(16384) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        for chunk in u_sq.chunks(8192) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&ufv_tmp, ufv_path)?;
    Ok(())
}

fn open_exact_file(
    exact_path: PathBuf,
    n_docs: usize,
    expected_exact_bytes: usize,
    use_mmap: bool,
) -> Result<ExactStore> {
    let exact_file = File::open(&exact_path)?;
    let actual_exact_bytes = exact_file.metadata()?.len();
    if actual_exact_bytes != expected_exact_bytes as u64 {
        return Err(UltrafineError::CorruptIndex(format!(
            "exact_i16.bin size mismatch: got {actual_exact_bytes}, expected {expected_exact_bytes}"
        )));
    }

    if n_docs == 0 {
        Ok(ExactStore::Memory(Vec::new()))
    } else if use_mmap {
        // SAFETY: file is read-only and owned by this index for its lifetime.
        let mmap = unsafe { Mmap::map(&exact_file)? };
        Ok(ExactStore::Mmap {
            mmap,
            path: exact_path,
        })
    } else {
        let mut raw_exact = vec![0u8; expected_exact_bytes];
        let mut er = BufReader::with_capacity(4 * 1024 * 1024, exact_file);
        er.read_exact(&mut raw_exact)?;
        let vec: Vec<i16> = raw_exact
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        Ok(ExactStore::Memory(vec))
    }
}
