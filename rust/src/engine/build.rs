//! Index construction: quantization and bulk ingest.

use super::exact::ExactStore;
use super::query::BARRETT_M32;
use super::rows::{CHUNK_DOCS, QuantRows, RowsMut};
use super::ufv;
use super::ufv::{create_parent_dir, temp_sibling_path};
use super::{VerifiedIndex, padded_dim_for};
use crate::error::{Result, UltrafineError};
use crate::quant::{FloatElem, in_row};
use crate::simd::TILE_DOCS;
#[cfg(target_arch = "x86_64")]
use crate::simd::{SimdTier, TierKind};
use crate::threads::{Threads, fan_out};
use crate::types::BLOCK_SIZE;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization

/// Byte budget for the reusable `i16` staging buffer in [`VerifiedIndexBuilder::mmap`].
/// Half the 12 MiB `f32` staging budget so a `BLOCK_SIZE`-aligned `f32` chunk fits in one write.
const MMAP_I16_BUDGET_BYTES: usize = 6 * 1024 * 1024;

/// Largest block step [`quantize_block`] gives: `ceil(65535 / Q_RANGE)`, for a block that spans
/// the whole `i16` range.
pub(super) const MAX_STEP: u16 = 257;

/// `with_min_len` for the builder's loop over rows: `usize::MAX` where [`fan_out`] says inline,
/// so rayon never splits the loop and runs it on the calling thread.
fn par_min_len() -> usize {
    fan_out(None).map_or(usize::MAX, |_| 1)
}

/// Quantize `floats` (`rows.len() * logical_dim` values) into `rows` and their exact `i16` rows into
/// `exact`. Returns the error of the lowest failing row, with `NonFiniteVector::index` counted from
/// row 0 of the index, where `rows` starts at row `offset`.
fn quantize_span<T: FloatElem>(
    offset: usize,
    logical_dim: usize,
    padded_dim: usize,
    floats: &[T],
    exact: &mut [i16],
    rows: RowsMut<'_>,
) -> Result<()> {
    debug_assert_eq!(floats.len(), rows.len() * logical_dim);
    debug_assert_eq!(exact.len(), rows.len() * padded_dim);
    exact
        .par_chunks_mut(CHUNK_DOCS * padded_dim)
        .zip(floats.par_chunks(CHUNK_DOCS * logical_dim))
        .zip(rows.par_chunks(CHUNK_DOCS))
        .enumerate()
        .with_min_len(par_min_len())
        .map(|(c, ((exact, floats), mut rows))| -> Result<()> {
            let docs = exact
                .chunks_exact_mut(padded_dim)
                .zip(floats.chunks_exact(logical_dim));
            for (i, (exact, floats)) in docs.enumerate() {
                T::prepare_unit_into(floats, exact)
                    .map_err(|e| in_row(e, offset + c * CHUNK_DOCS + i, logical_dim))?;
                rows.quantize(i, exact);
            }
            Ok(())
        })
        .find_first(Result::is_err)
        .unwrap_or(Ok(()))
}

struct MmapBuilder {
    exact_path: PathBuf,
    exact_tmp: PathBuf,
    writer: Option<BufWriter<File>>,
    chunk_i16: Vec<i16>,
    subchunk_docs: usize,
    committed: bool,
}

impl Drop for MmapBuilder {
    fn drop(&mut self) {
        self.writer = None;
        if !self.committed {
            let _ = fs::remove_file(&self.exact_tmp);
        }
    }
}

enum BuilderExact {
    Memory(Vec<i16>),
    Mmap(MmapBuilder),
}

/// Incremental builder for [`VerifiedIndex`] that pre-allocates the index buffers once for a known
/// document count and quantizes tile-aligned float chunks in parallel.
///
/// Every chunk pushed before the final chunk must contain a multiple of [`TILE_DOCS`] rows; the
/// final chunk may be any length that completes `n_docs`. Dropping an unfinished mmap builder
/// removes its temporary file and leaves `exact_path` untouched.
pub struct VerifiedIndexBuilder {
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    n_docs: usize,
    written_docs: usize,
    rows: QuantRows,
    exact: BuilderExact,
}

impl VerifiedIndexBuilder {
    /// Tile-aligned row chunk size for a target byte budget: `budget_bytes / (dim * elem_bytes)`
    /// rounded down to a multiple of [`TILE_DOCS`], at least [`TILE_DOCS`], clamped to `n_docs`
    /// (`0` when `n_docs == 0`).
    #[must_use]
    pub fn chunk_rows_for_budget(
        n_docs: usize,
        dim: usize,
        elem_bytes: usize,
        budget_bytes: usize,
    ) -> usize {
        if n_docs == 0 {
            return 0;
        }
        let row_bytes = dim.saturating_mul(elem_bytes).max(1);
        let aligned = (budget_bytes / row_bytes) / TILE_DOCS * TILE_DOCS;
        aligned.max(TILE_DOCS).min(n_docs)
    }

    /// The padded dimension, zeroed rows, and the `i16` count of the exact rows.
    fn alloc(logical_dim: usize, n_docs: usize) -> Result<(usize, QuantRows, usize)> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let overflow = || UltrafineError::InvalidParameter("index size overflow".to_string());
        let exact_len = n_docs
            .checked_mul(padded_dim)
            .filter(|&n| n <= (isize::MAX as usize) / std::mem::size_of::<i16>())
            .ok_or_else(overflow)?;
        let rows = QuantRows::zeroed(padded_dim / BLOCK_SIZE, n_docs).ok_or_else(overflow)?;
        Ok((padded_dim, rows, exact_len))
    }

    /// Pre-allocate an in-memory index builder for `n_docs` rows of `logical_dim` coordinates.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0` or `logical_dim > MAX_DIM`; `InvalidParameter` if the
    /// index dimensions overflow addressable memory.
    pub fn in_memory(logical_dim: usize, n_docs: usize) -> Result<Self> {
        let (padded_dim, rows, exact_len) = Self::alloc(logical_dim, n_docs)?;
        let exact_i16 = vec![0i16; exact_len];
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks: padded_dim / BLOCK_SIZE,
            n_docs,
            written_docs: 0,
            rows,
            exact: BuilderExact::Memory(exact_i16),
        })
    }

    /// Pre-allocate an mmap-backed index builder for `n_docs` rows of `logical_dim` coordinates.
    ///
    /// Exact `i16` rows are streamed to a temporary sibling file and atomically renamed to
    /// `exact_path` only when [`Self::finish`] succeeds; dropping the builder before completion
    /// removes the temporary file and leaves `exact_path` untouched.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0` or `logical_dim > MAX_DIM`; `InvalidParameter` if the
    /// index dimensions overflow addressable memory; `Io` when `exact_path` has no file name, its
    /// parent directory cannot be created, or the temporary file cannot be opened.
    pub fn mmap(logical_dim: usize, n_docs: usize, exact_path: &Path) -> Result<Self> {
        let _ = padded_dim_for(logical_dim)?;
        if exact_path.file_name().is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "exact_path has no file name",
            )
            .into());
        }
        let (padded_dim, rows, _) = Self::alloc(logical_dim, n_docs)?;
        create_parent_dir(exact_path)?;
        // Rows are validated as they are quantized, so the file is built under a temp name and
        // renamed only once every row is accepted: rejected input leaves `exact_path` untouched.
        // `exact_path` is never truncated, with no rows either: a live index may map it.
        let exact_tmp = temp_sibling_path(exact_path);
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&exact_tmp)?;
        let writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let subchunk_docs = Self::chunk_rows_for_budget(
            n_docs,
            padded_dim,
            std::mem::size_of::<i16>(),
            MMAP_I16_BUDGET_BYTES,
        );
        let chunk_i16 = vec![0i16; subchunk_docs * padded_dim];
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks: padded_dim / BLOCK_SIZE,
            n_docs,
            written_docs: 0,
            rows,
            exact: BuilderExact::Mmap(MmapBuilder {
                exact_path: exact_path.to_path_buf(),
                exact_tmp,
                writer: Some(writer),
                chunk_i16,
                subchunk_docs,
                committed: false,
            }),
        })
    }

    /// Quantize and pack the next chunk of `f32` rows (`[count * logical_dim]`).
    ///
    /// # Errors
    /// `BufferLengthMismatch` when `rows.len()` is not a multiple of `logical_dim`;
    /// `InvalidParameter` when pushing past `n_docs` or after an unaligned non-final chunk;
    /// `NonFiniteVector` (with global flat element index) or `NormOutOfRange` for the lowest
    /// failing row; `Io` on mmap write failure.
    pub fn push_f32(&mut self, rows: &[f32]) -> Result<()> {
        self.push_float(rows)
    }

    /// Quantize and pack the next chunk of `f64` rows (`[count * logical_dim]`).
    ///
    /// # Errors
    /// As [`Self::push_f32`].
    pub fn push_f64(&mut self, rows: &[f64]) -> Result<()> {
        self.push_float(rows)
    }

    fn push_float<T: FloatElem>(&mut self, rows: &[T]) -> Result<()> {
        if !rows.len().is_multiple_of(self.logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: rows.len(),
                dim: self.logical_dim,
            });
        }
        let count = rows.len() / self.logical_dim;
        if count == 0 {
            return Ok(());
        }
        if !self.written_docs.is_multiple_of(TILE_DOCS) {
            return Err(UltrafineError::InvalidParameter(format!(
                "cannot push more rows after a partial tile at row {}",
                self.written_docs
            )));
        }
        let end_docs = self
            .written_docs
            .checked_add(count)
            .filter(|&end| end <= self.n_docs)
            .ok_or_else(|| {
                UltrafineError::InvalidParameter(format!(
                    "pushed {} rows, exceeding pre-allocated n_docs {}",
                    self.written_docs.saturating_add(count),
                    self.n_docs
                ))
            })?;

        match &mut self.exact {
            BuilderExact::Memory(exact_i16) => {
                let offset = self.written_docs;
                let i16_slice =
                    &mut exact_i16[offset * self.padded_dim..end_docs * self.padded_dim];
                quantize_span(
                    offset,
                    self.logical_dim,
                    self.padded_dim,
                    rows,
                    i16_slice,
                    self.rows.tail_mut(offset).first(count),
                )?;
                self.written_docs = end_docs;
            }
            BuilderExact::Mmap(mmap) => {
                let mut local_off = 0usize;
                while local_off < count {
                    let sub = (count - local_off).min(mmap.subchunk_docs);
                    let global_off = self.written_docs;
                    let float_slice =
                        &rows[local_off * self.logical_dim..(local_off + sub) * self.logical_dim];
                    let i16_slice = &mut mmap.chunk_i16[..sub * self.padded_dim];
                    quantize_span(
                        global_off,
                        self.logical_dim,
                        self.padded_dim,
                        float_slice,
                        i16_slice,
                        self.rows.tail_mut(global_off).first(sub),
                    )?;
                    let writer = mmap.writer.as_mut().expect("open mmap writer");
                    ufv::write_le_slice(writer, i16_slice)?;
                    local_off += sub;
                    self.written_docs += sub;
                }
            }
        }
        Ok(())
    }

    /// Finalize the index once all `n_docs` rows have been pushed.
    ///
    /// For mmap builders, flushes and syncs the temporary file, atomically renames it to
    /// `exact_path`, and maps it read-only (returning an empty in-memory store when `n_docs == 0`).
    ///
    /// # Errors
    /// `InvalidParameter` when fewer than `n_docs` rows were pushed; `Io` on flush, sync, rename,
    /// or mmap failure.
    pub fn finish(mut self) -> Result<VerifiedIndex> {
        if self.written_docs != self.n_docs {
            return Err(UltrafineError::InvalidParameter(format!(
                "builder expected {} rows, got {}",
                self.n_docs, self.written_docs
            )));
        }
        let exact = match &mut self.exact {
            BuilderExact::Memory(vec) => ExactStore::Memory(std::mem::take(vec)),
            BuilderExact::Mmap(mmap) => {
                let mut writer = mmap.writer.take().expect("open mmap writer");
                writer.flush()?;
                crate::disk::durable::sync_all(&writer.into_inner().expect("flushed BufWriter"))?;
                // Opened before the rename: `exact_path` may name another build's file after it.
                let ro_file = File::open(&mmap.exact_tmp)?;
                fs::rename(&mmap.exact_tmp, &mmap.exact_path)?;
                mmap.committed = true;
                if self.n_docs == 0 {
                    return VerifiedIndex::empty(self.logical_dim);
                }
                let exact = ExactStore::map(&ro_file)?;
                debug_assert_eq!(exact.byte_len(), self.n_docs * self.padded_dim * 2);
                exact
            }
        };
        Ok(VerifiedIndex {
            logical_dim: self.logical_dim,
            padded_dim: self.padded_dim,
            n_blocks: self.n_blocks,
            n_docs: self.n_docs,
            rows: self.rows,
            max_rd: OnceLock::new(),
            exact,
        })
    }
}

/// One quantized block: the value of dimension `i` is `zp + step * codes[i]`.
pub(super) struct QuantBlock {
    pub(super) codes: [u8; BLOCK_SIZE],
    pub(super) zp: i16,
    pub(super) step: u16,
    /// Squared norms of the residual, of the quantized block, and of the exact block.
    pub(super) res_sq: u64,
    pub(super) d_hat_sq: u64,
    pub(super) u_sq: u64,
}

/// Quantize 32 exact values with their minimum as zero point and the smallest step that spans them.
#[inline]
pub(super) fn quantize_block(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { quantize_block_neon(blk) }
    }
    #[cfg(target_arch = "x86_64")]
    match SimdTier::detect().kind() {
        // SAFETY (both arms): the tier has the feature.
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { quantize_block_avx512(blk) },
        TierKind::Avx2 => unsafe { quantize_block_avx2(blk) },
        TierKind::Scalar => quantize_block_scalar(blk),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        quantize_block_scalar(blk)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
fn quantize_block_neon(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::aarch64::{
        vaddq_u32, vaddvq_s32, vaddvq_u64, vcombine_u8, vcombine_u16, vcombine_u32, vdupq_n_s16,
        vdupq_n_s32, vdupq_n_u16, vdupq_n_u32, vdupq_n_u64, vget_low_s16, vget_low_u32, vld1q_s16,
        vmaxq_s16, vmaxvq_s16, vminq_s16, vminvq_s16, vmlaq_s32, vmovl_high_s16, vmovl_s16,
        vmovn_u16, vmovn_u32, vmull_high_s16, vmull_high_u32, vmull_s16, vmull_u32, vmulq_s32,
        vpadalq_u32, vreinterpretq_s32_u32, vreinterpretq_u16_s16, vreinterpretq_u32_s32,
        vshrn_n_u64, vst1q_u8, vsubq_s16, vsubq_s32,
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let p = blk.as_ptr();
        let v = [
            vld1q_s16(p),
            vld1q_s16(p.add(8)),
            vld1q_s16(p.add(16)),
            vld1q_s16(p.add(24)),
        ];
        let mn = vminvq_s16(vminq_s16(vminq_s16(v[0], v[1]), vminq_s16(v[2], v[3])));
        let mx = vmaxvq_s16(vmaxq_s16(vmaxq_s16(v[0], v[1]), vmaxq_s16(v[2], v[3])));
        let zp = i32::from(mn);
        let span = i32::from(mx) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

        let mut u_sq_vec = vdupq_n_u64(0);
        for vi in v {
            let sq_lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(vi), vget_low_s16(vi)));
            let sq_hi = vreinterpretq_u32_s32(vmull_high_s16(vi, vi));
            u_sq_vec = vpadalq_u32(vpadalq_u32(u_sq_vec, sq_lo), sq_hi);
        }
        let u_sq = vaddvq_u64(u_sq_vec);

        if step == 1 {
            let vzp = vdupq_n_s16(mn);
            let d = v.map(|vi| vreinterpretq_u16_s16(vsubq_s16(vi, vzp)));
            vst1q_u8(
                codes.as_mut_ptr(),
                vcombine_u8(vmovn_u16(d[0]), vmovn_u16(d[1])),
            );
            vst1q_u8(
                codes.as_mut_ptr().add(16),
                vcombine_u8(vmovn_u16(d[2]), vmovn_u16(d[3])),
            );
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = vdupq_n_s32(zp);
        let vhalf = vdupq_n_u32((step / 2) as u32);
        let vmult = vdupq_n_u32(BARRETT_M32[step as usize]);
        let vmult_lo = vget_low_u32(vmult);
        let vstep = vdupq_n_s32(step);
        let mut res_acc = vdupq_n_s32(0);
        let mut d_hat_sq_vec = vdupq_n_u64(0);
        let mut dq16 = [vdupq_n_u16(0); 4];
        for (i, vi) in v.into_iter().enumerate() {
            let mut proc_half = |x| {
                let num = vaddq_u32(vreinterpretq_u32_s32(vsubq_s32(x, vzp)), vhalf);
                let dq_lo = vshrn_n_u64::<32>(vmull_u32(vget_low_u32(num), vmult_lo));
                let dq_hi = vshrn_n_u64::<32>(vmull_high_u32(num, vmult));
                let dq_u32 = vcombine_u32(dq_lo, dq_hi);
                let dq = vreinterpretq_s32_u32(dq_u32);
                let recon = vmlaq_s32(vzp, dq, vstep);
                let r = vsubq_s32(x, recon);
                res_acc = vmlaq_s32(res_acc, r, r);
                // `|recon| <= 32_895`, so `recon * recon < 2^31` fits `u32`.
                d_hat_sq_vec =
                    vpadalq_u32(d_hat_sq_vec, vreinterpretq_u32_s32(vmulq_s32(recon, recon)));
                vmovn_u32(dq_u32)
            };
            let q_lo = proc_half(vmovl_s16(vget_low_s16(vi)));
            let q_hi = proc_half(vmovl_high_s16(vi));
            dq16[i] = vcombine_u16(q_lo, q_hi);
        }
        vst1q_u8(
            codes.as_mut_ptr(),
            vcombine_u8(vmovn_u16(dq16[0]), vmovn_u16(dq16[1])),
        );
        vst1q_u8(
            codes.as_mut_ptr().add(16),
            vcombine_u8(vmovn_u16(dq16[2]), vmovn_u16(dq16[3])),
        );
        QuantBlock {
            codes,
            zp: mn,
            step: step as u16,
            res_sq: u64::from(vaddvq_s32(res_acc).unsigned_abs()),
            d_hat_sq: vaddvq_u64(d_hat_sq_vec),
            u_sq,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn quantize_block_avx512(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::x86_64::{
        _mm_cvtsi128_si32, _mm_max_epi16, _mm_min_epi16, _mm_shuffle_epi32, _mm_srli_epi32,
        _mm_storeu_si128, _mm_unpackhi_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_storeu_si256, _mm512_add_epi32,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cvtepi16_epi8, _mm512_cvtepi16_epi32,
        _mm512_cvtepi32_epi8, _mm512_cvtepu32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512,
        _mm512_mask_blend_epi32, _mm512_mul_epu32, _mm512_mullo_epi32, _mm512_reduce_add_epi32,
        _mm512_reduce_add_epi64, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_srli_epi64,
        _mm512_sub_epi16, _mm512_sub_epi32,
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let v = _mm512_loadu_si512(blk.as_ptr().cast());
        let (v_lo, v_hi) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
        let mn256 = _mm256_min_epi16(v_lo, v_hi);
        let mn128 = _mm_min_epi16(
            _mm256_castsi256_si128(mn256),
            _mm256_extracti128_si256::<1>(mn256),
        );
        let mn128 = _mm_min_epi16(mn128, _mm_unpackhi_epi64(mn128, mn128));
        let mn128 = _mm_min_epi16(mn128, _mm_shuffle_epi32::<0x01>(mn128));
        let mn = _mm_cvtsi128_si32(_mm_min_epi16(mn128, _mm_srli_epi32::<16>(mn128))) as i16;

        let mx256 = _mm256_max_epi16(v_lo, v_hi);
        let mx128 = _mm_max_epi16(
            _mm256_castsi256_si128(mx256),
            _mm256_extracti128_si256::<1>(mx256),
        );
        let mx128 = _mm_max_epi16(mx128, _mm_unpackhi_epi64(mx128, mx128));
        let mx128 = _mm_max_epi16(mx128, _mm_shuffle_epi32::<0x01>(mx128));
        let mx = _mm_cvtsi128_si32(_mm_max_epi16(mx128, _mm_srli_epi32::<16>(mx128))) as i16;

        let zp = i32::from(mn);
        let span = i32::from(mx) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

        let lo = _mm512_cvtepi16_epi32(v_lo);
        let hi = _mm512_cvtepi16_epi32(v_hi);
        let u_sq32 = _mm512_add_epi32(_mm512_mullo_epi32(lo, lo), _mm512_mullo_epi32(hi, hi));
        let u_sq = _mm512_reduce_add_epi64(_mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(u_sq32)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(u_sq32)),
        )) as u64;

        if step == 1 {
            let diff = _mm512_sub_epi16(v, _mm512_set1_epi16(mn));
            _mm256_storeu_si256(codes.as_mut_ptr().cast(), _mm512_cvtepi16_epi8(diff));
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = _mm512_set1_epi32(zp);
        let vhalf = _mm512_set1_epi32(step / 2);
        let vmult = _mm512_set1_epi32(BARRETT_M32[step as usize] as i32);
        let vstep = _mm512_set1_epi32(step);
        let quant_half = |x| {
            let num = _mm512_add_epi32(_mm512_sub_epi32(x, vzp), vhalf);
            let dq_ev = _mm512_srli_epi64::<32>(_mm512_mul_epu32(num, vmult));
            let dq_od = _mm512_mul_epu32(_mm512_srli_epi64::<32>(num), vmult);
            let dq = _mm512_mask_blend_epi32(0xAAAA, dq_ev, dq_od);
            let recon = _mm512_add_epi32(vzp, _mm512_mullo_epi32(dq, vstep));
            let r = _mm512_sub_epi32(x, recon);
            (
                dq,
                _mm512_mullo_epi32(r, r),
                _mm512_mullo_epi32(recon, recon),
            )
        };
        let (dq_lo, res_lo, dh_lo) = quant_half(lo);
        let (dq_hi, res_hi, dh_hi) = quant_half(hi);
        _mm_storeu_si128(codes.as_mut_ptr().cast(), _mm512_cvtepi32_epi8(dq_lo));
        _mm_storeu_si128(
            codes.as_mut_ptr().add(16).cast(),
            _mm512_cvtepi32_epi8(dq_hi),
        );
        let res_sq =
            u64::from(_mm512_reduce_add_epi32(_mm512_add_epi32(res_lo, res_hi)).unsigned_abs());
        let dh32 = _mm512_add_epi32(dh_lo, dh_hi);
        let d_hat_sq = _mm512_reduce_add_epi64(_mm512_add_epi64(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(dh32)),
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64::<1>(dh32)),
        )) as u64;
        QuantBlock {
            codes,
            zp: mn,
            step: step as u16,
            res_sq,
            d_hat_sq,
            u_sq,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quantize_block_avx2(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    use core::arch::x86_64::{
        _mm_add_epi32, _mm_add_epi64, _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_max_epi16,
        _mm_min_epi16, _mm_shuffle_epi32, _mm_srli_epi32, _mm_unpackhi_epi64, _mm256_add_epi32,
        _mm256_add_epi64, _mm256_blend_epi32, _mm256_castsi256_si128, _mm256_cvtepi16_epi32,
        _mm256_cvtepu32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_mul_epu32, _mm256_mullo_epi32, _mm256_packus_epi16,
        _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_srli_epi64, _mm256_storeu_si256, _mm256_sub_epi16, _mm256_sub_epi32,
    };
    let hsum_u64 = |v| {
        let s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        _mm_cvtsi128_si64(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s))) as u64
    };
    let hsum_i32 = |v| {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<0x01>(s)))
    };
    let mut codes = [0u8; BLOCK_SIZE];
    // SAFETY: `blk` has 32 `i16`s and `codes` has 32 `u8`s.
    unsafe {
        let p = blk.as_ptr();
        let v0 = _mm256_loadu_si256(p.cast());
        let v1 = _mm256_loadu_si256(p.add(16).cast());
        let mn256 = _mm256_min_epi16(v0, v1);
        let mn128 = _mm_min_epi16(
            _mm256_castsi256_si128(mn256),
            _mm256_extracti128_si256::<1>(mn256),
        );
        let mn128 = _mm_min_epi16(mn128, _mm_unpackhi_epi64(mn128, mn128));
        let mn128 = _mm_min_epi16(mn128, _mm_shuffle_epi32::<0x01>(mn128));
        let mn = _mm_cvtsi128_si32(_mm_min_epi16(mn128, _mm_srli_epi32::<16>(mn128))) as i16;

        let mx256 = _mm256_max_epi16(v0, v1);
        let mx128 = _mm_max_epi16(
            _mm256_castsi256_si128(mx256),
            _mm256_extracti128_si256::<1>(mx256),
        );
        let mx128 = _mm_max_epi16(mx128, _mm_unpackhi_epi64(mx128, mx128));
        let mx128 = _mm_max_epi16(mx128, _mm_shuffle_epi32::<0x01>(mx128));
        let mx = _mm_cvtsi128_si32(_mm_max_epi16(mx128, _mm_srli_epi32::<16>(mx128))) as i16;

        let zp = i32::from(mn);
        let span = i32::from(mx) - zp;
        let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

        let x = [
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v0)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v0)),
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v1)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v1)),
        ];
        let sq_pair = |a, b| {
            let s = _mm256_add_epi32(_mm256_mullo_epi32(a, a), _mm256_mullo_epi32(b, b));
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(s)),
            )
        };
        let u_sq = hsum_u64(_mm256_add_epi64(sq_pair(x[0], x[1]), sq_pair(x[2], x[3])));

        if step == 1 {
            let vzp = _mm256_set1_epi16(mn);
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(
                _mm256_sub_epi16(v0, vzp),
                _mm256_sub_epi16(v1, vzp),
            ));
            _mm256_storeu_si256(codes.as_mut_ptr().cast(), packed);
            return QuantBlock {
                codes,
                zp: mn,
                step: 1,
                res_sq: 0,
                d_hat_sq: u_sq,
                u_sq,
            };
        }

        let vzp = _mm256_set1_epi32(zp);
        let vhalf = _mm256_set1_epi32(step / 2);
        let vmult = _mm256_set1_epi32(BARRETT_M32[step as usize] as i32);
        let vstep = _mm256_set1_epi32(step);
        let quant8 = |xi| {
            let num = _mm256_add_epi32(_mm256_sub_epi32(xi, vzp), vhalf);
            let dq_ev = _mm256_srli_epi64::<32>(_mm256_mul_epu32(num, vmult));
            let dq_od = _mm256_mul_epu32(_mm256_srli_epi64::<32>(num), vmult);
            let dq = _mm256_blend_epi32::<0xAA>(dq_ev, dq_od);
            let recon = _mm256_add_epi32(vzp, _mm256_mullo_epi32(dq, vstep));
            let r = _mm256_sub_epi32(xi, recon);
            (
                dq,
                _mm256_mullo_epi32(r, r),
                _mm256_mullo_epi32(recon, recon),
            )
        };
        let (q0, r0, d0) = quant8(x[0]);
        let (q1, r1, d1) = quant8(x[1]);
        let (q2, r2, d2) = quant8(x[2]);
        let (q3, r3, d3) = quant8(x[3]);
        let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(q2, q3));
        let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p01, p23));
        _mm256_storeu_si256(codes.as_mut_ptr().cast(), bytes);

        let res_sq = u64::from(
            hsum_i32(_mm256_add_epi32(
                _mm256_add_epi32(r0, r1),
                _mm256_add_epi32(r2, r3),
            ))
            .unsigned_abs(),
        );
        let d01 = _mm256_add_epi32(d0, d1);
        let d23 = _mm256_add_epi32(d2, d3);
        let d_hat_sq = hsum_u64(_mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(d01)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(d01)),
            ),
            _mm256_add_epi64(
                _mm256_cvtepu32_epi64(_mm256_castsi256_si128(d23)),
                _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(d23)),
            ),
        ));
        QuantBlock {
            codes,
            zp: mn,
            step: step as u16,
            res_sq,
            d_hat_sq,
            u_sq,
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn quantize_block_scalar(blk: &[i16; BLOCK_SIZE]) -> QuantBlock {
    let mut mn = blk[0];
    let mut mx = blk[0];
    for &v in &blk[1..] {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let zp = mn as i32;
    let span = (mx as i32) - zp;
    let step = ((span + Q_RANGE - 1) / Q_RANGE).max(1);

    let mut codes = [0u8; BLOCK_SIZE];
    let mut u_sq = 0u64;
    if step == 1 {
        for (c, &x) in codes.iter_mut().zip(blk) {
            let x = x as i32;
            u_sq += (x * x) as u32 as u64;
            *c = (x - zp) as u8;
        }
        return QuantBlock {
            codes,
            zp: mn,
            step: 1,
            res_sq: 0,
            d_hat_sq: u_sq,
            u_sq,
        };
    }

    let half = (step / 2) as u32;
    let mult = u64::from(BARRETT_M32[step as usize]);
    let (mut res_sq, mut d_hat_sq) = (0u64, 0u64);
    for (c, &x) in codes.iter_mut().zip(blk) {
        let x = x as i32;
        u_sq += (x * x) as u32 as u64;
        let num = (x - zp) as u32 + half;
        let dq = ((u64::from(num) * mult) >> 32) as i32;
        debug_assert!((0..=255).contains(&dq));
        *c = dq as u8;
        let recon = zp + dq * step;
        let r = x - recon;
        res_sq += (r * r) as u32 as u64;
        d_hat_sq += (i64::from(recon) * i64::from(recon)) as u64;
    }
    QuantBlock {
        codes,
        zp: mn,
        step: step as u16,
        res_sq,
        d_hat_sq,
        u_sq,
    }
}

/// Quantize the padded exact rows `docs` into `rows`.
fn quantize_rows(rows: RowsMut<'_>, padded_dim: usize, docs: &[i16], threads: Threads) {
    rows.for_each_piece(threads, |first, mut rows| {
        let docs = docs[first * padded_dim..].chunks_exact(padded_dim);
        for (i, doc) in (0..rows.len()).zip(docs) {
            rows.quantize(i, doc);
        }
    });
}

impl VerifiedIndex {
    /// Create an empty index for `logical_dim >= 1`.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0`.
    pub fn empty(logical_dim: usize) -> Result<Self> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let n_blocks = padded_dim / BLOCK_SIZE;
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs: 0,
            rows: QuantRows::zeroed(n_blocks, 0).expect("no rows"),
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(Vec::new()),
        })
    }

    /// Build an in-memory index directly from exact `i16` reference vectors (shape `[n_docs * logical_dim]`).
    ///
    /// Note: if `logical_dim` is not a multiple of `BLOCK_SIZE`, each vector is zero-padded to
    /// `padded_dim = logical_dim.next_multiple_of(BLOCK_SIZE)`.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0`; `BufferLengthMismatch` when the buffer length is not a
    /// multiple of `logical_dim`.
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
        let mut rows = QuantRows::zeroed(n_blocks, n_docs)
            .ok_or_else(|| UltrafineError::InvalidParameter("index size overflow".to_string()))?;
        quantize_rows(rows.tail_mut(0), padded_dim, &padded_exact, None);
        Ok(Self {
            logical_dim,
            padded_dim,
            n_blocks,
            n_docs,
            rows,
            max_rd: OnceLock::new(),
            exact: ExactStore::Memory(padded_exact),
        })
    }

    /// Build an in-memory index from `f32` vectors (`[n_docs * logical_dim]`).
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0`; `BufferLengthMismatch` when the buffer length is not a
    /// multiple of `logical_dim`; `NonFiniteVector`, `NormOutOfRange` for a row.
    pub fn from_f32_in_memory(logical_dim: usize, docs_f32: &[f32]) -> Result<Self> {
        Self::from_float_in_memory(logical_dim, docs_f32)
    }

    /// Build an in-memory index from `f64` vectors (`[n_docs * logical_dim]`).
    ///
    /// # Errors
    /// As [`Self::from_f32_in_memory`].
    pub fn from_f64_in_memory(logical_dim: usize, docs_f64: &[f64]) -> Result<Self> {
        Self::from_float_in_memory(logical_dim, docs_f64)
    }

    fn from_float_in_memory<T: FloatElem>(logical_dim: usize, docs: &[T]) -> Result<Self> {
        let _ = padded_dim_for(logical_dim)?;
        if !docs.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs.len(),
                dim: logical_dim,
            });
        }
        let n_docs = docs.len() / logical_dim;
        let mut builder = VerifiedIndexBuilder::in_memory(logical_dim, n_docs)?;
        builder.push_float(docs)?;
        builder.finish()
    }

    /// Build an index from `f32` vectors, streaming exact `i16` vectors to `exact_path` on disk
    /// and opening them via read-only `mmap` (or `ExactStore::Memory([])` if `n_docs == 0`).
    ///
    /// # Errors
    /// As [`Self::from_f32_in_memory`]; `Io` when `exact_path` cannot be written or mapped.
    pub fn from_f32_mmap(logical_dim: usize, docs_f32: &[f32], exact_path: &Path) -> Result<Self> {
        Self::from_float_mmap(logical_dim, docs_f32, exact_path)
    }

    /// [`Self::from_f32_mmap`] for `f64` vectors.
    ///
    /// # Errors
    /// As [`Self::from_f32_mmap`].
    pub fn from_f64_mmap(logical_dim: usize, docs_f64: &[f64], exact_path: &Path) -> Result<Self> {
        Self::from_float_mmap(logical_dim, docs_f64, exact_path)
    }

    fn from_float_mmap<T: FloatElem>(
        logical_dim: usize,
        docs: &[T],
        exact_path: &Path,
    ) -> Result<Self> {
        let _ = padded_dim_for(logical_dim)?;
        if !docs.len().is_multiple_of(logical_dim) {
            return Err(UltrafineError::BufferLengthMismatch {
                len: docs.len(),
                dim: logical_dim,
            });
        }
        let n_docs = docs.len() / logical_dim;
        let mut builder = VerifiedIndexBuilder::mmap(logical_dim, n_docs, exact_path)?;
        builder.push_float(docs)?;
        builder.finish()
    }

    /// Append a contiguous batch of pre-padded `i16` vectors (`len == n * padded_dim`) and return
    /// the starting slot index. Quantizes in parallel from `BULK_PAR_MIN_DOCS` rows on under
    /// `threads`.
    pub(crate) fn push_i16_batch(&mut self, padded_docs: &[i16], threads: Threads) -> usize {
        let start_slot = self.n_docs;
        self.quantize_batch(padded_docs, threads);
        self.finish_append(padded_docs);
        start_slot
    }

    /// [`Self::push_i16_batch`] into an empty in-memory index, which keeps `padded_docs` as its
    /// exact rows.
    pub(crate) fn from_i16_batch(
        logical_dim: usize,
        padded_docs: Vec<i16>,
        threads: Threads,
    ) -> Result<Self> {
        let mut index = Self::empty(logical_dim)?;
        index.quantize_batch(&padded_docs, threads);
        index.n_docs = padded_docs.len() / index.padded_dim;
        index.exact = ExactStore::Memory(padded_docs);
        Ok(index)
    }

    /// Write the quantized form of `padded_docs` after the last row; [`Self::finish_append`] then
    /// counts them.
    fn quantize_batch(&mut self, padded_docs: &[i16], threads: Threads) {
        debug_assert!(padded_docs.len().is_multiple_of(self.padded_dim));
        debug_assert_eq!(self.rows.len(), self.n_docs);
        self.rows.grow(padded_docs.len() / self.padded_dim);
        quantize_rows(
            self.rows.tail_mut(self.n_docs),
            self.padded_dim,
            padded_docs,
            threads,
        );
    }

    /// Count the rows after `n_docs`, whose quantized form is written, as documents with the exact
    /// rows `padded_docs`.
    pub(super) fn finish_append(&mut self, padded_docs: &[i16]) {
        let start_slot = self.n_docs;
        let new_n_docs = start_slot + padded_docs.len() / self.padded_dim;
        if let Some(m) = self.max_rd.get_mut() {
            for i in start_slot..new_n_docs {
                m.0 = m.0.max(self.rows.r_l2[i]);
                m.1 = m.1.max(self.rows.d_hat_l2[i]);
            }
        }

        match &mut self.exact {
            ExactStore::Memory(buf) => buf.extend_from_slice(padded_docs),
            ExactStore::MmapPlusDelta { delta_i16, .. } => delta_i16.extend_from_slice(padded_docs),
            ExactStore::Mmap { mmap, .. } => {
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: Arc::clone(mmap),
                    base_docs: start_slot,
                    delta_i16: padded_docs.to_vec(),
                };
            }
        }
        self.n_docs = new_n_docs;
    }
}
