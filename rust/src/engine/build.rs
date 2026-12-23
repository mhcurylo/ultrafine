//! Index construction: quantization, tile packing, and bulk ingest.

use super::exact::ExactStore;
use super::ufv;
use super::ufv::{create_parent_dir, temp_sibling_path};
use super::{VerifiedIndex, ceilsqrt_u64, padded_dim_for};
use crate::error::{Result, UltrafineError};
use crate::quant::{FloatElem, in_row};
use crate::simd::{QUADS_PER_BLOCK, TILE_BLOCK_BYTES, TILE_DOCS, tile_code_offset};
use crate::threads::{Threads, fan_out};
use crate::types::BLOCK_SIZE;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const Q_RANGE: i32 = 255; // u8::MAX for INT8 asymmetric quantization

/// Byte budget for the reusable `i16` staging buffer in [`VerifiedIndexBuilder::mmap`].
/// Half the 12 MiB `f32` staging budget so a `BLOCK_SIZE`-aligned `f32` chunk fits in one write.
const MMAP_I16_BUDGET_BYTES: usize = 6 * 1024 * 1024;

/// Largest block step [`quantize_doc_i16`] writes: `ceil(65535 / Q_RANGE)`, for a block that spans
/// the whole `i16` range.
pub(super) const MAX_STEP: u16 = 257;

/// `with_min_len` for the builders' loops over tiles: `usize::MAX` where [`fan_out`] says inline,
/// so rayon never splits the loop and runs it on the calling thread.
fn par_min_len() -> usize {
    fan_out(None).map_or(usize::MAX, |_| 1)
}

/// Quantize and pack `float_slice` (`count * logical_dim`) starting at tile-aligned global row
/// `offset` into `i16_slice` (`count * padded_dim`) and the matching tile slices of the index
/// buffers. Returns the error of the lowest failing row, with `NonFiniteVector::index` offset to
/// the global flat buffer.
#[allow(clippy::too_many_arguments)]
fn quantize_pack_span<T: FloatElem>(
    offset: usize,
    count: usize,
    logical_dim: usize,
    padded_dim: usize,
    n_blocks: usize,
    float_slice: &[T],
    i16_slice: &mut [i16],
    tile_codes: &mut [i8],
    tile_zps: &mut [i16],
    tile_steps: &mut [u16],
    r_l2: &mut [u32],
    d_hat_l2: &mut [u32],
    u_sq: &mut [u64],
) -> Result<()> {
    debug_assert!(offset.is_multiple_of(TILE_DOCS));
    debug_assert_eq!(float_slice.len(), count * logical_dim);
    debug_assert_eq!(i16_slice.len(), count * padded_dim);

    let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_stride = n_blocks * TILE_DOCS;
    let tile_start = offset / TILE_DOCS;
    let tile_end = tile_start + count.div_ceil(TILE_DOCS);

    i16_slice
        .par_chunks_mut(TILE_DOCS * padded_dim)
        .zip(float_slice.par_chunks(TILE_DOCS * logical_dim))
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
        .enumerate()
        .with_min_len(par_min_len())
        .map_init(
            || {
                (
                    vec![0u8; padded_dim],
                    vec![0i16; n_blocks],
                    vec![0u16; n_blocks],
                )
            },
            |(c_u8, z_loc, s_loc),
             (tile, (((((((i16_blk, float_blk), tc), tz), ts), r_out), dh_out), u_out))|
             -> Result<()> {
                let lane_count = r_out.len();
                for lane in 0..lane_count {
                    let doc_i16 = &mut i16_blk[lane * padded_dim..(lane + 1) * padded_dim];
                    let doc_float = &float_blk[lane * logical_dim..(lane + 1) * logical_dim];
                    T::prepare_unit_into(doc_float, doc_i16)
                        .map_err(|e| in_row(e, offset + tile * TILE_DOCS + lane, logical_dim))?;
                    let (r, dh, u) = quantize_doc_i16(doc_i16, n_blocks, c_u8, z_loc, s_loc);
                    r_out[lane] = r;
                    dh_out[lane] = dh;
                    u_out[lane] = u;
                    write_doc_to_tile(tc, tz, ts, n_blocks, 0, lane, c_u8, z_loc, s_loc);
                }
                Ok(())
            },
        )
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
    n_tiles: usize,
    written_docs: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
    exact: BuilderExact,
}

struct QuantizedBuffers {
    padded_dim: usize,
    n_blocks: usize,
    n_tiles: usize,
    exact_len: usize,
    tile_codes: Vec<i8>,
    tile_zps: Vec<i16>,
    tile_steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
    u_sq: Vec<u64>,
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

    fn alloc_quantized(logical_dim: usize, n_docs: usize) -> Result<QuantizedBuffers> {
        let padded_dim = padded_dim_for(logical_dim)?;
        let n_blocks = padded_dim / BLOCK_SIZE;
        let n_tiles = n_docs.div_ceil(TILE_DOCS);
        let tile_code_stride = n_blocks * TILE_BLOCK_BYTES;
        let tile_meta_stride = n_blocks * TILE_DOCS;
        let overflow = || UltrafineError::InvalidParameter("index size overflow".to_string());
        let code_len = n_tiles.checked_mul(tile_code_stride).ok_or_else(overflow)?;
        let meta_len = n_tiles.checked_mul(tile_meta_stride).ok_or_else(overflow)?;
        let exact_len = n_docs
            .checked_mul(padded_dim)
            .filter(|&n| n <= (isize::MAX as usize) / std::mem::size_of::<i16>())
            .ok_or_else(overflow)?;
        let tile_codes = huge_vec(code_len, 0i8);
        let tile_zps = huge_vec(meta_len, 0i16);
        let tile_steps = huge_vec(meta_len, 1u16);
        let r_l2 = vec![0u32; n_docs];
        let d_hat_l2 = vec![0u32; n_docs];
        let u_sq = vec![0u64; n_docs];
        Ok(QuantizedBuffers {
            padded_dim,
            n_blocks,
            n_tiles,
            exact_len,
            tile_codes,
            tile_zps,
            tile_steps,
            r_l2,
            d_hat_l2,
            u_sq,
        })
    }

    /// Pre-allocate an in-memory index builder for `n_docs` rows of `logical_dim` coordinates.
    ///
    /// # Errors
    /// `InvalidDim` for `logical_dim == 0` or `logical_dim > MAX_DIM`; `InvalidParameter` if the
    /// index dimensions overflow addressable memory.
    pub fn in_memory(logical_dim: usize, n_docs: usize) -> Result<Self> {
        let q = Self::alloc_quantized(logical_dim, n_docs)?;
        let exact_i16 = vec![0i16; q.exact_len];
        Ok(Self {
            logical_dim,
            padded_dim: q.padded_dim,
            n_blocks: q.n_blocks,
            n_docs,
            n_tiles: q.n_tiles,
            written_docs: 0,
            tile_codes: q.tile_codes,
            tile_zps: q.tile_zps,
            tile_steps: q.tile_steps,
            r_l2: q.r_l2,
            d_hat_l2: q.d_hat_l2,
            u_sq: q.u_sq,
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
        let q = Self::alloc_quantized(logical_dim, n_docs)?;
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
            q.padded_dim,
            std::mem::size_of::<i16>(),
            MMAP_I16_BUDGET_BYTES,
        );
        let chunk_i16 = vec![0i16; subchunk_docs * q.padded_dim];
        Ok(Self {
            logical_dim,
            padded_dim: q.padded_dim,
            n_blocks: q.n_blocks,
            n_docs,
            n_tiles: q.n_tiles,
            written_docs: 0,
            tile_codes: q.tile_codes,
            tile_zps: q.tile_zps,
            tile_steps: q.tile_steps,
            r_l2: q.r_l2,
            d_hat_l2: q.d_hat_l2,
            u_sq: q.u_sq,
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
                quantize_pack_span(
                    offset,
                    count,
                    self.logical_dim,
                    self.padded_dim,
                    self.n_blocks,
                    rows,
                    i16_slice,
                    &mut self.tile_codes,
                    &mut self.tile_zps,
                    &mut self.tile_steps,
                    &mut self.r_l2,
                    &mut self.d_hat_l2,
                    &mut self.u_sq,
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
                    quantize_pack_span(
                        global_off,
                        sub,
                        self.logical_dim,
                        self.padded_dim,
                        self.n_blocks,
                        float_slice,
                        i16_slice,
                        &mut self.tile_codes,
                        &mut self.tile_zps,
                        &mut self.tile_steps,
                        &mut self.r_l2,
                        &mut self.d_hat_l2,
                        &mut self.u_sq,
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
            n_tiles: self.n_tiles,
            tile_codes: self.tile_codes,
            tile_zps: self.tile_zps,
            tile_steps: self.tile_steps,
            r_l2: self.r_l2,
            d_hat_l2: self.d_hat_l2,
            u_sq: self.u_sq,
            max_rd: OnceLock::new(),
            row_meta: OnceLock::new(),
            exact,
        })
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

/// A `Vec` of `n` copies of `fill` for a large RAM-resident array (the INT8 tile codes and
/// their per-block metadata). On Linux it is advised `MADV_HUGEPAGE` *before* its pages are
/// first touched, so they fault in as transparent hugepages where THP is in `madvise` mode
/// (the common default): the scan then takes far fewer TLB misses (1M x 768d, EPYC 7763:
/// 70.9 -> 45.5 ms per single-thread scan; neutral on Neoverse N2). Advisory only.
pub(super) fn huge_vec<T: Copy>(n: usize, fill: T) -> Vec<T> {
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

/// Minimum document batch size for parallel bulk ingest and tile-parallel compaction.
pub(crate) const BULK_PAR_MIN_DOCS: usize = 256;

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
            n_tiles: 0,
            tile_codes: Vec::new(),
            tile_zps: Vec::new(),
            tile_steps: Vec::new(),
            r_l2: Vec::new(),
            d_hat_l2: Vec::new(),
            u_sq: Vec::new(),
            max_rd: OnceLock::new(),
            row_meta: OnceLock::new(),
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
                .with_min_len(par_min_len())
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
            row_meta: OnceLock::new(),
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
    /// the starting slot index. Pre-resizes tile arrays once and quantizes full aligned tiles in
    /// parallel when `rem >= BULK_PAR_MIN_DOCS` under `threads`.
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
        let n = padded_docs.len() / self.padded_dim;
        debug_assert!(n > 0);

        let start_slot = self.n_docs;
        let n_blocks = self.n_blocks;
        let padded_dim = self.padded_dim;
        let code_stride = n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = n_blocks * TILE_DOCS;
        self.grow_quantized(start_slot + n);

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
    }

    /// Room for the quantized form of `new_n_docs` rows; `n_docs` stays.
    pub(super) fn grow_quantized(&mut self, new_n_docs: usize) {
        let code_stride = self.n_blocks * TILE_BLOCK_BYTES;
        let meta_stride = self.n_blocks * TILE_DOCS;
        let new_tiles = new_n_docs.div_ceil(TILE_DOCS);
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
    }

    /// Count the rows after `n_docs`, whose quantized form is written, as documents with the exact
    /// rows `padded_docs`.
    pub(super) fn finish_append(&mut self, padded_docs: &[i16]) {
        let start_slot = self.n_docs;
        let new_n_docs = start_slot + padded_docs.len() / self.padded_dim;
        self.row_meta = OnceLock::new();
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
                let ExactStore::Mmap { mmap, .. } = old else {
                    unreachable!()
                };
                self.exact = ExactStore::MmapPlusDelta {
                    base_mmap: mmap,
                    base_docs: start_slot,
                    delta_i16: padded_docs.to_vec(),
                };
            }
        }
        self.n_docs = new_n_docs;
    }
}
