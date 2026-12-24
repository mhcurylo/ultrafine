//! Index construction: quantization and bulk ingest.

use super::exact::ExactStore;
use super::rows::{CHUNK_DOCS, QuantRows, RowsMut};
use super::ufv;
use super::ufv::{create_parent_dir, temp_sibling_path};
use super::{VerifiedIndex, padded_dim_for};
use crate::error::{Result, UltrafineError};
use crate::quant::{FloatElem, in_row};
use crate::simd::TILE_DOCS;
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

    let mut codes = [0u8; BLOCK_SIZE];
    let (mut res_sq, mut d_hat_sq, mut u_sq) = (0u64, 0u64, 0u64);
    for (c, &x) in codes.iter_mut().zip(blk) {
        let x = x as i32;
        u_sq += (i64::from(x) * i64::from(x)) as u64;
        let dq = (x - zp + half) / step;
        debug_assert!((0..=255).contains(&dq));
        *c = dq as u8;
        let recon = zp + dq * step;
        let r = (x - recon) as i64;
        res_sq += (r * r) as u64;
        let rh = recon as i64;
        d_hat_sq += (rh * rh) as u64;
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
