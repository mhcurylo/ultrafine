//! `UFV3` index file format (version 4): header, layout and (de)serialization.
//!
//! Little-endian: the 44-byte header (magic, version, logical and padded dimension, row count,
//! block size, tile width, `S_REF`), then the columns codes, zero points, steps, `r_l2`,
//! `d_hat_l2`, `u_sq`, then a trailer: the CRC32 of every preceding byte.
//!
//! The first three columns are in tiles of [`TILE_DOCS`] docs, the last tile padded with docs of
//! codes and zero points 0 and steps 1. A tile holds per block 512 code bytes (`code ^ 0x80`): for
//! each 4 docs, 8 times 4 codes of each doc; and per block one zero point and one step per doc.
//! In RAM the rows are doc-contiguous ([`QuantRows`]); [`write_tiles`] and [`read_tiles`] convert.

use super::build::MAX_STEP;
use super::exact::{ExactStore, open_exact_file};
use super::rows::QuantRows;
use super::{VerifiedIndex, ceilsqrt_u64, padded_dim_for};
use crate::disk::checksum::{FileChecksums, VerifyingReader};
use crate::error::{Result, UltrafineError};
use crate::simd::TILE_DOCS;
use crate::simd::rows::{GROUP_BLOCKS, code_offset, zp_offset};
use crate::types::{BLOCK_SIZE, S_REF};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const UFV3_MAGIC: &[u8; 8] = b"UFV3\0\0\0\0";

const UFV3_VERSION: u32 = 4;

const UFV3_HEADER_LEN: usize = 44;

const UFV3_TRAILER_LEN: usize = 4;

/// Code bytes of one block of a tile.
const TILE_BLOCK_BYTES: usize = TILE_DOCS * BLOCK_SIZE;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) fn create_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub(super) fn temp_sibling_path(target: &Path) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = target
        .file_name()
        .expect("target path has file name")
        .to_string_lossy();
    target.with_file_name(format!(".{name}.tmp.{pid}.{id}"))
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

struct Ufv3Layout {
    n_docs: usize,
    n_blocks: usize,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
}

fn checked_ufv3_layout(n_docs_u64: u64, padded_dim: usize) -> Result<Ufv3Layout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let n_docs = checked_n_docs(n_docs_u64, padded_dim)?;
    let tile_bytes = n_blocks * (TILE_BLOCK_BYTES + TILE_DOCS * 4);
    let expected_ufv_len = (UFV3_HEADER_LEN + UFV3_TRAILER_LEN) as u64
        + n_docs.div_ceil(TILE_DOCS) as u64 * tile_bytes as u64
        + n_docs as u64 * 16;
    Ok(Ufv3Layout {
        n_docs,
        n_blocks,
        expected_ufv_len,
        expected_exact_bytes: n_docs * padded_dim * 2,
    })
}

/// Offset in a tile's codes of codes `4 * g..4 * g + 4` of block `b` of its doc `lane`.
#[inline(always)]
const fn tile_offset(b: usize, lane: usize, g: usize) -> usize {
    b * TILE_BLOCK_BYTES + lane / 4 * 4 * BLOCK_SIZE + g * 16 + lane % 4 * 4
}

/// Write the tiled columns of `rows`.
fn write_tiles<W: Write>(w: &mut W, n_blocks: usize, rows: &QuantRows) -> std::io::Result<()> {
    let tiles = || {
        (0..rows.len())
            .step_by(TILE_DOCS)
            .map(|d| d..(d + TILE_DOCS).min(rows.len()))
    };
    let mut codes = vec![0u8; n_blocks * TILE_BLOCK_BYTES];
    for docs in tiles() {
        codes.fill(0);
        for (lane, doc) in docs.enumerate() {
            let row = rows.row(doc).0;
            for b in 0..n_blocks {
                for g in 0..BLOCK_SIZE / 4 {
                    let from = code_offset(b, 4 * g);
                    let quad = u32::from_ne_bytes(*row[from..].first_chunk().expect("4 codes"));
                    let to = tile_offset(b, lane, g);
                    codes[to..to + 4].copy_from_slice(&(quad ^ 0x8080_8080).to_ne_bytes());
                }
            }
        }
        w.write_all(&codes)?;
    }
    let mut metas = vec![0i16; n_blocks * TILE_DOCS];
    for (at, padding) in [(0, 0), (GROUP_BLOCKS, 1)] {
        for docs in tiles() {
            metas.fill(padding);
            for (lane, doc) in docs.enumerate() {
                let row = rows.row(doc).1;
                for b in 0..n_blocks {
                    metas[b * TILE_DOCS + lane] = row[zp_offset(b) + at];
                }
            }
            write_le_slice(w, &metas)?;
        }
    }
    Ok(())
}

/// Read what [`write_tiles`] wrote into `rows`, which are zero. `Some` is a step that no block has:
/// an error unless a checksum mismatch explains it.
fn read_tiles<R: Read>(
    r: &mut R,
    n_blocks: usize,
    rows: &mut QuantRows,
) -> std::io::Result<Option<u16>> {
    let n = rows.len();
    let mut rows = rows.tail_mut(0);
    let tiles = || (0..n).step_by(TILE_DOCS).map(|d| d..(d + TILE_DOCS).min(n));
    let mut codes = vec![0u8; n_blocks * TILE_BLOCK_BYTES];
    for docs in tiles() {
        r.read_exact(&mut codes)?;
        for (lane, doc) in docs.enumerate() {
            let row = rows.row_mut(doc).0;
            for b in 0..n_blocks {
                for g in 0..BLOCK_SIZE / 4 {
                    let from = tile_offset(b, lane, g);
                    let quad = u32::from_ne_bytes(*codes[from..].first_chunk().expect("4 codes"));
                    let to = code_offset(b, 4 * g);
                    row[to..to + 4].copy_from_slice(&(quad ^ 0x8080_8080).to_ne_bytes());
                }
            }
        }
    }
    let mut bad_step = None;
    let mut metas = vec![0i16; n_blocks * TILE_DOCS];
    for at in [0, GROUP_BLOCKS] {
        for docs in tiles() {
            read_le_slice(r, &mut metas)?;
            if at != 0 && bad_step.is_none() {
                let mut steps = metas.iter().map(|&s| s as u16);
                bad_step = steps.find(|&s| s == 0 || s > MAX_STEP);
            }
            for (lane, doc) in docs.enumerate() {
                let row = rows.row_mut(doc).1;
                for b in 0..n_blocks {
                    row[zp_offset(b) + at] = metas[b * TILE_DOCS + lane];
                }
            }
        }
    }
    Ok(bad_step)
}

mod sealed {
    pub trait Sealed {}
}

pub(super) trait LeInt: sealed::Sealed + Copy {
    #[cfg(not(target_endian = "little"))]
    fn write_le<W: Write>(self, w: &mut W) -> std::io::Result<()>;
    #[cfg(not(target_endian = "little"))]
    fn read_le<R: Read>(r: &mut R) -> std::io::Result<Self>;
}

macro_rules! impl_le_int {
    ($($t:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            impl LeInt for $t {
                #[cfg(not(target_endian = "little"))]
                fn write_le<W: Write>(self, w: &mut W) -> std::io::Result<()> {
                    w.write_all(&self.to_le_bytes())
                }
                #[cfg(not(target_endian = "little"))]
                fn read_le<R: Read>(r: &mut R) -> std::io::Result<Self> {
                    let mut b = [0u8; std::mem::size_of::<$t>()];
                    r.read_exact(&mut b)?;
                    Ok(Self::from_le_bytes(b))
                }
            }
        )+
    };
}

impl_le_int!(i16, u32, u64);

pub(super) fn write_le_slice<T: LeInt, W: Write>(w: &mut W, slice: &[T]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `T` is a fixed-width integer (`i16`/`u32`/`u64`) with no padding bytes;
        // alignment 1 for `&[u8]` is always satisfied.
        let bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        };
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            v.write_le(w)?;
        }
        Ok(())
    }
}

fn read_le_slice<T: LeInt, R: Read>(r: &mut R, slice: &mut [T]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `T` is a fixed-width integer (`i16`/`u32`/`u64`) with no padding bytes,
        // populated directly from disk in little-endian order.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(slice),
            )
        };
        r.read_exact(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for slot in slice {
            *slot = T::read_le(r)?;
        }
        Ok(())
    }
}

/// Hashes every byte written through it.
struct CrcWriter<W> {
    inner: W,
    hasher: crc32fast::Hasher,
}

impl<W: Write> Write for CrcWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// How a load checks the bytes of `index.ufv`. Each choice hashes them at most once.
#[derive(Clone, Copy)]
pub(crate) enum UfvCheck<'a> {
    /// Against the file's own CRC32 trailer.
    Trailer,
    /// Against the per-block CRC32s (of the given block size) that `checksums.bin` records for
    /// the whole file, trailer included. The trailer is not compared.
    Blocks(&'a FileChecksums, usize),
    /// Not at all: this process just wrote the file, or the caller checks its blocks separately.
    Unchecked,
}

/// Hashes every byte read through it when `hasher` is set.
struct CrcReader<R> {
    inner: R,
    hasher: Option<crc32fast::Hasher>,
}

impl<R: Read> Read for CrcReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if let Some(h) = &mut self.hasher {
            h.update(&buf[..n]);
        }
        Ok(n)
    }
}

/// Check that each per-row bound is one the quantizer can produce for `i16` rows of `padded_dim`
/// coordinates. A block step is at most `257` ([`MAX_STEP`]) and rounding is to nearest, so a
/// coordinate's residual is at most `128`.
///
/// Passing does not make a bound right: a value that is too small for its row prunes wrongly and
/// is caught only by a checksum.
fn check_row_bounds(padded_dim: usize, r_l2: &[u32], d_hat_l2: &[u32], u_sq: &[u64]) -> Result<()> {
    const MAX_ABS: u64 = 1 << 15;
    const MAX_RESIDUAL: u64 = 128;
    let d = padded_dim as u64;
    let max_r = ceilsqrt_u64(d * MAX_RESIDUAL * MAX_RESIDUAL);
    let max_dh = ceilsqrt_u64(d * (MAX_ABS + MAX_RESIDUAL) * (MAX_ABS + MAX_RESIDUAL));
    let max_u = d * MAX_ABS * MAX_ABS;
    let max = |col: &[u32]| u64::from(col.iter().copied().max().unwrap_or(0));
    for (name, got, bound) in [
        ("r_l2", max(r_l2), max_r),
        ("d_hat_l2", max(d_hat_l2), max_dh),
        ("u_sq", u_sq.iter().copied().max().unwrap_or(0), max_u),
    ] {
        if got > bound {
            return Err(UltrafineError::CorruptIndex(format!(
                "index.ufv {name} {got} exceeds the bound {bound} for dimension {padded_dim}"
            )));
        }
    }
    Ok(())
}

pub(super) fn write_ufv_file(
    ufv_path: &Path,
    logical_dim: usize,
    padded_dim: usize,
    rows: &QuantRows,
) -> Result<()> {
    let logical_dim_u32 =
        u32::try_from(logical_dim).map_err(|_| UltrafineError::InvalidDim { dim: logical_dim })?;
    let padded_dim_u32 =
        u32::try_from(padded_dim).map_err(|_| UltrafineError::InvalidDim { dim: logical_dim })?;
    let ufv_tmp = temp_sibling_path(ufv_path);
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&ufv_tmp)?;
        let mut w = CrcWriter {
            inner: BufWriter::with_capacity(4 * 1024 * 1024, file),
            hasher: crc32fast::Hasher::new(),
        };

        w.write_all(UFV3_MAGIC)?;
        w.write_all(&UFV3_VERSION.to_le_bytes())?;
        w.write_all(&logical_dim_u32.to_le_bytes())?;
        w.write_all(&padded_dim_u32.to_le_bytes())?;
        w.write_all(&(rows.len() as u64).to_le_bytes())?;
        w.write_all(&(BLOCK_SIZE as u32).to_le_bytes())?;
        w.write_all(&(TILE_DOCS as u32).to_le_bytes())?;
        w.write_all(&S_REF.to_le_bytes())?;

        write_tiles(&mut w, padded_dim / BLOCK_SIZE, rows)?;
        write_le_slice(&mut w, &rows.r_l2)?;
        write_le_slice(&mut w, &rows.d_hat_l2)?;
        write_le_slice(&mut w, &rows.u_sq)?;
        let crc = w.hasher.finalize();
        let mut w = w.inner;
        w.write_all(&crc.to_le_bytes())?;
        w.flush()?;
        crate::disk::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&ufv_tmp, ufv_path)?;
    Ok(())
}

impl VerifiedIndex {
    /// Persist the compressed index (`index.ufv` in `UFV3` format) and exact fallback vectors
    /// (`exact_i16.bin`) to `dir` atomically via temp-file + `fs::rename`.
    ///
    /// # Errors
    /// `Io` when a file cannot be written, synced or renamed.
    pub fn save(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        write_ufv_file(
            &dir.join("index.ufv"),
            self.logical_dim,
            self.padded_dim,
            &self.rows,
        )?;
        let exact_path = dir.join("exact_i16.bin");

        // By file identity, not by path: another build may have replaced the file at that path.
        if !self.exact.is_file(&exact_path) {
            let exact_tmp = temp_sibling_path(&exact_path);
            {
                let ef = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&exact_tmp)?;
                let mut ew = BufWriter::with_capacity(4 * 1024 * 1024, ef);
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
                        write_le_slice(&mut ew, delta_i16)?;
                    }
                    ExactStore::Memory(vec) => {
                        write_le_slice(&mut ew, vec)?;
                    }
                }
                ew.flush()?;
                crate::disk::durable::sync_all(&ew.into_inner().expect("flushed BufWriter"))?;
            }
            fs::rename(&exact_tmp, &exact_path)?;
        }

        Ok(())
    }

    /// Load an index saved by [`Self::save`] from `dir` (`index.ufv` + `exact_i16.bin`).
    ///
    /// `index.ufv` ends in a CRC32 of its contents, which is checked here. That catches bit rot
    /// and truncated or partial writes. It does not authenticate the file: whoever can edit it can
    /// recompute the CRC32, and altered error bounds that pass the range checks give wrong results
    /// without an error. Load only files from a source you trust.
    ///
    /// `exact_i16.bin` has no checksum here; only its length is checked. A
    /// [`VerifiedStore`](crate::VerifiedStore) records checksums of both files.
    ///
    /// # Errors
    /// `CorruptIndex` when `index.ufv` fails its CRC32, was written by another format version, or
    /// holds values no index has, and when a file has the wrong length; `Io`.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        Self::load_checked(dir, use_mmap, UfvCheck::Trailer)
    }

    /// [`Self::load`] with the bytes of `index.ufv` checked as `check` says. `exact_i16.bin` is
    /// not read here; `scrub()` checks it.
    pub(crate) fn load_checked(dir: &Path, use_mmap: bool, check: UfvCheck<'_>) -> Result<Self> {
        let ufv_path = dir.join("index.ufv");
        let exact_path = dir.join("exact_i16.bin");

        let ufv_file = File::open(&ufv_path)?;
        let ufv_len = ufv_file.metadata()?.len();
        if ufv_len < UFV3_HEADER_LEN as u64 {
            return Err(UltrafineError::CorruptIndex(
                "index.ufv truncated header".to_string(),
            ));
        }
        let blocks = match check {
            UfvCheck::Blocks(e, block_bytes) => Some((e, block_bytes)),
            UfvCheck::Trailer | UfvCheck::Unchecked => None,
        };
        if let Some((e, _)) = blocks
            && e.file_len != ufv_len
        {
            return Err(UltrafineError::CorruptIndex(format!(
                "index.ufv is {ufv_len} bytes, checksums.bin recorded {}",
                e.file_len
            )));
        }

        let mut reader = CrcReader {
            inner: VerifyingReader::new(
                BufReader::with_capacity(4 * 1024 * 1024, ufv_file),
                blocks.map(|(e, _)| e),
                blocks.map_or(1, |(_, b)| b),
            ),
            hasher: matches!(check, UfvCheck::Trailer).then(crc32fast::Hasher::new),
        };
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;

        if &magic == UFV3_MAGIC {
            let mut rest = [0u8; UFV3_HEADER_LEN - 8];
            reader.read_exact(&mut rest)?;
            let version = u32::from_le_bytes(rest[0..4].try_into().unwrap());
            if version != UFV3_VERSION {
                return Err(UltrafineError::CorruptIndex(format!(
                    "index.ufv has version {version}, this build reads version {UFV3_VERSION}: \
                     rebuild the index from its vectors"
                )));
            }
            let logical_dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
            let padded_dim = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
            let n_docs_u64 = u64::from_le_bytes(rest[12..20].try_into().unwrap());
            let block_size = u32::from_le_bytes(rest[20..24].try_into().unwrap()) as usize;
            let tile_docs = u32::from_le_bytes(rest[24..28].try_into().unwrap()) as usize;
            let s_ref = i64::from_le_bytes(rest[28..36].try_into().unwrap());
            if padded_dim_for(logical_dim).ok() != Some(padded_dim) {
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

            let mut rows = QuantRows::zeroed(layout.n_blocks, layout.n_docs)
                .ok_or_else(|| UltrafineError::CorruptIndex("index size overflow".to_string()))?;
            let bad_step = read_tiles(&mut reader, layout.n_blocks, &mut rows)?;
            read_le_slice(&mut reader, &mut rows.r_l2)?;
            read_le_slice(&mut reader, &mut rows.d_hat_l2)?;
            read_le_slice(&mut reader, &mut rows.u_sq)?;
            let crc = reader.hasher.take().map(crc32fast::Hasher::finalize);
            let mut trailer = [0u8; UFV3_TRAILER_LEN];
            reader.read_exact(&mut trailer)?;
            if crc.is_some_and(|crc| crc != u32::from_le_bytes(trailer)) {
                return Err(UltrafineError::CorruptIndex(
                    "index.ufv fails its CRC32".to_string(),
                ));
            }
            reader.inner.finish()?;

            if let Some(step) = bad_step {
                return Err(UltrafineError::CorruptIndex(format!(
                    "index.ufv block step {step} is not in 1..={MAX_STEP}"
                )));
            }
            check_row_bounds(padded_dim, &rows.r_l2, &rows.d_hat_l2, &rows.u_sq)?;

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
                rows,
                max_rd: OnceLock::new(),
                exact,
            });
        }

        Err(UltrafineError::CorruptIndex(
            "invalid index.ufv magic".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::VerifiedIndex;

    /// `u_sq` (`||u_d||^2` of the exact `i16` row) is computed at build, persisted in `index.ufv`
    /// and read back on open, so an mmap open needs no pass over `exact_i16.bin`.
    #[test]
    fn u_sq_is_exact_and_persisted() {
        let dim = 40;
        let n_docs = 37;
        let docs: Vec<f32> = (0..n_docs * dim)
            .map(|i| ((i * 2_654_435_761usize % 4096) as f32) / 2048.0 - 1.0)
            .collect();
        let mut row = vec![0i16; 64];
        let want: Vec<u64> = docs
            .chunks(dim)
            .map(|d| {
                crate::quantize_f32_to_i16_padded(d, &mut row).unwrap();
                row.iter()
                    .map(|&x| (i64::from(x) * i64::from(x)) as u64)
                    .sum()
            })
            .collect();
        let tmp = tempfile::TempDir::new().unwrap();
        let idx =
            VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("exact_i16.bin")).unwrap();
        idx.save(tmp.path()).unwrap();
        for (name, idx) in [
            ("built", idx),
            ("mmap", VerifiedIndex::load(tmp.path(), true).unwrap()),
            ("memory", VerifiedIndex::load(tmp.path(), false).unwrap()),
        ] {
            let got: Vec<u64> = (0..n_docs).map(|d| idx.u_sq(d)).collect();
            assert_eq!(got, want, "{name}");
        }
    }
}
