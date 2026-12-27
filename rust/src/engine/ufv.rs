//! `UFV3` index file format (version 5): header, layout and (de)serialization.
//!
//! Little-endian: the 44-byte header (magic, version, logical and padded dimension, row count,
//! block size, codes per group, `S_REF`), 20 zero bytes, then the columns codes, block metadata, `r_l2`,
//! `d_hat_l2`, `u_sq` as they are in RAM ([`QuantRows`], [`crate::simd::rows`]), then a trailer:
//! the CRC32 of every preceding byte.
//!
//! Version 4 is read and not written. It has the tile width in place of the codes per group, and
//! codes, zero points and steps in three columns of tiles; see [`read_tiles`].

use super::exact::{ExactStore, open_exact_file};
use super::rows::QuantRows;
use super::{VerifiedIndex, ceilsqrt_u64, padded_dim_for};
use crate::disk::checksum::{CrcWriter, FileChecksums, VerifyingReader};
use crate::error::{Result, UltrafineError};
use crate::simd::TILE_DOCS;
use crate::simd::quantize::MAX_STEP;
use crate::simd::rows::{GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, code_offset, zp_offset};
use crate::types::{BLOCK_SIZE, S_REF};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const UFV3_MAGIC: &[u8; 8] = b"UFV3\0\0\0\0";

const UFV3_VERSION: u32 = 5;

/// The older version that is still read.
const TILED_VERSION: u32 = 4;

const UFV3_HEADER_LEN: usize = 44;

/// Zeros after the header, so that the codes start at a multiple of 64 bytes in the file as they do
/// in RAM: Zen 3 copies from the page cache at a quarter of the speed when the target is a few
/// bytes further into its page than the source. Version 4 has none.
const UFV3_HEADER_PAD: usize = 20;

const _: () = assert!((UFV3_HEADER_LEN + UFV3_HEADER_PAD).is_multiple_of(64));

const UFV3_TRAILER_LEN: usize = 4;

/// Bytes read or written at a time: few enough to be hashed while they are in cache.
const PIECE_BYTES: usize = 256 * 1024;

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

struct Ufv3Layout {
    n_docs: usize,
    n_blocks: usize,
    /// Bytes of the codes, zero points and steps.
    rows_len: u64,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
}

fn checked_ufv3_layout(version: u32, n_docs_u64: u64, padded_dim: usize) -> Result<Ufv3Layout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let row_len = n_blocks.div_ceil(GROUP_BLOCKS) * (GROUP_CODES + GROUP_METAS * 2);
    // Half the range leaves room for the header, the trailer and a padded last tile.
    let max_docs = usize::MAX / 2 / (row_len + 16).max(padded_dim * 2);
    let n_docs = usize::try_from(n_docs_u64)
        .ok()
        .filter(|&n| n <= max_docs)
        .ok_or_else(|| UltrafineError::CorruptIndex("index size overflow".to_string()))?;
    let (pad, rows_len) = if version == TILED_VERSION {
        let tile = n_blocks * (TILE_BLOCK_BYTES + TILE_DOCS * 4);
        (0, n_docs.div_ceil(TILE_DOCS) * tile)
    } else {
        (UFV3_HEADER_PAD, n_docs * row_len)
    };
    let rows_len = rows_len as u64;
    Ok(Ufv3Layout {
        n_docs,
        n_blocks,
        rows_len,
        expected_ufv_len: (UFV3_HEADER_LEN + pad + UFV3_TRAILER_LEN) as u64
            + rows_len
            + n_docs as u64 * 16,
        expected_exact_bytes: n_docs * padded_dim * 2,
    })
}

/// The first step of `metas`, whole rows of `n_blocks` blocks, that no block has. The padding of a
/// last group is not checked: queries have scale 0 there.
fn bad_step(n_blocks: usize, metas: &[i16]) -> Option<u16> {
    let is_bad = |s: i16| (s as u16).wrapping_sub(1) >= MAX_STEP;
    metas
        .chunks_exact(n_blocks.div_ceil(GROUP_BLOCKS) * GROUP_METAS)
        .find_map(|row| {
            let (groups, _) = row.as_chunks::<GROUP_METAS>();
            let (full, last) = groups.split_at(n_blocks / GROUP_BLOCKS);
            let last = last
                .iter()
                .flat_map(|g| &g[GROUP_BLOCKS..][..n_blocks % GROUP_BLOCKS]);
            // Without an early exit, so that it is vectorized.
            let bad = full.iter().fold(false, |bad, g| {
                g[GROUP_BLOCKS..]
                    .iter()
                    .fold(bad, |bad, &s| bad | is_bad(s))
            });
            if !bad && !last.clone().any(|&s| is_bad(s)) {
                return None;
            }
            let mut steps = full.iter().flat_map(|g| &g[GROUP_BLOCKS..]).chain(last);
            steps.find(|&&s| is_bad(s)).map(|&s| s as u16)
        })
}

/// Read the codes and metadata of `rows`. `Some` is a step that no block has: an error unless a
/// checksum mismatch explains it.
fn read_rows<R: Read>(
    r: &mut R,
    n_blocks: usize,
    rows: &mut QuantRows,
) -> std::io::Result<Option<u16>> {
    let mut rows = rows.tail_mut(0);
    let (codes, metas) = rows.cells_mut();
    for piece in codes.chunks_mut(PIECE_BYTES) {
        r.read_exact(piece)?;
    }
    let mut bad = None;
    let row = n_blocks.div_ceil(GROUP_BLOCKS) * GROUP_METAS;
    for piece in metas.chunks_mut((PIECE_BYTES / 2 / row).max(1) * row) {
        read_le_slice(r, piece)?;
        bad = bad.or_else(|| bad_step(n_blocks, piece));
    }
    Ok(bad)
}

/// Offset in a tile's codes of codes `4 * g..4 * g + 4` of block `b` of its doc `lane`.
#[inline(always)]
const fn tile_offset(b: usize, lane: usize, g: usize) -> usize {
    b * TILE_BLOCK_BYTES + lane / 4 * 4 * BLOCK_SIZE + g * 16 + lane % 4 * 4
}

/// [`read_rows`] for a file of version 4, into `rows` of zeros. Its codes, zero points and steps are
/// three columns of tiles of [`TILE_DOCS`] docs, the last tile padded with docs of codes and zero
/// points 0 and steps 1. A tile holds per block 512 code bytes (`code ^ 0x80`): for each 4 docs, 8
/// times 4 codes of each doc; and per block one zero point and one step per doc.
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
        let mut w = CrcWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, file));

        w.write_all(UFV3_MAGIC)?;
        w.write_all(&UFV3_VERSION.to_le_bytes())?;
        w.write_all(&logical_dim_u32.to_le_bytes())?;
        w.write_all(&padded_dim_u32.to_le_bytes())?;
        w.write_all(&(rows.len() as u64).to_le_bytes())?;
        w.write_all(&(BLOCK_SIZE as u32).to_le_bytes())?;
        w.write_all(&(GROUP_CODES as u32).to_le_bytes())?;
        w.write_all(&S_REF.to_le_bytes())?;
        w.write_all(&[0; UFV3_HEADER_PAD])?;

        let (codes, metas) = rows.cells();
        for piece in codes.chunks(PIECE_BYTES) {
            w.write_all(piece)?;
        }
        for piece in metas.chunks(PIECE_BYTES / 2) {
            write_le_slice(&mut w, piece)?;
        }
        write_le_slice(&mut w, &rows.r_l2)?;
        write_le_slice(&mut w, &rows.d_hat_l2)?;
        write_le_slice(&mut w, &rows.u_sq)?;
        let mut w = w.finish()?;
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
    /// `CorruptIndex` when `index.ufv` fails its CRC32, has a version that this build does not
    /// read, or holds values no index has, and when a file has the wrong length; `Io`.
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

        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // Reads of `PIECE_BYTES` alone get disk requests of half the size, and a slower load.
            // SAFETY: the descriptor is open; the call is a hint and touches no memory.
            unsafe {
                libc::posix_fadvise(ufv_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            }
        }
        let mut reader = CrcReader {
            inner: VerifyingReader::new(
                ufv_file,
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
            if ![UFV3_VERSION, TILED_VERSION].contains(&version) {
                return Err(UltrafineError::CorruptIndex(format!(
                    "index.ufv has version {version}, this build reads versions \
                     {TILED_VERSION} and {UFV3_VERSION}: rebuild the index from its vectors"
                )));
            }
            let logical_dim = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
            let padded_dim = u32::from_le_bytes(rest[8..12].try_into().unwrap()) as usize;
            let n_docs_u64 = u64::from_le_bytes(rest[12..20].try_into().unwrap());
            let block_size = u32::from_le_bytes(rest[20..24].try_into().unwrap()) as usize;
            let unit = u32::from_le_bytes(rest[24..28].try_into().unwrap()) as usize;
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
            let (name, expected) = match version {
                TILED_VERSION => ("tile_docs", TILE_DOCS),
                _ => ("group_codes", GROUP_CODES),
            };
            if unit != expected {
                return Err(UltrafineError::CorruptIndex(format!(
                    "{name} mismatch: got {unit}, expected {expected}"
                )));
            }
            if s_ref != S_REF {
                return Err(UltrafineError::CorruptIndex(format!(
                    "S_REF mismatch: got {s_ref}, expected {S_REF}"
                )));
            }

            let layout = checked_ufv3_layout(version, n_docs_u64, padded_dim)?;
            if ufv_len != layout.expected_ufv_len {
                return Err(UltrafineError::CorruptIndex(format!(
                    "index.ufv size mismatch: got {ufv_len}, expected {}",
                    layout.expected_ufv_len
                )));
            }

            let mut rows = QuantRows::zeroed(layout.n_blocks, layout.n_docs)
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::OutOfMemory))?;
            let bad_step = if version == TILED_VERSION {
                let tiles = (&mut reader).take(layout.rows_len);
                let mut tiles = BufReader::with_capacity(PIECE_BYTES, tiles);
                read_tiles(&mut tiles, layout.n_blocks, &mut rows)?
            } else {
                reader.read_exact(&mut [0; UFV3_HEADER_PAD])?;
                read_rows(&mut reader, layout.n_blocks, &mut rows)?
            };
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
    use crate::threads::INLINE;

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

    /// An index mapped from disk and then grown is saved with its mapped and its new rows: the
    /// files equal those of an index built in memory from all of them.
    #[test]
    fn a_mapped_index_that_grew_saves_every_row() {
        const D: usize = 40;
        let row = |i: usize| (0..D).map(move |j| ((i * 31 + j * 17) % 23) as f32 - 11.0);
        let build = |r: std::ops::Range<usize>| {
            let rows: Vec<f32> = r.flat_map(row).collect();
            VerifiedIndex::from_f32_in_memory(D, &rows).unwrap()
        };
        let tmp = tempfile::TempDir::new().unwrap();
        let [first, grown, whole] = ["first", "grown", "whole"].map(|d| tmp.path().join(d));
        build(0..37).save(&first).unwrap();
        let mut mapped = VerifiedIndex::load(&first, true).unwrap();
        mapped.append_index(&build(37..90));
        mapped.save(&grown).unwrap();
        let all = build(0..90);
        all.save(&whole).unwrap();
        // Queries whose best rows are all mapped, all new, or some of each.
        for i in 0..90 {
            let q: Vec<f32> = row(i).collect();
            for k in [1, 7] {
                let [a, b] = [&mapped, &all].map(|x| x.search_f32(&q, k, INLINE).unwrap());
                assert_eq!(a.indices, b.indices, "row {i} k {k}");
                assert_eq!(a.raw_scores_i64, b.raw_scores_i64, "row {i} k {k}");
            }
        }
        for f in ["index.ufv", "exact_i16.bin"] {
            let [a, b] = [&grown, &whole].map(|d| std::fs::read(d.join(f)).unwrap());
            assert!(a == b, "{f}");
        }
    }
}
