//! `UFV3` index file format: header, layout and (de)serialization.

use super::VerifiedIndex;
use super::build::huge_vec;
use super::exact::{ExactStore, open_exact_file};
use crate::error::{Result, UltrafineError};
use crate::simd::{TILE_BLOCK_BYTES, TILE_DOCS};
use crate::types::{BLOCK_SIZE, S_REF};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const UFV3_MAGIC: &[u8; 8] = b"UFV3\0\0\0\0";

const UFV3_VERSION: u32 = 3;

const UFV3_HEADER_LEN: usize = 44;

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
    n_tiles: usize,
    tile_codes_bytes: usize,
    tile_meta_elems: usize,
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
        expected_ufv_len,
        expected_exact_bytes,
    })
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

impl_le_int!(i16, u16, u32, u64);

pub(super) fn write_le_slice<T: LeInt, W: Write>(w: &mut W, slice: &[T]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `T` is a fixed-width integer (`i16`/`u16`/`u32`/`u64`) with no padding bytes;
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
        // SAFETY: `T` is a fixed-width integer (`i16`/`u16`/`u32`/`u64`) with no padding bytes,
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

#[allow(clippy::too_many_arguments)]
pub(super) fn write_ufv3_file(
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
        write_le_slice(&mut w, tile_zps)?;
        write_le_slice(&mut w, tile_steps)?;
        write_le_slice(&mut w, r_l2)?;
        write_le_slice(&mut w, d_hat_l2)?;
        write_le_slice(&mut w, u_sq)?;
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

    /// Load a persisted index from `dir` (`index.ufv` + `exact_i16.bin`, `UFV3`) with strict
    /// header and body validation.
    ///
    /// # Errors
    /// `CorruptIndex` for a header or body that fails validation; `Io`.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        Self::load_checked(dir, use_mmap, None)
    }

    /// [`Self::load`], also checking every byte of `index.ufv` against its block CRC32s (of
    /// `block_bytes` each) when `expected` is given (one pass over bytes already in RAM). `exact_i16.bin` is not read
    /// here; `scrub()` checks it.
    pub(crate) fn load_checked(
        dir: &Path,
        use_mmap: bool,
        expected: Option<(&crate::disk::checksum::FileChecksums, usize)>,
    ) -> Result<Self> {
        let ufv_path = dir.join("index.ufv");
        let exact_path = dir.join("exact_i16.bin");

        let ufv_file = File::open(&ufv_path)?;
        let ufv_len = ufv_file.metadata()?.len();
        if ufv_len < UFV3_HEADER_LEN as u64 {
            return Err(UltrafineError::CorruptIndex(
                "index.ufv truncated header".to_string(),
            ));
        }
        if let Some((e, _)) = expected
            && e.file_len != ufv_len
        {
            return Err(UltrafineError::CorruptIndex(format!(
                "index.ufv is {ufv_len} bytes, checksums.bin recorded {}",
                e.file_len
            )));
        }

        let mut reader = crate::disk::checksum::VerifyingReader::new(
            BufReader::with_capacity(4 * 1024 * 1024, ufv_file),
            expected.map(|(e, _)| e),
            expected.map_or(1, |(_, b)| b),
        );
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;

        if &magic == UFV3_MAGIC {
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

            let mut tile_zps = huge_vec(layout.tile_meta_elems, 0i16);
            read_le_slice(&mut reader, &mut tile_zps)?;

            let mut tile_steps = huge_vec(layout.tile_meta_elems, 0u16);
            read_le_slice(&mut reader, &mut tile_steps)?;
            if tile_steps.contains(&0) {
                return Err(UltrafineError::CorruptIndex(
                    "invalid zero step in index.ufv".to_string(),
                ));
            }

            let mut r_l2 = vec![0u32; layout.n_docs];
            read_le_slice(&mut reader, &mut r_l2)?;

            let mut d_hat_l2 = vec![0u32; layout.n_docs];
            read_le_slice(&mut reader, &mut d_hat_l2)?;

            let mut u_sq = vec![0u64; layout.n_docs];
            read_le_slice(&mut reader, &mut u_sq)?;
            reader.finish()?;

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

        Err(UltrafineError::CorruptIndex(
            "invalid index.ufv magic".to_string(),
        ))
    }
}
