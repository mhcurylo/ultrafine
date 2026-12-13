//! `UFV3` index file format: header, layout and (de)serialization.

use std::io::Seek as _;

use super::exact::open_exact_file;
use super::*;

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
    tile_meta_bytes: usize,
    r_bytes: usize,
    expected_ufv_len: u64,
    expected_exact_bytes: usize,
    basis_bytes: usize,
    lvl_elems: usize,
}

fn checked_ufv3_layout(n_docs_u64: u64, padded_dim: usize, has_basis: bool) -> Result<Ufv3Layout> {
    let n_blocks = padded_dim / BLOCK_SIZE;
    let n_docs = checked_n_docs(n_docs_u64, padded_dim)?;
    let n_tiles = n_docs.div_ceil(TILE_DOCS);
    let tile_codes_bytes = n_tiles * n_blocks * TILE_BLOCK_BYTES;
    let tile_meta_elems = n_tiles * n_blocks * TILE_DOCS;
    let tile_meta_bytes = tile_meta_elems * 2;
    let r_bytes = n_docs * 4;
    let basis_bytes = if has_basis {
        padded_dim * padded_dim * 4
    } else {
        0
    };
    let lvl_elems = if has_basis {
        n_tiles * n_blocks.div_ceil(LEVEL_BLOCKS) * 2 * TILE_DOCS
    } else {
        0
    };
    let expected_ufv_len = (UFV3_HEADER_LEN as u64)
        + tile_codes_bytes as u64
        + (tile_meta_bytes as u64) * 2
        + (r_bytes as u64) * 4
        + 4
        + basis_bytes as u64
        + (lvl_elems as u64) * 4;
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
        basis_bytes,
        lvl_elems,
    })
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
    basis: Option<&Basis>,
    lvl_norms: &[u32],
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
        // D-046 trailer: basis flag, then the integer matrix and the per-level norms.
        w.write_all(&u32::from(basis.is_some()).to_le_bytes())?;
        if let Some(b) = basis {
            for chunk in b.matrix().chunks(16384) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&buf)?;
            }
            for chunk in lvl_norms.chunks(16384) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                w.write_all(&buf)?;
            }
        }
        w.flush()?;
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&ufv_tmp, ufv_path)?;
    Ok(())
}

impl VerifiedIndex {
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
            self.basis.as_deref(),
            &self.lvl_norms,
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

    /// Load a persisted index from `dir` (`index.ufv` + `exact_i16.bin`, `UFV3`) with strict
    /// header and body validation.
    pub fn load(dir: &Path, use_mmap: bool) -> Result<Self> {
        let ufv_path = dir.join("index.ufv");
        let exact_path = dir.join("exact_i16.bin");

        let ufv_file = File::open(&ufv_path)?;
        let ufv_len = ufv_file.metadata()?.len();
        if ufv_len < UFV3_HEADER_LEN as u64 {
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

            let base = checked_ufv3_layout(n_docs_u64, padded_dim, false)?;
            let has_basis = ufv_len > base.expected_ufv_len && {
                let mut flag = [0u8; 4];
                let mut f = File::open(&ufv_path)?;
                f.seek(std::io::SeekFrom::Start(base.expected_ufv_len - 4))?;
                f.read_exact(&mut flag)?;
                u32::from_le_bytes(flag) == 1
            };
            let layout = checked_ufv3_layout(n_docs_u64, padded_dim, has_basis)?;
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

            let mut flag = [0u8; 4];
            reader.read_exact(&mut flag)?;
            if u32::from_le_bytes(flag) != u32::from(has_basis) {
                return Err(UltrafineError::CorruptIndex(
                    "invalid basis flag in index.ufv".to_string(),
                ));
            }
            let (basis, lvl_norms) = if has_basis {
                let mut raw_m = vec![0u8; layout.basis_bytes];
                reader.read_exact(&mut raw_m)?;
                let m: Vec<i32> = raw_m
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                let mut raw_l = vec![0u8; layout.lvl_elems * 4];
                reader.read_exact(&mut raw_l)?;
                let lvl: Vec<u32> = raw_l
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                // The defect bound is recomputed, never trusted from the file.
                let b = Basis::from_matrix(padded_dim, m).ok_or_else(|| {
                    UltrafineError::CorruptIndex("invalid basis in index.ufv".to_string())
                })?;
                (Some(std::sync::Arc::new(b)), lvl)
            } else {
                (None, Vec::new())
            };

            let exact = open_exact_file(
                exact_path,
                layout.n_docs,
                layout.expected_exact_bytes,
                use_mmap,
            )?;

            let out = Self {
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
                basis,
                lvl_norms,
                max_u_sq: OnceLock::new(),
                exact,
            };
            return Ok(out);
        }

        Err(UltrafineError::CorruptIndex(
            "invalid index.ufv magic".to_string(),
        ))
    }
}
