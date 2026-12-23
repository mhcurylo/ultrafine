//! Exact `i16` reference store.

use crate::error::{Result, UltrafineError};
use crate::simd::{dot_i16_i16, dot_i16_le_bytes};
use memmap2::Mmap;
use std::fs::{File, Metadata};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Device and inode of a file. No other file has them while the file is mapped, also after its
/// path was replaced or removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileId {
    dev: u64,
    ino: u64,
}

impl FileId {
    #[cfg(unix)]
    pub(super) fn of(meta: &Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        Some(Self {
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }

    #[cfg(not(unix))]
    pub(super) fn of(_: &Metadata) -> Option<Self> {
        None
    }
}

/// Exact reference vector backing store (in-memory, disk-backed `mmap`, or hybrid `mmap + delta`).
/// A clone shares the mapping.
#[derive(Clone)]
pub enum ExactStore {
    Memory(Vec<i16>),
    Mmap {
        mmap: Arc<Mmap>,
        /// The mapped file; `None` where files have no such identity.
        file_id: Option<FileId>,
    },
    MmapPlusDelta {
        base_mmap: Arc<Mmap>,
        base_docs: usize,
        delta_i16: Vec<i16>,
    },
}

impl ExactStore {
    /// Map the rows of `file`, which must not be empty: `mmap` refuses a length of 0 on macOS.
    pub(super) fn map(file: &File) -> Result<Self> {
        let file_id = FileId::of(&file.metadata()?);
        // SAFETY: store files are replaced by rename, never written or truncated in place.
        let mmap = unsafe { Mmap::map(file)? };
        Ok(Self::Mmap {
            mmap: Arc::new(mmap),
            file_id,
        })
    }

    /// Whether `path` names the file that holds exactly these rows. `false` when that cannot be
    /// told.
    pub(super) fn is_file(&self, path: &Path) -> bool {
        match self {
            Self::Mmap {
                file_id: Some(id), ..
            } => std::fs::metadata(path).is_ok_and(|m| FileId::of(&m) == Some(*id)),
            _ => false,
        }
    }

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

    /// Prototype: L1 hint for every cache line of row `doc_idx`.
    #[inline]
    pub(crate) fn prefetch_row_l1(&self, doc_idx: usize, padded_dim: usize) {
        let (base, len) = match self {
            ExactStore::Memory(buf) => (buf.as_ptr().cast::<u8>(), buf.len() * 2),
            ExactStore::Mmap { mmap, .. } => (mmap.as_ptr(), mmap.len()),
            ExactStore::MmapPlusDelta { .. } => return,
        };
        let at = doc_idx * padded_dim * 2;
        debug_assert!(at < len);
        let _ = len;
        let line = if cfg!(target_vendor = "apple") { 128 } else { 64 };
        for off in (0..padded_dim * 2).step_by(line) {
            crate::simd::prefetch_read_l1(base.wrapping_add(at + off));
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

pub(super) fn open_exact_file(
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
        ExactStore::map(&exact_file)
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
