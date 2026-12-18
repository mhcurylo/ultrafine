//! Exact `i16` reference store.

use crate::error::{Result, UltrafineError};
use crate::simd::{dot_i16_i16, dot_i16_le_bytes};
use memmap2::Mmap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::PathBuf;
use std::sync::Arc;

/// Exact reference vector backing store (in-memory, disk-backed `mmap`, or hybrid `mmap + delta`).
/// A clone shares the mapping.
#[derive(Clone)]
pub enum ExactStore {
    Memory(Vec<i16>),
    Mmap {
        mmap: Arc<Mmap>,
        path: PathBuf,
    },
    MmapPlusDelta {
        base_mmap: Arc<Mmap>,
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
        // SAFETY: file is read-only and owned by this index for its lifetime.
        let mmap = unsafe { Mmap::map(&exact_file)? };
        Ok(ExactStore::Mmap {
            mmap: Arc::new(mmap),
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
