//! Exact `i16` reference store.

use crate::disk::checksum::{ChecksumTable, FileChecksums, VerifyingReader};
use crate::error::{Result, UltrafineError};
use crate::simd::{SimdTier, dot_i16_i16_with_tier, dot_i16_le_bytes_with_tier};
use memmap2::Mmap;
use std::fs::{File, Metadata};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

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

/// Unit of the page-in hints. No supported system has smaller pages.
const GRANULE: usize = 4096;

#[inline(always)]
fn prefetch_l1(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: prefetch hints may name any address.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast());
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: prefetch hints may name any address.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) p,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// A mapped row file. On Linux it also records which granules were hinted.
///
/// `madvise(MADV_WILLNEED)` is a system call that takes the lock of the address space, also when the
/// page is cached, so each granule is hinted once. A hinted page is in the page cache when it is
/// read, unless the kernel evicted it since; that read is a major fault, after which
/// [`Self::forget_hints`] makes every granule hinted again. The record steers hints only, so its races cannot change a result.
pub struct MappedRows {
    mmap: Mmap,
    /// The file's recorded block CRC32s and the block size, compared when rows are copied to
    /// another file; searches do not compare them.
    blocks: OnceLock<(FileChecksums, usize)>,
    #[cfg(target_os = "linux")]
    hinted: Box<[AtomicU64]>,
}

impl std::ops::Deref for MappedRows {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.mmap
    }
}

impl MappedRows {
    fn new(mmap: Mmap) -> Self {
        Self {
            #[cfg(target_os = "linux")]
            hinted: (0..mmap.len().div_ceil(GRANULE * 64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            mmap,
            blocks: OnceLock::new(),
        }
    }

    fn set_blocks(&self, (file, block_bytes): (&FileChecksums, usize)) -> Result<()> {
        file.check_len(self.mmap.len() as u64)?;
        self.blocks.get_or_init(|| (file.clone(), block_bytes));
        Ok(())
    }

    /// Write the whole file to `w`, each block compared with its recorded CRC32 first.
    ///
    /// # Errors
    /// `CorruptIndex` naming the first block that differs; `Io`.
    pub(super) fn write_checked(&self, w: &mut impl Write) -> Result<()> {
        let Some((file, block_bytes)) = self.blocks.get() else {
            return Ok(w.write_all(&self.mmap)?);
        };
        for (i, block) in self.mmap.chunks(*block_bytes).enumerate() {
            file.check_block(&self.mmap, *block_bytes, i)?;
            w.write_all(block)?;
        }
        Ok(())
    }

    /// Ask for the pages of bytes `start..end`. Errors are ignored: the reads work without it.
    fn will_need(&self, start: usize, end: usize) {
        #[cfg(target_os = "linux")]
        if !self.mark_hinted(start, end) {
            return;
        }
        #[cfg(unix)]
        let _ = self
            .mmap
            .advise_range(memmap2::Advice::WillNeed, start, end - start);
        #[cfg(not(unix))]
        let _ = (start, end);
    }

    /// Record the granules of `start..end`; whether one of them was not recorded yet.
    #[cfg(target_os = "linux")]
    fn mark_hinted(&self, start: usize, end: usize) -> bool {
        let mut fresh = false;
        for granule in start / GRANULE..end.div_ceil(GRANULE) {
            let bit = 1u64 << (granule % 64);
            if let Some(word) = self.hinted.get(granule / 64)
                && word.load(Relaxed) & bit == 0
            {
                word.fetch_or(bit, Relaxed);
                fresh = true;
            }
        }
        fresh
    }

    #[cfg(target_os = "linux")]
    fn forget_hints(&self) {
        for word in &self.hinted {
            word.store(0, Relaxed);
        }
    }
}

/// This thread's cumulative major page fault count.
#[cfg(target_os = "linux")]
fn thread_major_faults() -> libc::c_long {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is writable for one `rusage`, for which all-zero bytes are a valid value.
    unsafe {
        libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr());
        usage.assume_init().ru_majflt
    }
}

/// Snapshot of this thread's major page fault count around Stage-2 exact reads. Only Linux records
/// page-in hints; non-Linux builds compile to a no-op.
pub(super) struct ExactReadProbe {
    #[cfg(target_os = "linux")]
    before: Option<libc::c_long>,
}

impl ExactReadProbe {
    /// Snapshot `ru_majflt` before Stage-2 exact reads only when `reads_mmap` is true (at least
    /// one exact read targets an `mmap`-backed segment).
    pub(super) fn start(reads_mmap: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            Self {
                before: reads_mmap.then(thread_major_faults),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = reads_mmap;
            Self {}
        }
    }

    /// Call after Stage-2 exact reads finish: if this thread took a major page fault during the
    /// read window, pages were evicted and every mapped store hints its rows again.
    pub(super) fn finish<'a>(self, stores: impl Iterator<Item = &'a ExactStore>) {
        #[cfg(target_os = "linux")]
        if let Some(before) = self.before
            && thread_major_faults() != before
        {
            stores
                .filter_map(ExactStore::mapped)
                .for_each(MappedRows::forget_hints);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = stores;
    }
}

/// Copy little-endian `i16` bytes (`bytes.len() == dst.len() * 2`) into `dst`.
#[inline]
fn copy_le_i16(bytes: &[u8], dst: &mut [i16]) {
    debug_assert_eq!(bytes.len(), dst.len() * 2);
    for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *slot = i16::from_le_bytes(*chunk);
    }
}

/// Exact reference vector backing store (in-memory, disk-backed `mmap`, or hybrid `mmap + delta`).
/// A clone shares the mapping.
#[derive(Clone)]
pub enum ExactStore {
    Memory(Vec<i16>),
    Mmap {
        mmap: Arc<MappedRows>,
        /// The mapped file; `None` where files have no such identity.
        file_id: Option<FileId>,
    },
    MmapPlusDelta {
        base_mmap: Arc<MappedRows>,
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
            mmap: Arc::new(MappedRows::new(mmap)),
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
                let out = &mut scratch[..padded_dim];
                copy_le_i16(bytes, out);
                out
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
                    let out = &mut scratch[..padded_dim];
                    copy_le_i16(bytes, out);
                    out
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    &delta_i16[start..start + padded_dim]
                }
            }
        }
    }

    /// Hint the kernel to page in the exact rows `docs` (mmap-backed rows only) before they
    /// are read, so a cold-cache second pass overlaps its page faults instead of taking them
    /// one at a time. One `madvise(MADV_WILLNEED)` per run of adjacent granules; results never
    /// depend on it.
    #[cfg(any(test, feature = "__internals"))]
    pub fn prefetch_rows(&self, docs: &[usize], padded_dim: usize) {
        self.prefetch_doc_iter(docs.iter().copied(), padded_dim);
    }

    pub(crate) fn prefetch_doc_iter(&self, docs: impl Iterator<Item = usize>, padded_dim: usize) {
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
        let row = padded_dim * 2;
        let mut cur: Option<(usize, usize)> = None;
        for d in docs.filter(|&d| d < base_docs) {
            let (s, e) = (d * row, d * row + row);
            match cur {
                Some((cs, ce)) if s / GRANULE <= ce.div_ceil(GRANULE) && s >= cs => {
                    cur = Some((cs, ce.max(e)));
                }
                Some((cs, ce)) => {
                    mmap.will_need(cs, ce);
                    cur = Some((s, e));
                }
                None => cur = Some((s, e)),
            }
        }
        if let Some((cs, ce)) = cur {
            mmap.will_need(cs, ce);
        }
    }

    #[cfg(any(test, feature = "__internals"))]
    #[inline]
    pub fn dot_i16(&self, doc_idx: usize, padded_dim: usize, q_padded: &[i16]) -> i64 {
        self.dot_i16_with_tier(SimdTier::detect(), doc_idx, padded_dim, q_padded)
    }

    #[inline]
    pub(crate) fn dot_i16_with_tier(
        &self,
        tier: SimdTier,
        doc_idx: usize,
        padded_dim: usize,
        q_padded: &[i16],
    ) -> i64 {
        match self {
            ExactStore::Memory(buf) => {
                let start = doc_idx * padded_dim;
                dot_i16_i16_with_tier(tier, q_padded, &buf[start..start + padded_dim])
            }
            ExactStore::Mmap { mmap, .. } => {
                let byte_start = doc_idx * padded_dim * 2;
                dot_i16_le_bytes_with_tier(
                    tier,
                    q_padded,
                    &mmap[byte_start..byte_start + padded_dim * 2],
                )
            }
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    let byte_start = doc_idx * padded_dim * 2;
                    dot_i16_le_bytes_with_tier(
                        tier,
                        q_padded,
                        &base_mmap[byte_start..byte_start + padded_dim * 2],
                    )
                } else {
                    let start = (doc_idx - *base_docs) * padded_dim;
                    dot_i16_i16_with_tier(tier, q_padded, &delta_i16[start..start + padded_dim])
                }
            }
        }
    }

    /// Issue L1 CPU prefetches across the exact row `doc_idx` (`padded_dim * 2` bytes) to overlap
    /// random page/DRAM latency with scoring the current boundary row.
    #[inline]
    pub(crate) fn prefetch_doc_cpu(&self, doc_idx: usize, padded_dim: usize) {
        let bytes = padded_dim * 2;
        let ptr: *const u8 = match self {
            ExactStore::Memory(buf) => buf.as_ptr().wrapping_add(doc_idx * padded_dim).cast(),
            ExactStore::Mmap { mmap, .. } => mmap.as_ptr().wrapping_add(doc_idx * bytes),
            ExactStore::MmapPlusDelta {
                base_mmap,
                base_docs,
                delta_i16,
                ..
            } => {
                if doc_idx < *base_docs {
                    base_mmap.as_ptr().wrapping_add(doc_idx * bytes)
                } else {
                    delta_i16
                        .as_ptr()
                        .wrapping_add((doc_idx - *base_docs) * padded_dim)
                        .cast()
                }
            }
        };
        for off in (0..bytes).step_by(64) {
            prefetch_l1(ptr.wrapping_add(off));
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
        self.mapped().is_some()
    }

    /// Record the CRC32s of the mapped `exact_i16.bin`, which this process wrote before `table`,
    /// for the copies made from it later. Nothing to do for rows in memory.
    ///
    /// # Errors
    /// `CorruptIndex` when `table` does not describe the mapped file.
    pub(super) fn record_blocks(&self, table: &ChecksumTable) -> Result<()> {
        match self.mapped() {
            Some(m) => m.set_blocks(table.file("exact_i16.bin")?),
            None => Ok(()),
        }
    }

    /// Compare every block of a mapped file that has recorded CRC32s.
    pub(super) fn check_blocks(&self) -> Result<()> {
        self.mapped()
            .map_or(Ok(()), |m| m.write_checked(&mut std::io::sink()))
    }

    fn mapped(&self) -> Option<&MappedRows> {
        match self {
            ExactStore::Memory(_) => None,
            ExactStore::Mmap { mmap, .. } => Some(mmap),
            ExactStore::MmapPlusDelta { base_mmap, .. } => Some(base_mmap),
        }
    }
}

/// Reads exact rows that are copied to a new file or index, which gets checksums of its own: each
/// block of a mapped file is compared with its recorded CRC32 before the first row in it is
/// returned, so that a copy cannot make damaged bytes valid.
pub(crate) struct RowCopier<'a> {
    store: &'a ExactStore,
    padded_dim: usize,
    /// One bit per block compared; empty without recorded CRC32s.
    compared: Vec<u64>,
}

impl<'a> RowCopier<'a> {
    pub(super) fn new(store: &'a ExactStore, padded_dim: usize) -> Self {
        let blocks = store.mapped().and_then(|m| m.blocks.get());
        let words = blocks.map_or(0, |(f, _)| f.block_crcs.len().div_ceil(64));
        Self {
            store,
            padded_dim,
            compared: vec![0; words],
        }
    }

    /// The padded exact row `doc`.
    ///
    /// # Errors
    /// `CorruptIndex` naming the block of the row that fails its CRC32.
    pub(crate) fn row<'s>(&'s mut self, doc: usize, scratch: &'s mut [i16]) -> Result<&'s [i16]> {
        if let Some(m) = self.store.mapped()
            && let Some((file, block_bytes)) = m.blocks.get()
        {
            let row = self.padded_dim * 2;
            // Rows past the mapping were appended in memory.
            if doc * row < m.len() {
                for block in doc * row / block_bytes..((doc + 1) * row).div_ceil(*block_bytes) {
                    let bit = 1u64 << (block % 64);
                    if self.compared[block / 64] & bit == 0 {
                        file.check_block(m, *block_bytes, block)?;
                        self.compared[block / 64] |= bit;
                    }
                }
            }
        }
        Ok(self.store.doc_slice(doc, self.padded_dim, scratch))
    }
}

/// With `blocks`, the file must have the recorded length; its CRC32s are compared here when it is
/// read into memory, and when rows are copied when it is mapped.
pub(super) fn open_exact_file(
    exact_path: PathBuf,
    n_docs: usize,
    expected_exact_bytes: usize,
    use_mmap: bool,
    blocks: Option<(&FileChecksums, usize)>,
) -> Result<ExactStore> {
    let exact_file = File::open(&exact_path)?;
    let actual_exact_bytes = exact_file.metadata()?.len();
    if actual_exact_bytes != expected_exact_bytes as u64 {
        return Err(UltrafineError::CorruptIndex(format!(
            "exact_i16.bin size mismatch: got {actual_exact_bytes}, expected {expected_exact_bytes}"
        )));
    }

    if let Some((file, _)) = blocks {
        file.check_len(actual_exact_bytes)?;
    }

    if n_docs == 0 {
        Ok(ExactStore::Memory(Vec::new()))
    } else if use_mmap {
        let store = ExactStore::map(&exact_file)?;
        if let (Some(m), Some(b)) = (store.mapped(), blocks) {
            m.set_blocks(b)?;
        }
        Ok(store)
    } else {
        let mut raw_exact = vec![0u8; expected_exact_bytes];
        let er = BufReader::with_capacity(4 * 1024 * 1024, exact_file);
        let mut er = VerifyingReader::new(er, blocks.map(|b| b.0), blocks.map_or(1, |b| b.1));
        er.read_exact(&mut raw_exact)?;
        er.finish()?;
        let vec: Vec<i16> = raw_exact
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        Ok(ExactStore::Memory(vec))
    }
}

#[cfg(test)]
mod doc_slice_tests {
    use super::*;

    #[test]
    fn doc_slice_copies_little_endian_i16_from_mmap_and_delta() {
        let padded_dim = 8usize;
        let row0: [i16; 8] = [i16::MIN, -1, 0, 1, 0x1234, -0x5678, i16::MAX, 42];
        let row1: [i16; 8] = [7, -7, 256, -256, 1024, -1024, 32766, -32767];
        let delta_row: [i16; 8] = [11, 22, -33, 44, -55, 66, -77, 88];

        let mut file = tempfile::tempfile().unwrap();
        for &x in row0.iter().chain(&row1) {
            file.write_all(&x.to_le_bytes()).unwrap();
        }
        file.flush().unwrap();

        let store = ExactStore::map(&file).unwrap();
        let mut scratch = vec![0i16; padded_dim + 4];
        assert_eq!(store.doc_slice(0, padded_dim, &mut scratch), &row0);
        assert_eq!(store.doc_slice(1, padded_dim, &mut scratch), &row1);

        let ExactStore::Mmap { mmap, .. } = store else {
            unreachable!()
        };
        let mixed = ExactStore::MmapPlusDelta {
            base_mmap: mmap,
            base_docs: 2,
            delta_i16: delta_row.to_vec(),
        };
        assert_eq!(mixed.doc_slice(0, padded_dim, &mut scratch), &row0);
        assert_eq!(mixed.doc_slice(1, padded_dim, &mut scratch), &row1);
        assert_eq!(mixed.doc_slice(2, padded_dim, &mut scratch), &delta_row);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn a_granule_is_hinted_once_until_the_hints_are_forgotten() {
        let file = tempfile::tempfile().unwrap();
        file.set_len(70 * GRANULE as u64 + 10).unwrap();
        let store = ExactStore::map(&file).unwrap();
        let rows = store.mapped().unwrap();
        assert!(rows.mark_hinted(10, GRANULE + 1));
        assert!(!rows.mark_hinted(0, 2 * GRANULE));
        assert!(rows.mark_hinted(GRANULE, 3 * GRANULE));
        assert!(rows.mark_hinted(70 * GRANULE, 70 * GRANULE + 10));
        assert!(!rows.mark_hinted(70 * GRANULE, 70 * GRANULE + 10));
        // Past the end of the file: nothing to record.
        assert!(!rows.mark_hinted(1 << 40, (1 << 40) + 1));
        rows.forget_hints();
        assert!(rows.mark_hinted(0, 1));
    }

    #[test]
    fn a_read_of_an_evicted_page_makes_every_store_hint_again() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        // Not the system temporary directory: on tmpfs no page is ever read from a disk.
        let mut file = tempfile::tempfile_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        file.write_all(&[1; 64 * GRANULE]).unwrap();
        file.sync_all().unwrap();
        let stores = [
            ExactStore::Memory(vec![0; 32]),
            ExactStore::map(&file).unwrap(),
            ExactStore::map(&file).unwrap(),
        ];
        let hinted = || {
            stores[1..]
                .iter()
                .map(|s| s.mapped().unwrap().mark_hinted(0, 1))
        };
        assert!(hinted().all(|fresh| fresh));
        // Read a byte that is not in memory, and check that it took a major fault: the kernel does
        // not evict a page that a mapping still refers to, so that reference goes first.
        let read_evicted = || {
            let rows = stores[1].mapped().unwrap();
            // SAFETY: the range is the whole read-only mapping of `file`, whose pages are read from
            // the file again.
            let err =
                unsafe { libc::madvise(rows.as_ptr() as *mut _, rows.len(), libc::MADV_DONTNEED) };
            assert_eq!(err, 0);
            // SAFETY: `file` is open; the call only drops clean pages from the page cache.
            let err =
                unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            assert_eq!(err, 0);
            let before = thread_major_faults();
            assert_eq!(std::hint::black_box(rows)[0], 1);
            assert_ne!(thread_major_faults(), before);
        };
        // A fault before the probe starts keeps the hints.
        read_evicted();
        ExactReadProbe::start(true).finish(stores.iter());
        assert!(hinted().all(|fresh| !fresh));
        // So does a fault under a probe that no mapped store was read for.
        let probe = ExactReadProbe::start(false);
        read_evicted();
        probe.finish(stores.iter());
        assert!(hinted().all(|fresh| !fresh));
        // A fault while the probe runs makes every mapped store hint again.
        let probe = ExactReadProbe::start(true);
        read_evicted();
        probe.finish(stores.iter());
        assert!(hinted().all(|fresh| fresh));
    }
}
