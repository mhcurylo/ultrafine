//! Reading and writing one segment directory: `segment.bin`, `sparse.bin`, `index.ufv` and
//! `checksums.bin` (payloads are written and opened by the caller).

use crate::disk::checksum::{self, ChecksumTable, FileChecksums, read_checksums};
use crate::disk::durable::sync_dir;
use crate::disk::segment::{self, Segment};
use crate::engine::{UfvCheck, VerifiedIndex};
use crate::error::{Result, UltrafineError};
use crate::sparse::{SPARSE_FILE, SparseIndex};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn fresh_layout_epoch() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.finish()
}

/// Finish segment directory `dir`, made for this segment and holding its vectors and payloads
/// (whose streaming block CRCs are in `files`): write `sparse.bin` with `write_sparse` if `s` has
/// terms, `segment.bin`, and `checksums.bin` from the collected CRCs, then sync the directory.
pub(super) fn write_segment(
    dir: &Path,
    s: &Segment,
    mut files: Vec<FileChecksums>,
    write_sparse: impl FnOnce(&Path) -> Result<FileChecksums>,
) -> Result<ChecksumTable> {
    if s.sparse_nnz > 0 {
        files.push(write_sparse(&dir.join(SPARSE_FILE))?);
    }
    files.push(segment::write_hashed(dir, s)?);
    let table = checksum::write_checksums_table(dir, files)?;
    sync_dir(dir)?;
    Ok(table)
}

/// The index that this process just wrote to segment directory `dir`, mapped, with `table`'s
/// recorded block checksums attached.
pub(super) fn map_written(dir: &Path, table: &ChecksumTable) -> Result<VerifiedIndex> {
    let index = VerifiedIndex::load_checked(dir, true, UfvCheck::Unchecked)?;
    index.record_exact_blocks(table)?;
    Ok(index)
}

/// `CorruptIndex` errors of reading segment directory `dir`, prefixed with its name.
pub(super) fn in_segment(dir: &Path, e: UltrafineError) -> UltrafineError {
    match e {
        UltrafineError::CorruptIndex(why) => {
            let name = dir.file_name().unwrap_or_default().to_string_lossy();
            UltrafineError::CorruptIndex(format!("{name}: {why}"))
        }
        e => e,
    }
}

/// Segment directory `dir`: its state, its index (`None` only for a segment without rows) and its sparse rows,
/// checked against each other.
pub(super) fn read_segment(
    dir: &Path,
    use_mmap: bool,
) -> Result<(Segment, Option<VerifiedIndex>, SparseIndex)> {
    let corrupt = |why: String| Err(UltrafineError::CorruptIndex(why));
    let s = segment::read(dir)?;
    let rows = s.ids.len();
    let table = read_checksums(dir)?;
    let index = if dir.join("index.ufv").exists() {
        let index = VerifiedIndex::load_checked(dir, use_mmap, UfvCheck::Blocks(&table))?;
        if index.len() != rows || Some(index.dim()) != s.dim {
            return corrupt(format!(
                "index has {} rows of dim {}, segment.bin {rows} of dim {:?}",
                index.len(),
                index.dim(),
                s.dim
            ));
        }
        // The Dot / L2 / hybrid maps size their `i128` keys from these columns.
        if !index.map_bounds().maps_fit() {
            return corrupt("index.ufv error bounds are too large for its dimension".to_string());
        }
        Some(index)
    } else if rows > 0 {
        return corrupt(format!("segment.bin has {rows} rows but no index.ufv"));
    } else {
        None
    };
    let sparse = if s.sparse_nnz > 0 {
        let sp = SparseIndex::decode(&table.read_file(dir, SPARSE_FILE)?, rows)?;
        if sp.nnz() as u64 != s.sparse_nnz {
            return corrupt(format!(
                "segment.bin sparse_nnz {} != sparse.bin nnz {}",
                s.sparse_nnz,
                sp.nnz()
            ));
        }
        sp
    } else {
        SparseIndex::with_empty_rows(rows)
    };
    Ok((s, index, sparse))
}
