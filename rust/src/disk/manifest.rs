//! `manifest.json`: the atomic pointer to the active generation, plus directory naming and cleanup.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Deserializer, Serialize};

use crate::disk::checksum::CHECKSUMS_FILE;
use crate::disk::durable::{rename, sync_dir};
use crate::disk::segment;
use crate::disk::wal::WAL_HEADER_LEN;
use crate::error::{Result, UltrafineError};
use crate::types::Metric;

/// Version of the whole store directory: manifest, segments, WAL and checksums. Every checkpoint
/// writes this one.
pub const FORMAT_VERSION: u32 = 3;

/// The oldest version read. Version 2 differs from 3 only in its `index.ufv` files.
pub const OLDEST_FORMAT_VERSION: u32 = 2;

static MANIFEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Requires the key to be present: a derived `Option` field alone reads a missing key as `None`.
fn present<'de, D, T>(d: D) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(d)
}

/// Atomic pointer to the active immutable checkpoint generation and its WAL tail. Every field
/// is written and required.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// [`OLDEST_FORMAT_VERSION`] to [`FORMAT_VERSION`]. A store keeps its older version until the
    /// next checkpoint or compaction.
    pub format_version: u32,
    /// Collection name.
    pub name: String,
    /// Id of the last checkpoint: the last of `chunks`, or `main_gen` without any.
    pub gen_id: u64,
    /// The generation directory (`gen_NNNNNN/`) holding Main.
    pub main_gen: u64,
    /// Delta chunks (`delta_NNNNNN/`) on top of Main, ascending.
    pub chunks: Vec<u64>,
    /// WAL file name, relative to the store directory.
    pub wal_file: String,
    /// Sequence number of the last WAL frame the checkpoint covers; replay starts after it.
    pub last_seq: u64,
    /// Vector dimension; `None` for a store that never held a vector.
    #[serde(deserialize_with = "present")]
    pub dim: Option<usize>,
    /// Similarity metric.
    pub metric: Metric,
    /// Free-form user metadata (see `VerifiedStore::set_metadata`).
    pub metadata: BTreeMap<String, String>,
    /// Payload field compaction orders slots by (`VerifiedStore::cluster_by`).
    #[serde(deserialize_with = "present")]
    pub cluster_key: Option<String>,
    /// The collection's sparse weight scale, if one was set.
    #[serde(deserialize_with = "present")]
    pub sparse_scale: Option<u32>,
    /// No `doc_id` has two live records at this checkpoint.
    pub unique_doc_ids: bool,
}

/// Directory name of the delta chunk written by checkpoint `id`.
#[must_use]
pub fn delta_dir_name(id: u64) -> String {
    format!("delta_{id:06}")
}

#[must_use]
pub fn gen_dir_name(gen_id: u64) -> String {
    format!("gen_{gen_id:06}")
}

/// The id of the checkpoint after `gen_id`.
///
/// # Errors
/// `CorruptIndex` when there is none: only a damaged manifest holds an id that high.
pub fn next_gen_id(gen_id: u64) -> Result<u64> {
    gen_id.checked_add(1).ok_or_else(|| {
        UltrafineError::CorruptIndex(format!("no generation id is left after {gen_id}"))
    })
}

#[must_use]
pub fn wal_file_name(gen_id: u64) -> String {
    format!("wal_{gen_id:06}.bin")
}

/// Create `dir` and its missing parents, and sync the entry of each directory created. A parent
/// that this process may not open, or whose file system cannot sync a directory, is skipped.
pub fn create_dir_synced(dir: &Path) -> Result<()> {
    let created: Vec<&Path> = dir
        .ancestors()
        .take_while(|d| !d.as_os_str().is_empty() && !d.exists())
        .collect();
    fs::create_dir_all(dir)?;
    for d in created.into_iter().rev() {
        let parent = match d.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        match sync_dir(parent) {
            Err(e) if dir_sync_refused(&e) => {}
            synced => synced?,
        }
    }
    Ok(())
}

fn dir_sync_refused(e: &io::Error) -> bool {
    use io::ErrorKind::{InvalidInput, PermissionDenied, Unsupported};
    matches!(e.kind(), PermissionDenied | Unsupported | InvalidInput)
}

/// What `manifest.json` is renamed to when the deletion of its store begins.
const DELETED_MANIFEST: &str = ".manifest.json.deleted";

/// Whether [`remove_store_files`] began in `dir` and did not finish.
pub fn deletion_begun(dir: &Path) -> io::Result<bool> {
    dir.join(DELETED_MANIFEST).try_exists()
}

/// Remove everything in the store directory `dir` but its `.lock`, which the caller holds.
///
/// `manifest.json` goes first, by a synced rename: after a crash at any later step `dir` holds no
/// store, and [`deletion_begun`] tells what is left from a store that lost its manifest.
pub fn remove_store_files(dir: &Path) -> Result<()> {
    let marker = dir.join(DELETED_MANIFEST);
    if dir.join("manifest.json").try_exists()? {
        rename(&dir.join("manifest.json"), &marker)?;
        sync_dir(dir)?;
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".lock" || name == DELETED_MANIFEST {
            continue;
        }
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    sync_dir(dir)?;
    Ok(remove_path(&marker)?)
}

/// Refuse `dir`, which has no `manifest.json`, when it holds the files of a store that lost it:
/// the first checkpoint of a new store would remove them.
///
/// A crash during that first checkpoint also leaves files without a manifest: `gen_000001` before
/// its `checksums.bin` was written, or without rows. Those hold no record and are not refused.
///
/// # Errors
/// `CorruptIndex` naming the first such file; `Io` when `dir` cannot be read.
pub fn check_no_store_files(dir: &Path) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let (name, path) = (entry.file_name(), entry.path());
        let name = name.to_string_lossy();
        let holds_store = if name == gen_dir_name(1) {
            let written = path.join(CHECKSUMS_FILE).exists() || dir.join(wal_file_name(1)).exists();
            written && !segment::read(&path).is_ok_and(|s| s.ids.is_empty())
        } else if name.starts_with("gen_") || name.starts_with("delta_") {
            path.is_dir()
        } else {
            name.starts_with("wal_")
                && name.ends_with(".bin")
                && entry.metadata()?.len() > WAL_HEADER_LEN as u64
        };
        if holds_store {
            return Err(UltrafineError::CorruptIndex(format!(
                "'{}' has no manifest.json but holds {name} of a store: restore manifest.json, or \
                 move the files away to create a new store there",
                dir.display()
            )));
        }
    }
    Ok(())
}

/// Read and validate `manifest.json` from `dir`.
///
/// # Errors
/// `UnsupportedFormat` for a `format_version` outside [`OLDEST_FORMAT_VERSION`] to
/// [`FORMAT_VERSION`]; `CorruptIndex` for
/// invalid JSON, a missing field or fields that disagree; `Io` when it cannot be read.
pub fn read_manifest(dir: &Path) -> Result<Manifest> {
    #[derive(Deserialize)]
    struct Version {
        format_version: u32,
    }
    let corrupt =
        |e: serde_json::Error| UltrafineError::CorruptIndex(format!("corrupt manifest.json: {e}"));
    let bytes = fs::read(dir.join("manifest.json"))?;
    let Version { format_version } = serde_json::from_slice(&bytes).map_err(corrupt)?;
    if !(OLDEST_FORMAT_VERSION..=FORMAT_VERSION).contains(&format_version) {
        return Err(UltrafineError::UnsupportedFormat {
            found: format_version,
            supported: FORMAT_VERSION,
        });
    }
    let manifest: Manifest = serde_json::from_slice(&bytes).map_err(corrupt)?;
    let main = manifest.main_gen;
    let chunks_ok = match manifest.chunks.last() {
        None => main == manifest.gen_id,
        Some(&last) => {
            last == manifest.gen_id
                && manifest.chunks[0] > main
                && manifest.chunks.windows(2).all(|w| w[0] < w[1])
        }
    };
    if main == 0 || !chunks_ok {
        return Err(UltrafineError::CorruptIndex(format!(
            "manifest main_gen {main} and chunks {:?} do not end at gen_id {}",
            manifest.chunks, manifest.gen_id
        )));
    }
    if manifest.wal_file != wal_file_name(manifest.gen_id) {
        return Err(UltrafineError::CorruptIndex(format!(
            "manifest wal_file '{}' does not match gen_id {}",
            manifest.wal_file, manifest.gen_id
        )));
    }
    if let Some(dim) = manifest.dim
        && crate::engine::padded_dim_for(dim).is_err()
    {
        return Err(UltrafineError::CorruptIndex(format!(
            "manifest dim {dim} is outside 1..={}",
            crate::engine::MAX_DIM
        )));
    }
    Ok(manifest)
}

/// Replace `manifest.json` atomically, naming no new files (else use [`Staging`]).
pub fn write_manifest_atomic(dir: &Path, manifest: &Manifest) -> Result<()> {
    let mut staging = Staging::new(dir);
    staging.write_manifest(manifest)?;
    staging.commit()
}

/// New files of a store directory that no manifest names yet, and the manifest that will.
/// Nothing of the live store changes before [`Self::commit`]; dropped before that, it removes
/// the files. Keep it alive longer than mappings of them.
pub struct Staging {
    dir: PathBuf,
    paths: Vec<PathBuf>,
    manifest_tmp: Option<PathBuf>,
}

impl Staging {
    #[must_use]
    pub fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            paths: Vec::new(),
            manifest_tmp: None,
        }
    }

    /// Take `name` for a new file or directory, removing what an earlier failure left there.
    /// Pre: the live manifest does not name it.
    pub fn claim(&mut self, name: &str) -> Result<PathBuf> {
        let path = self.dir.join(name);
        remove_path(&path)?;
        self.paths.push(path.clone());
        Ok(path)
    }

    /// Write and sync the manifest that names the claimed files, then sync the store directory,
    /// so that a crash cannot persist the rename of [`Self::commit`] without their entries. The
    /// files themselves must be synced.
    pub fn ready(&mut self, manifest: &Manifest) -> Result<()> {
        self.write_manifest(manifest)?;
        Ok(sync_dir(&self.dir)?)
    }

    /// Write and sync a manifest that names no new files.
    pub fn write_manifest(&mut self, manifest: &Manifest) -> Result<()> {
        let pid = std::process::id();
        let seq = MANIFEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = self.dir.join(format!(".manifest.json.tmp.{pid}.{seq}"));
        self.manifest_tmp = Some(tmp.clone());
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        let mut w = BufWriter::new(file);
        // A serde_json error here can only come from the writer (I/O); keep it an I/O error.
        serde_json::to_writer(&mut w, manifest).map_err(io::Error::from)?;
        w.flush()?;
        crate::disk::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
        Ok(())
    }

    /// Make the written manifest live: rename it into place and sync the directory. After an
    /// error either manifest may be the one a crash leaves, so the files are kept, and a store
    /// open on `dir` must not go on.
    pub fn commit(mut self) -> Result<()> {
        let tmp = self.manifest_tmp.take().expect("a manifest was written");
        self.paths.clear();
        rename(&tmp, &self.dir.join("manifest.json"))?;
        Ok(sync_dir(&self.dir)?)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        for path in self.paths.iter().chain(&self.manifest_tmp) {
            let _ = remove_path(path);
        }
    }
}

fn remove_path(path: &Path) -> io::Result<()> {
    let removed = if path.is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    match removed {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

/// Remove what `manifest` does not name: other generations, chunks and WALs, and temp
/// manifests. Called after every manifest swap and at open; a disk fold's work directory
/// (`.fold_*`) is removed only at open (`at_open`), when no fold can be running.
pub fn cleanup_orphaned_files(dir: &Path, manifest: &Manifest) -> Result<()> {
    cleanup_unnamed(dir, manifest, false)
}

/// [`cleanup_orphaned_files`] at open: also removes disk fold work directories.
pub fn cleanup_at_open(dir: &Path, manifest: &Manifest) -> Result<()> {
    cleanup_unnamed(dir, manifest, true)
}

fn cleanup_unnamed(dir: &Path, manifest: &Manifest, at_open: bool) -> Result<()> {
    let main = gen_dir_name(manifest.main_gen);
    let active_wal = wal_file_name(manifest.gen_id);
    let chunks: Vec<String> = manifest.chunks.iter().map(|&c| delta_dir_name(c)).collect();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let path = entry.path();
        if name_str == "manifest.json.tmp" || name_str.starts_with(".manifest.json.tmp.") {
            let _ = fs::remove_file(&path);
        } else if (at_open && name_str.starts_with(".fold_")
            || name_str.starts_with("gen_") && name_str != main
            || name_str.starts_with("delta_") && !chunks.iter().any(|c| c == name_str))
            && path.is_dir()
        {
            let _ = fs::remove_dir_all(&path);
        } else if name_str.starts_with("wal_")
            && name_str.ends_with(".bin")
            && name_str != active_wal
            && path.is_file()
        {
            let _ = fs::remove_file(&path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use io::ErrorKind;

    /// A file system that cannot sync a directory, or a directory this process may not open, is
    /// skipped. Any other error is a failed sync.
    #[test]
    fn a_refused_directory_sync_is_not_a_failed_one() {
        let refused = |kind: ErrorKind| dir_sync_refused(&kind.into());
        for kind in [
            ErrorKind::InvalidInput,
            ErrorKind::Unsupported,
            ErrorKind::PermissionDenied,
        ] {
            assert!(refused(kind), "{kind}");
        }
        for kind in [
            ErrorKind::StorageFull,
            ErrorKind::NotFound,
            ErrorKind::Other,
        ] {
            assert!(!refused(kind), "{kind}");
        }
    }
}
