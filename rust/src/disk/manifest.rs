//! `manifest.json`: the atomic pointer to the active generation, plus directory naming and cleanup.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{Result, UltrafineError};
use crate::types::Metric;

pub const MANIFEST_FORMAT_VERSION: u32 = 1;

static MANIFEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomic pointer to the active immutable checkpoint generation and its WAL tail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Manifest format version (`1`).
    pub format_version: u32,
    /// Main generation directory number.
    pub gen_id: u64,
    /// WAL file name, relative to the store directory.
    pub wal_file: String,
    /// Vector dimension; `None` for a store that never held a vector.
    pub dim: Option<usize>,
    /// Similarity metric.
    pub metric: Metric,
    /// Sequence number of the last WAL frame the checkpoint covers; replay starts after it.
    pub last_seq: u64,
    /// Free-form user metadata (see `VerifiedStore::set_metadata`). Absent in older manifests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
    /// Payload field compaction orders slots by (`VerifiedStore::cluster_by`). Absent in older
    /// manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_key: Option<String>,
    /// The collection's sparse weight scale, if one was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_scale: Option<u32>,
    /// Cached uniqueness of live dedup keys (`doc_id.unwrap_or(id)`) at this checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unique_doc_ids: Option<bool>,
    /// Generation holding Main (`gen_NNNNNN/`) when it is older than `gen_id`; absent means
    /// `gen_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_gen: Option<u64>,
    /// Delta chunks (`delta_NNNNNN/`) on top of Main, ascending; the last is `gen_id`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chunks: Vec<u64>,
}

impl Manifest {
    /// The generation directory holding Main.
    #[must_use]
    pub fn main_gen(&self) -> u64 {
        self.main_gen.unwrap_or(self.gen_id)
    }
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

#[must_use]
pub fn wal_file_name(gen_id: u64) -> String {
    format!("wal_{gen_id:06}.bin")
}

/// Sync a directory entry on Unix so renames and new files are durable.
pub fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        crate::disk::durable::sync_all(&File::open(dir)?)?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Read and validate `manifest.json` from `dir`.
pub fn read_manifest(dir: &Path) -> Result<Manifest> {
    let file = File::open(dir.join("manifest.json"))?;
    let manifest: Manifest = serde_json::from_reader(file)
        .map_err(|e| UltrafineError::CorruptIndex(format!("corrupt manifest.json: {e}")))?;
    if manifest.format_version != MANIFEST_FORMAT_VERSION || manifest.gen_id == 0 {
        return Err(UltrafineError::CorruptIndex(format!(
            "unsupported manifest format_version={} gen_id={}",
            manifest.format_version, manifest.gen_id
        )));
    }
    let main = manifest.main_gen();
    let chunks_ok = match manifest.chunks.last() {
        None => main == manifest.gen_id,
        Some(&last) => {
            last == manifest.gen_id
                && main > 0
                && manifest.chunks[0] > main
                && manifest.chunks.windows(2).all(|w| w[0] < w[1])
        }
    };
    if !chunks_ok {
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
    Ok(manifest)
}

/// Atomically write `manifest.json` via sibling temp file + `sync_all()` + `rename` + `sync_dir()`.
pub fn write_manifest_atomic(dir: &Path, manifest: &Manifest) -> Result<()> {
    let pid = std::process::id();
    let seq = MANIFEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".manifest.json.tmp.{pid}.{seq}"));
    let dst_path = dir.join("manifest.json");
    {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        let mut w = BufWriter::new(file);
        // A serde_json error here can only come from the writer (I/O); keep it an I/O error.
        serde_json::to_writer(&mut w, manifest).map_err(std::io::Error::from)?;
        w.flush()?;
        crate::disk::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp_path, &dst_path)?;
    sync_dir(dir)?;
    Ok(())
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
    let main = gen_dir_name(manifest.main_gen());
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
