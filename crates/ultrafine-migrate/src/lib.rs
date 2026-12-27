//! Converts a store written by `ultrafine-vec` 0.2.x or 0.3.x (format 1) into a new store of
//! the current format (`format_version` 3).
//!
//! The 0.3.2 release reads the source and the current release writes the destination, each
//! through its public API. `INT16` codes, norms and sparse weights are copied as integers, so
//! exact scores do not change.
//!
//! It also converts a directory written by `VerifiedIndex::save` of any release up to 0.4.x, whose
//! two files it reads itself. See [`migrate`].

#![warn(missing_docs, clippy::missing_errors_doc)]

mod index;

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value, json};
use ultrafine_vec::{
    Durability, ExactRecord, ExactVector, FieldIndexType, ManualClock, Metric, RecordId,
    SparseVector, VerifiedStore,
};
use ultrafine_vec_v1 as v1;

use index::SavedIndex;

/// Payload key under which the LangChain and mem0 adapters keep a caller's id that is not the
/// text of its [`RecordId`].
pub const ID_KEY: &str = "__ultrafine_id__";

/// Key under which a payload that was neither a JSON object nor null is stored.
pub const VALUE_KEY: &str = "value";

const PAGE: usize = 4096;
const EXAMPLES: usize = 5;

/// Settings of [`migrate`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Options {
    /// Path of the key map. `None`: the destination path with `.ids.jsonl` appended.
    pub key_map: Option<PathBuf>,
}

/// What [`migrate`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Report {
    /// Records in the destination, expired ones included.
    pub records: usize,
    /// Records whose id became [`RecordId::from_name`] of the old id.
    pub renamed: usize,
    /// Payloads stored under [`VALUE_KEY`].
    pub wrapped: usize,
    /// Null payloads, stored as an empty object.
    pub nulls: usize,
    /// The key map, if any record was renamed.
    pub key_map: Option<PathBuf>,
}

/// Why [`migrate`] failed. The destination is as it was, unless syncing its parent directory failed
/// after the final rename; the store there is complete then.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The arguments or the source do not allow a migration.
    #[error("{0}")]
    Refused(String),
    /// The written store differs from the source.
    #[error("check failed: {0}")]
    Check(String),
    /// Reading the source failed.
    #[error("source: {0}")]
    Source(#[from] v1::UltrafineError),
    /// Writing or reading back the destination failed.
    #[error("destination: {0}")]
    Destination(#[from] ultrafine_vec::UltrafineError),
    /// A file operation outside both stores failed.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The failure.
        source: io::Error,
    },
}

type Result<T> = std::result::Result<T, Error>;

fn at(path: &Path) -> impl FnOnce(io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn refused<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Refused(message.into()))
}

/// The id of a record whose id was the string `name`: the number or UUID whose text is exactly
/// `name`, else [`RecordId::from_name`]. The LangChain, LlamaIndex and mem0 adapters use the
/// same rule.
#[must_use]
pub fn record_id(name: &str) -> RecordId {
    exact_id(name).unwrap_or_else(|| RecordId::from_name(name))
}

/// `parse` also reads uppercase UUIDs, and UUIDs below `2^64`, which print as numbers.
fn exact_id(name: &str) -> Option<RecordId> {
    name.parse::<RecordId>()
        .ok()
        .filter(|id| id.to_string() == name)
}

/// Copies the format 1 store or the saved `VerifiedIndex` in `src` to a new store in `dst` and
/// compares the two.
///
/// `src` is opened read-only and never modified. Every live record is copied, also those past
/// their expiry (except `expires_at_ms == 0`, which is refused rather than silently dropped),
/// with name, dimension, metric, sparse scale, metadata, payload indexes, active cluster key and
/// record order. Sequence numbers restart, and deleted records are left behind.
///
/// Ids follow [`record_id`]. A renamed record without a `doc_id` keeps its old id in the payload
/// under [`ID_KEY`]. The key map holds one line `{"id": ..., "name": ...}` for every renamed
/// record; it is not written if there is none.
///
/// Payloads are JSON objects since 0.4.0: null becomes `{}`, and any other payload `p` that is not
/// an object becomes `{"value": p}` ([`VALUE_KEY`]).
///
/// The store and the key map are written to hidden siblings of their final paths. The store is
/// reopened and compared with `src` record by record; then the key map is renamed, and the store
/// last: if `dst` exists, both are complete.
///
/// A saved index becomes a cosine store. Record ids are the row numbers, payloads are `{}`, and the
/// codes are copied, so searches return the same rows in the same order. The index did not keep the
/// lengths of the vectors: every norm is 1, and 0 for a zero vector. There is no key map.
///
/// # Errors
/// [`Error::Refused`] if `dst` exists and is not an empty directory, `dst` or the key map lies
/// inside `src`, the key map or a file of an interrupted migration exists, `src` is damaged, holds
/// no store or is open for writing, its write-ahead log has an unreadable tail, any live record
/// has `expires_at_ms == 0`, or a payload uses [`ID_KEY`]. For a saved index: if a file is damaged,
/// a row is not a unit vector, or `src` is a generation directory inside a store.
/// [`Error::Check`] if the comparison finds a difference. The other variants pass on failures of
/// either store or of the file system.
pub fn migrate(src: impl AsRef<Path>, dst: impl AsRef<Path>, options: &Options) -> Result<Report> {
    let src = src.as_ref();
    if let Some(index) = SavedIndex::open(src)? {
        let paths = Paths::resolve(src, dst.as_ref(), options)?;
        let staging = Staging::create(&paths.staging)?;
        let records = index.copy(staging.path())?;
        fs::rename(staging.path(), &paths.dst).map_err(at(&paths.dst))?;
        sync_dir(&paths.parent)?;
        return Ok(Report {
            records,
            renamed: 0,
            wrapped: 0,
            nulls: 0,
            key_map: None,
        });
    }
    let source = open_source(src)?;
    let paths = Paths::resolve(src, dst.as_ref(), options)?;
    refuse_reserved_key(&source)?;

    let staging = Staging::create(&paths.staging)?;
    let mut key_map = KeyMap::new(&paths.key_map_staging);
    let written = copy(&source, staging.path(), &mut key_map)?;
    let renamed = key_map.finish()?;
    check(
        &source,
        staging.path(),
        &paths.key_map_staging,
        &written,
        renamed,
    )?;

    if renamed > 0 {
        key_map.rename(&paths.key_map)?;
    }
    fs::rename(staging.path(), &paths.dst).map_err(at(&paths.dst))?;
    key_map.keep();
    sync_dir(&paths.parent)?;
    Ok(Report {
        records: written.records,
        renamed,
        wrapped: written.wrapped,
        nulls: written.nulls,
        key_map: (renamed > 0).then(|| paths.key_map.clone()),
    })
}

fn open_source(src: &Path) -> Result<v1::VerifiedStore> {
    let manifest = src.join("manifest.json");
    let bytes = match fs::read(&manifest) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return refused(format!(
                "'{}' holds no store (no manifest.json) and no saved index (no index.ufv){}",
                src.display(),
                collections_hint(src)
            ));
        }
        Err(e) => return Err(at(&manifest)(e)),
    };
    // 0.3.2 reports another format as a damaged store. An unreadable manifest is left to it.
    if let Ok(doc) = serde_json::from_slice::<Value>(&bytes)
        && let Some(version) = doc.get("format_version").and_then(Value::as_u64)
        && version != 1
    {
        return refused(format!(
            "'{}' has store format version {version}; this tool converts version 1 (0.2.x, 0.3.x). \
             A store written by 0.4.0 or later needs no conversion: open it with the same or a \
             newer release",
            src.display()
        ));
    }
    let store = match v1::VerifiedStore::open_readonly(src, true) {
        Err(v1::UltrafineError::StoreLocked { .. }) => {
            return refused(format!(
                "'{}' is open for writing; close it first",
                src.display()
            ));
        }
        other => other?,
    };
    // Opening does not hash the mapped INT16 rows. The shared lock is held from here on.
    let report = v1::VerifiedStore::verify_dir(src)?;
    if !report.is_ok() {
        let damaged: Vec<String> = report
            .checks
            .iter()
            .filter(|c| {
                matches!(
                    c.status,
                    v1::CheckStatus::Corrupt | v1::CheckStatus::Missing
                )
            })
            .map(|c| format!("{}: {}", c.file, c.detail))
            .collect();
        return refused(format!("the source is damaged: {}", damaged.join("; ")));
    }
    // 0.3.2 reads the log up to the first bad frame. It cannot tell an append cut by a crash from
    // damage that hides acknowledged writes.
    if report.wal_torn_tail {
        return refused(format!(
            "the write-ahead log of '{}' is unreadable after sequence number {}: a crash cut the \
             last write, or the file is damaged and later writes are lost. To migrate without \
             them, open a copy of the store for writing with ultrafine-vec 0.3.2, which removes \
             the unreadable part, close it, and migrate the copy",
            src.display(),
            store.last_seq()
        ));
    }
    // At time 0 (minimum of `u64` `ManualClock`) no record counts as expired except one whose
    // `expires_at_ms == 0`, which v1 hides from `list_page`. Refuse instead of silently dropping.
    store.set_clock(Arc::new(v1::ManualClock::new(0)));
    let hidden = store.stats().expired_unpurged;
    if hidden > 0 {
        return refused(format!(
            "{hidden} live record(s) have expires_at_ms == 0 and cannot be read through the \
             format 1 API; purge or remove them in ultrafine-vec 0.3.2 before migrating"
        ));
    }
    Ok(store)
}

fn collections_hint(src: &Path) -> String {
    let mut names: Vec<String> = fs::read_dir(src)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("manifest.json").is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    if names.is_empty() {
        return String::new();
    }
    names.sort();
    format!(
        "; it holds the collections {}: migrate each to a directory of the same name under a \
         new base directory",
        names.join(", ")
    )
}

struct Paths {
    dst: PathBuf,
    parent: PathBuf,
    staging: PathBuf,
    key_map: PathBuf,
    key_map_staging: PathBuf,
}

impl Paths {
    fn resolve(src: &Path, dst: &Path, options: &Options) -> Result<Self> {
        let src = fs::canonicalize(src).map_err(at(src))?;
        let (parent, name) = split(dst)?;
        let dst = parent.join(&name);
        match fs::read_dir(&dst) {
            Ok(mut entries) => {
                if entries.next().is_some() {
                    return refused(format!("'{}' is not empty", dst.display()));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(at(&dst)(e)),
        }
        let (map_parent, map_name) = match &options.key_map {
            Some(path) => split(path)?,
            None => (parent.clone(), format!("{name}.ids.jsonl")),
        };
        let key_map = map_parent.join(&map_name);
        for path in [&dst, &key_map] {
            if path.starts_with(&src) {
                return refused(format!("'{}' is inside the source", path.display()));
            }
        }
        if key_map.starts_with(&dst) {
            return refused("the key map cannot be inside the destination");
        }
        let staging = parent.join(format!(".{name}.migrating"));
        let key_map_staging = map_parent.join(format!(".{map_name}.migrating"));
        let left: Vec<String> = [&staging, &key_map_staging]
            .into_iter()
            .filter(|path| exists(path))
            .map(|path| format!("'{}'", path.display()))
            .collect();
        if !left.is_empty() {
            return refused(format!(
                "found {}: another migration is running, or one was interrupted; delete what is \
                 named here in the second case",
                left.join(" and ")
            ));
        }
        if exists(&key_map) {
            return refused(format!(
                "the key map '{}' exists: it belongs to another migration, or to one interrupted \
                 at its last step; move it away or choose another path with --key-map",
                key_map.display()
            ));
        }
        Ok(Self {
            dst,
            parent,
            staging,
            key_map,
            key_map_staging,
        })
    }
}

/// Whether `path` names anything, a dangling symbolic link included.
fn exists(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

/// The canonical parent directory, which must exist, and the last component.
fn split(path: &Path) -> Result<(PathBuf, String)> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return refused(format!(
            "'{}' does not end in a UTF-8 file name",
            path.display()
        ));
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((
        fs::canonicalize(parent).map_err(at(parent))?,
        name.to_owned(),
    ))
}

/// The directory the store is built in, removed on drop unless it was renamed.
struct Staging(PathBuf);

impl Staging {
    fn create(path: &Path) -> Result<Self> {
        fs::create_dir(path).map_err(at(path))?;
        Ok(Self(path.to_path_buf()))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The key map file, created on the first renamed record and removed on drop unless kept.
struct KeyMap {
    path: PathBuf,
    out: Option<BufWriter<File>>,
    lines: usize,
    keep: bool,
}

impl KeyMap {
    fn new(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            out: None,
            lines: 0,
            keep: false,
        }
    }

    fn push(&mut self, id: RecordId, name: &str) -> Result<()> {
        if self.out.is_none() {
            let file = File::create_new(&self.path).map_err(at(&self.path))?;
            self.out = Some(BufWriter::new(file));
        }
        let out = self.out.as_mut().expect("created above");
        writeln!(out, "{}", json!({"id": id, "name": name})).map_err(at(&self.path))?;
        self.lines += 1;
        Ok(())
    }

    /// Syncs the file and returns its number of lines.
    fn finish(&mut self) -> Result<usize> {
        if let Some(out) = &mut self.out {
            out.flush().map_err(at(&self.path))?;
            out.get_ref().sync_all().map_err(at(&self.path))?;
        }
        Ok(self.lines)
    }

    /// Moves the file to its final path, durably. It is still removed on drop unless kept.
    fn rename(&mut self, to: &Path) -> Result<()> {
        fs::rename(&self.path, to).map_err(at(to))?;
        self.path = to.to_path_buf();
        sync_dir(to.parent().expect("a joined path has a parent"))
    }

    fn keep(&mut self) {
        self.keep = true;
    }
}

impl Drop for KeyMap {
    fn drop(&mut self) {
        if self.out.is_some() && !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir).and_then(|d| d.sync_all()).map_err(at(dir))
}

fn for_each_page(
    source: &v1::VerifiedStore,
    with_vectors: bool,
    mut f: impl FnMut(v1::ListPage) -> Result<()>,
) -> Result<()> {
    let mut cursor = None;
    loop {
        let page = source.list_page(None, PAGE, cursor, with_vectors)?;
        cursor = page.next;
        f(page)?;
        if cursor.is_none() {
            return Ok(());
        }
    }
}

/// Refuses payloads that use [`ID_KEY`], before anything is written.
fn refuse_reserved_key(source: &v1::VerifiedStore) -> Result<()> {
    let mut count = 0;
    let mut examples = Vec::new();
    for_each_page(source, false, |page| {
        for rec in page.records {
            if rec.payload.get(ID_KEY).is_some() {
                count += 1;
                if examples.len() < EXAMPLES {
                    examples.push(format!("{:?}", rec.id));
                }
            }
        }
        Ok(())
    })?;
    if count > 0 {
        return refused(format!(
            "{count} payloads use the reserved key {ID_KEY:?}, first ids: {}",
            examples.join(", ")
        ));
    }
    Ok(())
}

struct Written {
    records: usize,
    wrapped: usize,
    nulls: usize,
    state_hash: [u8; 32],
}

/// Cluster key that can be recreated in v2: `None` if the source's cluster key had its payload
/// index dropped (v2 requires an active payload index to call `cluster_by`, and v1 compactions
/// kept slot order without one).
fn active_cluster_key(source: &v1::VerifiedStore) -> Option<String> {
    let key = source.cluster_key()?;
    source
        .list_payload_indexes()
        .into_iter()
        .any(|(field, _)| field == key)
        .then_some(key)
}

fn copy(source: &v1::VerifiedStore, dir: &Path, key_map: &mut KeyMap) -> Result<Written> {
    let store = VerifiedStore::options()
        .name(source.info().name)
        .dim(source.dim())
        .metric(convert_metric(source.metric())?)
        .sparse_scale(source.sparse_scale())
        .durability(Durability::Manual)
        .create(dir)?;
    store.set_clock(Arc::new(ManualClock::new(0)));
    for (field, kind) in source.list_payload_indexes() {
        store.create_payload_index(&field, convert_index(kind)?)?;
    }
    // Set while the store is empty: set later, it would reorder the records, which `check`
    // compares in source order.
    if let Some(key) = active_cluster_key(source) {
        store.cluster_by(Some(&key))?;
    }
    store.set_metadata(source.metadata())?;

    let (mut records, mut wrapped, mut nulls) = (0, 0, 0);
    for_each_page(source, true, |page| {
        let batch = page_rows(page)
            .map(|(rec, vector, sparse)| {
                let exact = exact_id(&rec.id);
                let id = exact.unwrap_or_else(|| RecordId::from_name(&rec.id));
                if exact.is_none() {
                    key_map.push(id, &rec.id)?;
                }
                let mut payload = match rec.payload {
                    Value::Object(map) => map,
                    Value::Null => {
                        nulls += 1;
                        Map::new()
                    }
                    other => {
                        wrapped += 1;
                        Map::from_iter([(VALUE_KEY.to_owned(), other)])
                    }
                };
                // LangChain and mem0 never set a `doc_id` and read the key. The Rig adapter
                // always sets one and hands the whole payload to the user's type.
                if exact.is_none() && rec.doc_id.is_none() {
                    payload.insert(ID_KEY.to_owned(), Value::String(rec.id));
                }
                let record = ExactRecord::new(id, vector)
                    .with_payload(payload)
                    .with_sparse(sparse.map(|(i, w)| SparseVector::new(i, w)).transpose()?);
                Ok(match rec.doc_id {
                    Some(doc_id) => record.with_doc_id(doc_id),
                    None => record,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        records += batch.len();
        store.upsert_exact(batch)?;
        Ok(())
    })?;
    store.checkpoint()?;
    let state_hash = store.state_hash(Some(0))?;
    store.close()?;
    Ok(Written {
        records,
        wrapped,
        nulls,
        state_hash,
    })
}

type Sparse = Option<(Vec<u32>, Vec<u16>)>;

fn page_rows(page: v1::ListPage) -> impl Iterator<Item = (v1::StoredRecord, ExactVector, Sparse)> {
    let vectors = page.vectors.expect("requested with vectors");
    let sparse = page.sparse.expect("requested with vectors");
    page.records
        .into_iter()
        .zip(vectors)
        .zip(sparse)
        .map(|((rec, v), s)| {
            let vector = ExactVector {
                codes: v.codes,
                norm_q20: v.norm_q20,
            };
            let sparse = s.map(|s| (s.indices().to_vec(), s.weights().to_vec()));
            (rec, vector, sparse)
        })
}

fn convert_metric(metric: v1::Metric) -> Result<Metric> {
    Ok(metric.as_str().parse()?)
}

fn convert_index(kind: v1::FieldIndexType) -> Result<FieldIndexType> {
    Ok(match kind {
        v1::FieldIndexType::Keyword => FieldIndexType::Keyword,
        v1::FieldIndexType::Integer => FieldIndexType::Integer,
        v1::FieldIndexType::Float => FieldIndexType::Float,
        v1::FieldIndexType::Bool => FieldIndexType::Bool,
        v1::FieldIndexType::Datetime => FieldIndexType::Datetime,
    })
}

/// Reopens the written store and compares it with the source. Each new record is mapped back to
/// the old one instead of repeating the conversion.
fn check(
    source: &v1::VerifiedStore,
    dir: &Path,
    key_map: &Path,
    written: &Written,
    renamed: usize,
) -> Result<()> {
    let report = VerifiedStore::verify_dir(dir)?;
    ensure(report.is_ok(), || format!("damaged files: {report:?}"))?;
    let store = VerifiedStore::options().open_readonly(dir)?;
    store.set_clock(Arc::new(ManualClock::new(0)));
    ensure(store.state_hash(Some(0))? == written.state_hash, || {
        "the reopened store differs from the one written".to_owned()
    })?;
    // Fewer records than were written: two old ids gave one new id.
    let (visible, copied, stored) = (source.info().count, written.records, store.len());
    ensure(copied == visible && stored == visible, || {
        format!("{visible} source records, {copied} copied, {stored} stored")
    })?;
    let settings = [
        ("name", source.info().name == store.info().name),
        ("dim", source.dim() == store.dim()),
        (
            "metric",
            source.metric().as_str() == store.metric().as_str(),
        ),
        (
            "sparse scale",
            source.sparse_scale() == store.sparse_scale(),
        ),
        ("metadata", source.metadata() == store.metadata()),
        (
            "cluster key",
            active_cluster_key(source) == store.cluster_key(),
        ),
        ("payload indexes", {
            let old = source.list_payload_indexes();
            let new = store.list_payload_indexes();
            old.len() == new.len()
                && old
                    .iter()
                    .zip(&new)
                    .all(|((f, k), (g, l))| f == g && k.as_str() == l.as_str())
        }),
    ];
    for (what, equal) in settings {
        ensure(equal, || format!("{what} differs"))?;
    }

    let mut lines = match renamed {
        0 => None,
        _ => Some(BufReader::new(File::open(key_map).map_err(at(key_map))?).lines()),
    };
    let mut cursor = None;
    let mut seen_renamed = 0;
    for_each_page(source, true, |old_page| {
        let page = store.list_page(None, PAGE, cursor, true)?;
        cursor = page.next;
        ensure(page.records.len() == old_page.records.len(), || {
            "pages differ in length".to_owned()
        })?;
        let vectors = page.vectors.expect("requested with vectors");
        let sparse = page.sparse.expect("requested with vectors");
        let new_rows = page.records.into_iter().zip(vectors).zip(sparse);
        for ((old, old_vector, old_sparse), ((new, vector), sparse)) in
            page_rows(old_page).zip(new_rows)
        {
            let differs = |what: &str| format!("record {:?}: {what} differs", old.id);
            let is_renamed = new.id.to_string() != old.id;
            let mut payload = new.payload;
            if is_renamed {
                seen_renamed += 1;
                ensure(new.id == RecordId::from_name(&old.id), || differs("id"))?;
                let line = lines.as_mut().and_then(Iterator::next).transpose();
                let line = line.map_err(at(key_map))?.unwrap_or_default();
                let entry: Value = serde_json::from_str(&line).unwrap_or_default();
                ensure(
                    entry["id"] == new.id.to_string() && entry["name"] == old.id,
                    || differs("key map line"),
                )?;
                if old.doc_id.is_none() {
                    let name = payload.remove(ID_KEY);
                    ensure(
                        name.as_ref().and_then(Value::as_str) == Some(&old.id),
                        || differs("name in the payload"),
                    )?;
                }
            }
            let same = match &old.payload {
                Value::Object(old) => *payload == *old,
                Value::Null => payload.is_empty(),
                bare => payload == json!({ VALUE_KEY: bare }),
            };
            ensure(same, || differs("payload"))?;
            ensure(new.doc_id == old.doc_id, || differs("doc_id"))?;
            ensure(vector == old_vector, || differs("vector"))?;
            let sparse = sparse.map(|s| (s.indices().to_vec(), s.weights().to_vec()));
            ensure(sparse == old_sparse, || differs("sparse part"))?;
        }
        Ok(())
    })?;
    ensure(seen_renamed == renamed, || {
        format!("{renamed} key map lines for {seen_renamed} renamed records")
    })
}

fn ensure(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::Check(message()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultrafine_vec::payload;

    fn source(dir: &Path) -> v1::VerifiedStore {
        let store =
            v1::VerifiedStore::open_or_create("s", dir, Some(4), v1::Metric::Cosine, true, true)
                .unwrap();
        store
            .create_payload_index("i", v1::FieldIndexType::Integer)
            .unwrap();
        let record = |i: u16| v1::UpsertRecord {
            id: Some(if i == 0 { "0".into() } else { format!("r{i}") }),
            doc_id: (i == 2).then(|| "d".into()),
            vector: vec![1.0, f32::from(i), 0.0, 2.0],
            payload: json!({"i": i}),
            sparse: Some(v1::SparseVector::new(vec![u32::from(i)], vec![7]).unwrap()),
        };
        store.upsert((0..3).map(record).collect()).unwrap();
        store.close().unwrap();
        open_source(dir).unwrap()
    }

    /// The new record of `r1`, as [`copy`] writes it.
    fn r1() -> ExactRecord {
        let mut codes = vec![0; 4];
        ultrafine_vec::quantize_f32_to_i16(&[1.0, 1.0, 0.0, 2.0], &mut codes).unwrap();
        let norm_q20 = (6f64.sqrt() * f64::from(1 << 20)).round() as u64;
        ExactRecord::new(RecordId::from_name("r1"), ExactVector { codes, norm_q20 })
            .with_payload(payload!({"i": 1, ID_KEY: "r1"}))
            .with_sparse(SparseVector::new(vec![1], vec![7]).unwrap())
    }

    /// Copies the source, lets `tamper` change the result, and returns what [`check`] says.
    fn checked(tamper: impl FnOnce(&VerifiedStore, &mut String)) -> Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let source = source(&tmp.path().join("old"));
        let (dir, map) = (tmp.path().join("new"), tmp.path().join("map"));
        fs::create_dir(&dir).unwrap();
        let mut key_map = KeyMap::new(&map);
        let mut written = copy(&source, &dir, &mut key_map).unwrap();
        let renamed = key_map.finish().unwrap();
        let mut lines = fs::read_to_string(&map).unwrap();
        let store = VerifiedStore::options().load(&dir).unwrap();
        tamper(&store, &mut lines);
        store.checkpoint().unwrap();
        written.state_hash = store.state_hash(Some(0)).unwrap();
        store.close().unwrap();
        fs::write(&map, lines).unwrap();
        check(&source, &dir, &map, &written, renamed)
    }

    #[test]
    fn the_check_finds_every_kind_of_difference() {
        checked(|_, _| ()).unwrap();
        let message = |tamper: &dyn Fn(&VerifiedStore, &mut String)| match checked(tamper) {
            Err(Error::Check(message)) => message,
            other => panic!("expected a difference, got {other:?}"),
        };
        // Rewrites every record in order, so that only `r1` differs from the source.
        let rewrite = |store: &VerifiedStore, changed: ExactRecord| {
            let page = store.list_page(None, 10, None, true).unwrap();
            let rows = page.records.into_iter().zip(page.vectors.unwrap());
            let records = rows
                .zip(page.sparse.unwrap())
                .map(|((r, v), s)| {
                    if r.id == RecordId::from_name("r1") {
                        return changed.clone();
                    }
                    let mut out = ExactRecord::new(r.id, v)
                        .with_payload(r.payload)
                        .with_sparse(s);
                    out.doc_id = r.doc_id;
                    out
                })
                .collect();
            store.upsert_exact(records).unwrap();
        };
        // The rewrite itself is no difference.
        checked(|s, _| rewrite(s, r1())).unwrap();

        let mut vector = r1();
        vector.vector.codes[0] -= 1;
        let mut norm = r1();
        norm.vector.norm_q20 += 1;
        let cases = [
            (vector, "vector"),
            (norm, "vector"),
            (r1().with_doc_id("x"), "doc_id"),
            (r1().with_sparse(None), "sparse part"),
            (
                r1().with_payload(payload!({"i": 2, ID_KEY: "r1"})),
                "payload",
            ),
            (r1().with_payload(payload!({"i": 1})), "name in the payload"),
        ];
        for (changed, what) in cases {
            let got = message(&|s, _| rewrite(s, changed.clone()));
            assert_eq!(got, format!("record \"r1\": {what} differs"));
        }
        let id = RecordId::from_name("r1");
        assert!(message(&|s, _| assert_eq!(s.delete(&[id]).unwrap(), 1)).contains("2 stored"));
        assert!(
            message(&|s, _| {
                s.delete(&[id]).unwrap();
                let mut other = r1();
                other.id = RecordId::from(5);
                s.upsert_exact(vec![other]).unwrap();
            })
            .contains("differs")
        );
        assert_eq!(
            message(&|s, _| s.set_metadata([("a".into(), "b".into())].into()).unwrap()),
            "metadata differs"
        );
        assert_eq!(
            message(&|s, _| assert!(s.drop_payload_index("i").unwrap())),
            "payload indexes differs"
        );
        assert!(message(&|_, map| map.clear()).ends_with("key map line differs"));
        assert!(message(&|_, map| *map = map.replace("r2", "r3")).contains("\"r2\": key map"));
    }
}
