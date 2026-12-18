//! Append-only binary WAL (`UFW1`), atomic `manifest.json` generation checkpointing,
//! and OS-level exclusive directory locking (`std::fs::File::try_lock`).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{Result, UltrafineError};
use crate::sparse::SparseVector;
use crate::store::Metric;

pub const WAL_MAGIC: &[u8; 4] = b"UFW1";
pub const WAL_VERSION: u32 = 1;
pub const WAL_HEADER_LEN: usize = 16;
pub const MANIFEST_FORMAT_VERSION: u32 = 1;
pub const DEFAULT_WAL_MAX_BYTES: u64 = 16 * 1024 * 1024;
pub const DEFAULT_WAL_MAX_OPS: usize = 4096;

const OP_UPSERT: u8 = 1;
const OP_DELETE: u8 = 2;
const OP_UPDATE_PAYLOAD: u8 = 3;
const OP_CLEAR: u8 = 4;
/// High bit of `op_tag`: this frame is the last of one API call's batch. Replay
/// keeps whole calls only, so a crash never recovers a torn multi-record call.
const CALL_END: u8 = 0x80;

static MANIFEST_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Durability policy controlling `sync_data()` frequency on WAL appends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FsyncPolicy {
    /// Sync each call's frames before applying them: an acknowledged write is durable, and a
    /// write is durable before any reader can see it (the default). In a store, the frames are
    /// written and synced while readers keep running; only other writes wait for the sync.
    #[default]
    EveryOp,
    /// Append under the store lock, sync after releasing it; concurrent writers
    /// share one `sync_data`. An acknowledged write is durable, but a concurrent reader may see
    /// a write before it is synced (and a power loss may then drop it; never an acked write).
    GroupCommit,
    /// Sync once `max_ops` frames are pending, or (checked at the next write) once the oldest
    /// pending frame is `max_ms` old, and on `flush()` / `close()` / drop / checkpoint. Survives
    /// a process crash (frames are in the OS page cache); a power loss may drop the pending tail.
    /// In a store, the write that makes a sync due runs it after releasing the store lock and
    /// returns once it is done; readers and other writers do not wait for it.
    Batched { max_ops: usize, max_ms: Option<u64> },
    /// Write to the OS page cache only; syncs on checkpoint / `flush()` / `close()` / drop.
    /// Survives a process crash, not a power loss.
    None,
}

impl FsyncPolicy {
    /// Parse a policy name (`"every_op"`, `"group_commit"`, `"batched"`, `"none"`);
    /// `batch_size` / `batch_ms` configure `batched`.
    pub fn from_str_name(name: &str, batch_size: usize, batch_ms: Option<u64>) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "every_op" => Ok(Self::EveryOp),
            "group_commit" => Ok(Self::GroupCommit),
            "batched" => {
                if batch_size == 0 {
                    return Err(UltrafineError::InvalidParameter(
                        "fsync_batch_size must be >= 1 for batched policy".to_string(),
                    ));
                }
                Ok(Self::Batched {
                    max_ops: batch_size,
                    max_ms: batch_ms,
                })
            }
            "none" => Ok(Self::None),
            other => Err(UltrafineError::InvalidParameter(format!(
                "unsupported fsync_policy '{other}' (expected every_op, group_commit, batched, or none)"
            ))),
        }
    }
}

/// Configuration for `VerifiedStore` durability, WAL checkpoint, and compaction thresholds.
///
/// `#[non_exhaustive]`: new knobs may be added in minor releases. Construct via
/// [`StoreConfig::default`] plus the `with_*` builder methods.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct StoreConfig {
    pub fsync_policy: FsyncPolicy,
    pub wal_max_bytes: u64,
    pub wal_max_ops: usize,
    pub auto_compact_tombstone_ratio: Option<f64>,
    /// Integer scale of float sparse weights (`round_ties_even(w·scale)` → `u16`), fixed for the
    /// collection's lifetime once persisted in the manifest. `None` keeps the stored one (or
    /// leaves the store integer-only).
    pub sparse_scale: Option<u32>,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            fsync_policy: FsyncPolicy::EveryOp,
            wal_max_bytes: DEFAULT_WAL_MAX_BYTES,
            wal_max_ops: DEFAULT_WAL_MAX_OPS,
            auto_compact_tombstone_ratio: None,
            sparse_scale: None,
        }
    }
}

impl StoreConfig {
    /// Set the WAL durability policy.
    #[must_use]
    pub fn with_fsync_policy(mut self, policy: FsyncPolicy) -> Self {
        self.fsync_policy = policy;
        self
    }

    /// Set the collection's sparse weight scale (see [`crate::VerifiedStore::quantize_sparse`]).
    #[must_use]
    pub fn with_sparse_scale(mut self, scale: u32) -> Self {
        self.sparse_scale = Some(scale);
        self
    }

    /// Set the WAL byte size that triggers a checkpoint rollover.
    #[must_use]
    pub fn with_wal_max_bytes(mut self, bytes: u64) -> Self {
        self.wal_max_bytes = bytes;
        self
    }

    /// Set the WAL op count that triggers a checkpoint rollover.
    #[must_use]
    pub fn with_wal_max_ops(mut self, ops: usize) -> Self {
        self.wal_max_ops = ops;
        self
    }

    /// Enable auto-compaction at the given tombstone ratio (validated in `(0.0, 1.0]` on open).
    #[must_use]
    pub fn with_auto_compact(mut self, tombstone_ratio: f64) -> Self {
        self.auto_compact_tombstone_ratio = Some(tombstone_ratio);
        self
    }

    /// Validate configuration parameters (`auto_compact_tombstone_ratio` in `(0.0, 1.0]`).
    pub fn validate(&self) -> Result<()> {
        if let Some(ratio) = self.auto_compact_tombstone_ratio
            && (!ratio.is_finite() || ratio <= 0.0 || ratio > 1.0)
        {
            return Err(UltrafineError::InvalidParameter(format!(
                "auto_compact_tombstone_ratio must be in (0.0, 1.0], got {ratio}"
            )));
        }
        if self.sparse_scale == Some(0) {
            return Err(UltrafineError::InvalidParameter(
                "sparse_scale must be positive".to_string(),
            ));
        }
        Ok(())
    }
}

/// Atomic pointer to the active immutable checkpoint generation and its WAL tail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub gen_id: u64,
    pub wal_file: String,
    pub dim: Option<usize>,
    pub metric: Metric,
    pub last_seq: u64,
    /// Free-form user metadata (see `VerifiedStore::set_metadata`). Absent in older manifests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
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

/// Exclusive OS writer lock held on `<persist_dir>/.lock` for the lifetime of `VerifiedStore`.
pub struct DirLock {
    /// Held only for its lock; dropping it closes the fd (see the note below `impl DirLock`).
    _file: File,
}

impl DirLock {
    /// Acquire a shared (reader) non-blocking OS lock on `<dir>/.lock` without creating or
    /// writing anything. Returns `Ok(None)` when `.lock` does not exist (no writer ever used
    /// the directory, e.g. read-only media); that case is best-effort because a writer could
    /// appear afterwards. Fails with `StoreLocked` while a writer holds the exclusive lock.
    pub fn acquire_shared(dir: &Path) -> Result<Option<Self>> {
        let file = match File::open(dir.join(".lock")) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(UltrafineError::Io(e)),
        };
        lock_with_grace(dir, || file.try_lock_shared())?;
        Ok(Some(Self { _file: file }))
    }

    /// Acquire an exclusive non-blocking OS lock on `<dir>/.lock`.
    pub fn acquire(dir: &Path) -> Result<Self> {
        let lock_path = dir.join(".lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        lock_with_grace(dir, || file.try_lock())?;
        Ok(Self { _file: file })
    }
}

/// How long a busy `.lock` is retried before `StoreLocked`.
///
/// `flock` belongs to the open file description, and a child forked by any thread of this
/// process shares every description until its `exec` closes the `O_CLOEXEC` ones. A lock this
/// process just released can therefore still be held by such a child for that window (up to
/// ~0.2 ms measured with 8 threads spawning on macOS), so an immediate re-open would fail with
/// `StoreLocked` although no one else uses the store. A lock held for real (another process,
/// or a forked child that never execs) still fails, after this grace period.
const LOCK_GRACE: Duration = Duration::from_millis(50);

fn lock_with_grace(
    dir: &Path,
    mut try_lock: impl FnMut() -> std::result::Result<(), TryLockError>,
) -> Result<()> {
    let deadline = Instant::now() + LOCK_GRACE;
    loop {
        match try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::Error(e)) => return Err(UltrafineError::Io(e)),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_micros(100));
            }
            Err(TryLockError::WouldBlock) => {
                return Err(UltrafineError::StoreLocked {
                    path: dir.display().to_string(),
                });
            }
        }
    }
}

// No `Drop` that unlocks: `flock` belongs to the open file description, which a `fork()`ed child
// shares, so an explicit unlock in a child dropping an inherited handle would release the
// parent's lock. Closing the fd releases it once every process holding it has closed it.

/// The vector inside a `WalOp::Upsert` frame: the quantized unit codes (`i16` in
/// `[-S_REF, S_REF]`, unpadded) and the Q20.20 `L2` norm, exactly as stored. Floats are
/// quantized before they are logged, so replay is integer-only and never depends on the
/// float-to-integer rule of the build that replays it.
#[derive(Debug, Clone, PartialEq)]
pub struct WalVector {
    pub codes: Vec<i16>,
    pub norm_q20: u64,
}

impl WalVector {
    /// Unpadded vector dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.codes.len()
    }
}

/// Concrete WAL mutation record persisted in `wal_<gen>.bin`.
#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    Upsert {
        id: String,
        doc_id: Option<String>,
        vec: WalVector,
        payload_json: Vec<u8>,
        /// Optional tail `(u32 nnz ≥ 1, nnz × u32 dim, nnz × u16 weight)`; frames without it
        /// are byte-identical to the sparse-free format.
        sparse: Option<SparseVector>,
    },
    Delete {
        id: String,
    },
    UpdatePayload {
        id: String,
        payload_json: Vec<u8>,
    },
    Clear,
}

/// Replayed WAL operations and recovery metadata.
#[derive(Debug, Clone)]
pub struct WalReplayResult {
    pub ops: Vec<WalOp>,
    pub last_seq: u64,
    pub truncated_tail: bool,
    /// Sequence number of each op in `ops`.
    pub seqs: Vec<u64>,
    /// Byte offset just past each op's frame (the WAL prefix holding `ops[..=i]`).
    pub frame_ends: Vec<u64>,
    /// Whether each op's frame ends one API call (the last op always does after replay).
    pub call_ends: Vec<bool>,
}

#[must_use]
pub fn gen_dir_name(gen_id: u64) -> String {
    format!("gen_{gen_id:06}")
}

#[must_use]
pub fn wal_file_name(gen_id: u64) -> String {
    format!("wal_{gen_id:06}.bin")
}

fn wal_header(gen_id: u64) -> [u8; WAL_HEADER_LEN] {
    let mut hdr = [0u8; WAL_HEADER_LEN];
    hdr[0..4].copy_from_slice(WAL_MAGIC);
    hdr[4..8].copy_from_slice(&WAL_VERSION.to_le_bytes());
    hdr[8..16].copy_from_slice(&gen_id.to_le_bytes());
    hdr
}

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len() as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn estimate_frame_len(op: &WalOp) -> usize {
    // 4-byte body_len + 1-byte op_tag + 8-byte seq + 4-byte crc32
    const BASE: usize = 4 + 1 + 8 + 4;
    match op {
        WalOp::Upsert {
            id,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            let sparse_len = sparse.as_ref().map_or(0, |v| 4 + v.nnz() * 6);
            let doc_id_len = doc_id.as_ref().map_or(0, |d| 4 + d.len());
            // u32 dim + u64 norm_q20 + i16 codes
            let vec_bytes = 4 + 8 + vec.codes.len() * 2;
            BASE + 4 + id.len() + 1 + doc_id_len + vec_bytes + 4 + payload_json.len() + sparse_len
        }
        WalOp::Delete { id } => BASE + 4 + id.len(),
        WalOp::UpdatePayload { id, payload_json } => BASE + 4 + id.len() + 4 + payload_json.len(),
        WalOp::Clear => BASE,
    }
}

fn encode_frame_into(dst: &mut Vec<u8>, seq: u64, op: &WalOp, call_end: bool) {
    let expected_len = estimate_frame_len(op);
    dst.reserve(expected_len);
    let start = dst.len();
    dst.extend_from_slice(&0u32.to_le_bytes());
    let body_start = dst.len();

    let tag = match op {
        WalOp::Upsert { .. } => OP_UPSERT,
        WalOp::Delete { .. } => OP_DELETE,
        WalOp::UpdatePayload { .. } => OP_UPDATE_PAYLOAD,
        WalOp::Clear => OP_CLEAR,
    };
    dst.push(if call_end { tag | CALL_END } else { tag });
    dst.extend_from_slice(&seq.to_le_bytes());

    match op {
        WalOp::Upsert {
            id,
            doc_id,
            vec,
            payload_json,
            sparse,
        } => {
            push_len_bytes(dst, id.as_bytes());
            match doc_id {
                Some(did) => {
                    dst.push(1);
                    push_len_bytes(dst, did.as_bytes());
                }
                None => dst.push(0),
            }
            let dim = vec.codes.len() as u32;
            dst.extend_from_slice(&dim.to_le_bytes());
            dst.extend_from_slice(&vec.norm_q20.to_le_bytes());
            for &x in &vec.codes {
                dst.extend_from_slice(&x.to_le_bytes());
            }
            push_len_bytes(dst, payload_json);
            if let Some(v) = sparse {
                dst.extend_from_slice(&(v.nnz() as u32).to_le_bytes());
                for &d in v.indices() {
                    dst.extend_from_slice(&d.to_le_bytes());
                }
                for &w in v.weights() {
                    dst.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        WalOp::Delete { id } => {
            push_len_bytes(dst, id.as_bytes());
        }
        WalOp::UpdatePayload { id, payload_json } => {
            push_len_bytes(dst, id.as_bytes());
            push_len_bytes(dst, payload_json);
        }
        WalOp::Clear => {}
    }

    let body_len = (dst.len() - body_start) as u32;
    dst[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
    let crc = crc32fast::hash(&dst[start..]);
    dst.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(dst.len() - start, expected_len);
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| UltrafineError::CorruptWal("truncated WAL op payload".to_string()))?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_len_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_u32()? as usize;
        self.read_exact(len)
    }

    fn read_string(&mut self) -> Result<String> {
        let raw = self.read_len_bytes()?;
        std::str::from_utf8(raw)
            .map(str::to_string)
            .map_err(|e| UltrafineError::CorruptWal(format!("invalid UTF-8 in WAL string: {e}")))
    }
}

fn decode_op(tag: u8, payload: &[u8]) -> Result<WalOp> {
    let mut c = Cursor::new(payload);
    let op = match tag {
        OP_UPSERT => {
            let id = c.read_string()?;
            let doc_id = match c.read_u8()? {
                0 => None,
                1 => Some(c.read_string()?),
                flag => {
                    return Err(UltrafineError::CorruptWal(format!(
                        "invalid WAL doc_id flag {flag}"
                    )));
                }
            };
            let dim = c.read_u32()? as usize;
            let norm_q20 = u64::from_le_bytes(c.read_exact(8)?.try_into().unwrap());
            let raw = c.read_exact(dim.saturating_mul(2))?;
            let codes = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            let vec = WalVector { codes, norm_q20 };
            let payload_json = c.read_len_bytes()?.to_vec();
            let sparse = if c.pos < payload.len() {
                let nnz = c.read_u32()? as usize;
                let dims_raw = c.read_exact(nnz.saturating_mul(4))?;
                let ws_raw = c.read_exact(nnz.saturating_mul(2))?;
                let dims: Vec<u32> = dims_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                let ws: Vec<u16> = ws_raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b))
                    .collect();
                if nnz == 0 || !SparseVector::check_canonical(&dims, &ws) {
                    return Err(UltrafineError::CorruptWal(
                        "non-canonical sparse vector in WAL upsert".to_string(),
                    ));
                }
                Some(SparseVector::from_canonical(dims, ws))
            } else {
                None
            };
            WalOp::Upsert {
                id,
                doc_id,
                vec,
                payload_json,
                sparse,
            }
        }
        OP_DELETE => WalOp::Delete {
            id: c.read_string()?,
        },
        OP_UPDATE_PAYLOAD => WalOp::UpdatePayload {
            id: c.read_string()?,
            payload_json: c.read_len_bytes()?.to_vec(),
        },
        OP_CLEAR => WalOp::Clear,
        other => {
            return Err(UltrafineError::CorruptWal(format!(
                "unknown WAL op_tag {other}"
            )));
        }
    };
    if c.pos != payload.len() {
        return Err(UltrafineError::CorruptWal(
            "trailing bytes in WAL op payload".to_string(),
        ));
    }
    Ok(op)
}

/// Append-only WAL writer bound to a specific checkpoint generation.
pub struct WalWriter {
    file: File,
    policy: FsyncPolicy,
    next_seq: u64,
    bytes_written: u64,
    ops_written: usize,
    ops_since_sync: usize,
    /// When the oldest not-yet-synced frame was appended (`Batched { max_ms }` only).
    oldest_unsynced: Option<Instant>,
    /// `Batched` under a store: a due sync is left to the caller (outside the store lock)
    /// instead of run inside `append_batch`.
    defer_sync: bool,
    /// `Batched` with `defer_sync`: a sync came due and has not been taken.
    sync_due: bool,
}

impl WalWriter {
    /// Create a fresh WAL file with the 16-byte `UFW1` header and `sync_all()`.
    pub fn create_new(
        path: &Path,
        gen_id: u64,
        last_seq: u64,
        policy: FsyncPolicy,
    ) -> Result<Self> {
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.write_all(&wal_header(gen_id))?;
        crate::durable::sync_all(&file)?;
        Ok(Self {
            file,
            policy,
            next_seq: last_seq + 1,
            bytes_written: WAL_HEADER_LEN as u64,
            ops_written: 0,
            ops_since_sync: 0,
            oldest_unsynced: None,
            defer_sync: false,
            sync_due: false,
        })
    }

    /// Open an existing validated WAL file at EOF for appending.
    pub fn open_existing(
        path: &Path,
        last_seq: u64,
        ops_written: usize,
        policy: FsyncPolicy,
    ) -> Result<Self> {
        let file = OpenOptions::new().read(true).append(true).open(path)?;
        let bytes_written = file.metadata()?.len();
        Ok(Self {
            file,
            policy,
            next_seq: last_seq + 1,
            bytes_written,
            ops_written,
            ops_since_sync: 0,
            oldest_unsynced: None,
            defer_sync: false,
            sync_due: false,
        })
    }

    /// `EveryOp` / `Batched`: leave a due sync to the caller, who reads it with
    /// [`Self::take_sync_due`] and syncs a second handle ([`Self::try_clone_file`]) without the
    /// store lock.
    pub(crate) fn defer_sync(&mut self) {
        self.defer_sync = true;
    }

    /// Whether a deferred sync came due since the last call (and clear it).
    pub(crate) fn take_sync_due(&mut self) -> bool {
        std::mem::take(&mut self.sync_due)
    }

    /// A second handle on the WAL file, for syncing outside the store lock (`GroupCommit`,
    /// deferred `EveryOp` / `Batched`).
    pub(crate) fn try_clone_file(&self) -> Result<File> {
        Ok(self.file.try_clone()?)
    }

    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    #[must_use]
    pub fn ops_written(&self) -> usize {
        self.ops_written
    }

    /// Append one operation frame to the WAL, enforcing the configured `FsyncPolicy`.
    pub fn append(&mut self, op: &WalOp) -> Result<u64> {
        self.append_batch(std::slice::from_ref(op))
    }

    /// Append one API call's frames in a single write (the last frame carries the call-end
    /// flag), then sync according to the `FsyncPolicy` (`GroupCommit` and a deferred sync run
    /// later, outside the store lock, through the internal sync coordinator).
    pub fn append_batch(&mut self, ops: &[WalOp]) -> Result<u64> {
        if ops.is_empty() {
            return Ok(self.next_seq.saturating_sub(1));
        }
        let total_bytes: usize = ops.iter().map(estimate_frame_len).sum();
        let mut buf = Vec::with_capacity(total_bytes);
        let mut seq = self.next_seq;
        let mut last_seq = seq;
        for (i, op) in ops.iter().enumerate() {
            encode_frame_into(&mut buf, seq, op, i + 1 == ops.len());
            last_seq = seq;
            seq += 1;
        }
        self.file.write_all(&buf)?;
        self.next_seq = seq;
        self.bytes_written += buf.len() as u64;
        self.ops_written += ops.len();
        self.ops_since_sync += ops.len();

        match self.policy {
            FsyncPolicy::EveryOp if self.defer_sync => {
                self.sync_due = true;
                self.ops_since_sync = 0;
            }
            FsyncPolicy::EveryOp => self.flush()?,
            FsyncPolicy::Batched { max_ops, max_ms } => {
                let oldest = *self.oldest_unsynced.get_or_insert_with(Instant::now);
                let aged = max_ms.is_some_and(|ms| oldest.elapsed() >= Duration::from_millis(ms));
                if aged || self.ops_since_sync >= max_ops.max(1) {
                    if self.defer_sync {
                        // The sync starts after this call releases the store lock and covers
                        // every frame appended up to then.
                        self.sync_due = true;
                        self.ops_since_sync = 0;
                        self.oldest_unsynced = None;
                    } else {
                        self.flush()?;
                    }
                }
            }
            FsyncPolicy::GroupCommit | FsyncPolicy::None => {}
        }
        Ok(last_seq)
    }

    /// Flush buffered WAL writes via `sync_data()`.
    pub fn flush(&mut self) -> Result<()> {
        crate::durable::sync_data(&self.file)?;
        self.ops_since_sync = 0;
        self.oldest_unsynced = None;
        Ok(())
    }

    #[must_use]
    pub fn should_checkpoint(&self, cfg: &StoreConfig) -> bool {
        self.bytes_written >= cfg.wal_max_bytes || self.ops_written >= cfg.wal_max_ops
    }
}

/// Roadmap 14: one store's WAL durability state, shared outside the store lock.
///
/// * `GroupCommit`: writers append under the store lock (recording `appended`), release it,
///   then call [`Self::wait_durable`]. If no sync is in flight the caller becomes the leader:
///   it reads `appended` (every frame fully written so far, by the store-lock happens-before),
///   releases `state`, syncs a second handle on the WAL file, then raises `durable` and wakes
///   every waiter. Frames appended during that sync are covered by the next leader.
/// * `EveryOp`: the store's writer mutex admits one writer, so it leads at once. It appends
///   and waits before applying its write, holding the writer mutex and no store write lock.
/// * Rotation (checkpoint / compaction) swaps the handle and raises `durable` to the snapshot's
///   `last_seq` under `state`, while holding the store lock (lock order: store lock → `state`;
///   a leader never takes the store lock). A leader still syncing the previous handle is
///   harmless: its `target` frames are inside that snapshot, already durable.
/// * Any failed WAL write or sync (any policy) or failed checkpoint poisons the store: RAM may
///   then be ahead of the disk (and after a failed `fsync` the kernel may have dropped the dirty
///   pages), so every later write, read and checkpoint fails until the store is reopened.
#[derive(Debug, Default)]
pub(crate) struct WalSync {
    poisoned: AtomicBool,
    appended: AtomicU64,
    state: Mutex<SyncState>,
    synced: Condvar,
}

#[derive(Debug, Default)]
struct SyncState {
    durable: u64,
    file: Option<Arc<File>>,
    syncing: bool,
    reason: Option<String>,
    /// Threads inside `wait_durable` (leader included).
    inside: usize,
    /// `inside` when the last sync finished: the size of the current writer cohort.
    cohort: usize,
    /// Duration of the last sync (bounds the cohort wait).
    last_sync: Duration,
}

impl WalSync {
    fn state(&self) -> MutexGuard<'_, SyncState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Err(StorePoisoned)` once any WAL write / sync / checkpoint has failed.
    pub(crate) fn check(&self) -> Result<()> {
        if self.poisoned.load(Ordering::Acquire) {
            let reason = self.state().reason.clone().unwrap_or_default();
            return Err(UltrafineError::StorePoisoned { reason });
        }
        Ok(())
    }

    /// Poison the store with `err` as the reason; returns `err` for the failing call.
    pub(crate) fn poison(&self, err: UltrafineError) -> UltrafineError {
        let mut st = self.state();
        st.reason.get_or_insert_with(|| err.to_string());
        self.poisoned.store(true, Ordering::Release);
        self.synced.notify_all();
        err
    }

    /// Frames up to `seq` are fully written to the WAL file (called under the store lock).
    pub(crate) fn note_appended(&self, seq: u64) {
        self.appended.store(seq, Ordering::Release);
    }

    /// Everything up to `durable` is on stable storage; sync `file` from now on (`None`: no
    /// `GroupCommit` file). Called under the store lock.
    pub(crate) fn reset(&self, file: Option<File>, durable: u64) {
        let mut st = self.state();
        st.file = file.map(Arc::new);
        st.durable = st.durable.max(durable);
        self.appended.fetch_max(durable, Ordering::AcqRel);
        self.synced.notify_all();
    }

    /// Everything up to `seq` was synced by the caller (under the store lock).
    pub(crate) fn mark_durable(&self, seq: u64) {
        let mut st = self.state();
        st.durable = st.durable.max(seq);
        self.synced.notify_all();
    }

    /// Return once every frame up to `seq` is durable, syncing as the leader if none is.
    pub(crate) fn wait_durable(&self, seq: u64) -> Result<()> {
        let mut st = self.state();
        st.inside += 1;
        self.synced.notify_all();
        let res = self.wait_durable_inner(st, seq);
        self.state().inside -= 1;
        res
    }

    fn wait_durable_inner<'a>(&'a self, mut st: MutexGuard<'a, SyncState>, seq: u64) -> Result<()> {
        loop {
            if let Some(reason) = &st.reason {
                return Err(UltrafineError::StorePoisoned {
                    reason: reason.clone(),
                });
            }
            if st.durable >= seq {
                return Ok(());
            }
            if st.syncing {
                st = self.synced.wait(st).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            // Leader. `durable < seq <= appended`, and a `GroupCommit` or deferred-sync append
            // always has a file.
            st.syncing = true;
            // Writers covered by the last sync are on their way back with their next frames
            // (a few µs each): wait (bounded) until that cohort is inside again, so one sync
            // covers all of them instead of alternating half-cohorts. Single writer: no wait.
            if st.cohort > 1 {
                let cap = (st.last_sync / 4).min(Duration::from_micros(200));
                let deadline = Instant::now() + cap;
                while st.inside < st.cohort && st.reason.is_none() {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    st = self
                        .synced
                        .wait_timeout(st, deadline - now)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            let target = self.appended.load(Ordering::Acquire);
            let file = st.file.clone();
            drop(st);
            let started = Instant::now();
            let res = file.as_deref().map_or(Ok(()), crate::durable::sync_data);
            let took = started.elapsed();
            st = self.state();
            st.syncing = false;
            st.cohort = st.inside;
            st.last_sync = took;
            self.synced.notify_all();
            if let Err(e) = res {
                let err = UltrafineError::Io(e);
                st.reason.get_or_insert_with(|| err.to_string());
                self.poisoned.store(true, Ordering::Release);
                return Err(err);
            }
            st.durable = st.durable.max(target);
        }
    }
}

/// Replay `wal_<gen>.bin` up to its end of log, truncating what follows (see
/// [`replay_wal_with`]); fails on a header mismatch.
pub fn replay_wal(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
) -> Result<WalReplayResult> {
    replay_wal_with(path, expected_gen_id, base_last_seq, true)
}

/// Shared WAL replay parser.
///
/// End of log: the first frame that is incomplete, has an impossible length (zero fill reads as
/// `body_len < 9`) or fails its CRC ends the log, and every byte from it on is dropped; so is a
/// trailing call whose call-end frame is missing. This is the point-in-time rule of SQLite's WAL,
/// PostgreSQL and RocksDB `kPointInTimeRecovery`: recovery always yields a prefix of whole calls,
/// even when a power loss persisted a non-prefix subset of an unsynced batch's sectors. The cost:
/// bit rot inside a synced frame also ends the log there, silently dropping that frame and every
/// later one (`verify()` / `scrub()` check generation files, not the WAL). A frame that passes
/// its CRC but carries a non-increasing seq or an undecodable op is a hard `CorruptWal` error.
///
/// With `repair == true` the file is opened read-write and the dropped suffix (or a short
/// valid-prefix header) is truncated/rewritten on disk. With `repair == false`
/// the file is opened read-only and never modified: the intact prefix is returned with
/// `truncated_tail: true` exactly as the repairing path would have computed it.
pub fn replay_wal_with(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
    repair: bool,
) -> Result<WalReplayResult> {
    if !path.exists() {
        return Err(UltrafineError::CorruptWal(format!(
            "missing WAL file {}",
            path.display()
        )));
    }
    let mut file = if repair {
        OpenOptions::new().read(true).write(true).open(path)?
    } else {
        File::open(path)?
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let expected_hdr = wal_header(expected_gen_id);

    if bytes.len() < WAL_HEADER_LEN {
        if bytes == expected_hdr[..bytes.len()] {
            if repair {
                file.set_len(0)?;
                use std::io::Seek;
                file.seek(std::io::SeekFrom::Start(0))?;
                file.write_all(&expected_hdr)?;
                crate::durable::sync_data(&file)?;
            }
            return Ok(WalReplayResult {
                ops: Vec::new(),
                last_seq: base_last_seq,
                truncated_tail: true,
                seqs: Vec::new(),
                frame_ends: Vec::new(),
                call_ends: Vec::new(),
            });
        }
        return Err(UltrafineError::CorruptWal(
            "invalid truncated WAL header".to_string(),
        ));
    }

    if bytes[..WAL_HEADER_LEN] != expected_hdr {
        return Err(UltrafineError::CorruptWal(
            "WAL header magic/version/gen_id mismatch".to_string(),
        ));
    }

    let mut ops = Vec::new();
    let mut seqs = Vec::new();
    let mut frame_ends = Vec::new();
    let mut call_ends = Vec::new();
    let mut last_seq = base_last_seq;
    let mut offset = WAL_HEADER_LEN;
    let mut truncated_tail = false;

    while offset < bytes.len() {
        let rem = bytes.len() - offset;
        if rem < 4 {
            if repair {
                truncate_wal(&mut file, offset)?;
            }
            truncated_tail = true;
            break;
        }
        let body_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let frame_len = 4 + body_len + 4;
        if body_len < 9 || rem < frame_len {
            if repair {
                truncate_wal(&mut file, offset)?;
            }
            truncated_tail = true;
            break;
        }
        let crc_start = offset + 4 + body_len;
        let expected_crc = crc32fast::hash(&bytes[offset..crc_start]);
        let stored_crc = u32::from_le_bytes(bytes[crc_start..crc_start + 4].try_into().unwrap());
        if expected_crc != stored_crc {
            if repair {
                truncate_wal(&mut file, offset)?;
            }
            truncated_tail = true;
            break;
        }

        let op_tag = bytes[offset + 4];
        let seq = u64::from_le_bytes(bytes[offset + 5..offset + 13].try_into().unwrap());
        if seq <= last_seq {
            return Err(UltrafineError::CorruptWal(format!(
                "non-monotonic WAL sequence {seq} <= {last_seq}"
            )));
        }
        let op = decode_op(op_tag & !CALL_END, &bytes[offset + 13..crc_start])?;
        ops.push(op);
        last_seq = seq;
        offset += frame_len;
        seqs.push(seq);
        frame_ends.push(offset as u64);
        call_ends.push(op_tag & CALL_END != 0);
    }

    // Keep whole calls only: frames after the last call-end flag are a torn call (its batch
    // was cut by a crash or ended by an invalid frame, and nobody acknowledged it unless the
    // invalid frame is bit rot). Lean `torn_call_*` (`Wal/Model.lean`).
    let whole = call_ends.iter().rposition(|&e| e).map_or(0, |i| i + 1);
    if whole < ops.len() {
        let cut = if whole == 0 {
            WAL_HEADER_LEN as u64
        } else {
            frame_ends[whole - 1]
        };
        if repair {
            truncate_wal(&mut file, cut as usize)?;
        }
        ops.truncate(whole);
        seqs.truncate(whole);
        frame_ends.truncate(whole);
        call_ends.truncate(whole);
        last_seq = seqs.last().copied().unwrap_or(base_last_seq);
        truncated_tail = true;
    }

    Ok(WalReplayResult {
        ops,
        last_seq,
        truncated_tail,
        seqs,
        frame_ends,
        call_ends,
    })
}

fn truncate_wal(file: &mut File, len: usize) -> Result<()> {
    file.set_len(len as u64)?;
    crate::durable::sync_data(file)?;
    Ok(())
}

/// Sync a directory entry on Unix so renames and new files are durable.
pub fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        crate::durable::sync_all(&File::open(dir)?)?;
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
        crate::durable::sync_all(&w.into_inner().expect("flushed BufWriter"))?;
    }
    fs::rename(&tmp_path, &dst_path)?;
    sync_dir(dir)?;
    Ok(())
}

/// Clean up orphaned `manifest.json.tmp` / `.manifest.json.tmp.*` files and unreferenced
/// `gen_*` / `wal_*.bin` artifacts not matching `active_gen_id`.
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

#[cfg(test)]
mod sync_tests {
    use super::*;

    /// The group-commit paths the multi-writer tests hit only by timing, driven
    /// deterministically: the bounded cohort wait, a follower woken by another sync, and a
    /// waiter on a poisoned store.
    #[test]
    fn cohort_wait_follower_and_poisoned_waiter() {
        let s = WalSync::default();
        s.note_appended(3);
        {
            // The last sync covered two writers; only one comes back, so the leader waits the
            // capped min(last_sync / 4, 200 µs) and then syncs alone (no file: nothing to do).
            let mut st = s.state();
            st.cohort = 2;
            st.last_sync = Duration::from_millis(1);
        }
        let t0 = Instant::now();
        s.wait_durable(3).unwrap();
        assert!(t0.elapsed() >= Duration::from_micros(200));
        assert_eq!(s.state().cohort, 1);

        // A sync is in flight: the caller waits as a follower until it is marked durable.
        s.state().syncing = true;
        std::thread::scope(|sc| {
            let h = sc.spawn(|| s.wait_durable(5));
            // `inside` is raised under the same guard the follower then waits on, so once it is
            // visible the follower is parked on the condvar.
            while s.state().inside == 0 {
                std::thread::yield_now();
            }
            s.state().syncing = false;
            s.mark_durable(5);
            h.join().unwrap().unwrap();
        });

        s.check().unwrap();
        let _ = s.poison(UltrafineError::InvalidParameter("sync failed".into()));
        assert!(matches!(
            s.wait_durable(9),
            Err(UltrafineError::StorePoisoned { .. })
        ));
        assert!(matches!(
            s.check(),
            Err(UltrafineError::StorePoisoned { .. })
        ));
    }
}
