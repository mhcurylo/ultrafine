//! Append-only WAL writer.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::io::Write;
use std::time::{Duration, Instant};

use super::frame::{WAL_HEADER_LEN, WalOp, encode_frame_into, estimate_frame_len, wal_header};
use crate::disk::config::{FsyncPolicy, StoreConfig};
use crate::error::Result;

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
        crate::disk::durable::sync_all(&file)?;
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
    #[cfg(feature = "__internals")]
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
        crate::disk::durable::sync_data(&self.file)?;
        self.ops_since_sync = 0;
        self.oldest_unsynced = None;
        Ok(())
    }

    #[must_use]
    pub fn should_checkpoint(&self, cfg: &StoreConfig) -> bool {
        self.bytes_written >= cfg.wal_max_bytes || self.ops_written >= cfg.wal_max_ops
    }
}

