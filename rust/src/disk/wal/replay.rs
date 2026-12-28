//! WAL replay, damage detection and the rewrite of a replayed log.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use super::frame::{CALL_END, FrameHead, MIN_FRAME_LEN, WalHeader, WalOp, decode_op};
use crate::disk::durable::{rename, sync_all, sync_dir};
use crate::error::{Result, UltrafineError};

/// The whole calls at the start of a WAL file, and what follows them.
#[derive(Debug, Clone)]
pub struct WalReplayResult {
    pub(super) header: WalHeader,
    /// The file as it was read.
    pub(crate) bytes: Vec<u8>,
    pub ops: Vec<WalOp>,
    /// Sequence number of the last op in `ops`, which ends a call (the base seq without ops).
    pub last_seq: u64,
    /// Bytes after `ops` that [`rewrite_wal`] drops.
    pub truncated_tail: bool,
    /// Sequence number of each op in `ops`.
    pub seqs: Vec<u64>,
    /// Byte offset just past each op's frame (the WAL prefix holding `ops[..=i]`).
    pub frame_ends: Vec<u64>,
    /// Whether each op's frame ends one API call (the last op always does).
    pub call_ends: Vec<bool>,
    /// Intact frames after the first bad one, none of which proves the bad one was synced.
    pub unproven_frames: usize,
    /// The first bad frame had been synced: records were lost to damage, not to a crash.
    pub damage: Option<WalDamage>,
}

/// A frame that was synced and is no longer intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalDamage {
    /// Byte offset of the first bad frame.
    pub offset: u64,
    /// Its sequence number.
    pub seq: u64,
    /// Sequence number of the later intact frame that proves it was synced.
    pub proof_seq: u64,
}

impl WalReplayResult {
    /// Bytes of the file that hold the header and `ops`.
    #[must_use]
    pub fn valid_len(&self) -> u64 {
        self.frame_ends
            .last()
            .copied()
            .unwrap_or(self.header.len as u64)
    }

    /// The `CorruptWal` error for `damage`, naming the last seq that can be recovered.
    pub(crate) fn check_damage(&self) -> Result<()> {
        let Some(d) = self.damage else {
            return Ok(());
        };
        Err(UltrafineError::CorruptWal(format!(
            "the frame of seq {} at byte {} is damaged although it was synced (the intact frame \
             of seq {} was written after that sync); the last complete call before it ends at \
             seq {n}: open the store read-only at seq {n} and back it up to a new directory to \
             recover up to there",
            d.seq,
            d.offset,
            d.proof_seq,
            n = self.last_seq
        )))
    }
}

/// Replay `wal_<gen>.bin` as a writable open does: [`replay_wal_with`] with `rewrite`.
#[cfg(feature = "__internals")]
pub fn replay_wal(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
) -> Result<WalReplayResult> {
    replay_wal_with(path, expected_gen_id, base_last_seq, true)
}

/// [`scan_wal`], failing on damage to synced frames; with `rewrite`, then [`rewrite_wal`].
#[cfg(feature = "__internals")]
pub fn replay_wal_with(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
    rewrite: bool,
) -> Result<WalReplayResult> {
    let replay = scan_wal(path, expected_gen_id, base_last_seq)?;
    replay.check_damage()?;
    if rewrite {
        rewrite_wal(path, &replay)?;
    }
    Ok(replay)
}

/// Read `wal_<gen>.bin` without modifying it.
///
/// End of log: the first frame that is incomplete, has an impossible length (zero fill reads as
/// length 0) or fails its CRC ends the log; so does a trailing call whose call-end frame is
/// missing. The result is always a prefix of whole calls, even when a power loss persisted a
/// non-prefix subset of the unsynced sectors.
///
/// The bytes after a bad frame are searched for an intact frame whose `durable_seq` reaches the
/// bad one ([`WalDamage`]). Damage is not proven, and reads as a crash, when no such frame
/// follows: nothing was appended after the sync that covered the bad frame, or every such frame
/// is damaged too.
///
/// # Errors
/// `CorruptWal` for a missing file, an incomplete or damaged header, one of another generation, a
/// `base_last_seq` of `u64::MAX`, and a frame before the end of the log that passes its CRC but
/// does not carry the seq after the one before it (a frame is missing), or impossible sequence
/// numbers or an undecodable op.
pub fn scan_wal(path: &Path, expected_gen_id: u64, base_last_seq: u64) -> Result<WalReplayResult> {
    if !path.exists() {
        return Err(UltrafineError::CorruptWal(format!(
            "missing WAL file {}",
            path.display()
        )));
    }
    if base_last_seq == u64::MAX {
        return Err(UltrafineError::CorruptWal(format!(
            "impossible WAL sequence: the log starts after seq {base_last_seq}"
        )));
    }
    let bytes = fs::read(path)?;
    let header = WalHeader::parse(&bytes)?;
    if header.gen_id != expected_gen_id {
        return Err(UltrafineError::CorruptWal(format!(
            "WAL header: gen_id mismatch: got {}, expected {expected_gen_id}",
            header.gen_id
        )));
    }
    let mut out = WalReplayResult {
        header,
        bytes: Vec::new(),
        ops: Vec::new(),
        last_seq: base_last_seq,
        truncated_tail: false,
        seqs: Vec::new(),
        frame_ends: Vec::new(),
        call_ends: Vec::new(),
        unproven_frames: 0,
        damage: None,
    };

    let mut last_seq = base_last_seq;
    let mut offset = out.header.len;
    while offset < bytes.len() {
        let rest = &bytes[offset..];
        let Some(head) = FrameHead::parse(rest).filter(|h| h.crc_ok(&out.header, rest)) else {
            out.truncated_tail = true;
            let seq = last_seq + 1;
            let (unproven, proof) = search_after_bad_frame(&out.header, rest, seq);
            out.unproven_frames = unproven;
            out.damage = proof.map(|proof_seq| WalDamage {
                offset: offset as u64,
                seq,
                proof_seq,
            });
            break;
        };
        let (seq, durable) = (head.seq, head.durable_seq);
        if seq != last_seq + 1 || durable >= seq || seq == u64::MAX {
            return Err(UltrafineError::CorruptWal(format!(
                "impossible WAL sequence: seq {seq} (durable {durable}) after {last_seq}"
            )));
        }
        out.ops
            .push(decode_op(head.tag & !CALL_END, head.payload(rest))?);
        last_seq = seq;
        offset += head.frame_len();
        out.seqs.push(seq);
        out.frame_ends.push(offset as u64);
        out.call_ends.push(head.tag & CALL_END != 0);
    }

    // Keep whole calls only: frames after the last call-end flag are a torn call.
    // Lean `torn_call_exact` (`Wal/Calls.lean`).
    let whole = out.call_ends.iter().rposition(|&e| e).map_or(0, |i| i + 1);
    if whole < out.ops.len() {
        out.ops.truncate(whole);
        out.seqs.truncate(whole);
        out.frame_ends.truncate(whole);
        out.call_ends.truncate(whole);
        out.truncated_tail = true;
    }
    out.last_seq = out.seqs.last().copied().unwrap_or(base_last_seq);
    out.bytes = bytes;
    Ok(out)
}

/// Search `rest`, which starts at a bad frame that held `bad_seq`, for an intact frame written
/// after `bad_seq` was synced. Returns the number of intact frames passed on the way and the seq
/// of the one that proves it.
///
/// The bad frame's length is not trusted, so every byte offset is tried. The CRC is computed only
/// where the fixed fields are possible: at most one seq per [`MIN_FRAME_LEN`] bytes since the bad
/// frame.
fn search_after_bad_frame(header: &WalHeader, rest: &[u8], bad_seq: u64) -> (usize, Option<u64>) {
    let mut intact = 0;
    let mut at = MIN_FRAME_LEN;
    while at < rest.len() {
        let candidate = &rest[at..];
        let max_seq = bad_seq.saturating_add((at / MIN_FRAME_LEN) as u64);
        let frame = FrameHead::parse(candidate).filter(|h| {
            h.known_tag()
                && h.seq > bad_seq
                && h.seq <= max_seq
                && h.durable_seq < h.seq
                && h.crc_ok(header, candidate)
        });
        match frame {
            Some(h) if h.durable_seq >= bad_seq => return (intact, Some(h.seq)),
            Some(h) => {
                intact += 1;
                at += h.frame_len();
            }
            None => at += 1,
        }
    }
    (intact, None)
}

/// Replace the log at `path` by a new file that holds the calls of `replay`, synced under its
/// final name. Returns whether they are known to be durable: with `set_fsync_enabled(false)`, or
/// nothing to rewrite, they are not.
///
/// After a failed sync the kernel can show pages that it did not write, and take later writes and
/// syncs of the same file without an error although they do not last: ext4 keeps the blocks marked
/// as unwritten, and they read as zeros after a power loss. Nothing in the file tells that this
/// happened, and writing its pages again does not help. So a store must not append to a log that
/// an earlier handle wrote to, unless every byte of it is known to be synced.
///
/// That is known only of a log without frames or tail, whose header was synced before a manifest
/// named it. `durable_seq < seq` in every frame, so the last frame never says that it was synced,
/// after a clean close neither: every writable open of a log with a frame rewrites it.
///
/// The bytes are those that `scan_wal` checked. A page that was not written can leave the page
/// cache at any time, and a second read would then return zeros.
///
/// # Errors
/// `Io`. Before the rename the log is as it was, and the new file is removed. After it either file
/// can be the one a crash leaves; both hold the same calls.
pub fn rewrite_wal(path: &Path, replay: &WalReplayResult) -> Result<bool> {
    if replay.ops.is_empty() && !replay.truncated_tail {
        return Ok(false);
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    // One name is enough under the directory lock, and `cleanup_at_open` removed an old one.
    let tmp = dir.join(format!(".{name}.tmp"));
    let written = write_new(&tmp, &replay.bytes[..replay.valid_len() as usize])
        .and_then(|synced| rename(&tmp, path).map(|()| synced));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    let synced = written?;
    sync_dir(dir)?;
    Ok(synced)
}

/// Create `path` with `bytes` and sync it. Returns whether the sync was issued.
fn write_new(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    sync_all(&file)
}
