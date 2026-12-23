//! WAL replay, damage detection and tail repair.

use std::fs::{self, OpenOptions};
use std::io::{Seek, Write};
use std::path::Path;

use super::frame::{CALL_END, FrameHead, MIN_FRAME_LEN, WAL_HEADER_LEN, WalOp, decode_op};
use super::frame::{wal_header, wal_header_matches};
use crate::error::{Result, UltrafineError};

/// The whole calls at the start of a WAL file, and what follows them.
#[derive(Debug, Clone)]
pub struct WalReplayResult {
    pub ops: Vec<WalOp>,
    /// Sequence number of the last op in `ops`, which ends a call (the base seq without ops).
    pub last_seq: u64,
    /// Bytes after `ops` (or an incomplete header) that a repair drops.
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
            .unwrap_or(WAL_HEADER_LEN as u64)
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

/// Replay `wal_<gen>.bin` as a writable open does: [`replay_wal_with`] with repair.
#[cfg(feature = "__internals")]
pub fn replay_wal(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
) -> Result<WalReplayResult> {
    replay_wal_with(path, expected_gen_id, base_last_seq, true)
}

/// [`scan_wal`], failing on damage to synced frames; with `repair`, then [`repair_wal`].
#[cfg(feature = "__internals")]
pub fn replay_wal_with(
    path: &Path,
    expected_gen_id: u64,
    base_last_seq: u64,
    repair: bool,
) -> Result<WalReplayResult> {
    let replay = scan_wal(path, expected_gen_id, base_last_seq)?;
    replay.check_damage()?;
    if repair {
        repair_wal(path, expected_gen_id, &replay)?;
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
/// `CorruptWal` for a missing file, a header mismatch, a `base_last_seq` of `u64::MAX`, and a frame
/// before the end of the log that passes its CRC but carries impossible sequence numbers or an
/// undecodable op.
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
    let mut out = WalReplayResult {
        ops: Vec::new(),
        last_seq: base_last_seq,
        truncated_tail: false,
        seqs: Vec::new(),
        frame_ends: Vec::new(),
        call_ends: Vec::new(),
        unproven_frames: 0,
        damage: None,
    };
    if !wal_header_matches(&bytes, expected_gen_id)? {
        out.truncated_tail = true;
        return Ok(out);
    }

    let mut last_seq = base_last_seq;
    let mut offset = WAL_HEADER_LEN;
    while offset < bytes.len() {
        let rest = &bytes[offset..];
        let Some(head) = FrameHead::parse(rest).filter(|h| h.crc_ok(rest)) else {
            out.truncated_tail = true;
            let seq = last_seq + 1;
            let (unproven, proof) = search_after_bad_frame(rest, seq);
            out.unproven_frames = unproven;
            out.damage = proof.map(|proof_seq| WalDamage {
                offset: offset as u64,
                seq,
                proof_seq,
            });
            break;
        };
        let (seq, durable) = (head.seq, head.durable_seq);
        if seq <= last_seq || durable >= seq || seq == u64::MAX {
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
    Ok(out)
}

/// Search `rest`, which starts at a bad frame that held `bad_seq`, for an intact frame written
/// after `bad_seq` was synced. Returns the number of intact frames passed on the way and the seq
/// of the one that proves it.
///
/// The bad frame's length is not trusted, so every byte offset is tried. The CRC is computed only
/// where the fixed fields are possible: at most one seq per [`MIN_FRAME_LEN`] bytes since the bad
/// frame.
fn search_after_bad_frame(rest: &[u8], bad_seq: u64) -> (usize, Option<u64>) {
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
                && h.crc_ok(candidate)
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

/// Drop what follows the calls of `replay` (or rewrite an incomplete header), and sync.
pub fn repair_wal(path: &Path, gen_id: u64, replay: &WalReplayResult) -> Result<()> {
    if !replay.truncated_tail {
        return Ok(());
    }
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    if file.metadata()?.len() < WAL_HEADER_LEN as u64 {
        file.set_len(0)?;
        file.rewind()?;
        file.write_all(&wal_header(gen_id))?;
    } else {
        file.set_len(replay.valid_len())?;
    }
    crate::disk::durable::sync_data(&file)?;
    Ok(())
}
