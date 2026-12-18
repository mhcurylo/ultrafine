//! WAL replay and tail repair.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

use super::frame::{CALL_END, WAL_HEADER_LEN, WalOp, decode_op, wal_header};
use crate::error::{Result, UltrafineError};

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

/// Replay `wal_<gen>.bin` up to its end of log, truncating what follows (see
/// [`replay_wal_with`]); fails on a header mismatch.
#[cfg(feature = "__internals")]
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
                crate::disk::durable::sync_data(&file)?;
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
    crate::disk::durable::sync_data(file)?;
    Ok(())
}
