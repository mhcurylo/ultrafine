//! Offline integrity verification of a store directory.

use super::types::{CheckStatus, FileCheck, VerifyReport};
use crate::disk::checksum;
use crate::disk::manifest::{delta_dir_name, gen_dir_name, read_manifest};
use crate::disk::segment::{self, SEGMENT_FILE};
use crate::disk::wal::scan_wal;
use crate::engine::{UfvCheck, VerifiedIndex};
use crate::error::{Result, UltrafineError};
use crate::payload::{PayloadSpan, PayloadStore};
use std::io;
use std::path::Path;

/// Error messages kept per file in a [`VerifyReport`] (the total count is always reported).
pub(super) const VERIFY_MAX_ERRORS: usize = 8;

pub(super) fn check_from_err(file: String, err: &UltrafineError) -> FileCheck {
    let status = match err {
        UltrafineError::Io(e) if e.kind() == io::ErrorKind::NotFound => CheckStatus::Missing,
        _ => CheckStatus::Corrupt,
    };
    FileCheck {
        file,
        status,
        detail: err.to_string(),
    }
}

fn verify_block_checksums(dir: &Path, prefix: &str, report: &mut VerifyReport) {
    let sidecar = format!("{prefix}{}", checksum::CHECKSUMS_FILE);
    let table = match checksum::read_checksums(dir) {
        Ok(t) => t,
        Err(e) => {
            let mut check = check_from_err(sidecar, &e);
            if !dir.join(checksum::CHECKSUMS_FILE).exists() {
                check.status = CheckStatus::Missing;
            }
            report.checks.push(check);
            return;
        }
    };
    let total_blocks: usize = table.files.iter().map(|f| f.block_crcs.len()).sum();
    report.checks.push(FileCheck {
        file: sidecar,
        status: CheckStatus::Ok,
        detail: format!(
            "{} files, {total_blocks} blocks of {} bytes",
            table.files.len(),
            table.block_bytes
        ),
    });
    for name in checksum::COVERED_FILES {
        if dir.join(name).exists() && !table.files.iter().any(|f| f.name == name) {
            report.checks.push(FileCheck {
                file: format!("{prefix}{name}#blocks"),
                status: CheckStatus::Corrupt,
                detail: "file present but not covered by checksums.bin".to_string(),
            });
        }
    }
    for f in &table.files {
        let file = format!("{prefix}{}#blocks", f.name);
        let path = dir.join(&f.name);
        match checksum::check_blocks(&path, f, table.block_bytes, 0, usize::MAX) {
            Err(e) => report.checks.push(check_from_err(file, &e)),
            Ok(bc) => {
                report.blocks_checked += bc.blocks_checked;
                report.checks.push(if bc.bad_blocks.is_empty() {
                    FileCheck {
                        file,
                        status: CheckStatus::Ok,
                        detail: format!("{} blocks CRC32 verified", bc.blocks_checked),
                    }
                } else {
                    let shown: Vec<String> = bc
                        .bad_blocks
                        .iter()
                        .take(VERIFY_MAX_ERRORS)
                        .map(|b| format!("{b} (byte {})", *b as u64 * table.block_bytes as u64))
                        .collect();
                    FileCheck {
                        file,
                        status: CheckStatus::Corrupt,
                        detail: format!(
                            "{} of {} blocks differ: {}",
                            bc.bad_blocks.len(),
                            bc.blocks_checked,
                            shown.join(", ")
                        ),
                    }
                });
            }
        }
    }
}

/// Read-only integrity scan of a store directory. Never writes, never repairs, and keeps
/// going past failures so every damaged file is reported. The caller provides exclusion
/// against concurrent checkpoints (a shared `.lock` or the store's own read guard).
pub(super) fn verify_dir_unlocked(dir: &Path) -> Result<VerifyReport> {
    if !dir.is_dir() {
        return Err(UltrafineError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            format!("store directory '{}' does not exist", dir.display()),
        )));
    }
    let mut report = VerifyReport {
        format_version: None,
        gen_id: None,
        checks: Vec::new(),
        payload_frames_checked: 0,
        blocks_checked: 0,
        wal_frames: 0,
        wal_torn_tail: false,
    };

    let has_manifest = dir.join("manifest.json").exists();
    let m = if has_manifest {
        match read_manifest(dir) {
            Ok(m) => {
                report.format_version = Some(m.format_version);
                report.gen_id = Some(m.gen_id);
                report.checks.push(FileCheck {
                    file: "manifest.json".to_string(),
                    status: CheckStatus::Ok,
                    detail: format!(
                        "format_version {}, gen {}, last_seq {}",
                        m.format_version, m.gen_id, m.last_seq
                    ),
                });
                m
            }
            Err(e @ UltrafineError::UnsupportedFormat { .. }) => return Err(e),
            Err(e) => {
                report
                    .checks
                    .push(check_from_err("manifest.json".to_string(), &e));
                return Ok(report);
            }
        }
    } else {
        report.checks.push(FileCheck {
            file: "manifest.json".to_string(),
            status: CheckStatus::Unchecked,
            detail: "nothing persisted yet".to_string(),
        });
        return Ok(report);
    };

    let mut next_from = Some(0);
    let dirs = std::iter::once(gen_dir_name(m.main_gen))
        .chain(m.chunks.iter().map(|&id| delta_dir_name(id)));
    for name in dirs {
        verify_segment(dir, &name, &mut next_from, &mut report);
    }

    // WAL: header, every frame's CRC32, sequence numbers and op decoding, and whether a bad
    // frame had been synced.
    let wal_path = dir.join(&m.wal_file);
    match scan_wal(&wal_path, m.gen_id, m.last_seq) {
        Ok(r) => {
            report.wal_frames = r.ops.len();
            report.wal_torn_tail = r.truncated_tail && r.damage.is_none();
            report.checks.push(match r.check_damage() {
                Err(e) => check_from_err(m.wal_file.clone(), &e),
                Ok(()) => {
                    let mut detail = format!("{} frames, last_seq {}", r.ops.len(), r.last_seq);
                    if r.truncated_tail {
                        detail += "; torn tail (dropped by the next writable open)";
                    }
                    if r.unproven_frames > 0 {
                        detail += &format!(
                            ", which holds {} intact frames after a bad one that is not known to \
                             have been synced",
                            r.unproven_frames
                        );
                    }
                    FileCheck {
                        file: m.wal_file.clone(),
                        status: CheckStatus::Ok,
                        detail,
                    }
                }
            });
        }
        Err(UltrafineError::CorruptWal(msg)) if !wal_path.exists() => {
            report.checks.push(FileCheck {
                file: m.wal_file.clone(),
                status: CheckStatus::Missing,
                detail: msg,
            });
        }
        Err(e) => report.checks.push(check_from_err(m.wal_file.clone(), &e)),
    }
    Ok(report)
}

/// Check segment directory `name`: `segment.bin`, that it starts where the segments before it end
/// (`next_from`, `None` once unknown), its payload frames, its index header and row count, and
/// every block of its files, vector data included, against `checksums.bin`.
fn verify_segment(dir: &Path, name: &str, next_from: &mut Option<u64>, report: &mut VerifyReport) {
    let prefix = format!("{name}/");
    let seg_dir = dir.join(name);
    let check = |file: &str, status: CheckStatus, detail: String| FileCheck {
        file: format!("{prefix}{file}"),
        status,
        detail,
    };
    match segment::read(&seg_dir) {
        Err(e) => {
            report
                .checks
                .push(check_from_err(format!("{prefix}{SEGMENT_FILE}"), &e));
            for file in ["payloads.bin", "index.ufv"] {
                let why = format!("{SEGMENT_FILE} unreadable");
                report.checks.push(check(file, CheckStatus::Unchecked, why));
            }
            *next_from = None;
        }
        Ok(s) => {
            let rows = s.ids.len();
            report.checks.push(match next_from.replace(s.end()) {
                Some(end) if end != s.from => check(
                    SEGMENT_FILE,
                    CheckStatus::Corrupt,
                    format!(
                        "starts at slot {} but the segments before end at {end}",
                        s.from
                    ),
                ),
                _ => {
                    let live = s.payload_spans.iter().flatten().count();
                    check(
                        SEGMENT_FILE,
                        CheckStatus::Ok,
                        format!(
                            "{rows} slots from {}, {live} live, {} patched payloads",
                            s.from,
                            s.patches.len()
                        ),
                    )
                }
            });

            // Payload log: every frame's length prefix, CRC32 and JSON.
            let spans: Vec<Option<PayloadSpan>> = s
                .payload_spans
                .into_iter()
                .chain(s.patches.iter().map(|&(_, sp)| Some(sp)))
                .collect();
            match PayloadStore::open_disk(&seg_dir.join("payloads.bin"), spans) {
                Err(e) => report
                    .checks
                    .push(check_from_err(format!("{prefix}payloads.bin"), &e)),
                Ok(store) => {
                    let (checked, errors, total) = store.verify_disk_frames(VERIFY_MAX_ERRORS);
                    report.payload_frames_checked += checked;
                    report.checks.push(if total == 0 {
                        let ok = format!("{checked} frames, CRC32 + JSON verified");
                        check("payloads.bin", CheckStatus::Ok, ok)
                    } else {
                        let bad =
                            format!("{total} of {checked} frames corrupt: {}", errors.join("; "));
                        check("payloads.bin", CheckStatus::Corrupt, bad)
                    });
                }
            }

            // Header, layout sizes, value ranges and row count. `verify_block_checksums` hashes
            // the bytes, so they are not hashed here too.
            if seg_dir.join("index.ufv").exists() {
                report.checks.push(
                    match VerifiedIndex::load_checked(&seg_dir, true, UfvCheck::Unchecked) {
                        Err(e) => check_from_err(format!("{prefix}index.ufv"), &e),
                        Ok(idx) if idx.len() != rows => check(
                            "index.ufv",
                            CheckStatus::Corrupt,
                            format!(
                                "index has {} docs, {SEGMENT_FILE} has {rows} slots",
                                idx.len()
                            ),
                        ),
                        Ok(idx) => check(
                            "index.ufv",
                            CheckStatus::Ok,
                            format!(
                                "{} docs; header and layout sizes verified (vector bytes: see \
                                 #blocks)",
                                idx.len()
                            ),
                        ),
                    },
                );
            } else if rows > 0 {
                let why = format!("{SEGMENT_FILE} has {rows} slots but no index.ufv");
                report
                    .checks
                    .push(check("index.ufv", CheckStatus::Missing, why));
            }
        }
    }
    verify_block_checksums(&seg_dir, &prefix, report);
}
