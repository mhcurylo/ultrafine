//! Offline integrity verification of a store directory.

use super::persist::read_store_state;
use super::types::{CheckStatus, FileCheck, VerifyReport};
use crate::disk::checksum;
use crate::disk::manifest::{gen_dir_name, read_manifest};
use crate::disk::wal::replay_wal_with;
use crate::engine::VerifiedIndex;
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

pub(super) fn verify_block_checksums(gen_dir: &Path, prefix: &str, report: &mut VerifyReport) {
    verify_block_checksums_of(gen_dir, prefix, &checksum::COVERED_FILES, report);
}

fn verify_block_checksums_of(
    gen_dir: &Path,
    prefix: &str,
    covered: &[&str],
    report: &mut VerifyReport,
) {
    let sidecar = format!("{prefix}{}", checksum::CHECKSUMS_FILE);
    let table = match checksum::read_checksums(gen_dir) {
        Ok(Some(t)) => t,
        Ok(None) => {
            report.checks.push(FileCheck {
                file: sidecar,
                status: CheckStatus::Unchecked,
                detail: "generation predates block checksums; the next checkpoint writes them"
                    .to_string(),
            });
            return;
        }
        Err(e) => {
            report.checks.push(check_from_err(sidecar, &e));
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
    for &name in covered {
        if gen_dir.join(name).exists() && !table.files.iter().any(|f| f.name == name) {
            report.checks.push(FileCheck {
                file: format!("{prefix}{name}#blocks"),
                status: CheckStatus::Corrupt,
                detail: "file present but not covered by checksums.bin".to_string(),
            });
        }
    }
    for f in &table.files {
        let file = format!("{prefix}{}#blocks", f.name);
        let path = gen_dir.join(&f.name);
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
    let (state_dir, prefix, manifest) = if has_manifest {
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
                let gen_name = gen_dir_name(m.main_gen());
                (dir.join(&gen_name), format!("{gen_name}/"), Some(m))
            }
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

    let unchecked = |file: &str, why: &str| FileCheck {
        file: format!("{prefix}{file}"),
        status: CheckStatus::Unchecked,
        detail: why.to_string(),
    };

    let mut next_from = None;
    match read_store_state(&state_dir) {
        Err(e) => {
            report
                .checks
                .push(check_from_err(format!("{prefix}store_state.bin"), &e));
            let why = "store_state.bin unreadable";
            report.checks.push(unchecked("payloads.bin", why));
            report.checks.push(unchecked("index.ufv", why));
        }
        Ok(state) => {
            let n_slots = state.slot_to_id.len();
            next_from = Some(n_slots as u64);
            let live = state.tombstones.iter().filter(|t| !**t).count();
            report.checks.push(FileCheck {
                file: format!("{prefix}store_state.bin"),
                status: CheckStatus::Ok,
                detail: format!("{n_slots} slots, {live} live"),
            });

            // Payload log: every frame's length prefix, CRC32 and JSON.
            let payload_file = format!("{prefix}payloads.bin");
            match PayloadStore::open_disk(&state_dir.join("payloads.bin"), state.payload_spans) {
                Err(e) => report.checks.push(check_from_err(payload_file, &e)),
                Ok(store) => {
                    let (checked, errors, total) = store.verify_disk_frames(VERIFY_MAX_ERRORS);
                    report.payload_frames_checked = checked;
                    report.checks.push(if total == 0 {
                        FileCheck {
                            file: payload_file,
                            status: CheckStatus::Ok,
                            detail: format!("{checked} frames, CRC32 + JSON verified"),
                        }
                    } else {
                        FileCheck {
                            file: payload_file,
                            status: CheckStatus::Corrupt,
                            detail: format!(
                                "{total} of {checked} frames corrupt: {}",
                                errors.join("; ")
                            ),
                        }
                    });
                }
            }

            // Vector index: header, layout sizes and slot count (bytes are covered by checksums.bin).
            let index_file = format!("{prefix}index.ufv");
            if state.dim.is_some() && state_dir.join("index.ufv").exists() {
                match VerifiedIndex::load(&state_dir, true) {
                    Err(e) => report.checks.push(check_from_err(index_file, &e)),
                    Ok(idx) if idx.len() != n_slots => report.checks.push(FileCheck {
                        file: index_file,
                        status: CheckStatus::Corrupt,
                        detail: format!(
                            "index has {} docs, store_state.bin has {n_slots} slots",
                            idx.len()
                        ),
                    }),
                    Ok(idx) => report.checks.push(FileCheck {
                        file: index_file,
                        status: CheckStatus::Ok,
                        detail: format!(
                            "{} docs; header and layout sizes verified (vector bytes: see #blocks)",
                            idx.len()
                        ),
                    }),
                }
            } else if n_slots > 0 {
                report.checks.push(FileCheck {
                    file: index_file,
                    status: CheckStatus::Missing,
                    detail: format!("store_state.bin has {n_slots} slots but no index.ufv"),
                });
            }
        }
    }

    // Block checksums: every byte of every generation file, including UFV3 vector data.
    if let Some(m) = &manifest {
        verify_block_checksums(&state_dir, &prefix, &mut report);
        for &id in &m.chunks {
            verify_chunk(dir, id, &mut next_from, &mut report);
        }
    }

    // WAL tail: header, every frame's CRC32, sequence monotonicity and op decoding.
    if let Some(m) = manifest {
        let wal_path = dir.join(&m.wal_file);
        match replay_wal_with(&wal_path, m.gen_id, m.last_seq, false) {
            Ok(r) => {
                report.wal_frames = r.ops.len();
                report.wal_torn_tail = r.truncated_tail;
                report.checks.push(FileCheck {
                    file: m.wal_file.clone(),
                    status: CheckStatus::Ok,
                    detail: if r.truncated_tail {
                        format!(
                            "{} frames, last_seq {}; torn tail (truncated on next writable open)",
                            r.ops.len(),
                            r.last_seq
                        )
                    } else {
                        format!("{} frames, last_seq {}", r.ops.len(), r.last_seq)
                    },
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
    }
    Ok(report)
}

/// Check delta chunk `id`: `delta.bin`, its payload frames, index header and slot count, block
/// checksums, and that it starts where the files before it end (`next_from`, `None` once
/// unknown).
fn verify_chunk(dir: &Path, id: u64, next_from: &mut Option<u64>, report: &mut VerifyReport) {
    let name = crate::disk::manifest::delta_dir_name(id);
    let prefix = format!("{name}/");
    let cdir = dir.join(&name);
    let delta_file = format!("{prefix}{}", crate::disk::state_file::DELTA_FILE);
    match crate::disk::state_file::read_delta(&cdir) {
        Err(e) => {
            report.checks.push(check_from_err(delta_file, &e));
            *next_from = None;
        }
        Ok(d) => {
            let rows = d.slot_to_id.len();
            let expected = *next_from;
            *next_from = Some(d.n_total);
            report.checks.push(match expected {
                Some(f) if f != d.from => FileCheck {
                    file: delta_file,
                    status: CheckStatus::Corrupt,
                    detail: format!("starts at slot {} but the files before end at {f}", d.from),
                },
                _ => FileCheck {
                    file: delta_file,
                    status: CheckStatus::Ok,
                    detail: format!(
                        "{rows} rows from slot {}, {} patched payloads",
                        d.from,
                        d.patches.len()
                    ),
                },
            });
            let payload_file = format!("{prefix}payloads.bin");
            let spans: Vec<Option<PayloadSpan>> = d
                .payload_spans
                .iter()
                .copied()
                .chain(d.patches.iter().map(|&(_, sp)| Some(sp)))
                .collect();
            match PayloadStore::open_disk(&cdir.join("payloads.bin"), spans) {
                Err(e) => report.checks.push(check_from_err(payload_file, &e)),
                Ok(store) => {
                    let (checked, errors, total) = store.verify_disk_frames(VERIFY_MAX_ERRORS);
                    report.payload_frames_checked += checked;
                    report.checks.push(FileCheck {
                        file: payload_file,
                        status: if total == 0 {
                            CheckStatus::Ok
                        } else {
                            CheckStatus::Corrupt
                        },
                        detail: if total == 0 {
                            format!("{checked} frames, CRC32 + JSON verified")
                        } else {
                            format!("{total} of {checked} frames corrupt: {}", errors.join("; "))
                        },
                    });
                }
            }
            if rows > 0 {
                let index_file = format!("{prefix}index.ufv");
                report.checks.push(match VerifiedIndex::load(&cdir, true) {
                    Err(e) => check_from_err(index_file, &e),
                    Ok(idx) if idx.len() != rows => FileCheck {
                        file: index_file,
                        status: CheckStatus::Corrupt,
                        detail: format!("index has {} docs, delta.bin has {rows} rows", idx.len()),
                    },
                    Ok(idx) => FileCheck {
                        file: index_file,
                        status: CheckStatus::Ok,
                        detail: format!("{} docs; header and layout sizes verified", idx.len()),
                    },
                });
            }
        }
    }
    verify_block_checksums_of(&cdir, &prefix, &checksum::CHUNK_FILES, report);
}
