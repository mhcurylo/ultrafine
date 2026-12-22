//! Per-generation block checksums (`checksums.bin`) and budgeted `VerifiedStore::scrub`.

#[path = "common/ids.rs"]
mod ids;
use ids::rid;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::checksum::{
    BLOCK_BYTES, CHECKSUMS_FILE, COVERED_FILES, read_checksums, write_checksums,
};
use ultrafine_vec::{
    CheckStatus, Metric, ScrubCursor, SparseVector, UltrafineError, UpsertRecord, VerifiedIndex,
    VerifiedStore, VerifyReport,
};

fn vec_for(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..dim)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn open(dir: &Path, dim: Option<usize>) -> VerifiedStore {
    VerifiedStore::options()
        .name("s")
        .dim(dim)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(dir)
        .unwrap()
}

/// Closed, checkpointed store with `n` records of dimension `dim`.
fn build(n: usize, dim: usize) -> TempDir {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), Some(dim));
    let recs: Vec<UpsertRecord> = (0..n)
        .map(|i| {
            UpsertRecord::new(vec_for(i as u64, dim))
                .with_id(rid(format!("r{i}")))
                .with_payload(json!({"i": i, "text": format!("chunk number {i}")}))
                .with_sparse((i % 2 == 0).then(|| {
                    SparseVector::new(vec![i as u32, 100_000], vec![1 + i as u16, 7]).unwrap()
                }))
        })
        .collect();
    store.upsert(recs).unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    tmp
}

fn gen_dir(dir: &Path) -> PathBuf {
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    dir.join(format!("gen_{:06}", rep.gen_id.unwrap()))
}

fn check<'a>(rep: &'a VerifyReport, file_suffix: &str) -> &'a ultrafine_vec::FileCheck {
    rep.checks
        .iter()
        .find(|c| c.file.ends_with(file_suffix))
        .unwrap_or_else(|| panic!("no check for {file_suffix}: {rep:#?}"))
}

fn flip(path: &Path, offset: usize) {
    let mut b = fs::read(path).unwrap();
    b[offset] ^= 0x01;
    fs::write(path, b).unwrap();
}

/// Recompute the sidecar's trailing CRC32 after editing its body.
fn reseal(body: &[u8]) -> Vec<u8> {
    let mut out = body.to_vec();
    out.extend_from_slice(&crc32fast::hash(body).to_le_bytes());
    out
}

#[test]
fn checkpoint_writes_sidecar_covering_every_generation_file() {
    let tmp = build(6, 8);
    let gen_path = gen_dir(tmp.path());
    let table = read_checksums(&gen_path).unwrap();
    assert_eq!(table.block_bytes, BLOCK_BYTES);
    let names: Vec<&str> = table.files.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, COVERED_FILES);
    for f in &table.files {
        let len = fs::metadata(gen_path.join(&f.name)).unwrap().len();
        assert_eq!(f.file_len, len);
        assert_eq!(f.block_crcs.len() as u64, len.div_ceil(BLOCK_BYTES as u64));
    }
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert_eq!(check(&rep, CHECKSUMS_FILE).status, CheckStatus::Ok);
    assert_eq!(rep.blocks_checked, COVERED_FILES.len());
    for name in COVERED_FILES {
        assert_eq!(
            check(&rep, &format!("{name}#blocks")).status,
            CheckStatus::Ok
        );
    }
}

#[test]
fn every_single_bit_flip_in_any_generation_file_is_detected() {
    let tmp = build(6, 8);
    let gen_path = gen_dir(tmp.path());
    for name in COVERED_FILES {
        let path = gen_path.join(name);
        let pristine = fs::read(&path).unwrap();
        for offset in 0..pristine.len() {
            flip(&path, offset);
            let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
            assert_eq!(
                check(&rep, &format!("{name}#blocks")).status,
                CheckStatus::Corrupt,
                "{name} byte {offset}"
            );
            assert!(!rep.is_ok());
            fs::write(&path, &pristine).unwrap();
        }
    }
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
}

#[test]
fn vector_bit_rot_invisible_to_structure_checks_is_caught_and_located() {
    // 1200 docs x 64 dims of i16 = 153_600 bytes of exact vectors -> 3 blocks.
    let tmp = build(1200, 64);
    let gen_path = gen_dir(tmp.path());
    let exact = gen_path.join("exact_i16.bin");
    let target = 2 * BLOCK_BYTES + 100;
    flip(&exact, target);

    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    // The structural index check alone would have passed.
    assert_eq!(check(&rep, "index.ufv").status, CheckStatus::Ok);
    let blocks = check(&rep, "exact_i16.bin#blocks");
    assert_eq!(blocks.status, CheckStatus::Corrupt);
    assert!(
        blocks.detail.contains(&format!(
            "1 of 3 blocks differ: 2 (byte {})",
            2 * BLOCK_BYTES
        )),
        "{}",
        blocks.detail
    );
    assert!(!rep.is_ok());

    // Scrub in one-block steps finds the same block and visits every block exactly once.
    let store = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
    let table = read_checksums(&gen_path).unwrap();
    let total_blocks: usize = table.files.iter().map(|f| f.block_crcs.len()).sum();
    let mut cursor = None;
    let mut steps = 0;
    let mut blocks_seen = 0;
    let mut issues = Vec::new();
    loop {
        let p = store.scrub(cursor, BLOCK_BYTES as u64).unwrap();
        assert!(!p.restarted);
        assert!(p.blocks_checked <= 1);
        steps += 1;
        blocks_seen += p.blocks_checked;
        issues.extend(p.issues);
        match p.next {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
    assert_eq!(blocks_seen, total_blocks);
    assert!(steps >= total_blocks);
    assert_eq!(issues.len(), 1, "{issues:#?}");
    assert!(issues[0].file.ends_with("exact_i16.bin"));
    assert_eq!(issues[0].block, Some(2));

    // A zero budget still makes progress (one block), and a large one finishes in one step.
    let p = store.scrub(None, 0).unwrap();
    assert_eq!(p.blocks_checked, 1);
    let p = store.scrub(None, u64::MAX).unwrap();
    assert_eq!(p.blocks_checked, total_blocks);
    assert!(p.next.is_none());
}

#[test]
fn scrub_restarts_when_a_checkpoint_replaces_the_generation() {
    let tmp = build(1200, 64);
    let store = open(tmp.path(), Some(64));
    let first = store.scrub(None, BLOCK_BYTES as u64).unwrap();
    let cursor = first.next.expect("more to scrub");
    store.delete(&[rid("r0")]).unwrap();
    store.checkpoint().unwrap();

    // A delta checkpoint keeps Main: the scrub resumes and then covers the new chunk.
    let p = store.scrub(Some(cursor), u64::MAX).unwrap();
    assert!(!p.restarted);
    assert_eq!(p.gen_id, cursor.gen_id);
    assert!(p.issues.is_empty() && p.next.is_none());
    assert!(p.blocks_checked > 0);
    assert!(tmp.path().join("delta_000003").join("segment.bin").exists());

    // A full checkpoint (compaction) replaces Main: a cursor from before restarts.
    store.compact().unwrap();
    let p = store.scrub(Some(cursor), u64::MAX).unwrap();
    assert!(p.restarted);
    assert_eq!(p.gen_id, cursor.gen_id + 2);
    assert!(p.issues.is_empty() && p.next.is_none());

    // Compaction writes a fresh, fully covered generation too.
    let rep = store.verify().unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert_eq!(check(&rep, CHECKSUMS_FILE).status, CheckStatus::Ok);

    // A stale cursor from a different generation pointing past the end is harmless.
    let bogus = ScrubCursor {
        gen_id: 999,
        chunk: 0,
        file: 99,
        block: 99,
    };
    assert!(store.scrub(Some(bogus), u64::MAX).unwrap().restarted);

    // A same-generation cursor past the end of a file moves on to the next file.
    let gen_id = store.verify().unwrap().gen_id.unwrap();
    let past_end = ScrubCursor {
        gen_id,
        chunk: 0,
        file: 0,
        block: 1_000_000,
    };
    let p = store.scrub(Some(past_end), u64::MAX).unwrap();
    assert!(!p.restarted && p.issues.is_empty() && p.next.is_none());
    let full = store.scrub(None, u64::MAX).unwrap();
    assert!(p.blocks_checked < full.blocks_checked);
}

#[test]
fn scrub_reports_unreadable_or_resized_files_and_continues() {
    let tmp = build(6, 8);
    let gen_path = gen_dir(tmp.path());
    let mut exact = fs::read(gen_path.join("exact_i16.bin")).unwrap();
    exact.push(0);
    fs::write(gen_path.join("exact_i16.bin"), &exact).unwrap();
    fs::remove_file(gen_path.join("payloads.bin")).unwrap();

    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    let ex = check(&rep, "exact_i16.bin#blocks");
    assert_eq!(ex.status, CheckStatus::Corrupt);
    assert!(ex.detail.contains("recorded"), "{}", ex.detail);
    assert_eq!(
        check(&rep, "payloads.bin#blocks").status,
        CheckStatus::Missing
    );

    // Scrub runs on an open store: damage the files after it has loaded.
    let tmp2 = build(6, 8);
    let gen2 = gen_dir(tmp2.path());
    let store = VerifiedStore::options()
        .mmap(false)
        .open_readonly(tmp2.path())
        .unwrap();
    fs::write(gen2.join("exact_i16.bin"), &exact).unwrap();
    fs::remove_file(gen2.join("payloads.bin")).unwrap();
    let p = store.scrub(None, u64::MAX).unwrap();
    assert_eq!(p.issues.len(), 2, "{:#?}", p.issues);
    assert!(p.issues[0].file.ends_with("exact_i16.bin"));
    assert!(p.issues[1].file.ends_with("payloads.bin"));
    assert!(p.issues.iter().all(|i| i.block.is_none()));
    // The other files were still scrubbed.
    assert_eq!(p.blocks_checked, COVERED_FILES.len() - 2);
    assert!(p.next.is_none());
}

#[test]
fn a_missing_sidecar_is_corruption() {
    let tmp = build(6, 8);
    let sidecar = gen_dir(tmp.path()).join(CHECKSUMS_FILE);
    let store = open(tmp.path(), Some(8));
    fs::remove_file(sidecar).unwrap();

    let rep = store.verify().unwrap();
    assert!(!rep.is_ok());
    assert_eq!(check(&rep, CHECKSUMS_FILE).status, CheckStatus::Missing);
    assert_eq!(rep.blocks_checked, 0);
    assert!(matches!(
        store.scrub(None, u64::MAX),
        Err(UltrafineError::CorruptIndex(_))
    ));
    drop(store);
    assert!(matches!(
        VerifiedStore::options().load(tmp.path()),
        Err(UltrafineError::CorruptIndex(m)) if m.contains(CHECKSUMS_FILE)
    ));
}

#[test]
fn damaged_sidecar_is_reported_by_verify_and_fails_scrub() {
    let tmp = build(6, 8);
    let gen_path = gen_dir(tmp.path());
    let side = gen_path.join(CHECKSUMS_FILE);
    let pristine = fs::read(&side).unwrap();
    let body = &pristine[..pristine.len() - 4];

    let mut bad_version = body.to_vec();
    bad_version[4] = 9;
    let mut bad_block = body.to_vec();
    bad_block[8..12].copy_from_slice(&0u32.to_le_bytes());
    let mut bad_name = body.to_vec();
    bad_name[18] = b'X'; // first byte of the first file name ("segment.bin")
    let mut non_utf8 = body.to_vec();
    non_utf8[18] = 0xFF;
    let mut trailing = body.to_vec();
    trailing.push(0);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("trailer CRC32 mismatch", {
            let mut b = pristine.clone();
            b[10] ^= 1;
            b
        }),
        ("truncated", vec![1, 2]),
        ("truncated", reseal(&body[..body.len() - 3])),
        ("invalid magic", reseal(&[b"XXXX", &body[4..]].concat())),
        ("unsupported version 9", reseal(&bad_version)),
        ("zero block size", reseal(&bad_block)),
        ("unexpected file name", reseal(&bad_name)),
        ("non-utf8 file name", reseal(&non_utf8)),
        ("trailing bytes", reseal(&trailing)),
    ];
    let store = VerifiedStore::options()
        .mmap(false)
        .open_readonly(tmp.path())
        .unwrap();
    for (expect, bytes) in cases {
        fs::write(&side, &bytes).unwrap();
        let rep = VerifiedStore::verify_dir(tmp.path()).unwrap_or_else(|e| panic!("{e}"));
        let c = check(&rep, CHECKSUMS_FILE);
        assert_eq!(c.status, CheckStatus::Corrupt, "{expect}");
        assert!(c.detail.contains(expect), "{expect}: {}", c.detail);
        assert!(matches!(
            store.scrub(None, u64::MAX),
            Err(UltrafineError::CorruptIndex(_))
        ));
    }
}

#[test]
fn uncovered_file_scrub_edge_cases() {
    // A covered file that appears in a generation without being in the sidecar is flagged.
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), None);
    store.close().unwrap();
    let gen_path = gen_dir(tmp.path());
    assert!(!gen_path.join("index.ufv").exists());
    fs::write(gen_path.join("index.ufv"), b"stray").unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(check(&rep, "index.ufv#blocks").status, CheckStatus::Corrupt);

    // In-memory and never-checkpointed stores have nothing to scrub.
    let mem = VerifiedStore::options()
        .name("m")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    assert!(matches!(
        mem.scrub(None, 1),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let fresh_dir = TempDir::new().unwrap();
    let fresh = VerifiedStore::options()
        .name("f")
        .dim(4)
        .metric(Metric::Cosine)
        .durability(Durability::Manual)
        .mmap(false)
        .create(fresh_dir.path())
        .unwrap();
    let p = fresh.scrub(None, 1).unwrap();
    assert_eq!(p.gen_id, 0);
    assert!(p.blocks_checked == 0 && p.next.is_none());
}

/// Open checks every byte of `index.ufv` against `checksums.bin`: a flipped bit in a pruning
/// bound (here in the last block, which holds `r_l2` / `d_hat_l2` / `u_sq`) fails the open
/// instead of silently weakening it.
#[test]
fn open_rejects_a_flipped_index_byte() {
    let tmp = build(300, 48);
    let ufv = gen_dir(tmp.path()).join("index.ufv");
    let pristine = fs::read(&ufv).unwrap();
    for offset in [0, pristine.len() / 2, pristine.len() - 1] {
        let mut bad = pristine.clone();
        bad[offset] ^= 0x10;
        fs::write(&ufv, &bad).unwrap();
        let err = VerifiedStore::options()
            .durability(Durability::Manual)
            .load(tmp.path())
            .err()
            .unwrap();
        assert!(
            matches!(err, UltrafineError::CorruptIndex(_)),
            "offset {offset}: {err}"
        );
    }
    fs::write(&ufv, &pristine).unwrap();
    assert_eq!(
        VerifiedStore::options()
            .durability(Durability::Manual)
            .load(tmp.path())
            .unwrap()
            .len(),
        300
    );
}

/// A well-formed `checksums.bin` (valid trailer) that records `index.ufv` as one block longer
/// or shorter than the file is refused at open: the recorded length must equal the file's, so
/// every recorded block is read and checked.
#[test]
fn open_rejects_a_sidecar_recording_another_index_length() {
    let tmp = build(3000, 48);
    let g = gen_dir(tmp.path());
    let side = g.join(CHECKSUMS_FILE);
    let pristine = fs::read(&side).unwrap();
    let table = read_checksums(&g).unwrap();
    let ufv_len = fs::metadata(g.join("index.ufv")).unwrap().len();
    assert!(
        ufv_len > 2 * BLOCK_BYTES as u64,
        "index spans several blocks"
    );
    let encode = |longer: bool| {
        let mut out = pristine[..16].to_vec();
        for f in &table.files {
            let (mut len, mut crcs) = (f.file_len, f.block_crcs.clone());
            if f.name == "index.ufv" {
                if longer {
                    len += BLOCK_BYTES as u64;
                    crcs.push(crcs[0]);
                } else {
                    len -= BLOCK_BYTES as u64;
                    crcs.pop();
                }
            }
            out.extend_from_slice(&(f.name.len() as u16).to_le_bytes());
            out.extend_from_slice(f.name.as_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            for c in crcs {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        reseal(&out)
    };
    // The re-encoder round-trips the pristine table.
    assert_eq!(
        {
            let mut out = pristine[..16].to_vec();
            for f in &table.files {
                out.extend_from_slice(&(f.name.len() as u16).to_le_bytes());
                out.extend_from_slice(f.name.as_bytes());
                out.extend_from_slice(&f.file_len.to_le_bytes());
                for c in &f.block_crcs {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
            reseal(&out)
        },
        pristine
    );
    for longer in [true, false] {
        fs::write(&side, encode(longer)).unwrap();
        assert!(read_checksums(&g).is_ok(), "the sidecar itself parses");
        for mmap in [false, true] {
            let err = VerifiedStore::options()
                .mmap(mmap)
                .durability(Durability::Manual)
                .load(tmp.path())
                .err()
                .unwrap();
            assert!(
                matches!(&err, UltrafineError::CorruptIndex(m) if m.contains("checksums.bin recorded")),
                "longer {longer} mmap {mmap}: {err}"
            );
        }
    }
    fs::write(&side, &pristine).unwrap();
    assert_eq!(
        VerifiedStore::options()
            .durability(Durability::Manual)
            .load(tmp.path())
            .unwrap()
            .len(),
        3000
    );
}

/// A store checks `index.ufv` against `checksums.bin` only: with a wrong trailer that the sidecar
/// covers, it opens and verifies, while `VerifiedIndex::load` refuses the file. Every byte of the
/// file is hashed once per open.
#[test]
fn store_does_not_hash_the_index_twice() {
    let tmp = build(40, 48);
    let g = gen_dir(tmp.path());
    let ufv = g.join("index.ufv");
    let len = fs::metadata(&ufv).unwrap().len() as usize;
    assert!(VerifiedIndex::load(&g, false).is_ok());
    flip(&ufv, len - 1);
    assert!(
        matches!(VerifiedIndex::load(&g, false), Err(UltrafineError::CorruptIndex(m)) if m.contains("CRC32"))
    );
    assert!(!VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
    write_checksums(&g).unwrap();
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
    assert_eq!(open(tmp.path(), Some(48)).len(), 40);
}

/// Forged metadata under matching checksums is an error, not a panic: `r_l2`, `d_hat_l2` and
/// `u_sq` that would overflow the `i128` keys of a Dot / L2 store.
#[test]
fn open_rejects_forged_index_bounds() {
    let (n, dim) = (40usize, 48usize);
    for metric in [Metric::Dot, Metric::L2, Metric::Cosine] {
        let tmp = TempDir::new().unwrap();
        let store = VerifiedStore::options()
            .dim(dim)
            .metric(metric)
            .create(tmp.path())
            .unwrap();
        let recs = (0..n).map(|i| UpsertRecord::new(vec_for(i as u64, dim)));
        store.upsert(recs.collect::<Vec<_>>()).unwrap();
        store.checkpoint().unwrap();
        store.close().unwrap();

        let g = gen_dir(tmp.path());
        let ufv = g.join("index.ufv");
        let good = fs::read(&ufv).unwrap();
        let end = good.len() - 4;
        let (u_sq, d_hat, r) = (end - 8 * n, end - 12 * n, end - 16 * n);
        // The last value is a legal squared norm of an `i16` row, but not of a unit row.
        let unit_bound = 1u64 << 31;
        for (what, at, value) in [
            ("r_l2", r, u32::MAX.to_le_bytes().to_vec()),
            ("d_hat_l2", d_hat, u32::MAX.to_le_bytes().to_vec()),
            ("u_sq", u_sq, u64::MAX.to_le_bytes().to_vec()),
            ("u_sq", u_sq, unit_bound.to_le_bytes().to_vec()),
        ] {
            let mut b = good.clone();
            b[at..at + value.len()].copy_from_slice(&value);
            fs::write(&ufv, &b).unwrap();
            write_checksums(&g).unwrap();
            let opened = VerifiedStore::options().load(tmp.path());
            assert!(
                matches!(&opened, Err(UltrafineError::CorruptIndex(m)) if m.contains(what)),
                "{metric:?} {what}: {:?}",
                opened.err()
            );
        }
    }
}
