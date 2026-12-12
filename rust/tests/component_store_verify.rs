//! Offline integrity scan (`VerifiedStore::verify` / `verify_dir`) and strict reads
//! (`try_list` / `try_get_many`) that surface payload corruption instead of masking it.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::wal::WAL_HEADER_LEN;
use ultrafine_vec::{
    CheckStatus, Metric, StoreConfig, UltrafineError, UpsertRecord, VerifiedStore, VerifyReport,
};

const DIM: usize = 8;
const CHECKPOINTED: usize = 6;
const WAL_TAIL: usize = 3;

fn vec_for(seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn rec(id: &str, seed: u64) -> UpsertRecord {
    UpsertRecord {
        id: Some(id.to_string()),
        doc_id: None,
        vector: vec_for(seed),
        payload: json!({"k": seed, "text": format!("chunk {seed}")}),
        sparse: None,
    }
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::open_or_create_with_config(
        "s",
        dir,
        Some(DIM),
        Metric::Cosine,
        true,
        false,
        StoreConfig::default(),
    )
    .unwrap()
}

/// A closed store with `CHECKPOINTED` records in the generation and `WAL_TAIL` upserts after it.
fn build_store() -> TempDir {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path());
    for i in 0..CHECKPOINTED {
        store.upsert(vec![rec(&format!("r{i}"), i as u64)]).unwrap();
    }
    store.checkpoint().unwrap();
    for i in 0..WAL_TAIL {
        let id = format!("w{i}");
        store.upsert(vec![rec(&id, 100 + i as u64)]).unwrap();
    }
    store.close().unwrap();
    tmp
}

fn gen_dir(dir: &Path) -> PathBuf {
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    dir.join(format!("gen_{:06}", rep.gen_id.unwrap()))
}

fn wal_path(dir: &Path) -> PathBuf {
    let m: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    dir.join(m["wal_file"].as_str().unwrap())
}

fn flip_byte(path: &Path, offset: usize) {
    let mut bytes = fs::read(path).unwrap();
    bytes[offset] ^= 0x5A;
    fs::write(path, bytes).unwrap();
}

fn status_of(rep: &VerifyReport, suffix: &str) -> CheckStatus {
    rep.checks
        .iter()
        .find(|c| c.file.ends_with(suffix) || c.file.starts_with(suffix))
        .unwrap_or_else(|| panic!("no check for {suffix}: {rep:#?}"))
        .status
}

#[test]
fn clean_store_verifies_every_file() {
    let tmp = build_store();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert_eq!(rep.format_version, Some(1));
    assert_eq!(rep.payload_frames_checked, CHECKPOINTED);
    assert_eq!(rep.wal_frames, WAL_TAIL);
    assert!(!rep.wal_torn_tail);
    for f in [
        "manifest.json",
        "store_state.json",
        "payloads.bin",
        "index.ufv",
        "wal_",
    ] {
        assert_eq!(status_of(&rep, f), CheckStatus::Ok, "{f}");
    }
    assert!(rep.checks.iter().all(|c| c.status == CheckStatus::Ok));

    // The open-store method sees the same directory (writer still holding the lock).
    let store = open(tmp.path());
    let live = store.verify().unwrap();
    assert!(live.is_ok());
    assert_eq!(live.payload_frames_checked, CHECKPOINTED);
    assert_eq!(live.wal_frames, WAL_TAIL);
}

#[test]
fn every_single_byte_flip_in_payloads_is_detected() {
    let tmp = build_store();
    let payloads = gen_dir(tmp.path()).join("payloads.bin");
    let pristine = fs::read(&payloads).unwrap();
    for offset in 0..pristine.len() {
        flip_byte(&payloads, offset);
        let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
        assert!(!rep.is_ok(), "flip at byte {offset} went unnoticed");
        assert_eq!(
            status_of(&rep, "payloads.bin"),
            CheckStatus::Corrupt,
            "{offset}"
        );
        fs::write(&payloads, &pristine).unwrap();
    }
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
}

#[test]
fn every_single_byte_flip_in_wal_is_detected() {
    let tmp = build_store();
    let wal = wal_path(tmp.path());
    let pristine = fs::read(&wal).unwrap();
    for offset in 0..pristine.len() {
        flip_byte(&wal, offset);
        let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
        // A damaged final frame is indistinguishable from a torn write: it is reported as a
        // torn tail with fewer intact frames rather than as corruption.
        let noticed = !rep.is_ok() || rep.wal_torn_tail || rep.wal_frames < WAL_TAIL;
        assert!(
            noticed,
            "flip at WAL byte {offset} went unnoticed: {rep:#?}"
        );
        fs::write(&wal, &pristine).unwrap();
    }
}

#[test]
fn damaged_wal_middle_frame_is_corrupt_and_torn_tail_is_not() {
    let tmp = build_store();
    let wal = wal_path(tmp.path());
    let pristine = fs::read(&wal).unwrap();

    // Byte 20 of the frame area sits inside the first (non-final) frame.
    flip_byte(&wal, WAL_HEADER_LEN + 20);
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "wal_"), CheckStatus::Corrupt, "{rep:#?}");
    assert!(!rep.is_ok());

    // A half-written trailing frame is a crash artifact, not corruption.
    let mut torn = pristine.clone();
    torn.extend_from_slice(&[0x30, 0, 0, 0, 1, 2, 3]);
    fs::write(&wal, &torn).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert!(rep.wal_torn_tail);
    assert_eq!(rep.wal_frames, WAL_TAIL);
    // verify never repairs: the torn bytes are still there.
    assert_eq!(fs::read(&wal).unwrap(), torn);
}

#[test]
fn index_damage_is_reported_without_masking_other_files() {
    let tmp = build_store();
    let gen = gen_dir(tmp.path());

    let exact = gen.join("exact_i16.bin");
    let pristine = fs::read(&exact).unwrap();
    fs::write(&exact, &pristine[..pristine.len() - 2]).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(
        status_of(&rep, "index.ufv"),
        CheckStatus::Corrupt,
        "{rep:#?}"
    );
    assert_eq!(status_of(&rep, "payloads.bin"), CheckStatus::Ok);
    assert_eq!(rep.wal_frames, WAL_TAIL);
    fs::write(&exact, &pristine).unwrap();

    fs::remove_file(gen.join("index.ufv")).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "index.ufv"), CheckStatus::Missing);
    assert!(!rep.is_ok());
}

#[test]
fn verify_dir_reports_on_stores_too_damaged_to_open() {
    let tmp = build_store();
    fs::write(gen_dir(tmp.path()).join("store_state.json"), b"{not json").unwrap();
    assert!(VerifiedStore::load(tmp.path(), false, false).is_err());

    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "store_state.json"), CheckStatus::Corrupt);
    assert_eq!(status_of(&rep, "payloads.bin"), CheckStatus::Unchecked);
    assert_eq!(status_of(&rep, "index.ufv"), CheckStatus::Unchecked);
    // The WAL is still checked independently.
    assert_eq!(rep.wal_frames, WAL_TAIL);
    assert!(!rep.is_ok());

    fs::write(tmp.path().join("manifest.json"), b"garbage").unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(rep.checks.len(), 1);
    assert_eq!(status_of(&rep, "manifest.json"), CheckStatus::Corrupt);
}

#[test]
fn verify_edge_cases() {
    // In-memory stores have nothing on disk.
    let mem = VerifiedStore::new("m", Some(DIM), Metric::Cosine, None, false, false).unwrap();
    assert!(matches!(
        mem.verify(),
        Err(UltrafineError::InvalidParameter(_))
    ));

    // A persisted store that never checkpointed has nothing to check yet.
    let tmp = TempDir::new().unwrap();
    let fresh = VerifiedStore::new(
        "f",
        Some(DIM),
        Metric::Cosine,
        Some(tmp.path().to_path_buf()),
        false,
        false,
    )
    .unwrap();
    let rep = fresh.verify().unwrap();
    assert!(rep.is_ok());
    assert_eq!(rep.checks[0].status, CheckStatus::Unchecked);

    // verify_dir takes a shared lock: refused while a writer is open, fine after close.
    assert!(matches!(
        VerifiedStore::verify_dir(tmp.path()),
        Err(UltrafineError::StoreLocked { .. })
    ));
    fresh.close().unwrap();
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());

    assert!(VerifiedStore::verify_dir(tmp.path().join("nope")).is_err());
}

#[test]
fn strict_reads_surface_payload_corruption() {
    let tmp = build_store();
    let payloads = gen_dir(tmp.path()).join("payloads.bin");
    let len = fs::read(&payloads).unwrap().len();
    flip_byte(&payloads, len - 6); // inside the last frame's JSON

    // Opening only bounds-checks spans; the damage is found lazily on read.
    let store = VerifiedStore::load(tmp.path(), false, false).unwrap();
    assert!(matches!(
        store.try_list(None, None),
        Err(UltrafineError::CorruptIndex(_))
    ));
    let all_ids: Vec<String> = (0..CHECKPOINTED).map(|i| format!("r{i}")).collect();
    assert!(store.try_get_many(&all_ids).is_err());

    // Lenient variants keep their documented behaviour: the damaged payload reads as null.
    let lenient = store.list(None, None);
    assert_eq!(lenient.len(), CHECKPOINTED + WAL_TAIL);
    assert_eq!(lenient.iter().filter(|r| r.payload.is_null()).count(), 1);
    assert_eq!(store.get_many(&all_ids).len(), CHECKPOINTED);

    // WAL-tail records live in RAM and stay readable strictly.
    let tail = store.try_get_many(&["w0".to_string()]).unwrap();
    assert_eq!(tail[0].payload["k"], 100);
}

#[test]
fn verify_missing_wal_bad_payload_header_and_legacy_layout() {
    let tmp = build_store();
    let gen = gen_dir(tmp.path());

    // Missing WAL file.
    let wal = wal_path(tmp.path());
    let wal_bytes = fs::read(&wal).unwrap();
    fs::remove_file(&wal).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "wal_"), CheckStatus::Missing, "{rep:#?}");
    fs::write(&wal, &wal_bytes).unwrap();

    // payloads.bin that cannot even be opened (truncated header).
    let payloads = gen.join("payloads.bin");
    fs::write(&payloads, b"UF").unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "payloads.bin"), CheckStatus::Corrupt);
    assert_eq!(rep.payload_frames_checked, 0);

    // Legacy v0.2.0 root layout: inline payloads, no manifest, no WAL; index slot mismatch.
    let legacy = TempDir::new().unwrap();
    for f in ["index.ufv", "exact_i16.bin"] {
        fs::copy(gen.join(f), legacy.path().join(f)).unwrap();
    }
    fs::write(
        legacy.path().join("store_state.json"),
        format!(
            r#"{{"name":"x","metric":"cosine","dim":{DIM},"slot_to_id":["a"],"slot_to_doc_id":[null],"payloads":[{{}}],"doc_norms_q20":[1048576],"tombstones":[false]}}"#
        ),
    )
    .unwrap();
    let rep = VerifiedStore::verify_dir(legacy.path()).unwrap();
    assert_eq!(rep.gen_id, None);
    assert_eq!(
        status_of(&rep, "store_state.json#payloads"),
        CheckStatus::Ok
    );
    assert_eq!(status_of(&rep, "index.ufv"), CheckStatus::Corrupt);
    assert!(rep.checks.iter().all(|c| !c.file.starts_with("wal_")));
}

#[test]
fn verify_catches_valid_crc_bad_json_missing_state_and_filtered_strict_reads() {
    let tmp = build_store();
    let gen = gen_dir(tmp.path());
    let payloads = gen.join("payloads.bin");
    let pristine = fs::read(&payloads).unwrap();

    // Re-frame the last payload as same-length non-JSON with a *valid* CRC32: only the JSON
    // check can catch it.
    let mut bytes = pristine.clone();
    let mut off = 8; // `UFP1` magic + u32 version
    let mut last = off;
    while off < bytes.len() {
        last = off;
        let len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        off += 8 + len;
    }
    let len = u32::from_le_bytes(bytes[last..last + 4].try_into().unwrap()) as usize;
    bytes[last + 4..last + 4 + len].fill(b'{');
    let crc = crc32fast::hash(&bytes[last..last + 4 + len]);
    bytes[last + 4 + len..last + 8 + len].copy_from_slice(&crc.to_le_bytes());
    fs::write(&payloads, &bytes).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    let check = rep
        .checks
        .iter()
        .find(|c| c.file.ends_with("payloads.bin"))
        .unwrap();
    assert_eq!(check.status, CheckStatus::Corrupt);
    assert!(check.detail.contains("corrupt JSON"), "{}", check.detail);

    // Error messages are capped while the total keeps counting.
    let state: serde_json::Value =
        serde_json::from_slice(&fs::read(gen.join("store_state.json")).unwrap()).unwrap();
    let spans: Vec<Option<ultrafine_vec::PayloadSpan>> =
        serde_json::from_value(state["payload_spans"].clone()).unwrap();
    let disk = ultrafine_vec::payload::PayloadStore::open_disk(&payloads, spans).unwrap();
    let (checked, errors, total) = disk.verify_disk_frames(0);
    assert_eq!((checked, errors.len(), total), (CHECKPOINTED, 0, 1));
    drop(disk);

    // Filtered strict list hits the damaged payload while evaluating an unindexed predicate.
    let store = VerifiedStore::load(tmp.path(), false, false).unwrap();
    let f = ultrafine_vec::FilterExpr::from_json(r#"{"op":"gte","key":"k","value":0}"#).unwrap();
    assert!(store.try_list(Some(&f), None).is_err());
    assert_eq!(store.try_list(Some(&f), Some(0)).unwrap().len(), 0);
    drop(store);
    fs::write(&payloads, &pristine).unwrap();
    let store = VerifiedStore::load(tmp.path(), false, false).unwrap();
    assert_eq!(store.try_list(Some(&f), Some(2)).unwrap().len(), 2);
    assert_eq!(
        store.try_list(Some(&f), None).unwrap().len(),
        CHECKPOINTED + WAL_TAIL
    );
    drop(store);

    // A generation missing store_state.json reports Missing, not Corrupt.
    fs::remove_file(gen.join("store_state.json")).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "store_state.json"), CheckStatus::Missing);

    // In-memory payload stores have no frames on disk.
    let mem = ultrafine_vec::payload::PayloadStore::new_memory();
    assert_eq!(mem.verify_disk_frames(4), (0, Vec::new(), 0));
}

#[test]
fn verify_dimensionless_empty_store() {
    let tmp = TempDir::new().unwrap();
    let store =
        VerifiedStore::open_or_create("e", tmp.path(), None, Metric::Cosine, true, false).unwrap();
    store.close().unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert!(rep.checks.iter().all(|c| !c.file.ends_with("index.ufv")));
}
