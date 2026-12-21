//! Offline integrity scan (`VerifiedStore::verify` / `verify_dir`) and strict reads
//! (`try_list` / `try_get_many`) that surface payload corruption instead of masking it.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::wal::WAL_HEADER_LEN;
use ultrafine_vec::{
    CheckStatus, FieldIndexType, Metric, UltrafineError, UpsertRecord, VerifiedStore, VerifyReport,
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
    VerifiedStore::options()
        .name("s")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(dir)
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
        "store_state.bin",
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
fn damaged_wal_middle_frame_ends_the_log_and_torn_tail_too() {
    let tmp = build_store();
    let wal = wal_path(tmp.path());
    let pristine = fs::read(&wal).unwrap();

    // Byte 20 of the frame area sits inside the first (non-final) frame: the log ends before it.
    flip_byte(&wal, WAL_HEADER_LEN + 20);
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.wal_torn_tail, "{rep:#?}");
    assert_eq!(rep.wal_frames, 0);
    fs::write(&wal, &pristine).unwrap();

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
    let gen_path = gen_dir(tmp.path());

    let exact = gen_path.join("exact_i16.bin");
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

    fs::remove_file(gen_path.join("index.ufv")).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "index.ufv"), CheckStatus::Missing);
    assert!(!rep.is_ok());
}

#[test]
fn verify_dir_reports_on_stores_too_damaged_to_open() {
    let tmp = build_store();
    fs::write(gen_dir(tmp.path()).join("store_state.bin"), b"{not json").unwrap();
    assert!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(tmp.path())
            .is_err()
    );

    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "store_state.bin"), CheckStatus::Corrupt);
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
    let mem = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    assert!(matches!(
        mem.verify(),
        Err(UltrafineError::InvalidParameter(_))
    ));

    // A persisted store that never checkpointed has nothing to check yet.
    let tmp = TempDir::new().unwrap();
    let fresh = VerifiedStore::options()
        .name("f")
        .dim(DIM)
        .metric(Metric::Cosine)
        .durability(Durability::Manual)
        .mmap(false)
        .create(tmp.path())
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
    let store = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(tmp.path())
        .unwrap();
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

/// A write that would read a damaged disk payload (payload-index maintenance on delete)
/// fails before anything is logged or applied: the store stays usable and the record stays.
#[test]
fn write_over_a_damaged_payload_fails_before_logging() {
    let tmp = build_store();
    let store = open(tmp.path());
    store
        .create_payload_index("k", FieldIndexType::Integer)
        .unwrap();
    // Damage a disk frame under the open store (payloads are read with `pread`, not mapped).
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(tmp.path().join("manifest.json")).unwrap()).unwrap();
    let gen_name = format!("gen_{:06}", manifest["gen_id"].as_u64().unwrap());
    let payloads = tmp.path().join(gen_name).join("payloads.bin");
    let len = fs::read(&payloads).unwrap().len();
    flip_byte(&payloads, len - 6);
    let ids: Vec<String> = store.list(None, None).into_iter().map(|r| r.id).collect();
    let damaged = ids
        .iter()
        .find(|id| store.try_get(id).is_err())
        .unwrap()
        .clone();
    let n = store.len();
    assert!(matches!(
        store.delete(std::slice::from_ref(&damaged)),
        Err(UltrafineError::CorruptIndex(_))
    ));
    assert!(store.update(&damaged, Some(&vec_for(7)), None).is_err());
    assert_eq!(store.len(), n);
    store.upsert(vec![rec("after", 9)]).unwrap();
    store.close().unwrap();
    drop(store);
    flip_byte(&payloads, len - 6);
    let re = open(tmp.path());
    assert_eq!(re.len(), n + 1);
    assert!(re.try_get(&damaged).unwrap().is_some());
}

#[test]
fn verify_missing_wal_and_bad_payload_header() {
    let tmp = build_store();
    let gen_path = gen_dir(tmp.path());

    // Missing WAL file.
    let wal = wal_path(tmp.path());
    let wal_bytes = fs::read(&wal).unwrap();
    fs::remove_file(&wal).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "wal_"), CheckStatus::Missing, "{rep:#?}");
    fs::write(&wal, &wal_bytes).unwrap();

    // payloads.bin that cannot even be opened (truncated header).
    let payloads = gen_path.join("payloads.bin");
    fs::write(&payloads, b"UF").unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "payloads.bin"), CheckStatus::Corrupt);
    assert_eq!(rep.payload_frames_checked, 0);
}

#[test]
fn verify_catches_valid_crc_bad_json_missing_state_and_filtered_strict_reads() {
    let tmp = build_store();
    let gen_path = gen_dir(tmp.path());
    let payloads = gen_path.join("payloads.bin");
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
    let spans = ultrafine_vec::disk::state_file::read(&gen_path)
        .unwrap()
        .payload_spans;
    let disk = ultrafine_vec::payload::PayloadStore::open_disk(&payloads, spans).unwrap();
    let (checked, errors, total) = disk.verify_disk_frames(0);
    assert_eq!((checked, errors.len(), total), (CHECKPOINTED, 0, 1));
    drop(disk);

    // Filtered strict list hits the damaged payload while evaluating an unindexed predicate.
    let store = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(tmp.path())
        .unwrap();
    let f = ultrafine_vec::FilterExpr::from_json(r#"{"op":"gte","key":"k","value":0}"#).unwrap();
    assert!(store.try_list(Some(&f), None).is_err());
    assert_eq!(store.try_list(Some(&f), Some(0)).unwrap().len(), 0);
    drop(store);
    fs::write(&payloads, &pristine).unwrap();
    let store = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(tmp.path())
        .unwrap();
    assert_eq!(store.try_list(Some(&f), Some(2)).unwrap().len(), 2);
    assert_eq!(
        store.try_list(Some(&f), None).unwrap().len(),
        CHECKPOINTED + WAL_TAIL
    );
    drop(store);

    // A generation missing store_state.bin reports Missing, not Corrupt.
    fs::remove_file(gen_path.join("store_state.bin")).unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(status_of(&rep, "store_state.bin"), CheckStatus::Missing);

    // In-memory payload stores have no frames on disk.
    let mem = ultrafine_vec::payload::PayloadStore::new_memory();
    assert_eq!(mem.verify_disk_frames(4), (0, Vec::new(), 0));
}

#[test]
fn verify_dimensionless_empty_store() {
    let tmp = TempDir::new().unwrap();
    let store = VerifiedStore::options()
        .name("e")
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(tmp.path())
        .unwrap();
    store.close().unwrap();
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert!(rep.checks.iter().all(|c| !c.file.ends_with("index.ufv")));
}

#[test]
fn verify_dir_reports_index_slot_count_mismatch() {
    let tmp_a = build_store();
    let tmp_b = TempDir::new().unwrap();
    let store_b = open(tmp_b.path());
    store_b.upsert(vec![rec("only", 0)]).unwrap();
    store_b.checkpoint().unwrap();
    store_b.close().unwrap();

    let gen_a = gen_dir(tmp_a.path());
    let gen_b = gen_dir(tmp_b.path());
    fs::copy(gen_b.join("index.ufv"), gen_a.join("index.ufv")).unwrap();
    fs::copy(gen_b.join("exact_i16.bin"), gen_a.join("exact_i16.bin")).unwrap();

    let rep = VerifiedStore::verify_dir(tmp_a.path()).unwrap();
    assert!(!rep.is_ok(), "{rep:#?}");
    assert_eq!(status_of(&rep, "index.ufv"), CheckStatus::Corrupt);
    assert!(
        rep.checks
            .iter()
            .any(|c| c.file.ends_with("index.ufv") && c.detail.contains("store_state.bin has"))
    );
}

/// A WAL whose header is damaged is reported as corrupt (not missing, not a torn tail).
#[test]
fn damaged_wal_header_is_reported_corrupt() {
    let tmp = build_store();
    let wal = wal_path(tmp.path());
    flip_byte(&wal, 0);
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    let wal_name = wal.file_name().unwrap().to_str().unwrap();
    assert_eq!(status_of(&rep, wal_name), CheckStatus::Corrupt, "{rep:#?}");
}

/// `auto_persist` without a directory persists nothing: payload index changes succeed in
/// memory.
#[test]
fn auto_persist_without_a_directory_keeps_index_changes_in_memory() {
    let s = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    s.create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();
    assert!(s.drop_payload_index("tag").unwrap());
    assert!(s.verify().is_err());
}
