//! Component and crash-recovery property tests for v0.3.0 PR 1:
//! - Multi-process exclusive directory locking (`std::fs::File::try_lock`)
//! - Append-only binary WAL (`UFW1`), `crc32fast`, `FsyncPolicy`, auto-checkpointing
//! - Atomic `manifest.json` generation swap & mid-checkpoint crash recovery
//! - Crash-truncation `proptest` across arbitrary byte offsets

use crate::common;
use common::cases;
use common::ids::rid;

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;

use crate::common::wal_frame_crc;
use proptest::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::manifest::{read_manifest, wal_file_name};
use ultrafine_vec::disk::wal::{
    WAL_HEADER_LEN, WalOp, WalVector, WalWriter, replay_wal, replay_wal_with,
};
use ultrafine_vec::{
    FsyncPolicy, Metric, SearchOptions, SparseVector, UltrafineError, UpsertRecord, VerifiedStore,
    payload,
};

fn load_f32_fixture(filename: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(filename);
    let bytes = fs::read(&path).expect("fixture binary must exist");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn component_lock_contention_and_release() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("locked_store");

    let s1 = VerifiedStore::options()
        .name("s")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&dir)
        .unwrap();
    s1.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
            .with_id(rid("a"))
            .with_payload(payload!({"v": 1})),
    ])
    .unwrap();

    let err = match VerifiedStore::options().mmap(false).load(&dir) {
        Ok(_) => panic!("expected StoreLocked error"),
        Err(e) => e,
    };
    assert!(matches!(err, UltrafineError::StoreLocked { .. }));
    assert!(err.to_string().contains("already locked"));

    s1.close().unwrap();
    drop(s1);

    let s2 = VerifiedStore::options().mmap(false).load(&dir).unwrap();
    assert_eq!(s2.len(), 1);
    assert_eq!(s2.get(rid("a")).unwrap().unwrap().payload["v"], 1);
}

#[test]
fn component_wal_fsync_policies_auto_checkpoint_and_mid_crash_recovery() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("wal_ckpt_store");

    let cfg = VerifiedStore::options()
        .fsync_policy(FsyncPolicy::Batched {
            max_ops: 2,
            max_ms: None,
        })
        .wal_max_bytes(16 * 1024 * 1024)
        .wal_max_ops(3);
    let store = cfg
        .name("ckpt_test")
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    assert_eq!(store.gen_id(), 1);
    assert_eq!(store.last_seq(), 0);

    // 4 single-op writes: op 3 triggers checkpoint gen 1 -> gen 2, op 4 lands in wal_000002.bin
    for i in 0..4 {
        store
            .upsert(vec![
                UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                    .with_id(rid(format!("d{i}")))
                    .with_doc_id(format!("doc_{}", i / 2))
                    .with_payload(payload!({"i": i})),
            ])
            .unwrap();
    }
    assert_eq!(store.gen_id(), 2);
    assert_eq!(store.last_seq(), 4);
    assert!(!dir.join("gen_000001").exists());
    assert!(dir.join("gen_000002").exists());
    assert!(dir.join("wal_000002.bin").exists());

    assert!(
        store
            .update_payload(rid("d0"), payload!({"i": 99}))
            .unwrap()
    );
    store.flush().unwrap();
    store.close().unwrap();
    drop(store);

    // Simulate crash mid-checkpoint: orphaned manifest.json.tmp, gen_000003/, wal_000003.bin
    fs::write(dir.join("manifest.json.tmp"), b"{partial").unwrap();
    fs::write(dir.join(".manifest.json.tmp.999.0"), b"{partial").unwrap();
    fs::create_dir_all(dir.join("gen_000003")).unwrap();
    fs::write(dir.join("gen_000003/segment.bin"), b"{half").unwrap();
    fs::write(dir.join("wal_000003.bin"), b"UFW1").unwrap();

    // Reload with FsyncPolicy::None and verify recovery from gen_000002 + wal_000002.bin + orphan cleanup
    // wal_max_bytes = 128 forces byte-threshold rollover on next upsert
    let cfg_none = VerifiedStore::options()
        .fsync_policy(FsyncPolicy::None)
        .wal_max_bytes(128)
        .wal_max_ops(1000);
    let reloaded = cfg_none.load(&dir).unwrap();
    assert_eq!(reloaded.gen_id(), 2);
    assert_eq!(reloaded.len(), 4);
    assert_eq!(reloaded.get(rid("d0")).unwrap().unwrap().payload["i"], 99);
    assert!(!dir.join("manifest.json.tmp").exists());
    assert!(!dir.join("gen_000003").exists());
    assert!(!dir.join("wal_000003.bin").exists());

    reloaded
        .upsert(vec![
            UpsertRecord::<f64>::new(docs[4 * 384..5 * 384].iter().map(|&x| x as f64).collect())
                .with_id(rid("d4"))
                .with_payload(payload!({"i": 4})),
        ])
        .unwrap();
    assert_eq!(reloaded.gen_id(), 3);
    assert_eq!(reloaded.len(), 5);

    let res = reloaded
        .search(&queries[..384], &SearchOptions::default())
        .unwrap();
    assert_eq!(res.hits.len(), 5);

    reloaded.clear().unwrap();
    reloaded
        .upsert(vec![
            UpsertRecord::new(docs[..384].to_vec())
                .with_id(rid("post_clear"))
                .with_payload(payload!({"ok": true})),
        ])
        .unwrap();
    let export_dir = tmp.path().join("exported_snapshot");
    reloaded.save(&export_dir).unwrap();
    reloaded.save(&export_dir).unwrap(); // second save increments export gen 1 -> gen 2
    assert_eq!(read_manifest(&export_dir).unwrap().gen_id, 2);
    reloaded.close().unwrap();
    drop(reloaded);

    let exported = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&export_dir)
        .unwrap();
    assert_eq!(exported.len(), 1);
    assert!(exported.get(rid("post_clear")).unwrap().is_some());
}

#[test]
fn component_wal_replay_all_op_variants_and_in_memory_noops() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();

    // FsyncPolicy names + in-memory checkpoint/flush no-ops
    assert_eq!(
        "every_op".parse::<FsyncPolicy>().unwrap(),
        FsyncPolicy::EveryOp
    );
    assert_eq!(
        "batched:4".parse::<FsyncPolicy>().unwrap(),
        FsyncPolicy::Batched {
            max_ops: 4,
            max_ms: None
        }
    );
    assert_eq!("none".parse::<FsyncPolicy>().unwrap(), FsyncPolicy::None);
    let mem = VerifiedStore::options()
        .name("mem_noop")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    mem.checkpoint().unwrap();
    mem.flush().unwrap();
    mem.close().unwrap();

    // Replay all WalOp variants (Upsert F32, Upsert F64, Update vec+payload, Update payload, Delete by doc_id/filter, Clear)
    // directly from wal_000001.bin without auto-checkpoint rollover
    let dir = tmp.path().join("full_wal_replay");
    let store = VerifiedStore::options()
        .name("full_replay")
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(docs[..384].to_vec())
                .with_id(rid("f32_a"))
                .with_doc_id("grp_1")
                .with_payload(payload!({"tag": "keep", "n": 1})),
            UpsertRecord::new(docs[384..2 * 384].to_vec())
                .with_id(rid("f32_b"))
                .with_doc_id("grp_2")
                .with_payload(payload!({"tag": "drop_filter", "n": 2})),
        ])
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::<f64>::new(docs[2 * 384..3 * 384].iter().map(|&x| x as f64).collect())
                .with_id(rid("f64_c"))
                .with_doc_id("grp_3")
                .with_payload(payload!({"tag": "keep", "n": 3})),
        ])
        .unwrap();
    store
        .update(
            rid("f32_a"),
            &docs[3 * 384..4 * 384],
            payload!({"tag": "updated", "n": 10}),
        )
        .unwrap();
    store
        .update_payload(rid("f64_c"), payload!({"tag": "patched", "n": 30}))
        .unwrap();
    store.delete_by_doc_id("grp_2").unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(docs[4 * 384..5 * 384].to_vec())
                .with_id(rid("f32_d"))
                .with_payload(payload!({"tag": "drop_filter", "n": 4})),
        ])
        .unwrap();
    assert_eq!(
        store
            .delete_by_filter(&ultrafine_vec::FilterExpr::eq("tag", json!("drop_filter")))
            .unwrap(),
        1
    );
    store.close().unwrap();
    drop(store);

    let replayed = VerifiedStore::options().load(&dir).unwrap();
    assert_eq!(replayed.gen_id(), 1);
    assert_eq!(replayed.len(), 2);
    assert_eq!(
        replayed.get(rid("f32_a")).unwrap().unwrap().payload["tag"],
        "updated"
    );
    assert_eq!(
        replayed.get(rid("f64_c")).unwrap().unwrap().payload["tag"],
        "patched"
    );
    assert!(replayed.get(rid("f32_b")).unwrap().is_none());
    assert!(replayed.get(rid("f32_d")).unwrap().is_none());
    let hits = replayed
        .search(&queries[..384], &SearchOptions::default())
        .unwrap();
    assert_eq!(hits.hits.len(), 2);

    replayed.clear().unwrap();
    replayed.close().unwrap();
    drop(replayed);

    let cleared = VerifiedStore::options().load(&dir).unwrap();
    assert!(cleared.is_empty());
    assert_eq!(cleared.dim(), Some(384));
}

#[test]
fn component_wal_and_manifest_corruption_error_paths() {
    let tmp = TempDir::new().unwrap();

    assert!("batched:0".parse::<FsyncPolicy>().is_err());
    assert!("unknown".parse::<FsyncPolicy>().is_err());

    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(tmp.path().join("does_not_exist")),
        Err(UltrafineError::Io(_))
    ));
    let empty_dir = tmp.path().join("empty_dir");
    fs::create_dir_all(&empty_dir).unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&empty_dir),
        Err(UltrafineError::Io(_))
    ));

    // Create a valid store with 2 WAL frames for corruption injections
    let base_dir = tmp.path().join("base");
    let store = VerifiedStore::options()
        .name("corrupt_tests")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&base_dir)
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
                .with_id(rid("a"))
                .with_payload(payload!({"k": 1})),
            UpsertRecord::new(vec![0.0, 1.0, 0.0, 0.0])
                .with_id(rid("b"))
                .with_payload(payload!({"k": 2})),
        ])
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(vec![0.0, 0.0, 1.0, 0.0])
                .with_id(rid("c"))
                .with_payload(payload!({"k": 3})),
        ])
        .unwrap();
    store.close().unwrap();
    drop(store);

    let wal_bytes = fs::read(base_dir.join("wal_000001.bin")).unwrap();

    // Missing WAL file -> CorruptWal
    let missing_wal = tmp.path().join("missing_wal");
    copy_dir(&base_dir, &missing_wal);
    fs::remove_file(missing_wal.join("wal_000001.bin")).unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&missing_wal),
        Err(UltrafineError::CorruptWal(_))
    ));

    // Bad header magic / gen_id mismatch -> CorruptWal
    let bad_hdr = tmp.path().join("bad_hdr");
    copy_dir(&base_dir, &bad_hdr);
    let mut bytes_hdr = wal_bytes.clone();
    bytes_hdr[0] = b'X';
    fs::write(bad_hdr.join("wal_000001.bin"), &bytes_hdr).unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&bad_hdr),
        Err(UltrafineError::CorruptWal(_))
    ));

    // Shorter than a header
    let trunc_hdr_bad = tmp.path().join("trunc_hdr_bad");
    copy_dir(&base_dir, &trunc_hdr_bad);
    fs::write(trunc_hdr_bad.join("wal_000001.bin"), b"BAD").unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&trunc_hdr_bad),
        Err(UltrafineError::CorruptWal(_))
    ));

    // A CRC32 mismatch in the first frame ends the log there, although valid frames follow:
    // nothing is replayed and the file is cut back to its header.
    let non_tail_crc = tmp.path().join("non_tail_crc");
    copy_dir(&base_dir, &non_tail_crc);
    let mut bytes_mid = wal_bytes.clone();
    let frame1_len = u32::from_le_bytes(
        bytes_mid[WAL_HEADER_LEN..WAL_HEADER_LEN + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    bytes_mid[WAL_HEADER_LEN + 9] ^= 0xFF; // flip byte in frame 1 (non-tail)
    fs::write(non_tail_crc.join("wal_000001.bin"), &bytes_mid).unwrap();
    let s_mid = VerifiedStore::options()
        .mmap(false)
        .load(&non_tail_crc)
        .unwrap();
    assert_eq!(s_mid.len(), 0);
    s_mid.close().unwrap();
    assert_eq!(
        fs::metadata(non_tail_crc.join("wal_000001.bin"))
            .unwrap()
            .len(),
        WAL_HEADER_LEN as u64
    );

    let tail_crc = tmp.path().join("tail_crc");
    copy_dir(&base_dir, &tail_crc);
    let mut bytes_tail = wal_bytes.clone();
    let last_idx = bytes_tail.len() - 1;
    bytes_tail[last_idx] ^= 0xFF;
    fs::write(tail_crc.join("wal_000001.bin"), &bytes_tail).unwrap();
    let s_tail = VerifiedStore::options()
        .mmap(false)
        .load(&tail_crc)
        .unwrap();
    assert_eq!(s_tail.len(), 2);
    s_tail.close().unwrap();

    // Deterministic mid-body_len (rem < 4) and mid-frame (rem < frame_len) tail truncations
    let trunc_len = tmp.path().join("trunc_len");
    copy_dir(&base_dir, &trunc_len);
    fs::write(
        trunc_len.join("wal_000001.bin"),
        &wal_bytes[..WAL_HEADER_LEN + 2],
    )
    .unwrap();
    let s_tl = VerifiedStore::options()
        .mmap(false)
        .load(&trunc_len)
        .unwrap();
    assert_eq!(s_tl.len(), 0);
    s_tl.close().unwrap();

    let trunc_mid = tmp.path().join("trunc_mid_frame");
    copy_dir(&base_dir, &trunc_mid);
    fs::write(
        trunc_mid.join("wal_000001.bin"),
        &wal_bytes[..wal_bytes.len() - 6],
    )
    .unwrap();
    let s_tm = VerifiedStore::options()
        .mmap(false)
        .load(&trunc_mid)
        .unwrap();
    assert_eq!(s_tm.len(), 2);
    s_tm.close().unwrap();

    // An impossible body_len (< 9, as in a zero-filled tail) ends the log.
    let bad_blen = tmp.path().join("bad_blen");
    copy_dir(&base_dir, &bad_blen);
    let mut bytes_blen = wal_bytes[..WAL_HEADER_LEN].to_vec();
    bytes_blen.extend_from_slice(&4u32.to_le_bytes());
    bytes_blen.extend_from_slice(&[0u8; 8]);
    fs::write(bad_blen.join("wal_000001.bin"), &bytes_blen).unwrap();
    let s_blen = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&bad_blen)
        .unwrap();
    assert_eq!(s_blen.len(), 0);
    drop(s_blen);
    let mut zero_tail = wal_bytes.clone();
    zero_tail.extend_from_slice(&[0u8; 512]);
    fs::write(bad_blen.join("wal_000001.bin"), &zero_tail).unwrap();
    let s_zero = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&bad_blen)
        .unwrap();
    assert_eq!(s_zero.len(), 3);
    drop(s_zero);

    // Craft frame with valid CRC but invalid seq (seq == 0 <= base_last_seq), unknown op_tag, and bad JSON
    let craft_dir = tmp.path().join("craft");
    copy_dir(&base_dir, &craft_dir);
    let mut bad_seq_frame = Vec::new();
    let body_bad_seq: Vec<u8> = [vec![4u8], vec![0u8; 16]].concat();
    bad_seq_frame.extend_from_slice(&(body_bad_seq.len() as u32).to_le_bytes());
    bad_seq_frame.extend_from_slice(&body_bad_seq);
    let crc = wal_frame_crc(&wal_bytes, &bad_seq_frame);
    bad_seq_frame.extend_from_slice(&crc.to_le_bytes());
    let mut f = wal_bytes[..WAL_HEADER_LEN].to_vec();
    f.extend_from_slice(&bad_seq_frame);
    fs::write(craft_dir.join("wal_000001.bin"), &f).unwrap();
    assert!(matches!(
        replay_wal(&craft_dir.join("wal_000001.bin"), 1, 0),
        Err(UltrafineError::CorruptWal(_))
    ));

    // Unknown op_tag with valid CRC and seq=1
    let mut bad_tag = Vec::new();
    let body_bad_tag: Vec<u8> = [vec![99u8], 1u64.to_le_bytes().to_vec(), vec![0u8; 8]].concat();
    bad_tag.extend_from_slice(&(body_bad_tag.len() as u32).to_le_bytes());
    bad_tag.extend_from_slice(&body_bad_tag);
    let crc = wal_frame_crc(&wal_bytes, &bad_tag);
    bad_tag.extend_from_slice(&crc.to_le_bytes());
    let mut f2 = wal_bytes[..WAL_HEADER_LEN].to_vec();
    f2.extend_from_slice(&bad_tag);
    fs::write(craft_dir.join("wal_000001.bin"), &f2).unwrap();
    assert!(matches!(
        replay_wal(&craft_dir.join("wal_000001.bin"), 1, 0),
        Err(UltrafineError::CorruptWal(_))
    ));

    // Trailing bytes on Clear frame (op_tag=4 with extra byte) -> CorruptWal
    let mut bad_clear = Vec::new();
    let mut body_clear = vec![4u8];
    body_clear.extend_from_slice(&1u64.to_le_bytes());
    body_clear.extend_from_slice(&0u64.to_le_bytes());
    body_clear.push(0xAA);
    bad_clear.extend_from_slice(&(body_clear.len() as u32).to_le_bytes());
    bad_clear.extend_from_slice(&body_clear);
    let crc = wal_frame_crc(&wal_bytes, &bad_clear);
    bad_clear.extend_from_slice(&crc.to_le_bytes());
    let mut f3 = wal_bytes[..WAL_HEADER_LEN].to_vec();
    f3.extend_from_slice(&bad_clear);
    fs::write(craft_dir.join("wal_000001.bin"), &f3).unwrap();
    assert!(matches!(
        replay_wal(&craft_dir.join("wal_000001.bin"), 1, 0),
        Err(UltrafineError::CorruptWal(_))
    ));

    // Malformed valid-CRC frames testing Cursor bounds, UTF-8, flags, vec_kind, JSON, and dim mismatch
    let hdr = &wal_bytes[..WAL_HEADER_LEN];
    let craft_wal = |tag: u8, seq: u64, payload: &[u8]| -> Vec<u8> {
        let mut body = Vec::with_capacity(17 + payload.len());
        body.push(tag | 0x80); // a one-frame call
        body.extend_from_slice(&seq.to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes()); // durable_seq
        body.extend_from_slice(payload);
        let mut out = hdr.to_vec();
        let mut frame = Vec::with_capacity(4 + body.len() + 4);
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&body);
        let crc = wal_frame_crc(&wal_bytes, &frame);
        frame.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&frame);
        out
    };
    let len_bytes = |b: &[u8]| -> Vec<u8> {
        let mut v = (b.len() as u32).to_le_bytes().to_vec();
        v.extend_from_slice(b);
        v
    };

    let id = id_bytes("a");
    // An upsert of `dim` zero codes, norm 1 and `payload`, up to the sparse count.
    let upsert = |doc: &[u8], dim: u32, payload: &[u8]| {
        [
            &id[..],
            doc,
            &dim.to_le_bytes(),
            &(1u64 << 20).to_le_bytes(),
            &vec![0u8; 2 * dim as usize],
            &len_bytes(payload),
        ]
        .concat()
    };
    let sparse = |dims: &[u32], ws: &[u16]| {
        let mut b = (dims.len() as u32).to_le_bytes().to_vec();
        b.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        b.extend(ws.iter().flat_map(|w| w.to_le_bytes()));
        b
    };
    let no_doc = [0u8];
    let cases: Vec<(&str, u8, Vec<u8>)> = vec![
        ("truncated", 2, id[..15].to_vec()),
        ("trailing", 2, [&id[..], &[0]].concat()),
        ("truncated", 3, [&id[..], &10u32.to_le_bytes()].concat()),
        ("doc_id flag 2", 1, upsert(&[2], 4, b"{}")),
        (
            "UTF-8",
            1,
            upsert(&[&[1u8][..], &len_bytes(&[0xFF, 0xFE])].concat(), 4, b"{}"),
        ),
        ("truncated", 1, upsert(&no_doc, 4, b"{}")),
        (
            "non-canonical sparse",
            1,
            [upsert(&no_doc, 4, b"{}"), sparse(&[5, 5], &[1, 1])].concat(),
        ),
        ("op_tag 9", 9, Vec::new()),
    ];
    let craft_path = craft_dir.join("wal_000001.bin");
    for (why, tag, payload) in cases {
        fs::write(&craft_path, craft_wal(tag, 1, &payload)).unwrap();
        match replay_wal(&craft_path, 1, 0) {
            Err(UltrafineError::CorruptWal(m)) => assert!(m.contains(why), "{m} !~ {why}"),
            other => panic!("{why}: {other:?}"),
        }
    }
    let good = [upsert(&no_doc, 4, b"{}"), sparse(&[5, 6], &[1, 1])].concat();
    fs::write(&craft_path, craft_wal(1, 1, &good)).unwrap();
    assert_eq!(replay_wal(&craft_path, 1, 0).unwrap().ops.len(), 1);

    // A frame that decodes but holds invalid payload JSON fails the load.
    let bad_json_dir = tmp.path().join("bad_wal_json");
    copy_dir(&base_dir, &bad_json_dir);
    for (tag, payload) in [
        (
            1,
            [upsert(&no_doc, 4, b"{bad_json"), sparse(&[], &[])].concat(),
        ),
        (3, [&id[..], &len_bytes(b"{bad_json")].concat()),
    ] {
        let wal = match tag {
            1 => craft_wal(tag, 1, &payload),
            // The record to patch comes from the store's own frames.
            _ => {
                let seq = replay_wal(&base_dir.join("wal_000001.bin"), 1, 0)
                    .unwrap()
                    .ops
                    .len() as u64
                    + 1;
                let frame = craft_wal(tag, seq, &payload);
                [&wal_bytes[..], &frame[WAL_HEADER_LEN..]].concat()
            }
        };
        fs::write(bad_json_dir.join("wal_000001.bin"), wal).unwrap();
        match (VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&bad_json_dir))
        .map(|_| ())
        {
            Err(UltrafineError::CorruptWal(m)) => {
                assert!(m.contains("JSON") || m.contains("json"), "tag {tag}: {m}");
            }
            other => panic!("tag {tag}: {other:?}"),
        }
    }

    // OP_UPSERT with wrong dim after checkpoint (store dim=4, WAL upsert dim=2) -> CorruptWal
    let ckpt_dir = tmp.path().join("ckpt_dim_mismatch");
    let cs = VerifiedStore::options()
        .name("dm")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&ckpt_dir)
        .unwrap();
    cs.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0]).with_id(rid("x")),
    ])
    .unwrap();
    cs.checkpoint().unwrap();
    cs.close().unwrap();
    drop(cs);

    let p_dim_bad = [upsert(&no_doc, 2, b"{}"), sparse(&[], &[])].concat();
    let mut wal_dm = wal_header_for(2);
    let mut frame_dm = Vec::new();
    let mut body_dm = vec![1u8 | 0x80];
    body_dm.extend_from_slice(&2u64.to_le_bytes());
    body_dm.extend_from_slice(&0u64.to_le_bytes());
    body_dm.extend_from_slice(&p_dim_bad);
    frame_dm.extend_from_slice(&(body_dm.len() as u32).to_le_bytes());
    frame_dm.extend_from_slice(&body_dm);
    let crc_dm = crc32fast::hash(&frame_dm);
    frame_dm.extend_from_slice(&crc_dm.to_le_bytes());
    wal_dm.extend_from_slice(&frame_dm);
    fs::write(ckpt_dir.join("wal_000002.bin"), &wal_dm).unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&ckpt_dir),
        Err(UltrafineError::CorruptWal(m)) if m.contains("dim")
    ));

    // Valid WAL Delete and UpdatePayload targeting missing IDs during replay (idempotent no-ops)
    let noop_dir = tmp.path().join("wal_noop_replay");
    let ns = VerifiedStore::options()
        .name("noop")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&noop_dir)
        .unwrap();
    ns.close().unwrap();
    drop(ns);
    let mut wal_noop = wal_header_for(1);
    let append_crafted = |dst: &mut Vec<u8>, tag: u8, seq: u64, payload: &[u8]| {
        let mut body = Vec::with_capacity(17 + payload.len());
        body.push(tag | 0x80); // a one-frame call
        body.extend_from_slice(&seq.to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes()); // durable_seq
        body.extend_from_slice(payload);
        let mut frame = Vec::with_capacity(4 + body.len() + 4);
        frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
        frame.extend_from_slice(&body);
        let crc = crc32fast::hash(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());
        dst.extend_from_slice(&frame);
    };
    append_crafted(&mut wal_noop, 2, 1, &id_bytes("ghost"));
    let mut upd_ghost = id_bytes("ghost").to_vec();
    upd_ghost.extend_from_slice(&len_bytes(b"{}"));
    append_crafted(&mut wal_noop, 3, 2, &upd_ghost);
    fs::write(noop_dir.join("wal_000001.bin"), &wal_noop).unwrap();
    let reloaded_noop = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&noop_dir)
        .unwrap();
    assert!(reloaded_noop.is_empty());

    // Corrupt manifest.json variants
    let bad_manifest = tmp.path().join("bad_manifest");
    copy_dir(&base_dir, &bad_manifest);
    fs::write(bad_manifest.join("manifest.json"), b"{bad").unwrap();
    assert!(matches!(
        read_manifest(&bad_manifest),
        Err(UltrafineError::CorruptIndex(_))
    ));
    let good: Value =
        serde_json::from_slice(&fs::read(base_dir.join("manifest.json")).unwrap()).unwrap();
    let read_edited = |edit: &dyn Fn(&mut serde_json::Map<String, Value>)| {
        let mut v = good.clone();
        edit(v.as_object_mut().unwrap());
        fs::write(
            bad_manifest.join("manifest.json"),
            serde_json::to_vec(&v).unwrap(),
        )
        .unwrap();
        read_manifest(&bad_manifest)
    };
    assert!(read_edited(&|_| ()).is_ok());
    assert!(matches!(
        read_edited(&|m| {
            m.insert("wal_file".into(), json!("wrong.bin"));
        }),
        Err(UltrafineError::CorruptIndex(_))
    ));
    // Every field is required, those that may be null included.
    for key in good.as_object().unwrap().keys() {
        assert!(
            matches!(
                read_edited(&|m| {
                    m.remove(key);
                }),
                Err(UltrafineError::CorruptIndex(_))
            ),
            "{key}"
        );
    }
    let _ = frame1_len;
}

#[test]
fn component_wal_append_batch_parity_and_empty_noop() {
    let tmp = TempDir::new().unwrap();
    let ops = vec![
        WalOp::Upsert {
            id: rid("a"),
            doc_id: Some("doc_a".into()),
            vec: WalVector {
                codes: vec![7000, 14000, -24500, 29750],
                norm_q20: 6 << 20,
            },
            payload_json: br#"{"k":1}"#.to_vec(),
            sparse: Some(SparseVector::new(vec![9, 2, 70000], vec![5, 1, 65535]).unwrap()),
        },
        WalOp::Upsert {
            id: rid("b"),
            doc_id: None,
            vec: WalVector {
                codes: vec![-32767, 0, 1, 2],
                norm_q20: 1,
            },
            payload_json: br#"{"k":2,"tag":"i16"}"#.to_vec(),
            sparse: None,
        },
        WalOp::UpdatePayload {
            id: rid("a"),
            payload_json: br#"{"k":99}"#.to_vec(),
        },
        WalOp::Delete { id: rid("b") },
        WalOp::Clear,
    ];

    for (n, policy) in [
        FsyncPolicy::EveryOp,
        FsyncPolicy::Batched {
            max_ops: 2,
            max_ms: None,
        },
        FsyncPolicy::None,
    ]
    .into_iter()
    .enumerate()
    {
        let p_seq = tmp.path().join(format!("wal_seq_{n}.bin"));
        let p_batch = tmp.path().join(format!("wal_batch_{n}.bin"));

        let mut w_seq = WalWriter::create_new(&p_seq, 7, 10, policy).unwrap();
        assert_eq!(w_seq.append_batch(&[]).unwrap(), 10);
        assert_eq!(w_seq.bytes_written(), WAL_HEADER_LEN as u64);
        assert_eq!(w_seq.ops_written(), 0);
        for op in &ops {
            w_seq.append(op).unwrap();
        }
        w_seq.flush().unwrap();

        let mut w_batch = WalWriter::create_new(&p_batch, 7, 10, policy).unwrap();
        assert_eq!(w_batch.append_batch(&[]).unwrap(), 10);
        assert_eq!(w_batch.bytes_written(), WAL_HEADER_LEN as u64);
        assert_eq!(w_batch.ops_written(), 0);
        let last_seq = w_batch.append_batch(&ops).unwrap();
        w_batch.flush().unwrap();

        assert_eq!(last_seq, 15);
        assert_eq!(w_batch.bytes_written(), w_seq.bytes_written());
        assert_eq!(w_batch.ops_written(), w_seq.ops_written());

        // Same frames except the call-end flag: one call vs five one-op calls.
        let bytes_seq = fs::read(&p_seq).unwrap();
        let bytes_batch = fs::read(&p_batch).unwrap();
        assert_eq!(bytes_batch.len(), bytes_seq.len());
        for (p, calls) in [
            (&p_seq, vec![true; 5]),
            (&p_batch, vec![false, false, false, false, true]),
        ] {
            let replayed = replay_wal(p, 7, 10).unwrap();
            assert_eq!(replayed.last_seq, 15);
            assert!(!replayed.truncated_tail);
            assert_eq!(replayed.ops, ops);
            assert_eq!(replayed.call_ends, calls);
        }

        // A torn last frame: one-op calls recover the first 4; the single 5-op call is
        // dropped whole (and the file is repaired back to the header).
        for (bytes, keep) in [(&bytes_seq, 4usize), (&bytes_batch, 0)] {
            let p_trunc = tmp.path().join("wal_trunc.bin");
            fs::write(&p_trunc, &bytes[..bytes.len() - 5]).unwrap();
            let replayed_trunc = replay_wal(&p_trunc, 7, 10).unwrap();
            assert!(replayed_trunc.truncated_tail);
            assert_eq!(replayed_trunc.last_seq, 10 + keep as u64);
            assert_eq!(replayed_trunc.ops, ops[..keep]);
            if keep == 0 {
                assert_eq!(fs::metadata(&p_trunc).unwrap().len(), WAL_HEADER_LEN as u64);
                // Read-only replay drops it too, without touching the file.
                fs::write(&p_trunc, &bytes[..bytes.len() - 5]).unwrap();
                let ro = replay_wal_with(&p_trunc, 7, 10, false).unwrap();
                assert!(ro.ops.is_empty() && ro.truncated_tail);
                assert_eq!(
                    fs::metadata(&p_trunc).unwrap().len(),
                    bytes.len() as u64 - 5
                );
            }
        }
    }
}

/// The id [`rid`] makes of `name`, as the WAL stores it.
fn id_bytes(name: &str) -> [u8; 16] {
    rid(name).as_uuid().unwrap().as_u128().to_le_bytes()
}

/// A version 3 header: the CRCs of the frames after it are unsalted.
fn wal_header_for(gen_id: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(16);
    h.extend_from_slice(b"UFW1");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&gen_id.to_le_bytes());
    h
}

fn copy_dir(src: &std::path::Path, dst: &std::path::Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == ".lock" {
            continue;
        }
        let p = entry.path();
        let out = dst.join(name);
        if p.is_dir() {
            copy_dir(&p, &out);
        } else {
            fs::copy(&p, &out).unwrap();
        }
    }
}

#[derive(Debug, Clone)]
enum PropAction {
    Upsert(usize, usize, i32), // id_idx, vec_idx, val
    UpdatePayload(usize, i32),
    Delete(usize),
    Clear,
    Checkpoint,
    Compact,
}

fn apply_ref(model: &mut BTreeMap<String, (usize, Value)>, act: &PropAction) {
    match *act {
        PropAction::Upsert(id_i, vec_i, v) => {
            model.insert(format!("k{id_i}"), (vec_i, json!({"v": v})));
        }
        PropAction::UpdatePayload(id_i, v) => {
            if let Some(entry) = model.get_mut(&format!("k{id_i}")) {
                entry.1 = json!({"v": v});
            }
        }
        PropAction::Delete(id_i) => {
            model.remove(&format!("k{id_i}"));
        }
        PropAction::Clear => model.clear(),
        PropAction::Checkpoint | PropAction::Compact => {}
    }
}

fn prop_action_strategy() -> impl Strategy<Value = PropAction> {
    prop_oneof![
        4 => (0usize..6, 0usize..16, -100i32..100).prop_map(|(i, v, x)| PropAction::Upsert(i, v, x)),
        2 => (0usize..6, -100i32..100).prop_map(|(i, x)| PropAction::UpdatePayload(i, x)),
        2 => (0usize..6).prop_map(PropAction::Delete),
        1 => Just(PropAction::Clear),
        1 => Just(PropAction::Checkpoint),
        1 => Just(PropAction::Compact),
    ]
}

proptest! {
    #![proptest_config(cases(32))]
    #[test]
    fn prop_wal_crash_truncation_recovers_exact_intact_prefix(
        actions in prop::collection::vec(prop_action_strategy(), 1..18),
        cut_num in 0usize..1000,
    ) {
        let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("prop_crash");

        let store = VerifiedStore::options().name("prop_wal").metric(Metric::Cosine).open_or_create(&dir)
        .unwrap();

        type ModelMap = BTreeMap<String, (usize, Value)>;
        type FrameLog = Vec<(usize, ModelMap)>;

        // Track frame byte end offsets and model snapshots per WAL generation
        let mut gen_snapshots: Vec<(u64, FrameLog)> = Vec::new();
        let mut model: ModelMap = BTreeMap::new();
        let mut cur_gen = store.gen_id();
        let mut cur_frames: FrameLog = vec![(WAL_HEADER_LEN, model.clone())];

        for act in &actions {
            match *act {
                PropAction::Upsert(id_i, vec_i, v) => {
                    store.upsert(vec![UpsertRecord::new(docs[vec_i * 384..(vec_i + 1) * 384].to_vec()).with_id(rid(format!("k{id_i}"))).with_payload(payload!({"v": v}))]).unwrap();
                }
                PropAction::UpdatePayload(id_i, v) => {
                    store.update_payload(rid(format!("k{id_i}")), payload!({"v": v})).unwrap();
                }
                PropAction::Delete(id_i) => {
                    store.delete(&[rid(format!("k{id_i}"))]).unwrap();
                }
                PropAction::Clear => store.clear().unwrap(),
                PropAction::Checkpoint => store.checkpoint().unwrap(),
                PropAction::Compact => store.compact().unwrap(),
            }
            apply_ref(&mut model, act);

            let new_gen = store.gen_id();
            if new_gen != cur_gen {
                gen_snapshots.push((cur_gen, std::mem::take(&mut cur_frames)));
                cur_gen = new_gen;
                cur_frames = vec![(WAL_HEADER_LEN, model.clone())];
            } else {
                let wal_len = fs::metadata(dir.join(wal_file_name(cur_gen))).unwrap().len() as usize;
                cur_frames.push((wal_len, model.clone()));
            }
        }
        let _ = gen_snapshots;
        store.close().unwrap();
        drop(store);

        let active_wal = dir.join(wal_file_name(cur_gen));
        let full_len = fs::metadata(&active_wal).unwrap().len() as usize;
        prop_assert!(full_len >= WAL_HEADER_LEN);
        let cut_at = WAL_HEADER_LEN + cut_num % (full_len - WAL_HEADER_LEN + 1);

        // Truncate active WAL at arbitrary byte offset `cut_at` after its header (mid-len, mid-payload, mid-crc)
        {
            let f = OpenOptions::new().write(true).open(&active_wal).unwrap();
            f.set_len(cut_at as u64).unwrap();
            f.sync_all().unwrap();
        }

        // Expected surviving state is the last frame whose end offset <= cut_at
        let expected = cur_frames
            .iter()
            .rev()
            .find(|(end_off, _)| *end_off <= cut_at)
            .map(|(_, m)| m.clone())
            .unwrap_or_else(|| cur_frames[0].1.clone());

        let recovered = VerifiedStore::options().load(&dir).unwrap();
        prop_assert_eq!(recovered.len(), expected.len());
        for (k, (_, val)) in &expected {
            let rec = recovered.get(rid(k)).unwrap();
            prop_assert!(rec.is_some(), "missing recovered key {}", k);
            prop_assert_eq!(&rec.unwrap().payload, val);
        }

        // Verify recovered store remains cleanly writable after crash truncation!
        recovered.upsert(vec![UpsertRecord::new(docs[..384].to_vec()).with_id(rid("after_crash")).with_payload(payload!({"v": 777}))]).unwrap();
        recovered.close().unwrap();
        drop(recovered);

        let reopened = VerifiedStore::options().durability(Durability::Manual).load(&dir).unwrap();
        prop_assert_eq!(reopened.len(), expected.len() + 1);
        prop_assert_eq!(reopened.get(rid("after_crash")).unwrap().unwrap().payload["v"].clone(), json!(777));
    }
}

/// A child forked by another thread shares the `.lock` description until its `exec`, so a
/// lock released just before a fork is briefly held by that child. Re-taking it right away
/// must still succeed (the grace retry); without it this failed ~1 in 130 cycles.
#[cfg(unix)]
#[test]
fn component_wal_relock_survives_concurrent_spawns() {
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use ultrafine_vec::disk::wal::DirLock;

    let tmp = TempDir::new().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let spawners: Vec<_> = (0..4)
        .map(|_| {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let child = Command::new("true")
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn()
                        .unwrap();
                    child.wait_with_output().unwrap();
                }
            })
        })
        .collect();
    let mut failures = 0;
    for _ in 0..3_000 {
        drop(DirLock::acquire(tmp.path()).unwrap());
        failures += usize::from(DirLock::acquire(tmp.path()).is_err());
    }
    stop.store(true, Ordering::Relaxed);
    for h in spawners {
        h.join().unwrap();
    }
    assert_eq!(failures, 0);
}

/// A writable open puts the log's calls into a new file and appends there: a file that an earlier
/// handle wrote to can hold pages whose sync failed. A log without a frame or tail is kept.
#[test]
fn component_wal_writable_open_appends_to_a_new_file() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let old = tmp.path().join("old");
    let put = |s: &VerifiedStore, id: &str| {
        s.upsert(vec![UpsertRecord::new(vec![1.0, 0.0]).with_id(rid(id))])
            .unwrap();
    };
    let s = VerifiedStore::options()
        .dim(2)
        .open_or_create(&dir)
        .unwrap();
    put(&s, "a");
    s.checkpoint().unwrap();
    s.close().unwrap();
    let wal = dir.join(read_manifest(&dir).unwrap().wal_file);

    // A second name keeps the replaced file.
    let keep_old = || {
        let _ = fs::remove_file(&old);
        fs::hard_link(&wal, &old).unwrap();
        fs::read(&old).unwrap()
    };
    let bytes = keep_old();
    assert_eq!(bytes.len(), WAL_HEADER_LEN);
    let s = VerifiedStore::options().load(&dir).unwrap();
    put(&s, "b");
    s.close().unwrap();
    assert_eq!(fs::read(&wal).unwrap(), fs::read(&old).unwrap(), "kept");

    let policies = [
        FsyncPolicy::EveryOp,
        FsyncPolicy::GroupCommit,
        FsyncPolicy::Batched {
            max_ops: 2,
            max_ms: None,
        },
        FsyncPolicy::None,
    ];
    for (i, policy) in policies.into_iter().enumerate() {
        for tail in [0, 9] {
            let valid = fs::metadata(&wal).unwrap().len() as usize;
            let mut f = OpenOptions::new().append(true).open(&wal).unwrap();
            f.write_all(&[0; 9][..tail]).unwrap();
            drop(f);
            let bytes = keep_old();
            // What a rewrite that a crash ended leaves.
            let unfinished = dir.join(format!(".{}.tmp", wal_file_name(2)));
            fs::write(&unfinished, b"half").unwrap();
            let s = VerifiedStore::options()
                .fsync_policy(policy)
                .load(&dir)
                .unwrap();
            assert_eq!(fs::read(&wal).unwrap(), bytes[..valid]);
            assert!(!unfinished.exists());
            put(&s, &format!("{i} {tail}"));
            s.close().unwrap();
            assert_eq!(fs::read(&old).unwrap(), bytes, "{policy:?}: the old file");
            assert!(fs::read(&wal).unwrap().starts_with(&bytes[..valid]));
        }
    }
    let s = VerifiedStore::options().load(&dir).unwrap();
    assert_eq!(s.len(), 2 + 2 * policies.len());
}

#[test]
fn component_wal_replay_rejects_bad_payload_json_and_dim_mismatch() {
    let tmp1 = TempDir::new().unwrap();
    let dir1 = tmp1.path().join("bad_json");
    let s1 = VerifiedStore::options()
        .name("s")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&dir1)
        .unwrap();
    s1.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0]).with_id(rid("ok")),
    ])
    .unwrap();
    s1.checkpoint().unwrap();
    s1.close().unwrap();

    let m1 = read_manifest(&dir1).unwrap();
    let mut w1 = WalWriter::open_existing(
        &dir1.join(&m1.wal_file),
        m1.last_seq,
        0,
        FsyncPolicy::EveryOp,
    )
    .unwrap();
    w1.append_batch(&[WalOp::Upsert {
        id: rid("bad"),
        doc_id: None,
        vec: WalVector {
            codes: vec![16384, 0, 0, 0],
            norm_q20: 1 << 20,
        },
        payload_json: b"{not json".to_vec(),
        sparse: None,
    }])
    .unwrap();
    drop(w1);
    assert!(matches!(
        VerifiedStore::options().mmap(false).durability(Durability::Manual).load(&dir1),
        Err(UltrafineError::CorruptWal(msg)) if msg.contains("invalid WAL payload JSON")
    ));

    let tmp2 = TempDir::new().unwrap();
    let dir2 = tmp2.path().join("wrong_dim");
    let s2 = VerifiedStore::options()
        .name("s")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&dir2)
        .unwrap();
    s2.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0]).with_id(rid("ok")),
    ])
    .unwrap();
    s2.checkpoint().unwrap();
    s2.close().unwrap();

    let m2 = read_manifest(&dir2).unwrap();
    let mut w2 = WalWriter::open_existing(
        &dir2.join(&m2.wal_file),
        m2.last_seq,
        0,
        FsyncPolicy::EveryOp,
    )
    .unwrap();
    w2.append_batch(&[WalOp::Upsert {
        id: rid("wrong_dim"),
        doc_id: None,
        vec: WalVector {
            codes: vec![16384, 0, 0, 0, 0],
            norm_q20: 1 << 20,
        },
        payload_json: b"{}".to_vec(),
        sparse: None,
    }])
    .unwrap();
    drop(w2);
    assert!(matches!(
        VerifiedStore::options().mmap(false).durability(Durability::Manual).load(&dir2),
        Err(UltrafineError::CorruptWal(msg)) if msg.contains("WAL upsert dim mismatch")
    ));
}

#[test]
fn component_fresh_wal_store_checkpoints_on_metadata_and_first_upsert() {
    let tmp1 = TempDir::new().unwrap();
    let dir1 = tmp1.path().join("fresh_meta");
    let s1 = VerifiedStore::options()
        .name("m")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .create(&dir1)
        .unwrap();
    s1.set_metadata(BTreeMap::from([("k".into(), "v".into())]))
        .unwrap();
    assert!(dir1.join("manifest.json").exists());
    s1.close().unwrap();
    let reloaded1 = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&dir1)
        .unwrap();
    assert_eq!(reloaded1.metadata().get("k").map(String::as_str), Some("v"));
    reloaded1.close().unwrap();

    let tmp2 = TempDir::new().unwrap();
    let dir2 = tmp2.path().join("fresh_upsert");
    let s2 = VerifiedStore::options()
        .name("m")
        .dim(4)
        .metric(Metric::Cosine)
        .mmap(false)
        .create(&dir2)
        .unwrap();
    s2.upsert(vec![
        UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0]).with_id(rid("a")),
    ])
    .unwrap();
    assert!(dir2.join("manifest.json").exists());
    s2.close().unwrap();
    let reloaded2 = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&dir2)
        .unwrap();
    assert_eq!(reloaded2.len(), 1);
    reloaded2.close().unwrap();
}

/// `replace_documents` is one write: a reopened store holds the new version of every document, or
/// the old version of every document when the crash cut the call's frames at any byte.
#[test]
fn replace_documents_is_atomic_across_a_crash() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("live");
    let rec = |id: u64, doc: &str, v: i64| {
        UpsertRecord::new(vec![1.0f32, id as f32])
            .with_id(id)
            .with_doc_id(doc)
            .with_payload(payload!({"v": v}))
    };
    let state = |s: &VerifiedStore| -> Vec<(u64, String, i64)> {
        let records = s.list(None, None).unwrap();
        let row = |r: &ultrafine_vec::StoredRecord| {
            let (id, v) = (r.id.as_u64().unwrap(), r.payload["v"].as_i64().unwrap());
            (id, r.doc_id.clone().unwrap(), v)
        };
        let mut rows: Vec<_> = records.iter().map(row).collect();
        rows.sort();
        rows
    };
    let store = VerifiedStore::options()
        .dim(2)
        .open_or_create(&dir)
        .unwrap();
    store
        .upsert(vec![
            rec(1, "a", 1),
            rec(2, "a", 1),
            rec(3, "a", 1),
            rec(4, "b", 1),
            rec(5, "c", 1),
        ])
        .unwrap();
    let wal = dir.join(wal_file_name(read_manifest(&dir).unwrap().gen_id));
    let old = (state(&store), fs::metadata(&wal).unwrap().len());

    // `a` shrinks to record 2 and gains 6, `b` loses its records, `c` is not named.
    let docs = ["a".to_string(), "b".to_string(), "a".to_string()];
    store
        .replace_documents(&docs, vec![rec(2, "a", 2), rec(6, "a", 2)])
        .unwrap();
    let new = (state(&store), fs::metadata(&wal).unwrap().len());
    let row = |id: u64, doc: &str, v: i64| (id, doc.to_string(), v);
    assert_eq!(new.0, [row(2, "a", 2), row(5, "c", 1), row(6, "a", 2)]);

    let bytes = fs::read(&wal).unwrap();
    drop(store);
    for cut in old.1..=new.1 {
        fs::write(&wal, &bytes[..cut as usize]).unwrap();
        let reopened = VerifiedStore::options().open_readonly(&dir).unwrap();
        let want = if cut == new.1 { &new.0 } else { &old.0 };
        assert_eq!(&state(&reopened), want, "cut at {cut}");
    }

    // No records: the documents are deleted. A refused record: nothing is.
    let store = VerifiedStore::options().load(&dir).unwrap();
    let wide = UpsertRecord::new(vec![1.0f32; 3]).with_id(9);
    store
        .replace_documents(&docs, vec![wide.with_doc_id("a")])
        .unwrap_err();
    // Neither a record of another document nor one of none.
    for stray in [rec(5, "c", 2), UpsertRecord::new(vec![1.0f32; 2])] {
        let err = store
            .replace_documents(&docs, vec![rec(2, "a", 3), stray])
            .unwrap_err();
        assert!(matches!(err, UltrafineError::InvalidParameter(_)), "{err}");
    }
    assert_eq!(state(&store), new.0);
    store.replace_documents::<f32>(&docs, Vec::new()).unwrap();
    assert_eq!(state(&store), [row(5, "c", 1)]);
}
