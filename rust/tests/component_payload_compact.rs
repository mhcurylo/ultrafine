//! Component, failure-injection, and property tests for v0.3.0 PR 2:
//! - Disk-backed `payloads.bin` (`UFP1` CRC32-framed) + Top-k-only deserialization
//! - Streaming compaction (`compact_streaming_to_dir` & `compact_in_memory`) + `auto_compact_tombstone_ratio`
//! - Fast-path `allowed_ids` / `allowed_doc_ids` candidate resolution + brute-force `proptest`

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use proptest::prelude::*;
use serde_json::{json, Value};
use tempfile::TempDir;
use ultrafine_vec::payload::{PayloadSpan, PayloadStore, PAYLOAD_HEADER_LEN};
use ultrafine_vec::{
    FilterExpr, FsyncPolicy, Metric, SearchOptions, StoreConfig, StoreError, UpsertRecord,
    VerifiedStore,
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
fn component_disk_backed_payloads_lifecycle_and_generation_streaming() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("disk_payload_store");

    // 1. In-memory store is memory-backed; persisted store is disk-backed after checkpoint
    let mem_only =
        VerifiedStore::new("mem", Some(384), Metric::Cosine, None, false, false).unwrap();
    assert!(!mem_only.is_payload_disk_backed());

    let store =
        VerifiedStore::open_or_create("rag", &dir, Some(384), Metric::Cosine, true, true).unwrap();
    assert!(store.is_payload_disk_backed());

    let big_body = "ultrafine certified exact vector search payload chunk ".repeat(64);
    let recs: Vec<UpsertRecord> = (0..20)
        .map(|i| UpsertRecord {
            id: Some(format!("doc_{i:02}")),
            doc_id: Some(format!("parent_{}", i / 3)),
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: json!({
                "idx": i,
                "tenant": if i % 2 == 0 { "acme" } else { "beta" },
                "text": format!("chunk_{i:02}: {big_body}"),
            }),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();
    store.checkpoint().unwrap();

    assert!(store.is_payload_disk_backed());
    let gen_cur = dir.join(format!("gen_{:06}", store.gen_id()));
    assert!(gen_cur.join("payloads.bin").exists());
    let state_text = fs::read_to_string(gen_cur.join("store_state.json")).unwrap();
    assert!(!state_text.contains("ultrafine certified exact vector search payload chunk"));
    assert!(state_text.contains("payload_spans"));

    // 2. Mutate on top of DiskBacked (delta payload update, new upsert, overwrite, delete) then checkpoint gen 2
    assert!(store
        .update(
            "doc_00",
            None,
            Some(json!({"idx": 0, "tenant": "acme", "text": "patched_00"}))
        )
        .unwrap());
    store
        .upsert(vec![UpsertRecord {
            id: Some("doc_20".into()),
            doc_id: Some("parent_x".into()),
            vector: docs[20 * 384..21 * 384].to_vec(),
            payload: json!({"idx": 20, "tenant": "acme", "text": "delta_new_20"}),
            sparse: None,
        }])
        .unwrap();
    assert_eq!(
        store.delete(&["doc_01".into(), "doc_02".into()]).unwrap(),
        2
    );

    // Search + MMR + try_get + get_many + list work across DiskBacked base + delta
    assert_eq!(
        store.try_get("doc_00").unwrap().unwrap().payload["text"],
        "patched_00"
    );
    assert_eq!(
        store.try_get("doc_20").unwrap().unwrap().payload["text"],
        "delta_new_20"
    );
    assert!(store.try_get("doc_01").unwrap().is_none());
    assert_eq!(store.get_many(&["doc_00".into(), "doc_03".into()]).len(), 2);
    assert_eq!(store.list(None, Some(5)).len(), 5);

    let res = store
        .search(
            &queries[..384],
            &SearchOptions {
                k: 4,
                filter: Some(FilterExpr::Eq {
                    key: "tenant".into(),
                    value: json!("acme"),
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res.hits.len(), 4);
    assert!(res.hits.iter().all(|h| h.payload["tenant"] == "acme"));

    let mmr = store
        .search_mmr(
            &queries[..384],
            4,
            0.5,
            &SearchOptions {
                k: 3,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(mmr.hits.len(), 3);

    // Checkpoint gen 2 -> gen 3 (streams untouched base frames raw without re-parse + drops tombstones)
    store.checkpoint().unwrap();
    assert_eq!(store.gen_id(), 3);
    assert!(store.is_payload_disk_backed());
    store.close().unwrap();
    drop(store);

    let reloaded = VerifiedStore::load(&dir, true, true).unwrap();
    assert_eq!(reloaded.len(), 19);
    assert_eq!(
        reloaded.try_get("doc_00").unwrap().unwrap().payload["text"],
        "patched_00"
    );
    assert_eq!(
        reloaded.try_get("doc_20").unwrap().unwrap().payload["text"],
        "delta_new_20"
    );
    assert!(reloaded.try_get("doc_04").unwrap().unwrap().payload["text"]
        .as_str()
        .unwrap()
        .starts_with("chunk_04:"));
}

#[test]
fn component_payload_corruption_failures_caught() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let tmp = TempDir::new().unwrap();
    let base = tmp.path().join("base");

    let store =
        VerifiedStore::open_or_create("p_err", &base, Some(384), Metric::Cosine, true, false)
            .unwrap();
    store
        .upsert(vec![UpsertRecord {
            id: Some("k0".into()),
            doc_id: None,
            vector: docs[..384].to_vec(),
            payload: json!({"msg": "hello_world"}),
            sparse: None,
        }])
        .unwrap();
    store.checkpoint().unwrap();
    let gen_name = format!("gen_{:06}", store.gen_id());
    store.close().unwrap();
    drop(store);

    let pbin = base.join(format!("{gen_name}/payloads.bin"));
    let orig_bytes = fs::read(&pbin).unwrap();

    // 1. Corrupt payload byte -> CRC32 mismatch caught on try_get and search
    let crc_dir = tmp.path().join("crc_bad");
    copy_dir_all(&base, &crc_dir);
    let mut bad_crc = orig_bytes.clone();
    bad_crc[PAYLOAD_HEADER_LEN as usize + 6] ^= 0xFF;
    fs::write(crc_dir.join(format!("{gen_name}/payloads.bin")), &bad_crc).unwrap();
    let s_crc = VerifiedStore::load(&crc_dir, false, false).unwrap();
    assert!(matches!(
        s_crc.try_get("k0"),
        Err(StoreError::CorruptIndex(_))
    ));
    assert!(matches!(
        s_crc.search(&docs[..384], &SearchOptions::default()),
        Err(StoreError::CorruptIndex(_))
    ));
    s_crc.close().unwrap();

    // 2. Truncated header / bad magic / bad version / out-of-bounds span / length mismatch
    for bad_hdr in [
        &orig_bytes[..4][..],
        b"BAD1\x01\x00\x00\x00",
        b"UFP1\x02\x00\x00\x00",
    ] {
        let d = tmp.path().join("hdr_err");
        let _ = fs::remove_dir_all(&d);
        copy_dir_all(&base, &d);
        fs::write(d.join(format!("{gen_name}/payloads.bin")), bad_hdr).unwrap();
        assert!(matches!(
            VerifiedStore::load(&d, false, false),
            Err(StoreError::CorruptIndex(_))
        ));
    }

    let trunc_body = tmp.path().join("trunc_body");
    copy_dir_all(&base, &trunc_body);
    fs::write(
        trunc_body.join(format!("{gen_name}/payloads.bin")),
        &orig_bytes[..orig_bytes.len() - 2],
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&trunc_body, false, false),
        Err(StoreError::CorruptIndex(_))
    ));

    // Span len mismatch with stored frame u32 len
    let len_mis = tmp.path().join("len_mis");
    copy_dir_all(&base, &len_mis);
    let mut bad_len = orig_bytes.clone();
    bad_len[PAYLOAD_HEADER_LEN as usize] ^= 1;
    fs::write(len_mis.join(format!("{gen_name}/payloads.bin")), &bad_len).unwrap();
    let s_lm = VerifiedStore::load(&len_mis, false, false).unwrap();
    assert!(matches!(
        s_lm.try_get("k0"),
        Err(StoreError::CorruptIndex(_))
    ));
    s_lm.close().unwrap();

    // 3. Valid CRC32 frame containing invalid JSON bytes -> CorruptIndex on try_get
    let json_dir = tmp.path().join("bad_json_frame");
    copy_dir_all(&base, &json_dir);
    let mut crafted = Vec::new();
    crafted.extend_from_slice(b"UFP1");
    crafted.extend_from_slice(&1u32.to_le_bytes());
    let raw_bad = b"{invalid_json";
    let mut fpart = (raw_bad.len() as u32).to_le_bytes().to_vec();
    fpart.extend_from_slice(raw_bad);
    let crc = crc32fast::hash(&fpart);
    crafted.extend_from_slice(&fpart);
    crafted.extend_from_slice(&crc.to_le_bytes());
    let mut spans_file: Value = serde_json::from_slice(
        &fs::read(json_dir.join(format!("{gen_name}/store_state.json"))).unwrap(),
    )
    .unwrap();
    spans_file["payload_spans"][0]["len"] = json!(raw_bad.len());
    fs::write(
        json_dir.join(format!("{gen_name}/store_state.json")),
        serde_json::to_vec(&spans_file).unwrap(),
    )
    .unwrap();
    fs::write(json_dir.join(format!("{gen_name}/payloads.bin")), &crafted).unwrap();
    let s_badj = VerifiedStore::load(&json_dir, false, false).unwrap();
    assert!(matches!(
        s_badj.try_get("k0"),
        Err(StoreError::CorruptIndex(_))
    ));
    s_badj.close().unwrap();

    // 4. store_state.json payload_spans length mismatch -> CorruptIndex
    let span_mis = tmp.path().join("span_mis");
    copy_dir_all(&base, &span_mis);
    spans_file["payload_spans"] = json!([]);
    fs::write(
        span_mis.join(format!("{gen_name}/store_state.json")),
        serde_json::to_vec(&spans_file).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&span_mis, false, false),
        Err(StoreError::CorruptIndex(_))
    ));

    // 5. PayloadStore::open_disk with None span in live slot -> writes null cleanly on write_generation
    let mut ps = PayloadStore::open_disk(&pbin, vec![None]).unwrap();
    assert_eq!(ps.read_value(0).unwrap(), Value::Null);
    let out_p = tmp.path().join("null_out.bin");
    let out_spans = ps.write_generation(&[Some(0)], &out_p).unwrap();
    assert_eq!(out_spans.len(), 1);
    ps.clear();
    assert!(!ps.is_disk_backed());
    let _ = PayloadSpan { offset: 8, len: 0 };
}

#[test]
fn component_streaming_compaction_and_auto_compact_threshold() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();

    // 1. Invalid auto_compact_tombstone_ratio rejected
    for bad in [0.0, -0.2, 1.01, f64::NAN, f64::INFINITY] {
        let cfg = StoreConfig::default().with_auto_compact(bad);
        assert!(matches!(
            VerifiedStore::new_with_config("bad", None, Metric::Cosine, None, false, false, cfg),
            Err(StoreError::InvalidParameter(_))
        ));
    }

    // 2. Streaming compaction across mmap=true, mmap=false persisted, and pure in-memory stores
    for &(use_mmap, persist) in &[(true, true), (false, true), (false, false)] {
        let dir = tmp.path().join(format!("compact_{use_mmap}_{persist}"));
        let persist_dir = persist.then_some(dir.clone());
        let store = if persist {
            VerifiedStore::open_or_create("cmp", &dir, Some(384), Metric::Cosine, true, use_mmap)
                .unwrap()
        } else {
            VerifiedStore::new("cmp", Some(384), Metric::Cosine, persist_dir, false, false).unwrap()
        };

        let recs: Vec<UpsertRecord> = (0..30)
            .map(|i| UpsertRecord {
                id: Some(format!("id_{i:02}")),
                doc_id: Some(format!("p_{}", i / 3)),
                vector: docs[i * 384..(i + 1) * 384].to_vec(),
                payload: json!({"i": i, "keep": i >= 10}),
                sparse: None,
            })
            .collect();
        store.upsert(recs).unwrap();
        // Overwrite 5 records and delete 10 records to create tombstones + MmapPlusDelta
        for i in 10..15 {
            store
                .upsert(vec![UpsertRecord {
                    id: Some(format!("id_{i:02}")),
                    doc_id: Some(format!("p_{}", i / 3)),
                    vector: docs[(i + 20) * 384..(i + 21) * 384].to_vec(),
                    payload: json!({"i": i, "keep": true, "overwritten": true}),
                    sparse: None,
                }])
                .unwrap();
        }
        let del_ids: Vec<String> = (0..10).map(|i| format!("id_{i:02}")).collect();
        store.delete(&del_ids).unwrap();

        let pre_hits = store
            .search(
                &queries[..384],
                &SearchOptions {
                    k: 8,
                    ordered: true,
                    ..Default::default()
                },
            )
            .unwrap();

        store.compact().unwrap();
        assert_eq!(store.info().tombstones, 0);
        assert_eq!(store.len(), 20);
        if persist {
            assert!(store.is_payload_disk_backed());
            assert_eq!(store.info().is_mmap, use_mmap);
        }

        let post_hits = store
            .search(
                &queries[..384],
                &SearchOptions {
                    k: 8,
                    ordered: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(pre_hits.hits, post_hits.hits);

        if persist {
            store.close().unwrap();
            drop(store);
            let reloaded = VerifiedStore::load(&dir, use_mmap, true).unwrap();
            let rel_hits = reloaded
                .search(
                    &queries[..384],
                    &SearchOptions {
                        k: 8,
                        ordered: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(post_hits.hits, rel_hits.hits);
        }
    }

    // 3. Auto-compaction trigger when tombstone ratio >= 0.25
    let auto_dir = tmp.path().join("auto_compact");
    let cfg = StoreConfig::default()
        .with_fsync_policy(FsyncPolicy::None)
        .with_auto_compact(0.25);
    let auto_store = VerifiedStore::open_or_create_with_config(
        "auto_cmp",
        &auto_dir,
        Some(384),
        Metric::Cosine,
        true,
        true,
        cfg,
    )
    .unwrap();
    let recs: Vec<UpsertRecord> = (0..8)
        .map(|i| UpsertRecord {
            id: Some(format!("a_{i}")),
            doc_id: None,
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: json!({"i": i}),
            sparse: None,
        })
        .collect();
    auto_store.upsert(recs).unwrap();
    assert_eq!(auto_store.gen_id(), 1);
    // 1 / 8 = 0.125 < 0.25 -> no auto-compact yet
    auto_store.delete(&["a_0".into()]).unwrap();
    assert_eq!(auto_store.info().tombstones, 1);
    assert_eq!(auto_store.gen_id(), 1);
    // 2 / 8 = 0.25 >= 0.25 -> triggers streaming compaction automatically!
    auto_store.delete(&["a_1".into()]).unwrap();
    assert_eq!(auto_store.info().tombstones, 0);
    assert_eq!(auto_store.len(), 6);
    assert_eq!(auto_store.gen_id(), 2);
}

#[test]
fn component_fast_candidate_slots_allowed_ids_and_doc_ids() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("fast_slots");

    let store =
        VerifiedStore::open_or_create("fs", &dir, Some(384), Metric::Cosine, true, true).unwrap();
    let recs: Vec<UpsertRecord> = (0..16)
        .map(|i| UpsertRecord {
            id: Some(format!("s_{i:02}")),
            doc_id: Some(format!("doc_{}", i % 4)),
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: json!({"even": i % 2 == 0, "i": i}),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();
    store.checkpoint().unwrap();

    // allowed_ids with duplicates, missing IDs, + allowed_doc_ids + FilterExpr
    let res1 = store
        .search(
            &queries[..384],
            &SearchOptions {
                k: 10,
                allowed_ids: Some(vec![
                    "s_00".into(),
                    "s_00".into(),
                    "missing".into(),
                    "s_02".into(),
                    "s_04".into(),
                    "s_05".into(),
                ]),
                allowed_doc_ids: Some(vec!["doc_0".into(), "doc_2".into()]),
                filter: Some(FilterExpr::Eq {
                    key: "even".into(),
                    value: json!(true),
                }),
                ..Default::default()
            },
        )
        .unwrap();
    let ids1: HashSet<&str> = res1.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids1, HashSet::from(["s_00", "s_02", "s_04"]));

    // allowed_doc_ids only + FilterExpr
    let res2 = store
        .search(
            &queries[..384],
            &SearchOptions {
                k: 10,
                allowed_doc_ids: Some(vec!["doc_1".into(), "missing_doc".into()]),
                filter: Some(FilterExpr::Gte {
                    key: "i".into(),
                    value: json!(5),
                }),
                ..Default::default()
            },
        )
        .unwrap();
    let ids2: HashSet<&str> = res2.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids2, HashSet::from(["s_05", "s_09", "s_13"]));

    // allowed_doc_ids without FilterExpr
    let res3 = store
        .search(
            &queries[..384],
            &SearchOptions {
                k: 10,
                allowed_doc_ids: Some(vec!["doc_3".into()]),
                ..Default::default()
            },
        )
        .unwrap();
    let ids3: HashSet<&str> = res3.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids3, HashSet::from(["s_03", "s_07", "s_11", "s_15"]));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn prop_disk_backed_filtered_search_matches_bruteforce(
        mask_ids in prop::collection::vec(0usize..24, 0..12),
        allowed_docs in prop::collection::vec(0usize..5, 0..3),
        use_doc_filter in any::<bool>(),
        use_id_filter in any::<bool>(),
        use_json_filter in any::<bool>(),
        query_idx in 0usize..8,
        k in 1usize..6,
    ) {
        let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
        let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("prop_disk");

        let store = VerifiedStore::open_or_create("p", &dir, Some(384), Metric::Cosine, true, true).unwrap();
        let recs: Vec<UpsertRecord> = (0..20)
            .map(|i| UpsertRecord {
                id: Some(format!("id_{i:02}")),
                doc_id: Some(format!("grp_{}", i % 4)),
                vector: docs[i * 384..(i + 1) * 384].to_vec(),
                payload: json!({"bucket": i % 3, "i": i}),
                sparse: None,
            })
            .collect();
        store.upsert(recs).unwrap();
        store.checkpoint().unwrap();
        // Add delta mutations on top of DiskBacked base
        store.delete(&["id_01".into(), "id_07".into()]).unwrap();
        store.update("id_02", None, Some(json!({"bucket": 0, "i": 2}))).unwrap();

        let allowed_ids = use_id_filter.then(|| {
            mask_ids.iter().map(|i| format!("id_{i:02}")).collect::<Vec<_>>()
        });
        let allowed_doc_ids = use_doc_filter.then(|| {
            allowed_docs.iter().map(|d| format!("grp_{d}")).collect::<Vec<_>>()
        });
        let filter = use_json_filter.then(|| FilterExpr::Eq {
            key: "bucket".into(),
            value: json!(0),
        });

        let opts = SearchOptions {
            k,
            allowed_ids: allowed_ids.clone(),
            allowed_doc_ids: allowed_doc_ids.clone(),
            filter: filter.clone(),
            ordered: true,
            ..Default::default()
        };
        let got = store.search(&queries[query_idx * 384..(query_idx + 1) * 384], &opts).unwrap();

        // Ground truth: unfiltered search over all live records, then filter in test
        let all = store.search(
            &queries[query_idx * 384..(query_idx + 1) * 384],
            &SearchOptions { k: 100, ordered: true, ..Default::default() },
        ).unwrap();
        let id_set: Option<HashSet<String>> = allowed_ids.map(|v| v.into_iter().collect());
        let doc_set: Option<HashSet<String>> = allowed_doc_ids.map(|v| v.into_iter().collect());
        let expected: Vec<_> = all.hits.into_iter().filter(|h| {
            id_set.as_ref().is_none_or(|s| s.contains(&h.id))
                && doc_set.as_ref().is_none_or(|s| h.doc_id.as_ref().is_some_and(|d| s.contains(d)))
                && filter.as_ref().is_none_or(|f| f.matches(&h.payload))
        }).take(k).collect();

        prop_assert_eq!(got.hits, expected);
    }
}

fn copy_dir_all(src: &std::path::Path, dst: &std::path::Path) {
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
            copy_dir_all(&p, &out);
        } else {
            fs::copy(&p, &out).unwrap();
        }
    }
}
