//! Component, failure-injection, and property tests for v0.3.0 PR 2:
//! - Disk-backed `payloads.bin` (`UFP1` CRC32-framed) + Top-k-only deserialization
//! - Streaming compaction (`compact_streaming_to_dir` & `compact_in_memory`) + `auto_compact_tombstone_ratio`
//! - Fast-path `allowed_ids` / `allowed_doc_ids` candidate resolution + brute-force `proptest`

#[path = "common/ids.rs"]
mod ids;
use ids::{IdName, rid, rids};

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use proptest::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::payload::{PAYLOAD_HEADER_LEN, PayloadSpan, PayloadStore};
use ultrafine_vec::{
    FilterExpr, FsyncPolicy, Metric, SearchOptions, StoreConfig, UltrafineError, UpsertRecord,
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

    // In-memory store is memory-backed; persisted store is disk-backed after checkpoint
    let mem_only = VerifiedStore::options()
        .name("mem")
        .dim(384)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    assert!(!mem_only.is_payload_disk_backed());

    let store = VerifiedStore::options()
        .name("rag")
        .dim(384)
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    assert!(store.is_payload_disk_backed());

    let big_body = "ultrafine certified exact vector search payload chunk ".repeat(64);
    let recs: Vec<UpsertRecord> = (0..20)
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("doc_{i:02}")))
                .with_doc_id(format!("parent_{}", i / 3))
                .with_payload(json!({
                    "idx": i,
                    "tenant": if i % 2 == 0 { "acme" } else { "beta" },
                    "text": format!("chunk_{i:02}: {big_body}"),
                }))
        })
        .collect();
    store.upsert(recs).unwrap();
    store.checkpoint().unwrap();

    assert!(store.is_payload_disk_backed());
    let gen_cur = dir.join(format!("gen_{:06}", store.gen_id()));
    assert!(gen_cur.join("payloads.bin").exists());
    // Payloads live in payloads.bin; the state file only points at them.
    let state_bytes = fs::read(gen_cur.join("segment.bin")).unwrap();
    let needle = b"ultrafine certified exact vector search payload chunk";
    assert!(!state_bytes.windows(needle.len()).any(|w| w == needle));
    let state = ultrafine_vec::disk::segment::read(&gen_cur).unwrap();
    assert!(state.payload_spans.iter().all(Option::is_some));

    // Mutate on top of DiskBacked (delta payload update, new upsert, overwrite, delete) then checkpoint gen 2
    assert!(
        store
            .replace_payload(
                rid("doc_00"),
                json!({"idx": 0, "tenant": "acme", "text": "patched_00"})
            )
            .unwrap()
    );
    store
        .upsert(vec![
            UpsertRecord::new(docs[20 * 384..21 * 384].to_vec())
                .with_id(rid("doc_20"))
                .with_doc_id("parent_x")
                .with_payload(json!({"idx": 20, "tenant": "acme", "text": "delta_new_20"})),
        ])
        .unwrap();
    assert_eq!(store.delete(&[rid("doc_01"), rid("doc_02")]).unwrap(), 2);

    assert_eq!(
        store.get(rid("doc_00")).unwrap().unwrap().payload["text"],
        "patched_00"
    );
    assert_eq!(
        store.get(rid("doc_20")).unwrap().unwrap().payload["text"],
        "delta_new_20"
    );
    assert!(store.get(rid("doc_01")).unwrap().is_none());
    assert_eq!(
        store
            .get_many(&[rid("doc_00"), rid("doc_03")])
            .unwrap()
            .len(),
        2
    );
    assert_eq!(store.list(None, Some(5)).unwrap().len(), 5);

    let res = store
        .search(
            &queries[..384],
            &SearchOptions::default()
                .with_k(4)
                .with_filter(FilterExpr::Eq {
                    key: "tenant".into(),
                    value: json!("acme"),
                }),
        )
        .unwrap();
    assert_eq!(res.hits.len(), 4);
    assert!(res.hits.iter().all(|h| h.payload["tenant"] == "acme"));

    let mmr = store
        .search_mmr(&queries[..384], 4, 0.5, &SearchOptions::default().with_k(3))
        .unwrap();
    assert_eq!(mmr.hits.len(), 3);

    // Checkpoint gen 2 -> gen 3 (streams untouched base frames raw without re-parse + drops tombstones)
    store.checkpoint().unwrap();
    assert_eq!(store.gen_id(), 3);
    assert!(store.is_payload_disk_backed());
    store.close().unwrap();
    drop(store);

    let reloaded = VerifiedStore::options().load(&dir).unwrap();
    assert_eq!(reloaded.len(), 19);
    assert_eq!(
        reloaded.get(rid("doc_00")).unwrap().unwrap().payload["text"],
        "patched_00"
    );
    assert_eq!(
        reloaded.get(rid("doc_20")).unwrap().unwrap().payload["text"],
        "delta_new_20"
    );
    assert!(
        reloaded.get(rid("doc_04")).unwrap().unwrap().payload["text"]
            .as_str()
            .unwrap()
            .starts_with("chunk_04:")
    );
}

#[test]
fn component_payload_corruption_failures_caught() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let tmp = TempDir::new().unwrap();
    let base = tmp.path().join("base");

    let store = VerifiedStore::options()
        .name("p_err")
        .dim(384)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(&base)
        .unwrap();
    store
        .upsert(vec![
            UpsertRecord::new(docs[..384].to_vec())
                .with_id(rid("k0"))
                .with_payload(json!({"msg": "hello_world"})),
        ])
        .unwrap();
    store.checkpoint().unwrap();
    let gen_name = format!("gen_{:06}", store.gen_id());
    store.close().unwrap();
    drop(store);

    let pbin = base.join(format!("{gen_name}/payloads.bin"));
    let orig_bytes = fs::read(&pbin).unwrap();

    // Corrupt payload byte -> CRC32 mismatch caught on get and search
    let crc_dir = tmp.path().join("crc_bad");
    copy_dir_all(&base, &crc_dir);
    let mut bad_crc = orig_bytes.clone();
    bad_crc[PAYLOAD_HEADER_LEN as usize + 6] ^= 0xFF;
    fs::write(crc_dir.join(format!("{gen_name}/payloads.bin")), &bad_crc).unwrap();
    let s_crc = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&crc_dir)
        .unwrap();
    assert!(matches!(
        s_crc.get(rid("k0")),
        Err(UltrafineError::CorruptIndex(_))
    ));
    assert!(matches!(
        s_crc.search(&docs[..384], &SearchOptions::default()),
        Err(UltrafineError::CorruptIndex(_))
    ));
    s_crc.close().unwrap();

    // Truncated header / bad magic / bad version / out-of-bounds span / length mismatch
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
            VerifiedStore::options()
                .mmap(false)
                .durability(Durability::Manual)
                .load(&d),
            Err(UltrafineError::CorruptIndex(_))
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
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&trunc_body),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let len_mis = tmp.path().join("len_mis");
    copy_dir_all(&base, &len_mis);
    let mut bad_len = orig_bytes.clone();
    bad_len[PAYLOAD_HEADER_LEN as usize] ^= 1;
    fs::write(len_mis.join(format!("{gen_name}/payloads.bin")), &bad_len).unwrap();
    let s_lm = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&len_mis)
        .unwrap();
    assert!(matches!(
        s_lm.get(rid("k0")),
        Err(UltrafineError::CorruptIndex(_))
    ));
    s_lm.close().unwrap();

    // Valid CRC32 frame containing invalid JSON bytes -> CorruptIndex on get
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
    let json_gen = json_dir.join(&gen_name);
    let mut state = ultrafine_vec::disk::segment::read(&json_gen).unwrap();
    state.payload_spans[0] = Some(PayloadSpan {
        offset: PAYLOAD_HEADER_LEN,
        len: raw_bad.len() as u32,
    });
    ultrafine_vec::disk::segment::write(&json_gen, &state).unwrap();
    fs::write(json_dir.join(format!("{gen_name}/payloads.bin")), &crafted).unwrap();
    let s_badj = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&json_dir)
        .unwrap();
    assert!(matches!(
        s_badj.get(rid("k0")),
        Err(UltrafineError::CorruptIndex(_))
    ));
    s_badj.close().unwrap();

    // A truncated segment.bin -> CorruptIndex
    let span_mis = tmp.path().join("span_mis");
    copy_dir_all(&base, &span_mis);
    let state_path = span_mis.join(&gen_name).join("segment.bin");
    let bytes = fs::read(&state_path).unwrap();
    fs::write(&state_path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&span_mis),
        Err(UltrafineError::CorruptIndex(_))
    ));

    // PayloadStore::open_disk with None span in live slot -> writes null cleanly on write_generation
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

    for bad in [0.0, -0.2, 1.01, f64::NAN, f64::INFINITY] {
        let cfg = StoreConfig::default().with_auto_compact(bad);
        assert!(matches!(
            VerifiedStore::options()
                .name("bad")
                .metric(Metric::Cosine)
                .config(cfg)
                .in_memory(),
            Err(UltrafineError::InvalidParameter(_))
        ));
    }

    for &(use_mmap, persist) in &[(true, true), (false, true), (false, false)] {
        let dir = tmp.path().join(format!("compact_{use_mmap}_{persist}"));
        let store = if persist {
            VerifiedStore::options()
                .name("cmp")
                .dim(384)
                .metric(Metric::Cosine)
                .mmap(use_mmap)
                .open_or_create(&dir)
                .unwrap()
        } else {
            VerifiedStore::options()
                .name("cmp")
                .dim(384)
                .metric(Metric::Cosine)
                .in_memory()
                .unwrap()
        };

        let recs: Vec<UpsertRecord> = (0..30)
            .map(|i| {
                UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                    .with_id(rid(format!("id_{i:02}")))
                    .with_doc_id(format!("p_{}", i / 3))
                    .with_payload(json!({"i": i, "keep": i >= 10}))
            })
            .collect();
        store.upsert(recs).unwrap();
        for i in 10..15 {
            store
                .upsert(vec![
                    UpsertRecord::new(docs[(i + 20) * 384..(i + 21) * 384].to_vec())
                        .with_id(rid(format!("id_{i:02}")))
                        .with_doc_id(format!("p_{}", i / 3))
                        .with_payload(json!({"i": i, "keep": true, "overwritten": true})),
                ])
                .unwrap();
        }
        let del_ids: Vec<String> = (0..10).map(|i| format!("id_{i:02}")).collect();
        store.delete(&rids(&del_ids)).unwrap();

        let pre_hits = store
            .search(&queries[..384], &SearchOptions::default().with_k(8))
            .unwrap();

        store.compact().unwrap();
        assert_eq!(store.info().tombstones, 0);
        assert_eq!(store.len(), 20);
        if persist {
            assert!(store.is_payload_disk_backed());
            assert_eq!(store.info().is_mmap, use_mmap);
        }

        let post_hits = store
            .search(&queries[..384], &SearchOptions::default().with_k(8))
            .unwrap();
        assert_eq!(pre_hits.hits, post_hits.hits);

        if persist {
            store.close().unwrap();
            drop(store);
            let reloaded = VerifiedStore::options().mmap(use_mmap).load(&dir).unwrap();
            let rel_hits = reloaded
                .search(&queries[..384], &SearchOptions::default().with_k(8))
                .unwrap();
            assert_eq!(post_hits.hits, rel_hits.hits);
        }
    }

    let auto_dir = tmp.path().join("auto_compact");
    let cfg = StoreConfig::default()
        .with_fsync_policy(FsyncPolicy::None)
        .with_auto_compact(0.25);
    let auto_store = VerifiedStore::options()
        .name("auto_cmp")
        .dim(384)
        .metric(Metric::Cosine)
        .config(cfg)
        .open_or_create(&auto_dir)
        .unwrap();
    let recs: Vec<UpsertRecord> = (0..8)
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("a_{i}")))
                .with_payload(json!({"i": i}))
        })
        .collect();
    auto_store.upsert(recs).unwrap();
    assert_eq!(auto_store.gen_id(), 1);
    // 1 / 8 = 0.125 < 0.25 -> no auto-compact yet
    auto_store.delete(&[rid("a_0")]).unwrap();
    assert_eq!(auto_store.info().tombstones, 1);
    assert_eq!(auto_store.gen_id(), 1);
    // 2 / 8 = 0.25 >= 0.25 -> triggers streaming compaction automatically!
    auto_store.delete(&[rid("a_1")]).unwrap();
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

    let store = VerifiedStore::options()
        .name("fs")
        .dim(384)
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    let recs: Vec<UpsertRecord> = (0..16)
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("s_{i:02}")))
                .with_doc_id(format!("doc_{}", i % 4))
                .with_payload(json!({"even": i % 2 == 0, "i": i}))
        })
        .collect();
    store.upsert(recs).unwrap();
    store.checkpoint().unwrap();

    let res1 = store
        .search(
            &queries[..384],
            &SearchOptions::default()
                .with_k(10)
                .with_allowed_ids(rids(["s_00", "s_00", "missing", "s_02", "s_04", "s_05"]))
                .with_allowed_doc_ids(vec!["doc_0", "doc_2"])
                .with_filter(FilterExpr::Eq {
                    key: "even".into(),
                    value: json!(true),
                }),
        )
        .unwrap();
    let ids1: HashSet<String> = res1.hits.iter().map(|h| h.id.name()).collect();
    assert_eq!(
        ids1,
        HashSet::from(["s_00", "s_02", "s_04"].map(String::from))
    );

    let res2 = store
        .search(
            &queries[..384],
            &SearchOptions::default()
                .with_k(10)
                .with_allowed_doc_ids(vec!["doc_1", "missing_doc"])
                .with_filter(FilterExpr::Gte {
                    key: "i".into(),
                    value: json!(5),
                }),
        )
        .unwrap();
    let ids2: HashSet<String> = res2.hits.iter().map(|h| h.id.name()).collect();
    assert_eq!(
        ids2,
        HashSet::from(["s_05", "s_09", "s_13"].map(String::from))
    );

    let res3 = store
        .search(
            &queries[..384],
            &SearchOptions::default()
                .with_k(10)
                .with_allowed_doc_ids(vec!["doc_3"]),
        )
        .unwrap();
    let ids3: HashSet<String> = res3.hits.iter().map(|h| h.id.name()).collect();
    assert_eq!(
        ids3,
        HashSet::from(["s_03", "s_07", "s_11", "s_15"].map(String::from))
    );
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

        let store = VerifiedStore::options().name("p").dim(384).metric(Metric::Cosine).open_or_create(&dir).unwrap();
        let recs: Vec<UpsertRecord> = (0..20)
            .map(|i| UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec()).with_id(rid(format!("id_{i:02}"))).with_doc_id(format!("grp_{}", i % 4)).with_payload(json!({"bucket": i % 3, "i": i})))
            .collect();
        store.upsert(recs).unwrap();
        store.checkpoint().unwrap();
        store.delete(&[rid("id_01"), rid("id_07")]).unwrap();
        store.replace_payload(rid("id_02"), json!({"bucket": 0, "i": 2})).unwrap();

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

        let mut opts = SearchOptions::default().with_k(k).with_filter(filter.clone());
        opts.allowed_ids = allowed_ids.as_ref().map(rids);
        opts.allowed_doc_ids.clone_from(&allowed_doc_ids);
        let got = store.search(&queries[query_idx * 384..(query_idx + 1) * 384], &opts).unwrap();

        // Ground truth: unfiltered search over all live records, then filter in test
        let all = store.search(
            &queries[query_idx * 384..(query_idx + 1) * 384],
            &SearchOptions::default().with_k(100),
        ).unwrap();
        let id_set: Option<HashSet<String>> = allowed_ids.map(|v| v.into_iter().collect());
        let doc_set: Option<HashSet<String>> = allowed_doc_ids.map(|v| v.into_iter().collect());
        let expected: Vec<_> = all.hits.into_iter().filter(|h| {
            id_set.as_ref().is_none_or(|s| s.contains(&h.id.name()))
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
