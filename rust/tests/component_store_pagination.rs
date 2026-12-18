//! Cursor pagination (`VerifiedStore::list_page`) and lossless exact-vector export/import
//! (`ExactVector` + `VerifiedStore::upsert_exact`).

#![allow(clippy::disallowed_methods)] // oracle / workload math, outside the ingest boundary
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::FsyncPolicy;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::disk::wal::{WalOp, WalVector, WalWriter};
use ultrafine_vec::{
    ExactRecord, ExactVector, FieldIndexType, FilterExpr, ListCursor, Metric, SearchOptions,
    StoreConfig, StoredRecord, UltrafineError, UpsertRecord, VerifiedStore,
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

fn rec(i: usize, dim: usize) -> UpsertRecord {
    let scale = 0.25 + (i % 5) as f32;
    UpsertRecord {
        id: Some(format!("r{i}")),
        doc_id: i.is_multiple_of(3).then(|| format!("d{}", i / 3)),
        vector: vec_for(i as u64, dim)
            .into_iter()
            .map(|x| x * scale)
            .collect(),
        payload: json!({"i": i, "even": i.is_multiple_of(2)}),
        sparse: None,
    }
}

fn open(dir: &Path, metric: Metric) -> VerifiedStore {
    VerifiedStore::open_or_create_with_config(
        "s",
        dir,
        None,
        metric,
        true,
        true,
        StoreConfig::default(),
    )
    .unwrap()
}

fn mem(metric: Metric) -> VerifiedStore {
    VerifiedStore::new("m", None, metric, None, false, false).unwrap()
}

/// Walk every page of size `limit`, returning the concatenated records and vectors.
fn walk(
    store: &VerifiedStore,
    filter: Option<&FilterExpr>,
    limit: usize,
) -> (Vec<StoredRecord>, Vec<ExactVector>) {
    let (mut recs, mut vecs) = (Vec::new(), Vec::new());
    let mut cursor = None;
    loop {
        let page = store.list_page(filter, limit, cursor, true).unwrap();
        assert!(page.records.len() <= limit);
        let pv = page.vectors.unwrap();
        assert_eq!(pv.len(), page.records.len());
        recs.extend(page.records);
        vecs.extend(pv);
        match page.next {
            Some(c) => cursor = Some(c),
            None => return (recs, vecs),
        }
    }
}

fn even() -> FilterExpr {
    FilterExpr::from_json(r#"{"op":"eq","key":"even","value":true}"#).unwrap()
}

#[test]
fn pages_concatenate_to_full_list() {
    let store = mem(Metric::Cosine);
    store
        .upsert((0..300).map(|i| rec(i, 24)).collect())
        .unwrap();
    let dead: Vec<String> = (0..300).step_by(7).map(|i| format!("r{i}")).collect();
    store.delete(&dead).unwrap();
    // An upsert of an existing id moves it to a new, later slot.
    store.upsert(vec![rec(1, 24)]).unwrap();

    let full = store.try_list(None, None).unwrap();
    let full_even = store.try_list(Some(&even()), None).unwrap();
    for limit in [1, 7, 64, 1000] {
        assert_eq!(walk(&store, None, limit).0, full, "limit {limit}");
        // Filter evaluated on payloads (no index: every candidate is uncertain).
        assert_eq!(
            walk(&store, Some(&even()), limit).0,
            full_even,
            "limit {limit}"
        );
    }
    store
        .create_payload_index("even", FieldIndexType::Bool)
        .unwrap();
    for limit in [1, 13, 1000] {
        // Filter answered by the index (definite candidates).
        assert_eq!(
            walk(&store, Some(&even()), limit).0,
            full_even,
            "limit {limit}"
        );
    }

    // Without vectors requested, `vectors` is None.
    let page = store.list_page(None, 5, None, false).unwrap();
    assert!(page.vectors.is_none());
    assert_eq!(page.records, full[..5]);

    // Empty store: one empty page, no cursor.
    let empty = mem(Metric::Cosine);
    let page = empty.list_page(None, 10, None, true).unwrap();
    assert!(page.records.is_empty() && page.next.is_none());
    assert_eq!(page.vectors, Some(Vec::new()));
}

#[test]
fn exact_export_import_is_bit_identical() {
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let src_dir = TempDir::new().unwrap();
        let src = open(src_dir.path(), metric);
        src.upsert((0..150).map(|i| rec(i, 40)).collect()).unwrap();
        src.checkpoint().unwrap();
        // Records after the checkpoint live in the mmap delta; plus a zero vector.
        src.upsert((150..200).map(|i| rec(i, 40)).collect())
            .unwrap();
        src.upsert(vec![UpsertRecord {
            id: Some("zero".into()),
            doc_id: None,
            vector: vec![0.0; 40],
            payload: json!(null),
            sparse: None,
        }])
        .unwrap();
        let (recs, vecs) = walk(&src, None, 37);
        assert_eq!(recs.len(), 201);

        // Codes are the stored integers; the reconstruction is within half a step of the input.
        let r7 = rec(7, 40);
        let v7 = &vecs[recs.iter().position(|r| r.id == "r7").unwrap()];
        let n7 = r7
            .vector
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        assert_eq!(v7.norm_q20, (n7 * 1048576.0).round_ties_even() as u64);
        for (a, b) in v7.to_f64().iter().zip(&r7.vector) {
            // half a quantization step plus the f32 rounding of the unit coordinate, plus the
            // 2^-21 Q20.20 norm rounding
            assert!(
                (a - f64::from(*b)).abs()
                    <= (0.5 / 32767.0 + f64::from(f32::EPSILON)) * n7 + 0.5 / 1048576.0
            );
        }

        let import: Vec<ExactRecord> = recs
            .iter()
            .zip(&vecs)
            .map(|(r, v)| ExactRecord {
                id: r.id.clone(),
                doc_id: r.doc_id.clone(),
                vector: v.clone(),
                payload: r.payload.clone(),
                sparse: None,
            })
            .collect();

        // Persistent target: imported through the WAL, then reopened (WAL replay), then
        // checkpointed and reopened again (generation files).
        let dst_dir = TempDir::new().unwrap();
        let dst = open(dst_dir.path(), metric);
        dst.upsert_exact(import.clone()).unwrap();
        let in_mem = mem(metric);
        in_mem.upsert_exact(import).unwrap();

        let queries: Vec<Vec<f32>> = (0..5).map(|q| vec_for(1000 + q, 40)).collect();
        let opts = SearchOptions {
            k: 25,
            ..SearchOptions::default()
        };
        let check = |s: &VerifiedStore, what: &str| {
            let (r2, v2) = walk(s, None, 64);
            assert_eq!(r2, recs, "{metric:?} {what}");
            assert_eq!(v2.len(), vecs.len());
            for (a, b) in v2.iter().zip(&vecs) {
                assert_eq!(a.codes, b.codes, "{metric:?} {what}");
                assert_eq!(a.norm_q20, b.norm_q20, "{metric:?} {what}");
            }
            for q in &queries {
                let x = src.search(q, &opts).unwrap();
                let y = s.search(q, &opts).unwrap();
                assert_eq!(x.hits.len(), y.hits.len());
                for (hx, hy) in x.hits.iter().zip(&y.hits) {
                    assert_eq!(hx.id, hy.id, "{metric:?} {what}");
                    assert_eq!(hx.score.to_bits(), hy.score.to_bits(), "{metric:?} {what}");
                    assert_eq!(hx.raw_score.to_bits(), hy.raw_score.to_bits());
                }
            }
        };
        check(&dst, "live");
        check(&in_mem, "in-memory");
        dst.close().unwrap();
        let dst = open(dst_dir.path(), metric);
        check(&dst, "wal replay");
        dst.checkpoint().unwrap();
        dst.close().unwrap();
        let dst = VerifiedStore::open_readonly(dst_dir.path(), true).unwrap();
        check(&dst, "checkpoint");
    }
}

#[test]
fn cursors_are_invalidated_by_renumbering() {
    let store = mem(Metric::Cosine);
    store.upsert((0..20).map(|i| rec(i, 8)).collect()).unwrap();
    let stale = |r: ultrafine_vec::Result<_>| {
        assert!(matches!(r, Err(UltrafineError::InvalidParameter(m)) if m.contains("stale")));
    };

    let c = store.list_page(None, 5, None, false).unwrap().next.unwrap();
    store.compact().unwrap();
    stale(store.list_page(None, 5, Some(c), false));

    let c = store.list_page(None, 5, None, false).unwrap().next.unwrap();
    store.clear().unwrap();
    stale(store.list_page(None, 5, Some(c), false));

    // A cursor from another handle (or a previous open) is not accepted either.
    store.upsert((0..20).map(|i| rec(i, 8)).collect()).unwrap();
    let other = mem(Metric::Cosine);
    other.upsert((0..20).map(|i| rec(i, 8)).collect()).unwrap();
    let c = other.list_page(None, 5, None, false).unwrap().next.unwrap();
    stale(store.list_page(None, 5, Some(c), false));

    // Same epoch, past the end: empty, exhausted page.
    let c = store.list_page(None, 5, None, false).unwrap().next.unwrap();
    for slot in [20, u64::MAX] {
        let page = store
            .list_page(None, 5, Some(ListCursor { slot, ..c }), false)
            .unwrap();
        assert!(page.records.is_empty() && page.next.is_none());
    }
    let page = store
        .list_page(Some(&even()), 5, Some(ListCursor { slot: 20, ..c }), false)
        .unwrap();
    assert!(page.records.is_empty() && page.next.is_none());

    // Checkpoints keep slots, so cursors survive them; deletes and appends are seen.
    let dir = TempDir::new().unwrap();
    let p = open(dir.path(), Metric::Cosine);
    p.upsert((0..20).map(|i| rec(i, 8)).collect()).unwrap();
    let page = p.list_page(None, 5, None, false).unwrap();
    p.checkpoint().unwrap();
    p.delete(&["r6".to_string()]).unwrap();
    p.upsert(vec![rec(99, 8)]).unwrap();
    let rest = p.list_page(None, 100, page.next, false).unwrap();
    let ids: Vec<&str> = rest.records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids.len(), 15);
    assert!(!ids.contains(&"r6"));
    assert_eq!(ids.last(), Some(&"r99"));

    assert!(matches!(
        store.list_page(None, 0, None, false),
        Err(UltrafineError::InvalidParameter(_))
    ));
}

#[test]
fn upsert_exact_validates_before_writing() {
    let store = mem(Metric::Dot);
    let ok = |codes: Vec<i16>, norm_q20: u64| ExactRecord {
        id: "x".into(),
        doc_id: None,
        vector: ExactVector { codes, norm_q20 },
        payload: json!({}),
        sparse: None,
    };
    assert!(store.upsert_exact(Vec::new()).unwrap().is_empty());
    for (codes, norm) in [
        (vec![-32768, 0, 0], 1 << 20),
        (vec![1, 2, 3], 1 << 40),
        (vec![1, 2, 3], u64::MAX),
        // norm_q20 == 0 exactly for all-zero codes, both ways round
        (vec![1, 2, 3], 0),
        (vec![0, 0, 0], 1 << 20),
        // not a quantized unit vector: ||u||^2 = 2 S_REF^2 > u_sq_bound(3)
        (vec![32767, -32767, 0], 1 << 20),
    ] {
        assert!(matches!(
            store.upsert_exact(vec![ok(vec![1, 2, 3], 1 << 20), ok(codes, norm)]),
            Err(UltrafineError::InvalidParameter(_))
        ));
    }
    assert_eq!(store.count(None).unwrap(), 0);
    store.upsert_exact(vec![ok(vec![0, 0, 0], 0)]).unwrap();
    store.clear().unwrap();
    assert_eq!(
        store
            .upsert_exact(vec![ok(vec![32767, 1, -1], (1 << 40) - 1)])
            .unwrap(),
        vec!["x".to_string()]
    );
    assert!(matches!(
        store.upsert_exact(vec![ok(vec![1, 2], 1 << 20)]),
        Err(UltrafineError::DimMismatch {
            expected: 3,
            got: 2
        })
    ));
    let page = store.list_page(None, 10, None, true).unwrap();
    assert_eq!(
        page.vectors.unwrap(),
        vec![ExactVector {
            codes: vec![32767, 1, -1],
            norm_q20: (1 << 40) - 1
        }]
    );
    assert_eq!(
        ExactVector {
            codes: vec![32767, 0],
            norm_q20: 2 << 20
        }
        .to_f64(),
        vec![2.0, 0.0]
    );
}

#[test]
fn invalid_exact_codes_in_wal_are_corruption() {
    let dir = TempDir::new().unwrap();
    let store = open(dir.path(), Metric::Cosine);
    store.upsert(vec![rec(0, 4)]).unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    let m = read_manifest(dir.path()).unwrap();
    let mut w = WalWriter::open_existing(
        &dir.path().join(&m.wal_file),
        m.last_seq,
        0,
        FsyncPolicy::EveryOp,
    )
    .unwrap();
    w.append(&WalOp::Upsert {
        id: "bad".into(),
        doc_id: None,
        vec: WalVector {
            codes: vec![i16::MIN, 0, 0, 0],
            norm_q20: 1 << 20,
        },
        payload_json: b"{}".to_vec(),
        sparse: None,
    })
    .unwrap();
    drop(w);
    let err = VerifiedStore::open_or_create_with_config(
        "s",
        dir.path(),
        None,
        Metric::Cosine,
        true,
        true,
        StoreConfig::default(),
    )
    .err()
    .unwrap();
    assert!(matches!(err, UltrafineError::CorruptWal(m) if m.contains("outside")));
}

#[test]
fn out_of_range_exact_norm_in_wal_is_corruption() {
    let dir = TempDir::new().unwrap();
    let store = open(dir.path(), Metric::Dot);
    store.upsert(vec![rec(0, 4)]).unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    let m = read_manifest(dir.path()).unwrap();
    let mut w = WalWriter::open_existing(
        &dir.path().join(&m.wal_file),
        m.last_seq,
        0,
        FsyncPolicy::EveryOp,
    )
    .unwrap();
    w.append(&WalOp::Upsert {
        id: "bad".into(),
        doc_id: None,
        vec: WalVector {
            codes: vec![32767, 0, 0, 0],
            norm_q20: 1 << 40,
        },
        payload_json: b"{}".to_vec(),
        sparse: None,
    })
    .unwrap();
    drop(w);
    let err = VerifiedStore::open_or_create_with_config(
        "s",
        dir.path(),
        None,
        Metric::Dot,
        true,
        true,
        StoreConfig::default(),
    )
    .err()
    .unwrap();
    assert!(matches!(err, UltrafineError::CorruptWal(m) if m.contains("2^40")));
}

#[test]
fn ingest_norms_are_q20_and_range_checked() {
    let store = mem(Metric::L2);
    let up = |id: &str, v: Vec<f32>| {
        store.upsert(vec![UpsertRecord {
            id: Some(id.into()),
            doc_id: None,
            vector: v,
            payload: json!(null),
            sparse: None,
        }])
    };
    // Exact Q20.20 values: 3-4-5 triangle, the zero vector, a tiny nonzero vector (clamped to
    // 1 so `norm_q20 == 0` still means "zero vector"), and the largest accepted norm.
    up("a", vec![3.0, 4.0, 0.0]).unwrap();
    up("z", vec![0.0, 0.0, 0.0]).unwrap();
    up("t", vec![1e-9, 0.0, 0.0]).unwrap();
    let big = (1u64 << 20) as f32 - 1.0; // 1_048_575 is exact in f32
    up("b", vec![big, 0.0, 0.0]).unwrap();
    // ‖x‖ >= 2^20 is rejected with a typed error (and nothing is written).
    for v in [
        vec![(1u64 << 20) as f32, 0.0, 0.0],
        vec![3.0e38, 3.0e38, 0.0],
    ] {
        assert!(matches!(
            up("x", v),
            Err(UltrafineError::NormOutOfRange { .. })
        ));
    }
    let page = store.list_page(None, 10, None, true).unwrap();
    let ids: Vec<&str> = page.records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, ["a", "z", "t", "b"]);
    let q20: Vec<u64> = page.vectors.unwrap().iter().map(|v| v.norm_q20).collect();
    assert_eq!(q20, [5 << 20, 0, 1, (1 << 40) - (1 << 20)]);
    // Queries go through the same boundary.
    assert!(matches!(
        store.search(&[(1u64 << 20) as f32, 0.0, 0.0], &SearchOptions::default()),
        Err(UltrafineError::NormOutOfRange { .. })
    ));
    let opts = SearchOptions {
        k: 1,
        ..SearchOptions::default()
    };
    assert_eq!(
        store.search(&[3.0, 4.0, 0.0], &opts).unwrap().hits[0].id,
        "a"
    );
}

/// Every ingested row obeys `u_sq_bound(dim)`, including the worst case of equal coordinates
/// (every one rounded up by almost 1/2), which `upsert_exact` then accepts back unchanged.
#[test]
fn ingested_rows_obey_u_sq_bound() {
    for dim in [1usize, 2, 3, 4, 7, 16, 100, 384, 1536, 4096] {
        let store = mem(Metric::L2);
        let recs: Vec<UpsertRecord> = (0..4)
            .map(|k| UpsertRecord {
                id: Some(format!("{k}")),
                doc_id: None,
                vector: match k {
                    0 => vec![1.0; dim],
                    1 => (0..dim)
                        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                        .collect(),
                    2 => vec_for(dim as u64, dim),
                    _ => (0..dim).map(|i| 1.0 + (i % 3) as f32 / 1024.0).collect(),
                },
                payload: json!({}),
                sparse: None,
            })
            .collect();
        store.upsert(recs).unwrap();
        let page = store.list_page(None, 10, None, true).unwrap();
        for v in page.vectors.unwrap() {
            let u_sq: u64 = v
                .codes
                .iter()
                .map(|&c| (i64::from(c) * i64::from(c)) as u64)
                .sum();
            assert!(u_sq <= ultrafine_vec::u_sq_bound(dim), "dim {dim}: {u_sq}");
            assert!(u_sq > (ultrafine_vec::S_REF as u64 - dim as u64).pow(2));
        }
    }
}
