//! Error paths and unusual inputs the happy-path suites do not reach: invalid MMR weights, a
//! manifest that cannot be rewritten, an unreadable lock file, damaged WAL frames, filters an
//! index cannot answer, and stale scrub cursors.

use crate::common;
use common::ids::{IdName, rid};
use common::mmr_of;

use std::fs;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::{
    gen_dir_name, read_manifest, wal_file_name, write_manifest_atomic,
};
use ultrafine_vec::disk::wal::{WalOp, WalVector, WalWriter, replay_wal};
use ultrafine_vec::engine::ExactStore;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::{
    CheckStatus, ExactRecord, FieldIndexType, FilterExpr, FsyncPolicy, HybridSearchOptions, INLINE,
    MAX_PAYLOAD_DEPTH, Metric, Payload, ScrubCursor, SearchOptions, SparseSearchOptions,
    SparseVector, UltrafineError, UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 4;

fn rec(id: &str, x: f32) -> UpsertRecord {
    UpsertRecord::new(vec![x, 1.0, 0.0, 0.0])
        .with_id(rid(id))
        .with_payload(payload!({"k": id}))
}

fn open(dir: &Path) -> VerifiedStore {
    VerifiedStore::options()
        .name("e")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .open_or_create(dir)
        .unwrap()
}

#[test]
fn mmr_rejects_lambda_outside_the_unit_interval() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("s"));
    s.upsert(vec![rec("a", 0.0), rec("b", 1.0), rec("c", 2.0)])
        .unwrap();
    let q = [1.0f32, 1.0, 0.0, 0.0];
    for bad in [-0.1f32, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let r = s.search_mmr(&q, &mmr_of(&SearchOptions::default().with_k(2), 3, bad));
        assert!(
            matches!(r, Err(UltrafineError::InvalidParameter(m)) if m.contains("lambda_mult")),
            "{bad}"
        );
    }
    for ok in [0.0f32, 0.5, 1.0] {
        let r = s
            .search_mmr(&q, &mmr_of(&SearchOptions::default().with_k(2), 3, ok))
            .unwrap();
        assert_eq!(r.hits.len(), 2);
    }
}

/// `set_metadata` and `cluster_by` rewrite `manifest.json`; when that fails the in-memory
/// value is the one before the call.
#[test]
fn failed_manifest_rewrite_keeps_metadata_and_cluster_key() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = open(&dir);
    s.upsert(vec![rec("a", 0.0), rec("b", 1.0)]).unwrap();
    s.create_payload_index("k", FieldIndexType::Keyword)
        .unwrap();
    s.set_metadata([("owner".to_string(), "x".to_string())].into())
        .unwrap();
    s.cluster_by(Some("k")).unwrap();

    let manifest = dir.join("manifest.json");
    let good = fs::read(&manifest).unwrap();
    fs::write(&manifest, b"{ not json").unwrap();

    let err = s
        .set_metadata([("owner".to_string(), "y".to_string())].into())
        .unwrap_err();
    assert!(
        matches!(err, UltrafineError::CorruptIndex(_) | UltrafineError::Io(_)),
        "{err}"
    );
    assert_eq!(s.metadata().get("owner").map(String::as_str), Some("x"));

    assert!(s.cluster_by(None).is_err());
    assert_eq!(s.cluster_key().as_deref(), Some("k"));

    fs::write(&manifest, good).unwrap();
    s.set_metadata([("owner".to_string(), "y".to_string())].into())
        .unwrap();
    s.cluster_by(None).unwrap();
    assert_eq!(s.cluster_key(), None);
}

/// A read-only open reads `.lock` to take a shared lock; a `.lock` it cannot open is an `Io`
/// error, not "no writer ever used the directory".
#[cfg(unix)]
#[test]
fn unreadable_lock_file_fails_a_read_only_open() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = open(&dir);
    s.upsert(vec![rec("a", 0.0)]).unwrap();
    s.close().unwrap();
    drop(s);

    let lock = dir.join(".lock");
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o000)).unwrap();
    let openable = fs::File::open(&lock).is_ok();
    let r = VerifiedStore::options().mmap(false).open_readonly(&dir);
    fs::set_permissions(&lock, fs::Permissions::from_mode(0o644)).unwrap();
    if openable {
        // Running with privileges that ignore file modes: nothing to observe.
        return;
    }
    assert!(matches!(r, Err(UltrafineError::Io(_))));
    assert!(
        VerifiedStore::options()
            .mmap(false)
            .open_readonly(&dir)
            .is_ok()
    );
}

/// The WAL encodes a sparse part without entries as no sparse part.
#[test]
fn wal_upsert_with_an_empty_sparse_part_has_none() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = open(&dir);
    s.upsert(vec![rec("a", 0.0)]).unwrap();
    s.checkpoint().unwrap();
    s.close().unwrap();
    drop(s);

    let m = read_manifest(&dir).unwrap();
    let wal = dir.join(&m.wal_file);
    let mut w = WalWriter::open_existing(&wal, m.last_seq, 0, FsyncPolicy::EveryOp).unwrap();
    w.append_batch(&[WalOp::Upsert {
        id: rid("bad"),
        doc_id: None,
        vec: WalVector {
            codes: vec![16384, 0, 0, 0],
            norm_q20: 1 << 20,
        },
        payload_json: b"{}".to_vec(),
        sparse: Some(SparseVector::default()),
    }])
    .unwrap();
    drop(w);

    let ops = replay_wal(&wal, m.gen_id, m.last_seq).unwrap().ops;
    assert!(
        matches!(&ops[..], [WalOp::Upsert { sparse: None, .. }]),
        "{ops:?}"
    );
    let s = open(&dir);
    assert_eq!(s.len(), 2);
    assert!(s.get_sparse(rid("bad")).unwrap().is_none());
}

fn payload_rec(i: usize) -> UpsertRecord {
    let colors = ["red", "green", "blue"];
    UpsertRecord::new(vec![1.0, i as f32, 0.0, 0.0])
        .with_id(rid(format!("r{i}")))
        .with_payload(payload!({
            "kw": colors[i % 3],
            "int": i as i64 - 3,
            "flt": i as f64 / 4.0,
            "flag": i.is_multiple_of(2),
            "when": format!("2024-01-{:02}T00:00:00Z", i + 1),
            "mixed": if i.is_multiple_of(2) { json!(i) } else { json!("text") },
        }))
}

/// Filters on an indexed field give the results a store without indexes gives, also for
/// operators and value types the index cannot answer (they fall back to the payload).
#[test]
fn indexed_and_unindexed_stores_agree_on_unusual_filters() {
    let tmp = TempDir::new().unwrap();
    let plain = open(&tmp.path().join("plain"));
    let indexed = open(&tmp.path().join("indexed"));
    let recs: Vec<_> = (0..12).map(payload_rec).collect();
    plain.upsert(recs.clone()).unwrap();
    indexed.upsert(recs).unwrap();
    for (field, kind) in [
        ("kw", FieldIndexType::Keyword),
        ("int", FieldIndexType::Integer),
        ("flt", FieldIndexType::Float),
        ("flag", FieldIndexType::Bool),
        ("when", FieldIndexType::Datetime),
        ("mixed", FieldIndexType::Integer),
    ] {
        indexed.create_payload_index(field, kind).unwrap();
    }
    let k = |s: &str| s.to_string();
    let mut filters: Vec<FilterExpr> = Vec::new();
    for key in ["kw", "int", "flt", "flag", "when", "mixed"] {
        for v in [
            json!("green"),
            json!(2),
            json!(1.5),
            json!(true),
            json!(null),
        ] {
            for build in [
                |key: &str, v: serde_json::Value| FilterExpr::gt(key, v),
                |key: &str, v: serde_json::Value| FilterExpr::gte(key, v),
                |key: &str, v: serde_json::Value| FilterExpr::lt(key, v),
                |key: &str, v: serde_json::Value| FilterExpr::lte(key, v),
                |key: &str, v: serde_json::Value| FilterExpr::eq(key, v),
                |key: &str, v: serde_json::Value| FilterExpr::ne(key, v),
            ] {
                filters.push(build(key, v.clone()));
            }
        }
        for values in [
            vec![json!("red"), json!(1)],
            vec![json!(1), json!(2.5)],
            vec![json!(true)],
        ] {
            filters.push(FilterExpr::is_in(key, values.clone()));
            filters.push(FilterExpr::not_in(key, values));
        }
    }
    // Two bounds on one field, in both orders, and `Or` chains.
    for key in ["int", "flt", "when", "flag"] {
        let (lo, hi) = match key {
            "int" => (json!(0), json!(5)),
            "flt" => (json!(0.5), json!(2.0)),
            "when" => (json!("2024-01-03T00:00:00Z"), json!("2024-01-09T00:00:00Z")),
            _ => (json!(false), json!(true)),
        };
        let gt = FilterExpr::gt(k(key), lo.clone());
        let lt = FilterExpr::lt(k(key), hi.clone());
        let gte = FilterExpr::gte(k(key), lo);
        let lte = FilterExpr::lte(k(key), hi);
        filters.push(FilterExpr::And {
            filters: vec![gt.clone(), lt.clone()],
        });
        filters.push(FilterExpr::And {
            filters: vec![lt.clone(), gt.clone(), gte.clone()],
        });
        filters.push(FilterExpr::And {
            filters: vec![lte.clone(), lt.clone(), gte, gt.clone()],
        });
        filters.push(gt.clone().or(lt.clone()).or(lte));
        filters.push(gt.or(lt.clone()).or(lt));
    }
    let ids = |s: &VerifiedStore, f: &FilterExpr| {
        let mut v: Vec<String> = s
            .list(Some(f), None)
            .unwrap()
            .into_iter()
            .map(|r| r.id.name())
            .collect();
        v.sort();
        v
    };
    for f in &filters {
        assert_eq!(ids(&plain, f), ids(&indexed, f), "{f:?}");
        assert_eq!(
            plain.count(Some(f)).unwrap(),
            indexed.count(Some(f)).unwrap(),
            "{f:?}"
        );
    }
}

/// A scrub cursor naming a chunk that does not exist starts the scrub over from the first
/// chunk after it, or from the start.
#[test]
fn scrub_resumes_from_a_cursor_in_an_unknown_chunk() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("s"));
    s.upsert(vec![rec("a", 0.0), rec("b", 1.0)]).unwrap();
    s.checkpoint().unwrap();
    let first = s.scrub(None, u64::MAX).unwrap();
    let cursor = ScrubCursor::from((first.gen_id, 9_999, 0, 0));
    let again = s.scrub(Some(cursor), u64::MAX).unwrap();
    assert!(again.issues.is_empty());
    assert!(!again.restarted);
}

/// A query `allowed_ids` list is checked against the index size.
#[test]
fn index_mmr_rejects_out_of_range_allowed_ids() {
    let docs: Vec<f32> = (0..32).map(|i| (i % 7) as f32 - 3.0).collect();
    let idx = VerifiedIndex::from_f32_in_memory(4, &docs).unwrap();
    let q = [1.0f32, 0.5, 0.0, 0.0];
    let q64 = [1.0f64, 0.5, 0.0, 0.0];
    assert!(matches!(
        idx.search_mmr_f32(&q, Some(&[0, 99]), 2, 4, 0.5, INLINE),
        Err(UltrafineError::OutOfBoundsId { .. })
    ));
    assert!(matches!(
        idx.search_mmr_f64(&q64, Some(&[0, 0]), 2, 4, 0.5, INLINE),
        Err(UltrafineError::DuplicateAllowedId { .. })
    ));
    assert_eq!(
        idx.search_mmr_f64(&q64, Some(&[0, 1, 2, 3]), 2, 4, 0.5, INLINE)
            .unwrap()
            .indices
            .len(),
        2
    );
}

/// Prefetching rows of an in-memory exact store is a no-op.
#[test]
fn prefetch_of_in_memory_rows_does_nothing() {
    let rows = ExactStore::Memory(vec![1i16; 64]);
    rows.prefetch_rows(&[0, 1], 32);
}

/// Saving a store without sparse parts over a directory that holds a generation with a sparse
/// file leaves no stale `sparse.bin`.
#[test]
fn save_over_a_sparse_generation_drops_the_sparse_file() {
    let tmp = TempDir::new().unwrap();
    let dst = tmp.path().join("dst");
    let with_sparse = open(&tmp.path().join("a"));
    with_sparse
        .upsert(vec![rec("a", 0.0).with_sparse(
            SparseVector::new(vec![1, 5], vec![3, 4]).unwrap(),
        )])
        .unwrap();
    with_sparse.save(&dst).unwrap();
    let gen_dir = |m: &ultrafine_vec::disk::manifest::Manifest| {
        dst.join(ultrafine_vec::disk::manifest::gen_dir_name(m.main_gen))
    };
    let m = read_manifest(&dst).unwrap();
    assert!(gen_dir(&m).join("sparse.bin").exists());

    let plain = open(&tmp.path().join("b"));
    plain.upsert(vec![rec("b", 1.0)]).unwrap();
    plain.save(&dst).unwrap();
    let m = read_manifest(&dst).unwrap();
    assert!(!gen_dir(&m).join("sparse.bin").exists());
    let re = VerifiedStore::options().mmap(false).load(&dst).unwrap();
    assert_eq!(re.len(), 1);
    assert!(re.get(rid("b")).unwrap().is_some());
}

/// Writes that change nothing append no WAL frame and succeed.
#[test]
fn deleting_and_updating_missing_ids_is_a_no_op() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("s"));
    s.upsert(vec![rec("a", 0.0)]).unwrap();
    assert_eq!(s.delete(&[rid("ghost")]).unwrap(), 0);
    assert!(
        s.upsert(Vec::<UpsertRecord<f32>>::new())
            .unwrap()
            .is_empty()
    );
    assert_eq!(s.len(), 1);
}

/// `verify_dir` on a directory without `manifest.json` reports it unchecked ("nothing persisted
/// yet") and checks nothing else.
#[test]
fn verify_dir_without_a_manifest_checks_nothing_else() {
    let tmp = TempDir::new().unwrap();
    let report = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert_eq!(report.checks.len(), 1);
    assert_eq!(report.checks[0].file, "manifest.json");
    assert_eq!(report.checks[0].status, CheckStatus::Unchecked);
    assert_eq!(report.wal_frames, 0);
}

/// MMR over every row (no allowed-id list) in both float widths.
#[test]
fn index_mmr_without_an_allowed_list_ranks_every_row() {
    let docs: Vec<f32> = (0..32).map(|i| (i % 7) as f32 - 3.0).collect();
    let idx = VerifiedIndex::from_f32_in_memory(4, &docs).unwrap();
    let q32 = [1.0f32, 0.5, 0.0, 0.0];
    let q64 = [1.0f64, 0.5, 0.0, 0.0];
    let a = idx.search_mmr_f32(&q32, None, 3, 6, 0.7, INLINE).unwrap();
    let b = idx.search_mmr_f64(&q64, None, 3, 6, 0.7, INLINE).unwrap();
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.indices.len(), 3);
}

/// Every rejected MMR or hybrid query names its cause, and a store without vectors answers a
/// valid one with no hits.
#[test]
fn mmr_and_hybrid_reject_bad_queries_and_answer_empty_stores() {
    let q = [1.0f32, 1.0, 0.0, 0.0];
    let opts = SearchOptions::default().with_k(2);
    let sparse = SparseVector::new(vec![1], vec![1]).unwrap();
    let invalid = |e: UltrafineError, what: &str| {
        assert!(
            matches!(&e, UltrafineError::InvalidParameter(m) if m.contains(what)),
            "{e}"
        );
    };

    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    s.upsert(vec![rec("a", 0.0), rec("b", 1.0)]).unwrap();
    let mismatch = |e| {
        matches!(
            e,
            UltrafineError::DimMismatch {
                expected: DIM,
                got: 3
            }
        )
    };
    assert!(mismatch(
        s.search_mmr(&q[..3], &mmr_of(&opts, 3, 0.5)).unwrap_err()
    ));
    let hybrid = HybridSearchOptions::default();
    assert!(mismatch(
        s.search_hybrid(&q[..3], &sparse, &hybrid).unwrap_err()
    ));
    let none = opts.clone().with_allowed_ids([rid("ghost")]);
    let r = s.search_mmr(&q, &mmr_of(&none, 3, 0.5)).unwrap();
    assert!(r.hits.is_empty());

    let dot = VerifiedStore::options()
        .dim(DIM)
        .metric(Metric::Dot)
        .in_memory()
        .unwrap();
    invalid(
        dot.search_mmr(&q, &mmr_of(&opts, 3, 0.5)).unwrap_err(),
        "cosine",
    );
    invalid(
        dot.search_hybrid(&q, &sparse, &hybrid).unwrap_err(),
        "cosine",
    );

    let empty = VerifiedStore::options().in_memory().unwrap();
    let r = empty.search_mmr(&q, &mmr_of(&opts, 3, 0.5)).unwrap();
    assert!(r.hits.is_empty());
    let r = empty.search_hybrid(&q, &sparse, &hybrid).unwrap();
    assert!(r.hits.is_empty() && r.postings_scored == 0);
    let nan = [f32::NAN, 0.0, 0.0, 0.0];
    assert!(empty.search_mmr(&nan, &mmr_of(&opts, 3, 0.5)).is_err());
    assert!(empty.search_hybrid(&nan, &sparse, &hybrid).is_err());
}

/// `update` replaces only what it is given, in memory and through a reopened WAL; a rejected
/// update changes nothing.
#[test]
fn update_replaces_only_the_given_parts() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let sparse = SparseVector::new(vec![3], vec![2]).unwrap();
    let check = |s: &VerifiedStore| {
        let a = s.get(rid("a")).unwrap().unwrap();
        assert_eq!(a.payload, payload!({"k": "a"}));
        assert_eq!(a.doc_id.as_deref(), Some("doc"));
        assert_eq!(s.get_sparse(rid("a")).unwrap().as_ref(), Some(&sparse));
        let b = s.get(rid("b")).unwrap().unwrap();
        assert_eq!(b.payload, payload!({"k": "new"}));
        // "a" moved onto the query; "b" kept its vector.
        let hits = s
            .search(&[0.0f32, 0.0, 0.0, 1.0], &SearchOptions::default())
            .unwrap()
            .hits;
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, rid("a"));
        assert!(hits[0].score > 0.999 && hits[1].score.abs() < 1e-3);
    };
    for s in [
        open(&dir),
        VerifiedStore::options().dim(DIM).in_memory().unwrap(),
    ] {
        s.create_payload_index("k", FieldIndexType::Keyword)
            .unwrap();
        s.upsert(vec![
            rec("a", 0.0).with_doc_id("doc").with_sparse(sparse.clone()),
            rec("b", 1.0),
        ])
        .unwrap();
        assert!(!s.update_payload(rid("ghost"), payload!({})).unwrap());
        assert!(!s.update_vector(rid("ghost"), &[1.0f32]).unwrap());
        assert!(!s.update(rid("ghost"), &[1.0f32], payload!({})).unwrap());
        assert!(matches!(
            s.update_vector(rid("a"), &[1.0f32][..]),
            Err(UltrafineError::DimMismatch {
                expected: DIM,
                got: 1
            })
        ));
        assert!(matches!(
            s.update_payload(rid("a"), payload!({"expires_at_ms": "soon"})),
            Err(UltrafineError::InvalidParameter(_))
        ));
        assert!(
            s.update_vector(rid("a"), &[0.0f32, 0.0, 0.0, 1.0][..])
                .unwrap()
        );
        assert!(s.update_payload(rid("b"), payload!({"k": "new"})).unwrap());
        check(&s);
        let renamed = FilterExpr::eq("k", json!("new"));
        assert_eq!(s.count(Some(&renamed)).unwrap(), 1);
    }
    check(&open(&dir));
}

/// Every way a filter or a threshold reaches the store refuses a float that is not finite, before
/// any work and on an empty store too; a NaN operand never stands for `null`.
#[test]
fn non_finite_filters_and_thresholds_are_refused() {
    let q = [1.0f32, 0.0, 0.0, 0.0];
    let empty = VerifiedStore::options().in_memory().unwrap();
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    s.upsert(vec![
        rec("a", 0.0).with_payload(payload!({"x": null})),
        rec("b", 1.0),
    ])
    .unwrap();
    assert_eq!(s.count(Some(&FilterExpr::eq("x", None::<f64>))).unwrap(), 1);
    let sparse = SparseVector::new(vec![1], vec![1]).unwrap();
    let bad_filter = |e: UltrafineError| {
        assert!(
            matches!(&e, UltrafineError::FilterError(m) if m.contains("non-finite")),
            "{e}"
        );
    };
    let bad = [
        FilterExpr::eq("x", f64::NAN),
        FilterExpr::ne("x", f32::INFINITY),
        FilterExpr::gt("x", f64::NEG_INFINITY),
        FilterExpr::contains("x", Some(f64::NAN)),
        FilterExpr::is_in("x", [1.0, f64::NAN]),
        FilterExpr::all("x", [vec![0.5, f64::INFINITY]]),
        FilterExpr::eq("y", 1).and(!FilterExpr::lt("x", f64::NAN)),
        FilterExpr::eq("y", 1).or(FilterExpr::not_in("x", [f64::NAN])),
    ];
    for f in bad {
        assert!(serde_json::to_string(&f).is_err());
        let o = SearchOptions::default().with_filter(f.clone());
        for s in [&s, &empty] {
            let view = s.view().unwrap();
            bad_filter(s.search(&q, &o).unwrap_err());
            bad_filter(view.search(&q, &o).unwrap_err());
            bad_filter(s.search_batch(&q, DIM, &o).unwrap_err());
            bad_filter(
                s.search_batch_filters(&q, DIM, &[Some(f.clone())], &SearchOptions::default())
                    .unwrap_err(),
            );
            bad_filter(s.search_mmr(&q, &mmr_of(&o, 3, 0.5)).unwrap_err());
            let so = SparseSearchOptions::default().with_filter(f.clone());
            bad_filter(s.search_sparse(&sparse, &so).unwrap_err());
            let ho = HybridSearchOptions::default().with_filter(f.clone());
            bad_filter(s.search_hybrid(&q, &sparse, &ho).unwrap_err());
            bad_filter(s.count(Some(&f)).unwrap_err());
            bad_filter(s.list(Some(&f), None).unwrap_err());
            bad_filter(s.list_page(Some(&f), 10, None, false).unwrap_err());
            bad_filter(s.delete_by_filter(&f).unwrap_err());
        }
    }
    assert_eq!(s.len(), 2);
    // Outside a store, such an operand equals and orders nothing.
    let p = payload!({"x": null, "y": 1.0});
    assert!(!FilterExpr::eq("x", f64::NAN).matches(&p));
    assert!(FilterExpr::ne("x", f64::NAN).matches(&p));
    assert!(!FilterExpr::lt("y", f64::INFINITY).matches(&p));
    assert!(!FilterExpr::contains("y", f64::NAN).matches(&p));

    for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let o = SearchOptions::default().with_score_threshold(t);
        for r in [
            s.search(&q, &o).map(drop),
            empty.search(&q, &o).map(drop),
            s.search_batch(&q, DIM, &o).map(drop),
            s.search_batch_filters(&q, DIM, &[None], &o).map(drop),
            s.search_mmr(&q, &mmr_of(&o, 3, 0.5)).map(drop),
        ] {
            assert!(
                matches!(&r, Err(UltrafineError::InvalidParameter(m)) if m.contains("finite")),
                "{r:?}"
            );
        }
    }
}

/// `Payload` holds objects only, whichever way it is made.
#[test]
fn payloads_must_be_objects() {
    for bad in [json!([1]), json!("text"), json!(1), json!(null)] {
        assert!(matches!(
            Payload::try_from(bad.clone()),
            Err(UltrafineError::InvalidParameter(m)) if m.contains("JSON object")
        ));
        assert!(serde_json::from_value::<Payload>(bad.clone()).is_err());
        assert_ne!(payload!({}), bad);
    }
    let mut p: Payload = [("a", 1), ("b", 2)].into_iter().collect();
    assert_eq!(p, json!({"b": 2, "a": 1}));
    assert_eq!((&p["a"], &p["none"]), (&json!(1), &json!(null)));
    p["c"] = json!([true]);
    p.remove("a");
    assert_eq!(p, payload!({"b": 2, "c": [true]}));
    assert_eq!(format!("{p:?}"), format!("{:?}", p.clone().into_map()));
    let (map, value) = (
        serde_json::Map::from(p.clone()),
        json!({"b": 2, "c": [true]}),
    );
    assert_eq!(serde_json::Value::from(p.clone()), value);
    assert_eq!(Payload::from(map), p);
}

/// Every write refuses a payload nested past the limit, before it is logged or applied.
#[test]
fn payload_nesting_is_limited_on_every_write() {
    type Write<'a> = &'a dyn Fn(Payload) -> ultrafine_vec::Result<()>;
    let nested = |depth: usize| -> Payload {
        let v = (1..depth).fold(json!(1), |v, i| {
            if i % 2 == 0 {
                json!([v])
            } else {
                json!({ "k": v })
            }
        });
        payload!({ "x": v })
    };
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path());
    s.upsert(vec![rec("a", 1.0)]).unwrap();
    let id = rid("a");
    let page = s.list_page(None, 1, None, true).unwrap();
    let exact_vector = page.vectors.unwrap().remove(0);
    let exact = |p: Payload| {
        let v = exact_vector.clone();
        s.upsert_exact(vec![ExactRecord::new(id, v).with_payload(p)])
            .map(drop)
    };
    let v = [0.5f32, 1.0, 0.0, 0.0];
    let writes: [(&str, Write<'_>); 5] = [
        ("upsert", &|p| {
            s.upsert(vec![rec("a", 1.0).with_payload(p)]).map(drop)
        }),
        ("upsert_exact", &exact),
        ("update", &|p| s.update(id, &v, p).map(drop)),
        ("update_payload", &|p| s.update_payload(id, p).map(drop)),
        ("patch_payload", &|p| s.patch_payload(id, p).map(drop)),
    ];
    for (name, write) in writes {
        write(nested(MAX_PAYLOAD_DEPTH)).unwrap();
        let (seq, hash) = (s.last_seq(), s.state_hash(None).unwrap());
        let expiry = payload!({"expires_at_ms": nested(1000).into_map()});
        for bad in [nested(MAX_PAYLOAD_DEPTH + 1), nested(1000), expiry] {
            let r = write(bad);
            assert!(
                matches!(&r, Err(UltrafineError::InvalidParameter(m)) if m.contains("at most 64")),
                "{name}: {r:?}"
            );
        }
        assert_eq!((s.last_seq(), s.state_hash(None).unwrap()), (seq, hash));
    }
    drop(s);
    let s = open(tmp.path());
    assert_eq!(
        s.get(id).unwrap().unwrap().payload,
        nested(MAX_PAYLOAD_DEPTH)
    );
}

/// Sequence numbers end below `u64::MAX`: a log that starts there is refused, and a write that
/// does not fit is refused without harming the store.
#[test]
fn exhausted_sequence_numbers_refuse_the_write() {
    let refused = |r: ultrafine_vec::Result<()>| {
        assert!(matches!(&r, Err(UltrafineError::CorruptWal(_))), "{r:?}");
    };
    let at = |last_seq: u64| {
        let tmp = TempDir::new().unwrap();
        drop(open(tmp.path()));
        let mut m = read_manifest(tmp.path()).unwrap();
        m.last_seq = last_seq;
        write_manifest_atomic(tmp.path(), &m).unwrap();
        tmp
    };
    let load = |dir: &Path| VerifiedStore::options().mmap(false).load(dir);
    refused(load(at(u64::MAX).path()).map(drop));
    refused(load(at(u64::MAX - 1).path()).map(drop));
    let readonly = VerifiedStore::options().open_readonly(at(u64::MAX).path());
    refused(readonly.map(drop));

    let tmp = at(u64::MAX - 3);
    let s = load(tmp.path()).unwrap();
    refused(s.upsert(vec![rec("a", 1.0), rec("b", 2.0)]).map(drop));
    s.upsert(vec![rec("a", 1.0)]).unwrap();
    refused(s.upsert(vec![rec("b", 2.0)]).map(drop));
    s.checkpoint().unwrap();
    drop(s);
    let s = load(tmp.path()).unwrap();
    assert_eq!((s.len(), s.last_seq()), (1, u64::MAX - 2));
}

/// A store at the last generation id keeps logging; its checkpoints fail and change nothing.
#[test]
fn an_exhausted_generation_id_refuses_the_checkpoint() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path();
    drop(open(dir));
    let mut m = read_manifest(dir).unwrap();
    let last = u64::MAX;
    fs::rename(
        dir.join(gen_dir_name(m.gen_id)),
        dir.join(gen_dir_name(last)),
    )
    .unwrap();
    let wal = dir.join(wal_file_name(last));
    WalWriter::create_new(&wal, last, m.last_seq, FsyncPolicy::EveryOp).unwrap();
    (m.gen_id, m.main_gen, m.wal_file) = (last, last, wal_file_name(last));
    write_manifest_atomic(dir, &m).unwrap();

    let s = open(dir);
    s.upsert(vec![rec("a", 1.0)]).unwrap();
    for r in [s.checkpoint(), s.compact()] {
        assert!(matches!(&r, Err(UltrafineError::CorruptIndex(_))), "{r:?}");
    }
    s.upsert(vec![rec("b", 2.0)]).unwrap();
    drop(s);
    assert_eq!(open(dir).len(), 2);
}

/// Without its index an empty Main with a dimension is refused, by every way to open it.
#[test]
fn a_missing_index_of_an_empty_store_is_refused() {
    let tmp = TempDir::new().unwrap();
    drop(open(tmp.path()));
    let main = gen_dir_name(read_manifest(tmp.path()).unwrap().main_gen);
    fs::remove_file(tmp.path().join(main).join("index.ufv")).unwrap();
    let opts = VerifiedStore::options;
    for r in [
        opts().load(tmp.path()),
        opts().mmap(false).load(tmp.path()),
        opts().open_or_create(tmp.path()),
        opts().open_readonly(tmp.path()),
    ] {
        assert!(matches!(
            r.map(drop),
            Err(UltrafineError::CorruptIndex(m)) if m.contains("no index.ufv")
        ));
    }
}

/// A WAL cut inside its header is an empty log only while its bytes are the header's.
#[test]
fn a_short_wal_that_is_not_a_header_is_refused() {
    let tmp = TempDir::new().unwrap();
    drop(open(tmp.path()));
    let wal = tmp.path().join(read_manifest(tmp.path()).unwrap().wal_file);
    let header = fs::read(&wal).unwrap();
    for n in 1..header.len() {
        let mut bad = header[..n].to_vec();
        bad[n - 1] ^= 0x55;
        fs::write(&wal, &bad).unwrap();
        let r = VerifiedStore::options().load(tmp.path()).map(drop);
        assert!(matches!(r, Err(UltrafineError::CorruptWal(_))), "{n} bytes");
        assert_eq!(fs::read(&wal).unwrap(), bad);
        fs::write(&wal, &header[..n]).unwrap();
        assert!(open(tmp.path()).is_empty());
    }
}
