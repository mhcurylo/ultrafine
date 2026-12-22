//! Error paths and unusual inputs the happy-path suites do not reach: invalid MMR weights, a
//! manifest that cannot be rewritten, an unreadable lock file, damaged WAL frames, filters an
//! index cannot answer, and stale scrub cursors.

use std::fs;
use std::path::Path;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::disk::wal::{WalOp, WalVector, WalWriter, replay_wal};
use ultrafine_vec::engine::ExactStore;
use ultrafine_vec::{
    CheckStatus, FieldIndexType, FilterExpr, FsyncPolicy, INLINE, Metric, ScrubCursor,
    SearchOptions, SparseVector, UltrafineError, UpsertRecord, VerifiedIndex, VerifiedStore,
};

const DIM: usize = 4;

fn rec(id: &str, x: f32) -> UpsertRecord {
    UpsertRecord::new(vec![x, 1.0, 0.0, 0.0])
        .with_id(id.to_string())
        .with_payload(json!({"k": id}))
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
        let r = s.search_mmr(&q, 3, bad, &SearchOptions::default().with_k(2));
        assert!(
            matches!(r, Err(UltrafineError::InvalidParameter(m)) if m.contains("lambda_mult")),
            "{bad}"
        );
    }
    for ok in [0.0f32, 0.5, 1.0] {
        let r = s
            .search_mmr(&q, 3, ok, &SearchOptions::default().with_k(2))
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

/// A sparse part with no entries is never written by a store; replay refuses it.
#[test]
fn wal_upsert_with_an_empty_sparse_part_is_corrupt() {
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
        id: "bad".into(),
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

    assert!(matches!(
        replay_wal(&wal, m.gen_id, m.last_seq),
        Err(UltrafineError::CorruptWal(msg)) if msg.contains("sparse")
    ));
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&dir),
        Err(UltrafineError::CorruptWal(_))
    ));
}

fn payload_rec(i: usize) -> UpsertRecord {
    let colors = ["red", "green", "blue"];
    UpsertRecord::new(vec![1.0, i as f32, 0.0, 0.0])
        .with_id(format!("r{i}"))
        .with_payload(json!({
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
                |key: &str, v: serde_json::Value| FilterExpr::Gt {
                    key: key.into(),
                    value: v,
                },
                |key: &str, v: serde_json::Value| FilterExpr::Gte {
                    key: key.into(),
                    value: v,
                },
                |key: &str, v: serde_json::Value| FilterExpr::Lt {
                    key: key.into(),
                    value: v,
                },
                |key: &str, v: serde_json::Value| FilterExpr::Lte {
                    key: key.into(),
                    value: v,
                },
                |key: &str, v: serde_json::Value| FilterExpr::Eq {
                    key: key.into(),
                    value: v,
                },
                |key: &str, v: serde_json::Value| FilterExpr::Ne {
                    key: key.into(),
                    value: v,
                },
            ] {
                filters.push(build(key, v.clone()));
            }
        }
        for values in [
            vec![json!("red"), json!(1)],
            vec![json!(1), json!(2.5)],
            vec![json!(true)],
        ] {
            filters.push(FilterExpr::In {
                key: key.into(),
                values: values.clone(),
            });
            filters.push(FilterExpr::Nin {
                key: key.into(),
                values,
            });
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
        let gt = FilterExpr::Gt {
            key: k(key),
            value: lo.clone(),
        };
        let lt = FilterExpr::Lt {
            key: k(key),
            value: hi.clone(),
        };
        let gte = FilterExpr::Gte {
            key: k(key),
            value: lo,
        };
        let lte = FilterExpr::Lte {
            key: k(key),
            value: hi,
        };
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
            .map(|r| r.id)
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
    let cursor = ScrubCursor {
        gen_id: first.gen_id,
        chunk: 9_999,
        file: 0,
        block: 0,
    };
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
        dst.join(ultrafine_vec::disk::manifest::gen_dir_name(m.main_gen()))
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
    assert!(re.get("b").unwrap().is_some());
}

/// Writes that change nothing append no WAL frame and succeed.
#[test]
fn deleting_and_updating_missing_ids_is_a_no_op() {
    let tmp = TempDir::new().unwrap();
    let s = open(&tmp.path().join("s"));
    s.upsert(vec![rec("a", 0.0)]).unwrap();
    assert_eq!(s.delete(&["ghost".to_string()]).unwrap(), 0);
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
