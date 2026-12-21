//! Roadmap 12: sparse vectors in the store. `search_sparse` equals brute force over the
//! visible records across WAL replay, checkpoints, compaction, overwrites, `update`, filters,
//! TTL and `clear`; the scale is fixed per collection; `state_hash` covers the sparse part.

use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{
    ExactRecord, FilterExpr, ManualClock, Metric, SearchOptions, SparseVector, StoreConfig,
    UltrafineError, UpsertRecord, VerifiedStore,
};

const DIM: usize = 4;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// A random sparse vector over a small vocabulary (so terms collide and windows prune).
fn sparse_for(rng: &mut Lcg, vocab: u64, max_nnz: u64, max_w: u64) -> SparseVector {
    let nnz = rng.next() % (max_nnz + 1);
    let mut idx: Vec<u32> = (0..nnz).map(|_| (rng.next() % vocab) as u32).collect();
    idx.sort_unstable();
    idx.dedup();
    let ws = idx.iter().map(|_| (rng.next() % max_w) as u16).collect();
    SparseVector::new(idx, ws).unwrap()
}

fn rec(i: usize, sparse: Option<SparseVector>, payload: Value) -> UpsertRecord {
    UpsertRecord {
        id: Some(format!("r{i}")),
        doc_id: Some(format!("d{}", i % 5)),
        vector: vec![1.0 + i as f32, 0.5, -0.25, (i % 3) as f32],
        payload,
        sparse,
    }
}

/// Brute force: every visible record's exact dot with `q`, score > 0, (score desc, id asc) — the
/// store's tie order (16c), whatever the slots.
fn brute(
    store: &VerifiedStore,
    q: &SparseVector,
    k: usize,
    keep: impl Fn(&Value) -> bool,
) -> Vec<(String, u64)> {
    let page = store.list_page(None, 1 << 20, None, true).unwrap();
    let sparse = page.sparse.unwrap();
    let mut all: Vec<(String, u64)> = page
        .records
        .into_iter()
        .zip(sparse)
        .filter(|(r, _)| keep(&r.payload))
        .filter_map(|(r, sv)| {
            let s = sv.map_or(0, |v| v.dot(q));
            (s > 0).then_some((r.id, s))
        })
        .collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    all.truncate(k);
    all
}

fn got(store: &VerifiedStore, q: &SparseVector, opts: &SearchOptions) -> Vec<(String, u64)> {
    store
        .search_sparse(q, opts)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id, h.score))
        .collect()
}

fn check_all(store: &VerifiedStore, rng: &mut Lcg, label: &str) {
    for qi in 0..25 {
        let q = sparse_for(rng, 40, 12, 300);
        for k in [1, 3, 10, 1000] {
            let opts = SearchOptions {
                k,
                ..SearchOptions::default()
            };
            assert_eq!(
                got(store, &q, &opts),
                brute(store, &q, k, |_| true),
                "{label} q{qi} k{k}"
            );
            let filt = SearchOptions {
                k,
                filter: Some(
                    FilterExpr::from_json(r#"{"op":"eq","key":"even","value":true}"#).unwrap(),
                ),
                ..SearchOptions::default()
            };
            assert_eq!(
                got(store, &q, &filt),
                brute(store, &q, k, |p| p["even"] == json!(true)),
                "{label} filtered q{qi} k{k}"
            );
        }
    }
}

fn open(dir: &Path, config: StoreConfig) -> ultrafine_vec::Result<VerifiedStore> {
    VerifiedStore::options()
        .name("s")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(false)
        .config(config)
        .open_or_create(dir)
}

#[test]
fn sparse_search_equals_brute_force_through_the_store_lifecycle() {
    let tmp = TempDir::new().unwrap();
    let mut rng = Lcg(11);
    let store = open(tmp.path(), StoreConfig::default().with_wal_max_ops(1 << 20)).unwrap();
    // ~600 records (several 128-slot windows), a third without a sparse part.
    let recs: Vec<UpsertRecord> = (0..600)
        .map(|i| {
            let sv = (i % 3 != 0).then(|| sparse_for(&mut rng, 40, 10, 200));
            rec(i, sv, json!({"even": i % 2 == 0}))
        })
        .collect();
    store.upsert(recs).unwrap();
    check_all(&store, &mut rng, "fresh");

    // Overwrites (new slot, new sparse), deletes, an update that keeps the sparse part.
    let before = store.get_sparse("r7");
    assert!(before.is_some());
    store
        .update("r7", Some(&[0.0, 1.0, 0.0, 0.0]), None)
        .unwrap();
    assert_eq!(
        store.get_sparse("r7"),
        before,
        "update keeps the sparse part"
    );
    store
        .upsert(
            (0..100)
                .map(|i| {
                    rec(
                        i * 5,
                        Some(sparse_for(&mut rng, 40, 10, 200)),
                        json!({"even": true}),
                    )
                })
                .collect(),
        )
        .unwrap();
    store
        .delete(
            &(0..60)
                .map(|i| format!("r{}", i * 7 + 1))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    check_all(&store, &mut rng, "mutated");
    let hash = store.state_hash(None).unwrap();

    drop(store);
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    assert_eq!(store.state_hash(None).unwrap(), hash, "WAL replay");
    check_all(&store, &mut rng, "replayed");

    store.checkpoint().unwrap();
    drop(store);
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    assert_eq!(store.state_hash(None).unwrap(), hash, "checkpoint reload");
    check_all(&store, &mut rng, "checkpointed");

    // Compaction renumbers slots; hash and results (by id) are unchanged.
    store.compact().unwrap();
    assert_eq!(store.state_hash(None).unwrap(), hash, "compact");
    check_all(&store, &mut rng, "compacted");
    drop(store);
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    assert_eq!(store.state_hash(None).unwrap(), hash, "compact reload");

    store.clear().unwrap();
    let q = SparseVector::new(vec![1, 2, 3], vec![1, 1, 1]).unwrap();
    assert!(
        store
            .search_sparse(&q, &SearchOptions::default())
            .unwrap()
            .hits
            .is_empty()
    );
    drop(store);
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    assert_eq!(store.len(), 0);
}

#[test]
fn sparse_respects_ids_doc_ids_ttl_and_rejects_dense_only_options() {
    let store = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Dot)
        .in_memory()
        .unwrap();
    let clock = Arc::new(ManualClock::new(0));
    store.set_clock(clock.clone());
    let sv = |w: u16| Some(SparseVector::new(vec![3], vec![w]).unwrap());
    store
        .upsert(vec![
            rec(0, sv(5), json!({})),
            rec(1, sv(9), json!({"expires_at_ms": 100})),
            rec(2, sv(9), json!({})),
            rec(3, None, json!({})),
            rec(4, sv(1), json!({})),
        ])
        .unwrap();
    let q = SparseVector::new(vec![3, 8], vec![2, 7]).unwrap();
    let ids = |o: &SearchOptions| {
        got(&store, &q, o)
            .into_iter()
            .map(|h| h.0)
            .collect::<Vec<_>>()
    };
    // r1 / r2 tie (id order); r3 (no sparse part) never scores.
    assert_eq!(ids(&SearchOptions::default()), ["r1", "r2", "r0", "r4"]);
    clock.set(100);
    assert_eq!(
        ids(&SearchOptions::default()),
        ["r2", "r0", "r4"],
        "TTL hides r1"
    );
    let o = SearchOptions {
        allowed_ids: Some(vec!["r4".into(), "r0".into(), "r3".into()]),
        ..SearchOptions::default()
    };
    assert_eq!(ids(&o), ["r0", "r4"]);
    let o = SearchOptions {
        allowed_doc_ids: Some(vec!["d4".into()]),
        ..SearchOptions::default()
    };
    assert_eq!(ids(&o), ["r4"]);
    for bad in [
        SearchOptions {
            score_threshold: Some(0.5),
            ..SearchOptions::default()
        },
        SearchOptions {
            dedup_by_doc_id: true,
            ..SearchOptions::default()
        },
    ] {
        assert!(matches!(
            store.search_sparse(&q, &bad),
            Err(UltrafineError::InvalidParameter(_))
        ));
    }
    // An empty sparse part is stored as none.
    store
        .upsert(vec![rec(9, Some(SparseVector::default()), json!({}))])
        .unwrap();
    assert_eq!(store.get_sparse("r9"), None);
    assert_eq!(store.get_sparse("missing"), None);
}

#[test]
fn sparse_scale_is_fixed_per_collection_and_quantizes_at_the_boundary() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), StoreConfig::default().with_sparse_scale(100)).unwrap();
    assert_eq!(store.sparse_scale(), Some(100));
    let v = store
        .quantize_sparse(vec![7, 2, 5], &[0.125, 1.0, 0.004])
        .unwrap();
    // 0.125·100 = 12.5 → 12 (ties to even); 0.004·100 = 0.4 → 0 (dropped).
    assert_eq!(
        (v.indices(), v.weights()),
        (&[2u32, 7][..], &[100u16, 12][..])
    );
    for bad in [f64::NAN, f64::INFINITY, -0.5, 655.36] {
        assert!(store.quantize_sparse(vec![1], &[bad]).is_err(), "{bad}");
    }
    assert!(store.quantize_sparse(vec![1], &[655.35]).is_ok());
    store.upsert(vec![rec(0, Some(v), json!({}))]).unwrap();
    drop(store);

    // Persisted (through the first WAL write's checkpoint): reopening without a scale keeps it,
    // a different one is refused, the same one is accepted.
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    assert_eq!(store.sparse_scale(), Some(100));
    drop(store);
    assert!(matches!(
        open(tmp.path(), StoreConfig::default().with_sparse_scale(10)),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert!(open(tmp.path(), StoreConfig::default().with_sparse_scale(100)).is_ok());
    assert!(
        StoreConfig::default()
            .with_sparse_scale(0)
            .validate()
            .is_err()
    );

    // A store without a scale adopts one on open, durably.
    let tmp2 = TempDir::new().unwrap();
    let store = open(tmp2.path(), StoreConfig::default()).unwrap();
    assert!(
        store.quantize_sparse(vec![1], &[1.0]).is_err(),
        "no scale yet"
    );
    store.upsert(vec![rec(0, None, json!({}))]).unwrap();
    drop(store);
    drop(open(tmp2.path(), StoreConfig::default().with_sparse_scale(7)).unwrap());
    assert_eq!(
        open(tmp2.path(), StoreConfig::default())
            .unwrap()
            .sparse_scale(),
        Some(7)
    );
}

#[test]
fn sparse_state_hash_is_history_independent_and_export_round_trips() {
    let mk = || {
        VerifiedStore::options()
            .name("m")
            .dim(DIM)
            .metric(Metric::Cosine)
            .in_memory()
            .unwrap()
    };
    let sv = |a: u32| Some(SparseVector::new(vec![a, a + 1], vec![3, 4]).unwrap());
    let a = mk();
    a.upsert(vec![rec(0, sv(1), json!({})), rec(1, None, json!({}))])
        .unwrap();
    let b = mk();
    b.upsert(vec![rec(1, sv(9), json!({}))]).unwrap();
    b.upsert(vec![rec(0, sv(1), json!({})), rec(1, None, json!({}))])
        .unwrap();
    b.compact().unwrap();
    assert_eq!(a.state_hash(None).unwrap(), b.state_hash(None).unwrap());
    // The sparse part is hashed; a sparse-free state keeps the sparse-free encoding.
    let c = mk();
    c.upsert(vec![rec(0, sv(2), json!({})), rec(1, None, json!({}))])
        .unwrap();
    assert_ne!(a.state_hash(None).unwrap(), c.state_hash(None).unwrap());
    let d = mk();
    d.upsert(vec![rec(0, None, json!({})), rec(1, None, json!({}))])
        .unwrap();
    let e = mk();
    e.upsert(vec![rec(0, sv(2), json!({})), rec(1, None, json!({}))])
        .unwrap();
    e.upsert(vec![rec(0, None, json!({}))]).unwrap();
    assert_eq!(d.state_hash(None).unwrap(), e.state_hash(None).unwrap());

    // Export → upsert_exact is lossless, sparse part included.
    let page = a.list_page(None, 100, None, true).unwrap();
    let f = mk();
    f.upsert_exact(
        page.records
            .into_iter()
            .zip(page.vectors.unwrap())
            .zip(page.sparse.unwrap())
            .map(|((r, vector), sparse)| ExactRecord {
                id: r.id,
                doc_id: r.doc_id,
                vector,
                payload: r.payload,
                sparse,
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(a.state_hash(None).unwrap(), f.state_hash(None).unwrap());
}

#[test]
fn missing_or_corrupt_sparse_file_is_detected() {
    let tmp = TempDir::new().unwrap();
    let store = open(tmp.path(), StoreConfig::default()).unwrap();
    store
        .upsert(vec![rec(
            0,
            Some(SparseVector::new(vec![1], vec![2]).unwrap()),
            json!({}),
        )])
        .unwrap();
    store.checkpoint().unwrap();
    drop(store);
    let m = ultrafine_vec::disk::manifest::read_manifest(tmp.path()).unwrap();
    let gen_path = tmp
        .path()
        .join(ultrafine_vec::disk::manifest::gen_dir_name(m.gen_id));
    let file = gen_path.join("sparse.bin");
    let bytes = std::fs::read(&file).unwrap();
    assert!(gen_path.join("checksums.bin").exists());
    assert!(store_verify_covers(&gen_path));
    std::fs::remove_file(&file).unwrap();
    assert!(
        open(tmp.path(), StoreConfig::default()).is_err(),
        "missing sparse.bin"
    );
    let mut bad = bytes.clone();
    let n = bad.len();
    bad[n - 2..].fill(0); // a zero weight is not canonical
    std::fs::write(&file, &bad).unwrap();
    assert!(
        open(tmp.path(), StoreConfig::default()).is_err(),
        "corrupt sparse.bin"
    );
    std::fs::write(&file, &bytes).unwrap();
    assert!(open(tmp.path(), StoreConfig::default()).is_ok());
}

fn store_verify_covers(gen_path: &Path) -> bool {
    ultrafine_vec::disk::checksum::read_checksums(gen_path)
        .unwrap()
        .expect("checksum sidecar")
        .files
        .iter()
        .any(|f| f.name == "sparse.bin")
}

#[test]
fn sparse_nnz_mismatch_between_state_and_file_is_rejected() {
    let tmp_a = TempDir::new().unwrap();
    let store_a = open(tmp_a.path(), StoreConfig::default()).unwrap();
    store_a
        .upsert(vec![rec(
            0,
            Some(SparseVector::new(vec![1, 2], vec![2, 3]).unwrap()),
            json!({}),
        )])
        .unwrap();
    store_a.checkpoint().unwrap();
    drop(store_a);

    let tmp_b = TempDir::new().unwrap();
    let store_b = open(tmp_b.path(), StoreConfig::default()).unwrap();
    store_b
        .upsert(vec![rec(
            0,
            Some(SparseVector::new(vec![1], vec![2]).unwrap()),
            json!({}),
        )])
        .unwrap();
    store_b.checkpoint().unwrap();
    drop(store_b);

    let m_a = ultrafine_vec::disk::manifest::read_manifest(tmp_a.path()).unwrap();
    let m_b = ultrafine_vec::disk::manifest::read_manifest(tmp_b.path()).unwrap();
    let gen_a = tmp_a
        .path()
        .join(ultrafine_vec::disk::manifest::gen_dir_name(m_a.gen_id));
    let gen_b = tmp_b
        .path()
        .join(ultrafine_vec::disk::manifest::gen_dir_name(m_b.gen_id));
    std::fs::copy(gen_b.join("sparse.bin"), gen_a.join("sparse.bin")).unwrap();

    assert!(matches!(
        open(tmp_a.path(), StoreConfig::default()),
        Err(UltrafineError::CorruptIndex(msg)) if msg.contains("sparse_nnz")
    ));
}

/// Sparse and hybrid search stay exact while snapshots are held (appends land in tail chunks),
/// across folds, overwrites, deletes, a checkpoint that writes the layered rows, compaction and
/// reopen. The oracle applies the same writes with no snapshot held.
#[test]
fn sparse_tail_layers_match_an_unshared_store() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let mut store = open(&dir, StoreConfig::default()).unwrap();
    let oracle = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    let mut rng = Lcg(11);
    let write = |store: &VerifiedStore, i: usize, rng: &mut Lcg| {
        let sv = (i % 4 != 3).then(|| sparse_for(rng, 40, 8, 300));
        let r = rec(i, sv, json!({ "even": i.is_multiple_of(2) }));
        store.upsert(vec![r.clone()]).unwrap();
        oracle.upsert(vec![r]).unwrap();
    };
    for i in 0..300 {
        write(&store, i, &mut rng);
    }
    let compare = |store: &VerifiedStore, rng: &mut Lcg, label: &str| {
        check_all(store, rng, label);
        for _ in 0..5 {
            let q = sparse_for(rng, 40, 10, 300);
            let dense = [0.5f32, 1.0, -0.5, 0.25];
            let opts = SearchOptions {
                k: 7,
                ..SearchOptions::default()
            };
            let hits = |s: &VerifiedStore| -> Vec<(String, f64)> {
                s.search_hybrid(&dense, &q, 3, 1, &opts)
                    .unwrap()
                    .hits
                    .into_iter()
                    .map(|h| (h.id, h.score))
                    .collect()
            };
            assert_eq!(hits(store), hits(&oracle), "{label} hybrid");
        }
    };
    for round in 0..3 {
        let pin = store.pin_version();
        for i in 0..1500 {
            let id = 300 + round * 1500 + i;
            write(&store, id, &mut rng);
            if i % 9 == 0 {
                let old = format!("r{}", (id * 7) % (300 + round * 1500));
                store.delete(std::slice::from_ref(&old)).unwrap();
                oracle.delete(&[old]).unwrap();
            }
        }
        compare(&store, &mut rng, &format!("round {round} pinned"));
        drop(pin);
        if round == 1 {
            store.checkpoint().unwrap();
        }
    }
    compare(&store, &mut rng, "after folds");
    let _pin = store.pin_version();
    write(&store, 9000, &mut rng);
    store.checkpoint().unwrap();
    store.close().unwrap();
    drop(_pin);
    drop(store);
    store = open(&dir, StoreConfig::default()).unwrap();
    compare(&store, &mut rng, "reopened");
    store.compact().unwrap();
    oracle.compact().unwrap();
    compare(&store, &mut rng, "compacted");
}
