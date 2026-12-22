//! `StoreOptions`: which terminal touches the directory how, the WAL default, and the checks a
//! reopen makes against the stored dimension and metric.

use crate::ids;
use ids::rid;

use std::io::ErrorKind;
use std::path::Path;

use tempfile::TempDir;
use ultrafine_vec::{
    Durability, MAX_DIM, Metric, StoreManager, UltrafineError, UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 4;

fn rec(id: &str, x: f32) -> UpsertRecord {
    UpsertRecord::new(vec![x, 1.0, 0.0, 0.0])
        .with_id(rid(id))
        .with_payload(payload!({"id": id}))
}

fn seeded(dir: &Path) {
    let s = VerifiedStore::options()
        .name("seed")
        .dim(DIM)
        .metric(Metric::Dot)
        .open_or_create(dir)
        .unwrap();
    s.upsert(vec![rec("a", 0.5)]).unwrap();
    s.close().unwrap();
}

#[test]
fn load_logs_writes_by_default_and_manual_loses_them() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);

    let s = VerifiedStore::options().load(&dir).unwrap();
    s.upsert(vec![rec("logged", 0.1)]).unwrap();
    drop(s);
    let s = VerifiedStore::options().load(&dir).unwrap();
    assert!(s.get(rid("logged")).unwrap().is_some());

    drop(s);
    let s = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&dir)
        .unwrap();
    s.upsert(vec![rec("lost", 0.2)]).unwrap();
    s.close().unwrap();
    drop(s);
    let s = VerifiedStore::options().open_readonly(&dir).unwrap();
    assert!(s.get(rid("lost")).unwrap().is_none());
    assert_eq!(s.len(), 2);
}

#[test]
fn create_refuses_an_existing_store_and_writes_lazily() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);
    match VerifiedStore::options().create(&dir) {
        Err(UltrafineError::Io(e)) => assert_eq!(e.kind(), ErrorKind::AlreadyExists),
        Err(e) => panic!("expected AlreadyExists, got {e}"),
        Ok(_) => panic!("create over an existing store succeeded"),
    }
    let held = VerifiedStore::options().load(&dir).unwrap();
    assert!(matches!(
        VerifiedStore::options().create(&dir),
        Err(UltrafineError::StoreLocked { .. })
    ));
    drop(held);

    let fresh = tmp.path().join("fresh");
    let s = VerifiedStore::options().dim(DIM).create(&fresh).unwrap();
    assert_eq!(s.info().name, "default");
    assert!(!fresh.join("manifest.json").exists());
    s.upsert(vec![rec("a", 0.3)]).unwrap();
    assert!(fresh.join("manifest.json").exists());

    let manual = tmp.path().join("manual");
    let s = VerifiedStore::options()
        .durability(Durability::Manual)
        .open_or_create(&manual)
        .unwrap();
    assert!(!manual.join("manifest.json").exists());
    s.upsert(vec![rec("a", 0.3)]).unwrap();
    s.checkpoint().unwrap();
    assert!(manual.join("manifest.json").exists());
}

#[test]
fn reopening_checks_a_given_dim_and_metric() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    seeded(&dir);

    assert!(matches!(
        VerifiedStore::options().dim(DIM + 1).load(&dir),
        Err(UltrafineError::DimMismatch {
            expected: DIM,
            got: 5
        })
    ));
    assert!(matches!(
        VerifiedStore::options().metric(Metric::Cosine).open_or_create(&dir),
        Err(UltrafineError::InvalidParameter(m)) if m.contains("metric cosine")
    ));
    assert!(matches!(
        VerifiedStore::options()
            .metric(Metric::L2)
            .open_readonly(&dir),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let s = VerifiedStore::options()
        .name("ignored")
        .dim(DIM)
        .metric(Metric::Dot)
        .load(&dir)
        .unwrap();
    assert_eq!(s.info().name, "seed");
    drop(s);

    // A store whose dimension is still unknown accepts any.
    let lazy = tmp.path().join("lazy");
    drop(VerifiedStore::options().open_or_create(&lazy).unwrap());
    let s = VerifiedStore::options().dim(7).load(&lazy).unwrap();
    assert_eq!(s.dim(), None);
}

#[test]
fn in_memory_defaults() {
    let s = VerifiedStore::options().in_memory().unwrap();
    assert_eq!(
        (s.info().name.as_str(), s.dim(), s.metric()),
        ("memory", None, Metric::Cosine)
    );
    assert!(s.persist_dir().is_none());
    assert!(matches!(
        VerifiedStore::options().dim(0).in_memory(),
        Err(UltrafineError::InvalidDim { dim: 0 })
    ));
}

#[test]
fn oversized_and_overflowing_dims_are_rejected() {
    let tmp = TempDir::new().unwrap();
    for bad in [MAX_DIM + 1, 1usize << 32, usize::MAX - 1, usize::MAX] {
        assert!(
            matches!(
                VerifiedStore::options().dim(bad).in_memory(),
                Err(UltrafineError::InvalidDim { dim }) if dim == bad
            ),
            "in_memory accepted dim={bad}"
        );
        let dir = tmp.path().join(format!("bad_{bad}"));
        assert!(
            matches!(
                VerifiedStore::options().dim(bad).create(&dir),
                Err(UltrafineError::InvalidDim { dim }) if dim == bad
            ),
            "create accepted dim={bad}"
        );
    }

    // Loading a lazy (dim=None) store with an invalid dim fails with InvalidDim.
    let lazy = tmp.path().join("lazy");
    drop(VerifiedStore::options().open_or_create(&lazy).unwrap());
    assert!(matches!(
        VerifiedStore::options().dim(MAX_DIM + 1).load(&lazy),
        Err(UltrafineError::InvalidDim { dim }) if dim == MAX_DIM + 1
    ));

    // A manifest tampered with an out-of-range dim fails as CorruptIndex.
    let manifest_path = lazy.join("manifest.json");
    let raw = std::fs::read_to_string(&manifest_path).unwrap();
    let tampered = raw.replace("\"dim\":null", &format!("\"dim\":{}", MAX_DIM + 1));
    assert_ne!(tampered, raw);
    std::fs::write(&manifest_path, tampered).unwrap();
    assert!(matches!(
        VerifiedStore::options().load(&lazy),
        Err(UltrafineError::CorruptIndex(_))
    ));

    // MAX_DIM itself is accepted for an empty store and survives checkpoint + reload + verify.
    let max_dir = tmp.path().join("max_dim");
    let s = VerifiedStore::options()
        .dim(MAX_DIM)
        .create(&max_dir)
        .unwrap();
    s.checkpoint().unwrap();
    assert!(s.verify().unwrap().is_ok());
    s.close().unwrap();
    let reopened = VerifiedStore::options().load(&max_dir).unwrap();
    assert_eq!(reopened.dim(), Some(MAX_DIM));
    assert!(reopened.verify().unwrap().is_ok());
}

#[test]
fn durability_parses_and_prints() {
    for d in [Durability::Wal, Durability::Manual] {
        assert_eq!(d.to_string().parse::<Durability>().unwrap(), d);
        assert_eq!(d.as_str(), d.to_string());
    }
    assert_eq!(" WAL ".parse::<Durability>().unwrap(), Durability::Wal);
    assert_eq!(Durability::default(), Durability::Wal);
    assert!(matches!(
        "fsync".parse::<Durability>(),
        Err(UltrafineError::InvalidParameter(m)) if m.contains("'fsync'")
    ));
}

#[test]
fn manager_options_skip_collection_fields() {
    let tmp = TempDir::new().unwrap();
    let opts = VerifiedStore::options()
        .name("x")
        .dim(3)
        .metric(Metric::L2)
        .durability(Durability::Manual);
    let m = StoreManager::open(Some(tmp.path().to_path_buf()), opts.clone()).unwrap();
    let a = m.create_collection("a", Some(DIM), Metric::Dot).unwrap();
    assert_eq!(
        (a.info().name.as_str(), a.dim(), a.metric()),
        ("a", Some(DIM), Metric::Dot)
    );
    a.upsert(vec![rec("r", 0.4)]).unwrap();
    a.checkpoint().unwrap();
    drop(a);
    drop(m);
    let m = StoreManager::open(Some(tmp.path().to_path_buf()), opts).unwrap();
    let a = m.get_collection("a").unwrap();
    assert_eq!((a.dim(), a.metric(), a.len()), (Some(DIM), Metric::Dot, 1));
}
