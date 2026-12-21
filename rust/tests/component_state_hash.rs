//! `VerifiedStore::state_hash` (roadmap 16a): invariance under physical layout, sensitivity to
//! every logical field, and a golden corpus pinned across architectures.

use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::{FieldIndexType, ManualClock, Metric, UpsertRecord, VerifiedStore};

const DIM: usize = 24;

/// Exact dyadic fractions from integer PRNG bits (no libm), so ingest input is bit-identical
/// on every architecture.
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

fn rec(i: usize) -> UpsertRecord {
    let scale = 0.25 + (i % 5) as f32;
    UpsertRecord {
        id: Some(format!("r{i:03}")),
        doc_id: i.is_multiple_of(3).then(|| format!("d{}", i / 3)),
        vector: vec_for(i as u64, DIM)
            .into_iter()
            .map(|x| x * scale)
            .collect(),
        payload: json!({
            "i": i,
            "even": i.is_multiple_of(2),
            "tags": ["a", i.to_string()],
            "w": (i as f64) / 8.0,
            "expires_at_ms": if i.is_multiple_of(7) { json!(1_000 + i as u64) } else { Value::Null },
        }),
        sparse: None,
    }
}

fn mem(metric: Metric) -> VerifiedStore {
    VerifiedStore::options()
        .name("m")
        .metric(metric)
        .in_memory()
        .unwrap()
}

fn open(dir: &Path, metric: Metric, use_mmap: bool) -> VerifiedStore {
    VerifiedStore::options()
        .name("s")
        .metric(metric)
        .durability(if use_mmap {
            Durability::Wal
        } else {
            Durability::Manual
        })
        .open_or_create(dir)
        .unwrap()
}

const N: usize = 60;
const NOW: Option<u64> = Some(0);

fn canonical(metric: Metric) -> VerifiedStore {
    let s = mem(metric);
    s.upsert((0..N).map(rec).collect()).unwrap();
    s
}

fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn hash_is_independent_of_physical_layout() {
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let want = canonical(metric).state_hash(NOW).unwrap();

        // Reverse order, odd batch sizes, junk records deleted, overwrites, delete + reinsert,
        // a payload index, then compact.
        let s = mem(metric);
        let mut recs: Vec<UpsertRecord> = (0..N).rev().map(rec).collect();
        while !recs.is_empty() {
            let take = recs.len().min(7);
            s.upsert(recs.drain(..take).collect()).unwrap();
        }
        let mut junk = rec(500);
        junk.id = Some("junk".into());
        s.upsert(vec![junk]).unwrap();
        let mut over = rec(3);
        over.vector = vec_for(999, DIM);
        over.payload = json!({"x": 1});
        s.upsert(vec![over]).unwrap();
        s.upsert(vec![rec(3)]).unwrap();
        s.delete(&["junk".into(), "r010".into()]).unwrap();
        s.upsert(vec![rec(10)]).unwrap();
        s.create_payload_index("i", FieldIndexType::Integer)
            .unwrap();
        assert_eq!(s.state_hash(NOW).unwrap(), want, "{metric:?} shuffled");
        s.compact().unwrap();
        assert_eq!(s.state_hash(NOW).unwrap(), want, "{metric:?} compacted");

        // Persistent: WAL, checkpoint, reopen (mmap and memory), read-only.
        let tmp = TempDir::new().unwrap();
        let p = open(tmp.path(), metric, true);
        p.upsert((0..N / 2).map(rec).collect()).unwrap();
        p.checkpoint().unwrap();
        p.upsert((N / 2..N).map(rec).collect()).unwrap();
        assert_eq!(p.state_hash(NOW).unwrap(), want, "{metric:?} wal tail");
        p.close().unwrap();
        for use_mmap in [true, false] {
            let r = open(tmp.path(), metric, use_mmap);
            assert_eq!(
                r.state_hash(NOW).unwrap(),
                want,
                "{metric:?} reopen {use_mmap}"
            );
            r.close().unwrap();
        }
        let ro = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
        assert_eq!(ro.state_hash(NOW).unwrap(), want, "{metric:?} readonly");
    }
}

#[test]
fn hash_sees_every_logical_field() {
    let base = canonical(Metric::Dot).state_hash(NOW).unwrap();
    type Edit = Box<dyn Fn(&mut UpsertRecord)>;
    let edits: Vec<(&str, Edit)> = vec![
        ("id", Box::new(|r| r.id = Some("r005x".into()))),
        ("doc_id added", Box::new(|r| r.doc_id = Some("d".into()))),
        ("vector", Box::new(|r| r.vector[7] += 0.01)),
        (
            "norm only",
            Box::new(|r| r.vector.iter_mut().for_each(|x| *x *= 2.0)),
        ),
        ("payload value", Box::new(|r| r.payload["i"] = json!(6))),
        ("payload type", Box::new(|r| r.payload["i"] = json!(5.0))),
        ("payload key", Box::new(|r| r.payload["j"] = json!(null))),
        (
            "ttl",
            Box::new(|r| r.payload["expires_at_ms"] = json!(5_000)),
        ),
    ];
    for (what, edit) in edits {
        let s = mem(Metric::Dot);
        let mut recs: Vec<UpsertRecord> = (0..N).map(rec).collect();
        edit(&mut recs[5]);
        s.upsert(recs).unwrap();
        assert_ne!(s.state_hash(NOW).unwrap(), base, "{what}");
    }
    let s = mem(Metric::Dot);
    let mut recs: Vec<UpsertRecord> = (0..N).map(rec).collect();
    recs.remove(5);
    s.upsert(recs).unwrap();
    assert_ne!(s.state_hash(NOW).unwrap(), base, "missing record");
    // The metric is part of the state.
    assert_ne!(canonical(Metric::L2).state_hash(NOW).unwrap(), base);
}

#[test]
fn hash_canonicalizes_payload_and_separates_norms() {
    let one = |payload: Value, v: Vec<f32>, metric| {
        let s = mem(metric);
        s.upsert(vec![UpsertRecord {
            id: Some("a".into()),
            doc_id: None,
            vector: v,
            payload,
            sparse: None,
        }])
        .unwrap();
        s.state_hash(NOW).unwrap()
    };
    let p1: Value = serde_json::from_str(r#"{"b":{"y":0.0,"x":[1]},"a":"s"}"#).unwrap();
    let p2: Value = serde_json::from_str(r#"{"a":"s","b":{"x":[1],"y":-0.0}}"#).unwrap();
    assert_eq!(
        one(p1, vec![1.0, 0.0], Metric::Dot),
        one(p2, vec![1.0, 0.0], Metric::Dot)
    );
    // Same unit row, different norm: must differ under every metric (norms are always hashed).
    for m in [Metric::Cosine, Metric::Dot, Metric::L2] {
        assert_ne!(
            one(json!({}), vec![1.0, 0.0], m),
            one(json!({}), vec![100.0, 0.0], m),
            "{m:?}"
        );
    }
}

#[test]
fn hash_respects_ttl_instant_and_store_clock() {
    let s = canonical(Metric::Cosine);
    let before = s.state_hash(Some(0)).unwrap();
    // r000 expires at 1000: one record leaves the visible state at exactly that instant.
    assert_eq!(s.state_hash(Some(999)).unwrap(), before);
    let after = s.state_hash(Some(1_000)).unwrap();
    assert_ne!(after, before);
    let s2 = mem(Metric::Cosine);
    s2.upsert((1..N).map(rec).collect()).unwrap();
    assert_eq!(s2.state_hash(Some(1_000)).unwrap(), after);
    // `None` reads the store clock.
    let clock = Arc::new(ManualClock::new(1_000));
    s.set_clock(clock.clone());
    assert_eq!(s.state_hash(None).unwrap(), after);
    clock.set(0);
    assert_eq!(s.state_hash(None).unwrap(), before);
}

#[test]
fn empty_store_hashes_its_dim_and_metric() {
    let none = mem(Metric::Cosine).state_hash(NOW).unwrap();
    let dim = VerifiedStore::options()
        .name("m")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap()
        .state_hash(NOW)
        .unwrap();
    assert_ne!(none, dim);
    assert_ne!(none, mem(Metric::L2).state_hash(NOW).unwrap());
    // Emptied by deletes: the dim learned at first upsert stays.
    let s = mem(Metric::Cosine);
    s.upsert(vec![UpsertRecord {
        id: Some("a".into()),
        doc_id: None,
        vector: vec![0.0; 4],
        payload: json!({}),
        sparse: None,
    }])
    .unwrap();
    s.delete(&["a".into()]).unwrap();
    assert_eq!(s.state_hash(NOW).unwrap(), dim);
}

/// Golden corpus: pinned on every CI architecture (roadmap 16). Changing it means the hash
/// encoding or the f32 -> i16 / Q20.20 ingest changed: update deliberately.
#[test]
fn golden_state_hash() {
    let got: Vec<String> = [Metric::Cosine, Metric::Dot, Metric::L2]
        .into_iter()
        .map(|m| hex(&canonical(m).state_hash(NOW).unwrap()))
        .collect();
    assert_eq!(got, GOLDEN, "golden state_hash changed: {got:#?}");
}

const GOLDEN: [&str; 3] = [
    "90a8277fb7ceab8dad12f57aad246ab164170e7e9a4291aa73482480d42211fb",
    "0809606927e2758d27468af7d3bdf6a96645c79fe0e056bfc4a3a440c93c518d",
    "d9fc656a87377e52deeeae1ea3725a5edcc31faaa3fdbf19461a5043a68eeac7",
];
