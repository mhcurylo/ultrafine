//! TTL as data: the reserved `expires_at_ms` payload key, the injectable clock, read-side
//! hiding (inside the candidate filter, before top-k) and `purge_expired` (ordinary deletes).

use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};
use tempfile::TempDir;
use ultrafine_vec::wal::{read_manifest, replay_wal, wal_file_name, WalOp};
use ultrafine_vec::{
    FieldIndexType, FilterExpr, ManualClock, Metric, SearchOptions, StoreConfig, UltrafineError,
    UpsertRecord, VerifiedStore,
};

const DIM: usize = 8;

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

fn rec(i: usize, payload: Value) -> UpsertRecord {
    UpsertRecord {
        id: Some(format!("r{i}")),
        doc_id: None,
        vector: vec_for(i as u64),
        payload,
        sparse: None,
    }
}

/// `r{i}` expires at `10 * i` for odd `i`; even records never expire.
fn ttl_payload(i: usize) -> Value {
    if i % 2 == 1 {
        json!({"i": i, "expires_at_ms": 10 * i as u64})
    } else {
        json!({"i": i})
    }
}

fn mem_with_clock(clock: &Arc<ManualClock>) -> VerifiedStore {
    let s = VerifiedStore::new("m", None, Metric::Cosine, None, false, false).unwrap();
    s.set_clock(clock.clone());
    s
}

fn open(dir: &Path, clock: &Arc<ManualClock>) -> VerifiedStore {
    let s = VerifiedStore::open_or_create_with_config(
        "s",
        dir,
        None,
        Metric::Cosine,
        true,
        true,
        StoreConfig::default(),
    )
    .unwrap();
    s.set_clock(clock.clone());
    s
}

fn ids(store: &VerifiedStore, filter: Option<&FilterExpr>) -> Vec<String> {
    store
        .try_list(filter, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect()
}

fn hit_ids(store: &VerifiedStore, q: &[f32], opts: &SearchOptions) -> Vec<(String, u64)> {
    store
        .search(q, opts)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id, h.score.to_bits()))
        .collect()
}

/// Visible ids at `now` by brute force over the payload rule.
fn expected_visible(n: usize, now: u64) -> Vec<String> {
    (0..n)
        .filter(|&i| i % 2 == 0 || 10 * i as u64 > now)
        .map(|i| format!("r{i}"))
        .collect()
}

#[test]
fn reads_hide_expired_records_everywhere() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    let n = 20;
    store
        .upsert((0..n).map(|i| rec(i, ttl_payload(i))).collect())
        .unwrap();
    let even = FilterExpr::from_json(r#"{"op":"gte","key":"i","value":0}"#).unwrap();
    for now in [0u64, 9, 10, 55, 99, 190, 1000] {
        clock.set(now);
        let want = expected_visible(n, now);
        assert_eq!(ids(&store, None), want, "list now={now}");
        assert_eq!(ids(&store, Some(&even)), want, "filtered list now={now}");
        assert_eq!(store.count(None).unwrap(), want.len());
        assert_eq!(store.count(Some(&even)).unwrap(), want.len());
        assert_eq!(store.len(), want.len());
        assert_eq!(store.info().count, want.len());
        let st = store.stats();
        assert_eq!(st.count, want.len());
        assert_eq!(st.ttl_records, n / 2);
        assert_eq!(
            st.count + st.tombstones + st.expired_unpurged,
            st.total_slots
        );
        let all: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
        let got: Vec<String> = store
            .try_get_many(&all)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(got, want);
        for i in 0..n {
            let id = format!("r{i}");
            assert_eq!(
                store.try_get(&id).unwrap().is_some(),
                want.contains(&id),
                "get {id} now={now}"
            );
        }
        let mut paged = Vec::new();
        let mut cursor = None;
        loop {
            let page = store.list_page(None, 3, cursor, false).unwrap();
            paged.extend(page.records.into_iter().map(|r| r.id));
            match page.next {
                Some(c) => cursor = Some(c),
                None => break,
            }
        }
        assert_eq!(paged, want, "list_page now={now}");
        let fpage = store.list_page(Some(&even), 1000, None, false).unwrap();
        let fids: Vec<String> = fpage.records.into_iter().map(|r| r.id).collect();
        assert_eq!(fids, want);
    }
}

#[test]
fn search_hides_expired_before_top_k() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    let n = 40;
    store
        .upsert((0..n).map(|i| rec(i, ttl_payload(i))).collect())
        .unwrap();
    let reference = VerifiedStore::new("ref", None, Metric::Cosine, None, false, false).unwrap();
    let q = vec_for(999);
    for now in [0u64, 15, 150, 10_000] {
        clock.set(now);
        let visible = expected_visible(n, now);
        reference.clear().unwrap();
        reference
            .upsert(
                (0..n)
                    .filter(|i| visible.contains(&format!("r{i}")))
                    .map(|i| rec(i, json!({"i": i})))
                    .collect(),
            )
            .unwrap();
        for k in [1usize, 5, 25, 100] {
            let opts = SearchOptions {
                k,
                ..SearchOptions::default()
            };
            let got = hit_ids(&store, &q, &opts);
            assert_eq!(got.len(), k.min(visible.len()), "k={k} now={now}");
            assert_eq!(got, hit_ids(&reference, &q, &opts), "k={k} now={now}");
            let mmr: Vec<String> = store
                .search_mmr(&q, 20, 0.5, &opts)
                .unwrap()
                .hits
                .into_iter()
                .map(|h| h.id)
                .collect();
            assert!(mmr.iter().all(|id| visible.contains(id)));
            assert_eq!(mmr.len(), k.min(visible.len()));
            let filtered = SearchOptions {
                k,
                allowed_ids: Some((0..n).map(|i| format!("r{i}")).collect()),
                filter: Some(FilterExpr::from_json(r#"{"op":"gte","key":"i","value":0}"#).unwrap()),
                ..SearchOptions::default()
            };
            assert_eq!(hit_ids(&store, &q, &filtered), got);
            let batch = store.search_batch(std::slice::from_ref(&q), &opts).unwrap();
            assert_eq!(batch[0].hits.len(), got.len());
        }
    }
}

#[test]
fn expired_records_cannot_be_updated_but_can_be_replaced() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    store
        .upsert(vec![rec(1, json!({"expires_at_ms": 100}))])
        .unwrap();
    // Extend the TTL while visible.
    assert!(store
        .patch_payload("r1", json!({"expires_at_ms": 200}))
        .unwrap());
    clock.set(150);
    assert!(store.try_get("r1").unwrap().is_some());
    clock.set(200);
    assert!(store.try_get("r1").unwrap().is_none());
    assert!(!store.patch_payload("r1", json!({"a": 1})).unwrap());
    assert!(!store.update("r1", None, Some(json!({}))).unwrap());
    assert!(!store.update("r1", Some(&vec_for(5)), None).unwrap());
    // Upsert resurrects it (a new record), now without expiry.
    store.upsert(vec![rec(1, json!({"v": 2}))]).unwrap();
    assert_eq!(
        store.try_get("r1").unwrap().unwrap().payload,
        json!({"v": 2})
    );
    // Removing the key with a merge-patch null clears the expiry.
    store
        .patch_payload("r1", json!({"expires_at_ms": 300}))
        .unwrap();
    store
        .patch_payload("r1", json!({"expires_at_ms": null}))
        .unwrap();
    clock.set(u64::MAX);
    assert!(store.try_get("r1").unwrap().is_some());
    assert_eq!(store.stats().ttl_records, 0);
    // update() replacing the payload re-derives the expiry.
    store
        .update("r1", None, Some(json!({"expires_at_ms": 5})))
        .unwrap();
    assert!(store.try_get("r1").unwrap().is_none());
    // delete() still removes an expired-but-unpurged record.
    assert_eq!(store.delete(&["r1".to_string()]).unwrap(), 1);
    assert_eq!(store.stats().total_slots - store.stats().tombstones, 0);
}

#[test]
fn invalid_expiry_is_rejected_before_writing() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    for bad in [json!(-1), json!(1.5), json!("1"), json!(true)] {
        let err = store
            .upsert(vec![
                rec(0, json!({})),
                rec(1, json!({ "expires_at_ms": bad.clone() })),
            ])
            .unwrap_err();
        assert!(matches!(err, UltrafineError::InvalidParameter(_)), "{err}");
        assert_eq!(store.len(), 0);
    }
    store.upsert(vec![rec(0, json!({}))]).unwrap();
    let bad = json!({"expires_at_ms": "soon"});
    assert!(store.patch_payload("r0", bad.clone()).is_err());
    assert!(store.update("r0", None, Some(bad.clone())).is_err());
    assert!(store
        .upsert_f64(vec![ultrafine_vec::UpsertRecordF64 {
            id: Some("f".into()),
            doc_id: None,
            vector: vec![1.0; DIM],
            payload: bad.clone(),
            sparse: None,
        }])
        .is_err());
    let page = store.list_page(None, 10, None, true).unwrap();
    let exact = ultrafine_vec::ExactRecord {
        id: "x".into(),
        doc_id: None,
        vector: page.vectors.unwrap()[0].clone(),
        payload: bad,
        sparse: None,
    };
    assert!(store.upsert_exact(vec![exact]).is_err());
    assert_eq!(store.try_get("r0").unwrap().unwrap().payload, json!({}));
    assert_eq!(store.len(), 1);
}

#[test]
fn purge_emits_plain_deletes_and_is_unobservable() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(0));
    let n = 30;
    {
        let store = open(tmp.path(), &clock);
        store
            .upsert((0..n).map(|i| rec(i, ttl_payload(i))).collect())
            .unwrap();
        store.checkpoint().unwrap();
        clock.set(100);
        let q = vec_for(7);
        let opts = SearchOptions {
            k: 10,
            ..SearchOptions::default()
        };
        let before_hits = hit_ids(&store, &q, &opts);
        let before_list = ids(&store, None);
        assert_eq!(store.stats().expired_unpurged, 5); // r1, r3, ..., r9
        assert_eq!(store.purge_expired().unwrap(), 5);
        assert_eq!(store.purge_expired().unwrap(), 0);
        assert_eq!(store.stats().expired_unpurged, 0);
        assert_eq!(store.stats().tombstones, 5);
        // Unobservable at `now` and at every later time.
        assert_eq!(hit_ids(&store, &q, &opts), before_hits);
        assert_eq!(ids(&store, None), before_list);

        let manifest = read_manifest(tmp.path()).unwrap();
        let wal = replay_wal(
            &tmp.path().join(wal_file_name(manifest.gen_id)),
            manifest.gen_id,
            manifest.last_seq,
        )
        .unwrap();
        let mut deleted: Vec<String> = wal
            .ops
            .iter()
            .map(|op| match op {
                WalOp::Delete { id } => id.clone(),
                other => panic!("purge wrote a non-Delete op: {other:?}"),
            })
            .collect();
        deleted.sort();
        assert_eq!(deleted, ["r1", "r3", "r5", "r7", "r9"]);
    }
    // WAL replay reproduces the purge; the remaining expiries are still tracked.
    let store = open(tmp.path(), &clock);
    assert_eq!(store.stats().tombstones, 5);
    assert_eq!(ids(&store, None), expected_visible(n, 100));
    clock.set(1000);
    assert_eq!(ids(&store, None), expected_visible(n, 1000));
    store.close().unwrap();

    let ro = VerifiedStore::open_readonly(tmp.path(), true).unwrap();
    ro.set_clock(clock.clone());
    assert_eq!(ids(&ro, None), expected_visible(n, 1000));
    assert!(matches!(
        ro.purge_expired(),
        Err(UltrafineError::ReadOnlyStore { .. })
    ));
}

/// Differential form of Lean `purge_sound`: for random stores, a purge at `t` leaves every
/// read at `t' >= t` unchanged (search hits incl. score bits, list, count, get).
#[test]
fn purge_at_t_is_invisible_at_every_later_time() {
    for seed in 0..12u64 {
        let clock_a = Arc::new(ManualClock::new(0));
        let clock_b = Arc::new(ManualClock::new(0));
        let a = mem_with_clock(&clock_a);
        let b = mem_with_clock(&clock_b);
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let n = 60;
        let records: Vec<UpsertRecord> = (0..n)
            .map(|i| {
                let payload = match next(3) {
                    0 => json!({"i": i}),
                    _ => json!({"i": i, "expires_at_ms": next(100)}),
                };
                rec(i, payload)
            })
            .collect();
        a.upsert(records.clone()).unwrap();
        b.upsert(records).unwrap();
        // Some overwrites / deletes / payload patches for history.
        for _ in 0..10 {
            let id = format!("r{}", next(n as u64));
            match next(3) {
                0 => {
                    a.delete(std::slice::from_ref(&id)).unwrap();
                    b.delete(&[id]).unwrap();
                }
                1 => {
                    let p = json!({"expires_at_ms": next(100)});
                    a.patch_payload(&id, p.clone()).unwrap();
                    b.patch_payload(&id, p).unwrap();
                }
                _ => {
                    let i: usize = id[1..].parse().unwrap();
                    let r = rec(i + 1000, json!({"expires_at_ms": next(100)}));
                    let r = UpsertRecord { id: Some(id), ..r };
                    a.upsert(vec![r.clone()]).unwrap();
                    b.upsert(vec![r]).unwrap();
                }
            }
        }
        let t = next(100);
        clock_b.set(t);
        b.purge_expired().unwrap();
        let q = vec_for(seed + 77);
        let all: Vec<String> = (0..n).map(|i| format!("r{i}")).collect();
        for t2 in [t, t + 1, t + 17, 200] {
            clock_a.set(t2);
            clock_b.set(t2);
            for k in [1usize, 7, 100] {
                let opts = SearchOptions {
                    k,
                    ..SearchOptions::default()
                };
                assert_eq!(hit_ids(&a, &q, &opts), hit_ids(&b, &q, &opts));
            }
            assert_eq!(ids(&a, None), ids(&b, None), "seed={seed} t={t} t2={t2}");
            assert_eq!(a.count(None).unwrap(), b.count(None).unwrap());
            assert_eq!(a.try_get_many(&all).unwrap(), b.try_get_many(&all).unwrap());
        }
    }
}

#[test]
fn expiries_survive_checkpoint_compaction_and_legacy_state() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(0));
    let n = 24;
    {
        let store = open(tmp.path(), &clock);
        store
            .upsert((0..n).map(|i| rec(i, ttl_payload(i))).collect())
            .unwrap();
        store.delete(&["r0".into(), "r3".into()]).unwrap();
        store.checkpoint().unwrap();
    }
    let want = |now| -> Vec<String> {
        expected_visible(n, now)
            .into_iter()
            .filter(|id| id != "r0" && id != "r3")
            .collect()
    };
    {
        let store = open(tmp.path(), &clock);
        clock.set(50);
        assert_eq!(ids(&store, None), want(50));
        store.compact().unwrap();
        assert_eq!(ids(&store, None), want(50));
        clock.set(130);
        assert_eq!(ids(&store, None), want(130));
        assert_eq!(store.stats().ttl_records, 11);
    }
    // Reopen after compaction: expiries were persisted with renumbered slots.
    let store = open(tmp.path(), &clock);
    assert_eq!(ids(&store, None), want(130));
    store
        .create_payload_index("i", FieldIndexType::Integer)
        .unwrap();
    store.close().unwrap();

    // A pre-TTL `store_state.json` has no `expiries`: the loader rebuilds them by scanning
    // payloads, with and without an opt-in metadata index (which already scans).
    for drop_index in [false, true] {
        let manifest = read_manifest(tmp.path()).unwrap();
        let state_path = tmp
            .path()
            .join(format!("gen_{:06}", manifest.gen_id))
            .join("store_state.json");
        let mut state: Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
        state.as_object_mut().unwrap().remove("expiries");
        if drop_index {
            state["indexed_fields"] = json!([]);
        }
        std::fs::write(&state_path, serde_json::to_vec(&state).unwrap()).unwrap();
        let store = open(tmp.path(), &clock);
        assert_eq!(ids(&store, None), want(130), "drop_index={drop_index}");
        assert_eq!(store.stats().ttl_records, 11);
        store.checkpoint().unwrap();
    }

    // A persisted expiry pointing at a dead slot is corruption.
    let manifest = read_manifest(tmp.path()).unwrap();
    let state_path = tmp
        .path()
        .join(format!("gen_{:06}", manifest.gen_id))
        .join("store_state.json");
    let mut state: Value =
        serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
    state["expiries"] = json!([[9999, 1]]);
    std::fs::write(&state_path, serde_json::to_vec(&state).unwrap()).unwrap();
    let err = VerifiedStore::open_readonly(tmp.path(), true)
        .err()
        .expect("dead-slot expiry must fail to load");
    assert!(matches!(err, UltrafineError::CorruptIndex(_)), "{err}");
}

#[test]
fn wal_replay_and_clear_track_expiry() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(0));
    {
        let store = open(tmp.path(), &clock);
        store
            .upsert(vec![
                rec(1, json!({"expires_at_ms": 10})),
                rec(2, json!({"expires_at_ms": 20})),
            ])
            .unwrap();
        store
            .patch_payload("r2", json!({"expires_at_ms": 5}))
            .unwrap();
        store
            .update("r1", None, Some(json!({"expires_at_ms": 30})))
            .unwrap();
    }
    let store = open(tmp.path(), &clock);
    clock.set(6);
    assert_eq!(ids(&store, None), ["r1"]);
    clock.set(30);
    assert!(ids(&store, None).is_empty());
    store.clear().unwrap();
    assert_eq!(store.stats().ttl_records, 0);
    store
        .upsert(vec![rec(3, json!({"expires_at_ms": 40}))])
        .unwrap();
    drop(store);
    // A replayed Clear also resets the expiry index.
    let store = open(tmp.path(), &clock);
    assert_eq!(store.stats().ttl_records, 1);
    assert_eq!(ids(&store, None), ["r3"]);
    assert_eq!(store.now_ms(), 30);
}
