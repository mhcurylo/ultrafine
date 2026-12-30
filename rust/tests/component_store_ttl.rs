//! TTL as data: the reserved `expires_at_ms` payload key, the injectable clock, read-side
//! hiding (inside the candidate filter, before top-k) and `purge_expired` (ordinary deletes).

use crate::common;
use common::SearchRows;
use common::ids::{IdName, rid, rids};
use common::{cases, mmr_of};
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::{read_manifest, wal_file_name};
use ultrafine_vec::disk::wal::{WalOp, replay_wal};
use ultrafine_vec::{
    Clock, FieldIndexType, FilterExpr, ManualClock, Metric, Payload, SearchOptions, UltrafineError,
    UpsertRecord, VerifiedStore, payload,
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

fn rec(i: usize, payload: Payload) -> UpsertRecord {
    UpsertRecord::new(vec_for(i as u64))
        .with_id(rid(format!("r{i}")))
        .with_payload(payload)
}

/// `r{i}` expires at `10 * i` for odd `i`; even records never expire.
fn ttl_payload(i: usize) -> Payload {
    if i % 2 == 1 {
        payload!({"i": i, "expires_at_ms": 10 * i as u64})
    } else {
        payload!({"i": i})
    }
}

fn mem_with_clock(clock: &Arc<ManualClock>) -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("m")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    s.set_clock(clock.clone());
    s
}

fn open(dir: &Path, clock: &Arc<ManualClock>) -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("s")
        .metric(Metric::Cosine)
        .open_or_create(dir)
        .unwrap();
    s.set_clock(clock.clone());
    s
}

fn ids(store: &VerifiedStore, filter: Option<&FilterExpr>) -> Vec<String> {
    store
        .list(filter, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id.name())
        .collect()
}

fn hit_ids(store: &VerifiedStore, q: &[f32], opts: &SearchOptions) -> Vec<(String, u64)> {
    store
        .search(q, opts)
        .unwrap()
        .hits
        .into_iter()
        .map(|h| (h.id.name(), h.score.to_bits()))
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
            .get_many(&rids(&all))
            .unwrap()
            .into_iter()
            .map(|r| r.id.name())
            .collect();
        assert_eq!(got, want);
        for i in 0..n {
            let id = format!("r{i}");
            assert_eq!(
                store.get(rid(&id)).unwrap().is_some(),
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
        assert_eq!(paged, rids(&want), "list_page now={now}");
        let fpage = store.list_page(Some(&even), 1000, None, false).unwrap();
        let fids: Vec<String> = fpage.records.into_iter().map(|r| r.id.name()).collect();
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
    let reference = VerifiedStore::options()
        .name("ref")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let q = vec_for(999);
    for now in [0u64, 15, 150, 10_000] {
        clock.set(now);
        let visible = expected_visible(n, now);
        reference.clear().unwrap();
        reference
            .upsert(
                (0..n)
                    .filter(|i| visible.contains(&format!("r{i}")))
                    .map(|i| rec(i, payload!({"i": i})))
                    .collect(),
            )
            .unwrap();
        for k in [1usize, 5, 25, 100] {
            let opts = SearchOptions::default().with_k(k);
            let got = hit_ids(&store, &q, &opts);
            assert_eq!(got.len(), k.min(visible.len()), "k={k} now={now}");
            assert_eq!(got, hit_ids(&reference, &q, &opts), "k={k} now={now}");
            let mmr: Vec<String> = store
                .search_mmr(&q, &mmr_of(&opts, 20, 0.5))
                .unwrap()
                .hits
                .into_iter()
                .map(|h| h.id.name())
                .collect();
            assert!(mmr.iter().all(|id| visible.contains(id)));
            assert_eq!(mmr.len(), k.min(visible.len()));
            let filtered = SearchOptions::default()
                .with_k(k)
                .with_allowed_ids(rids((0..n).map(|i| format!("r{i}"))))
                .with_filter(FilterExpr::from_json(r#"{"op":"gte","key":"i","value":0}"#).unwrap());
            assert_eq!(hit_ids(&store, &q, &filtered), got);
            let batch = store.search_rows(std::slice::from_ref(&q), &opts).unwrap();
            assert_eq!(batch[0].hits.len(), got.len());
        }
    }
}

#[test]
fn expired_records_cannot_be_updated_but_can_be_replaced() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    store
        .upsert(vec![rec(1, payload!({"expires_at_ms": 100}))])
        .unwrap();
    // Extend the TTL while visible.
    assert!(
        store
            .patch_payload(rid("r1"), payload!({"expires_at_ms": 200}))
            .unwrap()
    );
    clock.set(150);
    assert!(store.get(rid("r1")).unwrap().is_some());
    clock.set(200);
    assert!(store.get(rid("r1")).unwrap().is_none());
    assert!(!store.patch_payload(rid("r1"), payload!({"a": 1})).unwrap());
    assert!(!store.update_payload(rid("r1"), payload!({})).unwrap());
    assert!(!store.update_vector(rid("r1"), &vec_for(5)).unwrap());
    // Upsert resurrects it (a new record), without expiry.
    store.upsert(vec![rec(1, payload!({"v": 2}))]).unwrap();
    assert_eq!(
        store.get(rid("r1")).unwrap().unwrap().payload,
        payload!({"v": 2})
    );
    // Removing the key with a merge-patch null clears the expiry.
    store
        .patch_payload(rid("r1"), payload!({"expires_at_ms": 300}))
        .unwrap();
    store
        .patch_payload(rid("r1"), payload!({"expires_at_ms": null}))
        .unwrap();
    clock.set(u64::MAX);
    assert!(store.get(rid("r1")).unwrap().is_some());
    assert_eq!(store.stats().ttl_records, 0);
    // update() replacing the payload re-derives the expiry.
    store
        .update_payload(rid("r1"), payload!({"expires_at_ms": 5}))
        .unwrap();
    assert!(store.get(rid("r1")).unwrap().is_none());
    // delete() still removes an expired-but-unpurged record.
    assert_eq!(store.delete(&[rid("r1")]).unwrap(), 1);
    assert_eq!(store.stats().total_slots - store.stats().tombstones, 0);
}

#[test]
fn invalid_expiry_is_rejected_before_writing() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    for bad in [json!(-1), json!(1.5), json!("1"), json!(true)] {
        let err = store
            .upsert(vec![
                rec(0, payload!({})),
                rec(1, payload!({ "expires_at_ms": bad.clone() })),
            ])
            .unwrap_err();
        assert!(matches!(err, UltrafineError::InvalidParameter(_)), "{err}");
        assert_eq!(store.len(), 0);
    }
    store.upsert(vec![rec(0, payload!({}))]).unwrap();
    let bad = payload!({"expires_at_ms": "soon"});
    assert!(store.patch_payload(rid("r0"), bad.clone()).is_err());
    assert!(store.update_payload(rid("r0"), bad.clone()).is_err());
    assert!(
        store
            .upsert(vec![
                ultrafine_vec::UpsertRecord::<f64>::new(vec![1.0; DIM])
                    .with_id(rid("f"))
                    .with_payload(bad.clone())
            ])
            .is_err()
    );
    let page = store.list_page(None, 10, None, true).unwrap();
    let exact = ultrafine_vec::ExactRecord::new(rid("x"), page.vectors.unwrap()[0].clone())
        .with_payload(bad);
    assert!(store.upsert_exact(vec![exact]).is_err());
    assert_eq!(store.get(rid("r0")).unwrap().unwrap().payload, payload!({}));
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
        let opts = SearchOptions::default().with_k(10);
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
                WalOp::Delete { id } => id.name(),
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

    let ro = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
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
                    0 => payload!({"i": i}),
                    _ => payload!({"i": i, "expires_at_ms": next(100)}),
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
                    a.delete(&[rid(&id)]).unwrap();
                    b.delete(&[rid(id)]).unwrap();
                }
                1 => {
                    let p = payload!({"expires_at_ms": next(100)});
                    a.patch_payload(rid(&id), p.clone()).unwrap();
                    b.patch_payload(rid(&id), p).unwrap();
                }
                _ => {
                    let i: usize = id[1..].parse().unwrap();
                    let r = rec(i + 1000, payload!({"expires_at_ms": next(100)}));
                    let r = r.with_id(rid(id));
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
                let opts = SearchOptions::default().with_k(k);
                assert_eq!(hit_ids(&a, &q, &opts), hit_ids(&b, &q, &opts));
            }
            assert_eq!(ids(&a, None), ids(&b, None), "seed={seed} t={t} t2={t2}");
            assert_eq!(a.count(None).unwrap(), b.count(None).unwrap());
            assert_eq!(
                a.get_many(&rids(&all)).unwrap(),
                b.get_many(&rids(&all)).unwrap()
            );
        }
    }
}

#[test]
fn expiries_survive_checkpoint_and_compaction() {
    let tmp = TempDir::new().unwrap();
    let clock = Arc::new(ManualClock::new(0));
    let n = 24;
    {
        let store = open(tmp.path(), &clock);
        store
            .upsert((0..n).map(|i| rec(i, ttl_payload(i))).collect())
            .unwrap();
        store.delete(&[rid("r0"), rid("r3")]).unwrap();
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
    // Reopen with a metadata index (the loader scans payloads for it): expiries unchanged.
    let store = open(tmp.path(), &clock);
    assert_eq!(ids(&store, None), want(130));
    assert_eq!(store.stats().ttl_records, 11);
    store.close().unwrap();

    // A persisted expiry pointing at a dead slot is corruption.
    let manifest = read_manifest(tmp.path()).unwrap();
    let gen_path = tmp.path().join(format!("gen_{:06}", manifest.gen_id));
    let mut state = ultrafine_vec::disk::segment::read(&gen_path).unwrap();
    state.expiries = vec![(9999, 1)];
    ultrafine_vec::disk::segment::write(&gen_path, &state).unwrap();
    let err = VerifiedStore::options()
        .open_readonly(tmp.path())
        .expect_err("dead-slot expiry must fail to load");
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
                rec(1, payload!({"expires_at_ms": 10})),
                rec(2, payload!({"expires_at_ms": 20})),
            ])
            .unwrap();
        store
            .patch_payload(rid("r2"), payload!({"expires_at_ms": 5}))
            .unwrap();
        store
            .update_payload(rid("r1"), payload!({"expires_at_ms": 30}))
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
        .upsert(vec![rec(3, payload!({"expires_at_ms": 40}))])
        .unwrap();
    drop(store);
    // A replayed Clear also resets the expiry index.
    let store = open(tmp.path(), &clock);
    assert_eq!(store.stats().ttl_records, 1);
    assert_eq!(ids(&store, None), ["r3"]);
    assert_eq!(store.now_ms(), 30);
}

#[derive(Debug, Clone)]
enum TtlOp {
    Upsert(usize, Option<u64>),
    SetPayload(usize, Option<u64>),
    Delete(usize),
    /// Hold a snapshot, so later writes go to the expiry Delta.
    Pin,
    Unpin,
    /// Single-row upserts of new ids past the fold size, under a pin.
    Burst(u64),
    Advance(u64),
    Purge,
    Compact,
}

fn ttl_op() -> impl proptest::strategy::Strategy<Value = TtlOp> {
    use proptest::prelude::*;
    let exp = prop::option::of(0u64..400);
    prop_oneof![
        3 => (0usize..40, exp.clone()).prop_map(|(i, e)| TtlOp::Upsert(i, e)),
        3 => (0usize..40, exp).prop_map(|(i, e)| TtlOp::SetPayload(i, e)),
        1 => (0usize..40).prop_map(TtlOp::Delete),
        2 => Just(TtlOp::Pin),
        1 => Just(TtlOp::Unpin),
        1 => (0u64..400).prop_map(TtlOp::Burst),
        2 => (0u64..60).prop_map(TtlOp::Advance),
        1 => Just(TtlOp::Purge),
        1 => Just(TtlOp::Compact),
    ]
}

fn exp_payload(i: usize, e: Option<u64>) -> Payload {
    match e {
        Some(at) => payload!({"i": i, "expires_at_ms": at}),
        None => payload!({"i": i}),
    }
}

fn check_ttl_model(
    store: &VerifiedStore,
    model: &std::collections::HashMap<String, Option<u64>>,
    now: u64,
) {
    let mut want: Vec<String> = model
        .iter()
        .filter(|(_, e)| e.is_none_or(|at| at > now))
        .map(|(id, _)| id.clone())
        .collect();
    want.sort();
    let mut got = ids(store, None);
    got.sort();
    assert_eq!(got, want);
    let st = store.stats();
    assert_eq!(
        st.ttl_records,
        model.values().filter(|e| e.is_some()).count()
    );
    let expired = model
        .values()
        .filter(|e| e.is_some_and(|at| at <= now))
        .count();
    assert_eq!(st.expired_unpurged, expired);
}

proptest::proptest! {
    #![proptest_config(cases(24))]

    /// TTL hiding, counts and purges stay exact while snapshots are held (writes land in the
    /// expiry Delta layers), across folds past the fold size and compaction.
    #[test]
    fn prop_layered_expiry_matches_model(ops in proptest::collection::vec(ttl_op(), 0..30)) {
        let clock = Arc::new(ManualClock::new(100));
        let store = mem_with_clock(&clock);
        let mut model = std::collections::HashMap::new();
        let mut pin = None;
        let mut bursts = 0usize;
        for op in ops {
            match op {
                TtlOp::Upsert(i, e) => {
                    store.upsert(vec![rec(i, exp_payload(i, e))]).unwrap();
                    model.insert(format!("r{i}"), e);
                }
                TtlOp::SetPayload(i, e) => {
                    let id = format!("r{i}");
                    // An expired record is invisible, so `update` leaves it alone.
                    let visible = model.get(&id).is_some_and(|x| x.is_none_or(|at| at > clock.now_ms()));
                    let changed = store.update_payload(rid(&id), exp_payload(i, e)).unwrap();
                    proptest::prop_assert_eq!(changed, visible);
                    if changed {
                        model.insert(id, e);
                    }
                }
                TtlOp::Delete(i) => {
                    let id = format!("r{i}");
                    store.delete(&[rid(&id)]).unwrap();
                    model.remove(&id);
                }
                TtlOp::Pin => pin = Some(store.pin_version()),
                TtlOp::Unpin => pin = None,
                TtlOp::Burst(seed) => {
                    let held = store.pin_version();
                    for k in 0..1100usize {
                        let i = 1000 + bursts * 1100 + k;
                        let e = (k % 3 != 0).then_some(seed + (k as u64 % 300));
                        store.upsert(vec![rec(i, exp_payload(i, e))]).unwrap();
                        model.insert(format!("r{i}"), e);
                    }
                    drop(held);
                    bursts += 1;
                }
                TtlOp::Advance(ms) => clock.advance(ms),
                TtlOp::Purge => {
                    let now = clock.now_ms();
                    let n = store.purge_expired().unwrap();
                    let before = model.len();
                    model.retain(|_, e| e.is_none_or(|at| at > now));
                    proptest::prop_assert_eq!(n, before - model.len());
                }
                TtlOp::Compact => store.compact().unwrap(),
            }
            check_ttl_model(&store, &model, clock.now_ms());
        }
        drop(pin);
    }
}

/// Expiry folds race with writes, payload rewrites, pinned readers and compaction; expiries
/// match the payloads afterwards.
#[test]
fn layered_expiry_survives_concurrent_folds() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let clock = Arc::new(ManualClock::new(0));
    let store = Arc::new(mem_with_clock(&clock));
    let stop = Arc::new(AtomicBool::new(false));
    type Step = Box<dyn Fn(&VerifiedStore, u64) + Send>;
    let spawn = |f: Step| {
        let (store, stop) = (Arc::clone(&store), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut k = 0u64;
            while !stop.load(Ordering::Relaxed) {
                f(&store, k);
                k += 1;
            }
        })
    };
    let threads = [
        spawn(Box::new(|s, _| {
            let _pin = s.pin_version();
            let _ = s.stats();
        })),
        spawn(Box::new(|s, k| {
            let i = ((k * 13) % 4000) as usize;
            let e = (k % 4 != 0).then_some(1 + (k * 7) % 500);
            s.update_payload(rid(format!("r{i}")), exp_payload(i, e))
                .unwrap();
        })),
        spawn(Box::new(|s, _| {
            s.compact().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(15));
        })),
    ];
    let mut pin = store.pin_version();
    for k in 0..12_000usize {
        if k % 1000 == 0 {
            pin = store.pin_version();
        }
        let i = k % 4000;
        let e = (k % 3 != 0).then_some(1 + (k as u64 * 11) % 500);
        store.upsert(vec![rec(i, exp_payload(i, e))]).unwrap();
        if k % 5 == 0 {
            store
                .delete(&[rid(format!("r{}", (k * 7) % 4000))])
                .unwrap();
        }
    }
    drop(pin);
    stop.store(true, Ordering::Relaxed);
    for t in threads {
        t.join().unwrap();
    }
    let model: std::collections::HashMap<String, Option<u64>> = (0..4000)
        .filter_map(|i| store.get(rid(format!("r{i}"))).unwrap())
        .map(|r| {
            (
                r.id.name(),
                r.payload.get("expires_at_ms").and_then(Value::as_u64),
            )
        })
        .collect();
    for now in [0, 250, 600] {
        clock.set(now);
        check_ttl_model(&store, &model, now);
    }
}

/// Rewriting the expiry of every row while a snapshot is held fills the expiry Delta until a
/// fold is due (Delta slots >= live rows); the fold installs a new Main while the snapshot is
/// still held. Expiries read the same before, during and after the fold, and as time passes.
#[test]
fn expiry_delta_folds_under_a_held_snapshot() {
    let clock = Arc::new(ManualClock::new(100));
    let store = mem_with_clock(&clock);
    let n = 1500;
    let mut model = std::collections::HashMap::new();
    store
        .upsert(
            (0..n)
                .map(|i| rec(i, exp_payload(i, Some(1000 + i as u64))))
                .collect(),
        )
        .unwrap();
    for i in 0..n {
        model.insert(format!("r{i}"), Some(1000 + i as u64));
    }
    let pin = store.pin_version();
    for i in 0..n {
        let e = (!i.is_multiple_of(3)).then_some(150 + (i as u64 % 200));
        assert!(
            store
                .update_payload(rid(format!("r{i}")), exp_payload(i, e))
                .unwrap()
        );
        model.insert(format!("r{i}"), e);
        if i % 300 == 0 {
            check_ttl_model(&store, &model, 100);
        }
    }
    check_ttl_model(&store, &model, 100);
    clock.set(250);
    check_ttl_model(&store, &model, 250);
    drop(pin);
    let e = Some(400);
    assert!(store.update_payload(rid("r3"), exp_payload(3, e)).unwrap());
    model.insert("r3".to_string(), e);
    check_ttl_model(&store, &model, 250);
    clock.set(500);
    check_ttl_model(&store, &model, 500);
}

/// Candidate-side expiry pruning (`remove_expired_from` and `filter_expired_cow`) matches the
/// ground-truth model across small and large candidate sets, exact keyword bitmaps (disjoint,
/// few expired, and > 256 expired), allow-lists, empty candidate sets, and active Delta overrides.
#[test]
fn expired_pruning_matches_model_across_candidate_sizes_and_deltas() {
    let clock = Arc::new(ManualClock::new(0));
    let store = mem_with_clock(&clock);
    store
        .create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("grp", FieldIndexType::Integer)
        .unwrap();

    // 1,600 rows:
    // - tag "clean": 20 rows, never expire (exercises borrowed exact_bitmap with 0 expired hits)
    // - tag "few": 20 rows, 5 expire at t=100 (exact_bitmap with <=256 expired hits)
    // - tag "many": 400 rows, 300 expire at t=100 (exact_bitmap with >256 expired hits)
    // - tag "bulk": 1,160 rows, 1,000 expire at t=100 (pushes expired count > small candidate sets)
    let mut recs = Vec::with_capacity(1600);
    let mut model = std::collections::HashMap::new();
    for i in 0..1600usize {
        let (tag, exp) = if i < 20 {
            ("clean", None)
        } else if i < 40 {
            ("few", (i < 25).then_some(100u64))
        } else if i < 440 {
            ("many", (i < 340).then_some(100u64))
        } else {
            ("bulk", (i < 1440).then_some(100u64))
        };
        let mut p = serde_json::json!({ "tag": tag, "grp": (i % 10) as i64 });
        if let Some(e) = exp {
            p["expires_at_ms"] = serde_json::json!(e);
        }
        let payload = Payload::try_from(p).unwrap();
        recs.push(rec(i, payload));
        model.insert(format!("r{i}"), (tag, i % 10, exp));
    }
    store.upsert(recs).unwrap();

    let check_all = |model: &std::collections::HashMap<String, (&str, usize, Option<u64>)>,
                     now: u64| {
        clock.set(now);
        // 1. Exact keyword bitmap filters (clean=0 expired, few=5 expired, many=300 expired, missing=empty).
        for tag in ["clean", "few", "many", "bulk", "missing"] {
            let f = FilterExpr::eq("tag", tag);
            let opts = SearchOptions::default().with_k(2000).with_filter(f);
            let res = store.search(&[1.0f32; 8], &opts).unwrap();
            let got: std::collections::BTreeSet<String> =
                res.hits.iter().map(|h| h.id.name()).collect();
            let want: std::collections::BTreeSet<String> = model
                .iter()
                .filter(|(_, (t, _, e))| *t == tag && e.is_none_or(|t_exp| t_exp > now))
                .map(|(k, _)| k.clone())
                .collect();
            assert_eq!(got, want, "tag={tag} now={now}");
        }
        // 2. Non-exact ordered filter (`grp < 5`, >256 expired hits in matching) and small allow-lists.
        let f_ord = FilterExpr::lt("grp", 5i64);
        let res = store
            .search(
                &[1.0f32; 8],
                &SearchOptions::default().with_k(2000).with_filter(f_ord),
            )
            .unwrap();
        let got: std::collections::BTreeSet<String> =
            res.hits.iter().map(|h| h.id.name()).collect();
        let want: std::collections::BTreeSet<String> = model
            .iter()
            .filter(|(_, (_, g, e))| *g < 5 && e.is_none_or(|t_exp| t_exp > now))
            .map(|(k, _)| k.clone())
            .collect();
        assert_eq!(got, want, "grp<5 now={now}");

        for ids in [
            (0..10usize).collect::<Vec<_>>(),
            (20..30usize).collect::<Vec<_>>(),
            (40..440usize).collect::<Vec<_>>(),
        ] {
            let allowed: Vec<_> = ids.iter().map(|i| rid(format!("r{i}"))).collect();
            let opts = SearchOptions::default()
                .with_k(500)
                .with_allowed_ids(allowed);
            let res = store.search(&[1.0f32; 8], &opts).unwrap();
            let got: std::collections::BTreeSet<String> =
                res.hits.iter().map(|h| h.id.name()).collect();
            let want: std::collections::BTreeSet<String> = ids
                .iter()
                .map(|i| format!("r{i}"))
                .filter(|k| model[k].2.is_none_or(|t_exp| t_exp > now))
                .collect();
            assert_eq!(got, want, "allowed len={} now={now}", ids.len());
        }
    };

    // Main only: 0 expired (t=50) and 1,305 expired (t=100).
    check_all(&model, 50);
    check_all(&model, 100);

    // Pin a snapshot so updates land in the Delta layer: exercise `delta_len() > 0` paths
    // (both `ExpiredUpTo::Many` and `ExpiredUpTo::Bitmap` / `None`).
    // Reset clock before t=100 so r20..r25 are still live when `update_payload` runs.
    clock.set(50);
    let _pin = store.pin_version();
    // Un-expire r20..r25 in Delta; expire r0 in Delta at t=100.
    for i in 20..25 {
        let p =
            Payload::try_from(serde_json::json!({ "tag": "few", "grp": (i % 10) as i64 })).unwrap();
        assert!(store.update_payload(rid(format!("r{i}")), p).unwrap());
        model.get_mut(&format!("r{i}")).unwrap().2 = None;
    }
    let p0 =
        Payload::try_from(serde_json::json!({ "tag": "clean", "grp": 0, "expires_at_ms": 100u64 }))
            .unwrap();
    assert!(store.update_payload(rid("r0"), p0).unwrap());
    model.get_mut("r0").unwrap().2 = Some(100);

    check_all(&model, 50);
    check_all(&model, 100);
}
