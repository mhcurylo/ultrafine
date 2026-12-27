//! Generated operation sequences and generated file damage against a persisted store.
//!
//! `PROPTEST_CASES=5000 cargo test --test it component_store_fuzz` runs longer than the gate does.
//! A failing case is shrunk and its seed is written to `component_store_fuzz.proptest-regressions`:
//! commit that file with the fix.

use crate::common;
use common::cases;
use common::ids::rid;
use common::ufv4;

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Barrier, LazyLock, mpsc};
use std::time::Duration;

use proptest::prelude::*;
use rayon::prelude::*;
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::disk::checksum::write_checksums;
use ultrafine_vec::disk::manifest::{gen_dir_name, read_manifest};
use ultrafine_vec::disk::wal::WAL_HEADER_LEN;
use ultrafine_vec::payload::PAYLOAD_HEADER_LEN;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, FsyncPolicy, HybridSearchOptions, MAX_PAYLOAD_DEPTH, Payload,
    SearchOptions, SparseSearchOptions, SparseVector, StoreOptions, StoreView, ThreadBudget,
    UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 8;
const IDS: usize = 24;
/// Past the 1024 Main slots below which every checkpoint is full, so checkpoints write chunks.
const BASE: usize = 1100;
/// An expiry the system clock does not reach.
const FAR_MS: u64 = 1 << 50;

fn vector(seed: usize) -> Vec<f32> {
    (0..DIM)
        .map(|d| ((seed * 31 + d * 7) % 23) as f32 - 11.5)
        .collect()
}

fn sparse(seed: usize) -> Option<SparseVector> {
    seed.is_multiple_of(3)
        .then(|| SparseVector::new(vec![(seed % 9) as u32, 20], vec![3, 4]).unwrap())
}

#[derive(Clone, Debug, PartialEq)]
struct Row {
    vec: usize,
    sparse: usize,
    payload: Payload,
}

type Model = BTreeMap<String, Row>;

fn record(id: &str, row: &Row) -> UpsertRecord {
    let r = UpsertRecord::new(vector(row.vec))
        .with_id(rid(id))
        .with_payload(row.payload.clone());
    match sparse(row.sparse) {
        Some(s) => r.with_sparse(s),
        None => r,
    }
}

#[derive(Clone, Debug)]
enum Op {
    Upsert(Vec<(usize, usize, Payload)>),
    UpdateVector(usize, usize),
    UpdatePayload(usize, Payload),
    Patch(usize, Payload),
    Delete(Vec<usize>),
    DeleteByTag(u8),
    Clear,
    CreateIndex(&'static str, FieldIndexType),
    DropIndex(&'static str),
    Checkpoint,
    Compact,
    Cluster(Option<&'static str>),
    Backup,
    /// Open a view; it must still show this state at the end.
    View,
    Reopen,
}

/// Payloads whose `tag` and `n` take every JSON type an index keys and some that it does not.
fn payload_strategy(repeats: bool) -> impl Strategy<Value = Payload> {
    let tag = prop_oneof![
        4 => (0u8..4).prop_map(|t| json!(format!("t{t}"))),
        1 => Just(json!(["t0", "t1"])),
        1 => Just(if repeats { json!(["t2", "t2"]) } else { json!(["t2", 7]) }),
        1 => Just(json!("2024-01-01T00:00:00Z")),
        1 => Just(Value::Null),
        1 => Just(json!({"t": 1})),
    ];
    let n = prop_oneof![
        3 => (-5i64..5).prop_map(|n| json!(n)),
        1 => Just(json!(-0.0)),
        1 => Just(json!(2.5)),
        1 => Just(json!(u64::MAX)),
        1 => Just(json!(true)),
        1 => Just(json!([3, 3])),
        1 => Just(json!("x")),
    ];
    (tag, n, any::<bool>()).prop_map(|(tag, n, ttl)| {
        if ttl {
            payload!({"tag": tag, "n": n, "expires_at_ms": FAR_MS})
        } else {
            payload!({"tag": tag, "n": n})
        }
    })
}

fn ops(repeats: bool) -> impl Strategy<Value = Vec<Op>> {
    let p = move || payload_strategy(repeats);
    let field = || prop_oneof![Just("tag"), Just("n")];
    let kind = prop_oneof![
        Just(FieldIndexType::Keyword),
        Just(FieldIndexType::Integer),
        Just(FieldIndexType::Float),
        Just(FieldIndexType::Bool),
        Just(FieldIndexType::Datetime),
    ];
    let op = prop_oneof![
        6 => prop::collection::vec((0..IDS, 0usize..50, p()), 1..5).prop_map(Op::Upsert),
        3 => (0..IDS, 0usize..50).prop_map(|(i, v)| Op::UpdateVector(i, v)),
        3 => (0..IDS, p()).prop_map(|(i, p)| Op::UpdatePayload(i, p)),
        3 => (0..IDS, p()).prop_map(|(i, p)| Op::Patch(i, p)),
        3 => prop::collection::vec(0..IDS, 1..4).prop_map(Op::Delete),
        1 => (0u8..4).prop_map(Op::DeleteByTag),
        1 => Just(Op::Clear),
        2 => (field(), kind).prop_map(|(f, k)| Op::CreateIndex(f, k)),
        1 => field().prop_map(Op::DropIndex),
        3 => Just(Op::Checkpoint),
        1 => Just(Op::Compact),
        1 => prop_oneof![Just(None), Just(Some("tag"))].prop_map(Op::Cluster),
        1 => Just(Op::Backup),
        2 => Just(Op::View),
        2 => Just(Op::Reopen),
    ];
    prop::collection::vec(op, 1..40)
}

/// What `patch_payload` documents: keys are set, and objects on both sides are merged.
fn merge(dst: &mut serde_json::Map<String, Value>, patch: &serde_json::Map<String, Value>) {
    for (k, v) in patch {
        match (dst.get_mut(k), v) {
            (Some(Value::Object(d)), Value::Object(p)) => merge(d, p),
            _ => {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
}

fn filters() -> [FilterExpr; 5] {
    let t = |s: &str| FilterExpr::Any {
        key: "tag".into(),
        values: vec![s.into()],
    };
    [
        FilterExpr::eq("tag", json!("t1")),
        t("t2"),
        FilterExpr::gte("n", json!(0)),
        FilterExpr::Not {
            filter: Box::new(t("t0")),
        },
        FilterExpr::And {
            filters: vec![
                FilterExpr::gte("n", json!(-2)),
                FilterExpr::lt("n", json!(3)),
            ],
        },
    ]
}

/// The hash of a store that only ever received the model's rows, in id order.
fn model_hash(model: &Model) -> [u8; 32] {
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    s.upsert(model.iter().map(|(id, r)| record(id, r)).collect())
        .unwrap();
    s.state_hash(Some(0)).unwrap()
}

/// `$s` (a store or a view) holds exactly the rows of `$model`.
macro_rules! assert_state {
    ($s:expr, $model:expr, $what:expr) => {{
        let (s, model, what) = (&$s, &$model, $what);
        assert_eq!(s.len(), model.len(), "{what}: len");
        for f in filters() {
            let want = model.values().filter(|r| f.matches(&r.payload)).count();
            assert_eq!(s.count(Some(&f)).unwrap(), want, "{what}: {f:?}");
        }
        assert_eq!(
            s.state_hash(Some(0)).unwrap(),
            model_hash(model),
            "{what}: hash"
        );
    }};
}

fn options(policy: FsyncPolicy, mmap: bool) -> StoreOptions {
    VerifiedStore::options()
        .dim(DIM)
        .mmap(mmap)
        .fsync_policy(policy)
}

fn run(ops: &[Op], base: usize, policy: FsyncPolicy, mmap: bool) {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let mut store = options(policy, mmap).open_or_create(&dir).unwrap();
    let mut model = Model::new();
    for i in 0..base {
        let row = Row {
            vec: i,
            sparse: i,
            payload: payload!({"tag": format!("t{}", i % 4), "n": i}),
        };
        model.insert(format!("b{i}"), row);
    }
    if base > 0 {
        store
            .upsert(model.iter().map(|(id, r)| record(id, r)).collect())
            .unwrap();
        store.checkpoint().unwrap();
    }
    let id = |i: usize| format!("k{i}");
    let mut views: Vec<(StoreView, Model)> = Vec::new();
    for (step, op) in ops.iter().enumerate() {
        match op {
            Op::Upsert(rows) => {
                // One row per id: a call with a repeated id is a separate contract.
                let rows: Model = rows
                    .iter()
                    .map(|(i, v, p)| {
                        let row = Row {
                            vec: *v,
                            sparse: *v,
                            payload: p.clone(),
                        };
                        (id(*i), row)
                    })
                    .collect();
                store
                    .upsert(rows.iter().map(|(id, r)| record(id, r)).collect())
                    .unwrap();
                model.extend(rows);
            }
            Op::UpdateVector(i, v) => {
                let row = model.get_mut(&id(*i));
                let hit = store.update_vector(rid(id(*i)), &vector(*v)).unwrap();
                assert_eq!(hit, row.is_some());
                if let Some(r) = row {
                    r.vec = *v;
                }
            }
            Op::UpdatePayload(i, p) => {
                let row = model.get_mut(&id(*i));
                let hit = store.update_payload(rid(id(*i)), p.clone()).unwrap();
                assert_eq!(hit, row.is_some());
                if let Some(r) = row {
                    r.payload = p.clone();
                }
            }
            Op::Patch(i, p) => {
                let row = model.get_mut(&id(*i));
                let hit = store.patch_payload(rid(id(*i)), p.clone()).unwrap();
                assert_eq!(hit, row.is_some());
                if let Some(r) = row {
                    let mut m = r.payload.clone().into_map();
                    merge(&mut m, p);
                    r.payload = Payload::from(m);
                }
            }
            Op::Delete(is) => {
                let ids: Vec<_> = is.iter().map(|i| rid(id(*i))).collect();
                let before = model.len();
                for i in is {
                    model.remove(&id(*i));
                }
                assert_eq!(store.delete(&ids).unwrap(), before - model.len());
            }
            Op::DeleteByTag(t) => {
                let f = FilterExpr::eq("tag", json!(format!("t{t}")));
                let before = model.len();
                model.retain(|_, r| !f.matches(&r.payload));
                assert_eq!(store.delete_by_filter(&f).unwrap(), before - model.len());
            }
            Op::Clear => {
                store.clear().unwrap();
                model.clear();
            }
            Op::CreateIndex(f, k) => store.create_payload_index(f, *k).unwrap(),
            Op::DropIndex(f) => {
                store.drop_payload_index(f).unwrap();
            }
            Op::Checkpoint => store.checkpoint().unwrap(),
            Op::Compact => store.compact().unwrap(),
            Op::Cluster(f) => {
                let indexed = store.list_payload_indexes();
                if let Some(f) = f.filter(|f| indexed.iter().all(|(i, _)| i != f)) {
                    store
                        .create_payload_index(f, FieldIndexType::Keyword)
                        .unwrap();
                }
                store.cluster_by(*f).unwrap();
            }
            Op::Backup => {
                let to = tmp.path().join(format!("backup{step}"));
                store.backup(&to).unwrap();
                assert_state!(options(policy, mmap).load(&to).unwrap(), model, "backup");
            }
            Op::View => views.push((store.view().unwrap(), model.clone())),
            Op::Reopen => {
                // Views share the directory lock, so they end before the store reopens.
                for (v, m) in views.drain(..) {
                    assert_state!(v, m, "view before a reopen");
                }
                drop(store);
                store = options(policy, mmap).load(&dir).unwrap();
            }
        }
        assert_eq!(store.len(), model.len(), "after step {step}: {op:?}");
    }
    assert_state!(store, model, "store");
    for (v, m) in views.drain(..) {
        assert_state!(v, m, "view");
    }
    let report = store.verify().unwrap();
    assert!(report.is_ok(), "{report:#?}");
    drop(store);
    assert_state!(
        options(policy, !mmap).load(&dir).unwrap(),
        model,
        "reopened"
    );
}

fn policy() -> impl Strategy<Value = FsyncPolicy> {
    prop_oneof![
        Just(FsyncPolicy::EveryOp),
        Just(FsyncPolicy::GroupCommit),
        Just(FsyncPolicy::None),
        Just(FsyncPolicy::Batched {
            max_ops: 3,
            max_ms: None
        }),
    ]
}

proptest! {
    #![proptest_config(cases(64))]
    #[test]
    fn small_stores_match_the_model(ops in ops(false), policy in policy(), mmap: bool) {
        run(&ops, 0, policy, mmap);
    }
}

proptest! {
    #![proptest_config(cases(12))]
    #[test]
    fn chunked_stores_match_the_model(ops in ops(false), policy in policy(), mmap: bool) {
        run(&ops, BASE, policy, mmap);
    }
}

proptest! {
    #![proptest_config(cases(64))]
    #[test]
    fn repeated_array_items_match_the_model(ops in ops(true), mmap: bool) {
        run(&ops, 0, FsyncPolicy::EveryOp, mmap);
    }
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let to = dst.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to);
        } else {
            fs::copy(e.path(), &to).unwrap();
        }
    }
}

/// The non-empty files under `dir`, relative to it and sorted.
fn files(dir: &Path) -> Vec<PathBuf> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                walk(root, &e.path(), out);
            } else if e.metadata().unwrap().len() > 0 {
                out.push(e.path().strip_prefix(root).unwrap().to_path_buf());
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

fn sample(i: usize) -> UpsertRecord {
    let row = Row {
        vec: i,
        sparse: i,
        payload: if i.is_multiple_of(3) {
            payload!({"tag": format!("t{}", i % 5), "n": i, "expires_at_ms": FAR_MS})
        } else {
            payload!({"tag": format!("t{}", i % 5), "n": i})
        },
    };
    record(&format!("r{i}"), &row).with_doc_id(format!("d{}", i % 50))
}

/// A store with a Main, a chunk that patches and deletes Main rows, and a WAL tail.
static FIXTURE: LazyLock<TempDir> = LazyLock::new(|| {
    let tmp = TempDir::new().unwrap();
    let s = options(FsyncPolicy::EveryOp, true)
        .open_or_create(tmp.path())
        .unwrap();
    s.create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();
    s.create_payload_index("n", FieldIndexType::Integer)
        .unwrap();
    s.upsert((0..BASE).map(sample).collect()).unwrap();
    s.checkpoint().unwrap();
    s.upsert((BASE..BASE + 100).map(sample).collect()).unwrap();
    s.delete(&[rid("r3"), rid("r1105")]).unwrap();
    s.update_payload(rid("r5"), payload!({"tag": "new"}))
        .unwrap();
    s.checkpoint().unwrap();
    s.upsert((BASE + 100..BASE + 106).map(sample).collect())
        .unwrap();
    s.delete(&[rid("r7")]).unwrap();
    s.update_payload(rid("r8"), payload!({"tag": "x"})).unwrap();
    s.close().unwrap();
    drop(s);
    let m = read_manifest(tmp.path()).unwrap();
    assert!(!m.chunks.is_empty(), "the fixture has a chunk");
    tmp
});

#[derive(Clone, Debug)]
enum Damage {
    Truncate(prop::sample::Index),
    /// Overwrite from a position among the first 160 bytes, where the headers are.
    Head(prop::sample::Index, Vec<u8>),
    Body(prop::sample::Index, Vec<u8>),
    Append(Vec<u8>),
}

fn damage() -> impl Strategy<Value = Damage> {
    let at = any::<prop::sample::Index>;
    let bytes = || {
        prop_oneof![
            prop::collection::vec(any::<u8>(), 1..9),
            Just(vec![0xff; 4]),
            Just(vec![0xff; 8]),
            Just(vec![0; 8]),
            Just(vec![0xff, 0xff, 0xff, 0x7f]),
        ]
    };
    prop_oneof![
        1 => at().prop_map(Damage::Truncate),
        3 => (at(), bytes()).prop_map(|(a, b)| Damage::Head(a, b)),
        3 => (at(), bytes()).prop_map(|(a, b)| Damage::Body(a, b)),
        1 => bytes().prop_map(Damage::Append),
    ]
}

fn apply(b: &mut Vec<u8>, d: &Damage) {
    let put = |b: &mut [u8], at: usize, with: &[u8]| {
        for (dst, src) in b[at..].iter_mut().zip(with) {
            *dst = *src;
        }
    };
    match d {
        _ if b.is_empty() => {}
        Damage::Truncate(i) => b.truncate(i.index(b.len())),
        Damage::Head(i, w) => {
            let at = i.index(b.len().min(160));
            put(b, at, w);
        }
        Damage::Body(i, w) => {
            let at = i.index(b.len());
            put(b, at, w);
        }
        Damage::Append(w) => b.extend_from_slice(w),
    }
}

/// Recompute the CRC of each `len | body | crc` frame from `at` on, up to a length that does
/// not fit.
fn reseal_frames(b: &mut [u8], mut at: usize, salt: &[u8]) {
    while let Some(head) = b.get(at..at + 4) {
        let len = u32::from_le_bytes(head.try_into().unwrap()) as usize;
        let end = at + 4 + len;
        if end + 4 > b.len() {
            return;
        }
        let crc = crc32fast::hash(&[salt, &b[at..end]].concat());
        b[end..end + 4].copy_from_slice(&crc.to_le_bytes());
        at = end + 4;
    }
}

/// Make the checksums of a damaged file match again, so that a read gets past them.
fn reseal(name: &str, b: &mut [u8]) {
    if name.starts_with("wal_") {
        if b.len() < WAL_HEADER_LEN {
            return;
        }
        let crc = crc32fast::hash(&b[..WAL_HEADER_LEN - 4]);
        b[WAL_HEADER_LEN - 4..WAL_HEADER_LEN].copy_from_slice(&crc.to_le_bytes());
        let salt = b[16..24].to_vec();
        reseal_frames(b, WAL_HEADER_LEN, &salt);
    } else if name == "payloads.bin" {
        reseal_frames(b, PAYLOAD_HEADER_LEN as usize, &[]);
    } else if ["segment.bin", "checksums.bin", "index.ufv"].contains(&name) && b.len() > 4 {
        let n = b.len() - 4;
        let crc = crc32fast::hash(&b[..n]);
        b[n..].copy_from_slice(&crc.to_le_bytes());
    }
}

/// Every public path over a directory that may be damaged. Errors are fine; a panic fails.
fn exercise(dir: &Path, mmap: bool) {
    let _ = VerifiedStore::verify_dir(dir);
    let _ = VerifiedStore::options().mmap(mmap).open_readonly(dir);
    let Ok(s) = VerifiedStore::options().mmap(mmap).load(dir) else {
        return;
    };
    let q = vector(3);
    let filtered = SearchOptions::default().with_filter(FilterExpr::eq("tag", json!("t1")));
    let _ = s.search(&q, &SearchOptions::default());
    let _ = s.search(&q, &filtered);
    let sq = SparseVector::new(vec![1, 20], vec![1, 1]).unwrap();
    let _ = s.search_sparse(&sq, &SparseSearchOptions::default());
    let _ = s.search_hybrid(&q, &sq, &HybridSearchOptions::default());
    let queries: Vec<f32> = (0..5).flat_map(vector).collect();
    let _ = s.search_batch(&queries, DIM, &SearchOptions::default());
    let _ = s.search_batch(&queries, DIM, &filtered);
    let _ = s.state_hash(None);
    let _ = s.list(None, None);
    let _ = s.scrub(None, u64::MAX);
    let _ = s.upsert(vec![sample(1), sample(5000)]);
    let _ = s.update_vector(rid("r10"), &q);
    let _ = s.patch_payload(rid("r11"), payload!({"tag": "p"}));
    let _ = s.delete(&[rid("r2"), rid("r1101"), rid("r5"), rid("r8")]);
    let _ = s.delete_by_doc_id("d4");
    let _ = s.checkpoint();
    let _ = s.compact();
    let _ = s.clear();
    drop(s);
    if let Ok(s) = VerifiedStore::options().mmap(!mmap).load(dir) {
        let _ = s.state_hash(None);
    }
}

proptest! {
    #![proptest_config(cases(192))]
    #[test]
    fn damaged_files_never_panic(
        file: prop::sample::Index,
        damages in prop::collection::vec(damage(), 1..4),
        resealed in prop::bool::weighted(0.8),
        mmap: bool,
    ) {
        let tmp = TempDir::new().unwrap();
        copy_dir(FIXTURE.path(), tmp.path());
        let all = files(tmp.path());
        let rel = file.get(&all);
        let path = tmp.path().join(rel);
        let name = rel.file_name().unwrap().to_str().unwrap();
        let mut b = fs::read(&path).unwrap();
        for d in &damages {
            apply(&mut b, d);
        }
        if resealed {
            reseal(name, &mut b);
        }
        fs::write(&path, &b).unwrap();
        if resealed && name != "checksums.bin" && rel.components().count() == 2 {
            write_checksums(path.parent().unwrap()).unwrap();
        }
        exercise(tmp.path(), mmap);
    }
}

/// The fixture as this version writes it, as 0.4.x wrote it, and with a Main of 0.4.x under a newer
/// chunk.
static LAYOUTS: LazyLock<[TempDir; 3]> = LazyLock::new(|| {
    [None, Some(false), Some(true)].map(|main_only| {
        let tmp = TempDir::new().unwrap();
        copy_dir(FIXTURE.path(), tmp.path());
        if let Some(main_only) = main_only {
            ufv4::age_store(tmp.path(), main_only);
        }
        tmp
    })
});

/// The `index.ufv` files of a store with `metric` in its manifest, which `damage` changes. Their
/// checksums match afterwards if `resealed`.
fn exercise_damaged_index(
    layout: usize,
    metric: &str,
    resealed: bool,
    mmap: bool,
    damage: impl Fn(usize, &mut Vec<u8>),
) {
    let tmp = TempDir::new().unwrap();
    copy_dir(LAYOUTS[layout].path(), tmp.path());
    let path = tmp.path().join("manifest.json");
    let mut m: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    m["metric"] = json!(metric);
    fs::write(&path, m.to_string()).unwrap();
    let all = files(tmp.path());
    for (i, rel) in all.iter().filter(|f| f.ends_with("index.ufv")).enumerate() {
        let path = tmp.path().join(rel);
        let mut b = fs::read(&path).unwrap();
        damage(i, &mut b);
        if resealed {
            reseal("index.ufv", &mut b);
        }
        fs::write(&path, &b).unwrap();
        if resealed {
            write_checksums(path.parent().unwrap()).unwrap();
        }
    }
    exercise(tmp.path(), mmap);
}

proptest! {
    #![proptest_config(cases(192))]
    #[test]
    fn damaged_index_files_never_panic(
        layout in 0..3usize,
        metric in prop::sample::select(vec!["cosine", "dot", "l2"]),
        file in 0..2usize,
        damages in prop::collection::vec(damage(), 1..4),
        resealed in prop::bool::weighted(0.9),
        mmap: bool,
    ) {
        exercise_damaged_index(layout, metric, resealed, mmap, |i, b| {
            if i == file {
                for d in &damages {
                    apply(b, d);
                }
            }
        });
    }
}

/// A load does not check zero points and codes. The largest that a file can hold move the scores
/// out of the range the error bounds allow, which must not overflow a kernel or a key.
#[test]
fn forged_codes_and_zero_points_never_panic() {
    for layout in 0..3 {
        for metric in ["cosine", "dot", "l2"] {
            for (code, zp) in [(0xff, i16::MAX), (0x00, i16::MIN), (0xff, i16::MIN)] {
                exercise_damaged_index(layout, metric, true, true, |_, b| {
                    let n = u64::from_le_bytes(b[20..28].try_into().unwrap()) as usize;
                    // One group per row, or one block of 16 docs per tile.
                    let v5 = ufv4::version(b) == 5;
                    let codes = if v5 { n * 128 } else { n.div_ceil(16) * 512 };
                    let (c, rest) = b[44..].split_at_mut(codes);
                    c.fill(code);
                    if v5 {
                        for m in rest[..n * 16].as_chunks_mut::<16>().0 {
                            m[..2].copy_from_slice(&zp.to_le_bytes());
                            m[8..10].copy_from_slice(&257u16.to_le_bytes());
                        }
                    } else {
                        let (zps, rest) = rest.split_at_mut(codes / 16);
                        for z in zps.as_chunks_mut::<2>().0 {
                            *z = zp.to_le_bytes();
                        }
                        for s in rest[..codes / 16].as_chunks_mut::<2>().0 {
                            *s = 257u16.to_le_bytes();
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn missing_files_never_panic() {
    for rel in files(FIXTURE.path()) {
        for mmap in [false, true] {
            let tmp = TempDir::new().unwrap();
            copy_dir(FIXTURE.path(), tmp.path());
            fs::remove_file(tmp.path().join(&rel)).unwrap();
            exercise(tmp.path(), mmap);
        }
    }
}

#[test]
fn missing_files_of_an_empty_store_never_panic() {
    let empty = TempDir::new().unwrap();
    let opts = options(FsyncPolicy::EveryOp, true);
    drop(opts.open_or_create(empty.path()).unwrap());
    let main = read_manifest(empty.path()).unwrap().main_gen;
    for e in fs::read_dir(empty.path().join(gen_dir_name(main))).unwrap() {
        let tmp = TempDir::new().unwrap();
        copy_dir(empty.path(), tmp.path());
        fs::remove_file(
            tmp.path()
                .join(gen_dir_name(main))
                .join(e.unwrap().file_name()),
        )
        .unwrap();
        exercise(tmp.path(), true);
    }
}

/// Over the fixture and over a store without a WAL tail, where `last_seq` alone sets the next seq.
#[test]
fn extreme_manifest_numbers_never_panic() {
    let empty = TempDir::new().unwrap();
    let opts = options(FsyncPolicy::EveryOp, true);
    drop(opts.open_or_create(empty.path()).unwrap());
    for src in [FIXTURE.path(), empty.path()] {
        for field in ["gen_id", "main_gen", "last_seq", "dim", "sparse_scale"] {
            for v in [0, 1, u64::from(u32::MAX), u64::MAX - 1, u64::MAX] {
                let tmp = TempDir::new().unwrap();
                copy_dir(src, tmp.path());
                let path = tmp.path().join("manifest.json");
                let mut m: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                m[field] = json!(v);
                fs::write(&path, m.to_string()).unwrap();
                exercise(tmp.path(), true);
            }
        }
    }
}

#[test]
fn an_accepted_payload_reopens_at_any_depth() {
    for depth in [1usize, 64, 126, 127, 128, 129, 200] {
        for checkpoint in [false, true] {
            let tmp = TempDir::new().unwrap();
            let opts = || options(FsyncPolicy::EveryOp, true);
            let s = opts().open_or_create(tmp.path()).unwrap();
            let v = (1..depth).fold(json!(1), |v, _| json!([v]));
            let rec = UpsertRecord::new(vector(1))
                .with_id(rid("deep"))
                .with_payload(payload!({ "x": v }));
            let accepted = s.upsert(vec![rec]).is_ok();
            assert_eq!(accepted, depth <= MAX_PAYLOAD_DEPTH);
            if checkpoint {
                s.checkpoint().unwrap();
            }
            drop(s);
            let s = opts()
                .load(tmp.path())
                .unwrap_or_else(|e| panic!("depth {depth}: {e}"));
            let got = s
                .get(rid("deep"))
                .unwrap_or_else(|e| panic!("depth {depth}: {e}"));
            assert_eq!(got.is_some(), accepted, "depth {depth}");
        }
    }
}

#[test]
fn racing_creators_keep_acknowledged_writes() {
    for round in 0..200 {
        let tmp = TempDir::new().unwrap();
        let start = Barrier::new(4);
        let acknowledged: usize = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..4)
                .map(|t| {
                    let (start, dir) = (&start, tmp.path());
                    sc.spawn(move || {
                        start.wait();
                        let Ok(s) = options(FsyncPolicy::EveryOp, true).open_or_create(dir) else {
                            return 0;
                        };
                        s.upsert(vec![sample(t)]).map_or(0, |ids| ids.len())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let s = options(FsyncPolicy::EveryOp, true)
            .load(tmp.path())
            .unwrap();
        assert_eq!(s.len(), acknowledged, "round {round}");
    }
}

/// The calls run in a pool of their own: a deadlock leaves its threads blocked.
#[test]
fn calls_from_rayon_tasks_finish() {
    const WIDE: usize = 256;
    let batch = |b: usize| -> Vec<UpsertRecord> {
        (b * 512..(b + 1) * 512)
            .map(|i| {
                let v = (0..WIDE).map(|j| ((i + j) % 97) as f32 + 1.0).collect();
                UpsertRecord::new(v).with_id(i as u64)
            })
            .collect()
    };
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let own = ThreadBudget::new(NonZeroUsize::new(4)).unwrap();
        for round in 0..12 {
            // The caller's pool, or one of the store's own that the caller's threads wait for.
            let threads = [&ThreadBudget::Global, &own][round % 2].clone();
            let opts = VerifiedStore::options().dim(WIDE).threads(threads);
            let tmp = TempDir::new().unwrap();
            let s = if round % 4 < 2 {
                opts.in_memory().unwrap()
            } else {
                opts.create(tmp.path()).unwrap()
            };
            pool.install(|| {
                (0..32usize).into_par_iter().for_each(|b| {
                    s.upsert(batch(b % 8)).unwrap();
                    if b % 16 == 0 {
                        s.compact().unwrap();
                    }
                    s.search(&[1.0f32; WIDE], &SearchOptions::default())
                        .unwrap();
                });
            });
        }
        tx.send(()).unwrap();
    });
    rx.recv_timeout(Duration::from_secs(30))
        .expect("the calls finish");
}
