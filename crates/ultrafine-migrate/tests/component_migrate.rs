//! Stores written by the published 0.3.2 release, migrated and read by the current one.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_migrate::{Error, ID_KEY, Options, Report, migrate, record_id};
use ultrafine_vec::{
    ManualClock, RecordId, SearchOptions, StoreManager, StoredRecord, VerifiedStore,
};
use ultrafine_vec_v1 as v1;

const DIM: usize = 16;
const EXPIRED: u64 = 1_000;

fn vector(seed: usize) -> Vec<f32> {
    let mut s = seed as u64 * 2_654_435_761 + 1;
    (0..DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn rec(id: &str, seed: usize, payload: Value) -> v1::UpsertRecord {
    v1::UpsertRecord {
        id: Some(id.to_owned()),
        doc_id: None,
        vector: vector(seed),
        payload,
        sparse: None,
    }
}

fn old_store(dir: &Path, metric: v1::Metric) -> v1::VerifiedStore {
    v1::VerifiedStore::open_or_create("old name", dir, Some(DIM), metric, true, true).unwrap()
}

/// A closed old store holding `records`.
fn old_with(dir: &Path, records: Vec<v1::UpsertRecord>) {
    let store = old_store(dir, v1::Metric::Cosine);
    store.upsert(records).unwrap();
    store.close().unwrap();
}

fn open_new(dir: &Path) -> VerifiedStore {
    let store = VerifiedStore::options().open_readonly(dir).unwrap();
    store.set_clock(Arc::new(ManualClock::new(0)));
    store
}

fn all(store: &VerifiedStore) -> Vec<StoredRecord> {
    store.list(None, None).unwrap()
}

fn run(src: &Path, dst: &Path) -> Result<Report, Error> {
    migrate(src, dst, &Options::default())
}

fn refusal(result: Result<Report, Error>) -> String {
    match result {
        Err(Error::Refused(message)) => message,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// Every file under `dir` with its bytes.
fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(contents(&path));
        } else {
            out.insert(path.clone(), fs::read(&path).unwrap());
        }
    }
    out
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    v.sort();
    v
}

fn key_map(path: &Path) -> Vec<(String, String)> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).unwrap();
            let text = |k: &str| v[k].as_str().unwrap().to_owned();
            (text("id"), text("name"))
        })
        .collect()
}

#[test]
fn a_store_written_by_0_2_6() {
    let tmp = TempDir::new().unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store_v0_2_6");
    let before = contents(&src);
    let report = run(&src, &tmp.path().join("new")).unwrap();
    assert_eq!(contents(&src), before);
    assert_eq!((report.records, report.renamed), (2010, 2010));

    let store = open_new(&tmp.path().join("new"));
    assert_eq!(store.len(), 2010);
    assert_eq!(store.list_payload_indexes()[0].0, "g");
    // Overwritten in the WAL tail, deleted there, inserted there.
    let get = |i: usize| store.get(RecordId::from_name(&format!("r{i:05}"))).unwrap();
    assert_eq!(get(25).unwrap().payload["v"], 1);
    assert!(get(15).is_none());
    assert_eq!(get(2019).unwrap().doc_id.as_deref(), Some("d1009"));
    assert!(
        store
            .get_sparse(RecordId::from_name("r00001"))
            .unwrap()
            .is_some()
    );
}

/// Delta chunks, a WAL tail, tombstones, expired records, a cluster key with later rows,
/// metadata and a sparse scale, for each metric; searches return the same records and scores.
#[test]
fn a_store_with_every_feature() {
    for metric in [v1::Metric::Cosine, v1::Metric::Dot, v1::Metric::L2] {
        let tmp = TempDir::new().unwrap();
        let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
        let mut config = v1::StoreConfig::default();
        config.sparse_scale = Some(64);
        let old = v1::VerifiedStore::open_or_create_with_config(
            "every feature",
            &src,
            Some(DIM),
            metric,
            true,
            true,
            config,
        )
        .unwrap();
        let record = |i: usize| {
            let mut payload = json!({"g": format!("k{}", i % 5), "i": i, "f": 0.1 * i as f64});
            if i % 7 == 1 {
                payload["expires_at_ms"] = json!(EXPIRED);
            }
            let mut r = rec(&format!("r{i}"), i, payload);
            r.doc_id = i.is_multiple_of(2).then(|| format!("d{}", i / 4));
            r.sparse = i.is_multiple_of(3).then(|| {
                old.quantize_sparse(vec![(i % 11) as u32, 40], &[0.5, 1.0])
                    .unwrap()
            });
            r
        };
        old.create_payload_index("g", v1::FieldIndexType::Keyword)
            .unwrap();
        old.create_payload_index("i", v1::FieldIndexType::Integer)
            .unwrap();
        old.upsert((0..1500).map(record).collect()).unwrap();
        old.cluster_by(Some("g")).unwrap();
        old.upsert((1500..1600).map(record).collect()).unwrap();
        old.checkpoint().unwrap();
        assert!(
            names(&src).iter().any(|n| n.starts_with("delta_")),
            "{:?}",
            names(&src)
        );
        old.upsert((1600..1650).map(record).collect()).unwrap();
        old.delete(&[3, 1510, 1610].map(|i| format!("r{i}")))
            .unwrap();
        old.set_metadata(BTreeMap::from([("model".into(), "bge".into())]))
            .unwrap();
        old.set_clock(Arc::new(v1::ManualClock::new(0)));
        let before = contents(&src);
        let query = vector(99_999);
        let opts = v1::SearchOptions {
            k: 50,
            ..Default::default()
        };
        let hits: Vec<_> = old.search(&query, &opts).unwrap().hits;
        let want: Vec<String> = old
            .try_list(None, None)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        old.close().unwrap();
        assert_eq!(contents(&src), before);

        let report = run(&src, &dst).unwrap();
        assert_eq!(
            (report.records, report.renamed, report.wrapped, report.nulls),
            (1647, 1647, 0, 0)
        );
        assert_eq!(contents(&src), before);

        let new = open_new(&dst);
        assert_eq!(new.info().name, "every feature");
        assert_eq!(new.metadata()["model"], "bge");
        assert_eq!(new.cluster_key().as_deref(), Some("g"));
        assert_eq!(new.sparse_scale(), Some(64));
        assert_eq!(new.list_payload_indexes().len(), 2);
        let got: Vec<RecordId> = all(&new).into_iter().map(|r| r.id).collect();
        assert_eq!(
            got,
            want.iter()
                .map(|n| RecordId::from_name(n))
                .collect::<Vec<_>>()
        );

        // Scores are computed from the same integers but reported with other last digits.
        let new_hits = new
            .search(&query, &SearchOptions::default().with_k(50))
            .unwrap()
            .hits;
        assert_eq!(
            new_hits.iter().map(|h| h.id).collect::<Vec<_>>(),
            hits.iter()
                .map(|h| RecordId::from_name(&h.id))
                .collect::<Vec<_>>(),
            "{metric:?}"
        );
        drop(new);

        // The clock is not stored: expired records are hidden again, and the store is writable.
        let new = VerifiedStore::options().load(&dst).unwrap();
        let expired = (0..1650)
            .filter(|i| i % 7 == 1 && ![3, 1510, 1610].contains(i))
            .count();
        assert_eq!(new.len(), 1647 - expired);
        assert_eq!(new.purge_expired().unwrap(), expired);
        new.compact().unwrap();
        assert!(new.verify().unwrap().is_ok());
    }
}

#[test]
fn ids_the_payload_name_and_the_key_map() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let uuid = "550e8400-e29b-41d4-a716-446655440000";
    let kept = ["0", "7", "18446744073709551615", uuid];
    let upper = uuid.to_uppercase();
    let renamed = [
        "007",
        "18446744073709551616",
        "-1",
        "",
        "doc#3",
        "a,\"b\"\\c",
        "two\nlines",
        "zażółć \u{1F980}",
        // Parses, but prints as "0".
        "00000000-0000-0000-0000-000000000000",
        &upper,
    ];
    let mut records: Vec<_> = kept
        .iter()
        .chain(&renamed)
        .enumerate()
        .map(|(i, id)| rec(id, i, json!({"i": i})))
        .collect();
    let mut with_doc = rec("doc#4", 99, json!({"text": "t"}));
    with_doc.doc_id = Some("doc".into());
    records.push(with_doc);
    old_with(&src, records);

    let report = run(&src, &dst).unwrap();
    assert_eq!((report.records, report.renamed), (15, 11));
    let map_path = report.key_map.unwrap();
    assert_eq!(
        map_path,
        tmp.path().canonicalize().unwrap().join("new.ids.jsonl")
    );
    let map = key_map(&map_path);
    assert_eq!(map.len(), 11);
    for (id, name) in &map {
        assert_eq!(RecordId::from_name(name).to_string(), *id);
    }

    let new = open_new(&dst);
    for id in kept {
        let r = new.get(id.parse::<RecordId>().unwrap()).unwrap().unwrap();
        assert_eq!(r.id, record_id(id));
        assert!(r.payload.get(ID_KEY).is_none());
    }
    for name in renamed {
        let r = new.get(RecordId::from_name(name)).unwrap().unwrap();
        assert_eq!(r.id, record_id(name));
        assert_eq!(r.payload[ID_KEY], name);
        assert!(map.iter().any(|(_, n)| n == name));
    }
    let r = new.get(RecordId::from_name("doc#4")).unwrap().unwrap();
    assert_eq!(r.payload, json!({"text": "t"}));
}

#[test]
fn payloads_that_are_not_objects() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let cases = [
        (json!("text"), json!({"value": "text"})),
        (json!([1, 2]), json!({"value": [1, 2]})),
        (json!(1.5), json!({"value": 1.5})),
        (json!(false), json!({"value": false})),
        (json!(null), json!({})),
        (json!({"value": 1}), json!({"value": 1})),
        (json!({}), json!({})),
    ];
    let mut records: Vec<_> = cases
        .iter()
        .enumerate()
        .map(|(i, (old, _))| rec(&i.to_string(), i, old.clone()))
        .collect();
    records.push(rec("text", 10, json!("t")));
    records.push(rec("null", 11, json!(null)));
    old_with(&src, records);

    let report = run(&src, &dst).unwrap();
    assert_eq!(
        (report.records, report.wrapped, report.nulls, report.renamed),
        (9, 5, 2, 2)
    );
    let new = open_new(&dst);
    let payload = |id: RecordId| new.get(id).unwrap().unwrap().payload;
    for (i, (_, want)) in cases.iter().enumerate() {
        assert_eq!(payload(RecordId::from(i as u64)), *want);
    }
    assert_eq!(
        payload(record_id("text")),
        json!({"value": "t", ID_KEY: "text"})
    );
    assert_eq!(payload(record_id("null")), json!({ID_KEY: "null"}));
}

#[test]
fn refusals_leave_nothing_behind() {
    let tmp = TempDir::new().unwrap();
    let dir = |name: &str| tmp.path().join(name);
    let (src, dst) = (dir("old"), dir("new"));
    old_with(&src, vec![rec("a", 1, json!({}))]);
    let check = |result, part: &str| {
        let message = refusal(result);
        assert!(message.contains(part), "{message}");
    };

    fs::create_dir(dir("full")).unwrap();
    fs::write(dir("full/x"), "x").unwrap();
    check(run(&src, &dir("full")), "is not empty");
    check(run(&src, &src), "is not empty");
    check(run(&src, &src.join("new")), "is inside the source");
    check(run(&src, Path::new("/")), "does not end in");
    check(run(&dir("full"), &dst), "holds no store");
    check(run(tmp.path(), &dst), "it holds the collections old:");
    assert!(matches!(
        run(&src, &dir("missing/new")),
        Err(Error::Io { .. })
    ));
    assert!(matches!(run(&src, &dir("full/x")), Err(Error::Io { .. })));

    let with_map = |path: PathBuf| {
        let mut options = Options::default();
        options.key_map = Some(path);
        migrate(&src, &dst, &options)
    };
    check(with_map(dir("full/x")), "exists");
    check(with_map(src.join("map")), "is inside the source");
    fs::create_dir(&dst).unwrap();
    check(with_map(dst.join("map")), "inside the destination");
    fs::remove_dir(&dst).unwrap();

    // Left by an interrupted run, or in use by one that is still running.
    fs::create_dir(dir(".new.migrating")).unwrap();
    fs::write(dir(".new.ids.jsonl.migrating"), "").unwrap();
    let message = refusal(run(&src, &dst));
    for part in [
        ".new.migrating' and '",
        ".new.ids.jsonl.migrating': another migration is running",
    ] {
        assert!(message.contains(part), "{message}");
    }
    fs::remove_dir(dir(".new.migrating")).unwrap();
    check(run(&src, &dst), ".new.ids.jsonl.migrating'");
    fs::remove_file(dir(".new.ids.jsonl.migrating")).unwrap();

    // Killed between the last two renames.
    fs::write(dir("new.ids.jsonl"), "").unwrap();
    check(run(&src, &dst), "interrupted at its last step");
    fs::remove_file(dir("new.ids.jsonl")).unwrap();

    let writer = v1::VerifiedStore::load(&src, true, true).unwrap();
    check(run(&src, &dst), "is open for writing");
    writer.close().unwrap();

    old_with(&dir("tagged"), vec![rec("a", 1, json!({ID_KEY: "b"}))]);
    check(run(&dir("tagged"), &dst), "reserved key");

    // The current format, so also a second run over a migrated store.
    run(&src, &dir("current")).unwrap();
    check(run(&dir("current"), &dst), "has store format version 3");
    check(run(&dir("current"), &dst), "needs no conversion");

    assert_eq!(
        names(tmp.path()),
        ["current", "current.ids.jsonl", "full", "old", "tagged"]
    );
}

/// One flipped byte in any file with checksums is refused, never copied. The manifest has none;
/// [`an_unreadable_wal_tail`] covers the log.
#[test]
fn a_damaged_source() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let store = old_store(&src, v1::Metric::Cosine);
    store
        .upsert(
            (0..50)
                .map(|i| rec(&i.to_string(), i, json!({"i": i})))
                .collect(),
        )
        .unwrap();
    store.checkpoint().unwrap();
    store.close().unwrap();
    let files = contents(&src);
    let mut damaged = 0;
    for (path, bytes) in &files {
        let name = path.file_name().unwrap().to_str().unwrap();
        if bytes.is_empty() || name.starts_with("wal_") || name == "manifest.json" {
            continue;
        }
        let mut bad = bytes.clone();
        let middle = bad.len() / 2;
        bad[middle] ^= 1;
        fs::write(path, &bad).unwrap();
        assert!(run(&src, &dst).is_err(), "{name}");
        assert_eq!(names(tmp.path()), ["old"], "{name}");
        fs::write(path, bytes).unwrap();
        damaged += 1;
    }
    assert!(damaged >= 4, "{damaged} files damaged");
    run(&src, &dst).unwrap();
}

/// A log cut in its last frame, as a crash leaves it, and one with a flipped byte in any frame.
/// 0.3.2 opens both without the writes after that point, so both are refused. Opening the store
/// for writing removes the unreadable part, as the message says.
#[test]
fn an_unreadable_wal_tail() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let store = old_store(&src, v1::Metric::Cosine);
    let wal = contents(&src)
        .into_keys()
        .find(|p| p.file_name().unwrap().to_str().unwrap().starts_with("wal_"))
        .unwrap();
    // The first byte of each frame, then the end of the file.
    let mut ends = vec![fs::read(&wal).unwrap().len()];
    for i in 0..3 {
        store
            .upsert(vec![rec(&i.to_string(), i, json!({}))])
            .unwrap();
        ends.push(fs::read(&wal).unwrap().len());
    }
    store.close().unwrap();
    let bytes = fs::read(&wal).unwrap();
    assert_eq!(bytes.len(), ends[3]);

    let mut cases = vec![(bytes[..bytes.len() - 5].to_vec(), 2)];
    for frame in 0..3 {
        let mut bad = bytes.clone();
        bad[usize::midpoint(ends[frame], ends[frame + 1])] ^= 1;
        cases.push((bad, frame));
    }
    for (damaged, readable) in cases {
        fs::write(&wal, &damaged).unwrap();
        let message = refusal(run(&src, &dst));
        let part = format!("unreadable after sequence number {readable}:");
        assert!(message.contains(&part), "{message}");
        assert_eq!(fs::read(&wal).unwrap(), damaged);
        assert_eq!(names(tmp.path()), ["old"]);

        let writer = v1::VerifiedStore::load(&src, true, true).unwrap();
        writer.close().unwrap();
        assert_eq!(run(&src, &dst).unwrap().records, readable);
        fs::remove_dir_all(&dst).unwrap();
    }
}

#[test]
fn an_empty_store_and_an_empty_destination_directory() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let store = old_store(&src, v1::Metric::L2);
    store.checkpoint().unwrap();
    store.close().unwrap();
    fs::create_dir(&dst).unwrap();
    let report = run(&src, &dst).unwrap();
    assert_eq!((report.records, report.key_map), (0, None));
    let new = open_new(&dst);
    assert_eq!((new.len(), new.dim()), (0, Some(DIM)));
    assert_eq!(new.metric().as_str(), "l2");
}

#[test]
fn migrated_collections_open_in_a_store_manager() {
    let tmp = TempDir::new().unwrap();
    let (old, new) = (tmp.path().join("old"), tmp.path().join("new"));
    let manager = v1::StoreManager::open(Some(old.clone()), true, true).unwrap();
    for name in ["docs", "notes"] {
        let store = manager
            .create_collection(name, Some(DIM), v1::Metric::Cosine, true, true)
            .unwrap();
        store
            .upsert(vec![rec(name, 1, json!({"in": name}))])
            .unwrap();
    }
    drop(manager);
    fs::create_dir(&new).unwrap();
    for name in ["docs", "notes"] {
        run(&old.join(name), &new.join(name)).unwrap();
    }
    let manager = StoreManager::open(Some(new), VerifiedStore::options()).unwrap();
    assert_eq!(manager.list_collections(), ["docs", "notes"]);
    for name in ["docs", "notes"] {
        let store = manager.get_collection(name).unwrap();
        let r = store.get(RecordId::from_name(name)).unwrap().unwrap();
        assert_eq!(r.payload["in"], name);
    }
}

#[test]
fn the_command_line() {
    let tmp = TempDir::new().unwrap();
    old_with(
        &tmp.path().join("old"),
        vec![rec("a", 1, json!("text")), rec("1", 2, json!(null))],
    );
    let cli = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_ultrafine-migrate"))
            .current_dir(tmp.path())
            .args(args)
            .output()
            .unwrap();
        (
            out.status.code().unwrap(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    for args in [
        &[][..],
        &["old"],
        &["old", "new", "x"],
        &["--nope", "old", "new"],
        &["old", "new", "--key-map"],
    ] {
        let (code, out, err) = cli(args);
        assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
        assert!(err.contains("Usage:"), "{err}");
    }
    assert!(cli(&["--help"]).1.contains("Usage:"));
    assert!(cli(&["-V"]).1.contains(env!("CARGO_PKG_VERSION")));

    let (code, _, err) = cli(&["missing", "new"]);
    assert_eq!(code, 2);
    assert!(err.contains("holds no store"), "{err}");

    let (code, out, err) = cli(&["--key-map", "map.jsonl", "--", "old", "new"]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(out.contains("2 records copied to new"), "{out}");
    assert!(
        out.contains("1 ids renamed") && out.contains("map.jsonl"),
        "{out}"
    );
    assert!(out.contains("1 payloads wrapped"), "{out}");
    assert!(out.contains("1 null payloads stored as {}"), "{out}");
    assert_eq!(names(tmp.path()), ["map.jsonl", "new", "old"]);
}

#[test]
fn dropped_cluster_key_index_migrates_cleanly() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    let old = old_store(&src, v1::Metric::Cosine);
    old.create_payload_index("g", v1::FieldIndexType::Keyword)
        .unwrap();
    old.cluster_by(Some("g")).unwrap();
    old.upsert(vec![rec("1", 1, json!({"g": "a"}))]).unwrap();
    assert!(old.drop_payload_index("g").unwrap());
    assert_eq!(old.cluster_key().as_deref(), Some("g"));
    old.close().unwrap();

    let report = run(&src, &dst).unwrap();
    assert_eq!(report.records, 1);
    let new = open_new(&dst);
    assert!(new.verify().unwrap().is_ok());
    assert_eq!(new.cluster_key(), None);
    assert_eq!(
        new.get(RecordId::from(1)).unwrap().unwrap().payload,
        json!({"g": "a"})
    );
}

#[test]
fn expires_at_ms_zero_is_refused_not_dropped() {
    let tmp = TempDir::new().unwrap();
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    old_with(
        &src,
        vec![
            rec("1", 1, json!({"expires_at_ms": 0})),
            rec("2", 2, json!({"expires_at_ms": 1})),
        ],
    );

    let msg = refusal(run(&src, &dst));
    assert!(msg.contains("expires_at_ms == 0"), "{msg}");
    assert!(!dst.exists());
}

/// An index saved by the published 0.4.1, with a zero vector and two equal rows, answers as it did.
#[test]
fn an_index_saved_by_0_4_1() {
    let tmp = TempDir::new().unwrap();
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/index_v0_4_1");
    let before = contents(&src);
    let dst = tmp.path().join("new");
    let report = run(&src, &dst).unwrap();
    assert_eq!(contents(&src), before);
    assert_eq!((report.records, report.renamed), (40, 0));
    assert_eq!(report.key_map, None);
    assert_eq!(names(tmp.path()), ["new"]);

    let store = open_new(&dst);
    assert_eq!(store.metric(), ultrafine_vec::Metric::Cosine);
    let answers: Value =
        serde_json::from_slice(&fs::read(src.join("answers.json")).unwrap()).unwrap();
    for answer in answers.as_array().unwrap() {
        let numbers = |key: &str| -> Vec<f64> {
            let list = answer[key].as_array().unwrap().iter();
            list.map(|x| x.as_f64().unwrap()).collect()
        };
        let query: Vec<f32> = numbers("query").iter().map(|&x| x as f32).collect();
        let hits = store
            .search(&query, &SearchOptions::default().with_k(10))
            .unwrap()
            .hits;
        let rows: Vec<RecordId> = numbers("rows")
            .iter()
            .map(|&row| RecordId::from(row as u64))
            .collect();
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), rows);
        for (hit, score) in hits.iter().zip(numbers("scores")) {
            // The index did not clamp rounded cosines to 1.
            assert!((hit.raw_score - score.min(1.0)).abs() < 1e-6);
        }
    }
}

fn old_index(dir: &Path, rows: usize) {
    let docs: Vec<f32> = (0..rows).flat_map(vector).collect();
    let index = v1::VerifiedIndex::from_f32_in_memory(DIM, &docs).unwrap();
    index.save(dir).unwrap();
}

#[test]
fn an_index_saved_by_0_3_2() {
    for rows in [0, 1, 5000] {
        let tmp = TempDir::new().unwrap();
        let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
        old_index(&src, rows);
        assert_eq!(run(&src, &dst).unwrap().records, rows);
        let store = open_new(&dst);
        assert_eq!((store.len(), store.dim()), (rows, Some(DIM)));
        if rows == 5000 {
            let old = v1::VerifiedIndex::load(&src, true).unwrap();
            let query = vector(77);
            let want = old.search_f32(&query, 20, v1::INLINE).unwrap().indices;
            let want: Vec<_> = want.iter().map(|&i| RecordId::from(i as u64)).collect();
            let hits = store
                .search(&query, &SearchOptions::default().with_k(20))
                .unwrap()
                .hits;
            assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), want);
        }
    }
}

#[test]
fn a_damaged_or_foreign_index_is_refused() {
    let tmp = TempDir::new().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/index_v0_4_1");
    let (src, dst) = (tmp.path().join("old"), tmp.path().join("new"));
    fs::create_dir(&src).unwrap();
    let ufv = fs::read(fixture.join("index.ufv")).unwrap();
    let exact = fs::read(fixture.join("exact_i16.bin")).unwrap();
    let refused = |ufv: &[u8], exact: &[u8], part: &str| {
        fs::write(src.join("index.ufv"), ufv).unwrap();
        fs::write(src.join("exact_i16.bin"), exact).unwrap();
        let message = refusal(run(&src, &dst));
        assert!(message.contains(part), "{message}");
        assert_eq!(names(tmp.path()), ["old"]);
    };
    let with = |bytes: &[u8], at: usize, value: u8| {
        let mut bytes = bytes.to_vec();
        assert_ne!(bytes[at], value);
        bytes[at] = value;
        bytes
    };
    refused(&ufv[..20], &exact, "ends inside the header");
    refused(&with(&ufv, 0, 0), &exact, "does not start");
    refused(&with(&ufv, 8, 5), &exact, "has version 5");
    refused(&with(&ufv, 12, 0), &exact, "no release writes");
    refused(&with(&ufv, 20, 39), &exact, "do not fit 39 rows");
    refused(&with(&ufv, 27, 255), &exact, "do not fit");
    refused(&ufv[..ufv.len() - 1], &exact, "do not fit 40 rows");
    refused(&with(&ufv, 100, !ufv[100]), &exact, "checksum");
    refused(&ufv, &exact[..exact.len() - 2], "do not fit 40 rows");
    refused(
        &ufv,
        &with(&exact, 128, !exact[128]),
        "row 1 does not match",
    );

    // Codes in the padding, with a norm that agrees: version 3 has no checksum to correct.
    let mut padded = ufv[..ufv.len() - 4].to_vec();
    padded[8] = 3;
    let row_7 = padded.len() - 33 * 8;
    padded[row_7] = 1;
    refused(
        &padded,
        &with(&exact, 7 * 128 + 126, 1),
        "row 7 does not match",
    );

    // Vectors that are not unit vectors, as 0.3.0 stored them.
    fs::remove_dir_all(&src).unwrap();
    let half = v1::VerifiedIndex::from_i16_in_memory(4, vec![9000; 32]).unwrap();
    half.save(&src).unwrap();
    let message = refusal(run(&src, &dst));
    assert!(message.contains("row 0 is not a unit vector"), "{message}");

    // A generation directory of a store.
    let store = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/store_v0_2_6");
    let message = refusal(run(&store.join("gen_000003"), &dst));
    assert!(message.contains("is part of a store"), "{message}");

    // No vectors file.
    fs::remove_file(src.join("exact_i16.bin")).unwrap();
    assert!(matches!(run(&src, &dst), Err(Error::Io { .. })));
    assert_eq!(names(tmp.path()), ["old"]);
}
