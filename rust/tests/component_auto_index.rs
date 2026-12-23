//! Any filter is served from payload indexes: the first filter on an unindexed key builds its
//! index (kind implied by the filter value). Results equal a payload scan for every filter
//! shape, including values whose type differs from the implied kind.

use crate::ids;
use ids::{IdName, rid};

use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, Payload, SearchOptions, UpsertRecord, VerifiedStore,
    payload,
};

const TAGS: [&str; 3] = ["a", "b", "c"];

fn payload(i: usize) -> Payload {
    // `n` is mostly an integer, sometimes a float, string or missing; `when` an ISO datetime.
    let n = match i % 9 {
        0 => json!(i as f64 + 0.5),
        1 => json!(format!("s{i}")),
        2 => Value::Null,
        _ => json!(i % 13),
    };
    payload!({
        "n": n,
        "tag": TAGS[i % 3],
        "flag": i.is_multiple_of(4),
        "x": i as f64 / 7.0,
        "when": format!("2024-0{}-01T00:00:00Z", 1 + i % 9),
        "tags": [format!("t{}", i % 5), "all"],
        "text": format!("record {i}"),
    })
}

fn store() -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("a")
        .dim(3)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    s.upsert(
        (0..400)
            .map(|i| {
                UpsertRecord::new(vec![1.0, (i % 7) as f32, (i % 3) as f32 - 1.0])
                    .with_id(rid(format!("r{i:03}")))
                    .with_payload(payload(i))
            })
            .collect(),
    )
    .unwrap();
    s
}

const FILTERS: &[&str] = &[
    r#"{"op":"eq","key":"n","value":3}"#,
    r#"{"op":"gte","key":"n","value":7}"#,
    r#"{"op":"in","key":"tag","values":["a","c"]}"#,
    r#"{"op":"eq","key":"flag","value":true}"#,
    r#"{"op":"lt","key":"x","value":20.5}"#,
    r#"{"op":"gte","key":"when","value":"2024-05-01T00:00:00Z"}"#,
    r#"{"op":"any","key":"tags","values":["t1","t3"]}"#,
    r#"{"op":"gt","key":"text","value":"record 3"}"#,
    r#"{"op":"contains","key":"text","value":"9"}"#,
    r#"{"op":"not","filter":{"op":"or","filters":[{"op":"eq","key":"n","value":"s10"},{"op":"ne","key":"tag","value":"b"}]}}"#,
    r#"{"op":"in","key":"n","values":[]}"#,
    r#"{"op":"contains","key":"n","value":"s1"}"#,
    r#"{"op":"any","key":"n","values":[3,4]}"#,
    r#"{"op":"all","key":"n","values":[3,4]}"#,
    r#"{"op":"all","key":"n","values":[3,3]}"#,
    r#"{"op":"all","key":"tags","values":["t1","all"]}"#,
    r#"{"op":"all","key":"tags","values":["t1","t2"]}"#,
    r#"{"op":"icontains","key":"tag","value":"A"}"#,
    r#"{"op":"and","filters":[{"op":"eq","key":"tag","value":"a"},{"op":"lt","key":"x","value":30},{"op":"eq","key":"flag","value":false},{"op":"gte","key":"when","value":"2024-03-01T00:00:00Z"}]}"#,
];

fn ids(s: &VerifiedStore, f: &FilterExpr) -> Vec<String> {
    s.list(Some(f), None)
        .unwrap()
        .into_iter()
        .map(|r| r.id.name())
        .collect()
}

#[test]
fn filters_index_their_keys_and_match_a_payload_scan() {
    let s = store();
    let all: Vec<(String, Payload)> = s
        .list(None, None)
        .unwrap()
        .into_iter()
        .map(|r| (r.id.name(), r.payload))
        .collect();
    for js in FILTERS {
        let f = FilterExpr::from_json(js).unwrap();
        let want: Vec<String> = all
            .iter()
            .filter(|(_, p)| f.matches(p))
            .map(|(id, _)| id.clone())
            .collect();
        assert_eq!(ids(&s, &f), want, "first use {js}");
        assert_eq!(ids(&s, &f), want, "indexed {js}");
        assert_eq!(s.count(Some(&f)).unwrap(), want.len(), "{js}");
        let page = s.list_page(Some(&f), 1000, None, false).unwrap();
        let paged: Vec<String> = page.records.into_iter().map(|r| r.id.name()).collect();
        assert_eq!(paged, want, "list_page {js}");
        let opts = SearchOptions::default().with_k(1000).with_filter(f.clone());
        let mut got: Vec<String> = s
            .search(&[1.0, 0.0, 0.0], &opts)
            .unwrap()
            .hits
            .into_iter()
            .map(|h| h.id.name())
            .collect();
        got.sort();
        assert_eq!(got, want, "search {js}");
    }
    let mut schema = s.list_payload_indexes();
    schema.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        schema,
        [
            ("flag".to_string(), FieldIndexType::Bool),
            ("n".to_string(), FieldIndexType::Integer),
            ("tag".to_string(), FieldIndexType::Keyword),
            ("tags".to_string(), FieldIndexType::Keyword),
            ("when".to_string(), FieldIndexType::Datetime),
            ("x".to_string(), FieldIndexType::Float),
        ],
        "contains, a string range and an empty `in` imply no index"
    );
}

#[test]
fn delete_by_filter_and_read_only_stores_index_too() {
    let s = store();
    let f = FilterExpr::from_json(r#"{"op":"eq","key":"tag","value":"b"}"#).unwrap();
    let n = ids(&s, &f).len();
    s.drop_payload_index("tag").unwrap();
    assert_eq!(s.delete_by_filter(&f).unwrap(), n);
    assert_eq!(s.list_payload_indexes().len(), 1);

    let tmp = TempDir::new().unwrap();
    s.save(tmp.path()).unwrap();
    drop(s);
    let ro = VerifiedStore::options().open_readonly(tmp.path()).unwrap();
    let g = FilterExpr::from_json(r#"{"op":"eq","key":"flag","value":true}"#).unwrap();
    let want = ro
        .list(None, None)
        .unwrap()
        .into_iter()
        .filter(|r| g.matches(&r.payload))
        .count();
    assert_eq!(ro.count(Some(&g)).unwrap(), want);
    assert!(
        ro.list_payload_indexes()
            .iter()
            .any(|(k, t)| k == "flag" && *t == FieldIndexType::Bool)
    );
}

/// 5,000 records with a string of their own and a tag of ten: enough for the keyword index to
/// keep one-slot strings in its arrays. Every filter selects what a payload scan does when the
/// index is built over stored rows, after updates that repeat, replace and delete strings, after
/// a compaction and after a reopen.
#[test]
fn near_unique_strings_select_what_a_payload_scan_does() {
    let dir = TempDir::new().unwrap();
    let options = || {
        VerifiedStore::options()
            .dim(2)
            .metric(Metric::Cosine)
            .auto_compact_tombstone_ratio(None)
    };
    let record = |id: u64, uid: String| {
        UpsertRecord::new(vec![1.0f32, id as f32])
            .with_id(id)
            .with_payload(payload!({"uid": uid, "tag": format!("t{}", id % 10)}))
    };
    let mut s = options().create(dir.path().join("s")).unwrap();
    s.upsert((0..5000).map(|i| record(i, format!("u{i}"))).collect())
        .unwrap();

    let uid = |i: u64| FilterExpr::eq("uid", format!("u{i}"));
    let any = |ids: &[u64]| FilterExpr::In {
        key: "uid".into(),
        values: ids.iter().map(|i| format!("u{i}").into()).collect(),
    };
    let filters = [
        uid(7),
        uid(8),
        uid(9),
        uid(4999),
        uid(5000),
        any(&[7, 8, 9, 4999, 5000]),
        FilterExpr::ne("uid", "u7"),
        FilterExpr::and(FilterExpr::eq("tag", "t7"), uid(7)),
        FilterExpr::and(FilterExpr::eq("tag", "t1"), uid(7)),
        FilterExpr::and(FilterExpr::eq("tag", "t7"), any(&[7, 17, 18])),
    ];
    let check = |s: &VerifiedStore, when: &str| {
        let all = s.list(None, None).unwrap();
        for f in &filters {
            let mut want: Vec<_> = all
                .iter()
                .filter(|r| f.matches(&r.payload))
                .map(|r| r.id)
                .collect();
            want.sort_unstable();
            let opts = SearchOptions::default()
                .with_k(all.len())
                .with_filter(f.clone());
            let hits = s.search(&[1.0f32, 0.5], &opts).unwrap().hits;
            let mut got: Vec<_> = hits.iter().map(|h| h.id).collect();
            got.sort_unstable();
            assert_eq!(got, want, "{when}: {f:?}");
            assert_eq!(s.count(Some(f)).unwrap(), want.len(), "{when}: {f:?}");
        }
    };
    check(&s, "built over stored rows");
    s.upsert(vec![
        record(1, "u7".into()),
        record(8, "other".into()),
        record(5000, "u5000".into()),
    ])
    .unwrap();
    s.delete(&[9.into()]).unwrap();
    check(&s, "updated");
    s.compact().unwrap();
    check(&s, "compacted");
    s.close().unwrap();
    drop(s);
    s = options().load(dir.path().join("s")).unwrap();
    check(&s, "reopened");
}
