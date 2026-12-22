//! Component tests for `FilterExpr` over real `scifact_mini_bge` metadata and edge cases.

#[path = "common/ids.rs"]
mod ids;
use ids::{IdName, rid};

use std::path::PathBuf;

use serde_json::{Value, json};
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore,
};

fn load_fixture_json() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("scifact_mini_bge.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn load_f32_fixture(filename: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(filename);
    let bytes = std::fs::read(&path).expect("fixture binary must exist");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
fn component_filter_all_14_ops_on_scifact_mini() {
    let meta = load_fixture_json();
    let docs_vec = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries_vec = load_f32_fixture("scifact_mini_bge_queries.f32");
    let docs = meta["docs"].as_array().unwrap();

    let store = VerifiedStore::options()
        .name("filter_test")
        .dim(384)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let records: Vec<UpsertRecord> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            UpsertRecord::new(docs_vec[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(d["id"].as_str().unwrap()))
                .with_doc_id(d["doc_id"].as_str().unwrap().to_string())
                .with_payload(d.clone())
        })
        .collect();
    store.upsert(records).unwrap();

    let list_ids = |expr: FilterExpr| -> Vec<String> {
        store
            .list(Some(&expr), None)
            .unwrap()
            .into_iter()
            .map(|r| r.id.name())
            .collect()
    };

    let eq_alpha = list_ids(FilterExpr::Eq {
        key: "tenant".into(),
        value: json!("alpha"),
    });
    assert_eq!(eq_alpha.len(), 22);
    let ne_alpha = list_ids(FilterExpr::Ne {
        key: "tenant".into(),
        value: json!("alpha"),
    });
    assert_eq!(ne_alpha.len(), 42);

    // Missing key on Ne returns true (doc_02 included)
    let ne_tags = list_ids(FilterExpr::Ne {
        key: "tags".into(),
        value: json!([]),
    });
    assert!(ne_tags.contains(&"doc_02".to_string()));
    assert!(!ne_tags.contains(&"doc_00".to_string()));

    // Numeric int/float equality (5 == 5.0)
    let eq_num = list_ids(FilterExpr::Eq {
        key: "score_rank".into(),
        value: json!(5.0),
    });
    assert_eq!(eq_num, vec!["doc_05"]);

    assert_eq!(
        list_ids(FilterExpr::Gt {
            key: "score_rank".into(),
            value: json!(60)
        })
        .len(),
        3
    );
    assert_eq!(
        list_ids(FilterExpr::Gte {
            key: "score_rank".into(),
            value: json!(60)
        })
        .len(),
        4
    );
    assert_eq!(
        list_ids(FilterExpr::Lt {
            key: "weight".into(),
            value: json!(0.35)
        })
        .len(),
        4
    );
    assert_eq!(
        list_ids(FilterExpr::Lte {
            key: "weight".into(),
            value: json!(0.3)
        })
        .len(),
        4
    );

    // In & Nin (missing key returns false for In, true for Nin)
    let in_res = list_ids(FilterExpr::In {
        key: "tenant".into(),
        values: vec![json!("alpha"), json!("gamma")],
    });
    assert_eq!(in_res.len(), 43);
    let nin_res = list_ids(FilterExpr::Nin {
        key: "tags".into(),
        values: vec![json!("biomed")],
    });
    assert!(nin_res.contains(&"doc_02".to_string()));
    assert!(nin_res.contains(&"doc_00".to_string()));

    let contains_arr = list_ids(FilterExpr::Contains {
        key: "tags".into(),
        value: json!("clinical"),
    });
    assert!(!contains_arr.is_empty());
    let icontains_title = list_ids(FilterExpr::IContains {
        key: "title".into(),
        value: "CELL".into(),
    });
    let contains_title = list_ids(FilterExpr::Contains {
        key: "title".into(),
        value: json!("cell"),
    });
    assert!(icontains_title.len() >= contains_title.len());

    let any_res = list_ids(FilterExpr::Any {
        key: "tags".into(),
        values: vec![json!("genetics"), json!("verified")],
    });
    assert!(!any_res.is_empty());
    let all_res = list_ids(FilterExpr::All {
        key: "tags".into(),
        values: vec![json!("biomed"), json!("clinical")],
    });
    assert!(!all_res.is_empty());
    assert!(all_res.len() <= any_res.len());

    // IsEmpty (doc_00 has []/"", doc_01 has null, doc_02 is missing)
    let empty_note = list_ids(FilterExpr::IsEmpty {
        key: "optional_note".into(),
    });
    assert_eq!(empty_note, vec!["doc_00", "doc_01", "doc_02"]);
    let empty_tags = list_ids(FilterExpr::IsEmpty { key: "tags".into() });
    assert_eq!(empty_tags, vec!["doc_00", "doc_01", "doc_02"]);

    assert_eq!(
        list_ids(FilterExpr::Wildcard {
            key: "optional_note".into()
        })
        .len(),
        64
    );

    let combined = FilterExpr::And {
        filters: vec![
            FilterExpr::Or {
                filters: vec![
                    FilterExpr::Eq {
                        key: "tenant".into(),
                        value: json!("alpha"),
                    },
                    FilterExpr::Eq {
                        key: "tenant".into(),
                        value: json!("beta"),
                    },
                ],
            },
            FilterExpr::Not {
                filter: Box::new(FilterExpr::Lt {
                    key: "score_rank".into(),
                    value: json!(30),
                }),
            },
        ],
    };
    let sres = store
        .search(
            &queries_vec[..384],
            &SearchOptions::default().with_k(5).with_filter(combined),
        )
        .unwrap();
    assert_eq!(sres.hits.len(), 5);
    for h in &sres.hits {
        let t = h.payload.as_ref().unwrap()["tenant"].as_str().unwrap();
        assert!(t == "alpha" || t == "beta");
        assert!(h.payload.as_ref().unwrap()["score_rank"].as_i64().unwrap() >= 30);
    }

    let none_res = store
        .search(
            &queries_vec[..384],
            &SearchOptions::default()
                .with_k(5)
                .with_filter(FilterExpr::Eq {
                    key: "tenant".into(),
                    value: json!("nonexistent"),
                }),
        )
        .unwrap();
    assert!(none_res.hits.is_empty());
    assert!(none_res.cert.boundary_empty);
}

#[test]
fn component_filter_iso_dates_dotted_keys_and_json_errors() {
    // ISO-8601 comparison across timezones, fractional seconds, leap year, date-only, invalid date fallback
    let payload = json!({
        "ts_utc": "2024-02-29T10:00:00.500Z",
        "ts_plus2": "2024-02-29T12:00:00.500+02:00",
        "ts_minus": "2024-02-29 09:30-0100",
        "date_only": "2024-03-01",
        "not_date": "2024-02-30T10:00:00Z",
        "flag": true,
        "arr": [1, 2, "Hi"],
        "nested": {"owner": "alice", "obj": {}},
        "null_val": null
    });

    assert!(
        FilterExpr::Eq {
            key: "ts_utc".into(),
            value: json!("2024-02-29T12:00:00.5+02:00")
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Lt {
            key: "ts_utc".into(),
            value: json!("2024-02-29T09:30-0100")
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Gt {
            key: "date_only".into(),
            value: json!("2024-02-29T23:59:59Z")
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Eq {
            key: "nested.owner".into(),
            value: json!("alice")
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::IsEmpty {
            key: "nested.obj".into()
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Eq {
            key: "flag".into(),
            value: json!(true)
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Gt {
            key: "flag".into(),
            value: json!(false)
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::IContains {
            key: "arr".into(),
            value: "hi".into()
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::In {
            key: "arr".into(),
            values: vec![json!(2.0)]
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::In {
            key: "arr".into(),
            values: vec![json!(99)]
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Nin {
            key: "arr".into(),
            values: vec![json!(99)]
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Eq {
            key: "null_val".into(),
            value: Value::Null
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::Gt {
            key: "null_val".into(),
            value: json!(0)
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::Any {
            key: "null_val".into(),
            values: vec![json!(1)]
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Any {
            key: "nested.owner".into(),
            values: vec![json!("alice"), json!("bob")]
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::All {
            key: "nested.owner".into(),
            values: vec![json!("alice")]
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::Contains {
            key: "null_val".into(),
            value: json!("a")
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::IContains {
            key: "null_val".into(),
            value: "a".into()
        }
        .matches(&payload)
    );
    // Non-date fallback lexical comparison (Feb 30 is invalid date -> string comparison)
    assert!(
        FilterExpr::Gt {
            key: "not_date".into(),
            value: json!("2024-02-29")
        }
        .matches(&payload)
    );
    assert!(
        FilterExpr::Eq {
            key: "arr".into(),
            value: json!([1, 2, "Hi"])
        }
        .matches(&payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "nested.missing.deep".into(),
            value: json!(1)
        }
        .matches(&payload)
    );
    let edge_payload = json!({
        "big": u64::MAX,
        "bad_m": "2024-13-01",
        "bad_sep": "2024-02-29X10:00:00Z",
        "bad_hms": "2024-02-29T10:00:99Z",
        "bad_frac": "2024-02-29T10:00:00.xyzZ",
        "bad_tz": "2024-02-29T10:00:00+25:00",
        "tz_2digit": "2024-02-29T10:00:00+02",
        "tz_utc": "2024-02-29T08:00:00Z",
        "bad_tz_fmt": "2024-02-29T10:00:00+1"
    });
    assert!(
        FilterExpr::Gt {
            key: "big".into(),
            value: json!(1)
        }
        .matches(&edge_payload)
    );
    assert!(
        FilterExpr::Eq {
            key: "tz_2digit".into(),
            value: json!("2024-02-29T08:00:00Z")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_m".into(),
            value: json!("2024-12-31")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_sep".into(),
            value: json!("2024-02-29T10:00:00Z")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_hms".into(),
            value: json!("2024-02-29T10:01:39Z")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_frac".into(),
            value: json!("2024-02-29T10:00:00Z")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_tz".into(),
            value: json!("2024-02-29T10:00:00Z")
        }
        .matches(&edge_payload)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_tz_fmt".into(),
            value: json!("2024-02-29T10:00:00Z")
        }
        .matches(&edge_payload)
    );

    let parsed = FilterExpr::from_json(r#"{"op":"eq","key":"k","value":1}"#).unwrap();
    assert_eq!(
        parsed,
        FilterExpr::Eq {
            key: "k".into(),
            value: json!(1)
        }
    );
    assert!(matches!(
        FilterExpr::from_json("{bad json"),
        Err(UltrafineError::FilterError(_))
    ));

    let extra = json!({
        "flag": false,
        "naive": "2024-04-15T12:30:00",
        "bad_hms_len": "2023-02-28T1:2",
        "bad_tz_min": "2023-02-28T10:00:00+02:99"
    });
    assert!(!FilterExpr::IsEmpty { key: "flag".into() }.matches(&extra));
    assert!(
        !FilterExpr::In {
            key: "missing".into(),
            values: vec![json!(1)]
        }
        .matches(&extra)
    );
    assert!(
        FilterExpr::Eq {
            key: "naive".into(),
            value: json!("2024-04-15T12:30:00Z")
        }
        .matches(&extra)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_hms_len".into(),
            value: json!("2023-02-28T01:02:00Z")
        }
        .matches(&extra)
    );
    assert!(
        !FilterExpr::Eq {
            key: "bad_tz_min".into(),
            value: json!("2023-02-28T08:00:00Z")
        }
        .matches(&extra)
    );
}

#[test]
fn constructors_build_the_json_forms() {
    let cases = [
        (FilterExpr::eq("k", 1), r#"{"op":"eq","key":"k","value":1}"#),
        (
            FilterExpr::ne("k", "a"),
            r#"{"op":"ne","key":"k","value":"a"}"#,
        ),
        (
            FilterExpr::gt("k", 1.5),
            r#"{"op":"gt","key":"k","value":1.5}"#,
        ),
        (
            FilterExpr::gte("k", 2),
            r#"{"op":"gte","key":"k","value":2}"#,
        ),
        (FilterExpr::lt("k", 3), r#"{"op":"lt","key":"k","value":3}"#),
        (
            FilterExpr::lte("k", 4),
            r#"{"op":"lte","key":"k","value":4}"#,
        ),
        (
            FilterExpr::is_in("k", ["a", "b"]),
            r#"{"op":"in","key":"k","values":["a","b"]}"#,
        ),
        (
            FilterExpr::not_in("k", [1, 2]),
            r#"{"op":"nin","key":"k","values":[1,2]}"#,
        ),
        (
            FilterExpr::contains("k", "x"),
            r#"{"op":"contains","key":"k","value":"x"}"#,
        ),
        (
            FilterExpr::icontains("k", "X"),
            r#"{"op":"icontains","key":"k","value":"X"}"#,
        ),
        (
            FilterExpr::any("k", [true]),
            r#"{"op":"any","key":"k","values":[true]}"#,
        ),
        (
            FilterExpr::all("k", ["a"]),
            r#"{"op":"all","key":"k","values":["a"]}"#,
        ),
        (FilterExpr::is_empty("k"), r#"{"op":"is_empty","key":"k"}"#),
        (
            !FilterExpr::eq("k", 1),
            r#"{"op":"not","filter":{"op":"eq","key":"k","value":1}}"#,
        ),
    ];
    for (built, json) in cases {
        assert_eq!(built, FilterExpr::from_json(json).unwrap(), "{json}");
    }

    let (a, b, c) = (
        FilterExpr::eq("a", 1),
        FilterExpr::eq("b", 2),
        FilterExpr::eq("c", 3),
    );
    let and = a.clone().and(b.clone()).and(a.clone().and(c.clone()));
    assert_eq!(
        and,
        FilterExpr::And {
            filters: vec![a.clone(), b.clone(), a.clone(), c.clone()]
        }
    );
    let or = a.clone().or(b.clone().or(c.clone()));
    assert_eq!(
        or,
        FilterExpr::Or {
            filters: vec![a.clone(), b.clone(), c.clone()]
        }
    );
    // An `Or` inside `and` (and the reverse) stays one nested operand.
    assert_eq!(
        a.clone().and(or.clone()),
        FilterExpr::And {
            filters: vec![a.clone(), or.clone()]
        }
    );
    assert_eq!(a.clone().not(), !a.clone());

    let payload = json!({"a": 1, "b": 5, "c": 3});
    assert!(a.clone().and(c.clone()).matches(&payload));
    assert!(!a.clone().and(b.clone()).matches(&payload));
    assert!(b.clone().or(c).matches(&payload));
    assert!((!b).matches(&payload) && !(!a).matches(&payload));
}

/// A key the operator does not have is an error, at any depth: ignoring it would match more
/// records than the caller asked for.
#[test]
fn filter_json_rejects_unknown_and_missing_fields() {
    for bad in [
        r#"{"op":"eq","key":"k","value":1,"and":[{"op":"eq","key":"t","value":2}]}"#,
        r#"{"op":"in","key":"k","values":[1],"value":1}"#,
        r#"{"op":"is_empty","key":"k","value":true}"#,
        r#"{"op":"and","filters":[{"op":"eq","key":"k","value":1,"x":0}]}"#,
        r#"{"op":"not","filter":{"op":"eq","key":"k","value":1},"key":"k"}"#,
        r#"{"op":"eq","key":"k"}"#,
        r#"{"op":"eq","key":"k","valeu":1}"#,
        r#"{"key":"k","value":1}"#,
    ] {
        assert!(
            matches!(
                FilterExpr::from_json(bad),
                Err(UltrafineError::FilterError(_))
            ),
            "{bad}"
        );
    }
}
