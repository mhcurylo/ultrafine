//! Tests for layered metadata indexes against a flat index.

use roaring::RoaringBitmap;
use serde_json::{Value, json};

use crate::record_payload::Payload;

use crate::filter::FilterExpr;

use super::layers::META_SHARDS;
use super::*;

fn flat(payloads: &[Option<Payload>]) -> MetadataIndex {
    let mut m = MetadataIndex::new();
    m.create_empty_field("tag".into(), FieldIndexType::Keyword);
    m.create_empty_field("n".into(), FieldIndexType::Integer);
    for (s, p) in payloads.iter().enumerate() {
        if let Some(p) = p {
            m.insert_slot(s, p);
        }
    }
    m
}

/// Layered and flat indexes over the same payloads answer every filter alike.
fn same(l: &MetaLayers, payloads: &[Option<Payload>]) {
    let f = flat(payloads);
    assert_eq!(l.live_slots_vec(), f.live_slots_vec());
    for j in [
        r#"{"op":"eq","key":"tag","value":"a"}"#,
        r#"{"op":"ne","key":"tag","value":"a"}"#,
        r#"{"op":"gte","key":"n","value":2}"#,
        r#"{"op":"not","filter":{"op":"lt","key":"n","value":3}}"#,
    ] {
        let e = FilterExpr::from_json(j).unwrap();
        let (a, b) = (l.evaluate(&e), f.evaluate(&e));
        assert_eq!((a.definite, a.uncertain), (b.definite, b.uncertain), "{j}");
    }
}

/// Writes to a shared Main land in the Delta, a write during a fold hides the frozen layer,
/// and a fold installs an index equal to the flat one (or gives up after a reset).
#[test]
fn layers_mask_fold_and_give_up() {
    let p = |t: &str, n: i64| Some(crate::payload!({"tag": t, "n": n}));
    let mut payloads = vec![p("a", 1), p("b", 2), p("a", 3)];
    let mut l = MetaLayers::from_main(flat(&payloads));
    let reader = l.clone();
    let write = |l: &mut MetaLayers, payloads: &mut Vec<Option<Payload>>, s: usize, v| {
        match (payloads.get(s).cloned().flatten(), &v) {
            (Some(old), Some(new)) => l.update_slot(s, &old, new),
            (Some(old), None) => l.remove_slot(s, Some(&old)),
            (None, Some(new)) => l.insert_slot(s, new),
            (None, None) => {}
        }
        if s >= payloads.len() {
            payloads.resize(s + 1, None);
        }
        payloads[s] = v;
    };
    write(&mut l, &mut payloads, 0, p("b", 5));
    write(&mut l, &mut payloads, 1, None);
    write(&mut l, &mut payloads, 3, p("a", 2));
    same(&l, &payloads);
    assert!(l.freeze());
    let fold = l.build_next_main();
    // A second freeze keeps the frozen layer of the fold in progress.
    assert!(l.freeze() && l.frozen.len == 3);
    write(&mut l, &mut payloads, 0, p("a", 0));
    write(&mut l, &mut payloads, 3, None);
    write(&mut l, &mut payloads, 2, p("c", 9));
    write(&mut l, &mut payloads, 4, p("a", 4));
    write(&mut l, &mut payloads, 6, None);
    same(&l, &payloads);
    assert!(l.install_main(fold));
    same(&l, &payloads);
    same(&reader, &[p("a", 1), p("b", 2), p("a", 3)]);
    // A field change during a fold flattens the layers; the fold gives up.
    let _shared = l.clone();
    write(&mut l, &mut payloads, 4, p("d", 1));
    assert!(l.freeze());
    let fold = l.build_next_main();
    assert!(!l.drop_field("missing"));
    assert!(!l.install_main(fold));
    assert_eq!(l.delta_len(), 0);
    same(&l, &payloads);
    l.clear_data();
    assert!(!l.freeze());
    assert!(l.live_slots_vec().is_empty());
}

/// Two or more range leaves on one ordered field evaluate as one two-sided range. The plan
/// equals the intersection of the per-leaf plans, and agrees with `FilterExpr::matches`, for
/// every pair and triple of bounds (inverted, equal-key exclusive, open-ended), on integer,
/// float, datetime and bool fields, with arrays and mistyped values in `fallback`.
#[test]
fn and_merges_same_field_ranges() {
    let mut m = MetadataIndex::new();
    m.create_empty_field("n".into(), FieldIndexType::Integer);
    m.create_empty_field("x".into(), FieldIndexType::Float);
    m.create_empty_field("d".into(), FieldIndexType::Datetime);
    m.create_empty_field("b".into(), FieldIndexType::Bool);
    m.create_empty_field("tag".into(), FieldIndexType::Keyword);
    let mut payloads = Vec::new();
    for i in 0..40i64 {
        let n = match i % 10 {
            8 => json!([i % 7, 3]),
            9 => json!("seven"),
            _ => json!(i % 7),
        };
        payloads.push(crate::payload!({
            "n": n,
            "x": (i % 5) as f64 - 1.5,
            "d": format!("2026-01-{:02}T00:00:00Z", 1 + i % 6),
            "b": i % 3 == 0,
            "tag": if i % 2 == 0 { "a" } else { "b" },
        }));
    }
    payloads.push(crate::payload!({"tag": "a"}));
    for (s, p) in payloads.iter().enumerate() {
        m.insert_slot(s, p);
    }
    let leaf = |op: &str, key: &str, v: Value| json!({"op": op, "key": key, "value": v});
    let fields: [(&str, Vec<Value>); 4] = [
        ("n", (-1..=7).map(|v| json!(v)).collect()),
        (
            "x",
            [-2.0, -1.5, 0.0, 0.5, 2.5, 3.0].map(|v| json!(v)).to_vec(),
        ),
        (
            "d",
            (0..=7)
                .map(|v| json!(format!("2026-01-{:02}T00:00:00Z", v.max(1))))
                .collect(),
        ),
        ("b", vec![json!(false), json!(true)]),
    ];
    let mut checked = 0;
    for (key, values) in &fields {
        let mut leaves = Vec::new();
        for v in values {
            for op in ["gt", "gte", "lt", "lte"] {
                leaves.push(leaf(op, key, v.clone()));
            }
        }
        // A value the field cannot key: the conjunction falls back to per-leaf plans.
        leaves.push(leaf("gte", key, json!("zz")));
        for (i, a) in leaves.iter().enumerate() {
            for b in &leaves[i..] {
                for extra in [
                    None,
                    Some(leaf("lt", key, values[values.len() / 2].clone())),
                ] {
                    let mut kids = vec![a.clone(), b.clone()];
                    kids.extend(extra);
                    kids.push(json!({"op": "eq", "key": "tag", "value": "a"}));
                    let e =
                        FilterExpr::from_json(&json!({"op": "and", "filters": kids}).to_string())
                            .unwrap();
                    let FilterExpr::And { filters } = &e else {
                        unreachable!()
                    };
                    let got = m.evaluate(&e);
                    let want = EvalPlan::and(filters.iter().map(|f| m.evaluate(f)), &m.live);
                    assert_eq!(
                        (&got.definite, &got.uncertain),
                        (&want.definite, &want.uncertain),
                        "{e:?}"
                    );
                    for (s, p) in payloads.iter().enumerate() {
                        let s = s as u32;
                        if got.definite.contains(s) {
                            assert!(e.matches(p), "{e:?} slot {s}");
                        } else if !got.uncertain.contains(s) {
                            assert!(!e.matches(p), "{e:?} slot {s}");
                        }
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000);
    // Range leaves on a keyword field are not keyword-indexed: every live slot is uncertain.
    let e = FilterExpr::from_json(
        &json!({"op": "and", "filters": [leaf("gte", "tag", json!("a")), leaf("lt", "tag", json!("b"))]})
            .to_string(),
    )
    .unwrap();
    let got = m.evaluate(&e);
    assert!(got.definite.is_empty());
    assert_eq!(got.uncertain, m.live);

    // Asked directly: a probe is the evaluation intersected with the candidates, and leaves that
    // are not ranges of the field's type have no plan.
    let cand: RoaringBitmap = (0..payloads.len() as u32).step_by(3).collect();
    for (key, values) in &fields {
        let idx = &m.fields[*key];
        let of = |op: &str, v: &Value| FilterExpr::from_json(&leaf(op, key, v.clone()).to_string());
        let (lo, hi) = (
            of("gte", &values[0]).unwrap(),
            of("lt", &values[1]).unwrap(),
        );
        let all = idx.evaluate_ranges(&[&lo, &hi]).unwrap();
        let some = idx.probe_ranges(&[&lo, &hi], &cand).unwrap();
        assert_eq!(some.definite, all.definite & &cand, "{key}");
        assert_eq!(some.uncertain, all.uncertain & &cand, "{key}");
        let eq = of("eq", &values[0]).unwrap();
        assert!(idx.evaluate_ranges(&[&lo, &eq]).is_none(), "{key}");
    }
    let FilterExpr::And { filters } = &e else {
        unreachable!()
    };
    let leaves: Vec<&FilterExpr> = filters.iter().collect();
    assert!(m.fields["tag"].evaluate_ranges(&leaves).is_none());
    assert!(m.fields["tag"].probe_ranges(&leaves, &cand).is_none());
}

/// `all` of two different keys matches no slot with one key, over every slot and over candidates.
/// Ranks are given for the slots below the bound only. An operand that is not finite needs no index.
#[test]
fn all_of_two_keys_short_ranks_and_operands_without_an_index() {
    let mut m = MetadataIndex::new();
    m.create_empty_field("n".into(), FieldIndexType::Integer);
    m.create_empty_field("b".into(), FieldIndexType::Bool);
    m.create_empty_field("tag".into(), FieldIndexType::Keyword);
    for s in 0..6usize {
        let tag = format!("t{}", 5 - s);
        m.insert_slot(s, &crate::payload!({"n": s, "b": s % 2 == 1, "tag": tag}));
    }
    let cand: RoaringBitmap = (1..4).collect();
    for (keys, want) in [("[2, 3]", vec![]), ("[2, 2]", vec![2])] {
        let e = FilterExpr::from_json(&format!(r#"{{"op":"all","key":"n","values":{keys}}}"#));
        let e = e.unwrap();
        for plan in [m.evaluate(&e), m.probe(&e, &cand)] {
            assert_eq!(plan.definite.iter().collect::<Vec<_>>(), want, "{keys}");
            assert!(plan.uncertain.is_empty());
        }
    }
    for (field, want) in [("n", [0, 1, 2]), ("b", [0, 1, 0]), ("tag", [5, 4, 3])] {
        assert_eq!(m.key_ranks(field, 3).unwrap(), want, "{field}");
    }
    let missing = |e| m.missing_indexes(&e);
    assert!(missing(FilterExpr::gt("price", f64::NAN)).is_empty());
    assert_eq!(
        missing(FilterExpr::gt("price", 1.5)),
        [("price".to_string(), FieldIndexType::Float)]
    );
}

/// Keyword keys enough for both rebuild rules: a Delta shard keeps its keys in the map however
/// many are new, and `settle` moves what a bulk build left pending into the base.
#[test]
fn many_new_keywords_in_a_delta_and_at_the_end_of_a_bulk_build() {
    let value = |s: usize| crate::payload!({"tag": format!("k{s}")});
    let finds = |l: &dyn Fn(&FilterExpr) -> EvalPlan, s: usize| {
        let plan = l(&FilterExpr::eq("tag", format!("k{s}")));
        assert_eq!(plan.definite.iter().collect::<Vec<_>>(), [s as u32]);
        assert!(plan.uncertain.is_empty());
    };
    // Slots a multiple of the shard count apart share one shard.
    let slot = |i: usize| i * META_SHARDS;
    let mut l = MetaLayers::from_main(flat(&[Some(value(0))]));
    let reader = l.clone();
    for i in 1..5000 {
        l.insert_slot(slot(i), &value(slot(i)));
    }
    assert_eq!(l.active_shard(0).keywords_held("tag"), (0, 4999));
    for i in [0, 1, 4095, 4096, 4097, 4999] {
        finds(&|e| l.evaluate(e), slot(i));
    }
    drop(reader);

    // Rebuilds come at 4097 new keys, then at one eighth of all keys: 47,500 leaves 4,688 pending.
    let mut m = MetadataIndex::new();
    m.create_empty_field("tag".into(), FieldIndexType::Keyword);
    for s in 0..47_500 {
        m.insert_slot(s, &value(s));
    }
    assert_eq!(m.keywords_held("tag"), (42_812, 4688));
    m.settle_field("tag");
    assert_eq!(m.keywords_held("tag"), (47_500, 0));
    for s in [0, 4097, 42_811, 42_812, 47_499] {
        finds(&|e| m.evaluate(e), s);
    }
}

/// Sorted-array ordered indexes through every write path: in-place writes to Main, writes to
/// Delta layers under a held reader, folds (`absorb`), and ascending and permuted `remap`, at
/// sizes that rebuild the base several times. Every range, `eq`, `in` and `ne` filter on an
/// integer and a float field selects exactly the slots `FilterExpr::matches` accepts, and
/// `key_ranks` orders slots by key.
#[test]
fn sorted_keys_match_brute_force() {
    let mut rng = 11u64;
    let mut next = move |m: u64| {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % m
    };
    let mut m = MetadataIndex::new();
    m.create_empty_field("n".into(), FieldIndexType::Integer);
    m.create_empty_field("x".into(), FieldIndexType::Float);
    let mut l = MetaLayers::from_main(m);
    let mut payloads: Vec<Option<Payload>> = Vec::new();
    let mut reader: Option<MetaLayers> = None;
    let payload = |next: &mut dyn FnMut(u64) -> u64| {
        let n = next(400) as i64 - 50;
        let x = (next(300) as f64 - 100.0) / 4.0;
        crate::payload!({"n": n, "x": x})
    };
    let check = |l: &MetaLayers, payloads: &[Option<Payload>], next: &mut dyn FnMut(u64) -> u64| {
        for _ in 0..12 {
            let (a, b) = (next(420) as i64 - 60, next(420) as i64 - 60);
            let (xa, xb) = (
                (next(320) as f64 - 110.0) / 4.0,
                (next(320) as f64 - 110.0) / 4.0,
            );
            for j in [
                json!({"op": "and", "filters": [
                    {"op": "gte", "key": "n", "value": a}, {"op": "lt", "key": "n", "value": b}]}),
                json!({"op": "and", "filters": [
                    {"op": "gt", "key": "n", "value": a}, {"op": "lte", "key": "n", "value": b}]}),
                json!({"op": "gte", "key": "n", "value": a}),
                json!({"op": "lt", "key": "n", "value": b}),
                json!({"op": "eq", "key": "n", "value": a}),
                json!({"op": "ne", "key": "n", "value": a}),
                json!({"op": "in", "key": "n", "values": [a, b]}),
                json!({"op": "and", "filters": [
                    {"op": "gt", "key": "x", "value": xa}, {"op": "lte", "key": "x", "value": xb}]}),
                json!({"op": "gte", "key": "x", "value": xa}),
                json!({"op": "eq", "key": "x", "value": xb}),
            ] {
                let e = FilterExpr::from_json(&j.to_string()).unwrap();
                let plan = l.evaluate(&e);
                assert!(plan.uncertain.is_empty(), "{j}");
                let want: RoaringBitmap = payloads
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.as_ref().is_some_and(|p| e.matches(p)))
                    .map(|(s, _)| s as u32)
                    .collect();
                assert_eq!(plan.definite, want, "{j}");
            }
        }
        let ranks = l.key_ranks("n", payloads.len()).unwrap();
        let mut by_rank: Vec<(u32, i64)> = payloads
            .iter()
            .enumerate()
            .filter_map(|(s, p)| p.as_ref().map(|p| (ranks[s], p["n"].as_i64().unwrap())))
            .collect();
        by_rank.sort_unstable();
        assert!(
            by_rank
                .windows(2)
                .all(|w| (w[0].0 == w[1].0) == (w[0].1 == w[1].1))
        );
        assert!(by_rank.windows(2).all(|w| w[0].1 <= w[1].1));
    };
    for round in 0..12 {
        for _ in 0..3000 {
            let live: Vec<usize> = (0..payloads.len())
                .filter(|&s| payloads[s].is_some())
                .collect();
            let op = next(10);
            if op < 5 || live.is_empty() {
                let p = payload(&mut next);
                l.insert_slot(payloads.len(), &p);
                payloads.push(Some(p));
            } else if op < 8 {
                let s = live[next(live.len() as u64) as usize];
                let p = payload(&mut next);
                l.update_slot(s, payloads[s].as_ref().unwrap(), &p);
                payloads[s] = Some(p);
            } else {
                let s = live[next(live.len() as u64) as usize];
                l.remove_slot(s, payloads[s].as_ref());
                payloads[s] = None;
            }
        }
        check(&l, &payloads, &mut next);
        match round % 4 {
            // Hold a reader: the next round's writes go to Delta layers, folded after.
            0 => reader = Some(l.clone()),
            1 => {
                drop(reader.take());
                assert!(l.freeze());
                let next_main = l.build_next_main();
                assert!(l.install_main(next_main));
            }
            // Compaction: drop dead slots, keep order (2) or reverse it (3).
            r => {
                let mut live: Vec<usize> = (0..payloads.len())
                    .filter(|&s| payloads[s].is_some())
                    .collect();
                if r == 3 {
                    live.reverse();
                }
                l.remap(&live, payloads.len());
                payloads = live.iter().map(|&s| payloads[s].clone()).collect();
            }
        }
        check(&l, &payloads, &mut next);
    }
    assert!(payloads.len() > 10_000);
}

/// The plan of `e` with every `And` child evaluated in full: the per-child plans `And`, `Or`
/// and `Not` combine without probing.
fn reference(m: &MetadataIndex, e: &FilterExpr) -> EvalPlan {
    match e {
        FilterExpr::And { filters } => {
            EvalPlan::and(filters.iter().map(|f| reference(m, f)), &m.live)
        }
        FilterExpr::Or { filters } => {
            EvalPlan::or(filters.iter().map(|f| reference(m, f)), &m.live)
        }
        FilterExpr::Not { filter } => reference(m, filter).complement(&m.live),
        leaf => m.evaluate(leaf),
    }
}

/// `And` probes later children over the running set instead of building them. Through in-place
/// writes (the `recent` overlay and `removed`), Delta layers under a held reader, folds and both
/// remaps, on keyword, integer, float, bool and datetime fields holding arrays, mistyped,
/// `null` and missing values: the layered plan of every random filter equals the reference on
/// a flat index, `probe` over a random candidate set equals the reference intersected with it,
/// and the plan agrees with `FilterExpr::matches`.
#[test]
fn and_probe_matches_full_evaluation() {
    let mut rng = 29u64;
    let mut next = move |m: u64| {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % m
    };
    let kinds = [
        ("tag", FieldIndexType::Keyword),
        ("n", FieldIndexType::Integer),
        ("x", FieldIndexType::Float),
        ("b", FieldIndexType::Bool),
        ("d", FieldIndexType::Datetime),
        // Present on about 1 slot in 8: a rebuilt base keeps no slot -> position column.
        ("s", FieldIndexType::Integer),
    ];
    let new_index = || {
        let mut m = MetadataIndex::new();
        for (f, k) in kinds {
            m.create_empty_field(f.into(), k);
        }
        m
    };
    let value = |next: &mut dyn FnMut(u64) -> u64, field: &str| -> Option<Value> {
        if field == "s" && next(8) != 0 {
            return None;
        }
        let odd = next(20);
        if odd == 0 {
            return None;
        }
        Some(match (field, odd) {
            (_, 1) => Value::Null,
            ("tag", 2) => json!(["a", "c"]),
            ("tag", 3) => json!(7),
            ("tag", _) => json!(["a", "b", "c", "d"][next(4) as usize]),
            ("n", 2) => json!([1, 2]),
            ("n", 3) => json!("seven"),
            ("n", _) => json!(next(300) as i64 - 20),
            ("x", 2) => json!("x"),
            ("x", _) => json!((next(80) as f64 - 20.0) / 4.0),
            ("b", 2) => json!(1),
            ("b", _) => json!(next(2) == 0),
            ("d", 2) => json!(5),
            ("s", _) => json!(next(300) as i64 - 20),
            (_, _) => json!(format!("2026-01-{:02}T00:00:00Z", 1 + next(28))),
        })
    };
    let payload = |next: &mut dyn FnMut(u64) -> u64| {
        let mut p = serde_json::Map::new();
        for (f, _) in kinds {
            if let Some(v) = value(next, f) {
                p.insert(f.into(), v);
            }
        }
        Payload::from(p)
    };
    fn leaf(next: &mut dyn FnMut(u64) -> u64) -> Value {
        match next(31) {
            0 => {
                let v = ["a", "b", "c", "z"][next(4) as usize];
                json!({"op": "eq", "key": "tag", "value": v})
            }
            1 => json!({"op": "ne", "key": "tag", "value": "a"}),
            2 => json!({"op": "in", "key": "tag", "values": ["b", "c"]}),
            3 => json!({"op": "nin", "key": "tag", "values": ["a", "d"]}),
            4 => json!({"op": "gte", "key": "n", "value": next(300) as i64 - 30}),
            5 => json!({"op": "lt", "key": "n", "value": next(300) as i64 - 30}),
            6 => json!({"op": "eq", "key": "n", "value": next(300) as i64 - 20}),
            7 => json!({"op": "ne", "key": "n", "value": next(300) as i64 - 20}),
            8 => {
                json!({"op": "in", "key": "n", "values": [next(300) as i64 - 20, next(300) as i64 - 20]})
            }
            9 => json!({"op": "lte", "key": "x", "value": (next(80) as f64 - 20.0) / 4.0}),
            10 => json!({"op": "eq", "key": "b", "value": next(2) == 0}),
            11 => {
                json!({"op": "gt", "key": "d", "value": format!("2026-01-{:02}T00:00:00Z", 1 + next(28))})
            }
            12 => {
                let k = ["tag", "n", "x"][next(3) as usize];
                json!({"op": "is_empty", "key": k})
            }
            13 => json!({"op": "any", "key": "tag", "values": ["c", "d"]}),
            14 => json!({"op": "all", "key": "tag", "values": ["a", "c"]}),
            15 => json!({"op": "all", "key": "n", "values": [1, 2]}),
            16 => json!({"op": "contains", "key": "tag", "value": "a"}),
            17 => json!({"op": "wildcard", "key": "tag"}),
            // Values or operators a field's keys cannot answer: probed rows stay uncertain.
            18 => json!({"op": "in", "key": "n", "values": [1, "seven"]}),
            19 => json!({"op": "eq", "key": "tag", "value": 7}),
            20 => json!({"op": "all", "key": "tag", "values": [7]}),
            21 => json!({"op": "gt", "key": "tag", "value": "b"}),
            22 => json!({"op": "nin", "key": "n", "values": [1, "seven"]}),
            23 => json!({"op": "lt", "key": "b", "value": true}),
            24 => json!({"op": "gte", "key": "s", "value": next(300) as i64 - 30}),
            26..=29 => {
                let j = [
                    json!({"op": "ne", "key": "tag", "value": "z"}),
                    json!({"op": "ne", "key": "tag", "value": 7}),
                    json!({"op": "nin", "key": "tag", "values": [7]}),
                    json!({"op": "all", "key": "tag", "values": ["a", "z"]}),
                    json!({"op": "all", "key": "n", "values": [1, "seven"]}),
                    json!({"op": "and", "filters": []}),
                    // A range pair on a keyword field is two leaves, not one range.
                    json!({"op": "and", "filters": [
                        {"op": "gt", "key": "tag", "value": "a"},
                        {"op": "lt", "key": "tag", "value": "d"}
                    ]}),
                    // Lower bound first: both merge orders.
                    json!({"op": "and", "filters": [
                        {"op": "gte", "key": "n", "value": next(300) as i64 - 30},
                        {"op": "lte", "key": "n", "value": next(300) as i64 - 30}
                    ]}),
                ];
                j[next(j.len() as u64) as usize].clone()
            }
            // Two ranges on a bool field merge into one empty range.
            25 => json!({"op": "and", "filters": [
                {"op": "gte", "key": "b", "value": true},
                {"op": "lt", "key": "b", "value": true}
            ]}),
            _ => json!({"op": "gte", "key": "unindexed", "value": 3}),
        }
    }
    fn expr(next: &mut dyn FnMut(u64) -> u64, depth: u32) -> Value {
        if depth == 0 || next(3) == 0 {
            return leaf(next);
        }
        match next(4) {
            0 | 1 => {
                let k = 2 + next(3) as usize;
                let mut kids: Vec<Value> = (0..k).map(|_| expr(next, depth - 1)).collect();
                // Range pairs on one field merge into one term.
                if next(2) == 0 {
                    kids.push(json!({"op": "lt", "key": "n", "value": next(300) as i64 - 30}));
                    kids.push(json!({"op": "gte", "key": "n", "value": next(300) as i64 - 30}));
                }
                json!({"op": "and", "filters": kids})
            }
            2 => json!({"op": "or", "filters": [expr(next, depth - 1), expr(next, depth - 1)]}),
            _ => json!({"op": "not", "filter": expr(next, depth - 1)}),
        }
    }
    let mut l = MetaLayers::from_main(new_index());
    let mut payloads: Vec<Option<Payload>> = Vec::new();
    let mut reader: Option<MetaLayers> = None;
    let mut checked = 0;
    let mut check =
        |l: &MetaLayers, payloads: &[Option<Payload>], next: &mut dyn FnMut(u64) -> u64| {
            let mut flat = new_index();
            for (s, p) in payloads.iter().enumerate() {
                if let Some(p) = p {
                    flat.insert_slot(s, p);
                }
            }
            for _ in 0..60 {
                let j = expr(next, 3);
                let e = FilterExpr::from_json(&j.to_string()).unwrap();
                let want = reference(&flat, &e);
                let got = l.evaluate(&e);
                assert_eq!(
                    (&got.definite, &got.uncertain),
                    (&want.definite, &want.uncertain),
                    "{j}"
                );
                // A candidate set from a few to most live slots.
                let keep = 1 + next(64);
                let cand: RoaringBitmap = flat.live.iter().filter(|_| next(keep) == 0).collect();
                let p = flat.probe(&e, &cand);
                assert_eq!(
                    (&p.definite, &p.uncertain),
                    (&(&want.definite & &cand), &(&want.uncertain & &cand)),
                    "{j}"
                );
                for (s, pl) in payloads.iter().enumerate() {
                    let (s, Some(pl)) = (s as u32, pl) else {
                        continue;
                    };
                    if got.definite.contains(s) {
                        assert!(e.matches(pl), "{j} slot {s}");
                    } else if !got.uncertain.contains(s) {
                        assert!(!e.matches(pl), "{j} slot {s}");
                    }
                }
                checked += 1;
            }
        };
    for round in 0..8 {
        for _ in 0..2500 {
            let live: Vec<usize> = (0..payloads.len())
                .filter(|&s| payloads[s].is_some())
                .collect();
            let op = next(10);
            if op < 5 || live.is_empty() {
                let p = payload(&mut next);
                l.insert_slot(payloads.len(), &p);
                payloads.push(Some(p));
            } else if op < 8 {
                let s = live[next(live.len() as u64) as usize];
                let p = payload(&mut next);
                l.update_slot(s, payloads[s].as_ref().unwrap(), &p);
                payloads[s] = Some(p);
            } else {
                let s = live[next(live.len() as u64) as usize];
                l.remove_slot(s, payloads[s].as_ref());
                payloads[s] = None;
            }
        }
        check(&l, &payloads, &mut next);
        match round % 4 {
            0 => reader = Some(l.clone()),
            1 => {
                drop(reader.take());
                assert!(l.freeze());
                let next_main = l.build_next_main();
                assert!(l.install_main(next_main));
            }
            r => {
                let mut live: Vec<usize> = (0..payloads.len())
                    .filter(|&s| payloads[s].is_some())
                    .collect();
                if r == 3 {
                    live.reverse();
                }
                l.remap(&live, payloads.len());
                payloads = live.iter().map(|&s| payloads[s].clone()).collect();
            }
        }
        check(&l, &payloads, &mut next);
    }
    assert!(checked >= 900);
}

/// Every kind keys an array's repeated items once or not at all, and removing a slot that holds
/// nothing changes nothing.
#[test]
fn repeated_items_are_unindexed_once_and_removal_is_idempotent() {
    let ts = "2024-01-01T00:00:00Z";
    for (kind, scalar, other) in [
        (FieldIndexType::Keyword, json!("a"), json!("b")),
        (FieldIndexType::Integer, json!(1), json!(2)),
        (FieldIndexType::Float, json!(1.5), json!(2.5)),
        (FieldIndexType::Bool, json!(true), json!(false)),
        (
            FieldIndexType::Datetime,
            json!(ts),
            json!("2025-01-01T00:00:00Z"),
        ),
    ] {
        let values = [
            scalar.clone(),
            json!([scalar, scalar]),
            json!([scalar, other, scalar]),
            json!([[scalar], [scalar]]),
            json!([]),
        ];
        let payload = |v: &Value| crate::payload!({"k": v});
        let filters = [
            FilterExpr::eq("k", scalar.clone()),
            FilterExpr::eq("k", other.clone()),
            FilterExpr::gte("k", scalar.clone()),
            FilterExpr::Any {
                key: "k".into(),
                values: vec![scalar.clone().into()],
            },
            FilterExpr::IsEmpty { key: "k".into() },
        ];
        let index = |vals: &[Option<&Value>]| {
            let mut m = MetadataIndex::new();
            m.create_empty_field("k".into(), kind);
            for (slot, v) in vals.iter().enumerate() {
                if let Some(v) = v {
                    m.insert_slot(slot, &payload(v));
                }
            }
            m
        };
        let answers = |m: &MetadataIndex| -> Vec<_> {
            filters
                .iter()
                .map(|f| m.evaluate(f))
                .map(|p| (p.definite, p.uncertain))
                .collect()
        };
        for gone in 0..values.len() {
            let mut kept: Vec<Option<&Value>> = values.iter().map(Some).collect();
            let mut m = index(&kept);
            kept[gone] = None;
            for time in 1..=2 {
                m.remove_slot(gone, Some(&payload(&values[gone])));
                assert_eq!(
                    answers(&m),
                    answers(&index(&kept)),
                    "{kind}: {} removed {time} times",
                    values[gone]
                );
            }
        }
        // The only holder of its keys, so that each one's entry goes with it.
        for v in &values {
            let mut m = index(&[Some(v)]);
            m.remove_slot(0, Some(&payload(v)));
            m.remove_slot(0, Some(&payload(v)));
            assert_eq!(answers(&m), answers(&index(&[])), "{kind}: {v}");
        }
    }
}

/// Keyword indexes whose keys are mostly held by one slot, at sizes that build and rebuild the
/// hash-sorted base: in-place writes, Delta layers under a held reader, folds, both remaps. For
/// scalars, arrays, repeated and absent keys, every keyword operator's plan, resolved against the
/// payloads, equals brute force, alone and probed over a candidate set, and `key_ranks` orders
/// slots by string.
#[test]
fn near_unique_keywords_match_brute_force() {
    let mut rng = 17u64;
    let mut next = move |m: u64| {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % m
    };
    // About one key in four is written twice or more; 16 keys are common.
    let key = |next: &mut dyn FnMut(u64) -> u64| match next(10) {
        0 => format!("common-{}", next(16)),
        _ => format!("key-{:06}", next(60_000)),
    };
    let payload = |next: &mut dyn FnMut(u64) -> u64| match next(12) {
        0 => crate::payload!({"id": [key(next), key(next), key(next)]}),
        1 => crate::payload!({"id": 7}),
        2 => crate::payload!({}),
        _ => crate::payload!({"id": key(next)}),
    };
    let mut m = MetadataIndex::new();
    m.create_empty_field("id".into(), FieldIndexType::Keyword);
    let mut l = MetaLayers::from_main(m);
    let mut payloads: Vec<Option<Payload>> = Vec::new();
    let mut reader: Option<MetaLayers> = None;
    let check = |l: &MetaLayers, payloads: &[Option<Payload>], next: &mut dyn FnMut(u64) -> u64| {
        let cand: RoaringBitmap = l.live_bitmap().iter().filter(|_| next(50) == 0).collect();
        let fallback: RoaringBitmap = (0u32..)
            .zip(payloads)
            .filter(|(_, p)| p.as_ref().is_some_and(|p| p.get("id") == Some(&json!(7))))
            .map(|(s, _)| s)
            .collect();
        let resolve = |e: &FilterExpr, plan: EvalPlan| {
            assert!(plan.definite.is_disjoint(&plan.uncertain), "{e:?}");
            let checked = plan
                .uncertain
                .iter()
                .filter(|&s| e.matches(payloads[s as usize].as_ref().expect("a live slot")));
            plan.definite | checked.collect::<RoaringBitmap>()
        };
        for _ in 0..12 {
            // A stored value of a random slot half of the time, so that hits are common.
            let mut k = || match payloads[next(payloads.len() as u64) as usize].as_ref() {
                Some(p) if p.get("id").is_some_and(Value::is_string) => p["id"].clone(),
                Some(p) if p.get("id").is_some_and(Value::is_array) => p["id"][1].clone(),
                _ => json!(key(next)),
            };
            let (a, b, c) = (k(), k(), k());
            for j in [
                json!({"op": "eq", "key": "id", "value": a}),
                json!({"op": "ne", "key": "id", "value": a}),
                json!({"op": "in", "key": "id", "values": [a, b, c, a]}),
                json!({"op": "nin", "key": "id", "values": [a, b, c]}),
                json!({"op": "any", "key": "id", "values": [b, c]}),
                json!({"op": "all", "key": "id", "values": [a, a]}),
                json!({"op": "all", "key": "id", "values": [a, b]}),
                json!({"op": "all", "key": "id", "values": []}),
                json!({"op": "not", "filter": {"op": "eq", "key": "id", "value": b}}),
            ] {
                let e = FilterExpr::from_json(&j.to_string()).unwrap();
                let want: RoaringBitmap = payloads
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.as_ref().is_some_and(|p| e.matches(p)))
                    .map(|(s, _)| s as u32)
                    .collect();
                let plan = l.evaluate(&e);
                assert!(plan.uncertain.is_subset(&fallback), "{j}");
                assert_eq!(resolve(&e, plan), want, "{j}");
                if let Some(bm) = l.exact_bitmap(&e) {
                    assert_eq!(*bm, want, "{j}");
                }
                if l.delta_len() == 0 {
                    let probed = l.probe_main(&e, &cand);
                    assert!(probed.uncertain.is_subset(&cand), "{j}");
                    assert_eq!(resolve(&e, probed), &want & &cand, "{j}");
                }
            }
        }
        let ranks = l.key_ranks("id", payloads.len()).unwrap();
        let mut by_rank: Vec<(u32, &str)> = Vec::new();
        for (s, p) in payloads.iter().enumerate() {
            match p.as_ref().and_then(|p| p.get("id")?.as_str()) {
                Some(k) => by_rank.push((ranks[s], k)),
                None => assert_eq!(ranks[s], u32::MAX),
            }
        }
        by_rank.sort_unstable();
        assert!(
            by_rank
                .windows(2)
                .all(|w| w[0].1 <= w[1].1 && (w[0].0 == w[1].0) == (w[0].1 == w[1].1))
        );
    };
    for round in 0..8 {
        for _ in 0..9000 {
            let s = next(payloads.len().max(1) as u64) as usize;
            let live = payloads.get(s).is_some_and(Option::is_some);
            match next(10) {
                0..=1 if live => {
                    let p = payload(&mut next);
                    l.update_slot(s, payloads[s].as_ref().unwrap(), &p);
                    payloads[s] = Some(p);
                }
                2 if live => {
                    l.remove_slot(s, payloads[s].as_ref());
                    payloads[s] = None;
                }
                _ => {
                    let p = payload(&mut next);
                    l.insert_slot(payloads.len(), &p);
                    payloads.push(Some(p));
                }
            }
        }
        check(&l, &payloads, &mut next);
        match round % 4 {
            0 => reader = Some(l.clone()),
            1 => {
                drop(reader.take());
                assert!(l.freeze());
                let next_main = l.build_next_main();
                assert!(l.install_main(next_main));
            }
            r => {
                let mut live: Vec<usize> = (0..payloads.len())
                    .filter(|&s| payloads[s].is_some())
                    .collect();
                if r == 3 {
                    live.reverse();
                }
                l.remap(&live, payloads.len());
                payloads = live.iter().map(|&s| payloads[s].clone()).collect();
            }
        }
        check(&l, &payloads, &mut next);
    }
}
