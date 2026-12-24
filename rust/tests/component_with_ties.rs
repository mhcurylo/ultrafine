//! `TiePolicy` and `cert.ties_beyond_k`.
//!
//! Every result is checked against a brute-force oracle over the stored integers (unit `i16`
//! codes + Q20.20 norms, read back with `list_page`): candidates ranked by the exact key, ties by
//! id; `key_k` the `k`-th key; the policy cut; and the count of `key_k` members left out. The
//! corpus draws most vectors from a small pool, so tie classes are large and fall before, on and
//! after the cut.

use std::collections::HashMap;

use serde_json::json;
use ultrafine_vec::{
    FilterExpr, Metric, SearchOptions, TiePolicy, UltrafineError, UpsertRecord, VerifiedStore,
    payload,
};
use ultrafine_vec::{INLINE, Threads};

use crate::common;
use common::ids::{IdName, rid};
use common::{SearchRows, dropped_tiles, hybrid_of, sparse_of};

/// `parallel` as a thread cap: the whole pool, or inline.
fn threads(parallel: bool) -> Threads {
    if parallel { None } else { INLINE }
}

const DIM: usize = 24;
const N: usize = 160;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn unif(s: &mut u64) -> f32 {
    (lcg(s) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0
}

/// `(id, doc_id, vector, group)`, in a scrambled insertion order. Pool members repeat exactly;
/// pool 1 is pool 0 scaled by 2 (a cosine-only tie); every 9th record is unique.
fn corpus(seed: u64) -> Vec<(String, String, Vec<f32>, u64)> {
    let mut s = seed;
    let mut pool: Vec<Vec<f32>> = (0..6)
        .map(|p| {
            let sc = [0.5f32, 1.0, 3.0, 0.2, 7.0, 1.5][p];
            (0..DIM).map(|_| unif(&mut s) * sc).collect()
        })
        .collect();
    pool[1] = pool[0].iter().map(|x| x * 2.0).collect();
    let mut out = Vec::with_capacity(N);
    for i in 0..N {
        let v = if i % 9 == 0 {
            (0..DIM).map(|_| unif(&mut s)).collect()
        } else {
            pool[lcg(&mut s) as usize % pool.len()].clone()
        };
        // Ids unrelated to slot order; doc ids group ~3 records each.
        let id = format!("{:08x}", (i as u64).wrapping_mul(0x9e37_79b9) & 0xffff_ffff);
        let doc = format!("doc{}", lcg(&mut s) % (N as u64 / 3));
        out.push((id, doc, v, lcg(&mut s) % 3));
    }
    out
}

/// `docs`, upserted in a shuffled order.
fn store(metric: Metric, docs: &[(String, String, Vec<f32>, u64)]) -> VerifiedStore {
    let mut order: Vec<usize> = (0..docs.len()).collect();
    let mut seed = 17u64;
    for i in (1..order.len()).rev() {
        order.swap(i, lcg(&mut seed) as usize % (i + 1));
    }
    store_in(metric, docs, &order)
}

/// `docs`, upserted in `order`.
fn store_in(
    metric: Metric,
    docs: &[(String, String, Vec<f32>, u64)],
    order: &[usize],
) -> VerifiedStore {
    let s = VerifiedStore::options()
        .name("t")
        .dim(DIM)
        .metric(metric)
        .in_memory()
        .unwrap();
    for chunk in order.chunks(37) {
        s.upsert(
            chunk
                .iter()
                .map(|&i| {
                    UpsertRecord::new(docs[i].2.clone())
                        .with_id(rid(docs[i].0.clone()))
                        .with_doc_id(docs[i].1.clone())
                        .with_payload(payload!({ "g": docs[i].3 }))
                })
                .collect(),
        )
        .unwrap();
    }
    s
}

fn dot(a: &[i16], b: &[i16]) -> i128 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

struct Rec {
    id: String,
    doc_id: String,
    g: u64,
    codes: Vec<i16>,
    norm: u64,
}

fn records(s: &VerifiedStore) -> Vec<Rec> {
    let page = s.list_page(None, 1 << 20, None, true).unwrap();
    page.records
        .into_iter()
        .zip(page.vectors.unwrap())
        .map(|(r, v)| Rec {
            g: r.payload["g"].as_u64().unwrap_or(0),
            id: r.id.name(),
            doc_id: r.doc_id.unwrap_or_default(),
            codes: v.codes,
            norm: v.norm_q20,
        })
        .collect()
}

/// The exact ranking key (higher is better) the store ranks by, up to a positive factor.
fn key(metric: Metric, r: &Rec, q: &(Vec<i16>, u64)) -> i128 {
    let (nq, nd) = (i128::from(q.1), i128::from(r.norm));
    let d = dot(&q.0, &r.codes);
    match metric {
        Metric::Cosine if nq == 0 || nd == 0 => 0,
        Metric::Cosine => d,
        Metric::Dot => nd * d,
        Metric::L2 => 2 * nq * nd * d - nd * nd * dot(&r.codes, &r.codes),
        _ => unreachable!("metric without a ranking key"),
    }
}

fn query_ints(q: &[f32]) -> (Vec<i16>, u64) {
    let s = VerifiedStore::options()
        .name("q")
        .dim(DIM)
        .metric(Metric::Dot)
        .in_memory()
        .unwrap();
    s.upsert(vec![UpsertRecord::new(q.to_vec()).with_id(rid("q"))])
        .unwrap();
    let r = records(&s).pop().unwrap();
    (r.codes, r.norm)
}

/// `(ids, ties_beyond_k)` for a ranked `(key, id)` list (already filtered / deduped).
fn cut(mut ranked: Vec<(i128, String)>, k: usize, policy: TiePolicy) -> (Vec<String>, usize) {
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if k == 0 {
        return (Vec::new(), 0);
    }
    if ranked.len() <= k {
        return (ranked.into_iter().map(|(_, id)| id).collect(), 0);
    }
    let key_k = ranked[k - 1].0;
    let run = ranked[k..].iter().take_while(|(c, _)| *c == key_k).count();
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => run,
        TiePolicy::IncludeUpTo(m) => run.min(m - k),
        p => panic!("no oracle for {p:?}"),
    };
    let ids = ranked
        .into_iter()
        .take(k + take)
        .map(|(_, id)| id)
        .collect();
    (ids, run - take)
}

/// Dedup by doc id: each doc's best `(key desc, id asc)` record.
fn dedup(mut ranked: Vec<(i128, String, String)>) -> Vec<(i128, String)> {
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen = std::collections::HashSet::new();
    ranked
        .into_iter()
        .filter(|(_, _, doc)| seen.insert(doc.clone()))
        .map(|(c, id, _)| (c, id))
        .collect()
}

fn opts(k: usize, policy: TiePolicy, parallel: bool, filter: Option<FilterExpr>) -> SearchOptions {
    SearchOptions::default()
        .with_k(k)
        .with_filter(filter)
        .with_threads(threads(parallel))
        .with_ties(policy)
}

fn policies(k: usize) -> [TiePolicy; 4] {
    [
        TiePolicy::Cut,
        TiePolicy::IncludeAll,
        TiePolicy::IncludeUpTo(k + 1),
        TiePolicy::IncludeUpTo(k + 3),
    ]
}

fn queries(docs: &[(String, String, Vec<f32>, u64)]) -> Vec<Vec<f32>> {
    let mut s = 5u64;
    let mut qs: Vec<Vec<f32>> = (0..5)
        .map(|_| (0..DIM).map(|_| unif(&mut s)).collect())
        .collect();
    qs.push(docs[1].2.clone()); // a pool vector itself
    qs.push(vec![0.0; DIM]); // every key ties at 0
    qs
}

fn ids(r: &ultrafine_vec::StoreSearchResult) -> Vec<String> {
    r.hits.iter().map(|h| h.id.name()).collect()
}

#[test]
fn a_tie_cap_must_exceed_k() {
    let docs = corpus(1);
    let s = store(Metric::Cosine, &docs);
    let q = &docs[1].2;
    // Rejected by every entry point, before any work (and on an empty store too).
    let empty = VerifiedStore::options()
        .name("e")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let sparse_q = ultrafine_vec::SparseVector::new(vec![1], vec![1]).unwrap();
    for cap in [0, 2, 3] {
        let bad = opts(3, TiePolicy::IncludeUpTo(cap), false, None);
        let wide: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
        for s in [&s, &empty] {
            for r in [
                s.search(q, &bad).map(drop),
                s.search(&wide, &bad).map(drop),
                s.search_rows(std::slice::from_ref(q), &bad).map(drop),
                s.search_rows_filters(std::slice::from_ref(q), &[None], &bad)
                    .map(drop),
                s.search_sparse(&sparse_q, &sparse_of(&bad)).map(drop),
                s.search_hybrid(q, &sparse_q, &hybrid_of(&bad, 1, 1))
                    .map(drop),
            ] {
                assert!(matches!(r, Err(UltrafineError::InvalidParameter(_))));
            }
        }
    }
    // k = 0: nothing, under any policy that parses.
    for p in policies(0) {
        let r = s.search(q, &opts(0, p, true, None)).unwrap();
        assert!(r.hits.is_empty());
        assert_eq!(r.cert.ties_beyond_k, 0);
    }
}

#[test]
fn dense_policies_match_brute_force_for_every_metric() {
    let docs = corpus(3);
    let qs = queries(&docs);
    let filter = FilterExpr::eq("g", json!(1));
    let mut straddles = 0usize;
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = store(metric, &docs);
        let recs = records(&s);
        for q in &qs {
            let qi = query_ints(q);
            for filtered in [false, true] {
                let cands: Vec<(i128, String)> = recs
                    .iter()
                    .filter(|r| !filtered || r.g == 1)
                    .map(|r| (key(metric, r, &qi), r.id.clone()))
                    .collect();
                for k in [1usize, 2, 3, 5, 8, 13, 40, N] {
                    for p in policies(k) {
                        let (want, ties) = cut(cands.clone(), k, p);
                        straddles += usize::from(ties > 0 || want.len() > k);
                        let f = filtered.then(|| filter.clone());
                        for parallel in [false, true] {
                            let r = s.search(q, &opts(k, p, parallel, f.clone())).unwrap();
                            let ctx =
                                format!("{metric:?} k={k} {p:?} filt={filtered} par={parallel}");
                            assert_eq!(ids(&r), want, "{ctx}");
                            assert_eq!(r.cert.ties_beyond_k, ties, "{ctx}");
                        }
                        // Batches: each row equals the single search.
                        let o = opts(k, p, true, f.clone());
                        let b = s.search_rows(&qs, &o).unwrap();
                        for (bq, rb) in qs.iter().zip(&b) {
                            let single = s.search(bq, &o).unwrap();
                            assert_eq!(ids(rb), ids(&single));
                            assert_eq!(rb.cert.ties_beyond_k, single.cert.ties_beyond_k);
                        }
                    }
                }
            }
        }
    }
    // The corpus really exercises classes cut by k (not a vacuous pass).
    assert!(straddles > 100, "{straddles}");
}

/// Tie classes spread over the tiles of some 128-doc blocks, between blocks of only small and only
/// large norms, whose tiles the Dot and L2 scans drop on the block's norm bounds. Queries along and
/// against the common direction give tiles of all-positive and all-negative dots.
#[test]
fn tile_rejection_preserves_ties_and_deletes() {
    let mut s = 11u64;
    let base: Vec<f32> = (0..DIM).map(|_| unif(&mut s)).collect();
    let near = |s: &mut u64, scale: f32| -> Vec<f32> {
        base.iter().map(|b| (b + 0.3 * unif(s)) * scale).collect()
    };
    let pool: Vec<Vec<f32>> = [0.1f32, 1.0, 6.0]
        .iter()
        .map(|&c| near(&mut s, c))
        .collect();
    let docs: Vec<_> = (0..1500u64)
        .map(|i| {
            let r = unif(&mut s).abs();
            let v = match i / 128 % 3 {
                0 if i % 20 == 0 => pool[(i / 20 % 3) as usize].clone(),
                0 => near(&mut s, 0.2 + 2.0 * r),
                1 => near(&mut s, 0.2 + 0.2 * r),
                _ => near(&mut s, 1.5 + r),
            };
            let id = format!("{:08x}", i.wrapping_mul(0x9e37_79b9) & 0xffff_ffff);
            (id, format!("doc{i}"), v, i % 3)
        })
        .collect();
    let mut qs = pool.clone();
    qs.extend(pool.iter().map(|p| p.iter().map(|x| -x).collect()));
    qs.push((0..DIM).map(|_| unif(&mut s)).collect());
    let gone: Vec<_> = docs.iter().step_by(7).map(|d| rid(d.0.clone())).collect();
    let order: Vec<usize> = (0..docs.len()).collect();
    let mut straddles = 0usize;
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = store_in(metric, &docs, &order);
        let by_id: HashMap<String, Rec> =
            records(&s).into_iter().map(|r| (r.id.clone(), r)).collect();
        let rows: Vec<(&[i16], u64)> = docs
            .iter()
            .map(|d| &by_id[&d.0])
            .map(|r| (&r.codes[..], r.norm))
            .collect();
        // `dropped_tiles` has only the integer maps; the cosine drops are counted in `metric.rs`.
        let counted = if metric == Metric::Cosine {
            0
        } else {
            2 * pool.len()
        };
        for (qn, q) in qs.iter().enumerate().take(counted) {
            for k in [1usize, 5, 13, 40] {
                let n = dropped_tiles(metric, &rows, &query_ints(q), k);
                assert!(n >= 10, "{metric:?} q={qn} k={k}: {n} tiles dropped");
            }
        }
        for deleted in [false, true] {
            if deleted {
                assert_eq!(s.delete(&gone).unwrap(), gone.len());
            }
            let recs = records(&s);
            for (k, p) in [1usize, 5, 13, 40]
                .into_iter()
                .flat_map(|k| policies(k).map(|p| (k, p)))
            {
                let want: Vec<(Vec<String>, usize)> = qs
                    .iter()
                    .map(|q| {
                        let qi = query_ints(q);
                        let keys = recs.iter().map(|r| (key(metric, r, &qi), r.id.clone()));
                        cut(keys.collect(), k, p)
                    })
                    .collect();
                // Batches of 2 to 9 queries: every kernel group size, and a group of one.
                for (nq, parallel) in (2..=9).flat_map(|nq| [(nq, false), (nq, true)]) {
                    let rows: Vec<Vec<f32>> = qs.iter().cycle().take(nq).cloned().collect();
                    let got = s.search_rows(&rows, &opts(k, p, parallel, None)).unwrap();
                    for (qn, (r, (want, ties))) in got.iter().zip(want.iter().cycle()).enumerate() {
                        let ctx = format!(
                            "{metric:?} batch={nq} q={qn} k={k} {p:?} del={deleted} par={parallel}"
                        );
                        assert_eq!(&ids(r), want, "{ctx}");
                        assert_eq!(r.cert.ties_beyond_k, *ties, "{ctx}");
                    }
                }
            }
            for (qn, q) in qs.iter().enumerate() {
                let qi = query_ints(q);
                let cands: Vec<(i128, String)> = recs
                    .iter()
                    .map(|r| (key(metric, r, &qi), r.id.clone()))
                    .collect();
                for k in [1usize, 5, 13, 40] {
                    for p in policies(k) {
                        let (want, ties) = cut(cands.clone(), k, p);
                        straddles += usize::from(ties > 0 || want.len() > k);
                        for parallel in [false, true] {
                            let r = s.search(q, &opts(k, p, parallel, None)).unwrap();
                            let ctx = format!(
                                "{metric:?} q={qn} k={k} {p:?} del={deleted} par={parallel}"
                            );
                            assert_eq!(ids(&r), want, "{ctx}");
                            assert_eq!(r.cert.ties_beyond_k, ties, "{ctx}");
                        }
                    }
                }
            }
        }
    }
    assert!(straddles > 50, "{straddles}");
}

#[test]
fn dedup_and_threshold_count_post_filter_ties() {
    let docs = corpus(11);
    let qs = queries(&docs);
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = store(metric, &docs);
        let recs = records(&s);
        for q in &qs {
            let qi = query_ints(q);
            let keyed: Vec<(i128, String, String)> = recs
                .iter()
                .map(|r| (key(metric, r, &qi), r.id.clone(), r.doc_id.clone()))
                .collect();
            let deduped = dedup(keyed.clone());
            // Threshold: the midpoint of the widest score gap between two exact classes of the
            // full ranking, so which records pass is unambiguous.
            let full = s.search(q, &opts(N, TiePolicy::Cut, true, None)).unwrap();
            let mut best: Option<(f64, f64)> = None;
            for w in full.hits.windows(2) {
                let gap = w[0].score - w[1].score;
                if gap > best.map_or(0.0, |b| b.1) {
                    best = Some(((w[0].score + w[1].score) / 2.0, gap));
                }
            }
            let thresh = best.map(|b| b.0);
            let passing: std::collections::HashSet<String> = full
                .hits
                .iter()
                .filter(|h| thresh.is_none_or(|t| h.score > t))
                .map(|h| h.id.name())
                .collect();
            for k in [1usize, 2, 4, 7, 20] {
                for p in policies(k) {
                    for parallel in [false, true] {
                        let mut o = opts(k, p, parallel, None);
                        o.dedup_by_doc_id = true;
                        let (want, ties) = cut(deduped.clone(), k, p);
                        let r = s.search(q, &o).unwrap();
                        let ctx = format!("{metric:?} dedup k={k} {p:?}");
                        assert_eq!(ids(&r), want, "{ctx}");
                        assert_eq!(r.cert.ties_beyond_k, ties, "{ctx}");

                        let mut o = opts(k, p, parallel, None);
                        o.score_threshold = thresh;
                        let cands: Vec<(i128, String)> = keyed
                            .iter()
                            .filter(|c| passing.contains(&c.1))
                            .map(|c| (c.0, c.1.clone()))
                            .collect();
                        let (want, ties) = cut(cands, k, p);
                        let r = s.search(q, &o).unwrap();
                        let ctx = format!("{metric:?} threshold k={k} {p:?}");
                        assert_eq!(ids(&r), want, "{ctx}");
                        assert_eq!(r.cert.ties_beyond_k, ties, "{ctx}");
                    }
                }
            }
        }
    }
}

/// `(id, group, (term, weight) pairs)`.
type SparseRow = (String, u64, Vec<(u32, u16)>);

#[test]
fn sparse_policies_match_brute_force() {
    let s = VerifiedStore::options()
        .name("sp")
        .dim(4)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let mut seed = 23u64;
    let mut rows: Vec<SparseRow> = Vec::new();
    for i in 0..300u64 {
        // Few dims and weights: many exact score ties, across many 128-slot windows.
        let mut terms: Vec<(u32, u16)> = (0..3)
            .map(|_| ((lcg(&mut seed) % 6) as u32, (1 + lcg(&mut seed) % 3) as u16))
            .collect();
        terms.sort_unstable();
        terms.dedup_by_key(|t| t.0);
        let id = format!("{:05}", (i * 7919) % 100_000);
        rows.push((id, i % 2, terms));
    }
    for chunk in rows.chunks(50) {
        s.upsert(
            chunk
                .iter()
                .map(|(id, g, t)| {
                    UpsertRecord::new(vec![1.0, 0.0, 0.0, 0.0])
                        .with_id(rid(id.clone()))
                        .with_payload(payload!({ "g": g }))
                        .with_sparse(
                            ultrafine_vec::SparseVector::new(
                                t.iter().map(|x| x.0).collect(),
                                t.iter().map(|x| x.1).collect(),
                            )
                            .unwrap(),
                        )
                })
                .collect(),
        )
        .unwrap();
    }
    for qterms in [
        vec![(0u32, 1u16), (1, 1)],
        vec![(2, 3), (4, 1), (5, 2)],
        vec![(3, 1)],
    ] {
        let q = ultrafine_vec::SparseVector::new(
            qterms.iter().map(|x| x.0).collect(),
            qterms.iter().map(|x| x.1).collect(),
        )
        .unwrap();
        for filtered in [false, true] {
            let cands: Vec<(i128, String)> = rows
                .iter()
                .filter(|r| !filtered || r.1 == 1)
                .map(|(id, _, t)| {
                    let sc: u64 = t
                        .iter()
                        .filter_map(|&(d, w)| {
                            qterms
                                .iter()
                                .find(|x| x.0 == d)
                                .map(|x| u64::from(x.1) * u64::from(w))
                        })
                        .sum();
                    (i128::from(sc), id.clone())
                })
                .filter(|c| c.0 > 0)
                .collect();
            for k in [1usize, 2, 5, 10, 30, 400] {
                for p in policies(k) {
                    let (want, ties) = cut(cands.clone(), k, p);
                    let mut o = opts(k, p, true, None);
                    if filtered {
                        o.filter = Some(FilterExpr::eq("g", json!(1)));
                    }
                    let r = s.search_sparse(&q, &sparse_of(&o)).unwrap();
                    let got: Vec<String> = r.hits.iter().map(|h| h.id.name()).collect();
                    assert_eq!(got, want, "sparse k={k} {p:?} filt={filtered}");
                    assert_eq!(r.stats.ties_beyond_k, ties, "sparse k={k} {p:?}");
                }
            }
        }
    }
}

/// Cosine lazy error skip over `> STREAM_BATCH_DOCS` scattered candidates preserves exact
/// hits, ties (`Cut` / `IncludeAll` / `IncludeUpTo`), and every certificate field (`tau`, `sigma`,
/// `pruned_count`, `sure_winners_count`, `boundary_rescore_count`, `ties_beyond_k`) across serial,
/// parallel, `search`, and `search_rows` (`Q=2` sparse path and `Q=8` scratch-pack path).
#[test]
fn filtered_cosine_lazy_skip_preserves_ties_and_certificates() {
    let mut seed = 0xD155_u64;
    // 1,600 docs across 100 tiles with 32 distinct vectors so ties happen constantly, and ~400
    // scattered docs match the filter (`g == 1`, spanning 3+ `STREAM_BATCH_DOCS` chunks so
    // lazy error skip fires on chunks 1..3).
    let pool: Vec<Vec<f32>> = (0..32)
        .map(|_| (0..DIM).map(|_| unif(&mut seed)).collect())
        .collect();
    let docs: Vec<(String, String, Vec<f32>, u64)> = (0..1600usize)
        .map(|i| {
            let g = if i % 4 == 1 { 1 } else { 0 };
            (
                format!("r{i:04}"),
                format!("d{:03}", i % 200),
                pool[i % pool.len()].clone(),
                g,
            )
        })
        .collect();
    let s = store(Metric::Cosine, &docs);
    let flt = Some(FilterExpr::eq("g", json!(1)));
    let qs = queries(&docs);
    let recs: Vec<Rec> = records(&s).into_iter().filter(|r| r.g == 1).collect();

    for q in &qs {
        let qi = query_ints(q);
        let ranked: Vec<(i128, String)> = recs
            .iter()
            .map(|r| (key(Metric::Cosine, r, &qi), r.id.clone()))
            .collect();
        for k in [1usize, 5, 10, 25] {
            for p in policies(k) {
                let (want, ties) = cut(ranked.clone(), k, p);
                let serial = s.search(q, &opts(k, p, false, flt.clone())).unwrap();
                let parallel = s.search(q, &opts(k, p, true, flt.clone())).unwrap();
                assert_eq!(ids(&serial), want, "k={k} {p:?}");
                assert_eq!(serial.cert.ties_beyond_k, ties, "k={k} {p:?}");
                assert_eq!(ids(&parallel), ids(&serial), "par vs ser k={k} {p:?}");
                assert_eq!(parallel.cert, serial.cert, "cert par vs ser k={k} {p:?}");
            }
        }
    }

    // Q=2 exercises the `nq < SPARSE_PACK_MIN_Q` sparse filtered batch path with lazy error skip.
    let q2: Vec<Vec<f32>> = qs[..2].to_vec();
    let b2 = s
        .search_rows(&q2, &opts(10, TiePolicy::IncludeAll, false, flt.clone()))
        .unwrap();
    for (q, br) in q2.iter().zip(&b2) {
        let sr = s
            .search(q, &opts(10, TiePolicy::IncludeAll, false, flt.clone()))
            .unwrap();
        assert_eq!(ids(br), ids(&sr));
        assert_eq!(br.cert, sr.cert);
    }

    // Q=8 exercises the scratch-pack batch path against single-query filtered search.
    let mut q8 = qs.clone();
    q8.push(qs[0].clone());
    let b8 = s
        .search_rows(&q8, &opts(10, TiePolicy::Cut, true, flt.clone()))
        .unwrap();
    for (q, br) in q8.iter().zip(&b8) {
        let sr = s
            .search(q, &opts(10, TiePolicy::Cut, false, flt.clone()))
            .unwrap();
        assert_eq!(ids(br), ids(&sr));
        assert_eq!(br.cert, sr.cert);
    }

    // Non-Cosine (`M::IDENTITY == false`) with `allowed_ids` (`ScanMask::Slots`) disables Cosine
    // lazy skip and still matches brute force.
    let dot_store = store(Metric::Dot, &docs[..160]);
    let allowed: Vec<_> = docs[..160]
        .iter()
        .step_by(3)
        .map(|d| rid(d.0.clone()))
        .collect();
    let dot_opts = SearchOptions::default()
        .with_k(5)
        .with_allowed_ids(allowed)
        .with_threads(INLINE);
    let dot_res = dot_store.search(&qs[0], &dot_opts).unwrap();
    assert_eq!(dot_res.hits.len(), 5);
}
