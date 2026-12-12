//! Step 17.2: integer Dot / L2 in the unified engine scan. Every hit list must equal a brute-force
//! oracle over the stored integers (`i16` codes + Q20.20 norms), ranked by the exact `i128` key
//! (Dot `N_d D`, L2 `2 N_q N_d D - N_d^2 U_d`), ties by slot; batches equal single queries.

use serde_json::json;
use ultrafine_vec::{FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedStore, S_REF};

const DIM: usize = 48;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

/// Norms spanning ~1e-5 .. ~8e5 (Q20.20 range is [0, 2^20)), plus exact duplicates and zeros.
fn corpus(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    let scales = [1e-5f32, 1e-2, 0.5, 1.0, 3.0, 40.0, 7e3, 1.2e5];
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(n);
    for i in 0..n {
        let v = match i % 23 {
            0 => vec![0.0; DIM],
            1 if i > 1 => out[i - 1].clone(), // exact duplicate: ties broken by slot
            _ => {
                let sc = scales[(lcg(&mut s).abs() * 8.0) as usize % 8];
                (0..DIM).map(|_| lcg(&mut s) * sc).collect()
            }
        };
        out.push(v);
    }
    out
}

fn store_of(metric: Metric, docs: &[Vec<f32>]) -> VerifiedStore {
    let s = VerifiedStore::new("m", None, metric, None, false, false).unwrap();
    s.upsert(
        docs.iter()
            .enumerate()
            .map(|(i, v)| UpsertRecord {
                id: Some(format!("r{i:04}")),
                doc_id: None,
                vector: v.clone(),
                payload: json!({"g": i % 5}),
                sparse: None,
            })
            .collect(),
    )
    .unwrap();
    s
}

/// `(codes, norm_q20)` of every stored record, in slot order.
fn ints(s: &VerifiedStore) -> Vec<(Vec<i16>, u64)> {
    let page = s.list_page(None, 1 << 20, None, true).unwrap();
    page.vectors
        .unwrap()
        .into_iter()
        .map(|v| (v.codes, v.norm_q20))
        .collect()
}

fn dot(a: &[i16], b: &[i16]) -> i128 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

/// Brute-force top-k `(slot, score)` under the exact integer key.
fn oracle(
    metric: Metric,
    docs: &[(Vec<i16>, u64)],
    q: &(Vec<i16>, u64),
    allowed: impl Fn(usize) -> bool,
    k: usize,
) -> Vec<(usize, f64)> {
    let nq = i128::from(q.1);
    let u_q = dot(&q.0, &q.0);
    let denom = (S_REF as f64).powi(2) * 2f64.powi(40);
    let mut keyed: Vec<(i128, usize, f64)> = docs
        .iter()
        .enumerate()
        .filter(|&(i, _)| allowed(i))
        .map(|(i, (c, n))| {
            let nd = i128::from(*n);
            let d = dot(&q.0, c);
            let u_d = dot(c, c);
            if metric == Metric::Dot {
                (nd * d, i, (nq * nd * d) as f64 / denom)
            } else {
                let num = nq * nq * u_q + nd * nd * u_d - 2 * nq * nd * d;
                assert!(num >= 0);
                let dist = (num as f64 / denom).sqrt();
                (2 * nq * nd * d - nd * nd * u_d, i, 1.0 / (1.0 + dist))
            }
        })
        .collect();
    keyed.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    keyed.truncate(k);
    keyed.into_iter().map(|(_, i, sc)| (i, sc)).collect()
}

fn query_ints(metric: Metric, q: &[f32]) -> (Vec<i16>, u64) {
    let s = store_of(metric, &[q.to_vec()]);
    ints(&s).pop().unwrap()
}

#[test]
fn integer_dot_and_l2_match_brute_force() {
    let docs = corpus(700, 7);
    let mut seed = 99u64;
    for metric in [Metric::Dot, Metric::L2] {
        let store = store_of(metric, &docs);
        let stored = ints(&store);
        for qi in 0..24 {
            let sc = [1e-4f32, 1.0, 50.0, 1.2e5][qi % 4];
            let q: Vec<f32> = if qi == 5 {
                vec![0.0; DIM]
            } else {
                (0..DIM).map(|_| lcg(&mut seed) * sc).collect()
            };
            let qint = query_ints(metric, &q);
            for (filter, allowed) in [
                (None, Box::new(|_| true) as Box<dyn Fn(usize) -> bool>),
                (
                    Some(FilterExpr::Eq {
                        key: "g".into(),
                        value: json!(2),
                    }),
                    Box::new(|i| i % 5 == 2),
                ),
            ] {
                for k in [1usize, 10, 64] {
                    let want = oracle(metric, &stored, &qint, &allowed, k);
                    let opts = SearchOptions {
                        k,
                        filter: filter.clone(),
                        ordered: true,
                        ..SearchOptions::default()
                    };
                    let got = store.search(&q, &opts).unwrap();
                    let got_ids: Vec<String> = got.hits.iter().map(|h| h.id.clone()).collect();
                    let want_ids: Vec<String> =
                        want.iter().map(|&(i, _)| format!("r{i:04}")).collect();
                    assert_eq!(got_ids, want_ids, "{metric:?} q{qi} k{k} {filter:?}");
                    for (h, &(_, sc)) in got.hits.iter().zip(&want) {
                        assert_eq!(h.score.to_bits(), sc.to_bits(), "{metric:?} q{qi}");
                    }
                    // Unordered: the same set (zero-read winners only change score precision).
                    let un = store
                        .search(
                            &q,
                            &SearchOptions {
                                ordered: false,
                                ..opts.clone()
                            },
                        )
                        .unwrap();
                    let mut a: Vec<String> = un.hits.iter().map(|h| h.id.clone()).collect();
                    let mut b = want_ids.clone();
                    a.sort();
                    b.sort();
                    assert_eq!(a, b, "{metric:?} unordered q{qi} k{k}");
                }
            }
        }
    }
}

#[test]
fn integer_metric_batches_equal_single_queries() {
    let docs = corpus(9000, 3);
    let mut seed = 5u64;
    let queries: Vec<Vec<f32>> = (0..11)
        .map(|i| {
            let sc = [1e-3f32, 1.0, 600.0][i % 3];
            (0..DIM).map(|_| lcg(&mut seed) * sc).collect()
        })
        .collect();
    for metric in [Metric::Dot, Metric::L2] {
        let store = store_of(metric, &docs);
        for filter in [
            None,
            Some(FilterExpr::Eq {
                key: "g".into(),
                value: json!(1),
            }),
        ] {
            for parallel in [false, true] {
                let opts = SearchOptions {
                    k: 15,
                    filter: filter.clone(),
                    parallel,
                    ..SearchOptions::default()
                };
                let batch = store.search_batch(&queries, &opts).unwrap();
                for (q, b) in queries.iter().zip(&batch) {
                    let s = store.search(q, &opts).unwrap();
                    let ids = |r: &ultrafine_vec::StoreSearchResult| -> Vec<(String, u64)> {
                        r.hits
                            .iter()
                            .map(|h| (h.id.clone(), h.score.to_bits()))
                            .collect()
                    };
                    assert_eq!(ids(b), ids(&s), "{metric:?} {filter:?} {parallel}");
                    assert_eq!(b.cert.tau, s.cert.tau);
                    assert_eq!(b.cert.sigma, s.cert.sigma);
                    assert_eq!(b.cert.sure_winners_count, s.cert.sure_winners_count);
                    assert_eq!(b.cert.boundary_rescore_count, s.cert.boundary_rescore_count);
                }
            }
        }
    }
}

/// The 17.2 shift must keep `|c >> s| + radius` inside `i64` at the extremes of the range:
/// norms just below 2^20 on both sides, L2 (the largest key), and still prune.
#[test]
fn integer_map_handles_extreme_norms() {
    let big = (1u64 << 20) as f32 * 0.999 / (DIM as f32).sqrt();
    let mut seed = 1u64;
    let docs: Vec<Vec<f32>> = (0..2000)
        .map(|_| (0..DIM).map(|_| big * lcg(&mut seed).signum()).collect())
        .collect();
    for metric in [Metric::Dot, Metric::L2] {
        let store = store_of(metric, &docs);
        let stored = ints(&store);
        let q: Vec<f32> = (0..DIM).map(|_| big * lcg(&mut seed)).collect();
        let want = oracle(metric, &stored, &query_ints(metric, &q), |_| true, 10);
        let got = store
            .search(
                &q,
                &SearchOptions {
                    k: 10,
                    ..SearchOptions::default()
                },
            )
            .unwrap();
        let ids: Vec<String> = got.hits.iter().map(|h| h.id.clone()).collect();
        let want_ids: Vec<String> = want.iter().map(|&(i, _)| format!("r{i:04}")).collect();
        assert_eq!(ids, want_ids, "{metric:?}");
        assert!(
            got.cert.pruned_count > 0,
            "{metric:?}: shift too coarse to prune"
        );
    }
}

/// 17.3: `score_threshold` is decided on the exact integers. Dyadic `t = j / 2^10` gives an
/// independent integer oracle: Dot `P 2^10 >= j Q`; L2 `1/(1+dist) >= t` <=> `num j^2 <= Q (2^10 - j)^2`.
#[test]
fn exact_score_threshold_matches_integer_oracle() {
    let docs = corpus(700, 17);
    let q_big = ((S_REF as i128) * (S_REF as i128)) << 40;
    let mut seed = 41u64;
    for metric in [Metric::Dot, Metric::L2] {
        let store = store_of(metric, &docs);
        let stored = ints(&store);
        for qi in 0..6 {
            let q: Vec<f32> = (0..DIM)
                .map(|_| lcg(&mut seed) * [0.5f32, 3.0][qi % 2])
                .collect();
            let qint = query_ints(metric, &q);
            let all = oracle(metric, &stored, &qint, |_| true, stored.len());
            let nq = i128::from(qint.1);
            let u_q = dot(&qint.0, &qint.0);
            // Exact integer per doc: Dot P, L2 num.
            let exact = |i: usize| -> i128 {
                let (c, n) = &stored[i];
                let nd = i128::from(*n);
                let cross = nq * nd * dot(&qint.0, c);
                if metric == Metric::Dot {
                    cross
                } else {
                    nq * nq * u_q + nd * nd * dot(c, c) - 2 * cross
                }
            };
            // Thresholds straddling actual scores: every 1/1024 step near the top hits' scores.
            let mut ts: Vec<i128> = all[..20]
                .iter()
                .map(|&(_, sc)| (sc * 1024.0).floor() as i128)
                .collect();
            ts.extend([-3, 0, 1, 512, 1023, 1024, 4096]);
            for j in ts {
                let t = j as f64 / 1024.0;
                let pass = |i: usize| {
                    let x = exact(i);
                    if metric == Metric::Dot {
                        // Q is a multiple of 2^40, so `x 2^10 >= j Q` <=> `x >= j (Q / 2^10)`.
                        x >= j * (q_big >> 10)
                    } else if j <= 0 {
                        true
                    } else if j > 1024 {
                        false
                    } else {
                        // `x j^2 <= R` <=> `x <= floor(R / j^2)` (R < 2^90).
                        let r = (q_big as u128) * ((1024 - j) * (1024 - j)) as u128;
                        (x as u128) <= r / (j * j) as u128
                    }
                };
                let want: Vec<String> = all
                    .iter()
                    .filter(|&&(i, _)| pass(i))
                    .take(25)
                    .map(|&(i, _)| format!("r{i:04}"))
                    .collect();
                let got = store
                    .search(
                        &q,
                        &SearchOptions {
                            k: 25,
                            score_threshold: Some(t),
                            ..SearchOptions::default()
                        },
                    )
                    .unwrap();
                let got: Vec<String> = got.hits.into_iter().map(|h| h.id).collect();
                assert_eq!(got, want, "{metric:?} q{qi} t={t}");
            }
        }
    }
}

/// 17.3 for cosine: `score_threshold` is decided on the exact `INT16`-ref dot `D` (value
/// `D / S_REF^2`), not on the rounded `f32` presentation. Dyadic `t = j / 2^20` gives an integer
/// oracle `D 2^20 >= j S^2` (canonical score clamps to `[0, 1]`, raw to `[-1, 1]`).
#[test]
fn exact_cosine_threshold_matches_integer_oracle() {
    let docs = corpus(700, 23);
    let s2 = i128::from(S_REF) * i128::from(S_REF);
    let store = store_of(Metric::Cosine, &docs);
    let stored = ints(&store);
    let mut seed = 5u64;
    for qi in 0..6 {
        let q: Vec<f32> = (0..DIM).map(|_| lcg(&mut seed)).collect();
        let qint = query_ints(Metric::Cosine, &q);
        let d_of = |id: &str| -> i128 {
            let i: usize = id[1..].parse().unwrap();
            dot(&qint.0, &stored[i].0)
        };
        let full = store
            .search(
                &q,
                &SearchOptions {
                    k: stored.len(),
                    ..SearchOptions::default()
                },
            )
            .unwrap();
        for on_raw in [false, true] {
            let lo: i128 = if on_raw { -(1 << 20) } else { 0 };
            // Thresholds at the 2^-20 grid just below / at / above real top scores, plus edges.
            let mut ts: Vec<i128> = Vec::new();
            for h in &full.hits[..15] {
                let c = (d_of(&h.id) << 20) / s2;
                ts.extend([c - 1, c, c + 1]);
            }
            ts.extend([-(2 << 20), lo, 0, 1, 1 << 19, 1 << 20, (1 << 20) + 1]);
            for j in ts {
                let t = j as f64 / f64::from(1u32 << 20);
                let pass = |id: &str| {
                    if j <= lo {
                        true
                    } else if j > 1 << 20 {
                        false
                    } else {
                        (d_of(id) << 20) >= j * s2
                    }
                };
                let want: Vec<&str> = full
                    .hits
                    .iter()
                    .filter(|h| pass(&h.id))
                    .take(25)
                    .map(|h| h.id.as_str())
                    .collect();
                let got = store
                    .search(
                        &q,
                        &SearchOptions {
                            k: 25,
                            score_threshold: Some(t),
                            threshold_on_raw: on_raw,
                            ..SearchOptions::default()
                        },
                    )
                    .unwrap();
                let got: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
                assert_eq!(got, want, "q{qi} raw={on_raw} t={t}");
            }
        }
    }
}
