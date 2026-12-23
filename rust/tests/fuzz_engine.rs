//! Randomized differential tests: every search mode against brute force over the exported exact
//! rows, and indexed filters against `FilterExpr::matches`.
//!
//! `ULTRAFINE_FUZZ_CASES` sets the number of cases, `ULTRAFINE_FUZZ_SEED` the first seed.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use serde_json::{Value, json};
use ultrafine_vec::simd::{
    BatchQuery, EpilogueWidth, QUADS_PER_BLOCK, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
    dot_i16_i16_with_tier, dot_i16_le_bytes_with_tier, score_filtered_tracked_opts,
    score_filtered_tracked_with_tier, score_tiles_batch_tracked_with_tier,
    score_tiles_tracked_with_tier,
};
use ultrafine_vec::{
    ExactVector, FieldIndexType, FilterExpr, FilterValue, HybridSearchOptions, ManualClock, Metric,
    MmrSearchOptions, Payload, RecordId, S_REF, SearchOptions, SparseSearchOptions, SparseVector,
    StoreSearchResult, Threads, TiePolicy, UpsertRecord, VerifiedIndex, VerifiedStore,
};

struct Rng(u64);

impl Rng {
    /// SplitMix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())].clone()
    }
    fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn seeds(cases: u64) -> std::ops::Range<u64> {
    let first = env("ULTRAFINE_FUZZ_SEED", 1);
    first..first + env("ULTRAFINE_FUZZ_CASES", cases)
}

/// One record as the store exports it.
struct Row {
    id: RecordId,
    doc_id: Option<String>,
    vector: ExactVector,
    sparse: Option<SparseVector>,
}

/// The codes and norm of a query: those a store gives the same vector as a record.
fn quantized(q: &[f64]) -> (Vec<i16>, u64) {
    let s = VerifiedStore::in_memory(Some(q.len()), Metric::Cosine).unwrap();
    s.upsert(vec![UpsertRecord::<f64>::new(q.to_vec()).with_id(1)])
        .unwrap();
    let v = rows(&s).remove(0).vector;
    (v.codes, v.norm_q20)
}

fn dot(a: &[i16], b: &[i16]) -> i128 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i128::from(x) * i128::from(y))
        .sum()
}

/// The exact ranking key: larger is better.
fn key(metric: Metric, q: &(Vec<i16>, u64), v: &ExactVector) -> i128 {
    let (nq, nd) = (i128::from(q.1), i128::from(v.norm_q20));
    let d = dot(&q.0, &v.codes);
    match metric {
        Metric::Cosine => d,
        Metric::Dot => nq * nd * d,
        _ => 2 * nq * nd * d - nq * nq * dot(&q.0, &q.0) - nd * nd * dot(&v.codes, &v.codes),
    }
}

/// Vectors of few distinct directions (large tie classes) or generic ones, at extreme scales.
fn vector(r: &mut Rng, dim: usize) -> Vec<f64> {
    let kind = r.below(10);
    let scale = r.pick(&[1.0, 1.0, 1.0, 1e-3, 1e-7, 3e3, 1e-150, 1e-155]);
    (0..dim)
        .map(|i| match kind {
            0 => 0.0,
            1..=3 => scale * (r.below(3) as f64 - 1.0),
            4 => scale * f64::from(u8::from(i == 0)),
            5 => scale,
            6 => scale * if i == 0 { 1.0 } else { 1e-6 },
            _ => scale * ((r.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0),
        })
        .collect()
}

fn sparse(r: &mut Rng) -> Option<SparseVector> {
    if r.chance(40) {
        return None;
    }
    let ids: Vec<u32> = (0..12u32).filter(|_| r.chance(30)).collect();
    let top = r.pick(&[1usize, 3, 65535]);
    let ws = ids.iter().map(|_| (r.below(top + 1)) as u16).collect();
    Some(SparseVector::new(ids, ws).unwrap())
}

fn build(r: &mut Rng, metric: Metric, dim: usize, n: usize) -> VerifiedStore {
    let store = VerifiedStore::in_memory(Some(dim), metric).unwrap();
    store.set_clock(Arc::new(ManualClock::new(1000)));
    let mut views = Vec::new();
    let mut made = 0;
    while made < n {
        let step = r.pick(&[1usize, 15, 16, 17, 300, 9000]).min(n - made);
        let recs = (0..step)
            .map(|_| {
                let id = if r.chance(10) {
                    r.below(n)
                } else {
                    r.below(1 << 40)
                } as u64;
                let mut p = json!({});
                if r.chance(15) {
                    p["expires_at_ms"] = json!(r.pick(&[1u64, 1000, 1001, 5000]));
                }
                let mut rec = UpsertRecord::<f64>::new(vector(r, dim))
                    .with_id(id)
                    .with_payload(Payload::try_from(p).unwrap())
                    .with_sparse(sparse(r));
                if r.chance(60) {
                    rec = rec.with_doc_id(format!("d{}", r.below(1 + n / 3)));
                }
                rec
            })
            .collect();
        let ids = store.upsert(recs).unwrap();
        made += step;
        if r.chance(40) {
            views.push(store.view().unwrap());
        }
        if r.chance(40) {
            let pct = r.pick(&[5usize, 40, 90]);
            let gone: Vec<RecordId> = ids.into_iter().filter(|_| r.chance(pct)).collect();
            store.delete(&gone).unwrap();
        }
        if r.chance(10) {
            store.compact().unwrap();
        }
    }
    store
}

fn rows(store: &VerifiedStore) -> Vec<Row> {
    let mut out = Vec::new();
    let mut cursor = None;
    loop {
        let p = store.list_page(None, 4096, cursor, true).unwrap();
        for ((rec, vector), sparse) in p
            .records
            .into_iter()
            .zip(p.vectors.unwrap())
            .zip(p.sparse.unwrap())
        {
            out.push(Row {
                id: rec.id,
                doc_id: rec.doc_id,
                vector,
                sparse,
            });
        }
        cursor = p.next;
        if cursor.is_none() {
            return out;
        }
    }
}

fn threads(n: usize) -> Threads {
    NonZeroUsize::new(n)
}

/// `k` hits of `ranked` (best first) plus the ties `policy` admits, and the ties left out.
fn cut<T: Clone>(ranked: &[(i128, T)], k: usize, policy: TiePolicy) -> (Vec<T>, usize) {
    if k == 0 {
        return (Vec::new(), 0);
    }
    let base = k.min(ranked.len());
    let run = if base < ranked.len() {
        ranked[base..]
            .iter()
            .take_while(|x| x.0 == ranked[base - 1].0)
            .count()
    } else {
        0
    };
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => run,
        TiePolicy::IncludeUpTo(m) => run.min(m - k),
        _ => unreachable!(),
    };
    let hits = ranked[..base + take].iter().map(|x| x.1.clone()).collect();
    (hits, run - take)
}

fn ids_of(r: &StoreSearchResult) -> Vec<RecordId> {
    r.hits.iter().map(|h| h.id).collect()
}

fn strip(r: &StoreSearchResult) -> Vec<(RecordId, Option<String>, u64, u64)> {
    r.hits
        .iter()
        .map(|h| {
            (
                h.id,
                h.doc_id.clone(),
                h.score.to_bits(),
                h.raw_score.to_bits(),
            )
        })
        .collect()
}

#[test]
fn every_mode_matches_brute_force_over_exact_rows() {
    for seed in seeds(120) {
        let r = &mut Rng(seed);
        let metric = r.pick(&[Metric::Cosine, Metric::Dot, Metric::L2]);
        let dim = r.pick(&[1usize, 2, 3, 31, 32, 33, 63, 64, 65, 97, 128]);
        let mut n = r.pick(&[0usize, 1, 15, 16, 17, 31, 33, 130, 700, 700]);
        if seed % 10 == 0 {
            n = 9500;
        }
        let store = build(r, metric, dim, n);
        let all = rows(&store);
        let nq = r.pick(&[1usize, 2, 3, 4, 5, 7, 9]);
        let queries: Vec<Vec<f64>> = (0..nq).map(|_| vector(r, dim)).collect();
        let flat = queries.concat();

        for round in 0..6 {
            let ctx = format!("seed {seed} round {round} {metric:?} dim {dim} n {n}");
            let k = r.pick(&[0usize, 1, 2, 5, 16, 50, n, n + 1, usize::MAX]);
            let ties = match r.below(3) {
                0 => TiePolicy::Cut,
                1 => TiePolicy::IncludeAll,
                _ if k < usize::MAX - 9 => TiePolicy::IncludeUpTo(k + 1 + r.below(8)),
                _ => TiePolicy::Cut,
            };
            let mut opts = SearchOptions::default().with_k(k).with_ties(ties);
            if r.chance(40) {
                let pct = r.pick(&[0usize, 1, 10, 50, 100]);
                let mut ids: Vec<RecordId> =
                    all.iter().map(|x| x.id).filter(|_| r.chance(pct)).collect();
                ids.reverse();
                ids.extend(ids.first().copied());
                ids.push(u64::MAX.into());
                opts.allowed_ids = Some(ids);
            }
            opts.dedup_by_doc_id = r.chance(40);
            opts.threshold_on_raw = r.chance(50);
            let allowed: Option<HashSet<RecordId>> = opts
                .allowed_ids
                .as_ref()
                .map(|v| v.iter().copied().collect());
            let cand: Vec<&Row> = all
                .iter()
                .filter(|x| allowed.as_ref().is_none_or(|a| a.contains(&x.id)))
                .collect();

            // The scores of every candidate, for thresholds at and next to an emitted score.
            let full = opts
                .clone()
                .with_k(usize::MAX)
                .with_ties(TiePolicy::Cut)
                .with_dedup_by_doc_id(false);
            let scored = store.search(&queries[0], &full).unwrap();
            if r.chance(50) && !scored.hits.is_empty() {
                let h = &scored.hits[r.below(scored.hits.len())];
                let s = if opts.threshold_on_raw {
                    h.raw_score
                } else {
                    h.score
                };
                opts.score_threshold = Some(match r.below(4) {
                    0 => s.next_up(),
                    1 => s.next_down(),
                    2 => r.pick(&[-1.0, -0.0, 0.0, 1.0, f64::MAX, f64::MIN, 5e-324]),
                    _ => s,
                });
            }

            let mut want = Vec::new();
            for q in &queries {
                let pq = quantized(q);
                let mut ranked: Vec<(i128, &Row)> = cand
                    .iter()
                    .map(|x| (key(metric, &pq, &x.vector), *x))
                    .collect();
                ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.id.cmp(&b.1.id)));
                let every = store.search(q, &full).unwrap();
                assert_eq!(
                    ids_of(&every),
                    ranked.iter().map(|x| x.1.id).collect::<Vec<_>>(),
                    "{ctx} full ranking"
                );
                let score: BTreeMap<RecordId, (f64, f64)> = every
                    .hits
                    .iter()
                    .map(|h| (h.id, (h.score, h.raw_score)))
                    .collect();
                let mut seen = HashSet::new();
                let kept: Vec<(i128, RecordId)> = ranked
                    .iter()
                    .filter(|x| {
                        !opts.dedup_by_doc_id
                            || x.1.doc_id.as_ref().is_none_or(|d| seen.insert(d.clone()))
                    })
                    .filter(|x| {
                        let (s, raw) = score[&x.1.id];
                        opts.score_threshold
                            .is_none_or(|t| match (opts.threshold_on_raw, metric) {
                                (false, _) => s >= t,
                                (true, Metric::L2) => raw <= t,
                                (true, _) => raw >= t,
                            })
                    })
                    .map(|x| (x.0, x.1.id))
                    .collect();
                let (ids, beyond) = cut(&kept, k, ties);
                let one = store.search(q, &opts).unwrap();
                assert_eq!(ids_of(&one), ids, "{ctx} search {opts:?}");
                assert_eq!(one.cert.ties_beyond_k, beyond, "{ctx} ties {opts:?}");
                for h in &one.hits {
                    assert_eq!((h.score, h.raw_score), score[&h.id], "{ctx} scores");
                }
                for t in [1, 3] {
                    let o = opts.clone().with_threads(threads(t)).with_payload(t != 1);
                    let got = store.search(q, &o).unwrap();
                    assert_eq!(strip(&got), strip(&one), "{ctx} threads {t}");
                    assert_eq!(got.cert.ties_beyond_k, beyond, "{ctx} threads {t}");
                }
                if metric == Metric::Cosine {
                    let mut m = MmrSearchOptions::default()
                        .with_k(k)
                        .with_fetch_k(r.pick(&[0, k, k.saturating_mul(3)]))
                        .with_lambda_mult(1.0)
                        .with_score_threshold(opts.score_threshold)
                        .with_threshold_on_raw(opts.threshold_on_raw)
                        .with_dedup_by_doc_id(opts.dedup_by_doc_id);
                    m.allowed_ids.clone_from(&opts.allowed_ids);
                    // MMR copies `fetch_k` rows; the big stores are covered by small `k`.
                    if n < 2000 || k <= 50 {
                        let got = store.search_mmr(q, &m).unwrap();
                        assert_eq!(
                            ids_of(&got),
                            cut(&kept, k, TiePolicy::Cut).0,
                            "{ctx} mmr 1.0"
                        );
                        let half = m.with_lambda_mult(0.3).with_threads(threads(1));
                        assert_eq!(
                            strip(&store.search_mmr(q, &half).unwrap()),
                            strip(
                                &store
                                    .search_mmr(q, &half.clone().with_threads(None))
                                    .unwrap()
                            ),
                            "{ctx} mmr threads"
                        );
                    }
                }
                want.push(one);
            }

            for t in [None, threads(1), threads(3)] {
                let o = opts.clone().with_threads(t);
                let got = store.search_batch(&flat, dim, &o).unwrap();
                let filters: Vec<Option<FilterExpr>> = (0..nq)
                    .map(|i| (i % 3 != 0).then(|| FilterExpr::ne("missing", (i % 3) as u64)))
                    .collect();
                let by_filter = store
                    .search_batch_filters(&flat, dim, &filters, &o)
                    .unwrap();
                for (i, w) in want.iter().enumerate() {
                    for (g, what) in [(&got[i], "batch"), (&by_filter[i], "batch_filters")] {
                        assert_eq!(strip(g), strip(w), "{ctx} {what} row {i} threads {t:?}");
                        assert_eq!(g.cert.ties_beyond_k, w.cert.ties_beyond_k, "{ctx} {what}");
                    }
                }
            }

            let sq = sparse(r).unwrap_or_default();
            let sparse_score = |x: &Row| x.sparse.as_ref().map_or(0, |v| v.dot(&sq));
            let mut ranked: Vec<(i128, (RecordId, u64))> = cand
                .iter()
                .map(|x| (i128::from(sparse_score(x)), (x.id, sparse_score(x))))
                .filter(|x| x.0 > 0)
                .collect();
            let order = |a: &(i128, (RecordId, u64)), b: &(i128, (RecordId, u64))| -> Ordering {
                b.0.cmp(&a.0).then(a.1.0.cmp(&b.1.0))
            };
            ranked.sort_by(order);
            let mut so = SparseSearchOptions::default().with_k(k).with_ties(ties);
            so.allowed_ids.clone_from(&opts.allowed_ids);
            let got = store.search_sparse(&sq, &so).unwrap();
            let (hits, beyond) = cut(&ranked, k, ties);
            assert_eq!(
                got.hits.iter().map(|h| (h.id, h.score)).collect::<Vec<_>>(),
                hits,
                "{ctx} sparse"
            );
            assert_eq!(got.stats.ties_beyond_k, beyond, "{ctx} sparse ties");

            if metric == Metric::Cosine {
                let (wd, ws) = (
                    r.pick(&[0u32, 1, 7, u32::MAX]),
                    r.pick(&[0u32, 1, 3, u32::MAX]),
                );
                let pq = quantized(&queries[0]);
                let unit = i128::from(S_REF) * i128::from(S_REF);
                let mut ranked: Vec<(i128, (RecordId, u64))> = cand
                    .iter()
                    .map(|x| {
                        let s = sparse_score(x);
                        let d = dot(&pq.0, &x.vector.codes);
                        let key = i128::from(wd) * d + i128::from(ws) * unit * i128::from(s);
                        (key, (x.id, s))
                    })
                    .collect();
                ranked.sort_by(order);
                let (hits, beyond) = cut(&ranked, k, ties);
                for t in [None, threads(1)] {
                    let mut h = HybridSearchOptions::default()
                        .with_k(k)
                        .with_ties(ties)
                        .with_weights(wd, ws)
                        .with_threads(t);
                    h.allowed_ids.clone_from(&opts.allowed_ids);
                    let got = store.search_hybrid(&queries[0], &sq, &h).unwrap();
                    assert_eq!(
                        got.hits
                            .iter()
                            .map(|h| (h.id, h.sparse_score))
                            .collect::<Vec<_>>(),
                        hits,
                        "{ctx} hybrid {wd} {ws}"
                    );
                    assert_eq!(got.cert.ties_beyond_k, beyond, "{ctx} hybrid ties");
                }
            }
        }
    }
}

fn scalar(r: &mut Rng) -> Value {
    r.pick(&[
        json!(null),
        json!(true),
        json!(false),
        json!(0),
        json!(-0.0),
        json!(1),
        json!(1.0),
        json!(1.5),
        json!(9_007_199_254_740_993u64),
        json!(9_007_199_254_740_992.0),
        json!(u64::MAX),
        json!(1.8446744073709552e19),
        json!(i64::MIN),
        json!(""),
        json!("a"),
        json!("b"),
        json!("2024-01-01"),
        json!("2024-01-01T00:00Z"),
        json!("2024-01-01T01:00+01:00"),
        json!("2024-01-01T00:00:00.000000001Z"),
        json!("2024-02-30"),
        json!("2024-01-01T00:00+a1b2"),
        json!("2024-01-01T00:00+a\u{e9}b"),
        json!("2024-01-01\u{e9}"),
    ])
}

fn value(r: &mut Rng) -> Value {
    match r.below(10) {
        0..=2 => Value::Array((0..r.below(4)).map(|_| scalar(r)).collect()),
        3 => json!({}),
        4 => json!({"b": scalar(r)}),
        _ => scalar(r),
    }
}

fn filter(r: &mut Rng, depth: usize) -> FilterExpr {
    let key = r.pick(&["a", "b", "a.b", "none"]).to_string();
    let v = FilterValue::from(value(r));
    let vs: Vec<Value> = (0..r.below(4)).map(|_| scalar(r)).collect();
    match r.below(if depth == 0 { 13 } else { 17 }) {
        0 => FilterExpr::eq(key, v),
        1 => FilterExpr::ne(key, v),
        2 => FilterExpr::gt(key, v),
        3 => FilterExpr::gte(key, v),
        4 => FilterExpr::lt(key, v),
        5 => FilterExpr::lte(key, v),
        6 => FilterExpr::is_in(key, vs),
        7 => FilterExpr::not_in(key, vs),
        8 => FilterExpr::any(key, vs),
        9 => FilterExpr::all(key, vs),
        10 => FilterExpr::contains(key, v),
        11 => FilterExpr::icontains(key, "A"),
        12 => FilterExpr::is_empty(key),
        13 => filter(r, depth - 1).not(),
        14 | 15 => (0..r.below(3)).fold(filter(r, depth - 1), |f, _| f.and(filter(r, depth - 1))),
        _ => (0..r.below(3)).fold(filter(r, depth - 1), |f, _| f.or(filter(r, depth - 1))),
    }
}

#[test]
fn indexed_filters_match_payload_evaluation() {
    for seed in seeds(150) {
        let r = &mut Rng(seed ^ 0xF117);
        let store = VerifiedStore::in_memory(Some(1), Metric::Cosine).unwrap();
        for f in ["a", "b", "a.b"] {
            if r.chance(60) {
                let kind = r.pick(&[
                    FieldIndexType::Keyword,
                    FieldIndexType::Integer,
                    FieldIndexType::Float,
                    FieldIndexType::Bool,
                    FieldIndexType::Datetime,
                ]);
                store.create_payload_index(f, kind).unwrap();
            }
        }
        let payload = |r: &mut Rng| {
            let mut m = serde_json::Map::new();
            for f in ["a", "b", "a.b"] {
                if r.chance(60) {
                    m.insert(f.to_string(), value(r));
                }
            }
            Payload::from(m)
        };
        let mut views = Vec::new();
        for step in 0..60 {
            match r.below(6) {
                0..=2 => {
                    let recs = (0..1 + r.below(8))
                        .map(|_| {
                            UpsertRecord::new(vec![1.0f32])
                                .with_id(r.below(80) as u64)
                                .with_payload(payload(r))
                        })
                        .collect();
                    store.upsert(recs).unwrap();
                }
                3 => {
                    store.delete(&[(r.below(80) as u64).into()]).unwrap();
                }
                4 => {
                    let p = payload(r);
                    store.update_payload(r.below(80) as u64, p).unwrap();
                }
                _ if r.chance(20) => {
                    store.compact().unwrap();
                }
                _ => views.push(store.view().unwrap()),
            }
            let f = filter(r, 2);
            let want: Vec<RecordId> = store
                .list(None, None)
                .unwrap()
                .iter()
                .filter(|x| f.matches(&x.payload))
                .map(|x| x.id)
                .collect();
            let got: Vec<RecordId> = store
                .list(Some(&f), None)
                .unwrap()
                .iter()
                .map(|x| x.id)
                .collect();
            assert_eq!(got, want, "seed {seed} step {step} {f:?}");
        }
    }
}

/// `lo`, `hi`, or a value between: accumulators see runs of one extreme.
fn extreme(r: &mut Rng, kind: usize, lo: i64, hi: i64) -> i64 {
    match kind {
        0 => lo,
        1 => hi,
        2 => r.pick(&[lo, hi]),
        _ => lo + (r.next() % (hi - lo + 1) as u64) as i64,
    }
}

/// Raw `i16` rows and queries, `i16::MIN` included, through every single-query path.
#[test]
fn raw_i16_index_matches_brute_force() {
    for seed in seeds(400) {
        let r = &mut Rng(seed ^ 0x116);
        let dim = r.pick(&[1usize, 2, 31, 32, 33, 64, 95, 384, 1025]);
        let n = r.pick(&[0usize, 1, 15, 16, 17, 47, 200]);
        let docs: Vec<i16> = (0..n)
            .flat_map(|_| {
                let kind = r.below(6);
                (0..dim)
                    .map(|_| extreme(r, kind, -32768, 32767) as i16)
                    .collect::<Vec<_>>()
            })
            .collect();
        let ix = VerifiedIndex::from_i16_in_memory(dim, docs.clone()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        ix.save(dir.path()).unwrap();
        let mapped = VerifiedIndex::load(dir.path(), true).unwrap();
        for _ in 0..8 {
            let kind = r.below(6);
            let q: Vec<i16> = (0..dim)
                .map(|_| extreme(r, kind, -32768, 32767) as i16)
                .collect();
            let k = r.pick(&[0usize, 1, 3, 16, n, usize::MAX]);
            let pct = r.pick(&[0usize, 5, 50, 100]);
            let mut allowed: Vec<usize> = (0..n).filter(|_| r.chance(pct)).collect();
            allowed.reverse();
            let brute = |keep: &dyn Fn(usize) -> bool| {
                let mut v: Vec<(usize, i64)> = docs
                    .chunks_exact(dim)
                    .enumerate()
                    .filter(|(i, _)| keep(*i))
                    .map(|(i, d)| (i, dot(&q, d) as i64))
                    .collect();
                v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                v.truncate(k);
                v
            };
            for ix in [&ix, &mapped] {
                let all = ix.search_i16(&q, k, None).unwrap();
                let some = ix.search_filtered_i16(&q, &allowed, k, None).unwrap();
                for (got, want) in [
                    (all, brute(&|_| true)),
                    (some, brute(&|i| allowed.contains(&i))),
                ] {
                    let got: Vec<_> = got.indices.into_iter().zip(got.raw_scores_i64).collect();
                    assert_eq!(got, want, "seed {seed} dim {dim} n {n} k {k}");
                }
            }
        }
    }
}

struct KernelQuery {
    q_i8: Vec<i8>,
    quads: Vec<i32>,
    scales: Vec<i32>,
    sums: Vec<i32>,
    bias: Vec<i32>,
    l2: u64,
    res: u64,
}

/// A query as `prepare_query` builds it: `|q_i8| <= 127`, scales in `1..=259`.
fn kernel_query(r: &mut Rng, n_blocks: usize) -> KernelQuery {
    let kind = r.below(5);
    let q_i8: Vec<i8> = (0..n_blocks * 32)
        .map(|_| extreme(r, kind, -127, 127) as i8)
        .collect();
    let kind = r.below(5);
    let scales: Vec<i32> = (0..n_blocks)
        .map(|_| extreme(r, kind, 1, 259) as i32)
        .collect();
    let block_sums: Vec<i32> = q_i8
        .chunks(32)
        .map(|b| b.iter().map(|&x| i32::from(x)).sum())
        .collect();
    let quads: Vec<i32> = q_i8
        .chunks(4)
        .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect();
    assert_eq!(quads.len(), n_blocks * QUADS_PER_BLOCK);
    KernelQuery {
        sums: block_sums.iter().zip(&scales).map(|(s, c)| s * c).collect(),
        bias: block_sums.iter().map(|s| 128 * s).collect(),
        q_i8,
        quads,
        scales,
        l2: r.next() >> 34,
        res: r.next() >> 34,
    }
}

/// Every tier this CPU has equals the scalar tier on extreme codes, zero points, steps and norms:
/// tile scans with ragged tails, filtered gathers, batches, and the exact dots.
#[test]
fn kernels_match_scalar_on_extreme_inputs() {
    let tiers = SimdTier::supported();
    eprintln!("fuzzed tiers: {tiers:?}");
    let scalar = SimdTier::scalar();
    for seed in seeds(600) {
        let r = &mut Rng(seed ^ 0x51D);
        let n_blocks = r.pick(&[1usize, 2, 3, 4, 7, 12, 65]);
        let n_tiles = 1 + r.below(4);
        let n = n_tiles * TILE_DOCS;
        let kinds: Vec<usize> = (0..5).map(|_| r.below(5)).collect();
        let codes: Vec<i8> = (0..n_tiles * n_blocks * TILE_BLOCK_BYTES)
            .map(|_| extreme(r, kinds[0], -128, 127) as i8)
            .collect();
        let zps: Vec<i16> = (0..n * n_blocks)
            .map(|_| extreme(r, kinds[1], -32768, 32767) as i16)
            .collect();
        let steps: Vec<u16> = (0..n * n_blocks)
            .map(|_| extreme(r, kinds[2], 1, 65535) as u16)
            .collect();
        let norms = |r: &mut Rng, kind| -> Vec<u32> {
            (0..n)
                .map(|_| extreme(r, kind, 0, i64::from(u32::MAX)) as u32)
                .collect()
        };
        let (r_l2, d_hat) = (norms(r, kinds[3]), norms(r, kinds[4]));
        let qs: Vec<KernelQuery> = (0..1 + r.below(8))
            .map(|_| kernel_query(r, n_blocks))
            .collect();
        let start = r.below(n_tiles);
        let nt = n_tiles - start;
        let valid = (nt - 1) * TILE_DOCS + 1 + r.below(TILE_DOCS);
        let ids: Vec<usize> = (0..1 + r.below(40)).map(|_| r.below(n)).collect();
        let base = r.below(ids.len());
        let count = ids.len() - base;
        let scan = |tier, q: &KernelQuery| {
            let mut out = vec![(0i64, 0u64); valid];
            score_tiles_tracked_with_tier(
                tier, start, nt, valid, n_blocks, &codes, &zps, &steps, &r_l2, &d_hat, &q.q_i8,
                &q.quads, &q.scales, &q.sums, &q.bias, q.l2, q.res, &mut out,
            );
            let mut picked = vec![(0i64, 0u64); count];
            score_filtered_tracked_with_tier(
                tier,
                &ids,
                base,
                count,
                n_blocks,
                &codes,
                &zps,
                &steps,
                &r_l2,
                &d_hat,
                &q.q_i8,
                &q.quads,
                &q.scales,
                &q.sums,
                &q.bias,
                q.l2,
                q.res,
                &mut picked,
            );
            (out, picked)
        };
        let want: Vec<_> = qs.iter().map(|q| scan(scalar, q)).collect();
        for &tier in &tiers {
            for (q, w) in qs.iter().zip(&want) {
                assert!(scan(tier, q) == *w, "seed {seed} {tier:?} single");
                // Filtered `i32` epilogue matches scalar modulo 2^32 even on overflowing inputs.
                let mut picked32 = vec![(0i64, 0u64); count];
                score_filtered_tracked_opts(
                    tier,
                    EpilogueWidth::I32,
                    i64::MIN,
                    &ids,
                    base,
                    count,
                    n_blocks,
                    &codes,
                    &zps,
                    &steps,
                    &r_l2,
                    &d_hat,
                    &q.q_i8,
                    &q.quads,
                    &q.scales,
                    &q.sums,
                    &q.bias,
                    q.l2,
                    q.res,
                    &mut picked32,
                );
                let same =
                    |(a, b): (&(i64, u64), &(i64, u64))| a.0 as i32 == b.0 as i32 && a.1 == b.1;
                assert!(
                    picked32.iter().zip(&w.1).all(same),
                    "seed {seed} {tier:?} i32 filtered"
                );
            }
            let views: Vec<BatchQuery<'_>> = qs
                .iter()
                .map(|q| BatchQuery {
                    q_i8: &q.q_i8,
                    q_quads: &q.quads,
                    q_scales: &q.scales,
                    qhat_sums: &q.sums,
                    bias_128: &q.bias,
                    q_l2: q.l2,
                    q_res_l2: q.res,
                })
                .collect();
            let batch = |width| {
                let mut outs = vec![vec![(0i64, 0u64); valid]; qs.len()];
                let mut refs: Vec<&mut [(i64, u64)]> =
                    outs.iter_mut().map(Vec::as_mut_slice).collect();
                score_tiles_batch_tracked_with_tier(
                    tier, width, start, nt, valid, n_blocks, &codes, &zps, &steps, &r_l2, &d_hat,
                    &views, &mut refs,
                );
                outs
            };
            for (o, w) in batch(EpilogueWidth::I64).iter().zip(&want) {
                assert!(*o == w.0, "seed {seed} {tier:?} batch");
            }
            // The `i32` epilogue is the exact score modulo 2^32, whatever wraps on the way.
            for (o, w) in batch(EpilogueWidth::I32).iter().zip(&want) {
                let same =
                    |(a, b): (&(i64, u64), &(i64, u64))| a.0 as i32 == b.0 as i32 && a.1 == b.1;
                assert!(
                    o.iter().zip(&w.0).all(same),
                    "seed {seed} {tier:?} i32 batch"
                );
            }
        }
        let len = r.below(200);
        let (ka, kb) = (r.below(5), r.below(5));
        let a: Vec<i16> = (0..len)
            .map(|_| extreme(r, ka, -32768, 32767) as i16)
            .collect();
        let b: Vec<i16> = (0..len)
            .map(|_| extreme(r, kb, -32768, 32767) as i16)
            .collect();
        let mut bytes = vec![0u8];
        bytes.extend(b.iter().flat_map(|x| x.to_le_bytes()));
        for &tier in &tiers {
            let want = dot(&a, &b) as i64;
            assert_eq!(dot_i16_i16_with_tier(tier, &a, &b), want, "{tier:?}");
            // An odd offset: the byte rows need no alignment.
            assert_eq!(
                dot_i16_le_bytes_with_tier(tier, &a, &bytes[1..]),
                want,
                "{tier:?} bytes"
            );
        }
    }
}
