//! Random calls and searches against a brute-force store, for a time.
//!
//! The brute-force store ranks by the exact integer keys that the documentation of `search`,
//! `search_sparse` and `search_hybrid` names, evaluates filters by [`ops::matches`] and never
//! prunes, indexes or persists. It takes the `INT16` codes of a vector from the library's
//! quantizer, and checks them against the cosine in `f64`.
//!
//! A mismatch is shrunk and written to `target/prerelease-repro.json`, which
//! `PRERELEASE_REPLAY=<file>` runs again.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::TempDir;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, ManualClock, Metric, Payload, S_REF, SearchOptions, SparseVector,
    StoreOptions, StoreView, TiePolicy, VerifiedStore, payload,
};

use crate::common::ids::{IdName, rid, rids};
use crate::common::model::{DIM, Row, record, sparse, vector};
use crate::common::{hybrid_of, sparse_of};
use crate::ops::{self, Answer, Op, State, run};
use crate::{Rng, save, secs, seed};

/// The store clock at the start of a case.
const START_MS: u64 = 1_000_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Case {
    metric: String,
    /// In memory, or in a directory.
    in_memory: bool,
    steps: Vec<Step>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Step {
    Do(Op),
    /// Close the store and load it.
    Reopen,
    /// Move the store clock.
    Advance(u64),
    Ask(Question),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Kind {
    Dense,
    Sparse,
    Hybrid(u32, u32),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Question {
    kind: Kind,
    /// Seed of the query vector, and its factor; `None` is the zero vector.
    query: usize,
    scale: Option<f32>,
    k: usize,
    filter: Option<FilterExpr>,
    ids: Option<Vec<String>>,
    docs: Option<Vec<String>>,
    /// Dense only: a threshold between the hits at this share of the ranking and the next.
    threshold: Option<f64>,
    on_raw: bool,
    dedup: bool,
    /// `None` cuts, `Some(0)` includes all ties, `Some(n)` includes up to `k + n` hits.
    ties: Option<usize>,
    /// `Some(1)` runs on the calling thread.
    threads: Option<NonZeroUsize>,
}

fn metric(c: &Case) -> Metric {
    match c.metric.as_str() {
        "cosine" => Metric::Cosine,
        "dot" => Metric::Dot,
        "l2" => Metric::L2,
        m => panic!("no metric {m}"),
    }
}

/// `INT16` codes and the norm in units of `2^-20`.
type Ints = (Vec<i16>, u64);

fn dot(a: &[i16], b: &[i16]) -> i128 {
    let term = |(&x, &y)| i128::from(x) * i128::from(y);
    a.iter().zip(b).map(term).sum()
}

/// What the library stores for a vector.
fn ints(metric: Metric, v: &[f32]) -> Ints {
    let s = VerifiedStore::options().dim(DIM).metric(metric);
    let s = s.in_memory().unwrap();
    s.upsert(vec![
        ultrafine_vec::UpsertRecord::new(v.to_vec()).with_id(rid("v")),
    ])
    .unwrap();
    let v = s.list_page(None, 1, None, true).unwrap().vectors.unwrap();
    (v[0].codes.clone(), v[0].norm_q20)
}

/// [`ints`] of a row's vector.
fn row_ints(metric: Metric, seed: usize) -> Arc<Ints> {
    type Cache = HashMap<(&'static str, usize), Arc<Ints>>;
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);
    let mut cache = CACHE.lock().unwrap();
    let of = || Arc::new(ints(metric, &vector(seed)));
    cache
        .entry((metric.as_str(), seed))
        .or_insert_with(of)
        .clone()
}

fn norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
}

/// A ranked candidate: its exact key, id, document, and `raw_score`.
struct Ranked {
    key: i128,
    id: String,
    doc: Option<String>,
    raw: f64,
}

fn overlap(a: &SparseVector, b: &SparseVector) -> i128 {
    let of = |v: &SparseVector| -> BTreeMap<u32, u16> {
        let w = v.weights().iter().copied();
        v.indices().iter().copied().zip(w).collect()
    };
    let b = of(b);
    of(a)
        .iter()
        .filter_map(|(t, &w)| Some(i128::from(w) * i128::from(*b.get(t)?)))
        .sum()
}

impl Question {
    fn vector(&self) -> Vec<f32> {
        let scale = self.scale.unwrap_or(0.0);
        vector(self.query).iter().map(|x| x * scale).collect()
    }

    fn sparse(&self) -> SparseVector {
        // Three rows' terms, so that most rows share one.
        let of = |s: usize| sparse(3 * s).unwrap();
        let mut terms = BTreeMap::new();
        for v in [of(self.query), of(self.query + 1), of(self.query + 5)] {
            terms.extend(v.indices().iter().copied().zip(v.weights().to_vec()));
        }
        let (t, w) = terms.into_iter().unzip();
        SparseVector::new(t, w).unwrap()
    }

    /// All candidates in rank order.
    fn rank(&self, metric: Metric, m: &State) -> Vec<Ranked> {
        let v = self.vector();
        let (q, nq) = ints(metric, &v);
        let terms = self.sparse();
        let s2 = i128::from(S_REF).pow(2);
        let nq = i128::from(nq);
        let mut all: Vec<Ranked> = m
            .rows
            .iter()
            .filter(|(id, r)| {
                m.visible(r)
                    && self
                        .filter
                        .as_ref()
                        .is_none_or(|f| ops::matches(f, &r.payload))
                    && self.ids.as_ref().is_none_or(|ids| ids.contains(id))
                    && self
                        .docs
                        .as_ref()
                        .is_none_or(|docs| r.doc.as_ref().is_some_and(|d| docs.contains(d)))
            })
            .filter_map(|(id, r)| {
                let row = row_ints(metric, r.vec);
                let (d, nd) = (dot(&q, &row.0), i128::from(row.1));
                let s = sparse(r.sparse).map_or(0, |s| overlap(&s, &terms));
                let unit = s2 as f64 * (1_u64 << 40) as f64;
                // Rounded codes can make a cosine just over 1.
                let cos = (d as f64 / s2 as f64).clamp(-1.0, 1.0);
                let (key, raw) = match (self.kind, metric) {
                    (Kind::Sparse, _) => (s, s as f64),
                    (Kind::Hybrid(wd, ws), _) => {
                        (i128::from(wd) * d + i128::from(ws) * s2 * s, cos)
                    }
                    (Kind::Dense, Metric::Cosine) => (d, cos),
                    (Kind::Dense, Metric::Dot) => (nd * d, (nq * nd * d) as f64 / unit),
                    (Kind::Dense, _) => {
                        let far = nd * nd * dot(&row.0, &row.0) - 2 * nq * nd * d;
                        let near = nq * nq * dot(&q, &q);
                        (-far, ((far + near) as f64 / unit).sqrt())
                    }
                };
                // The codes stand for the vectors.
                if metric == Metric::Cosine && self.scale.is_some() {
                    let x = vector(r.vec);
                    let xy: f64 = v
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let float = xy / norm(&v) / norm(&x);
                    assert!((float - cos).abs() < 1e-3, "codes of {}", r.vec);
                }
                (self.kind != Kind::Sparse || s > 0).then(|| Ranked {
                    key,
                    id: id.clone(),
                    doc: r.doc.clone(),
                    raw,
                })
            })
            .collect();
        // The rows are in id order, and the sort is stable.
        all.sort_by_key(|r| -r.key);
        all
    }

    /// The threshold, and the number of ranked candidates it keeps.
    fn cut(&self, metric: Metric, all: &[Ranked]) -> Option<(f64, usize)> {
        let at = (self.threshold? * all.len() as f64) as usize;
        let (a, b) = (all.get(at)?, all.get(at + 1)?);
        // Only where rounding cannot decide.
        if (a.raw - b.raw).abs() <= 1e-6 * a.raw.abs().max(1.0) {
            return None;
        }
        let raw = f64::midpoint(a.raw, b.raw);
        let score = match metric {
            Metric::L2 if !self.on_raw => 1.0 / (1.0 + raw),
            // The canonical cosine is clamped at 0.
            Metric::Cosine if !self.on_raw && raw <= 0.0 => return None,
            _ => raw,
        };
        Some((score, at + 1))
    }

    /// Compare the answer of `s` with the brute-force one.
    fn ask(&self, metric: Metric, s: &VerifiedStore, m: &State) -> Result<(), String> {
        let mut all = self.rank(metric, m);
        let mut opts = SearchOptions::default()
            .with_k(self.k)
            .with_filter(self.filter.clone())
            .with_threads(self.threads);
        opts.allowed_ids = self.ids.as_ref().map(rids);
        opts.allowed_doc_ids.clone_from(&self.docs);
        opts.ties = match self.ties {
            None => TiePolicy::Cut,
            Some(0) => TiePolicy::IncludeAll,
            Some(n) => TiePolicy::IncludeUpTo(self.k + n),
        };
        if self.kind == Kind::Dense {
            if let Some((t, keep)) = self.cut(metric, &all) {
                opts = opts
                    .with_score_threshold(t)
                    .with_threshold_on_raw(self.on_raw);
                all.truncate(keep);
            }
            if self.dedup {
                opts = opts.with_dedup_by_doc_id(true);
                let mut seen = Vec::new();
                all.retain(|r| {
                    let new = r.doc.is_none() || !seen.contains(&r.doc);
                    seen.push(r.doc.clone());
                    new
                });
            }
        }
        let limit = match self.ties {
            _ if self.k == 0 => 0,
            None => self.k,
            Some(n) => {
                let tied = all.get(self.k - 1).map_or(all.len(), |kth| {
                    all.iter().take_while(|r| r.key >= kth.key).count()
                });
                if n == 0 { tied } else { tied.min(self.k + n) }
            }
        };
        all.truncate(limit);
        let v = self.vector();
        let view = s.view().map_err(|e| format!("view: {e}"))?;
        let got = [
            answers(self, s, &v, &opts)?,
            answers(self, &view, &v, &opts)?,
        ];
        for (reader, got) in ["the store", "a view"].iter().zip(got) {
            let want: Vec<&str> = all.iter().map(|r| r.id.as_str()).collect();
            let ids: Vec<&str> = got.iter().map(|h| h.0.as_str()).collect();
            if want != ids {
                return Err(format!("{reader} answers\n{ids:?}, brute force\n{want:?}"));
            }
            for (h, w) in got.iter().zip(&all) {
                if (h.1 - w.raw).abs() > 1e-9 * w.raw.abs().max(1.0) {
                    return Err(format!("{reader} scores {} {}, not {}", h.0, h.1, w.raw));
                }
                if h.2 != m.rows[&w.id].payload {
                    return Err(format!("{reader} returns {} with payload {:?}", h.0, h.2));
                }
            }
        }
        Ok(())
    }
}

/// The searches that a store and a view of it share.
trait Reader {
    fn hits(&self, q: &Question, v: &[f32], o: &SearchOptions) -> ultrafine_vec::Result<Vec<Hit>>;
}

type Hit = (String, f64, Payload);

macro_rules! reader {
    ($t:ty) => {
        impl Reader for $t {
            fn hits(
                &self,
                q: &Question,
                v: &[f32],
                o: &SearchOptions,
            ) -> ultrafine_vec::Result<Vec<Hit>> {
                Ok(match q.kind {
                    Kind::Dense => {
                        let one = self.search(v, o)?;
                        // A batch of the query twice, and of one filter per row.
                        let two = [v, v].concat();
                        let free = o.clone().with_filter(None);
                        let filters = [o.filter.clone(), None];
                        let hits = |r: &ultrafine_vec::StoreSearchResult| r.hits.clone();
                        let batch = self.search_batch(&two, DIM, o)?;
                        let mixed = self.search_batch_filters(&two, DIM, &filters, &free)?;
                        for r in [&batch[0], &batch[1], &mixed[0]] {
                            assert_eq!(hits(r), hits(&one), "a batch differs from its row");
                        }
                        let hits = one.hits.into_iter();
                        hits.map(|h| (h.id.name(), h.raw_score, h.payload.unwrap()))
                            .collect()
                    }
                    Kind::Sparse => {
                        let hits = self.search_sparse(&q.sparse(), &sparse_of(o))?.hits;
                        hits.into_iter()
                            .map(|h| (h.id.name(), h.score as f64, h.payload.unwrap()))
                            .collect()
                    }
                    Kind::Hybrid(wd, ws) => {
                        let o = hybrid_of(o, wd, ws);
                        let hits = self.search_hybrid(v, &q.sparse(), &o)?.hits;
                        hits.into_iter()
                            .map(|h| (h.id.name(), h.dense_score, h.payload.unwrap()))
                            .collect()
                    }
                })
            }
        }
    };
}
reader!(VerifiedStore);
reader!(StoreView);

fn answers(
    q: &Question,
    s: &impl Reader,
    v: &[f32],
    o: &SearchOptions,
) -> Result<Vec<Hit>, String> {
    s.hits(q, v, o)
        .map_err(|e| format!("the search fails: {e}"))
}

/// Compare everything but searches.
fn same(metric: Metric, s: &VerifiedStore, m: &State) -> Result<(), String> {
    let live: BTreeMap<&String, &Row> = m.rows.iter().filter(|(_, r)| m.visible(r)).collect();
    let one = VerifiedStore::options().dim(DIM).metric(metric);
    let one = one.in_memory().unwrap();
    one.set_clock(Arc::new(ManualClock::new(m.now)));
    one.upsert(live.iter().map(|(id, r)| record(id, r)).collect())
        .unwrap();
    let e = |e: ultrafine_vec::UltrafineError| e.to_string();
    if s.count(None).map_err(e)? != live.len() || s.len() != live.len() {
        return Err(format!(
            "{} rows, not {}",
            s.count(None).unwrap(),
            live.len()
        ));
    }
    // The hash of an empty store covers the dimension it may not have yet.
    if !live.is_empty() && s.state_hash(None).map_err(e)? != one.state_hash(Some(m.now)).unwrap() {
        let ids = |s: &VerifiedStore| -> Vec<String> {
            let rows = s.list(None, None).unwrap();
            let mut ids: Vec<_> = rows.iter().map(|r| format!("{r:?}")).collect();
            ids.sort();
            ids
        };
        let (got, want) = (ids(s), ids(&one));
        let differ = got.iter().zip(&want).find(|(a, b)| a != b);
        return Err(format!(
            "another state hash; first row that differs: {differ:?}"
        ));
    }
    Ok(())
}

fn counts(s: &VerifiedStore, m: &State, f: &FilterExpr) -> Result<(), String> {
    let hit = |r: &&Row| m.visible(r) && ops::matches(f, &r.payload);
    let want = m.rows.values().filter(hit).count();
    let got = s.count(Some(f)).map_err(|e| format!("count: {e}"))?;
    let listed = s.list(Some(f), None).map_err(|e| format!("list: {e}"))?;
    if got != want || listed.len() != want {
        let wrong: Vec<_> = listed
            .iter()
            .filter(|r| !ops::matches(f, &r.payload))
            .map(|r| (r.id.name(), r.payload.clone()))
            .take(3)
            .collect();
        return Err(format!(
            "{got} counted, {} listed, {want} by brute force; listed wrongly: {wrong:?}",
            listed.len()
        ));
    }
    Ok(())
}

/// Run a case. The error names the step.
fn check(c: &Case) -> Result<(), String> {
    let step = std::cell::Cell::new(0);
    let run = || {
        let metric = metric(c);
        let clock = Arc::new(ManualClock::new(START_MS));
        let mut m = State {
            now: START_MS,
            ..State::default()
        };
        let tmp = TempDir::new().unwrap();
        let options = || -> StoreOptions { ops::options().metric(metric) };
        let e = |e: ultrafine_vec::UltrafineError| e.to_string();
        let open = || {
            let s = options().open_or_create(tmp.path().join("s")).map_err(e)?;
            s.set_clock(clock.clone());
            Ok::<_, String>(s)
        };
        let mut s = if c.in_memory {
            let s = options().in_memory().map_err(e)?;
            s.set_clock(clock.clone());
            s
        } else {
            open()?
        };
        for (i, what) in c.steps.iter().enumerate() {
            step.set(i);
            match what {
                Step::Do(op) => {
                    // An in-memory store has no files to maintain.
                    if c.in_memory && matches!(op, Op::Checkpoint | Op::Flush) {
                        continue;
                    }
                    let want = m.apply(op);
                    let got = run(&s, op).map_err(|e| format!("the call fails: {e}"))?;
                    // A filter creates the index it lacks, so there can be one to drop.
                    if got != want && !matches!(op, Op::DropIndex(_)) {
                        return Err(format!("the call returns {got:?}, not {want:?}"));
                    }
                    if !matches!(got, Answer::Found(false)) {
                        same(metric, &s, &m)?;
                    }
                }
                Step::Reopen if c.in_memory => {}
                Step::Reopen => {
                    s.close().map_err(e)?;
                    drop(s);
                    s = open()?;
                    same(metric, &s, &m)?;
                }
                Step::Advance(ms) => {
                    m.now += ms;
                    clock.set(m.now);
                    same(metric, &s, &m)?;
                }
                Step::Ask(q) => {
                    if let Some(f) = &q.filter {
                        counts(&s, &m, f)?;
                    }
                    q.ask(metric, &s, &m)?;
                }
            }
        }
        step.set(c.steps.len());
        if c.in_memory {
            return Ok(());
        }
        let report = s.verify().map_err(e)?;
        if report.is_ok() {
            Ok(())
        } else {
            Err(format!("verify: {report:?}"))
        }
    };
    let at = |what: String| format!("step {}: {what}", step.get());
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(r) => r.map_err(at),
        Err(p) => {
            let text = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(at(format!("panic: {}", text.unwrap_or_default())))
        }
    }
}

/// Operands of every JSON type, some equal to fields that [`ops::payload`] writes and some near.
fn operand(rng: &mut Rng) -> Value {
    match rng.below(16) {
        0..=2 => json!(format!("t{}", rng.below(5))),
        3..=5 => json!(rng.below(12) as i64 - 6),
        6 => json!([0.0, -0.0, 2.5, 3.0, 1e300][rng.below(5)]),
        7 => json!(u64::MAX - rng.below(3) as u64),
        8 => json!(rng.below(2) == 0),
        9 => Value::Null,
        10 | 11 => json!(
            [
                "2024-01-01T00:00:00Z",
                "2023-12-31T23:00:00Z",
                "2023-12-31",
                "2024-01-01T05:30:00+05:30"
            ][rng.below(4)]
        ),
        12 => json!("x"),
        13 => json!([3, 3]),
        14 => json!({"t": rng.below(3)}),
        _ => json!("t"),
    }
}

fn filter(rng: &mut Rng, depth: usize) -> FilterExpr {
    use FilterExpr as F;
    if depth > 0 && rng.below(2) == 0 {
        let parts = |rng: &mut Rng| -> Vec<F> {
            let n = [0, 1, 2, 2, 2, 3][rng.below(6)];
            (0..n).map(|_| filter(rng, depth - 1)).collect()
        };
        return match rng.below(5) {
            0 | 1 => F::And {
                filters: parts(rng),
            },
            2 | 3 => F::Or {
                filters: parts(rng),
            },
            _ => F::Not {
                filter: Box::new(filter(rng, depth - 1)),
            },
        };
    }
    let key = [
        "tag", "tag", "n", "n", "o.a", "o.b", "when", "o", "tag.t", "zz",
    ][rng.below(10)];
    let key = key.to_string();
    let value = operand(rng).into();
    let values = |rng: &mut Rng| (0..rng.below(4)).map(|_| operand(rng).into()).collect();
    match rng.below(14) {
        0 | 1 => F::Eq { key, value },
        2 => F::Ne { key, value },
        3 => F::Gt { key, value },
        4 => F::Gte { key, value },
        5 => F::Lt { key, value },
        6 => F::Lte { key, value },
        7 => F::In {
            key,
            values: values(rng),
        },
        8 => F::Nin {
            key,
            values: values(rng),
        },
        9 => F::Contains { key, value },
        10 => F::IContains {
            key,
            value: ["T", "t1", "", "X"][rng.below(4)].into(),
        },
        11 => F::Any {
            key,
            values: values(rng),
        },
        12 => F::All {
            key,
            values: values(rng),
        },
        _ => F::IsEmpty { key },
    }
}

fn question(rng: &mut Rng, metric: Metric) -> Question {
    let some = |rng: &mut Rng, one_in: usize| rng.below(one_in) == 0;
    Question {
        kind: match rng.below(6) {
            0 => Kind::Sparse,
            1 if metric == Metric::Cosine => {
                Kind::Hybrid(rng.below(3) as u32, [0, 1, 7, u32::MAX][rng.below(4)])
            }
            _ => Kind::Dense,
        },
        query: rng.below(5000),
        scale: (!some(rng, 15)).then(|| *rng.pick(&[1e-3, 0.1, 1.0, 1.0, 7.0, 1e3])),
        k: [0, 1, 1, 3, 10, 10, 50, 3000][rng.below(8)],
        filter: some(rng, 2).then(|| filter(rng, 3)),
        ids: some(rng, 8).then(|| {
            let any = |rng: &mut Rng| match rng.below(3) {
                0 => format!("b{}", rng.below(1200)),
                1 => format!("f{}", rng.below(900)),
                _ => format!("k{}", rng.below(ops::KEYS)),
            };
            (0..rng.below(20)).map(|_| any(rng)).collect()
        }),
        docs: some(rng, 10).then(|| (0..rng.below(3)).map(|i| format!("d{i}")).collect()),
        threshold: some(rng, 4).then(|| rng.below(1000) as f64 / 1000.0),
        on_raw: some(rng, 2),
        dedup: some(rng, 5),
        ties: some(rng, 4).then(|| [0, 1, 5][rng.below(3)]),
        threads: some(rng, 2).then_some(NonZeroUsize::MIN),
    }
}

fn case(rng: &mut Rng) -> Case {
    let name = *rng.pick(&["cosine", "cosine", "dot", "l2"]);
    let mut c = Case {
        metric: name.to_string(),
        in_memory: rng.below(6) == 0,
        steps: Vec::new(),
    };
    let metric = metric(&c);
    // Two in three have rows in Main, so that checkpoints write chunks.
    let big = rng.below(3) > 0;
    if big {
        c.steps.push(Step::Do(State::base().1));
        c.steps.push(Step::Do(Op::Checkpoint));
    }
    let mut now = START_MS;
    for _ in 0..20 + rng.below(60) {
        c.steps.push(match rng.below(40) {
            0..=12 => Step::Do(ops::write(rng, now)),
            13 | 14 if big => Step::Do(ops::patch_main(rng)),
            15 => Step::Do(Op::Fill(rng.below(500), 1 + rng.below(700))),
            16 => Step::Do(Op::DeleteWhere(filter(rng, 2))),
            17 => Step::Do(Op::Purge),
            18 if rng.below(4) == 0 => Step::Do(Op::Clear),
            19 => {
                use FieldIndexType as T;
                let kinds = [T::Keyword, T::Integer, T::Float, T::Bool, T::Datetime];
                let field = *rng.pick(&["tag", "n", "o.a", "o.b", "when"]);
                Step::Do(Op::CreateIndex(field.into(), *rng.pick(&kinds)))
            }
            20 => {
                let field = *rng.pick(&["tag", "n", "o.a"]);
                Step::Do(Op::DropIndex(field.into()))
            }
            21 => {
                let field = *rng.pick(&["tag", "o.a"]);
                let by = (rng.below(4) > 0).then(|| field.to_string());
                Step::Do(Op::Cluster(by))
            }
            22 | 23 => Step::Do(Op::Checkpoint),
            24 => Step::Do(Op::Compact),
            25 => Step::Reopen,
            26 => {
                let ms = rng.below(200) as u64;
                now += ms;
                Step::Advance(ms)
            }
            _ => Step::Ask(question(rng, metric)),
        });
    }
    c
}

/// Smaller forms of a step.
fn simpler(s: &Step) -> Vec<Step> {
    let parts = |f: &FilterExpr| match f {
        FilterExpr::And { filters } | FilterExpr::Or { filters } => filters.clone(),
        FilterExpr::Not { filter } => vec![*filter.clone()],
        _ => Vec::new(),
    };
    match s {
        Step::Do(Op::Upsert(rows)) if rows.len() > 1 => {
            let ids: Vec<&String> = rows.keys().collect();
            let half = |keep: &dyn Fn(usize) -> bool| {
                let kept = ids.iter().enumerate().filter(|(i, _)| keep(*i));
                let kept = kept.map(|(_, id)| (id.to_string(), rows[*id].clone()));
                Step::Do(Op::Upsert(kept.collect()))
            };
            let mid = ids.len() / 2;
            let mut out = vec![half(&|i| i < mid), half(&|i| i >= mid)];
            if ids.len() <= 8 {
                out.extend((0..ids.len()).map(|j| half(&|i| i != j)));
            }
            out
        }
        Step::Do(Op::Upsert(rows)) => {
            let (id, row) = rows.first_key_value().unwrap();
            let fields = row.payload.keys().map(|k| {
                let mut row = row.clone();
                row.payload.remove(k);
                row
            });
            let plain = Row {
                payload: payload!({}),
                ..row.clone()
            };
            fields
                .chain([plain])
                .filter(|r| r != row)
                .map(|r| Step::Do(Op::Upsert([(id.clone(), r)].into())))
                .collect()
        }
        Step::Do(Op::Fill(from, n)) if *n > 1 => vec![
            Step::Do(Op::Fill(*from, n / 2)),
            Step::Do(Op::Fill(from + n / 2, n - n / 2)),
        ],
        Step::Do(Op::DeleteWhere(f)) => {
            let of = |f| Step::Do(Op::DeleteWhere(f));
            parts(f).into_iter().map(of).collect()
        }
        Step::Ask(q) => {
            let mut out: Vec<Question> = Vec::new();
            let mut with = |change: &dyn Fn(&mut Question)| {
                let mut p = q.clone();
                change(&mut p);
                if json!(p) != json!(q) {
                    out.push(p);
                }
            };
            with(&|p| p.filter = None);
            for f in q.filter.iter().flat_map(parts) {
                with(&|p| p.filter = Some(f.clone()));
            }
            with(&|p| p.ids = None);
            with(&|p| p.docs = None);
            with(&|p| p.threshold = None);
            with(&|p| p.dedup = false);
            with(&|p| p.ties = None);
            with(&|p| p.threads = Some(NonZeroUsize::MIN));
            with(&|p| p.scale = Some(1.0));
            with(&|p| p.k = 1);
            out.into_iter().map(Step::Ask).collect()
        }
        _ => Vec::new(),
    }
}

/// The part of a message that names the kind of failure.
fn class(e: &str) -> String {
    let what = e.split_once(": ").map_or(e, |x| x.1);
    let words = what
        .split_whitespace()
        .filter(|w| !w.contains(char::is_numeric));
    words.take(4).collect::<Vec<_>>().join(" ")
}

/// A smaller case with the same kind of failure, by dropping and simplifying steps for a time.
fn shrink(mut c: Case, mut error: String, budget: Duration) -> (Case, String) {
    let end = Instant::now() + budget;
    let kind = class(&error);
    let fails = |c: &Case| check(c).err().filter(|e| class(e) == kind);
    let mut size = c.steps.len();
    let mut smaller = true;
    while smaller && Instant::now() < end {
        smaller = false;
        size = size.clamp(1, c.steps.len().max(1));
        while size > 0 && Instant::now() < end {
            let mut i = 0;
            while i < c.steps.len() && Instant::now() < end {
                let mut d = c.clone();
                d.steps.drain(i..(i + size).min(c.steps.len()));
                match fails(&d) {
                    Some(e) => (c, error, smaller) = (d, e, true),
                    None => i += size,
                }
            }
            size /= 2;
        }
        for i in 0..c.steps.len() {
            let mut tries = simpler(&c.steps[i]);
            while let Some(step) = tries.pop() {
                if Instant::now() >= end {
                    break;
                }
                let mut d = c.clone();
                d.steps[i] = step;
                if let Some(e) = fails(&d) {
                    tries = simpler(&d.steps[i]);
                    (c, error, smaller) = (d, e, true);
                }
            }
        }
        size = 1;
    }
    (c, error)
}

fn report(c: Case, e: String, seed: u64) -> ! {
    let steps = c.steps.len();
    let (c, e) = shrink(c, e, Duration::from_secs(90));
    let repro = json!({"seed": seed, "error": e, "case": c});
    let path: PathBuf = save("repro", &repro);
    let left = c.steps.len();
    panic!(
        "{e}\nshrunk from {steps} to {left} steps; run it again with PRERELEASE_REPLAY={}",
        path.display()
    );
}

#[test]
fn answers_equal_brute_force() {
    if let Some(path) = std::env::var_os("PRERELEASE_REPLAY") {
        let text = std::fs::read_to_string(path).unwrap();
        let repro: Value = serde_json::from_str(&text).unwrap();
        let case: Case = serde_json::from_value(repro["case"].clone()).unwrap();
        if let Err(e) = check(&case) {
            panic!("{e}");
        }
        return println!("the case passes");
    }
    let seed = seed();
    let mut rng = Rng::new(seed);
    let end = Instant::now() + Duration::from_secs(secs(120));
    let (mut cases, mut asked, mut calls) = (0, 0, 0);
    while Instant::now() < end {
        let c = case(&mut rng);
        if let Err(e) = check(&c) {
            println!("case {cases} fails: {e}");
            report(c, e, seed);
        }
        cases += 1;
        asked += c.steps.iter().filter(|s| matches!(s, Step::Ask(_))).count();
        calls += c.steps.iter().filter(|s| matches!(s, Step::Do(_))).count();
    }
    println!("{cases} cases, {calls} calls, {asked} searches");
}

/// A fuzzer that cannot see a wrong answer would pass.
#[test]
fn control_a_wrong_answer_is_found() {
    let mut rng = Rng::new(seed());
    for metric in [Metric::Cosine, Metric::Dot, Metric::L2] {
        let s = VerifiedStore::options().dim(DIM).metric(metric);
        let s = s.in_memory().unwrap();
        s.upsert(vec![record("k4", &ops::filler(4))]).unwrap();
        let m = State {
            rows: [("k3".to_string(), ops::filler(3))].into(),
            ..State::default()
        };
        let q = Question {
            kind: Kind::Dense,
            k: 1,
            filter: None,
            ids: None,
            docs: None,
            threshold: None,
            ..question(&mut rng, metric)
        };
        assert!(q.ask(metric, &s, &m).is_err());
        assert!(same(metric, &s, &m).is_err());
    }
}
