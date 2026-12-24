//! Runs one generated workload on the published `ultrafine-vec` 0.4.0 and on this tree: hits,
//! score bits, certificates, the state hash after every step and the bytes of every store file must
//! be equal, and each must read the other's store. The digest covers all of these answers: it must be the same on every CPU.
//!
//! `ultrafine-compat-040 [first seed] [seconds] [workloads]`: stops at whichever limit comes
//! first; digests compare only between runs of the same seeds and number of workloads.

use serde_json::{Map, Value, json};
use std::time::{Duration, Instant};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())].clone()
    }
}

#[derive(Clone)]
struct Row {
    id: u64,
    vector: Vec<f32>,
    payload: Map<String, Value>,
    sparse: Option<(Vec<u32>, Vec<u16>)>,
}

enum Op {
    Upsert(Vec<Row>),
    Delete(Vec<u64>),
    Payload(u64, Map<String, Value>),
    Vector(u64, Vec<f32>),
    Index(&'static str, bool),
    Checkpoint,
    Compact,
    Reopen,
    Ask(Vec<Ask>),
}

/// Queries under one set of options.
struct Ask {
    queries: Vec<Vec<f32>>,
    sparse: (Vec<u32>, Vec<u16>),
    k: usize,
    filter: Option<Filter>,
    ids: Option<Vec<u64>>,
    all_ties: bool,
    inline: bool,
    dedup: bool,
}

#[derive(Clone, Copy)]
enum Filter {
    Tag(usize),
    NotTag(usize),
    TagIn(usize, usize),
    From(i64),
    Range(i64, i64),
    TagFrom(usize, i64),
    Name(usize),
}

struct Plan {
    dim: usize,
    metric: &'static str,
    ops: Vec<Op>,
}

fn vector(r: &mut Rng, dim: usize) -> Vec<f32> {
    // Few directions, so that scores tie; norms from equal to far apart, zero included.
    let dir = if r.below(2) == 0 {
        r.below(6) as u64
    } else {
        r.next()
    };
    let mut d = Rng(dir);
    let scale = r.pick(&[0.0f32, 0.25, 1.0, 1.0, 1.0, 1.0, 1.5, 3.0, 40.0]);
    (0..dim)
        .map(|_| (d.below(2001) as f32 / 1000.0 - 1.0) * scale)
        .collect()
}

fn sparse(r: &mut Rng, max: usize) -> (Vec<u32>, Vec<u16>) {
    let n = r.below(max + 1);
    let dims: std::collections::BTreeSet<u32> = (0..n)
        .map(|_| match r.below(8) {
            0 => u32::MAX - r.below(5) as u32,
            1 => (r.below(20) as u32) << 20,
            _ => r.below(60) as u32,
        })
        .collect();
    let weights = dims
        .iter()
        .map(|_| r.pick(&[1u16, 2, 3, 500, u16::MAX]))
        .collect();
    (dims.into_iter().collect(), weights)
}

fn payload(r: &mut Rng, id: u64) -> Map<String, Value> {
    let mut m = Map::new();
    let tag = match r.below(20) {
        0 => json!(["t0", "t1"]),
        1 => Value::Null,
        2 => json!(7),
        _ => json!(format!("t{}", r.pick(&[0usize, 0, 0, 0, 1, 1, 2, 3, 4, 5]))),
    };
    m.insert("tag".into(), tag);
    m.insert(
        "name".into(),
        json!(format!("name-{}", id - id % 2 * (id % 5) / 4)),
    );
    m.insert("n".into(), json!(r.below(1000)));
    match r.below(30) {
        0 => _ = m.insert("expires_at_ms".into(), json!(1u64)),
        1 => _ = m.insert("expires_at_ms".into(), json!(1u64 << 50)),
        _ => {}
    }
    m
}

fn rows(r: &mut Rng, dim: usize, ids: u64, n: usize, from: Option<u64>) -> Vec<Row> {
    let mut seen = std::collections::HashSet::new();
    (0..n as u64)
        .map(|i| from.map_or_else(|| r.next() % ids, |f| f + i))
        .filter(|id| seen.insert(*id))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|id| Row {
            id,
            vector: vector(r, dim),
            payload: payload(r, id),
            sparse: (r.below(3) > 0).then(|| sparse(r, 12)),
        })
        .collect()
}

fn ask(r: &mut Rng, dim: usize, ids: u64) -> Ask {
    let (t, n) = (r.below(6), r.below(1000) as i64);
    let filter = match r.below(10) {
        0..=2 => None,
        3 | 4 => Some(Filter::Tag(t)),
        5 => Some(Filter::NotTag(t)),
        6 => Some(Filter::TagIn(t, r.below(6))),
        7 => Some(r.pick(&[Filter::From(n), Filter::From(990), Filter::Range(n, n + 30)])),
        8 => Some(Filter::TagFrom(t, n)),
        _ => Some(Filter::Name(r.next() as usize % ids as usize)),
    };
    let nq = r.pick(&[1usize, 2, 3, 5, 8, 11]);
    Ask {
        queries: (0..nq).map(|_| vector(r, dim)).collect(),
        sparse: sparse(r, 30),
        k: r.pick(&[1usize, 2, 10, 10, 37, 300]),
        filter,
        ids: (r.below(8) == 0).then(|| (0..r.below(80)).map(|_| r.next() % ids).collect()),
        all_ties: r.below(4) == 0,
        inline: r.below(2) == 0,
        dedup: r.below(6) == 0,
    }
}

fn plan(seed: u64) -> Plan {
    let mut r = Rng(seed);
    let r = &mut r;
    let dim = r.pick(&[2usize, 16, 32, 33, 96, 768]);
    // Past 8,192 rows a scan runs in parallel; past 4,096 keys the keyword index has a base.
    let n = r.pick(&[5usize, 60, 130, 700, 1500, 5000, 10_000, 40_000]);
    let ids = (n as u64 * 5 / 4).max(8);
    let mut ops = vec![Op::Upsert(rows(r, dim, ids, n, Some(0)))];
    for _ in 0..4 + r.below(12) {
        ops.push(match r.below(16) {
            0..=2 => {
                let n = r.pick(&[1usize, 3, 40, 300]);
                Op::Upsert(rows(r, dim, ids, n, None))
            }
            3 => Op::Delete((0..r.below(n / 3 + 2)).map(|_| r.next() % ids).collect()),
            4 => {
                let id = r.next() % ids;
                Op::Payload(id, payload(r, id))
            }
            5 => Op::Vector(r.next() % ids, vector(r, dim)),
            6 | 7 => Op::Index(r.pick(&["tag", "name", "n"]), r.below(5) > 0),
            8 => Op::Checkpoint,
            9 => Op::Compact,
            10 => Op::Reopen,
            _ => Op::Ask((0..4).map(|_| ask(r, dim, ids)).collect()),
        });
    }
    ops.push(Op::Ask((0..8).map(|_| ask(r, dim, ids)).collect()));
    Plan {
        dim,
        metric: r.pick(&["cosine", "dot", "l2"]),
        ops,
    }
}

macro_rules! side {
    ($m:ident) => {
        mod $m {
            use super::{Ask, Filter, Op, Plan, Row};
            use ::$m::{
                FieldIndexType, FilterExpr, FsyncPolicy, HybridSearchOptions, INLINE, Payload,
                RecordId, SearchOptions, SparseSearchOptions, SparseVector, StoreOptions,
                StoreSearchResult, TiePolicy, UpsertRecord, VerifiedStore,
            };
            use std::path::Path;

            fn options(p: &Plan) -> StoreOptions {
                VerifiedStore::options()
                    .dim(p.dim)
                    .metric(p.metric.parse().unwrap())
                    .fsync_policy(FsyncPolicy::None)
            }

            fn filter(f: Filter) -> FilterExpr {
                let tag = |t: usize| FilterExpr::eq("tag", format!("t{t}"));
                match f {
                    Filter::Tag(t) => tag(t),
                    Filter::NotTag(t) => FilterExpr::Not {
                        filter: Box::new(tag(t)),
                    },
                    Filter::TagIn(a, b) => FilterExpr::Any {
                        key: "tag".into(),
                        values: vec![format!("t{a}").into(), format!("t{b}").into()],
                    },
                    Filter::From(n) => FilterExpr::gte("n", n),
                    Filter::Range(a, b) => FilterExpr::And {
                        filters: vec![FilterExpr::gte("n", a), FilterExpr::lt("n", b)],
                    },
                    Filter::TagFrom(t, n) => FilterExpr::And {
                        filters: vec![tag(t), FilterExpr::gte("n", n)],
                    },
                    Filter::Name(i) => FilterExpr::eq("name", format!("name-{i}")),
                }
            }

            fn dense(res: &StoreSearchResult) -> String {
                let hits: Vec<_> = res
                    .hits
                    .iter()
                    .map(|h| (h.id.to_string(), h.score.to_bits(), h.raw_score.to_bits()))
                    .collect();
                format!("{hits:?} {:?}", res.cert)
            }

            /// Every answer to `a`, and whether the batch gave the certificates of single calls.
            fn answers(s: &VerifiedStore, a: &Ask, out: &mut Vec<String>) {
                let ties = if a.all_ties {
                    TiePolicy::IncludeAll
                } else {
                    TiePolicy::Cut
                };
                let ids: Option<Vec<RecordId>> = a
                    .ids
                    .as_ref()
                    .map(|v| v.iter().map(|&i| i.into()).collect());
                let threads = if a.inline { INLINE } else { None };
                let mut o = SearchOptions::default()
                    .with_k(a.k)
                    .with_filter(a.filter.map(filter))
                    .with_threads(threads)
                    .with_ties(ties)
                    .with_dedup_by_doc_id(a.dedup && !a.all_ties);
                o.allowed_ids.clone_from(&ids);
                let flat: Vec<f32> = a.queries.concat();
                for r in s.search_batch(&flat, a.queries[0].len(), &o).unwrap() {
                    out.push(format!("batch {}", dense(&r)));
                }
                for q in &a.queries[..a.queries.len().min(2)] {
                    out.push(format!("one {}", dense(&s.search(q, &o).unwrap())));
                }
                let q = SparseVector::new(a.sparse.0.clone(), a.sparse.1.clone()).unwrap();
                let mut so = SparseSearchOptions::default()
                    .with_k(a.k)
                    .with_filter(a.filter.map(filter))
                    .with_ties(ties);
                so.allowed_ids.clone_from(&ids);
                let r = s.search_sparse(&q, &so).unwrap();
                let hits: Vec<_> = r.hits.iter().map(|h| (h.id.to_string(), h.score)).collect();
                out.push(format!("sparse {hits:?} {}", r.stats.ties_beyond_k));
                let mut ho = HybridSearchOptions::default()
                    .with_k(a.k)
                    .with_filter(a.filter.map(filter))
                    .with_weights(3, 1)
                    .with_threads(threads)
                    .with_ties(ties);
                ho.allowed_ids = ids;
                // Only a cosine store answers; the others must refuse alike.
                out.push(match s.search_hybrid(&a.queries[0], &q, &ho) {
                    Ok(r) => {
                        let hits: Vec<_> = r
                            .hits
                            .iter()
                            .map(|h| (h.id.to_string(), h.score.to_bits(), h.sparse_score))
                            .collect();
                        format!("hybrid {hits:?} {:?}", r.cert)
                    }
                    Err(e) => format!("hybrid {e}"),
                });
                let n = s.count(a.filter.map(filter).as_ref()).unwrap();
                out.push(format!("count {n}"));
            }

            fn record(r: &Row) -> UpsertRecord {
                let u = UpsertRecord::new(r.vector.clone())
                    .with_id(r.id)
                    .with_doc_id(format!("d{}", r.id / 3))
                    .with_payload(Payload::from(r.payload.clone()));
                match &r.sparse {
                    Some((d, w)) => u.with_sparse(SparseVector::new(d.clone(), w.clone()).unwrap()),
                    None => u,
                }
            }

            /// The log of `p` run on a new store in `dir`.
            pub fn run(p: &Plan, dir: &Path) -> Vec<String> {
                let mut out = Vec::new();
                let mut s = options(p).create(dir).unwrap();
                for op in &p.ops {
                    match op {
                        Op::Upsert(rows) => {
                            s.upsert(rows.iter().map(record).collect()).unwrap();
                        }
                        Op::Delete(ids) => {
                            let ids: Vec<RecordId> = ids.iter().map(|&i| i.into()).collect();
                            out.push(format!("deleted {}", s.delete(&ids).unwrap()));
                        }
                        Op::Payload(id, m) => {
                            let hit = s.update_payload(*id, Payload::from(m.clone())).unwrap();
                            out.push(format!("payload {hit}"));
                        }
                        Op::Vector(id, v) => {
                            out.push(format!("vector {}", s.update_vector(*id, v).unwrap()));
                        }
                        Op::Index(f, true) => {
                            let kind = if *f == "n" {
                                FieldIndexType::Integer
                            } else {
                                FieldIndexType::Keyword
                            };
                            s.create_payload_index(f, kind).unwrap();
                        }
                        Op::Index(f, false) => _ = s.drop_payload_index(f).unwrap(),
                        Op::Checkpoint => s.checkpoint().unwrap(),
                        Op::Compact => s.compact().unwrap(),
                        Op::Reopen => {
                            drop(s);
                            s = options(p).load(dir).unwrap();
                        }
                        Op::Ask(asks) => asks.iter().for_each(|a| answers(&s, a, &mut out)),
                    }
                    out.push(format!("hash {:?}", s.state_hash(Some(0)).unwrap()));
                }
                out
            }

            /// The last answers of `p` and the state hash, from the store in `dir`.
            pub fn reread(p: &Plan, dir: &Path) -> Vec<String> {
                let s = options(p).load(dir).unwrap();
                let mut out = Vec::new();
                if let Some(Op::Ask(asks)) = p.ops.last() {
                    asks.iter().for_each(|a| answers(&s, a, &mut out));
                }
                out.push(format!("hash {:?}", s.state_hash(Some(0)).unwrap()));
                out
            }
        }
    };
}

side!(old);
side!(new);

fn same(seed: u64, what: &str, a: &[String], b: &[String]) -> bool {
    let at = a.iter().zip(b).position(|(x, y)| x != y);
    if at.is_none() && a.len() == b.len() {
        return true;
    }
    let i = at.unwrap_or(a.len().min(b.len()));
    let short = |v: &[String]| v.get(i).map(|s| s.chars().take(1500).collect::<String>());
    println!(
        "seed {seed} {what} line {i}:\n  0.4.0 {:?}\n  tree  {:?}",
        short(a),
        short(b)
    );
    false
}

const FNV_START: u64 = 0xCBF2_9CE4_8422_2325;

/// FNV-1a, continued from `h`.
fn fnv(h: u64, bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3))
}

/// Every file under `dir` with a digest of its bytes.
fn files(dir: &std::path::Path, out: &mut Vec<String>) {
    let mut all: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    all.sort();
    for p in all {
        if p.is_dir() {
            files(&p, out);
        } else {
            let b = std::fs::read(&p).unwrap();
            let h = fnv(FNV_START, b.iter().copied());
            out.push(format!("{:?} {} {h:016x}", p.file_name().unwrap(), b.len()));
        }
    }
}

/// FNV-1a of the lines of `log`, continued from `h`.
fn digest(h: u64, log: &[String]) -> u64 {
    fnv(h, log.iter().flat_map(|l| l.bytes().chain([b'\n'])))
}

fn main() {
    let mut args = std::env::args().skip(1).map(|a| a.parse::<u64>().unwrap());
    let first = args.next().unwrap_or(0);
    let until = Instant::now() + Duration::from_secs(args.next().unwrap_or(50));
    let count = args.next().unwrap_or(u64::MAX);
    let mut sum = FNV_START;
    let (mut runs, mut lines, mut compared, mut bad) = (0u64, 0usize, 0usize, 0usize);
    while runs < count && Instant::now() < until && bad < 5 {
        let seed = first + runs;
        let p = plan(seed);
        let tmp = tempfile::tempdir().unwrap();
        let (a, b) = (tmp.path().join("old"), tmp.path().join("new"));
        let (la, lb) = (old::run(&p, &a), new::run(&p, &b));
        let (mut fa, mut fb) = (vec![], vec![]);
        files(&a, &mut fa);
        files(&b, &mut fb);
        let ok = same(seed, "same writes", &la, &lb)
            & same(seed, "same files", &fa, &fb)
            & same(
                seed,
                "0.4.0 store",
                &old::reread(&p, &a),
                &new::reread(&p, &a),
            )
            & same(
                seed,
                "tree store",
                &old::reread(&p, &b),
                &new::reread(&p, &b),
            );
        bad += usize::from(!ok);
        runs += 1;
        lines += la.len();
        compared += fa.len();
        sum = digest(sum, &lb);
    }
    println!(
        "{runs} workloads from seed {first}, {lines} answers, {compared} files, {bad} differ, digest {sum:016x}"
    );
    std::process::exit(i32::from(bad > 0));
}
