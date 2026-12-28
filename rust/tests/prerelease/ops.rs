//! Store calls as data, what each does to the reference model, and a filter evaluator written
//! from the documentation of [`FilterExpr`], not from its code.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Payload, Result, StoreOptions, UpsertRecord, VerifiedStore, payload,
};

use crate::Rng;
use crate::common::ids::{rid, rids};
use crate::common::model::{DIM, Model, Row, merge, model_hash_at, record, vector};

/// Past the 1024 Main slots below which every checkpoint is full, so checkpoints write chunks.
pub const BASE: usize = 1100;
/// An expiry no clock of these tests reaches.
pub const FAR_MS: u64 = 1 << 50;
/// The field [`write`] filters deletes by.
const DELETE_BY: &str = "o.a";
/// The keys that generated calls write, `k0` to `k11`.
pub const KEYS: usize = 12;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Upsert(BTreeMap<String, Row>),
    /// `replace_documents` of the documents by these rows, each of one of them.
    Replace(Vec<String>, BTreeMap<String, Row>),
    Update(String, usize, Payload),
    UpdateVector(String, usize),
    UpdatePayload(String, Payload),
    Patch(String, Payload),
    Delete(Vec<String>),
    DeleteDoc(String),
    DeleteWhere(FilterExpr),
    Purge,
    Clear,
    /// Upsert rows `f{from}..f{from + n}` in one call.
    Fill(usize, usize),
    CreateIndex(String, FieldIndexType),
    DropIndex(String),
    /// Cluster by a field, indexed as keywords first if it has no index.
    Cluster(Option<String>),
    Checkpoint,
    Compact,
    Flush,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Done,
    Found(bool),
    Count(usize),
}

/// What a store holds: the hash of its visible records, and its payload indexes but for that on
/// [`DELETE_BY`], which the first `delete_by_filter` creates.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Print(pub [u8; 32], Vec<(String, String)>);

/// The reference store.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub rows: Model,
    pub indexes: BTreeMap<String, FieldIndexType>,
    /// The store clock.
    pub now: u64,
}

pub fn filler(i: usize) -> Row {
    Row {
        vec: i,
        sparse: i,
        doc: None,
        payload: payload!({"tag": format!("t{}", i % 4), "n": i}),
    }
}

fn fill(prefix: &str, from: usize, n: usize) -> Model {
    (from..from + n)
        .map(|i| (format!("{prefix}{i}"), filler(i)))
        .collect()
}

fn expiry(p: &Payload) -> Option<u64> {
    p.get("expires_at_ms").and_then(Value::as_u64)
}

impl State {
    /// The first call of a store with rows in Main, and the state it leaves.
    pub fn base() -> (Self, Op) {
        let rows = fill("b", 0, BASE);
        let state = Self {
            rows: rows.clone(),
            ..Self::default()
        };
        (state, Op::Upsert(rows))
    }

    pub fn visible(&self, r: &Row) -> bool {
        expiry(&r.payload).is_none_or(|t| t > self.now)
    }

    fn find(&mut self, id: &str) -> Option<&mut Row> {
        let row = self.rows.get(id).filter(|r| self.visible(r));
        row.is_some().then(|| self.rows.get_mut(id).unwrap())
    }

    fn delete(&mut self, dead: impl Fn(&str, &Row) -> bool) -> Answer {
        let before = self.rows.len();
        self.rows.retain(|id, r| !dead(id, r));
        Answer::Count(before - self.rows.len())
    }

    /// Do `op`, and return what the store call must.
    pub fn apply(&mut self, op: &Op) -> Answer {
        match op {
            Op::Upsert(rows) => self.rows.extend(rows.clone()),
            Op::Replace(docs, rows) => {
                self.delete(|_, r| r.doc.as_ref().is_some_and(|d| docs.contains(d)));
                self.rows.extend(rows.clone());
            }
            Op::Fill(from, n) => self.rows.extend(fill("f", *from, *n)),
            Op::Update(id, vec, payload) => {
                return Answer::Found(
                    self.find(id).map(|r| {
                        r.vec = *vec;
                        r.payload = payload.clone();
                    }) == Some(()),
                );
            }
            Op::UpdateVector(id, vec) => {
                return Answer::Found(self.find(id).map(|r| r.vec = *vec) == Some(()));
            }
            Op::UpdatePayload(id, p) => {
                return Answer::Found(self.find(id).map(|r| r.payload = p.clone()) == Some(()));
            }
            Op::Patch(id, p) => {
                return Answer::Found(
                    self.find(id).map(|r| {
                        let mut m = r.payload.clone().into_map();
                        merge(&mut m, p);
                        r.payload = Payload::from(m);
                    }) == Some(()),
                );
            }
            Op::Delete(ids) => return self.delete(|id, _| ids.iter().any(|i| i == id)),
            Op::DeleteDoc(doc) => return self.delete(|_, r| r.doc.as_ref() == Some(doc)),
            // Deletes also hit rows that have expired and were not purged.
            Op::DeleteWhere(f) => return self.delete(|_, r| matches(f, &r.payload)),
            Op::Purge => {
                let now = self.now;
                return self.delete(|_, r| expiry(&r.payload).is_some_and(|t| t <= now));
            }
            Op::Clear => self.rows.clear(),
            Op::CreateIndex(f, k) => {
                self.indexes.insert(f.clone(), *k);
            }
            Op::DropIndex(f) => return Answer::Found(self.indexes.remove(f).is_some()),
            Op::Cluster(Some(f)) => {
                self.indexes
                    .entry(f.clone())
                    .or_insert(FieldIndexType::Keyword);
            }
            Op::Cluster(None) | Op::Checkpoint | Op::Compact | Op::Flush => {}
        }
        Answer::Done
    }

    pub fn print(&self) -> Print {
        let indexes = self.indexes.iter().map(|(f, k)| (f.clone(), *k));
        Print(model_hash_at(&self.rows, self.now), names(indexes))
    }
}

fn names(indexes: impl Iterator<Item = (String, FieldIndexType)>) -> Vec<(String, String)> {
    indexes
        .filter(|(f, _)| f != DELETE_BY)
        .map(|(f, k)| (f, format!("{k:?}")))
        .collect()
}

pub fn print(s: &VerifiedStore, now: u64) -> Result<Print> {
    let hash = s.state_hash(Some(now))?;
    Ok(Print(hash, names(s.list_payload_indexes().into_iter())))
}

fn records(rows: &Model) -> Vec<UpsertRecord> {
    rows.iter().map(|(id, r)| record(id, r)).collect()
}

/// Make the call.
pub fn run(s: &VerifiedStore, op: &Op) -> Result<Answer> {
    Ok(match op {
        Op::Upsert(rows) => {
            let ids = s.upsert(records(rows))?;
            assert_eq!(ids, rids(rows.keys()), "upsert returns the ids in order");
            Answer::Done
        }
        Op::Fill(from, n) => {
            s.upsert(records(&fill("f", *from, *n)))?;
            Answer::Done
        }
        Op::Replace(docs, rows) => {
            s.replace_documents(docs, records(rows))?;
            Answer::Done
        }
        Op::Update(id, v, p) => Answer::Found(s.update(rid(id), &vector(*v), p.clone())?),
        Op::UpdateVector(id, v) => Answer::Found(s.update_vector(rid(id), &vector(*v))?),
        Op::UpdatePayload(id, p) => Answer::Found(s.update_payload(rid(id), p.clone())?),
        Op::Patch(id, p) => Answer::Found(s.patch_payload(rid(id), p.clone())?),
        Op::Delete(ids) => Answer::Count(s.delete(&rids(ids))?),
        Op::DeleteDoc(d) => Answer::Count(s.delete_by_doc_id(d)?),
        Op::DeleteWhere(f) => Answer::Count(s.delete_by_filter(f)?),
        Op::Purge => Answer::Count(s.purge_expired()?),
        Op::Clear => {
            s.clear()?;
            Answer::Done
        }
        Op::CreateIndex(f, k) => {
            s.create_payload_index(f, *k)?;
            Answer::Done
        }
        Op::DropIndex(f) => Answer::Found(s.drop_payload_index(f)?),
        Op::Cluster(f) => {
            if let Some(f) = f
                && s.list_payload_indexes().iter().all(|(i, _)| i != f)
            {
                s.create_payload_index(f, FieldIndexType::Keyword)?;
            }
            s.cluster_by(f.as_deref())?;
            Answer::Done
        }
        Op::Checkpoint => {
            s.checkpoint()?;
            Answer::Done
        }
        Op::Compact => {
            s.compact()?;
            Answer::Done
        }
        Op::Flush => {
            s.flush()?;
            Answer::Done
        }
    })
}

pub fn options() -> StoreOptions {
    VerifiedStore::options().dim(DIM)
}

fn key(rng: &mut Rng) -> String {
    format!("k{}", rng.below(KEYS))
}

fn doc(rng: &mut Rng) -> String {
    format!("d{}", rng.below(4))
}

/// A payload whose fields take every JSON type an index keys and some that it does not.
pub fn payload(rng: &mut Rng, now: u64) -> Payload {
    let tag = match rng.below(9) {
        0..=3 => json!(format!("t{}", rng.below(4))),
        4 => json!(["t0", "t1"]),
        5 => json!(["t2", 7]),
        6 => json!("2024-01-01T00:00:00Z"),
        7 => Value::Null,
        _ => json!({"t": rng.below(3)}),
    };
    let n = match rng.below(10) {
        0..=3 => json!(rng.below(10) as i64 - 5),
        4 => json!(-0.0),
        5 => json!(2.5),
        6 => json!(u64::MAX - rng.below(2) as u64),
        7 => json!(rng.below(2) == 0),
        8 => json!([3, 3]),
        _ => json!("x"),
    };
    let mut p = payload!({"tag": tag, "n": n, "o": {"a": rng.below(3), "b": [rng.below(3)]}});
    match rng.below(8) {
        0 => drop(p.remove("n")),
        1 => {
            p.insert(
                "when".into(),
                json!(
                    [
                        "2024-01-01T00:00:00+00:00",
                        "2024-01-01T01:00:00+02:00",
                        "2024-02-30",
                        "2023-12-31"
                    ][rng.below(4)]
                ),
            );
        }
        2 => {
            p.insert("expires_at_ms".into(), json!(FAR_MS));
        }
        3 if now > 0 => {
            p.insert("expires_at_ms".into(), json!(now + rng.below(400) as u64));
        }
        _ => {}
    }
    p
}

pub fn row(rng: &mut Rng, now: u64) -> Row {
    Row {
        vec: rng.below(5000),
        sparse: rng.below(60),
        doc: (rng.below(3) > 0).then(|| doc(rng)),
        payload: payload(rng, now),
    }
}

/// A call that writes records.
pub fn write(rng: &mut Rng, now: u64) -> Op {
    let rows = |rng: &mut Rng, n: usize| -> Model {
        (0..1 + rng.below(n))
            .map(|_| (key(rng), row(rng, now)))
            .collect()
    };
    match rng.below(20) {
        0..=5 => Op::Upsert(rows(rng, 5)),
        6 => {
            let docs = vec![doc(rng)];
            let mut new = rows(rng, 3);
            for r in new.values_mut() {
                r.doc = Some(docs[0].clone());
            }
            Op::Replace(docs, new)
        }
        7 => Op::Update(key(rng), rng.below(5000), payload(rng, now)),
        8 | 9 => Op::UpdateVector(key(rng), rng.below(5000)),
        10 | 11 => Op::UpdatePayload(key(rng), payload(rng, now)),
        12 | 13 => Op::Patch(key(rng), payload(rng, now)),
        14..=17 => Op::Delete((0..1 + rng.below(3)).map(|_| key(rng)).collect()),
        18 => Op::DeleteDoc(doc(rng)),
        _ => Op::DeleteWhere(FilterExpr::eq(DELETE_BY, json!(rng.below(3)))),
    }
}

/// Rows that a store in base state holds in Main: a delete or payload change of one goes into the
/// next chunk as a patch.
pub fn patch_main(rng: &mut Rng) -> Op {
    let id = format!("b{}", rng.below(BASE));
    match rng.below(3) {
        0 => Op::Delete(vec![id]),
        1 => Op::UpdatePayload(id, payload!({"tag": "patched", "n": rng.below(100)})),
        _ => Op::UpdateVector(id, rng.below(5000)),
    }
}

fn field<'a>(p: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    p.get(key).or_else(|| {
        let mut path = key.split('.');
        let first = p.get(path.next()?)?;
        path.try_fold(first, |v, k| v.as_object()?.get(k))
    })
}

/// UTC nanoseconds of the forms the generators write: a date, or `YYYY-MM-DDTHH:MM:SS` with `Z`
/// or an offset.
fn instant(s: &str) -> Option<i128> {
    let num = |r: std::ops::Range<usize>| -> Option<i64> {
        let t = s.get(r)?;
        t.bytes().all(|b| b.is_ascii_digit()).then_some(())?;
        t.parse().ok()
    };
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = [
        31,
        28 + i64::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&m) || !(1..=days[m as usize - 1]).contains(&d) {
        return None;
    }
    let before: i64 = days[..m as usize - 1].iter().sum();
    let years = y - 1;
    let epoch = 719_162;
    let day = years * 365 + years / 4 - years / 100 + years / 400 + before + d - 1 - epoch;
    let mut secs = day * 86_400;
    if b.len() > 10 {
        secs += num(11..13)? * 3600 + num(14..16)? * 60 + num(17..19)?;
        secs -= match b.get(19) {
            Some(b'Z') => 0,
            Some(c) => (num(20..22)? * 60 + num(23..25)?) * if *c == b'-' { -60 } else { 60 },
            None => 0,
        };
    }
    Some(i128::from(secs) * 1_000_000_000)
}

fn order(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let int = |n: &serde_json::Number| {
                n.as_i64()
                    .map(i128::from)
                    .or_else(|| n.as_u64().map(i128::from))
            };
            match (int(x), int(y)) {
                (Some(x), Some(y)) => Some(x.cmp(&y)),
                _ => x.as_f64()?.partial_cmp(&y.as_f64()?),
            }
        }
        (Value::String(x), Value::String(y)) => match (instant(x), instant(y)) {
            (Some(x), Some(y)) => Some(x.cmp(&y)),
            _ => Some(x.as_bytes().cmp(y.as_bytes())),
        },
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| equal(x, y))
        }
        (Value::Object(x), Value::Object(y)) => x == y,
        _ => order(a, b) == Some(Ordering::Equal),
    }
}

/// Whether `f` matches `p`, as [`FilterExpr`] documents it.
pub fn matches(f: &FilterExpr, p: &Map<String, Value>) -> bool {
    use FilterExpr as F;
    let json = |v: &ultrafine_vec::FilterValue| v.as_json().expect("a finite operand").clone();
    let cmp = |key: &str, v, want: &[Ordering]| {
        field(p, key)
            .and_then(|x| order(x, &json(v)))
            .is_some_and(|o| want.contains(&o))
    };
    // The value itself or, of an array, one of its elements.
    let elements = |x: &Value, v: &Value| match x {
        Value::Array(xs) => xs.iter().any(|x| equal(x, v)),
        _ => equal(x, v),
    };
    match f {
        F::Eq { key, value } => field(p, key).is_some_and(|x| equal(x, &json(value))),
        F::Ne { key, value } => !field(p, key).is_some_and(|x| equal(x, &json(value))),
        F::Gt { key, value } => cmp(key, value, &[Ordering::Greater]),
        F::Gte { key, value } => cmp(key, value, &[Ordering::Greater, Ordering::Equal]),
        F::Lt { key, value } => cmp(key, value, &[Ordering::Less]),
        F::Lte { key, value } => cmp(key, value, &[Ordering::Less, Ordering::Equal]),
        F::In { key, values } => {
            field(p, key).is_some_and(|x| values.iter().any(|v| elements(x, &json(v))))
        }
        F::Nin { key, values } => {
            !field(p, key).is_some_and(|x| values.iter().any(|v| elements(x, &json(v))))
        }
        F::Contains { key, value } => match (field(p, key), json(value)) {
            (Some(Value::Array(xs)), v) => xs.iter().any(|x| equal(x, &v)),
            (Some(Value::String(s)), Value::String(v)) => s.contains(&v),
            _ => false,
        },
        F::IContains { key, value } => {
            let has = |x: &Value| {
                x.as_str()
                    .is_some_and(|s| s.to_lowercase().contains(&value.to_lowercase()))
            };
            match field(p, key) {
                Some(Value::Array(xs)) => xs.iter().any(has),
                Some(x) => has(x),
                None => false,
            }
        }
        F::Any { key, values } => match field(p, key) {
            Some(Value::Null) | None => false,
            Some(x) => values.iter().any(|v| elements(x, &json(v))),
        },
        F::All { key, values } => match field(p, key) {
            Some(Value::Null) | None => false,
            Some(x) => {
                (x.is_array() || !values.is_empty()) && values.iter().all(|v| elements(x, &json(v)))
            }
        },
        F::IsEmpty { key } => match field(p, key) {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s.is_empty(),
            Some(Value::Array(a)) => a.is_empty(),
            Some(Value::Object(o)) => o.is_empty(),
            Some(_) => false,
        },
        F::Wildcard { .. } => true,
        F::And { filters } => filters.iter().all(|f| matches(f, p)),
        F::Or { filters } => filters.iter().any(|f| matches(f, p)),
        F::Not { filter } => !matches(filter, p),
        f => panic!("a filter this oracle does not know: {f:?}"),
    }
}
