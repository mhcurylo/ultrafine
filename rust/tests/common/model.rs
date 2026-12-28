//! The reference model of a store: its rows in id order, and the records they stand for.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use ultrafine_vec::{Payload, SparseVector, UpsertRecord, VerifiedStore};

use super::ids::rid;

pub const DIM: usize = 8;

/// Seeds below 23 give vectors on a small grid, larger ones move the first coordinate: two seeds
/// give two vectors.
pub fn vector(seed: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..DIM)
        .map(|d| ((seed * 31 + d * 7) % 23) as f32 - 11.5)
        .collect();
    v[0] += (seed / 23) as f32 * 0.25;
    v
}

/// The sparse part of one seed in three.
pub fn sparse(seed: usize) -> Option<SparseVector> {
    seed.is_multiple_of(3).then(|| {
        let terms = vec![(seed % 9) as u32, 20 + (seed % 4) as u32];
        SparseVector::new(terms, vec![3 + (seed % 5) as u16, 4]).unwrap()
    })
}

/// A record by the seeds of its vector and sparse part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub vec: usize,
    pub sparse: usize,
    pub doc: Option<String>,
    pub payload: Payload,
}

pub type Model = BTreeMap<String, Row>;

pub fn record(id: &str, row: &Row) -> UpsertRecord {
    let mut r = UpsertRecord::new(vector(row.vec))
        .with_id(rid(id))
        .with_payload(row.payload.clone())
        .with_sparse(sparse(row.sparse));
    r.doc_id.clone_from(&row.doc);
    r
}

/// What `patch_payload` documents: keys are set, and objects on both sides are merged.
pub fn merge(dst: &mut Map<String, Value>, patch: &Map<String, Value>) {
    for (k, v) in patch {
        match (dst.get_mut(k), v) {
            (Some(Value::Object(d)), Value::Object(p)) => merge(d, p),
            _ => {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
}

/// The hash, at time `now`, of a store that only ever received the model's rows, in id order.
pub fn model_hash_at(model: &Model, now: u64) -> [u8; 32] {
    let s = VerifiedStore::options().dim(DIM).in_memory().unwrap();
    s.upsert(model.iter().map(|(id, r)| record(id, r)).collect())
        .unwrap();
    s.state_hash(Some(now)).unwrap()
}

pub fn model_hash(model: &Model) -> [u8; 32] {
    model_hash_at(model, 0)
}

pub fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let to = dst.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to);
        } else {
            fs::copy(e.path(), &to).unwrap();
        }
    }
}

/// The non-empty files under `dir`, relative to it and sorted.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                walk(root, &e.path(), out);
            } else if e.metadata().unwrap().len() > 0 {
                out.push(e.path().strip_prefix(root).unwrap().to_path_buf());
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}
