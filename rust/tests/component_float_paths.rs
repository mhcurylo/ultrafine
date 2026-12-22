//! `f32` and `f64` inputs quantize identically: the same values stored or queried through either
//! entry point give the same store (`state_hash`) and the same hits, bit for bit. Python passes
//! `float32` arrays as `f32` and everything else as `f64`; Rig passes `f64`.

use crate::common;
use common::SearchRows;
use common::ids::{IdName, rid};
use common::mmr_of;
use ultrafine_vec::{
    Metric, SearchOptions, StoreSearchResult, UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 768;

/// Deterministic normal-ish rows (sum of uniforms), no RNG dependency.
fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    let mut uniform = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            (0..DIM)
                .map(|_| ((0..4).map(|_| uniform()).sum::<f64>() - 2.0) as f32)
                .collect()
        })
        .collect()
}

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// The same records, one store through the `f32` API and one through the `f64` API.
fn stores(docs: &[Vec<f32>]) -> (VerifiedStore, VerifiedStore) {
    let a = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    let b = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
    a.upsert(
        docs.iter()
            .enumerate()
            .map(|(i, v)| {
                UpsertRecord::new(v.clone())
                    .with_id(rid(format!("d{i:04}")))
                    .with_doc_id(format!("doc{}", i / 3))
                    .with_payload(payload!({"g": i % 10}))
            })
            .collect(),
    )
    .unwrap();
    b.upsert(
        docs.iter()
            .enumerate()
            .map(|(i, v)| {
                UpsertRecord::<f64>::new(wide(v))
                    .with_id(rid(format!("d{i:04}")))
                    .with_doc_id(format!("doc{}", i / 3))
                    .with_payload(payload!({"g": i % 10}))
            })
            .collect(),
    )
    .unwrap();
    (a, b)
}

/// Ids, score bits and raw-score bits: what "the same answer" means.
fn key(r: &StoreSearchResult) -> Vec<(String, u64, u64)> {
    r.hits
        .iter()
        .map(|h| (h.id.name(), h.score.to_bits(), h.raw_score.to_bits()))
        .collect()
}

#[test]
fn f32_and_f64_entry_points_agree_bit_for_bit() {
    let docs = rows(400, 0x9e37_79b9_7f4a_7c15);
    let queries = rows(16, 0x2545_f491_4f6c_dd1d);
    let (a, b) = stores(&docs);
    assert_eq!(a.state_hash(None).unwrap(), b.state_hash(None).unwrap());

    let opts = SearchOptions::default()
        .with_k(10)
        .with_dedup_by_doc_id(true);
    for q in &queries {
        assert_eq!(
            key(&a.search(q, &opts).unwrap()),
            key(&b.search(&wide(q), &opts).unwrap())
        );
        assert_eq!(
            key(&a.search_mmr(q, &mmr_of(&opts, 30, 0.5)).unwrap()),
            key(&b.search_mmr(&wide(q), &mmr_of(&opts, 30, 0.5)).unwrap())
        );
    }
    let wide_queries: Vec<Vec<f64>> = queries.iter().map(|q| wide(q)).collect();
    let batch_a = a.search_rows(&queries, &opts).unwrap();
    let batch_b = b.search_rows(&wide_queries, &opts).unwrap();
    for (ra, rb) in batch_a.iter().zip(&batch_b) {
        assert_eq!(key(ra), key(rb));
    }

    for (i, v) in rows(20, 0x1234_5678_9abc_def1).iter().enumerate() {
        let id = format!("d{:04}", i * 7);
        assert!(a.update_vector(rid(&id), v).unwrap());
        assert!(b.update_vector(rid(&id), &wide(v)).unwrap());
    }
    assert_eq!(a.state_hash(None).unwrap(), b.state_hash(None).unwrap());
}
