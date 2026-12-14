//! `f32` and `f64` inputs quantize identically: the same values stored or queried through either
//! entry point give the same store (`state_hash`) and the same hits, bit for bit. Python passes
//! `float32` arrays as `f32` and everything else as `f64`; Rig passes `f64`.

use serde_json::json;
use ultrafine_vec::store::{
    Metric, SearchOptions, StoreSearchResult, UpsertRecord, UpsertRecordF64, VerifiedStore,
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
            .map(|(i, v)| UpsertRecord {
                id: Some(format!("d{i:04}")),
                doc_id: Some(format!("doc{}", i / 3)),
                vector: v.clone(),
                payload: json!({"g": i % 10}),
                sparse: None,
            })
            .collect(),
    )
    .unwrap();
    b.upsert_f64(
        docs.iter()
            .enumerate()
            .map(|(i, v)| UpsertRecordF64 {
                id: Some(format!("d{i:04}")),
                doc_id: Some(format!("doc{}", i / 3)),
                vector: wide(v),
                payload: json!({"g": i % 10}),
                sparse: None,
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
        .map(|h| (h.id.clone(), h.score.to_bits(), h.raw_score.to_bits()))
        .collect()
}

#[test]
fn f32_and_f64_entry_points_agree_bit_for_bit() {
    let docs = rows(400, 0x9e37_79b9_7f4a_7c15);
    let queries = rows(16, 0x2545_f491_4f6c_dd1d);
    let (a, b) = stores(&docs);
    assert_eq!(a.state_hash(None).unwrap(), b.state_hash(None).unwrap());

    let opts = SearchOptions {
        k: 10,
        dedup_by_doc_id: true,
        ..SearchOptions::default()
    };
    for q in &queries {
        assert_eq!(
            key(&a.search(q, &opts).unwrap()),
            key(&b.search_f64(&wide(q), &opts).unwrap())
        );
        assert_eq!(
            key(&a.search_mmr(q, 30, 0.5, &opts).unwrap()),
            key(&b.search_mmr_f64(&wide(q), 30, 0.5, &opts).unwrap())
        );
    }
    let wide_queries: Vec<Vec<f64>> = queries.iter().map(|q| wide(q)).collect();
    let batch_a = a.search_batch(&queries, &opts).unwrap();
    let batch_b = b.search_batch_f64(&wide_queries, &opts).unwrap();
    for (ra, rb) in batch_a.iter().zip(&batch_b) {
        assert_eq!(key(ra), key(rb));
    }

    for (i, v) in rows(20, 0x1234_5678_9abc_def1).iter().enumerate() {
        let id = format!("d{:04}", i * 7);
        assert!(a.update(&id, Some(v), None).unwrap());
        assert!(b.update_f64(&id, Some(&wide(v)), None).unwrap());
    }
    assert_eq!(a.state_hash(None).unwrap(), b.state_hash(None).unwrap());
}
