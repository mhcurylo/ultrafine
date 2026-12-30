//! A segmented search over parts must equal one index over every row (indices and scores).

use std::num::NonZeroUsize;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::engine::search_segments_f32;

fn rows(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n * dim)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn check(dim: usize, sizes: &[usize], nq: usize, k: usize, threads: Option<NonZeroUsize>) {
    let n: usize = sizes.iter().sum();
    let mut docs = rows(n, dim, 7);
    // Duplicate rows across parts: equal keys must order by global doc.
    if n > 40 {
        let src = docs[3 * dim..4 * dim].to_vec();
        for d in [n - 1, n / 2, 20] {
            docs[d * dim..(d + 1) * dim].copy_from_slice(&src);
        }
    }
    let full = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let mut parts = Vec::new();
    let mut at = 0;
    for &len in sizes {
        parts.push(
            VerifiedIndex::from_f32_in_memory(dim, &docs[at * dim..(at + len) * dim]).unwrap(),
        );
        at += len;
    }
    let refs: Vec<&VerifiedIndex> = parts.iter().collect();
    let mut queries = rows(nq, dim, 99);
    queries[..dim].copy_from_slice(&docs[3 * dim..4 * dim]);
    let keep = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61 < 3;
    let allowed: Vec<usize> = (0..n).filter(|&i| keep(i)).collect();
    let mut local: Vec<Vec<usize>> = Vec::new();
    let mut base = 0;
    for &len in sizes {
        local.push(
            allowed
                .iter()
                .filter(|&&i| i >= base && i < base + len)
                .map(|&i| i - base)
                .collect(),
        );
        base += len;
    }
    let local_refs: Vec<&[usize]> = local.iter().map(Vec::as_slice).collect();
    for filtered in [false, true] {
        let got = search_segments_f32(
            &refs,
            filtered.then_some(&local_refs[..]),
            &queries,
            k,
            threads,
        )
        .unwrap();
        let want = if filtered {
            full.search_batch_filtered_f32(&queries, &allowed, k, threads)
        } else {
            full.search_batch_f32(&queries, k, threads)
        }
        .unwrap();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(
                g.indices, w.indices,
                "sizes {sizes:?} filtered {filtered} k {k}"
            );
            assert_eq!(g.raw_scores_i64, w.raw_scores_i64);
            assert_eq!(g.cert.total_docs, w.cert.total_docs);
        }
    }
}

#[test]
fn segments_match_one_index() {
    let t4 = NonZeroUsize::new(4);
    for threads in [None, NonZeroUsize::new(1), t4] {
        for nq in [1, 3, 20] {
            for k in [1, 10, 100] {
                check(40, &[300, 17, 64], nq, k, threads);
            }
        }
    }
    // Parallel scan (above the inline threshold) with a small tail part, and a large batch.
    check(64, &[20_000, 4096, 130], 1, 10, t4);
    check(64, &[20_000, 4096, 130], 9, 10, t4);
    check(64, &[9000, 50], 40, 5, t4);
    // Empty parts and k beyond the candidate count.
    check(32, &[0, 30, 0], 2, 50, t4);
}

#[test]
fn segments_reject_bad_input() {
    let a = VerifiedIndex::from_f32_in_memory(8, &rows(4, 8, 1)).unwrap();
    let b = VerifiedIndex::from_f32_in_memory(16, &rows(4, 16, 1)).unwrap();
    let q = rows(1, 8, 2);
    assert!(search_segments_f32(&[], None, &q, 1, None).is_err());
    assert!(search_segments_f32(&[&a, &b], None, &q, 1, None).is_err());
    assert!(search_segments_f32(&[&a, &a], Some(&[&[0][..]]), &q, 1, None).is_err());
    assert!(search_segments_f32(&[&a], Some(&[&[9][..]]), &q, 1, None).is_err());
    assert!(search_segments_f32(&[&a], None, &q[..3], 1, None).is_err());
}

/// `k = 0`, and a filter that keeps no row, answer as one index does: no hits, and the
/// certificate counts what was eligible.
#[test]
fn segments_empty_answers_match_one_index() {
    let docs = rows(50, 16, 3);
    let full = VerifiedIndex::from_f32_in_memory(16, &docs).unwrap();
    let a = VerifiedIndex::from_f32_in_memory(16, &docs[..30 * 16]).unwrap();
    let b = VerifiedIndex::from_f32_in_memory(16, &docs[30 * 16..]).unwrap();
    let q = rows(2, 16, 4);
    let none: [&[usize]; 2] = [&[], &[]];
    for (allowed, k) in [(None, 0), (Some(&none[..]), 5), (Some(&none[..]), 0)] {
        let got = search_segments_f32(&[&a, &b], allowed, &q, k, None).unwrap();
        let want = match allowed {
            Some(_) => full.search_batch_filtered_f32(&q, &[], k, None),
            None => full.search_batch_f32(&q, k, None),
        }
        .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!(g.indices.is_empty() && w.indices.is_empty());
            assert_eq!(g.cert.total_docs, w.cert.total_docs, "k {k}");
            assert_eq!(g.cert.pruned_count, w.cert.pruned_count, "k {k}");
            assert_eq!(g.cert.k, w.cert.k);
        }
    }
}

/// Parallel batched scan over Main + uncompacted Delta parts (`base > 0` in `ScanMask::Bitmap`)
/// with a scattered filter matches single-query search bit-for-bit across all queries.
#[test]
fn store_batch_scattered_filter_across_parts_matches_single() {
    use ultrafine_vec::{
        FieldIndexType, FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedStore, payload,
    };

    let dim = 32;
    let main_n = 10_000usize;
    let delta_n = 2_000usize;
    let all_vecs = rows(main_n + delta_n, dim, 123);
    let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
    store
        .create_payload_index("g", FieldIndexType::Integer)
        .unwrap();
    let make = |range: std::ops::Range<usize>| -> Vec<UpsertRecord> {
        range
            .map(|i| {
                let g = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % 4;
                UpsertRecord::new(all_vecs[i * dim..(i + 1) * dim].to_vec())
                    .with_id(i as u64)
                    .with_payload(payload!({ "g": g as i64 }))
            })
            .collect()
    };
    store.upsert(make(0..main_n)).unwrap();
    store.compact().unwrap();
    // Leave Delta uncompacted so the batch scan crosses Main (base=0) and Delta (base=main_n).
    store.upsert(make(main_n..main_n + delta_n)).unwrap();

    let qs = rows(10, dim, 456);
    let opts = SearchOptions::default()
        .with_k(10)
        .with_filter(FilterExpr::lt("g", 2i64))
        .with_threads(NonZeroUsize::new(4));
    let batch = store.search_batch(&qs, dim, &opts).unwrap();
    for (qi, b) in batch.iter().enumerate() {
        let single = store.search(&qs[qi * dim..(qi + 1) * dim], &opts).unwrap();
        assert_eq!(b.hits, single.hits, "query {qi}");
        assert_eq!(b.cert, single.cert, "query {qi}");
    }
}
