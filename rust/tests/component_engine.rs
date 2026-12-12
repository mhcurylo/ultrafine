//! Component tests for `VerifiedIndex` across arbitrary dims, Rayon thresholds, mmap vs memory,
//! MMR, `f64` inputs, typed errors, and concurrent multi-threaded reads.

use std::collections::HashSet;
use std::path::PathBuf;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded, Metric,
    SearchOptions, UltrafineError, UpsertRecord, VerifiedIndex, VerifiedStore, BLOCK_SIZE, S_REF,
};

fn load_f32_fixture(filename: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(filename);
    let bytes = std::fs::read(&path).expect("fixture binary must exist");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn gen_unit_f32(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let mut sq = 0.0f64;
        for j in 0..dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0;
            let v = if j % 47 == 0 { u * 4.0 } else { u };
            out[i * dim + j] = v as f32;
            sq += v * v;
        }
        let norm = sq.sqrt() as f32;
        for j in 0..dim {
            out[i * dim + j] /= norm;
        }
    }
    out
}

#[test]
fn component_scifact_mini_exact_and_mmr() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let dim = 384usize;
    let n_docs = 64usize;
    let n_queries = 8usize;

    let tmp = TempDir::new().unwrap();
    let mmap_path = tmp.path().join("exact_scifact.bin");

    let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let idx_mmap = VerifiedIndex::from_f32_mmap(dim, &docs, &mmap_path).unwrap();
    assert_eq!(idx_mem.dim(), dim);
    assert_eq!(idx_mem.padded_dim(), 384);
    assert_eq!(idx_mem.len(), n_docs);
    assert!(!idx_mem.is_empty());
    assert!(!idx_mem.is_mmap_backed());
    assert!(idx_mmap.is_mmap_backed());
    assert_eq!(
        idx_mmap.quantized_ram_bytes(),
        n_docs * (384 + 12 * 4 + 8 + 8)
    );
    assert_eq!(idx_mmap.exact_store_bytes(), n_docs * 384 * 2);

    // f64 index parity
    let docs_f64: Vec<f64> = docs.iter().map(|&x| x as f64).collect();
    let idx_f64 = VerifiedIndex::from_f64_in_memory(dim, &docs_f64).unwrap();

    for qi in 0..n_queries {
        let q = &queries[qi * dim..(qi + 1) * dim];
        let q_f64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
        let mut q_i16 = vec![0i16; dim];
        quantize_f32_to_i16(q, &mut q_i16).unwrap();

        for &k in &[0usize, 1, 5, 10, 100] {
            let gt = idx_mem.exact_brute_force_i16(&q_i16, k).unwrap();
            let gt_set: HashSet<usize> = gt.iter().map(|&(i, _)| i).collect();

            for (ordered, parallel) in [(false, false), (true, false), (true, true)] {
                let r_mem = idx_mem.search_f32(q, k, ordered, parallel).unwrap();
                let r_mmap = idx_mmap.search_f32(q, k, ordered, parallel).unwrap();
                let r_f64 = idx_f64.search_f64(&q_f64, k, ordered, parallel).unwrap();
                assert_eq!(r_mem.indices, r_mmap.indices);
                assert_eq!(r_mem.indices, r_f64.indices);
                assert_eq!(r_mem.cert, r_mmap.cert);
                let pred_set: HashSet<usize> = r_mem.indices.iter().copied().collect();
                assert_eq!(pred_set, gt_set);
                if ordered {
                    let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();
                    let gt_raw: Vec<i64> = gt.iter().map(|&(_, s)| s).collect();
                    assert_eq!(r_mem.indices, gt_ids);
                    assert_eq!(r_mem.raw_scores_i64, gt_raw);
                }
            }
        }

        // MMR test (ordered diverse subset)
        let mmr_0 = idx_mem.search_mmr_f32(q, None, 0, 10, 0.5, false).unwrap();
        assert!(mmr_0.indices.is_empty());
        let mmr_5 = idx_mem.search_mmr_f32(q, None, 5, 20, 0.5, false).unwrap();
        assert_eq!(mmr_5.indices.len(), 5);
        assert_eq!(
            mmr_5.indices.iter().copied().collect::<HashSet<_>>().len(),
            5
        );
        let mmr_f64 = idx_f64
            .search_mmr_f64(&q_f64, Some(&[0, 2, 4, 6, 8, 10]), 3, 6, 0.7, false)
            .unwrap();
        assert_eq!(mmr_f64.indices.len(), 3);
        let top1 = idx_mem.search_f32(q, 1, true, false).unwrap();
        assert_eq!(mmr_5.indices[0], top1.indices[0]);
    }
}

#[test]
fn component_arbitrary_dims_and_i16_construction() {
    for &dim in &[1usize, 6, 31, 32, 33, 64, 384, 768] {
        let n_docs = 40;
        let docs = gen_unit_f32(n_docs, dim, 100 + dim as u64);
        let queries = gen_unit_f32(4, dim, 500 + dim as u64);

        let tmp = TempDir::new().unwrap();
        let mmap_path = tmp.path().join(format!("exact_{dim}.bin"));

        let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let idx_mmap = VerifiedIndex::from_f32_mmap(dim, &docs, &mmap_path).unwrap();
        assert_eq!(idx_mem.dim(), dim);
        assert_eq!(idx_mem.padded_dim(), dim.next_multiple_of(BLOCK_SIZE));

        let mut raw_i16 = vec![0i16; docs.len()];
        quantize_f32_to_i16(&docs, &mut raw_i16).unwrap();
        let idx_i16 = VerifiedIndex::from_i16_in_memory(dim, raw_i16).unwrap();

        for qi in 0..4 {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let mut q_i16 = vec![0i16; dim];
            quantize_f32_to_i16(q, &mut q_i16).unwrap();
            let gt = idx_mem.exact_brute_force_i16(&q_i16, 5).unwrap();
            let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();

            for idx in [&idx_mem, &idx_mmap, &idx_i16] {
                let r = idx.search_f32(q, 5, true, false).unwrap();
                assert_eq!(r.indices, gt_ids, "dim={dim} q={qi}");
            }
        }
    }
}

#[test]
fn component_rayon_threshold_and_filtered_scans() {
    let dim = 64usize;
    for &n_docs in &[0usize, 1, 3, 8191, 8192, 8193] {
        let docs = gen_unit_f32(n_docs, dim, 700 + n_docs as u64);
        let q = gen_unit_f32(1, dim, 999);
        let tmp = TempDir::new().unwrap();
        let mmap_path = tmp.path().join("exact.bin");

        let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let idx_mmap = VerifiedIndex::from_f32_mmap(dim, &docs, &mmap_path).unwrap();

        let mut q_i16 = vec![0i16; dim];
        quantize_f32_to_i16(&q, &mut q_i16).unwrap();
        let gt = idx_mem.exact_brute_force_i16(&q_i16, 10).unwrap();
        let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();

        for (ordered, parallel) in [(false, false), (true, false), (true, true)] {
            let r_mem = idx_mem.search_f32(&q, 10, ordered, parallel).unwrap();
            let r_mmap = idx_mmap.search_f32(&q, 10, ordered, parallel).unwrap();
            assert_eq!(r_mem.indices, r_mmap.indices);
            if ordered {
                assert_eq!(r_mem.indices, gt_ids);
            } else {
                let s_pred: HashSet<_> = r_mem.indices.iter().copied().collect();
                let s_gt: HashSet<_> = gt_ids.iter().copied().collect();
                assert_eq!(s_pred, s_gt);
            }
        }

        if n_docs >= 10 {
            let subset: Vec<usize> = (0..n_docs).step_by(3).collect();
            let mut mask = vec![false; n_docs];
            for &id in &subset {
                mask[id] = true;
            }
            let rf = idx_mmap
                .search_filtered_f32(&q, &subset, 5, true, true)
                .unwrap();
            let rm = idx_mmap
                .search_filtered_mask_f32(&q, &mask, 5, true, true)
                .unwrap();
            assert_eq!(rf.indices, rm.indices);
            assert_eq!(rf.cert, rm.cert);

            let q_f64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
            let rf64 = idx_mem
                .search_filtered_f64(&q_f64, &subset, 5, true, false)
                .unwrap();
            assert_eq!(rf.indices, rf64.indices);
        }
    }
}

#[test]
fn component_error_variants_and_zero_vectors() {
    assert!(matches!(
        VerifiedIndex::empty(0),
        Err(UltrafineError::InvalidDim { dim: 0 })
    ));
    assert!(matches!(
        VerifiedIndex::from_i16_in_memory(6, vec![0i16; 7]),
        Err(UltrafineError::BufferLengthMismatch { len: 7, dim: 6 })
    ));
    assert!(matches!(
        VerifiedIndex::from_f32_in_memory(6, &[0.0f32; 5]),
        Err(UltrafineError::BufferLengthMismatch { len: 5, dim: 6 })
    ));
    assert!(matches!(
        VerifiedIndex::from_f64_in_memory(6, &[0.0f64; 5]),
        Err(UltrafineError::BufferLengthMismatch { len: 5, dim: 6 })
    ));
    let tmp = TempDir::new().unwrap();
    assert!(matches!(
        VerifiedIndex::from_f32_mmap(6, &[0.0f32; 5], &tmp.path().join("x.bin")),
        Err(UltrafineError::BufferLengthMismatch { len: 5, dim: 6 })
    ));

    // NaN / +Inf / -Inf rejected on build and search
    assert!(matches!(
        VerifiedIndex::from_f32_in_memory(4, &[1.0, f32::NAN, 0.0, 0.0]),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        VerifiedIndex::from_f64_in_memory(4, &[1.0, 0.0, f64::INFINITY, 0.0]),
        Err(UltrafineError::NonFiniteVector { index: 2 })
    ));

    // All-zero vectors are valid and yield exact 0 scores
    let docs = vec![0.0f32; 4 * 6];
    let idx = VerifiedIndex::from_f32_in_memory(6, &docs).unwrap();
    let res = idx.search_f32(&[0.0f32; 6], 3, true, false).unwrap();
    assert_eq!(res.indices, vec![0, 1, 2]);
    assert_eq!(res.raw_scores_i64, vec![0, 0, 0]);
    assert_eq!(res.scores, vec![0.0, 0.0, 0.0]);

    // Dim mismatch, OOB allowed_ids, duplicate allowed_ids, mask mismatch, invalid lambda
    assert!(matches!(
        idx.search_f32(&[1.0f32; 5], 2, true, false),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_f64(&[1.0f64; 5], 2, true, false),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_i16(&[1i16; 5], 2, true, false),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_f32(
            &[1.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0],
            2,
            true,
            false
        ),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[4], 2, true, false),
        Err(UltrafineError::OutOfBoundsId { id: 4, n_docs: 4 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[1, 2, 1], 2, true, false),
        Err(UltrafineError::DuplicateAllowedId { id: 1 })
    ));
    // Sorted inputs take the no-bitmap fast path only when strictly increasing and in range.
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[0, 2, 4], 2, true, false),
        Err(UltrafineError::OutOfBoundsId { id: 4, n_docs: 4 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[0, 2, 2, 3], 2, true, false),
        Err(UltrafineError::DuplicateAllowedId { id: 2 })
    ));
    let sorted = idx
        .search_filtered_f32(&[1.0; 6], &[0, 2, 3], 2, true, false)
        .unwrap();
    let unsorted = idx
        .search_filtered_f32(&[1.0; 6], &[3, 0, 2], 2, true, false)
        .unwrap();
    let mut a = sorted.indices.clone();
    let mut b = unsorted.indices.clone();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    assert!(matches!(
        idx.search_filtered_mask_f32(&[1.0; 6], &[true, false], 2, true, false),
        Err(UltrafineError::MaskLengthMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        idx.search_mmr_f32(&[1.0; 6], None, 2, 4, 1.5, false),
        Err(UltrafineError::InvalidParameter(_))
    ));
    let mut small = [0i16; 3];
    assert!(matches!(
        quantize_f32_to_i16(&[0.0; 4], &mut small),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(matches!(
        quantize_f32_to_i16_padded(&[0.0; 4], &mut small),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(matches!(
        quantize_f64_to_i16_padded(&[0.0; 4], &mut small),
        Err(UltrafineError::DimMismatch {
            expected: 4,
            got: 3
        })
    ));
    let mut exact4 = [0i16; 4];
    assert!(matches!(
        quantize_f32_to_i16_padded(&[0.0, f32::NAN, 0.0, 0.0], &mut exact4),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        quantize_f64_to_i16_padded(&[0.0, 0.0, f64::NEG_INFINITY, 0.0], &mut exact4),
        Err(UltrafineError::NonFiniteVector { index: 2 })
    ));
    assert!(matches!(
        idx.tracked_scores_i16(&[0i16; 3]),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 3
        })
    ));
    assert!(matches!(
        idx.tracked_scores_filtered_i16(&[0i16; 6], &[99]),
        Err(UltrafineError::OutOfBoundsId { id: 99, n_docs: 4 })
    ));
    assert!(matches!(
        idx.exact_brute_force_filtered_i16(&[0i16; 6], &[0, 0], 1),
        Err(UltrafineError::DuplicateAllowedId { id: 0 })
    ));
    assert_eq!(S_REF, 32767);
}

#[test]
fn component_multithread_concurrent_reads() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_mmap(384, &docs, &tmp.path().join("mt.bin")).unwrap();

    let expected: Vec<Vec<usize>> = (0..8)
        .map(|qi| {
            idx.search_f32(&queries[qi * 384..(qi + 1) * 384], 5, true, false)
                .unwrap()
                .indices
        })
        .collect();

    std::thread::scope(|s| {
        for t in 0..8 {
            let idx_ref = &idx;
            let q_ref = &queries;
            let exp_ref = &expected;
            s.spawn(move || {
                for round in 0..10 {
                    let qi = (t + round) % 8;
                    let r = idx_ref
                        .search_f32(&q_ref[qi * 384..(qi + 1) * 384], 5, true, false)
                        .unwrap();
                    assert_eq!(r.indices, exp_ref[qi]);
                }
            });
        }
    });
}

#[test]
fn component_engine_boundary_branches_and_exact_store_bytes() {
    use ultrafine_vec::engine::certify_topk_scores;

    // 1. certify_topk_scores(0, ..) and empty scores
    let p_zero_k = certify_topk_scores(0, &[(100, 5)]);
    assert_eq!(p_zero_k.pruned_count, 1);
    assert!(p_zero_k.sure_winners.is_empty());
    let p_empty = certify_topk_scores(5, &[]);
    assert_eq!(p_empty.pruned_count, 0);

    // 2. from_f32_mmap creating nested parent directories for n_docs == 0 and n_docs > 0
    let tmp = TempDir::new().unwrap();
    let empty_nested = tmp.path().join("nested_empty/sub/exact.bin");
    let empty_idx = VerifiedIndex::from_f32_mmap(6, &[], &empty_nested).unwrap();
    assert_eq!(empty_idx.exact_store_bytes(), 0);
    assert!(!empty_idx.is_mmap_backed());

    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let full_nested = tmp.path().join("nested_full/sub/exact.bin");
    let mmap_idx = VerifiedIndex::from_f32_mmap(384, &docs, &full_nested).unwrap();
    assert_eq!(mmap_idx.exact_store_bytes(), 64 * 384 * 2);
    assert!(mmap_idx.is_mmap_backed());

    let mem_idx = VerifiedIndex::from_f32_in_memory(384, &docs).unwrap();
    assert_eq!(mem_idx.exact_store_bytes(), 64 * 384 * 2);

    // 3. search_i16 direct call
    let mut q_i16 = [0i16; 384];
    quantize_f32_to_i16(&queries[..384], &mut q_i16).unwrap();
    let r_i16 = mem_idx.search_i16(&q_i16, 5, true, false).unwrap();
    let r_f32 = mem_idx.search_f32(&queries[..384], 5, true, false).unwrap();
    assert_eq!(r_i16.indices, r_f32.indices);

    // 4. Parallel search with k >= m (hits m <= eff_k -> min_lo - 1 branch)
    let large = gen_unit_f32(8192, 32, 77);
    let large_idx = VerifiedIndex::from_f32_in_memory(32, &large).unwrap();
    let res_all = large_idx
        .search_f32(&large[..32], 9000, false, true)
        .unwrap();
    assert_eq!(res_all.indices.len(), 8192);

    // 5. MMR with an all-zero vector in the corpus (denom == 0.0 branch)
    let mut with_zero = vec![0.0f32; 3 * 32];
    with_zero[0] = 1.0;
    with_zero[32] = 0.8;
    with_zero[33] = 0.6;
    // row 2 stays all zeros
    let z_idx = VerifiedIndex::from_f32_in_memory(32, &with_zero).unwrap();
    let mmr = z_idx
        .search_mmr_f32(&with_zero[..32], None, 3, 3, 0.5, false)
        .unwrap();
    assert_eq!(mmr.indices.len(), 3);
}

fn build_bimodal_stage15_corpus(n_docs: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(dim >= 64);
    let mut q = vec![0.0f32; dim];
    for (j, x) in q.iter_mut().take(32).enumerate() {
        *x = ((j % 7) + 1) as f32 / 10.0 * if j % 2 == 0 { 1.0 } else { -0.7 };
    }
    let q_norm = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    for x in &mut q {
        *x /= q_norm;
    }

    let mut docs = vec![0.0f32; n_docs * dim];
    for i in 0..n_docs {
        let row = &mut docs[i * dim..(i + 1) * dim];
        if i < 3 {
            row.copy_from_slice(&q);
        } else {
            let jitter = ((i % 13) as f32 - 6.0) * 1e-4;
            for (slot, &qv) in row[..32].iter_mut().zip(&q[..32]) {
                *slot = (0.5 + jitter) * qv;
            }
            let mut orth_norm_sq = 0.0f32;
            for (j, slot) in row.iter_mut().enumerate().skip(32) {
                let v = (((j + i) % 11) + 1) as f32 / 12.0 * if j % 2 == 0 { 1.0 } else { -1.0 };
                *slot = v;
                orth_norm_sq += v * v;
            }
            let target_orth = (1.0 - (0.5 + jitter) * (0.5 + jitter)).sqrt();
            let scale = target_orth / orth_norm_sq.sqrt();
            for v in &mut row[32..dim] {
                *v *= scale;
            }
        }
    }
    (q, docs)
}

#[test]
fn component_stage15_mixed_sure_winners_and_wide_boundary_index() {
    let dim = 64usize;
    let n_docs = 120usize;
    let (q, docs) = build_bimodal_stage15_corpus(n_docs, dim);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();

    for ordered in [false, true] {
        let res = idx.search_f32(&q, 10, ordered, false).unwrap();
        assert_eq!(res.indices.len(), 10);
        assert!(
            res.cert.sure_winners_count >= 3,
            "expected >= 3 sure winners alongside wide boundary, got cert={:?}",
            res.cert
        );
        assert_eq!(
            res.cert.sure_winners_count + res.cert.boundary_rescore_count + res.cert.pruned_count,
            n_docs
        );
        let top_set: HashSet<usize> = res.indices.iter().copied().collect();
        assert!(top_set.contains(&0) && top_set.contains(&1) && top_set.contains(&2));

        let mut q_i16 = vec![0i16; dim];
        quantize_f32_to_i16(&q, &mut q_i16).unwrap();
        let gt = idx.exact_brute_force_i16(&q_i16, 10).unwrap();
        let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();
        let gt_scores: Vec<i64> = gt.iter().map(|&(_, s)| s).collect();
        if ordered {
            assert_eq!(res.indices, gt_ids);
            assert_eq!(res.raw_scores_i64, gt_scores);
        } else {
            let gt_set: HashSet<usize> = gt_ids.into_iter().collect();
            assert_eq!(top_set, gt_set);
        }
    }
}

#[test]
fn component_stage15_mixed_sure_winners_and_wide_boundary_store_metrics() {
    let dim = 64usize;
    let n_docs = 120usize;
    let (q, docs) = build_bimodal_stage15_corpus(n_docs, dim);

    for metric in [Metric::Dot, Metric::L2] {
        let store =
            VerifiedStore::new("stage15_bimodal", Some(dim), metric, None, false, false).unwrap();
        let recs: Vec<UpsertRecord> = (0..n_docs)
            .map(|i| UpsertRecord {
                id: Some(format!("d{i}")),
                doc_id: None,
                vector: docs[i * dim..(i + 1) * dim].to_vec(),
                payload: json!({}),
                sparse: None,
            })
            .collect();
        store.upsert(recs).unwrap();

        for ordered in [false, true] {
            let res = store
                .search(
                    &q,
                    &SearchOptions {
                        k: 10,
                        ordered,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(res.hits.len(), 10);
            assert!(
                res.cert.sure_winners_count >= 3,
                "metric={metric:?} expected >= 3 sure winners alongside wide boundary, got cert={:?}",
                res.cert
            );
            assert_eq!(
                res.cert.sure_winners_count
                    + res.cert.boundary_rescore_count
                    + res.cert.pruned_count,
                n_docs
            );
            let ids: HashSet<&str> = res.hits.iter().map(|h| h.id.as_str()).collect();
            assert!(ids.contains("d0") && ids.contains("d1") && ids.contains("d2"));
        }
    }
}

#[test]
fn search_f32_timed_matches_search_and_reports_passes() {
    let dim = 96;
    let docs = gen_unit_f32(20_000, dim, 7);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let qs = gen_unit_f32(4, dim, 99);
    for q in qs.chunks(dim) {
        for (ordered, parallel) in [(true, true), (false, false)] {
            let plain = idx.search_f32(q, 10, ordered, parallel).unwrap();
            let (res, t) = idx.search_f32_timed(q, 10, ordered, parallel).unwrap();
            assert_eq!(res.indices, plain.indices);
            assert_eq!(res.raw_scores_i64, plain.raw_scores_i64);
            assert_eq!(
                res.cert.exact_reads_performed,
                plain.cert.exact_reads_performed
            );
            assert!(t.scan_ns > 0);
            assert!(t.prepare_ns + t.scan_ns + t.refine_ns + t.exact_ns <= t.total_ns);
        }
    }
    // k = 0 returns before any pass: only the total is set.
    let (res, t) = idx.search_f32_timed(&qs[..dim], 0, true, true).unwrap();
    assert!(res.indices.is_empty() && t.scan_ns == 0 && t.exact_ns == 0);
    assert!(idx.search_f32_timed(&qs[..3], 10, true, true).is_err());
}

#[test]
fn mmap_many_survivor_query_hints_in_windows_and_stays_exact() {
    // 3000 near-duplicates: (almost) every doc survives pass 1, so the exact pass spans many
    // 256-row prefetch windows over contiguous rows (coalesced hints).
    let dim = 64;
    let base = gen_unit_f32(1, dim, 5);
    let mut docs = Vec::with_capacity(3000 * dim);
    for i in 0..3000 {
        for (j, &x) in base.iter().enumerate() {
            docs.push(if j == i % dim { x + 1e-4 } else { x });
        }
    }
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("x.bin")).unwrap();
    let mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    for ordered in [true, false] {
        let a = idx.search_f32(&base, 10, ordered, false).unwrap();
        let b = mem.search_f32(&base, 10, ordered, false).unwrap();
        assert!(
            a.cert.exact_reads_performed > 600,
            "{}",
            a.cert.exact_reads_performed
        );
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.raw_scores_i64, b.raw_scores_i64);
    }
}

/// Step 7: `search_batch_*` must equal per-query `search_*` bit-for-bit (ids, score bits, raw
/// scores, certificate) for every batch size, ordered/unordered, serial/parallel, filtered or not.
/// Split into independent tests by batch size so nextest runs them in parallel (the single test
/// was the CI long pole under coverage); together they cover exactly the original cases.
const PARITY_DIM: usize = 200; // padded to 224: not a multiple of the 768-d fast path
const PARITY_N: usize = 12_000; // above the 8192-doc parallel threshold, ragged final tile

fn parity_index() -> VerifiedIndex {
    VerifiedIndex::from_f32_in_memory(PARITY_DIM, &gen_unit_f32(PARITY_N, PARITY_DIM, 41)).unwrap()
}

fn check_batch_parity(idx: &VerifiedIndex, queries: &[f32], d: usize, k: usize) {
    let n = PARITY_N;
    // Filters: dense below the 8192 parallel threshold, dense above it (parallel chunks), sparse
    // (sub-stripe / lone-doc gathers), and clustered runs (whole tiles next to partial ones).
    let filters: Vec<Vec<usize>> = vec![
        (0..n).filter(|i| i % 3 != 1).collect(),
        (0..n).filter(|i| i % 7 != 3).collect(),
        (0..n).filter(|i| i % 29 == 0).collect(),
        (0..n)
            .filter(|i| (i / 40) % 3 == 0 || i % 11 == 0)
            .collect(),
        // Dense (>= 0.3, masked batch tiles) with long runs of empty 128-doc windows.
        (0..n).filter(|i| (i / 600) % 3 == 0).collect(),
        // Dense but unsorted: must take the per-query gather and still match.
        (0..n).rev().filter(|i| i % 3 != 1).collect(),
    ];

    {
        let nq = queries.len() / d;
        for ordered in [true, false] {
            for parallel in [true, false] {
                let got = idx.search_batch_f32(queries, k, ordered, parallel).unwrap();
                assert_eq!(got.len(), nq);
                for (i, g) in got.iter().enumerate() {
                    let q = &queries[i * d..(i + 1) * d];
                    let w = idx.search_f32(q, k, ordered, parallel).unwrap();
                    assert_eq!(
                        g.indices, w.indices,
                        "q{i} ordered={ordered} parallel={parallel}"
                    );
                    assert_eq!(g.raw_scores_i64, w.raw_scores_i64);
                    let gb: Vec<u32> = g.scores.iter().map(|s| s.to_bits()).collect();
                    let wb: Vec<u32> = w.scores.iter().map(|s| s.to_bits()).collect();
                    assert_eq!(gb, wb);
                    assert_eq!(g.cert, w.cert);
                }
                for (fi, allowed) in filters.iter().enumerate() {
                    let allowed: Vec<usize> =
                        allowed.iter().copied().filter(|&i| i < idx.len()).collect();
                    let gotf = idx
                        .search_batch_filtered_f32(queries, &allowed, k, ordered, parallel)
                        .unwrap();
                    assert_eq!(gotf.len(), nq);
                    for (i, g) in gotf.iter().enumerate() {
                        let q = &queries[i * d..(i + 1) * d];
                        let w = idx
                            .search_filtered_f32(q, &allowed, k, ordered, parallel)
                            .unwrap();
                        assert_eq!(
                            g.indices, w.indices,
                            "filter {fi} q{i} ordered={ordered} parallel={parallel}"
                        );
                        assert_eq!(g.raw_scores_i64, w.raw_scores_i64);
                        let gb: Vec<u32> = g.scores.iter().map(|s| s.to_bits()).collect();
                        let wb: Vec<u32> = w.scores.iter().map(|s| s.to_bits()).collect();
                        assert_eq!(gb, wb);
                        assert_eq!(g.cert, w.cert);
                    }
                }
            }
        }
    }
}

fn batch_parity_for(batch_sizes: &[usize]) {
    let idx = parity_index();
    for &nq in batch_sizes {
        let queries = gen_unit_f32(nq, PARITY_DIM, 1000 + nq as u64);
        for k in [1usize, 10] {
            check_batch_parity(&idx, &queries, PARITY_DIM, k);
        }
    }
}

#[test]
fn search_batch_parity_small_batches() {
    batch_parity_for(&[0, 1, 3]);
}

#[test]
fn search_batch_parity_batch_7_8() {
    batch_parity_for(&[7, 8]);
}

#[test]
fn search_batch_parity_batch_9() {
    batch_parity_for(&[9]);
}

#[test]
fn search_batch_parity_batch_17() {
    batch_parity_for(&[17]);
}

/// k > n, a wide-boundary corpus that triggers the Stage-1.5 refine, and shape errors.
#[test]
fn search_batch_parity_k_above_n_wide_boundary_and_errors() {
    let idx = parity_index();
    // k > n returns every doc (exactly rescored) for every filter and mode, so it is by far the
    // most expensive case; 3 queries keep it a real batch (multi-group batches are covered at
    // k = 1 / 10 above).
    check_batch_parity(
        &idx,
        &gen_unit_f32(3, PARITY_DIM, 5),
        PARITY_DIM,
        PARITY_N + 5,
    );
    let (bq, bdocs) = build_bimodal_stage15_corpus(9000, 64);
    let wide = VerifiedIndex::from_f32_in_memory(64, &bdocs).unwrap();
    let mut wq = Vec::new();
    for _ in 0..9 {
        wq.extend_from_slice(&bq);
    }
    check_batch_parity(&wide, &wq, 64, 10);

    // Shape errors.
    assert!(idx.search_batch_f32(&[0.0; 7], 10, true, true).is_err());
    assert!(idx
        .search_batch_filtered_f32(&vec![0.0; PARITY_DIM], &[PARITY_N], 10, true, true)
        .is_err());
}

/// `u_sq` (`||u_d||^2` of the exact `i16` row) is computed at build, persisted in `index.ufv`
/// and read back on open, so an mmap open needs no pass over `exact_i16.bin`.
#[test]
fn u_sq_is_exact_and_persisted() {
    let dim = 40;
    let n_docs = 37;
    let docs: Vec<f32> = (0..n_docs * dim)
        .map(|i| ((i * 2_654_435_761usize % 4096) as f32) / 2048.0 - 1.0)
        .collect();
    let mut row = vec![0i16; 64];
    let want: Vec<u64> = docs
        .chunks(dim)
        .map(|d| {
            ultrafine_vec::quantize_f32_to_i16_padded(d, &mut row).unwrap();
            row.iter()
                .map(|&x| (i64::from(x) * i64::from(x)) as u64)
                .sum()
        })
        .collect();
    let tmp = tempfile::TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("exact_i16.bin")).unwrap();
    idx.save(tmp.path()).unwrap();
    for (name, idx) in [
        ("built", idx),
        ("mmap", VerifiedIndex::load(tmp.path(), true).unwrap()),
        ("memory", VerifiedIndex::load(tmp.path(), false).unwrap()),
    ] {
        let got: Vec<u64> = (0..n_docs).map(|d| idx.u_sq(d)).collect();
        assert_eq!(got, want, "{name}");
    }
}
