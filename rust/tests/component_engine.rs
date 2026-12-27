//! Component tests for `VerifiedIndex` across arbitrary dims, Rayon thresholds, mmap vs memory,
//! MMR, `f64` inputs, typed errors, and concurrent multi-threaded reads.

use crate::ids;
use ids::{IdName, rid};

use std::collections::HashSet;
use std::path::PathBuf;
use ultrafine_vec::{INLINE, Threads};

use tempfile::TempDir;
use ultrafine_vec::engine::{VerifiedIndex, VerifiedIndexBuilder};
use ultrafine_vec::{
    BLOCK_SIZE, MAX_DIM, Metric, S_REF, SearchOptions, TILE_DOCS, UltrafineError, UpsertRecord,
    VerifiedStore, quantize_f32_to_i16, quantize_f32_to_i16_padded, quantize_f64_to_i16_padded,
};

/// `parallel` as a thread cap: the whole pool, or inline.
fn threads(parallel: bool) -> Threads {
    if parallel { None } else { INLINE }
}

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

            for parallel in [false, true] {
                let r_mem = idx_mem.search_f32(q, k, threads(parallel)).unwrap();
                let r_mmap = idx_mmap.search_f32(q, k, threads(parallel)).unwrap();
                let r_f64 = idx_f64.search_f64(&q_f64, k, threads(parallel)).unwrap();
                assert_eq!(r_mem.indices, r_mmap.indices);
                assert_eq!(r_mem.indices, r_f64.indices);
                assert_eq!(r_mem.cert, r_mmap.cert);
                let pred_set: HashSet<usize> = r_mem.indices.iter().copied().collect();
                assert_eq!(pred_set, gt_set);
                let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();
                let gt_raw: Vec<i64> = gt.iter().map(|&(_, s)| s).collect();
                assert_eq!(r_mem.indices, gt_ids);
                assert_eq!(r_mem.raw_scores_i64, gt_raw);
            }
        }

        let mmr_0 = idx_mem.search_mmr_f32(q, None, 0, 10, 0.5, INLINE).unwrap();
        assert!(mmr_0.indices.is_empty());
        let mmr_5 = idx_mem.search_mmr_f32(q, None, 5, 20, 0.5, INLINE).unwrap();
        assert_eq!(mmr_5.indices.len(), 5);
        assert_eq!(
            mmr_5.indices.iter().copied().collect::<HashSet<_>>().len(),
            5
        );
        let mmr_f64 = idx_f64
            .search_mmr_f64(&q_f64, Some(&[0, 2, 4, 6, 8, 10]), 3, 6, 0.7, INLINE)
            .unwrap();
        assert_eq!(mmr_f64.indices.len(), 3);
        let top1 = idx_mem.search_f32(q, 1, INLINE).unwrap();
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
                let r = idx.search_f32(q, 5, INLINE).unwrap();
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

        for parallel in [false, true] {
            let r_mem = idx_mem.search_f32(&q, 10, threads(parallel)).unwrap();
            let r_mmap = idx_mmap.search_f32(&q, 10, threads(parallel)).unwrap();
            assert_eq!(r_mem.indices, r_mmap.indices);
            assert_eq!(r_mem.indices, gt_ids);
        }

        if n_docs >= 10 {
            let subset: Vec<usize> = (0..n_docs).step_by(3).collect();
            let mut mask = vec![false; n_docs];
            for &id in &subset {
                mask[id] = true;
            }
            let rf = idx_mmap.search_filtered_f32(&q, &subset, 5, None).unwrap();
            let rm = idx_mmap
                .search_filtered_mask_f32(&q, &mask, 5, None)
                .unwrap();
            assert_eq!(rf.indices, rm.indices);
            assert_eq!(rf.cert, rm.cert);

            let q_f64: Vec<f64> = q.iter().map(|&x| x as f64).collect();
            let rf64 = idx_mem
                .search_filtered_f64(&q_f64, &subset, 5, INLINE)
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
    for bad in [ultrafine_vec::MAX_DIM + 1, 1usize << 32, usize::MAX] {
        assert!(matches!(
            VerifiedIndex::empty(bad),
            Err(UltrafineError::InvalidDim { dim }) if dim == bad
        ));
        assert!(matches!(
            VerifiedIndex::from_f32_in_memory(bad, &[]),
            Err(UltrafineError::InvalidDim { dim }) if dim == bad
        ));
    }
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
    let res = idx.search_f32(&[0.0f32; 6], 3, INLINE).unwrap();
    assert_eq!(res.indices, vec![0, 1, 2]);
    assert_eq!(res.raw_scores_i64, vec![0, 0, 0]);
    assert_eq!(res.scores, vec![0.0, 0.0, 0.0]);

    assert!(matches!(
        idx.search_f32(&[1.0f32; 5], 2, INLINE),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_f64(&[1.0f64; 5], 2, INLINE),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_i16(&[1i16; 5], 2, INLINE),
        Err(UltrafineError::DimMismatch {
            expected: 6,
            got: 5
        })
    ));
    assert!(matches!(
        idx.search_f32(&[1.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0, 0.0], 2, INLINE),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[4], 2, INLINE),
        Err(UltrafineError::OutOfBoundsId { id: 4, n_docs: 4 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[1, 2, 1], 2, INLINE),
        Err(UltrafineError::DuplicateAllowedId { id: 1 })
    ));
    // Sorted inputs take the no-bitmap fast path only when strictly increasing and in range.
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[0, 2, 4], 2, INLINE),
        Err(UltrafineError::OutOfBoundsId { id: 4, n_docs: 4 })
    ));
    assert!(matches!(
        idx.search_filtered_f32(&[1.0; 6], &[0, 2, 2, 3], 2, INLINE),
        Err(UltrafineError::DuplicateAllowedId { id: 2 })
    ));
    let sorted = idx
        .search_filtered_f32(&[1.0; 6], &[0, 2, 3], 2, INLINE)
        .unwrap();
    let unsorted = idx
        .search_filtered_f32(&[1.0; 6], &[3, 0, 2], 2, INLINE)
        .unwrap();
    let mut a = sorted.indices.clone();
    let mut b = unsorted.indices.clone();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    assert!(matches!(
        idx.search_filtered_mask_f32(&[1.0; 6], &[true, false], 2, INLINE),
        Err(UltrafineError::MaskLengthMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(matches!(
        idx.search_mmr_f32(&[1.0; 6], None, 2, 4, 1.5, INLINE),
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
            idx.search_f32(&queries[qi * 384..(qi + 1) * 384], 5, INLINE)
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
                        .search_f32(&q_ref[qi * 384..(qi + 1) * 384], 5, INLINE)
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

    let p_zero_k = certify_topk_scores(0, &[(100, 5)]);
    assert_eq!(p_zero_k.pruned_count, 1);
    assert!(p_zero_k.sure_winners.is_empty());
    let p_empty = certify_topk_scores(5, &[]);
    assert_eq!(p_empty.pruned_count, 0);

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

    let mut q_i16 = [0i16; 384];
    quantize_f32_to_i16(&queries[..384], &mut q_i16).unwrap();
    let r_i16 = mem_idx.search_i16(&q_i16, 5, INLINE).unwrap();
    let r_f32 = mem_idx.search_f32(&queries[..384], 5, INLINE).unwrap();
    assert_eq!(r_i16.indices, r_f32.indices);

    // Parallel search with k >= m (hits m <= eff_k -> min_lo - 1 branch)
    let large = gen_unit_f32(8192, 32, 77);
    let large_idx = VerifiedIndex::from_f32_in_memory(32, &large).unwrap();
    let res_all = large_idx.search_f32(&large[..32], 9000, None).unwrap();
    assert_eq!(res_all.indices.len(), 8192);

    // MMR with an all-zero vector in the corpus (denom == 0.0 branch)
    let mut with_zero = vec![0.0f32; 3 * 32];
    with_zero[0] = 1.0;
    with_zero[32] = 0.8;
    with_zero[33] = 0.6;
    let z_idx = VerifiedIndex::from_f32_in_memory(32, &with_zero).unwrap();
    let mmr = z_idx
        .search_mmr_f32(&with_zero[..32], None, 3, 3, 0.5, INLINE)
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

    {
        let res = idx.search_f32(&q, 10, INLINE).unwrap();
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
        assert_eq!(res.indices, gt_ids);
        assert_eq!(res.raw_scores_i64, gt_scores);
    }
}

#[test]
fn component_stage15_mixed_sure_winners_and_wide_boundary_store_metrics() {
    let dim = 64usize;
    let n_docs = 120usize;
    let (q, docs) = build_bimodal_stage15_corpus(n_docs, dim);

    for metric in [Metric::Dot, Metric::L2] {
        let store = VerifiedStore::options()
            .name("stage15_bimodal")
            .dim(dim)
            .metric(metric)
            .in_memory()
            .unwrap();
        let recs: Vec<UpsertRecord> = (0..n_docs)
            .map(|i| {
                UpsertRecord::new(docs[i * dim..(i + 1) * dim].to_vec())
                    .with_id(rid(format!("d{i}")))
            })
            .collect();
        store.upsert(recs).unwrap();

        {
            let res = store
                .search(&q, &SearchOptions::default().with_k(10))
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
            let ids: HashSet<String> = res.hits.iter().map(|h| h.id.name()).collect();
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
        for parallel in [true, false] {
            let plain = idx.search_f32(q, 10, threads(parallel)).unwrap();
            let (res, t) = idx.search_f32_timed(q, 10, threads(parallel)).unwrap();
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
    let (res, t) = idx.search_f32_timed(&qs[..dim], 0, None).unwrap();
    assert!(res.indices.is_empty() && t.scan_ns == 0 && t.exact_ns == 0);
    assert!(idx.search_f32_timed(&qs[..3], 10, None).is_err());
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
    {
        let a = idx.search_f32(&base, 10, INLINE).unwrap();
        let b = mem.search_f32(&base, 10, INLINE).unwrap();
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
/// scores, certificate) for every batch size, serial/parallel, filtered or not.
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
        {
            for parallel in [true, false] {
                let got = idx.search_batch_f32(queries, k, threads(parallel)).unwrap();
                assert_eq!(got.len(), nq);
                for (i, g) in got.iter().enumerate() {
                    let q = &queries[i * d..(i + 1) * d];
                    let w = idx.search_f32(q, k, threads(parallel)).unwrap();
                    assert_eq!(g.indices, w.indices, "q{i} parallel={parallel}");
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
                        .search_batch_filtered_f32(queries, &allowed, k, threads(parallel))
                        .unwrap();
                    assert_eq!(gotf.len(), nq);
                    for (i, g) in gotf.iter().enumerate() {
                        let q = &queries[i * d..(i + 1) * d];
                        let w = idx
                            .search_filtered_f32(q, &allowed, k, threads(parallel))
                            .unwrap();
                        assert_eq!(g.indices, w.indices, "filter {fi} q{i} parallel={parallel}");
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
fn search_batch_parity_small_index_fans_out_over_queries() {
    // 300 docs x 50 queries: below the scan threshold, above the query fan-out threshold.
    let (n, nq, k) = (300, 50, 10);
    let idx =
        VerifiedIndex::from_f32_in_memory(PARITY_DIM, &gen_unit_f32(n, PARITY_DIM, 43)).unwrap();
    let queries = gen_unit_f32(nq, PARITY_DIM, 44);
    let got = idx.search_batch_f32(&queries, k, None).unwrap();
    assert_eq!(got.len(), nq);
    for (i, g) in got.iter().enumerate() {
        let w = idx
            .search_f32(&queries[i * PARITY_DIM..(i + 1) * PARITY_DIM], k, INLINE)
            .unwrap();
        assert_eq!(g.indices, w.indices, "q{i}");
        assert_eq!(g.raw_scores_i64, w.raw_scores_i64);
        assert_eq!(g.cert, w.cert);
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

    assert!(idx.search_batch_f32(&[0.0; 7], 10, None).is_err());
    assert!(
        idx.search_batch_filtered_f32(&vec![0.0; PARITY_DIM], &[PARITY_N], 10, None)
            .is_err()
    );
}

/// Every `f64` entry point returns what its `f32` form returns for the same values: ids, score
/// bits, certificate, and errors.
#[test]
fn f64_entry_points_equal_f32() {
    let (dim, n) = (40, 700);
    let docs = gen_unit_f32(n, dim, 3);
    let qs = gen_unit_f32(9, dim, 4);
    let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let (docs64, qs64) = (wide(&docs), wide(&qs));
    let tmp = tempfile::TempDir::new().unwrap();
    let a = VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("a.bin")).unwrap();
    let b = VerifiedIndex::from_f64_mmap(dim, &docs64, &tmp.path().join("b.bin")).unwrap();
    assert!(b.is_mmap_backed());
    assert_eq!(
        std::fs::read(tmp.path().join("a.bin")).unwrap(),
        std::fs::read(tmp.path().join("b.bin")).unwrap()
    );
    let same = |x: &ultrafine_vec::engine::SearchResult,
                y: &ultrafine_vec::engine::SearchResult| {
        let bits = |r: &ultrafine_vec::engine::SearchResult| -> Vec<u32> {
            r.scores.iter().map(|s| s.to_bits()).collect()
        };
        assert_eq!((&x.indices, bits(x)), (&y.indices, bits(y)));
        assert_eq!(format!("{:?}", x.cert), format!("{:?}", y.cert));
    };
    let ids: Vec<usize> = (0..n).step_by(3).collect();
    let mask: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let (q, q64) = (&qs[..dim], &qs64[..dim]);
    same(
        &a.search_f32_timed(q, 7, None).unwrap().0,
        &b.search_f64_timed(q64, 7, None).unwrap().0,
    );
    same(
        &a.search_filtered_mask_f32(q, &mask, 7, None).unwrap(),
        &b.search_filtered_mask_f64(q64, &mask, 7, None).unwrap(),
    );
    for (x, y) in [
        (
            a.search_batch_f32(&qs, 7, None).unwrap(),
            b.search_batch_f64(&qs64, 7, None).unwrap(),
        ),
        (
            a.search_batch_filtered_f32(&qs, &ids, 7, None).unwrap(),
            b.search_batch_filtered_f64(&qs64, &ids, 7, None).unwrap(),
        ),
    ] {
        assert_eq!((x.len(), y.len()), (9, 9));
        x.iter().zip(&y).for_each(|(x, y)| same(x, y));
    }
    assert!(b.search_batch_f64(&qs64[..dim + 1], 7, None).is_err());
    assert!(b.search_f64_timed(&vec![f64::NAN; dim], 7, None).is_err());
    assert!(
        b.search_filtered_mask_f64(q64, &mask[1..], 7, None)
            .is_err()
    );
}

/// Sparse scratch-tile packing, direct `run >= 4` tile streaks, and medium/large batch chunking
/// stay bit-identical to single-query `search_filtered_f32` across ragged sizes, unsorted IDs,
/// and thread budgets.
/// The split limits decide which thread scans what, never a hit or a score.
#[test]
fn batches_are_identical_under_every_split_limit() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use ultrafine_vec::engine::{
        BATCH_SPLIT_MIN_DOCS_OVERRIDE, BATCH_SPLIT_MIN_WORK_OVERRIDE, CLUSTERED_RULE_OVERRIDE,
        FINISH_PAR_MIN_DOCS_OVERRIDE, SCAN_PAR_MIN_DOCS_OVERRIDE,
    };

    let (dim, n) = (48, 12_000);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &gen_unit_f32(n, dim, 77)).unwrap();
    let queries = gen_unit_f32(33, dim, 78);
    let limits: [(&AtomicUsize, [usize; 2]); 5] = [
        (&SCAN_PAR_MIN_DOCS_OVERRIDE, [0, usize::MAX]),
        (&BATCH_SPLIT_MIN_DOCS_OVERRIDE, [0, usize::MAX]),
        (&BATCH_SPLIT_MIN_WORK_OVERRIDE, [0, usize::MAX]),
        (&FINISH_PAR_MIN_DOCS_OVERRIDE, [0, usize::MAX]),
        (&CLUSTERED_RULE_OVERRIDE, [0, 1]),
    ];
    for ids in [
        (100..700u32).collect::<Vec<_>>(),
        (0..n as u32).step_by(17).collect(),
        (0..n as u32).step_by(5).collect(),
        (0..n as u32).collect(),
    ] {
        let allowed: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let bitmap: roaring::RoaringBitmap = ids.iter().copied().collect();
        for nq in [1, 2, 9, 33] {
            let qs = &queries[..nq * dim];
            let want = idx
                .search_batch_filtered_f32(qs, &allowed, 10, INLINE)
                .unwrap();
            for combination in 0..1 << limits.len() {
                for (i, (limit, values)) in limits.iter().enumerate() {
                    limit.store(values[(combination >> i) & 1], Ordering::Relaxed);
                }
                let got = idx.search_batch_bitmap_f32(qs, &bitmap, 10, None).unwrap();
                assert_eq!(got.len(), nq);
                for (g, w) in got.iter().zip(&want) {
                    let at = (ids.len(), nq, combination);
                    assert_eq!(g.indices, w.indices, "{at:?}");
                    assert_eq!(g.raw_scores_i64, w.raw_scores_i64, "{at:?}");
                }
            }
        }
    }
    let outside = roaring::RoaringBitmap::from_iter([n as u32]);
    assert!(matches!(
        idx.search_batch_bitmap_f32(&queries[..dim], &outside, 10, None),
        Err(UltrafineError::OutOfBoundsId { id, n_docs }) if id == n && n_docs == n
    ));
}

#[test]
fn search_batch_filtered_sparse_scratch_and_dense_streak_parity() {
    use std::num::NonZeroUsize;

    let dim = 48;
    let n = 30_000;
    let idx = VerifiedIndex::from_f32_in_memory(dim, &gen_unit_f32(n, dim, 71)).unwrap();

    // Mixed filter (< 30% of n, > SCAN_PAR_MIN_DOCS): sparse prefix, 10-tile dense streak
    // (exceeds STREAM_BATCH_DOCS / TILE_DOCS = 8), sparse gap, and partial dense runs.
    let mut mixed = Vec::new();
    for i in 0..200 {
        if i % 19 == 0 {
            mixed.push(i);
        }
    }
    mixed.extend(256..432); // 11 consecutive full tiles (176 docs)
    mixed.extend([432, 433]); // adjacent tile with run < 4 breaks dense streak
    mixed.extend([450, 466, 482, 483, 484, 485]); // sparse -> run=4 transition
    for i in 600..n {
        if i % 3 == 0 && (i < 2000 || i % 4 == 0) {
            mixed.push(i);
        }
    }

    // Sparse strided > SCAN_PAR_MIN_DOCS with < 30% selectivity (~8,500 docs across 30k).
    let sparse_large: Vec<usize> = (0..n).step_by(3).take(8_500).collect();
    // Unsorted IDs with consecutive same-tile runs and sparse jumps.
    let unsorted_mixed: Vec<usize> = mixed.iter().copied().rev().collect();

    let mut cases: Vec<(&str, Vec<usize>)> = vec![
        ("mixed_large", mixed),
        ("sparse_large", sparse_large),
        ("unsorted_mixed", unsorted_mixed),
        (
            "medium_1000_strided",
            (0..n).step_by(29).take(1_000).collect(),
        ),
        ("small_300_strided", (0..n).step_by(97).take(300).collect()),
        ("medium_600_clustered", (100..700).collect()),
    ];
    for m in [0usize, 1, 3, 4, 5, 15, 16, 17, 31, 32, 33] {
        cases.push(("ragged", (0..n).step_by(17).take(m).collect()));
    }

    let queries = gen_unit_f32(24, dim, 73);
    let q_counts = [1usize, 2, 7, 8, 9, 16, 20, 24];
    let budgets = [INLINE, NonZeroUsize::new(2), NonZeroUsize::new(4), None];

    for (label, allowed) in &cases {
        for &nq in &q_counts {
            let qs = &queries[..nq * dim];
            let wants: Vec<_> = (0..nq)
                .map(|i| {
                    idx.search_filtered_f32(&qs[i * dim..(i + 1) * dim], allowed, 10, INLINE)
                        .unwrap()
                })
                .collect();
            for &t in &budgets {
                let got = idx.search_batch_filtered_f32(qs, allowed, 10, t).unwrap();
                assert_eq!(got.len(), nq, "{label} m={} nq={nq}", allowed.len());
                for (qi, (g, w)) in got.iter().zip(&wants).enumerate() {
                    assert_eq!(
                        g.indices,
                        w.indices,
                        "{label} m={} nq={nq} t={t:?} q={qi}",
                        allowed.len()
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

/// The unit rule restated from its definition, independent of the crate: `unit = x / ‖x‖` in
/// `f64`, `code = round_ties_even(unit · 32767)`. Inputs here are normal `f32`, so no flushing.
fn reference_unit_codes(v: &[f32]) -> Vec<i16> {
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    v.iter()
        .map(|&x| {
            if norm == 0.0 {
                0
            } else {
                ((f64::from(x) / norm).clamp(-1.0, 1.0) * S_REF as f64).round_ties_even() as i16
            }
        })
        .collect()
}

/// Non-unit rows: `gen_unit_f32` rows scaled by factors from `1/8` to `8`, one scaled by the
/// `f32` successor of `1`, plus the zero vector.
fn non_unit_rows(n: usize, dim: usize) -> Vec<f32> {
    let mut docs = gen_unit_f32(n, dim, 91);
    for (i, row) in docs.chunks_mut(dim).enumerate() {
        let scale = match i % 5 {
            0 => 0.125,
            1 => 0.5,
            2 => f32::from_bits(1.0f32.to_bits() + 1),
            3 => 3.0,
            _ => 8.0,
        };
        row.iter_mut().for_each(|x| *x *= scale);
    }
    docs[..dim].fill(0.0);
    docs
}

/// Every build path stores the unit-rule codes of non-unit `f32` / `f64` input. Querying with the
/// basis vector `e_j` (code `32767` at `j`) returns `code_j · 32767` per row, which pins each
/// stored code, not only the ranking.
#[test]
fn component_build_paths_store_unit_rule_codes_for_non_unit_input() {
    let (n, dim) = (40usize, 16usize);
    let docs = non_unit_rows(n, dim);
    let docs_f64: Vec<f64> = docs.iter().map(|&x| f64::from(x)).collect();
    let tmp = TempDir::new().unwrap();
    let built = [
        VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap(),
        VerifiedIndex::from_f64_in_memory(dim, &docs_f64).unwrap(),
        VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("x.bin")).unwrap(),
    ];
    let expected: Vec<Vec<i16>> = docs.chunks(dim).map(reference_unit_codes).collect();
    assert!(
        expected.iter().flatten().any(|&c| c.abs() < S_REF as i16)
            && docs.iter().any(|x| x.abs() > 1.0),
        "fixture must hold rows outside [-1, 1] whose codes are not all saturated"
    );
    for j in 0..dim {
        let mut q = vec![0i16; dim];
        q[j] = S_REF as i16;
        for idx in &built {
            let mut got = idx.exact_brute_force_i16(&q, n).unwrap();
            got.sort_unstable_by_key(|&(i, _)| i);
            let want: Vec<(usize, i64)> = expected
                .iter()
                .enumerate()
                .map(|(i, row)| (i, i64::from(row[j]) * S_REF))
                .collect();
            assert_eq!(got, want, "coordinate {j}");
        }
    }
}

/// `VerifiedIndex` and a `Cosine` `VerifiedStore` rank non-unit input identically: both quantize
/// with the unit rule and score the unit codes, so they are exact relative to the same `INT16`
/// reference. (`Dot` also weights by the stored norm, which `VerifiedIndex` does not keep.)
#[test]
fn component_index_and_store_agree_on_non_unit_input() {
    let (n, dim, k) = (200usize, 32usize, 10usize);
    let docs = non_unit_rows(n, dim);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let store = VerifiedStore::options()
        .name("non_unit")
        .dim(dim)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    store
        .upsert(
            (0..n)
                .map(|i| {
                    UpsertRecord::new(docs[i * dim..(i + 1) * dim].to_vec())
                        .with_id(rid(format!("d{i}")))
                })
                .collect(),
        )
        .unwrap();
    let queries = non_unit_rows(20, dim);
    for q in queries.chunks(dim).skip(1) {
        let from_index: Vec<String> = idx
            .search_f32(q, k, INLINE)
            .unwrap()
            .indices
            .iter()
            .map(|i| format!("d{i}"))
            .collect();
        let from_store: Vec<String> = store
            .search(q, &SearchOptions::default().with_k(k))
            .unwrap()
            .hits
            .into_iter()
            .map(|h| h.id.name())
            .collect();
        assert_eq!(from_index, from_store);
    }
}

/// A rejected row fails every build path with the error of the lowest failing row
/// (`NonFiniteVector::index` into the whole buffer), and a rejected `from_f32_mmap` leaves an
/// existing `exact_path` and its directory as they were.
#[test]
fn component_build_rejects_rows_and_mmap_keeps_existing_file() {
    let (n, dim) = (5000usize, 8usize); // > one 4096-doc mmap chunk
    let mut docs = gen_unit_f32(n, dim, 17);
    docs[4100 * dim + 3] = f32::NAN;
    docs[4200 * dim] = 2.0e6; // ‖row‖ >= 2^20
    let docs_f64: Vec<f64> = docs.iter().map(|&x| f64::from(x)).collect();
    let nan_at = 4100 * dim + 3;

    let tmp = TempDir::new().unwrap();
    let exact_path = tmp.path().join("exact_i16.bin");
    std::fs::write(&exact_path, b"keep").unwrap();
    assert!(matches!(
        VerifiedIndex::from_f32_in_memory(dim, &docs),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert!(matches!(
        VerifiedIndex::from_f64_in_memory(dim, &docs_f64),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert!(matches!(
        VerifiedIndex::from_f32_mmap(dim, &docs, &exact_path),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));

    docs[nan_at] = 0.0;
    assert!(matches!(
        VerifiedIndex::from_f32_in_memory(dim, &docs),
        Err(UltrafineError::NormOutOfRange { .. })
    ));
    assert!(matches!(
        VerifiedIndex::from_f32_mmap(dim, &docs, &exact_path),
        Err(UltrafineError::NormOutOfRange { .. })
    ));

    assert_eq!(std::fs::read(&exact_path).unwrap(), b"keep");
    let entries: Vec<_> = std::fs::read_dir(tmp.path()).unwrap().collect();
    assert_eq!(entries.len(), 1, "no temp file left behind");

    assert!(matches!(
        VerifiedIndex::from_f32_mmap(dim, &docs[..dim], &tmp.path().join("..")),
        Err(UltrafineError::Io(_))
    ));
}

/// Codes at `i16::MIN` / `i16::MAX` (the dot of two `i16::MIN` codes overflows a 32-bit lane
/// pair-sum) give the scalar brute-force scores, ordered by (score desc, slot asc).
/// Raw `i16` rows are not unit vectors: their scores against unit queries pass `2^31`, where an
/// `i32` batch epilogue would wrap. Batches must still equal single searches.
#[test]
fn search_batch_over_raw_i16_rows_beyond_the_i32_score_range() {
    let (n, dim) = (200usize, 64usize);
    let unit = gen_unit_f32(n, dim, 0xA11CE);
    // Row norms from about 2^15 to 2^18.
    let docs: Vec<i16> = unit
        .chunks(dim)
        .enumerate()
        .flat_map(|(i, row)| {
            let peak = row.iter().fold(0f32, |m, x| m.max(x.abs()));
            let gain = if i % 2 == 0 { 32767.0 / peak } else { 32767.0 };
            row.iter().map(move |x| (x * gain) as i16)
        })
        .chain(std::iter::repeat_n(i16::MAX, dim))
        .collect();
    let idx = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
    let mut queries = vec![1f32; dim];
    queries.extend(gen_unit_f32(10, dim, 0xB0B));
    let top = idx.search_f32(&queries[..dim], 1, INLINE).unwrap();
    assert!(top.raw_scores_i64[0] > 1 << 32);
    for k in [1, 10, n] {
        check_batch_parity(&idx, &queries, dim, k);
    }
}

#[test]
fn search_i16_with_extreme_codes_equals_scalar_brute_force() {
    let dim = 64usize;
    let palette = [i16::MIN, i16::MAX, 0, -1, 1, i16::MIN + 1];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    let mut docs: Vec<i16> = Vec::new();
    docs.extend(std::iter::repeat_n(i16::MIN, dim));
    docs.extend(std::iter::repeat_n(i16::MAX, dim));
    docs.extend((0..dim).map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX }));
    docs.extend(std::iter::repeat_n(i16::MIN, dim));
    for _ in 0..60 {
        docs.extend((0..dim).map(|_| palette[next() % palette.len()]));
    }
    let n = docs.len() / dim;
    let idx = VerifiedIndex::from_i16_in_memory(dim, docs.clone()).unwrap();
    let mut queries: Vec<Vec<i16>> = vec![
        vec![i16::MIN; dim],
        vec![i16::MAX; dim],
        (0..dim)
            .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
            .collect(),
    ];
    for _ in 0..5 {
        queries.push((0..dim).map(|_| palette[next() % palette.len()]).collect());
    }
    for q in &queries {
        let mut want: Vec<(usize, i64)> = (0..n)
            .map(|s| {
                let row = &docs[s * dim..(s + 1) * dim];
                (
                    s,
                    row.iter()
                        .zip(q)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum(),
                )
            })
            .collect();
        want.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for k in [1usize, 10, n] {
            let got = idx.search_i16(q, k, INLINE).unwrap();
            let top = &want[..k];
            assert_eq!(
                got.indices,
                top.iter().map(|t| t.0).collect::<Vec<_>>(),
                "k={k}"
            );
            assert_eq!(
                got.raw_scores_i64,
                top.iter().map(|t| t.1).collect::<Vec<_>>(),
                "k={k}"
            );
        }
    }
}

#[test]
fn component_builder_chunk_rows_for_budget_bounds() {
    let budget = 12 * 1024 * 1024;
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(0, 768, 4, budget),
        0
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(5, 768, 4, budget),
        5
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(100_000, 768, 4, budget),
        4096
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(100_000, 768, 8, budget),
        2048
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(100_000, 1000, 4, budget),
        3136
    );
    // Large dim: 16 * 1_000_000 * 4 > 12 MiB -> minimum TILE_DOCS, clamped to n_docs.
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(100, 1_000_000, 4, budget),
        TILE_DOCS
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(7, 1_000_000, 4, budget),
        7
    );
    // Overflow safety on dim * elem_bytes.
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(100, usize::MAX, 8, budget),
        TILE_DOCS
    );
    assert_eq!(
        VerifiedIndexBuilder::chunk_rows_for_budget(3, usize::MAX, 8, budget),
        3
    );
}

/// Chunked `VerifiedIndexBuilder` (in-memory and mmap, `f32` and `f64`) produces bit-identical
/// `index.ufv` and `exact_i16.bin` files to single-shot builds across `n_docs` both divisible and
/// non-divisible by `chunk_rows` and `TILE_DOCS`, and across mmap subchunk boundaries.
#[test]
fn component_builder_bit_identical_to_single_shot() {
    let save_bytes = |idx: &VerifiedIndex, dir: &std::path::Path| -> (Vec<u8>, Vec<u8>) {
        idx.save(dir).unwrap();
        (
            std::fs::read(dir.join("index.ufv")).unwrap(),
            std::fs::read(dir.join("exact_i16.bin")).unwrap(),
        )
    };

    let tmp = TempDir::new().unwrap();
    // Cases: empty, divisible by chunk_rows & TILE_DOCS, divisible by TILE_DOCS only,
    // non-divisible by both, plus non-block-aligned dim and crossing the 6 MiB mmap subchunk.
    let cases: &[(usize, usize, usize)] = &[
        (0, 40, 32),
        (64, 40, 32),
        (80, 40, 32),
        (73, 40, 32),
        (64, 64, 16),
        (73, 64, 32),
        (4200, 768, 2048),
    ];

    for (ci, &(n, dim, chunk_rows)) in cases.iter().enumerate() {
        let docs = gen_unit_f32(n, dim, 100 + ci as u64);
        let docs64: Vec<f64> = docs.iter().map(|&x| f64::from(x)).collect();

        let single_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let single_mmap = VerifiedIndex::from_f32_mmap(
            dim,
            &docs,
            &tmp.path().join(format!("single_mmap_{ci}.bin")),
        )
        .unwrap();

        let mut b_mem_f32 = VerifiedIndexBuilder::in_memory(dim, n).unwrap();
        let mut b_mem_f64 = VerifiedIndexBuilder::in_memory(dim, n).unwrap();
        let mut b_mmap_f32 =
            VerifiedIndexBuilder::mmap(dim, n, &tmp.path().join(format!("b_mmap32_{ci}.bin")))
                .unwrap();
        let mut b_mmap_f64 =
            VerifiedIndexBuilder::mmap(dim, n, &tmp.path().join(format!("b_mmap64_{ci}.bin")))
                .unwrap();

        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            b_mem_f32.push_f32(&docs[start * dim..end * dim]).unwrap();
            b_mem_f64.push_f64(&docs64[start * dim..end * dim]).unwrap();
            b_mmap_f32.push_f32(&docs[start * dim..end * dim]).unwrap();
            b_mmap_f64
                .push_f64(&docs64[start * dim..end * dim])
                .unwrap();
        }

        let want = save_bytes(&single_mem, &tmp.path().join(format!("want_{ci}")));
        for (label, idx) in [
            ("single_mmap", single_mmap),
            ("builder_mem_f32", b_mem_f32.finish().unwrap()),
            ("builder_mem_f64", b_mem_f64.finish().unwrap()),
            ("builder_mmap_f32", b_mmap_f32.finish().unwrap()),
            ("builder_mmap_f64", b_mmap_f64.finish().unwrap()),
        ] {
            let got = save_bytes(&idx, &tmp.path().join(format!("{label}_{ci}")));
            assert_eq!(got.0, want.0, "index.ufv mismatch for {label} case {ci}");
            assert_eq!(
                got.1, want.1,
                "exact_i16.bin mismatch for {label} case {ci}"
            );
        }
    }
}

/// Chunked `VerifiedIndexBuilder` preserves global, lowest-row error indices across chunks,
/// rejects misused pushes/finishes, and cleans up temp files on every failure path.
#[test]
fn component_builder_errors_and_global_indices() {
    let (n, dim, chunk_rows) = (80usize, 8usize, 32usize);
    let mut docs = gen_unit_f32(n, dim, 55);
    // Chunk 0 (0..32) clean; chunk 1 (32..64) has NaN at row 49 coord 5 and +Inf at row 55 coord 1;
    // chunk 2 (64..80) has norm >= 2^20 at row 70.
    let nan_at = 49 * dim + 5;
    let inf_at = 55 * dim + 1;
    docs[nan_at] = f32::NAN;
    docs[inf_at] = f32::INFINITY;
    docs[70 * dim] = 2.0e6;
    let docs64: Vec<f64> = docs.iter().map(|&x| f64::from(x)).collect();

    let tmp = TempDir::new().unwrap();
    let existing = tmp.path().join("existing.bin");
    std::fs::write(&existing, b"keep").unwrap();
    let absent_dir = TempDir::new().unwrap();
    let absent = absent_dir.path().join("absent.bin");

    let run_chunks_f32 = |mut b: VerifiedIndexBuilder, d: &[f32]| -> ultrafine_vec::Result<()> {
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            b.push_f32(&d[start * dim..end * dim])?;
        }
        b.finish().map(|_| ())
    };
    let run_chunks_f64 = |mut b: VerifiedIndexBuilder, d: &[f64]| -> ultrafine_vec::Result<()> {
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            b.push_f64(&d[start * dim..end * dim])?;
        }
        b.finish().map(|_| ())
    };

    // Lowest failing row in chunk 1 is row 49 coord 5.
    assert!(matches!(
        run_chunks_f32(VerifiedIndexBuilder::in_memory(dim, n).unwrap(), &docs),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert!(matches!(
        run_chunks_f64(VerifiedIndexBuilder::in_memory(dim, n).unwrap(), &docs64),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert!(matches!(
        run_chunks_f32(VerifiedIndexBuilder::mmap(dim, n, &existing).unwrap(), &docs),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert!(matches!(
        run_chunks_f64(VerifiedIndexBuilder::mmap(dim, n, &absent).unwrap(), &docs64),
        Err(UltrafineError::NonFiniteVector { index }) if index == nan_at
    ));
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);
    assert!(!absent.exists());
    assert_eq!(std::fs::read_dir(absent_dir.path()).unwrap().count(), 0);

    // Fix row 49 -> row 55 (+Inf) is now lowest failing.
    docs[nan_at] = 0.0;
    assert!(matches!(
        run_chunks_f32(VerifiedIndexBuilder::in_memory(dim, n).unwrap(), &docs),
        Err(UltrafineError::NonFiniteVector { index }) if index == inf_at
    ));

    // Fix row 55 -> row 70 in chunk 2 (partial final chunk) fails with NormOutOfRange.
    docs[inf_at] = 0.0;
    assert!(matches!(
        run_chunks_f32(VerifiedIndexBuilder::in_memory(dim, n).unwrap(), &docs),
        Err(UltrafineError::NormOutOfRange { .. })
    ));
    assert!(matches!(
        run_chunks_f32(
            VerifiedIndexBuilder::mmap(dim, n, &existing).unwrap(),
            &docs
        ),
        Err(UltrafineError::NormOutOfRange { .. })
    ));
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);

    // Builder contract / misuse errors.
    assert!(matches!(
        VerifiedIndexBuilder::in_memory(0, 1),
        Err(UltrafineError::InvalidDim { dim: 0 })
    ));
    assert!(matches!(
        VerifiedIndexBuilder::in_memory(MAX_DIM + 1, 1),
        Err(UltrafineError::InvalidDim { .. })
    ));
    assert!(matches!(
        VerifiedIndexBuilder::in_memory(32, usize::MAX),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert!(matches!(
        VerifiedIndexBuilder::mmap(0, 1, &existing),
        Err(UltrafineError::InvalidDim { dim: 0 })
    ));
    assert!(matches!(
        VerifiedIndexBuilder::mmap(32, 1, &tmp.path().join("..")),
        Err(UltrafineError::Io(_))
    ));

    let clean = gen_unit_f32(25, dim, 77);
    let mut b = VerifiedIndexBuilder::in_memory(dim, 25).unwrap();
    assert!(matches!(
        b.push_f32(&clean[..dim + 1]),
        Err(UltrafineError::BufferLengthMismatch { .. })
    ));
    b.push_f32(&[]).unwrap();
    // Pushing > n_docs fails.
    assert!(matches!(
        b.push_f32(&gen_unit_f32(26, dim, 78)),
        Err(UltrafineError::InvalidParameter(_))
    ));
    // Pushing a partial tile then pushing more fails.
    b.push_f32(&clean[..10 * dim]).unwrap();
    assert!(matches!(
        b.push_f32(&clean[10 * dim..]),
        Err(UltrafineError::InvalidParameter(_))
    ));
    // Finishing early fails.
    assert!(matches!(
        b.finish(),
        Err(UltrafineError::InvalidParameter(_))
    ));

    // Finishing an mmap builder early also cleans up its temp file.
    let early_path = absent_dir.path().join("early.bin");
    let b_early = VerifiedIndexBuilder::mmap(dim, 25, &early_path).unwrap();
    assert!(matches!(
        b_early.finish(),
        Err(UltrafineError::InvalidParameter(_))
    ));
    assert!(!early_path.exists());
    assert_eq!(std::fs::read_dir(absent_dir.path()).unwrap().count(), 0);
}
