//! Tests of the engine inside a store: arbitrary dims, Rayon thresholds, mapped and in-memory exact
//! rows, batches, and concurrent reads.

use crate::ids;
use ids::{IdName, rid};

use std::collections::HashSet;
use std::path::PathBuf;
use ultrafine_vec::{INLINE, Threads};

use tempfile::TempDir;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::quant::{quantize_f32_to_i16_padded, quantize_f64_to_i16_padded};
use ultrafine_vec::{
    BLOCK_SIZE, Metric, S_REF, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore,
    quantize_f32_to_i16,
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
fn component_scifact_mini_exact() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let dim = 384usize;
    let n_docs = 64usize;
    let n_queries = 8usize;

    let tmp = TempDir::new().unwrap();

    let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let idx_mmap = VerifiedIndex::from_f32_mapped(dim, &docs, tmp.path()).unwrap();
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

    for qi in 0..n_queries {
        let q = &queries[qi * dim..(qi + 1) * dim];
        let mut q_i16 = vec![0i16; dim];
        quantize_f32_to_i16(q, &mut q_i16).unwrap();

        for &k in &[0usize, 1, 5, 10, 100] {
            let gt = idx_mem.exact_brute_force_i16(&q_i16, k).unwrap();
            let gt_set: HashSet<usize> = gt.iter().map(|&(i, _)| i).collect();

            for parallel in [false, true] {
                let r_mem = idx_mem.search_f32(q, k, threads(parallel)).unwrap();
                let r_mmap = idx_mmap.search_f32(q, k, threads(parallel)).unwrap();
                assert_eq!(r_mem.indices, r_mmap.indices);
                assert_eq!(r_mem.cert, r_mmap.cert);
                let pred_set: HashSet<usize> = r_mem.indices.iter().copied().collect();
                assert_eq!(pred_set, gt_set);
                let gt_ids: Vec<usize> = gt.iter().map(|&(i, _)| i).collect();
                let gt_raw: Vec<i64> = gt.iter().map(|&(_, s)| s).collect();
                assert_eq!(r_mem.indices, gt_ids);
                assert_eq!(r_mem.raw_scores_i64, gt_raw);
            }
        }
    }
}

#[test]
fn component_arbitrary_dims_and_i16_construction() {
    for &dim in &[1usize, 6, 31, 32, 33, 64, 384, 768] {
        let n_docs = 40;
        let docs = gen_unit_f32(n_docs, dim, 100 + dim as u64);
        let queries = gen_unit_f32(4, dim, 500 + dim as u64);

        let tmp = TempDir::new().unwrap();

        let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let idx_mmap = VerifiedIndex::from_f32_mapped(dim, &docs, tmp.path()).unwrap();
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

        let idx_mem = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let idx_mmap = VerifiedIndex::from_f32_mapped(dim, &docs, tmp.path()).unwrap();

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
            let rf = idx_mmap.search_filtered_f32(&q, &subset, 5, None).unwrap();
            let want = idx_mem
                .exact_brute_force_filtered_i16(&q_i16, &subset, 5)
                .unwrap();
            assert_eq!(rf.indices, want.iter().map(|w| w.0).collect::<Vec<_>>());
            assert_eq!(
                rf.raw_scores_i64,
                want.iter().map(|w| w.1).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn component_bad_dims_bad_values_and_zero_vectors() {
    for bad in [0, ultrafine_vec::MAX_DIM + 1, 1usize << 32, usize::MAX] {
        assert!(matches!(
            VerifiedIndex::empty(bad),
            Err(UltrafineError::InvalidDim { dim }) if dim == bad
        ));
    }

    // All-zero vectors are valid and yield exact 0 scores
    let docs = vec![0.0f32; 4 * 6];
    let idx = VerifiedIndex::from_f32_in_memory(6, &docs).unwrap();
    let res = idx.search_f32(&[0.0f32; 6], 3, INLINE).unwrap();
    assert_eq!(res.indices, vec![0, 1, 2]);
    assert_eq!(res.raw_scores_i64, vec![0, 0, 0]);

    let mut small = [0i16; 3];
    for refused in [
        quantize_f32_to_i16(&[0.0; 4], &mut small),
        quantize_f32_to_i16_padded(&[0.0; 4], &mut small),
        quantize_f64_to_i16_padded(&[0.0; 4], &mut small),
    ] {
        assert!(matches!(
            refused,
            Err(UltrafineError::DimMismatch {
                expected: 4,
                got: 3
            })
        ));
    }
    let mut exact4 = [0i16; 4];
    assert!(matches!(
        quantize_f32_to_i16_padded(&[0.0, f32::NAN, 0.0, 0.0], &mut exact4),
        Err(UltrafineError::NonFiniteVector { index: 1 })
    ));
    assert!(matches!(
        quantize_f64_to_i16_padded(&[0.0, 0.0, f64::NEG_INFINITY, 0.0], &mut exact4),
        Err(UltrafineError::NonFiniteVector { index: 2 })
    ));
    assert_eq!(S_REF, 32767);
}

#[test]
fn component_multithread_concurrent_reads() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_mapped(384, &docs, tmp.path()).unwrap();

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
    let empty_idx = VerifiedIndex::from_f32_mapped(6, &[], &tmp.path().join("a/empty")).unwrap();
    assert_eq!(empty_idx.exact_store_bytes(), 0);
    assert!(!empty_idx.is_mmap_backed());

    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let mmap_idx = VerifiedIndex::from_f32_mapped(384, &docs, &tmp.path().join("full")).unwrap();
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
    let idx = VerifiedIndex::from_f32_mapped(dim, &docs, tmp.path()).unwrap();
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
        for nq in [1, 2, 9, 33] {
            let qs = &queries[..nq * dim];
            let want = idx
                .search_batch_filtered_f32(qs, &allowed, 10, INLINE)
                .unwrap();
            for combination in 0..1 << limits.len() {
                for (i, (limit, values)) in limits.iter().enumerate() {
                    limit.store(values[(combination >> i) & 1], Ordering::Relaxed);
                }
                let got = idx
                    .search_batch_filtered_f32(qs, &allowed, 10, None)
                    .unwrap();
                assert_eq!(got.len(), nq);
                for (g, w) in got.iter().zip(&want) {
                    let at = (ids.len(), nq, combination);
                    assert_eq!(g.indices, w.indices, "{at:?}");
                    assert_eq!(g.raw_scores_i64, w.raw_scores_i64, "{at:?}");
                }
            }
        }
    }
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

/// The stored codes of non-unit `f32` input are those of the unit rule. Querying with the
/// basis vector `e_j` (code `32767` at `j`) returns `code_j · 32767` per row, which pins each
/// stored code, not only the ranking.
#[test]
fn component_unit_rule_codes_for_non_unit_input() {
    let (n, dim) = (40usize, 16usize);
    let docs = non_unit_rows(n, dim);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let expected: Vec<Vec<i16>> = docs.chunks(dim).map(reference_unit_codes).collect();
    assert!(
        expected.iter().flatten().any(|&c| c.abs() < S_REF as i16)
            && docs.iter().any(|x| x.abs() > 1.0),
        "fixture must hold rows outside [-1, 1] whose codes are not all saturated"
    );
    for j in 0..dim {
        let mut q = vec![0i16; dim];
        q[j] = S_REF as i16;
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
