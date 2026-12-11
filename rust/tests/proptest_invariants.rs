//! Property-based invariant tests (`proptest`) for `ultrafine-vec`.
//!
//! Verifies four core mathematical & engineering invariants:
//! 1. SIMD vs scalar bit-for-bit parity (`dot_i16_u8_32`, `dot_i16_i16`, `dot_i16_le_bytes`,
//!    `score_doc_blocks`) across arbitrary dims (esp. non-multiples of 32) & extreme values.
//! 2. Cauchy–Schwarz bound soundness: `|exact_i16_dot - approx_i8_dot| <= err_bound`
//!    (runtime bridge to Lean 4's `trackedDotL2_sound`).
//! 3. Top-k & filtered exactness vs brute-force `INT16`-ref (`k > N`, empty filters, ties).
//! 4. `UFV2` + `mmap` persistence round-trip exactness (identical results & certificates).

use std::collections::HashSet;

use proptest::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::simd::{
    dot_i16_i16, dot_i16_i16_scalar, dot_i16_le_bytes, dot_i16_le_bytes_scalar, dot_i16_u8_32,
    dot_i16_u8_32_scalar, score_doc_blocks, score_doc_blocks_scalar, score_docs_tracked_with_tier,
    SimdTier,
};
use ultrafine_vec::{Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore, S_REF};

fn extreme_i16_strategy() -> impl Strategy<Value = i16> {
    prop_oneof![
        4 => any::<i16>(),
        1 => Just(i16::MIN),
        1 => Just(i16::MAX),
        1 => Just(-32767i16),
        1 => Just(32767i16),
        1 => Just(0i16),
    ]
}

fn ref_i16_strategy() -> impl Strategy<Value = i16> {
    prop_oneof![
        5 => -32767i16..=32767i16,
        1 => Just(-32767i16),
        1 => Just(32767i16),
        1 => Just(0i16),
    ]
}

fn u8_edge_strategy() -> impl Strategy<Value = u8> {
    prop_oneof![
        5 => any::<u8>(),
        1 => Just(0u8),
        1 => Just(255u8),
    ]
}

fn dim_strategy() -> impl Strategy<Value = usize> {
    prop_oneof![
        1 => Just(1usize),
        1 => Just(17usize),
        1 => Just(31usize),
        1 => Just(32usize),
        1 => Just(33usize),
        1 => Just(63usize),
        1 => Just(64usize),
        1 => Just(65usize),
        1 => Just(385usize),
        3 => 1usize..=128,
    ]
}

fn vec_len_strategy() -> impl Strategy<Value = usize> {
    prop_oneof![
        1 => Just(0usize),
        1 => Just(1usize),
        1 => Just(15usize),
        1 => Just(16usize),
        1 => Just(17usize),
        1 => Just(31usize),
        1 => Just(32usize),
        1 => Just(33usize),
        1 => Just(63usize),
        1 => Just(64usize),
        1 => Just(65usize),
        1 => Just(385usize),
        4 => 0usize..=400,
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_dot_i16_u8_32_simd_parity(
        q in proptest::collection::vec(extreme_i16_strategy(), 32),
        dq in proptest::collection::vec(u8_edge_strategy(), 32),
        spike_pos in 0usize..32,
        spike_q in extreme_i16_strategy(),
        spike_d in u8_edge_strategy(),
    ) {
        prop_assert_eq!(dot_i16_u8_32(&q, &dq), dot_i16_u8_32_scalar(&q, &dq));

        // Single-spike outlier against zero background
        let mut q_spike = [0i16; 32];
        let mut dq_spike = [0u8; 32];
        q_spike[spike_pos] = spike_q;
        dq_spike[spike_pos] = spike_d;
        prop_assert_eq!(
            dot_i16_u8_32(&q_spike, &dq_spike),
            dot_i16_u8_32_scalar(&q_spike, &dq_spike)
        );
    }

    #[test]
    fn prop_dot_i16_i16_and_le_bytes_parity(
        len in vec_len_strategy(),
        a_base in proptest::collection::vec(extreme_i16_strategy(), 400),
        b_base in proptest::collection::vec(extreme_i16_strategy(), 400),
        all_min in any::<bool>(),
    ) {
        let a = if all_min {
            vec![i16::MIN; len]
        } else {
            a_base[..len].to_vec()
        };
        let b = if all_min {
            vec![i16::MIN; len]
        } else {
            b_base[..len].to_vec()
        };

        let scalar = dot_i16_i16_scalar(&a, &b);
        prop_assert_eq!(dot_i16_i16(&a, &b), scalar);

        let mut le_bytes = Vec::with_capacity(len * 2);
        for &v in &b {
            le_bytes.extend_from_slice(&v.to_le_bytes());
        }
        prop_assert_eq!(dot_i16_le_bytes_scalar(&a, &le_bytes), scalar);
        prop_assert_eq!(dot_i16_le_bytes(&a, &le_bytes), scalar);
    }

    #[test]
    fn prop_score_doc_blocks_simd_parity(
        n_blocks in 1usize..=16,
        q_seed in proptest::collection::vec(ref_i16_strategy(), 512),
        c_seed in proptest::collection::vec(u8_edge_strategy(), 512),
        z_seed in proptest::collection::vec(ref_i16_strategy(), 16),
        s_seed in proptest::collection::vec(
            prop_oneof![
                5 => 1u16..=512,
                1 => Just(0u16),
                1 => Just(u16::MAX),
            ],
            16,
        ),
    ) {
        let padded_dim = n_blocks * 32;
        let q = &q_seed[..padded_dim];
        let codes = &c_seed[..padded_dim];
        let zps = &z_seed[..n_blocks];
        let steps = &s_seed[..n_blocks];
        let q_sums: Vec<i32> = (0..n_blocks)
            .map(|b| q[b * 32..(b + 1) * 32].iter().map(|&x| x as i32).sum())
            .collect();

        let expected = score_doc_blocks_scalar(q, codes, zps, steps, &q_sums);
        prop_assert_eq!(score_doc_blocks(q, codes, zps, steps, &q_sums), expected);

        let r_l2 = [7u32];
        let q_l2 = 11u64;
        let mut out_simd = [(0i64, 0u64)];
        let mut out_scalar = [(0i64, 0u64)];
        let id_fn = |pos: usize| pos;
        score_docs_tracked_with_tier(
            SimdTier::detect(),
            0,
            1,
            padded_dim,
            n_blocks,
            codes,
            zps,
            steps,
            &r_l2,
            q,
            &q_sums,
            q_l2,
            &id_fn,
            &mut out_simd,
        );
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut out_avx2 = [(0i64, 0u64)];
            score_docs_tracked_with_tier(
                SimdTier::Avx2,
                0,
                1,
                padded_dim,
                n_blocks,
                codes,
                zps,
                steps,
                &r_l2,
                q,
                &q_sums,
                q_l2,
                &id_fn,
                &mut out_avx2,
            );
            prop_assert_eq!(out_avx2, [(expected, 77u64)]);
        }
        score_docs_tracked_with_tier(
            SimdTier::Scalar,
            0,
            1,
            padded_dim,
            n_blocks,
            codes,
            zps,
            steps,
            &r_l2,
            q,
            &q_sums,
            q_l2,
            &id_fn,
            &mut out_scalar,
        );
        prop_assert_eq!(out_simd, [(expected, 77u64)]);
        prop_assert_eq!(out_scalar, [(expected, 77u64)]);
    }

    #[test]
    fn prop_cauchy_schwarz_bound_sound(
        dim in dim_strategy(),
        n_docs in 1usize..=16,
        raw_docs in proptest::collection::vec(ref_i16_strategy(), 16 * 385),
        raw_q in proptest::collection::vec(ref_i16_strategy(), 385),
        zero_doc0 in any::<bool>(),
        spike_doc1 in any::<bool>(),
    ) {
        let mut docs = raw_docs[..n_docs * dim].to_vec();
        if zero_doc0 {
            docs[..dim].fill(0);
        }
        if spike_doc1 && n_docs >= 2 {
            docs[dim..2 * dim].fill(0);
            docs[dim] = 32767;
            docs[dim + dim - 1] = -32767;
        }
        let q = &raw_q[..dim];

        let idx = VerifiedIndex::from_i16_in_memory(dim, docs.clone()).unwrap();
        let tracked = idx.tracked_scores_i16(q).unwrap();
        prop_assert_eq!(tracked.len(), n_docs);

        for (i, &(approx, err)) in tracked.iter().enumerate() {
            let doc_slice = &docs[i * dim..(i + 1) * dim];
            let exact = dot_i16_i16_scalar(q, doc_slice);
            let diff = (exact - approx).unsigned_abs();
            prop_assert!(
                diff <= err,
                "Cauchy-Schwarz bound violated at doc={i}, dim={dim}: exact={exact}, approx={approx}, err={err}, diff={diff}"
            );
            let err_i = err as i64;
            prop_assert!(approx - err_i <= exact && exact <= approx + err_i);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_topk_and_filtered_exactness(
        dim in prop_oneof![Just(1usize), Just(17usize), Just(33usize), Just(65usize)],
        n_docs in 1usize..=200,
        k in 0usize..=25,
        ordered in any::<bool>(),
        parallel in any::<bool>(),
        dup_mode in 0u8..=3,
        filter_mode in 0u8..=3,
        seed in any::<u64>(),
    ) {
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_i16 = || -> i16 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as i16).clamp(-32767, 32767)
        };

        let mut docs = vec![0i16; n_docs * dim];
        for i in 0..n_docs {
            if dup_mode == 1 {
                // Force identical duplicate vectors across all docs (tie handling)
                if i == 0 {
                    for x in &mut docs[..dim] {
                        *x = next_i16();
                    }
                } else {
                    let first = docs[..dim].to_vec();
                    docs[i * dim..(i + 1) * dim].copy_from_slice(&first);
                }
            } else if dup_mode == 2 {
                // All-zeros docs
            } else if dup_mode == 3 && i > 0 && i % 3 == 0 {
                // Frequent ties every 3rd vector
                let prev = docs[(i - 1) * dim..i * dim].to_vec();
                docs[i * dim..(i + 1) * dim].copy_from_slice(&prev);
            } else {
                for d in 0..dim {
                    docs[i * dim + d] = next_i16();
                }
            }
        }
        let q: Vec<i16> = (0..dim).map(|_| next_i16()).collect();

        let idx = VerifiedIndex::from_i16_in_memory(dim, docs.clone()).unwrap();

        // Unfiltered check
        let gt_all = idx.exact_brute_force_i16(&q, k).unwrap();
        let res_all = idx.search_i16(&q, k, ordered, parallel).unwrap();
        let eff_k = k.min(n_docs);
        prop_assert_eq!(res_all.indices.len(), eff_k);
        prop_assert_eq!(
            res_all.cert.sure_winners_count
                + res_all.cert.boundary_rescore_count
                + res_all.cert.pruned_count,
            n_docs
        );
        prop_assert_eq!(
            res_all.cert.certified_zero_read,
            res_all.cert.boundary_rescore_count == 0
        );

        let all_exact: Vec<i64> = (0..n_docs)
            .map(|i| dot_i16_i16_scalar(&q, &docs[i * dim..(i + 1) * dim]))
            .collect();

        if ordered {
            let gt_ids: Vec<usize> = gt_all.iter().map(|&(i, _)| i).collect();
            let gt_scores: Vec<i64> = gt_all.iter().map(|&(_, s)| s).collect();
            prop_assert_eq!(&res_all.indices, &gt_ids);
            prop_assert_eq!(&res_all.raw_scores_i64, &gt_scores);
        } else if eff_k > 0 {
            let kth_score = gt_all[eff_k - 1].1;
            let returned: HashSet<usize> = res_all.indices.iter().copied().collect();
            prop_assert_eq!(returned.len(), eff_k);
            for (i, &sc) in all_exact.iter().enumerate() {
                if returned.contains(&i) {
                    prop_assert!(sc >= kth_score);
                } else {
                    prop_assert!(sc <= kth_score);
                }
            }
        }

        // Filtered check (including empty allowed_ids)
        let allowed_ids: Vec<usize> = match filter_mode {
            0 => Vec::new(),
            1 => vec![0],
            2 => (0..n_docs).collect(),
            _ => (0..n_docs)
                .filter(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 63) == 1
                })
                .collect(),
        };

        let gt_filt = idx
            .exact_brute_force_filtered_i16(&q, &allowed_ids, k)
            .unwrap();
        let res_filt = idx
            .search_filtered_i16(&q, &allowed_ids, k, ordered, parallel)
            .unwrap();
        let eff_kf = k.min(allowed_ids.len());
        prop_assert_eq!(res_filt.indices.len(), eff_kf);
        prop_assert_eq!(
            res_filt.cert.sure_winners_count
                + res_filt.cert.boundary_rescore_count
                + res_filt.cert.pruned_count,
            allowed_ids.len()
        );
        if ordered {
            let gt_ids: Vec<usize> = gt_filt.iter().map(|&(i, _)| i).collect();
            let gt_scores: Vec<i64> = gt_filt.iter().map(|&(_, s)| s).collect();
            prop_assert_eq!(&res_filt.indices, &gt_ids);
            prop_assert_eq!(&res_filt.raw_scores_i64, &gt_scores);
        } else if eff_kf > 0 {
            let kth_score = gt_filt[eff_kf - 1].1;
            let returned: HashSet<usize> = res_filt.indices.iter().copied().collect();
            prop_assert_eq!(returned.len(), eff_kf);
            for &id in &allowed_ids {
                let sc = all_exact[id];
                if returned.contains(&id) {
                    prop_assert!(sc >= kth_score);
                } else {
                    prop_assert!(sc <= kth_score);
                }
            }
        }
    }

    #[test]
    fn prop_store_metrics_exact_vs_bruteforce(
        dim in prop_oneof![Just(1usize), Just(17usize), Just(33usize)],
        n_docs in 1usize..=48,
        k in 1usize..=10,
        metric_idx in 0usize..3,
        seed in any::<u64>(),
    ) {
        let metric = [Metric::Cosine, Metric::Dot, Metric::L2][metric_idx];
        let mut state = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 40) as f32) / ((1u64 << 24) as f32)) * 4.0 - 2.0
        };

        let store = VerifiedStore::new("prop", Some(dim), metric, None, false, false).unwrap();
        let mut raw_vecs = Vec::with_capacity(n_docs);
        let mut recs = Vec::with_capacity(n_docs);
        for i in 0..n_docs {
            let v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            raw_vecs.push(v.clone());
            recs.push(UpsertRecord {
                id: Some(format!("d{i}")),
                doc_id: None,
                vector: v,
                payload: json!({"i": i}),
            });
        }
        store.upsert(recs).unwrap();

        let q: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
        let res = store
            .search(
                &q,
                &SearchOptions {
                    k,
                    ordered: true,
                    parallel: false,
                    ..Default::default()
                },
            )
            .unwrap();

        // Compute exact INT16-ref metric scores matching VerifiedStore
        let quantize_unit = |v: &[f32]| -> (Vec<i16>, f64) {
            let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            if norm == 0.0 {
                return (vec![0i16; dim], 0.0);
            }
            let scale = S_REF as f64;
            let qv = v
                .iter()
                .map(|&x| {
                    let u = ((x as f64) / norm) as f32;
                    ((u.clamp(-1.0, 1.0) as f64 * scale).round_ties_even() as i64)
                        .clamp(-S_REF, S_REF) as i16
                })
                .collect();
            (qv, norm)
        };

        let (q_i16, q_norm) = quantize_unit(&q);
        let inv_s_sq = 1.0f64 / ((S_REF as f64) * (S_REF as f64));
        let mut gt: Vec<(usize, f64)> = raw_vecs
            .iter()
            .enumerate()
            .map(|(i, dv)| {
                let (d_i16, d_norm) = quantize_unit(dv);
                let dot_i = dot_i16_i16_scalar(&q_i16, &d_i16);
                let rank = match metric {
                    Metric::Cosine => {
                        if q_norm == 0.0 || d_norm == 0.0 {
                            0.0
                        } else {
                            ((dot_i as f64) * inv_s_sq).clamp(-1.0, 1.0)
                        }
                    }
                    Metric::Dot => (dot_i as f64) * inv_s_sq * q_norm * d_norm,
                    Metric::L2 => {
                        let dot = (dot_i as f64) * inv_s_sq * q_norm * d_norm;
                        let dist = (q_norm * q_norm + d_norm * d_norm - 2.0 * dot)
                            .max(0.0)
                            .sqrt();
                        -dist
                    }
                };
                (i, rank)
            })
            .collect();
        gt.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let eff_k = k.min(n_docs);
        gt.truncate(eff_k);

        let pred_ids: Vec<String> = res.hits.iter().map(|h| h.id.clone()).collect();
        let gt_ids: Vec<String> = gt.iter().map(|&(i, _)| format!("d{i}")).collect();
        prop_assert_eq!(pred_ids, gt_ids);
    }

    #[test]
    fn prop_ufv2_persistence_roundtrip(
        dim in prop_oneof![Just(1usize), Just(17usize), Just(33usize), Just(65usize)],
        n_docs in 0usize..=64,
        k in 1usize..=12,
        ordered in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let mut state = seed ^ 0xa24b_aed4_963e_e407;
        let mut next_i16 = || -> i16 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as i16).clamp(-32767, 32767)
        };

        let docs: Vec<i16> = (0..n_docs * dim).map(|_| next_i16()).collect();
        let q: Vec<i16> = (0..dim).map(|_| next_i16()).collect();

        let idx = VerifiedIndex::from_i16_in_memory(dim, docs).unwrap();
        let tmp = TempDir::new().unwrap();
        idx.save(tmp.path()).unwrap();

        let loaded_mmap = VerifiedIndex::load(tmp.path(), true).unwrap();
        let loaded_mem = VerifiedIndex::load(tmp.path(), false).unwrap();

        prop_assert_eq!(loaded_mmap.dim(), dim);
        prop_assert_eq!(loaded_mmap.len(), n_docs);
        prop_assert_eq!(loaded_mmap.is_mmap_backed(), n_docs > 0);
        prop_assert!(!loaded_mem.is_mmap_backed());

        let orig = idx.search_i16(&q, k, ordered, false).unwrap();
        let r_mmap = loaded_mmap.search_i16(&q, k, ordered, false).unwrap();
        let r_mem = loaded_mem.search_i16(&q, k, ordered, false).unwrap();

        prop_assert_eq!(&orig.indices, &r_mmap.indices);
        prop_assert_eq!(&orig.indices, &r_mem.indices);
        prop_assert_eq!(&orig.raw_scores_i64, &r_mmap.raw_scores_i64);
        prop_assert_eq!(&orig.raw_scores_i64, &r_mem.raw_scores_i64);
        prop_assert_eq!(&orig.scores, &r_mmap.scores);
        prop_assert_eq!(&orig.scores, &r_mem.scores);
        prop_assert_eq!(&orig.cert, &r_mmap.cert);
        prop_assert_eq!(&orig.cert, &r_mem.cert);

        // Also verify filtered + rescore_exact_i16 round-trip
        let allowed: Vec<usize> = (0..n_docs).step_by(2).collect();
        let orig_f = idx.search_filtered_i16(&q, &allowed, k, ordered, false).unwrap();
        let mmap_f = loaded_mmap
            .search_filtered_i16(&q, &allowed, k, ordered, false)
            .unwrap();
        prop_assert_eq!(&orig_f.indices, &mmap_f.indices);
        prop_assert_eq!(&orig_f.raw_scores_i64, &mmap_f.raw_scores_i64);
        prop_assert_eq!(&orig_f.cert, &mmap_f.cert);

        let rescored_orig = idx.rescore_exact_i16(&q, &orig.indices).unwrap();
        let rescored_mmap = loaded_mmap.rescore_exact_i16(&q, &orig.indices).unwrap();
        prop_assert_eq!(rescored_orig, rescored_mmap);
        if n_docs > 0 {
            let err = loaded_mmap.rescore_exact_i16(&q, &[n_docs]).unwrap_err();
            let is_oob = matches!(err, UltrafineError::OutOfBoundsId { .. });
            prop_assert!(is_oob);
        }
    }
}
