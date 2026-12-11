//! Tight `divan` microbenchmarks for `ultrafine-vec`'s three core primitives:
//! 1. Exact integer SIMD kernels (`i16 · u8` block/doc & `i16 · i16` across `384d / 768d / 1536d`)
//! 2. `(tau, sigma)` Fishburn interval-order trichotomy pass (`5k / 100k` docs, `k = 10`)
//! 3. `mmap` exact-rescore step (`1` doc & `13` docs across `384d / 768d / 1536d`, zero-copy vs scratch-copy vs RAM)

use divan::{black_box, Bencher};
use tempfile::TempDir;
use ultrafine_vec::engine::{certify_topk_scores, partition_with_thresholds, VerifiedIndex};
use ultrafine_vec::simd::{
    dot_i16_i16, dot_i16_i16_scalar, dot_i16_u8_32, dot_i16_u8_32_scalar, score_doc_blocks,
    score_doc_blocks_scalar,
};

fn main() {
    divan::main();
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
            out[i * dim + j] = u as f32;
            sq += u * u;
        }
        let inv = (1.0 / sq.sqrt()) as f32;
        for j in 0..dim {
            out[i * dim + j] *= inv;
        }
    }
    out
}

fn gen_i16(len: usize, seed: u64) -> Vec<i16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 32) as i16).clamp(-32767, 32767)
        })
        .collect()
}

fn gen_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 24) & 0xff) as u8
        })
        .collect()
}

#[divan::bench_group(name = "1_simd_kernels")]
mod simd_kernels {
    use super::*;

    #[divan::bench]
    fn dot_i16_u8_32_simd(bencher: Bencher) {
        let q = gen_i16(32, 0x1111);
        let dq = gen_u8(32, 0x2222);
        bencher.bench_local(|| dot_i16_u8_32(black_box(&q), black_box(&dq)));
    }

    #[divan::bench]
    fn dot_i16_u8_32_ref_scalar(bencher: Bencher) {
        let q = gen_i16(32, 0x1111);
        let dq = gen_u8(32, 0x2222);
        bencher.bench_local(|| dot_i16_u8_32_scalar(black_box(&q), black_box(&dq)));
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn score_doc_blocks_simd(bencher: Bencher, dim: usize) {
        let n_blocks = dim / 32;
        let q = gen_i16(dim, 0x3333);
        let codes = gen_u8(dim, 0x4444);
        let zps = gen_i16(n_blocks, 0x5555);
        let steps = vec![257u16; n_blocks];
        let q_sums: Vec<i32> = (0..n_blocks)
            .map(|b| q[b * 32..(b + 1) * 32].iter().map(|&x| x as i32).sum())
            .collect();
        bencher.bench_local(|| {
            score_doc_blocks(
                black_box(&q),
                black_box(&codes),
                black_box(&zps),
                black_box(&steps),
                black_box(&q_sums),
            )
        });
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn score_doc_blocks_ref_scalar(bencher: Bencher, dim: usize) {
        let n_blocks = dim / 32;
        let q = gen_i16(dim, 0x3333);
        let codes = gen_u8(dim, 0x4444);
        let zps = gen_i16(n_blocks, 0x5555);
        let steps = vec![257u16; n_blocks];
        let q_sums: Vec<i32> = (0..n_blocks)
            .map(|b| q[b * 32..(b + 1) * 32].iter().map(|&x| x as i32).sum())
            .collect();
        bencher.bench_local(|| {
            score_doc_blocks_scalar(
                black_box(&q),
                black_box(&codes),
                black_box(&zps),
                black_box(&steps),
                black_box(&q_sums),
            )
        });
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn dot_i16_i16_simd(bencher: Bencher, dim: usize) {
        let a = gen_i16(dim, 0x6666);
        let b = gen_i16(dim, 0x7777);
        bencher.bench_local(|| dot_i16_i16(black_box(&a), black_box(&b)));
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn dot_i16_i16_ref_scalar(bencher: Bencher, dim: usize) {
        let a = gen_i16(dim, 0x6666);
        let b = gen_i16(dim, 0x7777);
        bencher.bench_local(|| dot_i16_i16_scalar(black_box(&a), black_box(&b)));
    }
}

#[divan::bench_group(name = "2_trichotomy")]
mod trichotomy {
    use super::*;

    fn build_tracked_scores(n: usize) -> Vec<(i64, u64)> {
        let dim = 384usize;
        let docs = gen_unit_f32(n.min(2048), dim, 0xabcd);
        let q = gen_unit_f32(1, dim, 0xdcba);
        let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let mut q_i16 = vec![0i16; dim];
        ultrafine_vec::quantize_f32_to_i16(&q, &mut q_i16).unwrap();
        let base = idx.tracked_scores_i16(&q_i16).unwrap();
        let mut scores = Vec::with_capacity(n);
        for i in 0..n {
            scores.push(base[i % base.len()]);
        }
        scores
    }

    #[divan::bench(args = [5_000, 100_000])]
    fn certify_topk_k10(bencher: Bencher, n: usize) {
        let scores = build_tracked_scores(n);
        bencher.bench_local(|| certify_topk_scores(black_box(10), black_box(&scores)));
    }

    #[divan::bench(args = [5_000, 100_000])]
    fn partition_with_thresholds_k10(bencher: Bencher, n: usize) {
        let scores = build_tracked_scores(n);
        let part = certify_topk_scores(10, &scores);
        bencher.bench_local(|| {
            partition_with_thresholds(
                black_box(10),
                black_box(part.tau),
                black_box(part.sigma),
                black_box(&scores),
            )
        });
    }
}

#[divan::bench_group(name = "3_mmap_exact_rescore")]
mod mmap_exact_rescore {
    use super::*;

    #[divan::bench(args = [384, 768, 1536])]
    fn mmap_13docs_zero_copy(bencher: Bencher, dim: usize) {
        let n_docs = 256usize;
        let docs = gen_unit_f32(n_docs, dim, 0xfeed_face);
        let q = gen_i16(dim, 0xcafe_babe);
        let tmp = TempDir::new().unwrap();
        let idx =
            VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("exact_i16.bin")).unwrap();
        let cand_ids: Vec<usize> = (0..13).map(|i| (i * 19) % n_docs).collect();
        bencher.bench_local(|| {
            idx.rescore_exact_i16(black_box(&q), black_box(&cand_ids))
                .unwrap()
        });
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn mmap_1doc_zero_copy(bencher: Bencher, dim: usize) {
        let n_docs = 256usize;
        let docs = gen_unit_f32(n_docs, dim, 0xfeed_face);
        let q = gen_i16(dim, 0xcafe_babe);
        let tmp = TempDir::new().unwrap();
        let idx =
            VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("exact_i16.bin")).unwrap();
        let cand_ids = [137usize];
        bencher.bench_local(|| {
            idx.rescore_exact_i16(black_box(&q), black_box(&cand_ids))
                .unwrap()
        });
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn memory_13docs_exact(bencher: Bencher, dim: usize) {
        let n_docs = 256usize;
        let docs = gen_unit_f32(n_docs, dim, 0xfeed_face);
        let q = gen_i16(dim, 0xcafe_babe);
        let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let cand_ids: Vec<usize> = (0..13).map(|i| (i * 19) % n_docs).collect();
        bencher.bench_local(|| {
            idx.rescore_exact_i16(black_box(&q), black_box(&cand_ids))
                .unwrap()
        });
    }
}

#[divan::bench_group(name = "4_meta_index_filter")]
mod meta_index_filter {
    use super::*;
    use serde_json::json;
    use ultrafine_vec::{
        FieldIndexType, FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedStore,
    };

    fn build_10k_store(indexed: bool) -> (TempDir, VerifiedStore, Vec<f32>, FilterExpr) {
        let dim = 384usize;
        let n = 10_000usize;
        let docs = gen_unit_f32(n, dim, 0x5150_1234);
        let q = gen_unit_f32(1, dim, 0x9999_aaaa);
        let tmp = TempDir::new().unwrap();
        let store = VerifiedStore::open_or_create(
            "bench",
            tmp.path(),
            Some(dim),
            Metric::Cosine,
            true,
            true,
        )
        .unwrap();
        let recs: Vec<UpsertRecord> = (0..n)
            .map(|i| UpsertRecord {
                id: Some(format!("d_{i}")),
                doc_id: None,
                vector: docs[i * dim..(i + 1) * dim].to_vec(),
                payload: json!({
                    "category": format!("cat_{}", i % 50),
                    "year": 2015 + (i % 10) as i64,
                }),
            })
            .collect();
        store.upsert(recs).unwrap();
        store.checkpoint().unwrap();
        if indexed {
            store
                .create_payload_index("category", FieldIndexType::Keyword)
                .unwrap();
            store
                .create_payload_index("year", FieldIndexType::Integer)
                .unwrap();
        }
        // Selectivity ~1% (1/50 * 1/2)
        let filter = FilterExpr::And {
            filters: vec![
                FilterExpr::Eq {
                    key: "category".into(),
                    value: json!("cat_0"),
                },
                FilterExpr::Gte {
                    key: "year".into(),
                    value: json!(2020),
                },
            ],
        };
        (tmp, store, q, filter)
    }

    #[divan::bench]
    fn filtered_search_10k_unindexed_disk_payload(bencher: Bencher) {
        let (_tmp, store, q, filter) = build_10k_store(false);
        let opts = SearchOptions {
            k: 10,
            filter: Some(filter),
            ..Default::default()
        };
        bencher.bench_local(|| store.search(black_box(&q), black_box(&opts)).unwrap());
    }

    #[divan::bench]
    fn filtered_search_10k_roaring_btreemap(bencher: Bencher) {
        let (_tmp, store, q, filter) = build_10k_store(true);
        let opts = SearchOptions {
            k: 10,
            filter: Some(filter),
            ..Default::default()
        };
        bencher.bench_local(|| store.search(black_box(&q), black_box(&opts)).unwrap());
    }
}
