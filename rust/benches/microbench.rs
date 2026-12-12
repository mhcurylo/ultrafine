//! Tight `divan` microbenchmarks for `ultrafine-vec`'s core primitives:
//! 1. Exact integer SIMD kernels (`i16 · u8` block/doc & `i16 · i16` across `384d / 768d / 1536d`)
//! 2. `(tau, sigma)` Fishburn interval-order trichotomy pass (`5k / 100k` docs, `k = 10`)
//! 3. `mmap` exact-rescore step (`1` doc & `13` docs across `384d / 768d / 1536d`, zero-copy vs RAM)
//! 4. Metadata-indexed filtered search (`10k × 384d`, ~1% compound `Eq AND Gte` filter)
//! 5. WAL durability (`UFW1` framing/CRC32, `FsyncPolicy` & batching, `O(1)` vs `O(N)` checkpoint, crash replay)
//! 6. Pass-1 scan kernels per supported SIMD tier (tracked tile scan, batch Q = 4 / 8, filtered),
//!    called in the engine's 128-doc slices; counters are doc·query scores per second.

use divan::{black_box, Bencher};
use tempfile::TempDir;
use ultrafine_vec::engine::{certify_topk_scores, partition_with_thresholds, VerifiedIndex};
use ultrafine_vec::simd::{
    dot_i16_i16, dot_i16_i16_scalar, dot_i16_u8_32, dot_i16_u8_32_scalar, score_doc_blocks,
    score_doc_blocks_scalar, score_tile_sdot, score_tile_sdot_scalar, TILE_BLOCK_BYTES, TILE_DOCS,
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

    #[divan::bench(args = [384, 768, 1536])]
    fn score_tile_sdot_simd(bencher: Bencher, dim: usize) {
        let n_blocks = dim / 32;
        let tile_codes = vec![17i8; n_blocks * TILE_BLOCK_BYTES];
        let tile_zps = gen_i16(n_blocks * TILE_DOCS, 0x5555);
        let tile_steps = vec![257u16; n_blocks * TILE_DOCS];
        let q_i8 = vec![11i8; dim];
        let q_quads: Vec<i32> = q_i8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
            .collect();
        let q_scales = vec![129i32; n_blocks];
        let qhat_sums = vec![129 * 32 * 11; n_blocks];
        let bias_128 = vec![128 * 32 * 11; n_blocks];
        let mut out = [0i64; TILE_DOCS];
        bencher.bench_local(|| {
            score_tile_sdot(
                n_blocks,
                black_box(&tile_codes),
                black_box(&tile_zps),
                black_box(&tile_steps),
                black_box(&q_i8),
                black_box(&q_quads),
                black_box(&q_scales),
                black_box(&qhat_sums),
                black_box(&bias_128),
                black_box(&mut out),
            )
        });
    }

    #[divan::bench(args = [384, 768, 1536])]
    fn score_tile_sdot_ref_scalar(bencher: Bencher, dim: usize) {
        let n_blocks = dim / 32;
        let tile_codes = vec![17i8; n_blocks * TILE_BLOCK_BYTES];
        let tile_zps = gen_i16(n_blocks * TILE_DOCS, 0x5555);
        let tile_steps = vec![257u16; n_blocks * TILE_DOCS];
        let q_i8 = vec![11i8; dim];
        let q_scales = vec![129i32; n_blocks];
        let qhat_sums = vec![129 * 32 * 11; n_blocks];
        let bias_128 = vec![128 * 32 * 11; n_blocks];
        let mut out = [0i64; TILE_DOCS];
        bencher.bench_local(|| {
            score_tile_sdot_scalar(
                n_blocks,
                black_box(&tile_codes),
                black_box(&tile_zps),
                black_box(&tile_steps),
                black_box(&q_i8),
                black_box(&q_scales),
                black_box(&qhat_sums),
                black_box(&bias_128),
                black_box(&mut out),
            )
        });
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

#[divan::bench_group(name = "5_wal_durability")]
mod wal_durability {
    use super::*;
    use serde_json::json;
    use ultrafine_vec::wal::{replay_wal, WalOp, WalVector, WalWriter};
    use ultrafine_vec::{
        FieldIndexType, FsyncPolicy, Metric, StoreConfig, UpsertRecord, VerifiedStore,
    };

    fn make_upsert_op(id: &str, vec: &[f32]) -> WalOp {
        WalOp::Upsert {
            id: id.to_string(),
            doc_id: None,
            vec: WalVector::F32(vec.to_vec()),
            payload_json: br#"{"category":"cat_0","year":2024}"#.to_vec(),
        }
    }

    fn build_10k_store_for_wal(
        policy: FsyncPolicy,
        with_meta_indexes: bool,
    ) -> (TempDir, VerifiedStore, Vec<f32>) {
        let dim = 384usize;
        let n = 10_000usize;
        let docs = gen_unit_f32(n, dim, 0x5150_1234);
        let q = gen_unit_f32(1, dim, 0x9999_aaaa);
        let tmp = TempDir::new().unwrap();
        let cfg = StoreConfig::default()
            .with_fsync_policy(policy)
            .with_wal_max_bytes(u64::MAX)
            .with_wal_max_ops(usize::MAX);
        let store = VerifiedStore::open_or_create_with_config(
            "wal_bench",
            tmp.path(),
            Some(dim),
            Metric::Cosine,
            true,
            true,
            cfg,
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
        if with_meta_indexes {
            store
                .create_payload_index("category", FieldIndexType::Keyword)
                .unwrap();
            store
                .create_payload_index("year", FieldIndexType::Integer)
                .unwrap();
        }
        store.checkpoint().unwrap();
        (tmp, store, q)
    }

    fn build_mixed_wal_ops(n: usize) -> Vec<WalOp> {
        let dim = 384usize;
        let vecs = gen_unit_f32(n.min(256), dim, 0x7777_8888);
        let mut ops = Vec::with_capacity(n);
        for i in 0..n {
            let slot = i % 256;
            let op = match i % 10 {
                8 => WalOp::UpdatePayload {
                    id: format!("d_{slot}"),
                    payload_json: br#"{"category":"cat_1","year":2025}"#.to_vec(),
                },
                9 => WalOp::Delete {
                    id: format!("d_{slot}"),
                },
                _ => make_upsert_op(&format!("w_{i}"), &vecs[slot * dim..(slot + 1) * dim]),
            };
            ops.push(op);
        }
        ops
    }

    #[divan::bench(args = [384, 768, 1536], sample_count = 100, sample_size = 16)]
    fn wal_append_none_by_dim(bencher: Bencher, dim: usize) {
        let tmp = TempDir::new().unwrap();
        let mut wal =
            WalWriter::create_new(&tmp.path().join("wal_000001.bin"), 1, 0, FsyncPolicy::None)
                .unwrap();
        let vec = gen_unit_f32(1, dim, 0x1234_5678);
        let op = make_upsert_op("doc_0", &vec);
        bencher.bench_local(|| wal.append(black_box(&op)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 16)]
    fn append_1op_policy_none(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let mut wal =
            WalWriter::create_new(&tmp.path().join("wal_000001.bin"), 1, 0, FsyncPolicy::None)
                .unwrap();
        let vec = gen_unit_f32(1, 384, 0x2222_3333);
        let op = make_upsert_op("doc_0", &vec);
        bencher.bench_local(|| wal.append(black_box(&op)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 64)]
    fn append_1op_policy_batched64(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let mut wal = WalWriter::create_new(
            &tmp.path().join("wal_000001.bin"),
            1,
            0,
            FsyncPolicy::Batched { max_ops: 64 },
        )
        .unwrap();
        let vec = gen_unit_f32(1, 384, 0x2222_3333);
        let op = make_upsert_op("doc_0", &vec);
        bencher.bench_local(|| wal.append(black_box(&op)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 1)]
    fn append_1op_policy_every_op(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let mut wal = WalWriter::create_new(
            &tmp.path().join("wal_000001.bin"),
            1,
            0,
            FsyncPolicy::EveryOp,
        )
        .unwrap();
        let vec = gen_unit_f32(1, 384, 0x2222_3333);
        let op = make_upsert_op("doc_0", &vec);
        bencher.bench_local(|| wal.append(black_box(&op)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 4)]
    fn append_batch64_policy_none(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let mut wal =
            WalWriter::create_new(&tmp.path().join("wal_000001.bin"), 1, 0, FsyncPolicy::None)
                .unwrap();
        let vecs = gen_unit_f32(64, 384, 0x3333_4444);
        let batch: Vec<WalOp> = (0..64)
            .map(|i| make_upsert_op(&format!("d_{i}"), &vecs[i * 384..(i + 1) * 384]))
            .collect();
        bencher.bench_local(|| wal.append_batch(black_box(&batch)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 1)]
    fn append_batch64_policy_every_op(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let mut wal = WalWriter::create_new(
            &tmp.path().join("wal_000001.bin"),
            1,
            0,
            FsyncPolicy::EveryOp,
        )
        .unwrap();
        let vecs = gen_unit_f32(64, 384, 0x3333_4444);
        let batch: Vec<WalOp> = (0..64)
            .map(|i| make_upsert_op(&format!("d_{i}"), &vecs[i * 384..(i + 1) * 384]))
            .collect();
        bencher.bench_local(|| wal.append_batch(black_box(&batch)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 16)]
    fn store_10k_upsert_1op_wal_none(bencher: Bencher) {
        let (_tmp, store, q) = build_10k_store_for_wal(FsyncPolicy::None, false);
        let rec = UpsertRecord {
            id: Some("d_0".into()),
            doc_id: None,
            vector: q,
            payload: json!({"category": "cat_0", "year": 2024}),
        };
        bencher
            .with_inputs(|| vec![rec.clone()])
            .bench_local_values(|recs| store.upsert(black_box(recs)).unwrap());
    }

    #[divan::bench(sample_count = 100, sample_size = 1)]
    fn store_10k_upsert_1op_wal_every_op(bencher: Bencher) {
        let (_tmp, store, q) = build_10k_store_for_wal(FsyncPolicy::EveryOp, false);
        let rec = UpsertRecord {
            id: Some("d_0".into()),
            doc_id: None,
            vector: q,
            payload: json!({"category": "cat_0", "year": 2024}),
        };
        bencher
            .with_inputs(|| vec![rec.clone()])
            .bench_local_values(|recs| store.upsert(black_box(recs)).unwrap());
    }

    #[divan::bench(sample_count = 30, sample_size = 1)]
    fn store_10k_checkpoint_full(bencher: Bencher) {
        let (_tmp, store, _q) = build_10k_store_for_wal(FsyncPolicy::None, false);
        bencher.bench_local(|| store.checkpoint().unwrap());
    }

    #[divan::bench(args = [1_000, 4_096], sample_count = 100, sample_size = 1)]
    fn replay_wal_clean(bencher: Bencher, n_ops: usize) {
        let tmp = TempDir::new().unwrap();
        let wal_path = tmp.path().join("wal_000001.bin");
        let ops = build_mixed_wal_ops(n_ops);
        let mut wal = WalWriter::create_new(&wal_path, 1, 0, FsyncPolicy::None).unwrap();
        wal.append_batch(&ops).unwrap();
        wal.flush().unwrap();
        drop(wal);
        bencher.bench_local(|| replay_wal(black_box(&wal_path), 1, 0).unwrap());
    }

    #[divan::bench(sample_count = 50, sample_size = 1)]
    fn replay_wal_torn_tail_1000(bencher: Bencher) {
        let tmp = TempDir::new().unwrap();
        let wal_path = tmp.path().join("wal_000001.bin");
        let ops = build_mixed_wal_ops(1_001);
        let mut wal = WalWriter::create_new(&wal_path, 1, 0, FsyncPolicy::None).unwrap();
        wal.append_batch(&ops).unwrap();
        wal.flush().unwrap();
        drop(wal);
        let mut torn_bytes = std::fs::read(&wal_path).unwrap();
        // Truncate inside the 1001st frame to trigger tail truncation on every replay
        torn_bytes.truncate(torn_bytes.len().saturating_sub(17));
        bencher
            .with_inputs(|| {
                std::fs::write(&wal_path, &torn_bytes).unwrap();
                wal_path.clone()
            })
            .bench_local_values(|p| replay_wal(black_box(&p), 1, 0).unwrap());
    }

    #[divan::bench(sample_count = 30, sample_size = 1)]
    fn store_load_10k_ckpt_plus_1000_wal(bencher: Bencher) {
        let (tmp, store, _q) = build_10k_store_for_wal(FsyncPolicy::None, true);
        let dim = 384usize;
        let vecs = gen_unit_f32(256, dim, 0xaaaa_bbbb);
        let recs: Vec<UpsertRecord> = (0..1_000)
            .map(|i| {
                let s = i % 256;
                UpsertRecord {
                    id: Some(format!("wal_rec_{i}")),
                    doc_id: None,
                    vector: vecs[s * dim..(s + 1) * dim].to_vec(),
                    payload: json!({
                        "category": format!("cat_{}", i % 50),
                        "year": 2015 + (i % 10) as i64,
                    }),
                }
            })
            .collect();
        store.upsert(recs).unwrap();
        store.flush().unwrap();
        store.close().unwrap();
        drop(store);

        let dir = tmp.path().to_path_buf();
        bencher.bench_local(|| VerifiedStore::load(black_box(&dir), true, false).unwrap());
    }
}

#[divan::bench_group(name = "6_scan_kernels")]
mod scan_kernels {
    use super::*;
    use divan::counter::ItemsCount;
    use ultrafine_vec::simd::{
        score_filtered_tracked_with_tier, score_tiles_batch_tracked_with_tier,
        score_tiles_tracked_with_tier, BatchQuery, SimdTier, QUADS_PER_BLOCK,
    };

    const DIM: usize = 768;
    const N_BLOCKS: usize = DIM / 32;
    const N_DOCS: usize = 4096; // 256 tiles, ~3 MiB of codes at 768d (L3-resident)
    const SLICE: usize = 128; // engine STREAM_BATCH_DOCS

    /// Every tier this CPU can run, by name (AVX-512 hosts also time the AVX2 kernels).
    fn tiers() -> Vec<&'static str> {
        #[allow(unused_mut)]
        let mut t = vec!["scalar"];
        #[cfg(target_arch = "aarch64")]
        t.push("neon");
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                t.push("avx2");
            }
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
            {
                t.push("avx512");
            }
            if SimdTier::detect() == SimdTier::Avx512Vnni {
                t.push("avx512vnni");
            }
        }
        t
    }

    fn tier(name: &str) -> SimdTier {
        match name {
            #[cfg(target_arch = "aarch64")]
            "neon" => SimdTier::Neon,
            #[cfg(target_arch = "x86_64")]
            "avx2" => SimdTier::Avx2,
            #[cfg(target_arch = "x86_64")]
            "avx512" => SimdTier::Avx512,
            #[cfg(target_arch = "x86_64")]
            "avx512vnni" => SimdTier::Avx512Vnni,
            _ => SimdTier::Scalar,
        }
    }

    struct Corpus {
        codes: Vec<i8>,
        zps: Vec<i16>,
        steps: Vec<u16>,
        r_l2: Vec<u32>,
        d_hat_l2: Vec<u32>,
    }

    fn corpus() -> Corpus {
        let n_tiles = N_DOCS / TILE_DOCS;
        Corpus {
            codes: gen_u8(n_tiles * N_BLOCKS * TILE_BLOCK_BYTES, 0x0c0d)
                .into_iter()
                .map(|b| b as i8)
                .collect(),
            zps: gen_i16(N_DOCS * N_BLOCKS, 0x2a2a),
            steps: gen_u8(N_DOCS * N_BLOCKS, 0x3b3b)
                .into_iter()
                .map(|b| 1 + b as u16 * 37)
                .collect(),
            r_l2: gen_u8(N_DOCS, 0x4c4c).into_iter().map(u32::from).collect(),
            d_hat_l2: gen_u8(N_DOCS, 0x5d5d).into_iter().map(u32::from).collect(),
        }
    }

    struct Query {
        q_i8: Vec<i8>,
        q_quads: Vec<i32>,
        q_scales: Vec<i32>,
        qhat_sums: Vec<i32>,
        bias_128: Vec<i32>,
    }

    fn query(seed: u64) -> Query {
        let q_i8: Vec<i8> = gen_u8(DIM, seed)
            .into_iter()
            .map(|b| (b as i8).max(-127))
            .collect();
        let q_quads: Vec<i32> = q_i8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
            .collect();
        assert_eq!(q_quads.len(), N_BLOCKS * QUADS_PER_BLOCK);
        let sums: Vec<i32> = q_i8
            .as_chunks::<32>()
            .0
            .iter()
            .map(|c| c.iter().map(|&v| v as i32).sum())
            .collect();
        let q_scales: Vec<i32> = (0..N_BLOCKS).map(|b| 97 + (b as i32 * 13) % 160).collect();
        Query {
            qhat_sums: sums.iter().zip(&q_scales).map(|(s, c)| s * c).collect(),
            bias_128: sums.iter().map(|s| 128 * s).collect(),
            q_i8,
            q_quads,
            q_scales,
        }
    }

    fn view(q: &Query) -> BatchQuery<'_> {
        BatchQuery {
            q_i8: &q.q_i8,
            q_quads: &q.q_quads,
            q_scales: &q.q_scales,
            qhat_sums: &q.qhat_sums,
            bias_128: &q.bias_128,
            q_l2: 1 << 20,
            q_res_l2: 1 << 12,
        }
    }

    /// Single-query tracked scan of all `N_DOCS` (the Q = 1 pass-1 cost).
    #[divan::bench(args = tiers())]
    fn tracked(bencher: Bencher, name: &str) {
        let (t, c, q) = (tier(name), corpus(), query(1));
        let mut out = vec![(0i64, 0u64); SLICE];
        bencher.counter(ItemsCount::new(N_DOCS)).bench_local(|| {
            for start in (0..N_DOCS).step_by(SLICE) {
                score_tiles_tracked_with_tier(
                    t,
                    start / TILE_DOCS,
                    SLICE / TILE_DOCS,
                    SLICE,
                    N_BLOCKS,
                    black_box(&c.codes),
                    &c.zps,
                    &c.steps,
                    &c.r_l2,
                    &c.d_hat_l2,
                    &q.q_i8,
                    &q.q_quads,
                    &q.q_scales,
                    &q.qhat_sums,
                    &q.bias_128,
                    1 << 20,
                    1 << 12,
                    black_box(&mut out),
                );
            }
        });
    }

    fn batch(bencher: Bencher, name: &str, nq: usize) {
        let (t, c) = (tier(name), corpus());
        let qs: Vec<Query> = (0..nq as u64).map(|i| query(10 + i)).collect();
        let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
        let mut bufs = vec![vec![(0i64, 0u64); SLICE]; nq];
        bencher
            .counter(ItemsCount::new(N_DOCS * nq))
            .bench_local(|| {
                for start in (0..N_DOCS).step_by(SLICE) {
                    let mut outs: Vec<&mut [(i64, u64)]> =
                        bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
                    score_tiles_batch_tracked_with_tier(
                        t,
                        start / TILE_DOCS,
                        SLICE / TILE_DOCS,
                        SLICE,
                        N_BLOCKS,
                        black_box(&c.codes),
                        &c.zps,
                        &c.steps,
                        &c.r_l2,
                        &c.d_hat_l2,
                        &views,
                        &mut outs,
                    );
                }
            });
    }

    /// Batch tile kernel, 4 queries per pass (counter: doc·query scores).
    #[divan::bench(args = tiers())]
    fn batch_q4(bencher: Bencher, name: &str) {
        batch(bencher, name, 4);
    }

    /// Batch tile kernel, 8 queries per pass (`MAX_BATCH_Q`).
    #[divan::bench(args = tiers())]
    fn batch_q8(bencher: Bencher, name: &str) {
        batch(bencher, name, 8);
    }

    fn filtered(bencher: Bencher, name: &str, keep_per_256: u8) {
        let (t, c, q) = (tier(name), corpus(), query(2));
        let ids: Vec<usize> = gen_u8(N_DOCS, 0x6e6e)
            .into_iter()
            .enumerate()
            .filter(|&(_, b)| b < keep_per_256)
            .map(|(i, _)| i)
            .collect();
        let mut out = vec![(0i64, 0u64); SLICE];
        bencher.counter(ItemsCount::new(ids.len())).bench_local(|| {
            for base in (0..ids.len()).step_by(SLICE) {
                let count = (ids.len() - base).min(SLICE);
                score_filtered_tracked_with_tier(
                    t,
                    black_box(&ids),
                    base,
                    count,
                    N_BLOCKS,
                    black_box(&c.codes),
                    &c.zps,
                    &c.steps,
                    &c.r_l2,
                    &c.d_hat_l2,
                    &q.q_i8,
                    &q.q_quads,
                    &q.q_scales,
                    &q.qhat_sums,
                    &q.bias_128,
                    1 << 20,
                    1 << 12,
                    black_box(&mut out),
                );
            }
        });
    }

    /// Filtered scan keeping ~50% of docs (dense: mostly whole-tile runs).
    #[divan::bench(args = tiers())]
    fn filtered_50pct(bencher: Bencher, name: &str) {
        filtered(bencher, name, 128);
    }

    /// Filtered scan keeping ~10% of docs (sparse: sub-stripe and lone-doc gathers).
    #[divan::bench(args = tiers())]
    fn filtered_10pct(bencher: Bencher, name: &str) {
        filtered(bencher, name, 26);
    }
}
