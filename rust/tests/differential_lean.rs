//! Bit-for-bit differential tests between SIMD Rust (`ultrafine-vec`) and the compiled
//! zero-axiom Lean 4 kernel (`ultrafine-guard --mode topk`).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use ultrafine_vec::INLINE;

use serde_json::json;
use ultrafine_vec::engine::certify_topk_scores;
use ultrafine_vec::engine::lean_bridge::{SearchKey, search_rows};
use ultrafine_vec::{
    FilterExpr, Metric, RecordId, SearchCertificate, SearchOptions, SparseVector, TiePolicy,
    UpsertRecord, Uuid, VerifiedStore, payload,
};
use ultrafine_vec::{VerifiedIndex, quantize_f32_to_i16};

mod common;
use common::ids::{IdName, rid, rids};
use common::{cases, hybrid_of, sparse_of};

fn lean_bin_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .join("lean")
        .join(".lake")
        .join("build")
        .join("bin")
        .join("ultrafine-guard")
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

fn gen_vectors(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let mut sq = 0.0f64;
        for j in 0..dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0;
            let v = if j % 31 == 0 { u * 5.0 } else { u };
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

fn parse_csv_usize(s: &str) -> Vec<usize> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.parse::<usize>().unwrap()).collect()
}

type LeanTopkRow = (i64, i64, usize, Vec<usize>, Vec<usize>);

fn run_lean_topk(k: usize, batches: &[Vec<(i64, u64)>]) -> Vec<LeanTopkRow> {
    let bin = lean_bin_path();
    assert!(bin.exists(), "Lean binary not found at {}", bin.display());

    let mut payload = String::new();
    for (qi, row) in batches.iter().enumerate() {
        payload.push_str(&format!("q{qi}\t"));
        for (di, &(v, e)) in row.iter().enumerate() {
            if di > 0 {
                payload.push(' ');
            }
            payload.push_str(&format!("{v}:{e}"));
        }
        payload.push('\n');
    }

    let mut child = Command::new(&bin)
        .args(["--mode", "topk", "--k", &k.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn ultrafine-guard");

    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "ultrafine-guard failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut parsed = Vec::with_capacity(batches.len());
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 8, "unexpected Lean topk output line: {line:?}");
        let tau: i64 = cols[2].parse().unwrap();
        let sigma: i64 = cols[3].parse().unwrap();
        let pruned: usize = cols[4].parse().unwrap();
        let winners = parse_csv_usize(cols[6]);
        let boundary = parse_csv_usize(cols[7]);
        parsed.push((tau, sigma, pruned, winners, boundary));
    }
    assert_eq!(parsed.len(), batches.len());
    parsed
}

#[test]
fn differential_rust_vs_lean_scifact_and_padded_dims() {
    // Real scifact_mini_bge (64 docs x 384, 8 queries)
    let docs_384 = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries_384 = load_f32_fixture("scifact_mini_bge_queries.f32");
    let idx_384 = VerifiedIndex::from_f32_in_memory(384, &docs_384).unwrap();

    let mut all_scores: Vec<Vec<(i64, u64)>> = Vec::new();
    for qi in 0..8 {
        let mut q_i16 = vec![0i16; 384];
        quantize_f32_to_i16(&queries_384[qi * 384..(qi + 1) * 384], &mut q_i16).unwrap();
        all_scores.push(idx_384.tracked_scores_i16(&q_i16).unwrap());
    }

    // Padded non-32 dims (dim=6 and dim=33)
    for &dim in &[6usize, 33usize] {
        let d = gen_vectors(50, dim, 2026 + dim as u64);
        let q = gen_vectors(6, dim, 7777 + dim as u64);
        let idx = VerifiedIndex::from_f32_in_memory(dim, &d).unwrap();
        for qi in 0..6 {
            let mut q_i16 = vec![0i16; dim];
            quantize_f32_to_i16(&q[qi * dim..(qi + 1) * dim], &mut q_i16).unwrap();
            all_scores.push(idx.tracked_scores_i16(&q_i16).unwrap());
        }
    }

    // Adversarial boundary/tie cases (including negatives, exact ties, small lists)
    all_scores.push(vec![(100, 2), (60, 5), (50, 5), (10, 2)]);
    all_scores.push(vec![(100, 2), (60, 5), (49, 5), (10, 2)]);
    all_scores.push(vec![(-10, 3), (-10, 3), (-10, 3), (-20, 1), (-5, 0)]);
    all_scores.push(vec![(42, 0), (42, 5), (37, 0)]);

    for &k in &[1usize, 2, 5, 10] {
        let lean_results = run_lean_topk(k, &all_scores);
        for (qi, (row, lean)) in all_scores.iter().zip(lean_results.iter()).enumerate() {
            let rust = certify_topk_scores(k, row);
            assert_eq!(rust.tau, lean.0, "tau mismatch on q={qi} k={k}");
            assert_eq!(rust.sigma, lean.1, "sigma mismatch on q={qi} k={k}");
            assert_eq!(rust.pruned_count, lean.2, "pruned mismatch on q={qi} k={k}");
            assert_eq!(rust.sure_winners, lean.3, "W_sure mismatch on q={qi} k={k}");
            assert_eq!(rust.boundary, lean.4, "B mismatch on q={qi} k={k}");
        }
    }
}

#[test]
fn differential_rust_vs_lean_filtered_topk_exact_match() {
    let dim = 384;
    let n_docs = 400;
    let n_queries = 10;
    let docs = gen_vectors(n_docs, dim, 31415);
    let queries = gen_vectors(n_queries, dim, 27182);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();

    let sub_empty: Vec<usize> = Vec::new();
    let sub_lt_k: Vec<usize> = vec![5, 111, 399];
    let sub_1pct: Vec<usize> = vec![0, 99, 199, 299];
    let sub_20pct: Vec<usize> = (0..n_docs).step_by(5).collect();

    for qi in 0..n_queries {
        let mut q_i16 = vec![0i16; dim];
        quantize_f32_to_i16(&queries[qi * dim..(qi + 1) * dim], &mut q_i16).unwrap();
        let r_empty = idx
            .search_filtered_i16(&q_i16, &sub_empty, 10, INLINE)
            .unwrap();
        assert!(r_empty.indices.is_empty());
        assert_eq!(r_empty.cert.total_docs, 0);
        assert!(r_empty.cert.boundary_empty);
    }

    for &k in &[1usize, 5, 10] {
        let mut batches: Vec<Vec<(i64, u64)>> = Vec::new();
        let mut meta: Vec<(usize, &[usize])> = Vec::new();
        for qi in 0..n_queries {
            let mut q_i16 = vec![0i16; dim];
            quantize_f32_to_i16(&queries[qi * dim..(qi + 1) * dim], &mut q_i16).unwrap();
            for subset in [
                sub_lt_k.as_slice(),
                sub_1pct.as_slice(),
                sub_20pct.as_slice(),
            ] {
                batches.push(idx.tracked_scores_filtered_i16(&q_i16, subset).unwrap());
                meta.push((qi, subset));
            }
        }

        let lean_results = run_lean_topk(k, &batches);
        for ((row, lean), &(qi, subset)) in batches.iter().zip(lean_results.iter()).zip(meta.iter())
        {
            let part = certify_topk_scores(k, row);
            assert_eq!(
                part.tau,
                lean.0,
                "filtered tau mismatch q={qi} len={} k={k}",
                subset.len()
            );
            assert_eq!(
                part.sigma,
                lean.1,
                "filtered sigma mismatch q={qi} len={} k={k}",
                subset.len()
            );
            assert_eq!(
                part.pruned_count,
                lean.2,
                "filtered pruned mismatch q={qi} len={} k={k}",
                subset.len()
            );
            assert_eq!(
                part.sure_winners,
                lean.3,
                "filtered W_sure mismatch q={qi} len={} k={k}",
                subset.len()
            );
            assert_eq!(
                part.boundary,
                lean.4,
                "filtered B mismatch q={qi} len={} k={k}",
                subset.len()
            );

            let mut q_i16 = vec![0i16; dim];
            quantize_f32_to_i16(&queries[qi * dim..(qi + 1) * dim], &mut q_i16).unwrap();
            let res = idx.search_filtered_i16(&q_i16, subset, k, INLINE).unwrap();
            assert_eq!(res.cert.tau, lean.0);
            assert_eq!(res.cert.sigma, lean.1);
            assert_eq!(res.cert.pruned_count, lean.2);
            assert_eq!(res.cert.sure_winners_count, lean.3.len());
            assert_eq!(res.cert.boundary_rescore_count, lean.4.len());

            let gt = idx
                .exact_brute_force_filtered_i16(&q_i16, subset, k)
                .unwrap();
            let gt_ids: Vec<usize> = gt.iter().map(|&(id, _)| id).collect();
            assert_eq!(res.indices, gt_ids);
        }
    }
}

#[test]
fn differential_rust_vs_lean_post_tombstone_store() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");

    let store = VerifiedStore::options()
        .name("tomb")
        .dim(384)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let recs: Vec<UpsertRecord> = (0..32)
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("doc_{i:02}")))
                .with_payload(payload!({"i": i}))
        })
        .collect();
    store.upsert(recs).unwrap();
    let del_ids: Vec<String> = (0..10).map(|i| format!("doc_{i:02}")).collect();
    store.delete(&rids(&del_ids)).unwrap();

    let remaining_docs = &docs[10 * 384..32 * 384];
    let ref_idx = VerifiedIndex::from_f32_in_memory(384, remaining_docs).unwrap();

    let mut batches = Vec::new();
    for qi in 0..8 {
        let q = &queries[qi * 384..(qi + 1) * 384];
        let mut q_i16 = vec![0i16; 384];
        quantize_f32_to_i16(q, &mut q_i16).unwrap();
        batches.push(ref_idx.tracked_scores_i16(&q_i16).unwrap());
    }

    let lean_results = run_lean_topk(5, &batches);
    for (qi, lean) in lean_results.iter().enumerate() {
        let q = &queries[qi * 384..(qi + 1) * 384];
        let sres = store
            .search(q, &SearchOptions::default().with_k(5))
            .unwrap();
        assert_eq!(sres.cert.total_docs, 22);
        assert_eq!(sres.cert.tau, lean.0);
        assert_eq!(sres.cert.sigma, lean.1);
        assert_eq!(sres.cert.pruned_count, lean.2);
        assert_eq!(sres.cert.sure_winners_count, lean.3.len());
        assert_eq!(sres.cert.boundary_rescore_count, lean.4.len());
    }
}

const WAL_DIM: usize = 384;

/// One step of a WAL differential script. Every variant except `Reopen` maps 1:1 onto a
/// Rust `disk::wal::WalOp` / store maintenance call and onto a Lean `Wal/Model.lean` op.
#[derive(Clone, Debug)]
enum DiffWalStep {
    /// `upsert(id, docs[vidx], {"vidx", "ptag"})` ↔ Lean `.upsert id "v<vidx>" "p<ptag>"`.
    Upsert(String, usize, usize),
    Delete(String),
    /// Payload-only update (`WalOp::UpdatePayload`) ↔ Lean `.updatePayload id "p<ptag>"`.
    /// Even tags go through `patch_payload`, odd tags through `update_payload`.
    UpdatePayload(String, usize),
    /// `clear()` (`WalOp::Clear`) ↔ Lean `.clear`.
    Clear,
    Checkpoint,
    Compact,
    /// Rust-only: drop + `load` (forces WAL replay of the current tail); Lean: identity.
    Reopen,
}

fn upsert_step(id: &str, vidx: usize, ptag: usize) -> DiffWalStep {
    DiffWalStep::Upsert(id.to_string(), vidx, ptag)
}

fn run_lean_wal_replay(steps: &[DiffWalStep]) -> Vec<(String, usize, usize)> {
    let bin = lean_bin_path();
    assert!(bin.exists(), "Lean binary not found at {}", bin.display());

    let mut script = String::new();
    for step in steps {
        match step {
            DiffWalStep::Upsert(id, vidx, ptag) => {
                script.push_str(&format!("U\t{id}\tv{vidx}\tp{ptag}\n"));
            }
            DiffWalStep::Delete(id) => script.push_str(&format!("D\t{id}\n")),
            DiffWalStep::UpdatePayload(id, ptag) => {
                script.push_str(&format!("P\t{id}\tp{ptag}\n"));
            }
            DiffWalStep::Clear => script.push_str("X\n"),
            DiffWalStep::Checkpoint | DiffWalStep::Reopen => script.push_str("C\n"),
            DiffWalStep::Compact => script.push_str("K\n"),
        }
    }

    let mut child = Command::new(&bin)
        .args(["--mode", "wal-replay"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn ultrafine-guard --mode wal-replay");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "ultrafine-guard --mode wal-replay failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    stdout
        .lines()
        .map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 4, "unexpected Lean wal-replay line: {line:?}");
            assert_eq!(cols[0], "L");
            let vidx: usize = cols[2].strip_prefix('v').unwrap().parse().unwrap();
            let ptag: usize = cols[3].strip_prefix('p').unwrap().parse().unwrap();
            (cols[1].to_string(), vidx, ptag)
        })
        .collect()
}

fn open_wal_store(dir: &std::path::Path) -> VerifiedStore {
    VerifiedStore::options()
        .name("diff_wal")
        .dim(WAL_DIM)
        .metric(Metric::Cosine)
        .open_or_create(dir)
        .unwrap()
}

/// Apply `steps` to a persisted Rust store, then drop it and reload from disk so the final
/// state is reconstructed from checkpoint + WAL replay.
fn run_rust_wal_steps(docs: &[f32], dir: &std::path::Path, steps: &[DiffWalStep]) -> VerifiedStore {
    let mut store = open_wal_store(dir);
    for step in steps {
        match step {
            DiffWalStep::Upsert(id, vidx, ptag) => {
                store
                    .upsert(vec![
                        UpsertRecord::new(docs[vidx * WAL_DIM..(vidx + 1) * WAL_DIM].to_vec())
                            .with_id(rid(id.clone()))
                            .with_payload(payload!({ "vidx": vidx, "ptag": ptag })),
                    ])
                    .unwrap();
            }
            DiffWalStep::Delete(id) => {
                store.delete(&[rid(id)]).unwrap();
            }
            DiffWalStep::UpdatePayload(id, ptag) => {
                if ptag % 2 == 0 {
                    store
                        .patch_payload(rid(id), payload!({ "ptag": ptag }))
                        .unwrap();
                } else {
                    // Full replacement payload, preserving the stored `vidx` when present.
                    let mut full = store
                        .get(rid(id))
                        .unwrap()
                        .map_or_else(|| payload!({}), |r| r.payload);
                    full["ptag"] = serde_json::json!(ptag);
                    store.update_payload(rid(id), full).unwrap();
                }
            }
            DiffWalStep::Clear => store.clear().unwrap(),
            DiffWalStep::Checkpoint => store.checkpoint().unwrap(),
            DiffWalStep::Compact => store.compact().unwrap(),
            DiffWalStep::Reopen => {
                drop(store);
                store = VerifiedStore::options().load(dir).unwrap();
            }
        }
    }
    drop(store);
    VerifiedStore::options().load(dir).unwrap()
}

fn assert_rust_matches_lean(reloaded: &VerifiedStore, lean_live: &[(String, usize, usize)]) {
    assert_eq!(
        reloaded.len(),
        lean_live.len(),
        "live count mismatch (Lean live set: {lean_live:?})"
    );
    for (id, vidx, ptag) in lean_live {
        let rec = reloaded
            .get(rid(id))
            .unwrap()
            .unwrap_or_else(|| panic!("Lean live ID {id} missing in Rust store"));
        assert_eq!(
            rec.payload["vidx"].as_u64().map(|v| v as usize),
            Some(*vidx),
            "vector tag mismatch for {id}"
        );
        assert_eq!(
            rec.payload["ptag"].as_u64().map(|v| v as usize),
            Some(*ptag),
            "payload tag mismatch for {id}"
        );
    }
}

#[test]
fn differential_rust_vs_lean_wal_replay_and_search_parity() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");

    let steps = vec![
        upsert_step("d0", 0, 0),
        upsert_step("d1", 1, 1),
        upsert_step("d2", 2, 2),
        upsert_step("d0", 3, 3),
        DiffWalStep::Checkpoint,
        upsert_step("d3", 4, 4),
        DiffWalStep::Delete("d1".into()),
        upsert_step("d4", 5, 5),
        DiffWalStep::Compact,
        upsert_step("d1", 6, 6),
        upsert_step("d2", 7, 7),
        DiffWalStep::Delete("d3".into()),
        DiffWalStep::Checkpoint,
        upsert_step("d5", 8, 8),
        DiffWalStep::Delete("missing".into()),
    ];

    let lean_live = run_lean_wal_replay(&steps);

    let tmp = tempfile::TempDir::new().unwrap();
    let store_dir = tmp.path().join("diff_wal_store");
    let reloaded = run_rust_wal_steps(&docs, &store_dir, &steps);
    assert_rust_matches_lean(&reloaded, &lean_live);

    // Build clean reference store directly from Lean's surviving (id, vidx) pairs and compare Top-k search
    let oracle_store = VerifiedStore::options()
        .name("oracle")
        .dim(WAL_DIM)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    let oracle_recs: Vec<UpsertRecord> = lean_live
        .iter()
        .map(|(id, vidx, ptag)| {
            UpsertRecord::new(docs[vidx * WAL_DIM..(vidx + 1) * WAL_DIM].to_vec())
                .with_id(rid(id.clone()))
                .with_payload(payload!({ "vidx": vidx, "ptag": ptag }))
        })
        .collect();
    oracle_store.upsert(oracle_recs).unwrap();

    for qi in 0..8 {
        let q = &queries[qi * WAL_DIM..(qi + 1) * WAL_DIM];
        let opts = SearchOptions::default().with_k(4);
        let got = reloaded.search(q, &opts).unwrap();
        let exp = oracle_store.search(q, &opts).unwrap();
        let got_ids: Vec<String> = got.hits.iter().map(|h| h.id.name()).collect();
        let exp_ids: Vec<String> = exp.hits.iter().map(|h| h.id.name()).collect();
        assert_eq!(got_ids, exp_ids, "search parity mismatch on query {qi}");
    }
}

/// `UpdatePayload` and `Clear` WAL ops, each exercised both in the WAL tail (replayed on
/// reload) and across checkpoint / compaction / reopen boundaries.
#[test]
fn differential_rust_vs_lean_wal_update_payload_and_clear() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");

    let steps = vec![
        upsert_step("d0", 0, 0),
        upsert_step("d1", 1, 1),
        upsert_step("d2", 2, 2),
        // payload-only updates: patch (even tag) and full replacement (odd tag)
        DiffWalStep::UpdatePayload("d0".into(), 10),
        DiffWalStep::UpdatePayload("d1".into(), 11),
        // missing and deleted ids are no-ops
        DiffWalStep::UpdatePayload("missing".into(), 12),
        DiffWalStep::Delete("d2".into()),
        DiffWalStep::UpdatePayload("d2".into(), 13),
        DiffWalStep::Reopen,
        // update after checkpoint, then compaction keeps the updated payload
        DiffWalStep::Checkpoint,
        DiffWalStep::UpdatePayload("d0".into(), 14),
        DiffWalStep::Compact,
        DiffWalStep::UpdatePayload("d1".into(), 15),
        // re-upsert after a payload update replaces both vector and payload
        upsert_step("d1", 3, 16),
        DiffWalStep::Reopen,
        // clear mid-log, then re-use cleared ids
        DiffWalStep::Clear,
        DiffWalStep::UpdatePayload("d0".into(), 17),
        upsert_step("d0", 4, 18),
        upsert_step("d5", 5, 19),
        DiffWalStep::Reopen,
        DiffWalStep::UpdatePayload("d5".into(), 20),
        // clear in the WAL tail just before the final reload
        DiffWalStep::Checkpoint,
        upsert_step("d6", 6, 21),
        DiffWalStep::Clear,
        upsert_step("d7", 7, 22),
        DiffWalStep::UpdatePayload("d7".into(), 23),
    ];

    let lean_live = run_lean_wal_replay(&steps);
    assert_eq!(
        lean_live,
        vec![("d7".to_string(), 7, 23)],
        "Lean model sanity check"
    );

    let tmp = tempfile::TempDir::new().unwrap();
    let reloaded = run_rust_wal_steps(&docs, &tmp.path().join("diff_wal_upd"), &steps);
    assert_rust_matches_lean(&reloaded, &lean_live);

    // Same script without the trailing clear: several survivors with updated payloads.
    let prefix = &steps[..steps.len() - 4];
    let lean_prefix = run_lean_wal_replay(prefix);
    assert_eq!(
        lean_prefix,
        vec![("d0".to_string(), 4, 18), ("d5".to_string(), 5, 20)],
        "Lean model sanity check (prefix)"
    );
    let tmp2 = tempfile::TempDir::new().unwrap();
    let reloaded2 = run_rust_wal_steps(&docs, &tmp2.path().join("diff_wal_upd_prefix"), prefix);
    assert_rust_matches_lean(&reloaded2, &lean_prefix);
}

mod wal_proptest {
    use super::*;
    use proptest::prelude::*;

    fn step_strategy() -> impl Strategy<Value = DiffWalStep> {
        let id = prop_oneof![
            (0usize..6).prop_map(|i| format!("d{i}")),
            Just("missing".to_string()),
        ];
        prop_oneof![
            6 => (id.clone(), 0usize..64, 0usize..1000)
                .prop_map(|(id, v, p)| DiffWalStep::Upsert(id, v, p)),
            2 => id.clone().prop_map(DiffWalStep::Delete),
            3 => (id, 0usize..1000).prop_map(|(id, p)| DiffWalStep::UpdatePayload(id, p)),
            1 => Just(DiffWalStep::Clear),
            1 => Just(DiffWalStep::Checkpoint),
            1 => Just(DiffWalStep::Compact),
            1 => Just(DiffWalStep::Reopen),
        ]
    }

    proptest! {
        #![proptest_config(cases(48))]

        /// Random WAL scripts over all four `WalOp` kinds: the Rust store reloaded from
        /// checkpoint + WAL must hold exactly Lean `Wal/Model.lean`'s live (id, vector, payload) set.
        #[test]
        fn differential_rust_vs_lean_wal_random_scripts(
            steps in proptest::collection::vec(step_strategy(), 1..40)
        ) {
            let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
            let lean_live = run_lean_wal_replay(&steps);
            let tmp = tempfile::TempDir::new().unwrap();
            let reloaded = run_rust_wal_steps(&docs, &tmp.path().join("diff_wal_prop"), &steps);
            assert_rust_matches_lean(&reloaded, &lean_live);
        }
    }
}

/// Point-in-time reads: for every prefix of a WAL script, `open_readonly_at(dir, seq)` at the
/// seq recorded after that step equals the Lean `replay` of the same prefix
/// (`crash_prefix_split`), including payload updates, deletes of missing ids and `Clear`.
#[test]
fn differential_rust_open_readonly_at_vs_lean_prefix_replay() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let steps = vec![
        upsert_step("d0", 0, 0),
        upsert_step("d1", 1, 1),
        DiffWalStep::Checkpoint,
        upsert_step("d2", 2, 2),
        upsert_step("d0", 3, 3),
        DiffWalStep::Delete("d1".into()),
        DiffWalStep::Delete("missing".into()),
        DiffWalStep::UpdatePayload("d2".into(), 4),
        DiffWalStep::UpdatePayload("d0".into(), 5),
        DiffWalStep::UpdatePayload("d1".into(), 6),
        upsert_step("d1", 7, 7),
        DiffWalStep::Clear,
        upsert_step("d3", 8, 8),
        DiffWalStep::UpdatePayload("d3".into(), 9),
        upsert_step("d0", 9, 10),
    ];
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = tmp.path().join("pit");
    // The writer's last_seq after each step, from deterministic rebuilds of every prefix; the
    // final rebuild leaves the full script on disk.
    let seqs: Vec<u64> = (0..steps.len())
        .map(|i| {
            if dir.exists() {
                std::fs::remove_dir_all(&dir).unwrap();
            }
            run_rust_wal_steps(&docs, &dir, &steps[..=i]).last_seq()
        })
        .collect();
    let base_step = 2; // index of the Checkpoint
    for i in base_step..steps.len() {
        let lean_live = run_lean_wal_replay(&steps[..=i]);
        let ro = VerifiedStore::options()
            .open_readonly_at(&dir, seqs[i])
            .unwrap();
        assert_rust_matches_lean(&ro, &lean_live);
    }
}

/// One engine metric step as a `ultrafine-guard --mode metric` line (without the result).
struct MetricCase {
    kind: &'static str,
    params: String,
    shift: u32,
    v: i64,
    e: u64,
    cut: i64,
}

/// Send `(case, engine output)` rows to `ultrafine-guard --mode metric`; return its verdicts.
fn cut_str(cut: i64) -> String {
    if cut == i64::MIN {
        "-".to_string()
    } else {
        cut.to_string()
    }
}

/// The answers of `ultrafine-guard --mode mode`, one per line of `payload`.
fn run_lean_lines(mode: &str, payload: String) -> Vec<String> {
    let bin = lean_bin_path();
    assert!(bin.exists(), "Lean binary not found at {}", bin.display());
    let rows = payload.lines().count();
    let mut child = Command::new(&bin)
        .args(["--mode", mode])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn ultrafine-guard --mode {mode}: {e}"));
    // The guard answers line by line: feed stdin from a thread so a full stdout pipe cannot
    // block both sides.
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(payload.as_bytes()));
    let output = child.wait_with_output().unwrap();
    let written = writer.join().unwrap();
    assert!(
        output.status.success(),
        "ultrafine-guard --mode {mode} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    written.unwrap();
    let lines: Vec<String> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(lines.len(), rows);
    lines
}

fn run_lean_metric(rows: &[(MetricCase, (i64, u64, bool))]) -> Vec<String> {
    let mut payload = String::new();
    for (i, (c, (cq, rq2, skip))) in rows.iter().enumerate() {
        payload.push_str(&format!(
            "{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{cq}\t{rq2}\t{}\n",
            c.kind,
            c.params,
            c.shift,
            c.v,
            c.e,
            cut_str(c.cut),
            u8::from(*skip)
        ));
    }
    run_lean_lines("metric", payload)
}

/// Uniform in `[0, 2^bits)` for a random `bits <= max_bits`, so small and extreme magnitudes
/// are both common.
fn draw(state: &mut u64, max_bits: u32) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 33) % u64::from(max_bits + 1)) as u32;
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    if bits == 0 { 0 } else { *state >> (64 - bits) }
}

/// Smallest shift the engine could pick for this doc: `|c| + r < 2^s 2^61`.
fn min_shift(c: i128, r: i128) -> u32 {
    let m = c.unsigned_abs() + r.unsigned_abs();
    (128 - m.leading_zeros()).saturating_sub(61)
}

/// Shifts at and above the minimum, and cutoffs around the skip boundary `floor(ub / 2^s) + 2`:
/// one below, equal (an exact tie `ub = (cut - 2) 2^s` when `2^s` divides `ub`), one above, and
/// the sentinel.
fn metric_cases(
    kind: &'static str,
    params: &str,
    v: i64,
    e: u64,
    c: i128,
    r: i128,
    ub: i128,
) -> Vec<MetricCase> {
    let s0 = min_shift(c, r).max(min_shift(ub, 0));
    let mut out = Vec::new();
    for shift in [s0, s0 + 1, s0 + 6] {
        let q = i64::try_from(ub >> shift).expect("shifted key fits i64");
        for cut in [q, q + 1, q + 2, q + 3, i64::MIN] {
            out.push(MetricCase {
                kind,
                params: params.to_string(),
                shift,
                v,
                e,
                cut,
            });
        }
    }
    out
}

/// Every Dot / L2 / hybrid stage-and-skip step of the engine equals the Lean specification
/// (`StepOk`): floored centre, `floor + 2` radius, and the strict skip
/// `key(v + e) < (cut - 2) 2^s`.
/// Inputs span the engine's ranges (`N < 2^40`, `U < 2^32`, `a < 2^41`, `|v|, e < 2^36`,
/// `w < 2^32`, `S < 2^64`), including exact ties at the cutoff.
#[test]
fn differential_rust_vs_lean_metric_steps() {
    use ultrafine_vec::engine::lean_bridge::{hybrid_step, int_step};
    let s_ref_sq = (ultrafine_vec::S_REF as u128).pow(2);
    let mut st = 0x5eed_2026_u64;
    let mut rows: Vec<(MetricCase, (i64, u64, bool))> = Vec::new();
    for i in 0..1500 {
        let extreme = i % 50 == 0;
        let n = if extreme {
            (1 << 40) - 1
        } else {
            draw(&mut st, 40)
        };
        let u = if extreme {
            u32::MAX
        } else {
            draw(&mut st, 32) as u32
        };
        let a = if extreme {
            (1 << 41) - 2
        } else {
            draw(&mut st, 41) as i64
        };
        let e = if extreme {
            (1 << 36) - 1
        } else {
            draw(&mut st, 36)
        };
        let mag = draw(&mut st, 36) as i64;
        let v = if i % 2 == 0 { -mag } else { mag };
        let (ni, ui, ai) = (i128::from(n), i128::from(u), i128::from(a));
        let (vi, ei) = (i128::from(v), i128::from(e));

        // Dot: key N d.
        let params = n.to_string();
        for c in metric_cases("D", &params, v, e, ni * vi, ni * ei, ni * (vi + ei)) {
            let out = int_step(false, 1, n, u, c.shift, c.v, c.e, c.cut);
            rows.push((c, out));
        }
        // L2: key (a d - N U) N.
        let params = format!("{a},{n},{u}");
        let key = |d: i128| (ai * d - ni * ui) * ni;
        for c in metric_cases("L", &params, v, e, key(vi), ai * ei * ni, key(vi + ei)) {
            let out = int_step(true, a, n, u, c.shift, c.v, c.e, c.cut);
            rows.push((c, out));
        }
        // Hybrid: key w d + C s, C = w_s S_REF^2.
        let w = if extreme {
            u32::MAX
        } else {
            draw(&mut st, 32) as u32
        };
        let ws = if extreme {
            u32::MAX
        } else {
            draw(&mut st, 32) as u32
        };
        let sd = if extreme { u64::MAX } else { draw(&mut st, 64) };
        let cc = u128::from(ws) * s_ref_sq;
        let (wi, off) = (i128::from(w), (cc * u128::from(sd)) as i128);
        let params = format!("{w},{cc},{sd}");
        for c in metric_cases(
            "H",
            &params,
            v,
            e,
            wi * vi + off,
            wi * ei,
            wi * (vi + ei) + off,
        ) {
            let out = hybrid_step(w, cc, sd, c.shift, c.v, c.e, c.cut);
            rows.push((c, out));
        }
    }

    // Control row: a radius one short of the engine's must be rejected, so `OK` is earned.
    let (case0, (cq, rq2, skip)) = &rows[0];
    let control = MetricCase {
        kind: case0.kind,
        params: case0.params.clone(),
        ..*case0
    };
    rows.push((control, (*cq, rq2 - 1, *skip)));

    let verdicts = run_lean_metric(&rows);
    let (last, body) = verdicts.split_last().unwrap();
    assert!(
        last.contains("\tFAIL\t1\t0\t1"),
        "control row not rejected: {last}"
    );
    let ties = rows
        .iter()
        .filter(|(c, _)| c.cut != i64::MIN && c.shift == 0)
        .count();
    assert!(
        ties > 0,
        "no shift-0 rows, so no exact cutoff ties were exercised"
    );
    let skipped = rows.iter().filter(|(_, (_, _, s))| *s).count();
    assert!(skipped > 0 && skipped < rows.len(), "skip bit never varies");
    for (v, (c, out)) in body.iter().zip(&rows) {
        assert!(
            v.ends_with("\tOK"),
            "engine step differs from Lean StepOk: {v} for kind={} params={} shift={} v={} e={} cut={} engine={out:?}",
            c.kind,
            c.params,
            c.shift,
            c.v,
            c.e,
            c.cut
        );
    }
}

/// The tile reject of the Dot and L2 scans equals the Lean specification (`BlockOk`): the norm
/// bounds hold for every doc of the block, and the drop is the strict skip at the block key.
/// `blockOk_skips` then shows that every dropped doc fails its own test. Inputs span the engine's
/// ranges, and cutoffs lie around the skip boundary.
#[test]
fn differential_rust_vs_lean_block_skips() {
    use ultrafine_vec::engine::lean_bridge::block_step;
    struct Case {
        kind: String,
        shift: u32,
        d: i64,
        cut: i64,
        docs: Vec<(u64, u32)>,
        out: (u64, u64, i128, bool),
    }
    let row = |i: usize, c: &Case| {
        let docs: Vec<String> = c.docs.iter().map(|(n, u)| format!("{n}:{u}")).collect();
        let (lo, hi, m, skip) = c.out;
        format!(
            "{i}\t{}\t{}\t{lo}\t{hi}\t{m}\t{}\t{}\t{}\t{}\n",
            c.kind,
            c.shift,
            c.d,
            cut_str(c.cut),
            u8::from(skip),
            docs.join(" ")
        )
    };
    let mut st = 0xb10c_2026_u64;
    let mut rows = Vec::new();
    for i in 0..400 {
        let len = [1, 2, 16, 127, 128][i % 5];
        // Blocks with a narrow and with a wide range of norms.
        let bits = if i % 3 == 0 { 40 } else { 20 };
        let base = draw(&mut st, 39);
        let docs: Vec<(u64, u32)> = (0..len)
            .map(|_| {
                let n = (base + draw(&mut st, bits)).min((1 << 40) - 1);
                (n, draw(&mut st, 32) as u32)
            })
            .collect();
        let mag = draw(&mut st, 36) as i64;
        let d = if i % 2 == 0 { -mag } else { mag };
        let a = draw(&mut st, 41) as i64;
        for l2 in [false, true] {
            let (lo, hi, m, _) = block_step(l2, a, &docs, 0, d, i64::MIN);
            let n = i128::from(if d < 0 { lo } else { hi });
            let key = n * i128::from(d);
            let key = if l2 { i128::from(a) * key - m } else { key };
            let s0 = min_shift(key, 0);
            for shift in [s0, s0 + 3] {
                let q = i64::try_from(key >> shift).unwrap();
                for cut in [q + 1, q + 2, q + 3, i64::MIN] {
                    rows.push(Case {
                        kind: if l2 { format!("L,{a}") } else { "D".into() },
                        shift,
                        d,
                        cut,
                        out: block_step(l2, a, &docs, shift, d, cut),
                        docs: docs.clone(),
                    });
                }
            }
        }
    }
    let skipped = rows.iter().filter(|c| c.out.3).count();
    assert!(skipped * 10 > rows.len(), "{skipped} of {}", rows.len());
    assert!(skipped * 10 < rows.len() * 9, "{skipped} of {}", rows.len());

    // Control rows: a bound that excludes the largest norm, and a flipped decision.
    let c = &rows[0];
    let (lo, hi, _, skip) = c.out;
    let control = |out| Case {
        kind: c.kind.clone(),
        docs: vec![(hi, 0), (hi + 1, 0)],
        out,
        ..*c
    };
    let controls = [control((lo, hi, 0, skip)), control((lo, hi + 1, 0, !skip))];
    let payload: String = rows
        .iter()
        .chain(&controls)
        .enumerate()
        .map(|(i, c)| row(i, c))
        .collect();
    let verdicts = run_lean_lines("block", payload);
    let (body, last) = verdicts.split_at(rows.len());
    for (i, (v, c)) in body.iter().zip(&rows).enumerate() {
        assert!(v.ends_with("\tOK"), "{v} for {}", row(i, c));
    }
    assert!(last[0].contains("\tFAIL\t0\t"), "{}", last[0]);
    assert!(last[1].contains("\tFAIL\t"), "{}", last[1]);
}

/// The cosine scan's skip threshold is `lazyVThresh`, also at the ends of the `i64` range.
#[test]
fn differential_rust_vs_lean_cosine_skip_threshold() {
    use ultrafine_vec::engine::lean_bridge::cosine_v_thresh;
    let mut st = 0xc051_2026_u64;
    let ends = [i64::MIN, i64::MIN + 1, i64::MIN + 2, -1, 0, 1, i64::MAX];
    let bounds = [0u128, 1, 2, 1 << 62, (1 << 63) - 1, 1 << 63, (1 << 64) - 1];
    let mut cases: Vec<(i64, u128)> = ends
        .iter()
        .flat_map(|&c| bounds.iter().map(move |&e| (c, e)))
        .collect();
    for i in 0..500 {
        let c = draw(&mut st, 63) as i64;
        let e = u128::from(draw(&mut st, 64));
        cases.push((if i % 2 == 0 { -c } else { c }, e));
    }
    let row = |(c, e): (i64, u128), t: i64| format!("0\t{}\t{e}\t{t}\n", cut_str(c));
    let got: Vec<i64> = cases.iter().map(|&(c, e)| cosine_v_thresh(c, e)).collect();
    let live = got.iter().filter(|&&t| t != i64::MIN).count();
    assert!(live > 100 && live < got.len(), "{live}");
    let mut payload: String = cases.iter().zip(&got).map(|(&c, &t)| row(c, t)).collect();
    payload.push_str(&row((10, 4), 7));
    let verdicts = run_lean_lines("cosine-skip", payload);
    let (last, body) = verdicts.split_last().unwrap();
    assert_eq!(last, "0\tFAIL\t6");
    for ((v, c), t) in body.iter().zip(&cases).zip(&got) {
        assert!(v.ends_with("\tOK"), "{v} for {c:?}, engine {t}");
    }
}

/// One query and one tile range for the kernels, with rounded-up norms of the reconstructions.
struct KernelCase {
    n_blocks: usize,
    codes: Vec<i8>,
    zps: Vec<i16>,
    steps: Vec<u16>,
    d_hat_l2: Vec<u32>,
    q_i8: Vec<i8>,
    q_scales: Vec<i32>,
    q_l2: u64,
}

const KERNEL_DOCS: usize = 2 * ultrafine_vec::simd::TILE_DOCS;

impl KernelCase {
    /// Steps below `2^step_bits`, zero points below `2^zp_bits` and query scales up to `max_scale`.
    fn new(
        st: &mut u64,
        n_blocks: usize,
        step_bits: u32,
        zp_bits: u32,
        max_scale: u64,
        q_i8: Vec<i8>,
    ) -> Self {
        use ultrafine_vec::simd::TILE_BLOCK_BYTES;
        let mut below = |n: u64| {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 33) % n
        };
        let meta = KERNEL_DOCS * n_blocks;
        let mut c = Self {
            n_blocks,
            codes: (0..2 * n_blocks * TILE_BLOCK_BYTES)
                .map(|_| below(256) as u8 as i8)
                .collect(),
            zps: (0..meta)
                .map(|_| (below(1 << zp_bits) as i32 - (1 << (zp_bits - 1))) as i16)
                .collect(),
            steps: (0..meta).map(|_| below(1 << step_bits) as u16).collect(),
            d_hat_l2: Vec::new(),
            q_i8,
            q_scales: (0..n_blocks).map(|_| 1 + below(max_scale) as i32).collect(),
            q_l2: 0,
        };
        c.set_norms();
        c
    }

    /// Every doc is a multiple `step * 255` of the ones vector and the query is `127 * scale` times
    /// it, so the score of the doc of largest norm is the product of the norms.
    fn aligned(st: &mut u64, scale: i32) -> Self {
        let mut c = Self::new(st, 1, 6, 1, 1, vec![127; 32]);
        c.codes.fill(127);
        c.zps.fill(0);
        c.steps[KERNEL_DOCS - 1] = 63;
        c.q_scales.fill(scale);
        c.set_norms();
        c
    }

    fn set_norms(&mut self) {
        let c = self;
        let n_blocks = c.n_blocks;
        let up = |sq: i128| (sq as f64).sqrt() as u64 + 2;
        let q_sq = c.q_i8.chunks(32).zip(&c.q_scales).map(|(q, &s)| {
            q.iter()
                .map(|&x| (i128::from(x) * i128::from(s)).pow(2))
                .sum::<i128>()
        });
        c.q_l2 = up(q_sq.sum());
        c.d_hat_l2 = (0..KERNEL_DOCS)
            .map(|d| {
                let sq = (0..n_blocks).map(|b| {
                    let (codes, zp, step) = c.block(d, b);
                    codes
                        .iter()
                        .map(|&x| (i128::from(zp) + i128::from(step) * i128::from(x + 128)).pow(2))
                        .sum::<i128>()
                });
                u32::try_from(up(sq.sum())).unwrap()
            })
            .collect();
    }

    /// Shifted codes, zero point and step of block `b` of doc `d`: a tile holds the 32 codes of
    /// each block as 8 groups of 4, interleaved over the 4 docs of a sub-tile.
    fn block(&self, d: usize, b: usize) -> (Vec<i32>, i16, u16) {
        use ultrafine_vec::simd::{SUBTILE_BLOCK_BYTES, TILE_BLOCK_BYTES, TILE_DOCS};
        let (tile, lane) = (d / TILE_DOCS, d % TILE_DOCS);
        let base = (tile * self.n_blocks + b) * TILE_BLOCK_BYTES
            + lane / 4 * SUBTILE_BLOCK_BYTES
            + lane % 4 * 4;
        let codes = (0..32)
            .map(|j| i32::from(self.codes[base + j / 4 * 16 + j % 4]))
            .collect();
        let at = (tile * self.n_blocks + b) * TILE_DOCS + lane;
        (codes, self.zps[at], self.steps[at])
    }

    /// The `--mode wrap` row of doc `d` with kernel score `v`.
    fn row(&self, d: usize, v: i64) -> String {
        fn csv<T: ToString>(xs: &[T]) -> String {
            xs.iter().map(T::to_string).collect::<Vec<_>>().join(",")
        }
        let blocks: Vec<String> = (0..self.n_blocks)
            .map(|b| {
                let (codes, zp, step) = self.block(d, b);
                let q = csv(&self.q_i8[b * 32..(b + 1) * 32]);
                format!("{}:{zp}:{step}:{q}:{}", self.q_scales[b], csv(&codes))
            })
            .collect();
        format!("{d}\t{v}\t{}\n", blocks.join(";"))
    }
}

/// The batch and filtered kernels of every tier of this CPU, at both accumulator widths, against
/// the exact sum of `asymBlockDotShifted` (`WrapOk`): exact at `I64`, and at `I32` exact or, for a
/// score outside `i32`, congruent modulo `2^32`. Where `EpilogueWidth::for_query` selects `I32`,
/// every score fits.
#[test]
fn differential_rust_vs_lean_wrapped_scores() {
    use ultrafine_vec::simd::{
        BatchQuery, EpilogueWidth, SimdTier, score_filtered_tracked_opts,
        score_tiles_batch_tracked_with_tier,
    };
    let mut st = 0x3214_2026_u64;
    // `(must be exact, exact score must fit)` per row.
    let mut want: Vec<(bool, bool)> = Vec::new();
    let mut payload = String::new();
    let mut selected = 0usize;
    let mut kernel_cases = Vec::new();
    for i in 0..12 {
        let n_blocks = [1, 2, 5][i % 3];
        // A query along the ones direction gives large scores; a random one gives small scores.
        let q_i8: Vec<i8> = (0..n_blocks * 32)
            .map(|_| {
                let x = draw(&mut st, 7) as i8;
                if i % 4 == 0 || draw(&mut st, 1) == 0 {
                    x
                } else {
                    -x
                }
            })
            .collect();
        let small = i % 2 == 1;
        let (step_bits, zp_bits, max_scale) = if small { (5, 10, 4) } else { (16, 16, 259) };
        kernel_cases.push(KernelCase::new(
            &mut st, n_blocks, step_bits, zp_bits, max_scale, q_i8,
        ));
    }
    // `32 * 127 * 255 * 63 * scale` crosses `2^31` between scales 32 and 33.
    for scale in [8, 31, 32, 33, 34, 40, 200] {
        kernel_cases.push(KernelCase::aligned(&mut st, scale));
    }
    for c in &kernel_cases {
        let n_blocks = c.n_blocks;
        let quads: Vec<i32> = c
            .q_i8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|q| i32::from_ne_bytes(q.map(|x| x as u8)))
            .collect();
        let sums: Vec<i32> = c
            .q_i8
            .chunks(32)
            .map(|q| q.iter().map(|&x| i32::from(x)).sum())
            .collect();
        let qhat_sums: Vec<i32> = sums.iter().zip(&c.q_scales).map(|(s, m)| s * m).collect();
        let bias: Vec<i32> = sums.iter().map(|s| 128 * s).collect();
        let max_dh = *c.d_hat_l2.iter().max().unwrap();
        let fits = EpilogueWidth::for_query(c.q_l2, 0, max_dh) == EpilogueWidth::I32;
        selected += usize::from(fits);
        let r_l2 = vec![0u32; KERNEL_DOCS];
        let view = BatchQuery {
            q_i8: &c.q_i8,
            q_quads: &quads,
            q_scales: &c.q_scales,
            qhat_sums: &qhat_sums,
            bias_128: &bias,
            q_l2: c.q_l2,
            q_res_l2: 0,
        };
        // Full tiles, and docs that the filtered kernel gathers one by one.
        let dense: Vec<usize> = (0..KERNEL_DOCS).collect();
        let sparse: Vec<usize> = (0..KERNEL_DOCS).step_by(5).collect();
        for tier in SimdTier::supported() {
            for width in [EpilogueWidth::I64, EpilogueWidth::I32] {
                let mut outs = [[(0i64, 0u64); KERNEL_DOCS]; 4];
                let mut refs: Vec<&mut [(i64, u64)]> =
                    outs.iter_mut().map(|o| o.as_mut_slice()).collect();
                score_tiles_batch_tracked_with_tier(
                    tier,
                    width,
                    0,
                    2,
                    KERNEL_DOCS,
                    n_blocks,
                    &c.codes,
                    &c.zps,
                    &c.steps,
                    &r_l2,
                    &c.d_hat_l2,
                    &[view; 4],
                    &mut refs,
                );
                assert!(outs.iter().all(|o| *o == outs[0]), "{tier:?} {width:?}");
                let mut scored: Vec<(usize, i64)> =
                    outs[0].iter().map(|o| o.0).enumerate().collect();
                for ids in [&dense, &sparse] {
                    let mut out = vec![(0i64, 0u64); ids.len()];
                    score_filtered_tracked_opts(
                        tier,
                        width,
                        i64::MIN,
                        ids,
                        0,
                        ids.len(),
                        n_blocks,
                        &c.codes,
                        &c.zps,
                        &c.steps,
                        &r_l2,
                        &c.d_hat_l2,
                        &c.q_i8,
                        &quads,
                        &c.q_scales,
                        &qhat_sums,
                        &bias,
                        c.q_l2,
                        0,
                        &mut out,
                    );
                    scored.extend(ids.iter().zip(&out).map(|(&d, o)| (d, o.0)));
                }
                // Tiers and widths mostly agree: Lean checks each distinct `(doc, score)` once.
                scored.sort_unstable();
                scored.dedup();
                for (d, v) in scored {
                    payload.push_str(&c.row(d, v));
                    want.push((width == EpilogueWidth::I64 || fits, fits));
                }
            }
        }
    }
    // The norm test selects `I32` for some cases and refuses it for others.
    assert!(selected > 3 && selected < kernel_cases.len(), "{selected}");

    // Control row: one off is not congruent.
    let zero = KernelCase::new(&mut st, 1, 1, 1, 1, vec![0; 32]);
    payload.push_str(&zero.row(0, 1));
    let verdicts = run_lean_lines("wrap", payload);
    let (last, body) = verdicts.split_last().unwrap();
    assert_eq!(last, "0\tFAIL\t1");
    let mut wrapped = 0usize;
    for (v, &(exact, fits)) in body.iter().zip(&want) {
        let f: Vec<&str> = v.split('\t').collect();
        let ok = f[1] == "EXACT" || f[1] == "WRAP" && !exact;
        assert!(
            ok && (!fits || f[2] == "1"),
            "{v}: exact={exact} fits={fits}"
        );
        wrapped += usize::from(f[1] == "WRAP");
    }
    // Tiers with an `i32` accumulator: NEON with `dotprod`, and AVX-512 VNNI.
    let has_i32 = SimdTier::supported().iter().any(|t| {
        let t = format!("{t:?}");
        t.contains("Dotprod") || t.contains("Avx512")
    });
    assert_eq!(wrapped > 0, has_i32, "{wrapped} wrapped scores");
}

/// `ultrafine-guard --mode sparse-layers`: the top `k` with the `k`-th tie class of the union
/// of each layer's own top `k` with ties, as slots in layer order.
fn run_lean_sparse_layers(k: usize, layers: &[Vec<(usize, u64)>]) -> Vec<usize> {
    let bin = lean_bin_path();
    assert!(bin.exists(), "Lean binary not found at {}", bin.display());
    let mut script = String::new();
    for layer in layers {
        script.push_str("L\n");
        for (slot, score) in layer {
            script.push_str(&format!("S\t{slot}\t{score}\n"));
        }
    }
    let mut child = Command::new(&bin)
        .args(["--mode", "sparse-layers", "--k", &k.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn ultrafine-guard --mode sparse-layers");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "ultrafine-guard --mode sparse-layers failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|l| l.strip_prefix("H\t").unwrap().parse().unwrap())
        .collect()
}

/// Sparse search with ties on a store whose rows span Main and several tail chunks (appends
/// under a held snapshot, with deletes and overwrites) returns the hits of Lean's `topTies`
/// over the union of per-layer candidates (`Spec.layout_layered_topTies_exact`). Lean's layers
/// are fixed id ranges, not the store's chunks: the theorem holds for any partition.
#[test]
fn differential_rust_layered_sparse_vs_lean_top_k_with_ties() {
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 33
    };
    let sparse = |next: &mut dyn FnMut() -> u64| {
        let mut idx: Vec<u32> = (0..1 + next() % 4).map(|_| (next() % 10) as u32).collect();
        idx.sort_unstable();
        idx.dedup();
        let ws = idx.iter().map(|_| 1 + (next() % 3) as u16).collect();
        SparseVector::new(idx, ws).unwrap()
    };
    let rec = |i: usize, sv: SparseVector| {
        UpsertRecord::new(vec![1.0, (i % 7) as f32, 0.5, -1.0])
            .with_id(rid(format!("r{i}")))
            .with_sparse(sv)
    };
    let store = VerifiedStore::in_memory(Some(4), Metric::Cosine).unwrap();
    let mut live: std::collections::BTreeMap<usize, SparseVector> = Default::default();
    let main: Vec<UpsertRecord> = (0..400)
        .map(|i| {
            let sv = sparse(&mut next);
            live.insert(i, sv.clone());
            rec(i, sv)
        })
        .collect();
    store.upsert(main).unwrap();
    let _pin = store.pin_version();
    for i in 400..2600 {
        let sv = sparse(&mut next);
        live.insert(i, sv.clone());
        store.upsert(vec![rec(i, sv)]).unwrap();
        if i % 11 == 0 {
            let old = (i * 7) % i;
            if live.remove(&old).is_some() {
                store.delete(&[rid(format!("r{old}"))]).unwrap();
            }
        }
        if i % 17 == 0 {
            let old = (i * 3) % i;
            if let Some(slot) = live.get_mut(&old) {
                let sv = sparse(&mut next);
                *slot = sv.clone();
                store.upsert(vec![rec(old, sv)]).unwrap();
            }
        }
    }
    for qi in 0..12 {
        let q = sparse(&mut next);
        let scored: Vec<(usize, u64)> = live
            .iter()
            .map(|(&i, sv)| (i, sv.dot(&q)))
            .filter(|&(_, s)| s > 0)
            .collect();
        let layers: Vec<Vec<(usize, u64)>> = scored.chunks(700).map(<[_]>::to_vec).collect();
        for k in [1, 3, 10, 50] {
            let opts = SearchOptions::default()
                .with_k(k)
                .with_ties(TiePolicy::IncludeAll);
            let mut rust: Vec<(usize, u64)> = store
                .search_sparse(&q, &sparse_of(&opts))
                .unwrap()
                .hits
                .into_iter()
                .map(|h| (h.id.name()[1..].parse().unwrap(), h.score))
                .collect();
            rust.sort_unstable();
            let score: std::collections::HashMap<usize, u64> = scored.iter().copied().collect();
            let mut lean: Vec<(usize, u64)> = run_lean_sparse_layers(k, &layers)
                .into_iter()
                .map(|s| (s, score[&s]))
                .collect();
            lean.sort_unstable();
            assert!(rust.len() >= k.min(scored.len()), "q{qi} k{k}");
            assert_eq!(rust, lean, "q{qi} k{k}");
        }
    }
}

/// One record of a store: id, group, stored codes, norm and sparse part.
struct StoredRow {
    id: RecordId,
    group: u64,
    codes: Vec<i16>,
    norm_q20: u64,
    sparse: SparseVector,
}

fn stored_rows(s: &VerifiedStore, sparse: &HashMap<RecordId, SparseVector>) -> Vec<StoredRow> {
    let page = s.list_page(None, 1 << 20, None, true).unwrap();
    page.records
        .into_iter()
        .zip(page.vectors.unwrap())
        .map(|(r, v)| StoredRow {
            id: r.id,
            group: r.payload["g"].as_u64().unwrap(),
            codes: v.codes,
            norm_q20: v.norm_q20,
            sparse: sparse[&r.id].clone(),
        })
        .collect()
}

/// The id as the number that Lean and `RecordId` order by.
fn id_number(id: RecordId) -> u128 {
    id.as_u64()
        .map_or_else(|| id.as_uuid().unwrap().as_u128(), u128::from)
}

/// The answer of `ultrafine-guard --mode search` to one line.
struct LeanSearch {
    refined: bool,
    tau: i64,
    sigma: i64,
    winners: usize,
    boundary: usize,
    top: Vec<u128>,
    ties: Vec<u128>,
}

fn parse_lean_search(line: &str) -> LeanSearch {
    let c: Vec<&str> = line.split('\t').collect();
    assert!(c.len() == 9 && c[1] == "OK", "{line}");
    let ids = |s: &str| -> Vec<u128> {
        s.split(',')
            .filter(|x| !x.is_empty())
            .map(|x| x.parse().unwrap())
            .collect()
    };
    LeanSearch {
        refined: c[2] == "1",
        tau: c[3].parse().unwrap(),
        sigma: c[4].parse().unwrap(),
        winners: c[5].parse().unwrap(),
        boundary: c[6].parse().unwrap(),
        top: ids(c[7]),
        ties: ids(c[8]),
    }
}

/// Store searches against Lean's `searchRun` (`Spec.checked_search_exact`): ids, ties and
/// certificate, for every metric and the hybrid key, filtered or not, with and without the
/// refinement pass. The guard first checks that the engine's intervals contain the exact keys. It
/// reads the documents in `list_page` order, which is not the slot order.
#[test]
fn differential_rust_vs_lean_whole_search() {
    const DIM: usize = 24;
    const N: usize = 330;
    let mut seed = 23u64;
    let mut unif = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut vector = |scale: f32| -> Vec<f32> { (0..DIM).map(|_| unif() * scale).collect() };
    // Three vectors that repeat, so that tie classes are larger than the refinement limit when
    // unfiltered and smaller when filtered; every 5th record is unique.
    let pool = [vector(1.0), vector(3.0), vector(0.4)];
    let sparse_pool: Vec<SparseVector> = (1..4u16)
        .map(|w| SparseVector::new(vec![0, u32::from(w)], vec![w, 2]).unwrap())
        .collect();
    let docs: Vec<(RecordId, Vec<f32>, u64, SparseVector)> = (0..N)
        .map(|i| {
            // Numbers and UUIDs, in an order unrelated to the slots.
            let n = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let id = if i % 4 == 0 {
                RecordId::from(n)
            } else {
                Uuid::from_u128(u128::from(n) << 64 | i as u128).into()
            };
            let v = if i % 5 == 0 {
                vector(1.5)
            } else {
                pool[i % 3].clone()
            };
            (id, v, (i / 3 % 4) as u64, sparse_pool[i / 2 % 3].clone())
        })
        .collect();
    let sparse_by_id: HashMap<RecordId, SparseVector> =
        docs.iter().map(|d| (d.0, d.3.clone())).collect();
    let store_of = |metric: Metric| {
        let s = VerifiedStore::options()
            .name("s")
            .dim(DIM)
            .metric(metric)
            .in_memory()
            .unwrap();
        for chunk in docs.chunks(97) {
            let recs = chunk.iter().map(|(id, v, g, sv)| {
                UpsertRecord::new(v.clone())
                    .with_id(*id)
                    .with_payload(payload!({ "g": *g }))
                    .with_sparse(sv.clone())
            });
            s.upsert(recs.collect()).unwrap();
        }
        s
    };
    let mut queries = vec![pool[0].clone(), vector(2.0), vector(1.0), vec![0.0; DIM]];
    queries.push(pool[1].iter().map(|x| -x).collect());
    let q_sparse = SparseVector::new(vec![0, 2], vec![3, 5]).unwrap();
    let ks = [1usize, 4, 30, 100, N, N + 5];

    // Searches in the order of the lines sent to Lean.
    struct Case {
        what: String,
        policy: TiePolicy,
        k: usize,
        total: usize,
        ids: Vec<u128>,
        cert: SearchCertificate,
    }
    let mut lines = String::new();
    let mut cases: Vec<Vec<Case>> = Vec::new();
    for kind in ["cosine", "dot", "l2", "hybrid"] {
        let store = store_of(match kind {
            "dot" => Metric::Dot,
            "l2" => Metric::L2,
            _ => Metric::Cosine,
        });
        let rows = stored_rows(&store, &sparse_by_id);
        assert_eq!(rows.len(), N);
        let codes: Vec<i16> = rows.iter().flat_map(|r| r.codes.iter().copied()).collect();
        let index = VerifiedIndex::from_i16_in_memory(DIM, codes).unwrap();
        let norms: Vec<u64> = rows.iter().map(|r| r.norm_q20).collect();
        let sparse: Vec<u64> = rows.iter().map(|r| r.sparse.dot(&q_sparse)).collect();
        for (qn, q) in queries.iter().enumerate() {
            // The query as the store quantizes it: the codes and norm of a record with its vector.
            let qs = VerifiedStore::in_memory(Some(DIM), Metric::Dot).unwrap();
            qs.upsert(vec![UpsertRecord::new(q.clone()).with_id(rid("q"))])
                .unwrap();
            let page = qs.list_page(None, 1, None, true).unwrap();
            let q_int = page.vectors.unwrap().pop().unwrap();
            let key = match kind {
                "cosine" => SearchKey::Cosine,
                "dot" => SearchKey::Dot(&norms),
                "l2" => SearchKey::L2(&norms, q_int.norm_q20),
                _ => SearchKey::Hybrid(&sparse, 7, 2),
            };
            let (shift, limit, seen) = search_rows(&index, &q_int.codes, key).unwrap();
            for filtered in [false, true] {
                let tokens: Vec<String> = rows
                    .iter()
                    .zip(&seen)
                    .filter(|(r, _)| !filtered || r.group == 1)
                    .map(|(r, s)| {
                        let ((v1, e1), (v2, e2)) = (s.first, s.second);
                        format!("{}:{}:{v1}:{e1}:{v2}:{e2}", id_number(r.id), s.key)
                    })
                    .collect();
                for k in ks {
                    let total = tokens.len();
                    let eff_k = k.min(total);
                    lines.push_str(&format!(
                        "{}\t{eff_k}\t{limit}\t{shift}\t{}\n",
                        cases.len(),
                        tokens.join(" ")
                    ));
                    let policies = [
                        TiePolicy::Cut,
                        TiePolicy::IncludeAll,
                        TiePolicy::IncludeUpTo(k + 2),
                    ];
                    let case = |policy: TiePolicy| {
                        let opts = SearchOptions::default()
                            .with_k(k)
                            .with_ties(policy)
                            .with_filter(filtered.then(|| FilterExpr::eq("g", json!(1))));
                        let (ids, cert) = if kind == "hybrid" {
                            let r = store
                                .search_hybrid(q, &q_sparse, &hybrid_of(&opts, 7, 2))
                                .unwrap();
                            (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
                        } else {
                            let r = store.search(q, &opts).unwrap();
                            (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
                        };
                        let what = format!("{kind} q{qn} k={k} filtered={filtered} {policy:?}");
                        Case {
                            what,
                            policy,
                            k: eff_k,
                            total,
                            ids,
                            cert,
                        }
                    };
                    cases.push(policies.map(case).into());
                }
            }
        }
    }

    let (mut refined, mut tied, mut decided) = (0, 0, 0);
    for (line, cases) in run_lean_lines("search", lines).iter().zip(&cases) {
        let lean = parse_lean_search(line);
        refined += usize::from(lean.refined);
        tied += usize::from(!lean.ties.is_empty());
        decided += usize::from(lean.winners > 0 && lean.boundary > 0);
        for c in cases {
            let what = &c.what;
            let take = match c.policy {
                TiePolicy::Cut => 0,
                TiePolicy::IncludeUpTo(cap) => lean.ties.len().min(cap - c.k),
                _ => lean.ties.len(),
            };
            let want: Vec<u128> = [&lean.top[..], &lean.ties[..take]].concat();
            assert_eq!(c.ids, want, "{what}");
            assert_eq!(c.cert.ties_beyond_k, lean.ties.len() - take, "{what}");
            assert_eq!((c.cert.tau, c.cert.sigma), (lean.tau, lean.sigma), "{what}");
            assert_eq!(c.cert.sure_winners_count, lean.winners, "{what}");
            assert_eq!(c.cert.boundary_rescore_count, lean.boundary, "{what}");
            let pruned = c.total - lean.winners - lean.boundary;
            assert_eq!(c.cert.pruned_count, pruned, "{what}");
        }
    }
    // Every branch of the last pass is reached.
    assert!(
        refined > 20 && cases.len() - refined > 20 && tied > 20 && decided > 20,
        "{refined} refined, {tied} tied, {decided} with winners and boundary, of {}",
        cases.len()
    );
}
