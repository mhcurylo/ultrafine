//! Differential tests between Rust (`ultrafine-vec`) and the compiled zero-axiom Lean 4 kernel
//! (`ultrafine-guard`): every mode except `scores` and `dot-blockwise`. `lean/Ultrafine/Spec.lean`
//! says what each mode compares.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use ultrafine_vec::INLINE;

use serde_json::json;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::engine::certify_topk_scores;
use ultrafine_vec::engine::lean_bridge::{SearchKey, search_rows};
use ultrafine_vec::quantize_f32_to_i16;
use ultrafine_vec::{
    FilterExpr, Metric, RecordId, SearchCertificate, SearchOptions, SparseVector, TiePolicy,
    UpsertRecord, Uuid, VerifiedStore, payload,
};

mod common;
use common::ids::{IdName, rid, rids};
use common::rows::{self, Query, Rows};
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

/// Edge cases (`k = 0` and empty score lists) match `certifyTopK` (`Spec.topk_zero`,
/// `Spec.topk_nil`) bit-for-bit on both `certify_topk_scores` and `VerifiedIndex`.
#[test]
fn differential_rust_vs_lean_topk_empty_and_zero() {
    let cases: Vec<Vec<(i64, u64)>> = vec![
        vec![],
        vec![(10, 2)],
        vec![(-10, 2)],
        vec![(100, 3), (0, 0), (-50, 7)],
    ];
    for k in [0usize, 1, 2, 5] {
        let lean_results = run_lean_topk(k, &cases);
        for (ci, (row, lean)) in cases.iter().zip(lean_results.iter()).enumerate() {
            let rust = certify_topk_scores(k, row);
            assert_eq!(rust.tau, lean.0, "tau mismatch case={ci} k={k}");
            assert_eq!(rust.sigma, lean.1, "sigma mismatch case={ci} k={k}");
            assert_eq!(rust.pruned_count, lean.2, "pruned mismatch case={ci} k={k}");
            assert_eq!(rust.sure_winners, lean.3, "W_sure mismatch case={ci} k={k}");
            assert_eq!(rust.boundary, lean.4, "B mismatch case={ci} k={k}");
        }
    }

    let dim = 32;
    let docs = gen_vectors(20, dim, 991);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
    let mut q_i16 = vec![0i16; dim];
    quantize_f32_to_i16(&docs[..dim], &mut q_i16).unwrap();

    // k = 0 on non-empty index against Lean.
    let scores = idx.tracked_scores_i16(&q_i16).unwrap();
    let lean_k0 = &run_lean_topk(0, &[scores])[0];
    let res_k0 = idx.search_i16(&q_i16, 0, INLINE).unwrap();
    assert!(res_k0.indices.is_empty());
    assert_eq!((res_k0.cert.tau, res_k0.cert.sigma), (lean_k0.0, lean_k0.1));
    assert_eq!(res_k0.cert.pruned_count, lean_k0.2);
    assert_eq!(res_k0.cert.sure_winners_count, lean_k0.3.len());
    assert_eq!(res_k0.cert.boundary_rescore_count, lean_k0.4.len());

    // Empty allowed_ids for k = 0 and k = 5 against Lean.
    for k in [0usize, 5] {
        let lean_empty = &run_lean_topk(k, &[vec![]])[0];
        let res_empty = idx.search_filtered_i16(&q_i16, &[], k, INLINE).unwrap();
        assert!(res_empty.indices.is_empty());
        assert_eq!(
            (res_empty.cert.tau, res_empty.cert.sigma),
            (lean_empty.0, lean_empty.1)
        );
        assert_eq!(res_empty.cert.pruned_count, lean_empty.2);
        assert_eq!(res_empty.cert.sure_winners_count, lean_empty.3.len());
        assert_eq!(res_empty.cert.boundary_rescore_count, lean_empty.4.len());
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
    use ultrafine_vec::engine::lean_bridge::{block_over_step, block_step};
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
        let d = if i.is_multiple_of(2) { -mag } else { mag };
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
    // Multi-block merged bounds (`BlockBound::over`, used by `IntMap::push_ids`).
    for i in 0..80 {
        let n_blocks = [2usize, 3, 4][i % 3];
        let blocks: Vec<Vec<(u64, u32)>> = (0..n_blocks)
            .map(|b| {
                let base = draw(&mut st, 38);
                let len = [1, 5, 16, 32][(i + b) % 4];
                (0..len)
                    .map(|_| {
                        let n = (base + draw(&mut st, 22)).min((1 << 40) - 1);
                        (n, draw(&mut st, 32) as u32)
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[(u64, u32)]> = blocks.iter().map(Vec::as_slice).collect();
        let all_docs: Vec<(u64, u32)> = blocks.iter().flatten().copied().collect();
        let mag = draw(&mut st, 36) as i64;
        let d = if i.is_multiple_of(2) { -mag } else { mag };
        let a = draw(&mut st, 41) as i64;
        for l2 in [false, true] {
            let (lo, hi, m, _) = block_over_step(l2, a, &refs, 0, d, i64::MIN);
            let n = i128::from(if d < 0 { lo } else { hi });
            let key = n * i128::from(d);
            let key = if l2 { i128::from(a) * key - m } else { key };
            let s0 = min_shift(key, 0);
            for shift in [s0, s0 + 2] {
                let q = i64::try_from(key >> shift).unwrap();
                for cut in [q + 1, q + 2, q + 3, i64::MIN] {
                    rows.push(Case {
                        kind: if l2 { format!("L,{a}") } else { "D".into() },
                        shift,
                        d,
                        cut,
                        out: block_over_step(l2, a, &refs, shift, d, cut),
                        docs: all_docs.clone(),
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

/// The tile reject of the hybrid scan equals the Lean specification (`HybridBlockOk`): the tile's
/// sparse score bound `s_max` covers every doc of the tile, and the drop is the strict skip at
/// `w_d * d + c * s_max`. `hybridBlockOk_skips` then shows that every dropped doc fails its own
/// test. Inputs span the engine's ranges, zero-sparse tiles, wide `u64` sparse scores, and cutoffs
/// straddling the skip boundary.
#[test]
fn differential_rust_vs_lean_hybrid_block_skips() {
    use ultrafine_vec::engine::lean_bridge::hybrid_block_step;
    struct Case {
        w_d: u32,
        c: u128,
        shift: u32,
        d: i64,
        cut: i64,
        scores: Vec<u64>,
        out: (u64, bool),
    }
    let row = |i: usize, c: &Case| {
        let scores: Vec<String> = c.scores.iter().map(ToString::to_string).collect();
        let (s_max, skip) = c.out;
        format!(
            "{i}\t{}\t{}\t{}\t{s_max}\t{}\t{}\t{}\t{}\n",
            c.w_d,
            c.c,
            c.shift,
            c.d,
            cut_str(c.cut),
            u8::from(skip),
            scores.join(" ")
        )
    };
    let s_ref_sq = 32767u128 * 32767u128;
    let mut st = 0x4b1d_2026_u64;
    let mut rows = Vec::new();
    for i in 0..400 {
        let len = [1, 2, 7, 15, 16][i % 5];
        let scores: Vec<u64> = if i % 4 == 0 {
            vec![0; len]
        } else {
            let bits = if i % 3 == 0 { 64 } else { 24 };
            (0..len)
                .map(|j| if j % 3 == 0 { 0 } else { draw(&mut st, bits) })
                .collect()
        };
        let mag = draw(&mut st, 36) as i64;
        let d = if i.is_multiple_of(2) { -mag } else { mag };
        let w_d = if i % 17 == 0 {
            0
        } else {
            draw(&mut st, 32) as u32
        };
        let w_s = if i % 19 == 0 {
            0
        } else {
            draw(&mut st, 32) as u32
        };
        let c = u128::from(w_s) * s_ref_sq;
        let (s_max, _) = hybrid_block_step(w_d, c, &scores, 0, d, i64::MIN);
        let key = i128::from(w_d) * i128::from(d) + (c as i128) * i128::from(s_max);
        let s0 = min_shift(key, 0);
        for shift in [s0, s0 + 3] {
            let q = i64::try_from(key >> shift).unwrap();
            for cut in [q + 1, q + 2, q + 3, i64::MIN] {
                rows.push(Case {
                    w_d,
                    c,
                    shift,
                    d,
                    cut,
                    out: hybrid_block_step(w_d, c, &scores, shift, d, cut),
                    scores: scores.clone(),
                });
            }
        }
    }
    let skipped = rows.iter().filter(|c| c.out.1).count();
    assert!(skipped * 10 > rows.len(), "{skipped} of {}", rows.len());
    assert!(skipped * 10 < rows.len() * 9, "{skipped} of {}", rows.len());

    // Control rows: `s_max` excluding the largest sparse score, and a flipped decision.
    let c = rows
        .iter()
        .find(|r| r.out.0 > 0 && r.out.0 < u64::MAX && r.cut != i64::MIN)
        .unwrap();
    let (s_max, skip) = c.out;
    let controls = [
        Case {
            scores: vec![s_max, s_max + 1],
            out: (s_max, skip),
            ..*c
        },
        Case {
            scores: c.scores.clone(),
            out: (s_max, !skip),
            ..*c
        },
    ];
    let payload: String = rows
        .iter()
        .chain(&controls)
        .enumerate()
        .map(|(i, c)| row(i, c))
        .collect();
    let verdicts = run_lean_lines("hybrid-block", payload);
    let (body, last) = verdicts.split_at(rows.len());
    for (i, (v, c)) in body.iter().zip(&rows).enumerate() {
        assert!(v.ends_with("\tOK"), "{v} for {}", row(i, c));
    }
    assert!(last[0].contains("\tFAIL\t0\t"), "{}", last[0]);
    assert!(last[1].contains("\tFAIL\t1\t0"), "{}", last[1]);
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

/// One query and a few docs for the kernels, with rounded-up norms of the reconstructions.
struct KernelCase {
    rows: Rows,
    q: Query,
}

const KERNEL_DOCS: usize = 32;

type DocBlock = ([u8; 32], i16, u16);

impl KernelCase {
    /// Steps below `2^step_bits`, zero points below `2^zp_bits` and query scales up to `max_scale`.
    fn new(st: &mut u64, step_bits: u32, zp_bits: u32, max_scale: u64, q_i8: &[[i8; 32]]) -> Self {
        let mut below = |n: u64| {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*st >> 33) % n
        };
        let docs = (0..KERNEL_DOCS)
            .map(|_| {
                let block = |_: &_| {
                    (
                        std::array::from_fn(|_| below(256) as u8),
                        (below(1 << zp_bits) as i32 - (1 << (zp_bits - 1))) as i16,
                        below(1 << step_bits) as u16,
                    )
                };
                q_i8.iter().map(block).collect()
            })
            .collect();
        let query = q_i8
            .iter()
            .map(|&q| (q, 1 + below(max_scale) as i32))
            .collect();
        Self::with_norms(docs, query)
    }

    /// Every doc is a multiple `step * 255` of the ones vector and the query is `127 * scale` times
    /// it, so the score of the doc of largest norm is the product of the norms.
    fn aligned(st: &mut u64, scale: i32) -> Self {
        let docs = (0..KERNEL_DOCS)
            .map(|d| {
                let last = d + 1 == KERNEL_DOCS;
                vec![([255; 32], 0, if last { 63 } else { draw(st, 6) as u16 })]
            })
            .collect();
        Self::with_norms(docs, vec![([127; 32], scale)])
    }

    fn with_norms(docs: Vec<Vec<DocBlock>>, query: Vec<([i8; 32], i32)>) -> Self {
        let up = |sq: i128| (sq as f64).sqrt() as u64 + 2;
        let q_sq = query.iter().map(|(q, s)| {
            q.iter()
                .map(|&x| (i128::from(x) * i128::from(*s)).pow(2))
                .sum::<i128>()
        });
        let q_l2 = up(q_sq.sum());
        let d_hat_l2 = docs
            .iter()
            .map(|doc| {
                let sq = doc.iter().map(|(codes, zp, step)| {
                    codes
                        .iter()
                        .map(|&c| (i128::from(*zp) + i128::from(*step) * i128::from(c)).pow(2))
                        .sum::<i128>()
                });
                u32::try_from(up(sq.sum())).unwrap()
            })
            .collect();
        Self {
            rows: Rows::new(docs, vec![0; KERNEL_DOCS], d_hat_l2),
            q: Query::new(query, q_l2, 0),
        }
    }

    /// The `--mode wrap` row of doc `d` with kernel score `v`.
    fn row(&self, d: usize, v: i64) -> String {
        fn csv<T: ToString>(xs: &[T]) -> String {
            xs.iter().map(T::to_string).collect::<Vec<_>>().join(",")
        }
        let blocks: Vec<String> = self.rows.blocks[d]
            .iter()
            .zip(&self.q.blocks)
            .map(|((codes, zp, step), (q, scale))| {
                let shifted = codes.map(|c| i32::from(c) - 128);
                format!("{scale}:{zp}:{step}:{}:{}", csv(q), csv(&shifted))
            })
            .collect();
        format!("{d}\t{v}\t{}\n", blocks.join(";"))
    }
}

/// The kernels of every tier of this CPU against the exact sum of `asymBlockDotShifted`
/// (`WrapOk`), for single queries and batches: exact at `I64`; at `I32` exact or, for a score
/// outside `i32`, congruent modulo `2^32`. Where `EpilogueWidth::for_query` selects `I32`,
/// every score fits.
#[test]
fn differential_rust_vs_lean_wrapped_scores() {
    use ultrafine_vec::simd::SimdTier;
    use ultrafine_vec::simd::rows::{BatchBufs, Docs, EpilogueWidth, RowBatch};
    let mut st = 0x3214_2026_u64;
    // `(must be exact, exact score must fit)` per row.
    let mut want: Vec<(bool, bool)> = Vec::new();
    let mut payload = String::new();
    let mut selected = 0usize;
    let mut kernel_cases = Vec::new();
    for i in 0..12 {
        // A query along the ones direction gives large scores; a random one gives small scores.
        let q_i8: Vec<[i8; 32]> = (0..[1, 2, 5][i % 3])
            .map(|_| {
                std::array::from_fn(|_| {
                    let x = draw(&mut st, 7) as i8;
                    if i % 4 == 0 || draw(&mut st, 1) == 0 {
                        x
                    } else {
                        -x
                    }
                })
            })
            .collect();
        let small = i % 2 == 1;
        let (step_bits, zp_bits, max_scale) = if small { (5, 10, 4) } else { (16, 16, 259) };
        kernel_cases.push(KernelCase::new(
            &mut st, step_bits, zp_bits, max_scale, &q_i8,
        ));
    }
    // `32 * 127 * 255 * 63 * scale` crosses `2^31` between scales 32 and 33.
    for scale in [8, 31, 32, 33, 34, 40, 200] {
        kernel_cases.push(KernelCase::aligned(&mut st, scale));
    }
    let ids: Vec<usize> = (0..KERNEL_DOCS).step_by(5).collect();
    let mut bufs = BatchBufs::new();
    for c in &kernel_cases {
        let (rows, q) = (c.rows.view(), &c.q.row);
        let max_dh = *c.rows.d_hat_l2.iter().max().unwrap();
        let fits = EpilogueWidth::for_query(q.q_l2, 0, max_dh) == EpilogueWidth::I32;
        selected += usize::from(fits);
        for tier in SimdTier::supported() {
            let mut out = [(0i64, 0u64); KERNEL_DOCS];
            rows.score(tier, q, max_dh, 0, &mut out);
            let mut some = vec![(0i64, 0u64); ids.len()];
            rows.score_ids(tier, q, max_dh, i64::MIN, &ids, &mut some);
            let single = out.iter().enumerate().chain(ids.iter().copied().zip(&some));
            let mut scored: Vec<(usize, i64, bool)> = single.map(|(d, o)| (d, o.0, true)).collect();
            // A norm bound of 0 selects `I32`, the largest one `I64`: cover single-query
            // `values` / `gather_values` as well as `RowBatch` across `Q = 2, 3, 4` and `tops`.
            let mut vals = [0i64; KERNEL_DOCS];
            let mut gvals = vec![0i64; ids.len()];
            for (max_norm, exact) in [(u32::MAX, true), (0, fits)] {
                rows.values(tier, q, max_norm, 0, &mut vals);
                rows.gather_values(tier, q, max_norm, &ids, &mut gvals);
                scored.extend(vals.iter().enumerate().map(|(d, &v)| (d, v, exact)));
                scored.extend(ids.iter().copied().zip(&gvals).map(|(d, &v)| (d, v, exact)));
                for nq in [2usize, 3, 4] {
                    let batch = RowBatch::new(tier, std::iter::repeat_n(q, nq), max_norm);
                    for docs in [Docs::From(0), Docs::Ids(&ids)] {
                        let (count, id): (_, &dyn Fn(usize) -> usize) = match docs {
                            Docs::From(_) => (KERNEL_DOCS, &|j| j),
                            Docs::Ids(_) => (ids.len(), &|j| ids[j]),
                        };
                        let outs = batch.score(&rows, docs, count, &mut bufs);
                        assert!(
                            outs.iter().all(|o| o[..count] == outs[0][..count]),
                            "{tier:?} nq={nq}"
                        );
                        let score_vals: Vec<i64> = outs[0][..count].iter().map(|o| o.0).collect();
                        let (bvals, btops) = batch.values(&rows, docs, count, &mut bufs);
                        for qi in 0..nq {
                            assert_eq!(&bvals[qi][..count], &score_vals[..], "{tier:?} nq={nq}");
                            for (t, tile) in bvals[qi][..count]
                                .chunks(ultrafine_vec::simd::TILE_DOCS)
                                .enumerate()
                            {
                                let want_top = *tile.iter().max().unwrap();
                                assert_eq!(
                                    btops[qi][t], want_top,
                                    "tile top mismatch {tier:?} nq={nq} tile={t}"
                                );
                            }
                        }
                        scored.extend(
                            score_vals
                                .iter()
                                .enumerate()
                                .map(|(j, &v)| (id(j), v, exact)),
                        );
                    }
                }
            }
            // The kernels mostly agree: Lean checks each distinct result once.
            scored.sort_unstable();
            scored.dedup();
            for (d, v, exact) in scored {
                payload.push_str(&c.row(d, v));
                want.push((exact, fits));
            }
        }
    }
    // The norm test selects `I32` for some cases and refuses it for others.
    assert!(selected > 3 && selected < kernel_cases.len(), "{selected}");

    // Control row: one off is not congruent.
    let zero = KernelCase::new(&mut st, 1, 1, 1, &[[0; 32]]);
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
    assert_eq!(
        wrapped > 0,
        rows::has_i32_batch(),
        "{wrapped} wrapped scores"
    );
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
    let ks = [0usize, 1, 4, 30, 100, N, N + 5];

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
    let flat_queries: Vec<f32> = queries.iter().flatten().copied().collect();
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
        // Precompute batched search outputs (Cut policy) for dense metrics to verify `search_batch`.
        struct BatchCut {
            k: usize,
            flt: Option<u64>,
            ids: Vec<Vec<u128>>,
            certs: Vec<SearchCertificate>,
        }
        let mut batch_cut: Vec<BatchCut> = Vec::new();
        if kind != "hybrid" {
            for flt in [None, Some(1u64), Some(99u64)] {
                for k in [0usize, 4, N + 5] {
                    let opts = SearchOptions::default()
                        .with_k(k)
                        .with_ties(TiePolicy::Cut)
                        .with_filter(flt.map(|g| FilterExpr::eq("g", json!(g))));
                    let rs = store.search_batch(&flat_queries, DIM, &opts).unwrap();
                    let ids = rs
                        .iter()
                        .map(|r| r.hits.iter().map(|h| id_number(h.id)).collect())
                        .collect();
                    let certs = rs.into_iter().map(|r| r.cert).collect();
                    batch_cut.push(BatchCut { k, flt, ids, certs });
                }
            }
        }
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
            // `None` = unfiltered, `Some(1)` = non-empty filter, `Some(99)` = empty filter.
            for flt in [None, Some(1u64), Some(99u64)] {
                let tokens: Vec<String> = rows
                    .iter()
                    .zip(&seen)
                    .filter(|(r, _)| flt.is_none_or(|g| r.group == g))
                    .map(|(r, s)| {
                        let ((v1, e1), (v2, e2)) = (s.first, s.second);
                        format!("{}:{}:{v1}:{e1}:{v2}:{e2}", id_number(r.id), s.key)
                    })
                    .collect();
                let k_list: &[usize] = if flt == Some(99) { &[0, 4, 10] } else { &ks };
                for &k in k_list {
                    let total = tokens.len();
                    let eff_k = k.min(total);
                    // Send raw `k` (including `k = 0` and `k > total`) directly to Lean.
                    lines.push_str(&format!(
                        "{}\t{k}\t{limit}\t{shift}\t{}\n",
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
                            .with_filter(flt.map(|g| FilterExpr::eq("g", json!(g))));
                        let (ids, cert) = if kind == "hybrid" {
                            let r = store
                                .search_hybrid(q, &q_sparse, &hybrid_of(&opts, 7, 2))
                                .unwrap();
                            (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
                        } else {
                            let r = store.search(q, &opts).unwrap();
                            (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
                        };
                        let what = format!("{kind} q{qn} k={k} flt={flt:?} {policy:?}");
                        Case {
                            what,
                            policy,
                            k: eff_k,
                            total,
                            ids,
                            cert,
                        }
                    };
                    let mut group: Vec<Case> = policies.map(case).into();
                    if let Some(bc) = batch_cut.iter().find(|bc| bc.k == k && bc.flt == flt) {
                        group.push(Case {
                            what: format!("{kind} batch q{qn} k={k} flt={flt:?}"),
                            policy: TiePolicy::Cut,
                            k: eff_k,
                            total,
                            ids: bc.ids[qn].clone(),
                            cert: bc.certs[qn].clone(),
                        });
                    }
                    cases.push(group);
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
                TiePolicy::IncludeUpTo(cap) => lean.ties.len().min(cap.saturating_sub(c.k)),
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

/// Whole-search differential check exercising `shift > 0` across Dot, L2, and Hybrid (high norms
/// and weights) plus tombstones (`DeadMask`).
#[test]
fn differential_rust_vs_lean_whole_search_shifted_and_tombstoned() {
    const DIM: usize = 32;
    const N: usize = 160;
    let mut seed = 77u64;
    let mut unif = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut vector = |scale: f32| -> Vec<f32> { (0..DIM).map(|_| unif() * scale).collect() };
    let sp_hi = SparseVector::new(vec![0, 1, 2], vec![60_000, 55_000, 50_000]).unwrap();
    let sp_lo = SparseVector::new(vec![0, 2], vec![12_000, 15_000]).unwrap();
    let q_sparse = SparseVector::new(vec![0, 1, 2], vec![60_000, 50_000, 40_000]).unwrap();
    // Doc 1 (never deleted by `step_by(5)`) holds the store's maximum norm (~5.66e5, norm_q20
    // ~5.93e11 < 2^40), so `store` and the live-only `VerifiedIndex` compute the exact same shift,
    // with `shift > 0` for Dot, L2, and Hybrid.
    let docs: Vec<(RecordId, Vec<f32>, u64, SparseVector)> = (0..N)
        .map(|i| {
            let id = RecordId::from((i as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95));
            let v = if i == 1 {
                vec![1.0e5f32; DIM]
            } else {
                vector(2.5e4)
            };
            let sv = if i.is_multiple_of(3) {
                sp_hi.clone()
            } else {
                sp_lo.clone()
            };
            (id, v, (i % 3) as u64, sv)
        })
        .collect();
    let sparse_by_id: HashMap<RecordId, SparseVector> =
        docs.iter().map(|d| (d.0, d.3.clone())).collect();
    let deleted: Vec<RecordId> = docs.iter().step_by(5).map(|d| d.0).collect();
    let q = vector(2.5e4);
    let (w_dense, w_sparse) = (1_000_000_000u32, 1_000_000_000u32);

    let mut shifts_seen = [0u32; 3];
    let mut lines = String::new();
    let mut expected: Vec<(String, usize, Vec<u128>, SearchCertificate)> = Vec::new();
    for (mi, kind) in ["dot", "l2", "hybrid"].into_iter().enumerate() {
        let store = VerifiedStore::options()
            .name("sh")
            .dim(DIM)
            .metric(match kind {
                "dot" => Metric::Dot,
                "l2" => Metric::L2,
                _ => Metric::Cosine,
            })
            .in_memory()
            .unwrap();
        let recs: Vec<UpsertRecord> = docs
            .iter()
            .map(|(id, v, g, sv)| {
                UpsertRecord::new(v.clone())
                    .with_id(*id)
                    .with_payload(payload!({ "g": *g }))
                    .with_sparse(sv.clone())
            })
            .collect();
        store.upsert(recs).unwrap();
        // Tombstone 20% of docs -> `DeadMask` scan path (>= 50% visible).
        store.delete(&deleted).unwrap();

        let rows = stored_rows(&store, &sparse_by_id);
        assert_eq!(rows.len(), N - deleted.len());
        let codes: Vec<i16> = rows.iter().flat_map(|r| r.codes.iter().copied()).collect();
        let index = VerifiedIndex::from_i16_in_memory(DIM, codes).unwrap();
        let norms: Vec<u64> = rows.iter().map(|r| r.norm_q20).collect();
        let sparse: Vec<u64> = rows.iter().map(|r| r.sparse.dot(&q_sparse)).collect();

        let qs = VerifiedStore::in_memory(Some(DIM), Metric::Dot).unwrap();
        qs.upsert(vec![UpsertRecord::new(q.clone()).with_id(rid("q"))])
            .unwrap();
        let q_int = qs
            .list_page(None, 1, None, true)
            .unwrap()
            .vectors
            .unwrap()
            .pop()
            .unwrap();
        let key = match kind {
            "dot" => SearchKey::Dot(&norms),
            "l2" => SearchKey::L2(&norms, q_int.norm_q20),
            _ => SearchKey::Hybrid(&sparse, w_dense, w_sparse),
        };
        let (shift, limit, seen) = search_rows(&index, &q_int.codes, key).unwrap();
        shifts_seen[mi] = shift;

        let tokens: Vec<String> = rows
            .iter()
            .zip(&seen)
            .map(|(r, s)| {
                let ((v1, e1), (v2, e2)) = (s.first, s.second);
                format!("{}:{}:{v1}:{e1}:{v2}:{e2}", id_number(r.id), s.key)
            })
            .collect();
        for k in [0usize, 1, 7, 30] {
            lines.push_str(&format!(
                "{}\t{k}\t{limit}\t{shift}\t{}\n",
                expected.len(),
                tokens.join(" ")
            ));
            let opts = SearchOptions::default().with_k(k).with_ties(TiePolicy::Cut);
            let (ids, cert) = if kind == "hybrid" {
                let r = store
                    .search_hybrid(&q, &q_sparse, &hybrid_of(&opts, w_dense, w_sparse))
                    .unwrap();
                (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
            } else {
                let r = store.search(&q, &opts).unwrap();
                (r.hits.iter().map(|h| id_number(h.id)).collect(), r.cert)
            };
            expected.push((
                format!("{kind} k={k} shift={shift}"),
                tokens.len(),
                ids,
                cert,
            ));
        }
    }
    assert!(
        shifts_seen[0] > 0 && shifts_seen[1] > 0 && shifts_seen[2] > 0,
        "expected shift > 0 for dot, l2, hybrid; got {shifts_seen:?}"
    );
    for (line, (what, total, ids, cert)) in run_lean_lines("search", lines).iter().zip(&expected) {
        let lean = parse_lean_search(line);
        assert_eq!(ids, &lean.top, "{what}");
        assert_eq!(cert.ties_beyond_k, lean.ties.len(), "{what}");
        assert_eq!((cert.tau, cert.sigma), (lean.tau, lean.sigma), "{what}");
        assert_eq!(cert.sure_winners_count, lean.winners, "{what}");
        assert_eq!(cert.boundary_rescore_count, lean.boundary, "{what}");
        assert_eq!(
            cert.pruned_count,
            total - lean.winners - lean.boundary,
            "{what}"
        );
    }
}

/// Run a stateful script through `ultrafine-guard --mode <mode>`, returning all stdout lines.
fn run_lean_script(mode: &str, script: String) -> Vec<String> {
    let bin = lean_bin_path();
    assert!(bin.exists(), "Lean binary not found at {}", bin.display());
    let mut child = Command::new(&bin)
        .args(["--mode", mode])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn ultrafine-guard --mode {mode}: {e}"));
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(script.as_bytes()));
    let output = child.wait_with_output().unwrap();
    let written = writer.join().unwrap();
    assert!(
        output.status.success(),
        "ultrafine-guard --mode {mode} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    written.unwrap();
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
}

fn join_csv<T: std::fmt::Display>(xs: &[T]) -> String {
    xs.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Exact weighted RRF (`rrf_fuse`) against Lean `sumTerms` + `Frac.before` (`Spec/Rrf.lean`):
/// hit order, id tie-breaks (including 128-bit UUIDs), exact rational values `(num, den)`,
/// reduced fractions, zero weights, list-order permutations, and limit boundaries.
#[test]
fn differential_rust_vs_lean_rrf() {
    use ultrafine_vec::{RankedList, rrf_fuse};

    let mk = |w: u32, ids: &[u128]| RankedList {
        ids: ids
            .iter()
            .map(|&n| {
                u64::try_from(n).map_or_else(|_| RecordId::from(Uuid::from_u128(n)), RecordId::from)
            })
            .collect(),
        weight: w,
    };

    // Edge cases: empty, single empty list, limit = 0, exact ties, near-ties, zero weights,
    // 128-bit UUID tie-breaks, and list-order permutations.
    let tie_a = vec![mk(1, &[9, 20, 10]), mk(1, &[10, 21, 9])];
    let tie_rev: Vec<RankedList> = tie_a.iter().cloned().rev().collect();
    let big_lo: u128 = (1u128 << 80) | 7;
    let big_hi: u128 = (1u128 << 80) | 9;
    let mut cases: Vec<(u32, usize, Vec<RankedList>)> = vec![
        (60, 5, vec![]),
        (60, 5, vec![mk(1, &[])]),
        (60, 0, vec![mk(1, &[1, 2, 3])]),
        (60, 10, vec![mk(2, &[10, 20]), mk(1, &[20, 10])]),
        (60, 10, tie_a),
        (60, 10, tie_rev),
        (1, 2, vec![mk(3, &[1, 2]), mk(1, &[2]), mk(9, &[])]),
        (60, 5, vec![mk(0, &[50, 10, 30])]),
        (60, 5, vec![mk(0, &[50, 10]), mk(2, &[10, 50])]),
        (
            60,
            10,
            vec![mk(1, &[big_hi, big_lo]), mk(1, &[big_lo, big_hi])],
        ),
    ];

    // Randomized multi-list cases across M = 1..=5, varied k, weights (including 0), and limits,
    // plus reversed list-order twins for permutation invariance.
    let mut st = 0x5252_4631_u64;
    for ci in 0usize..70 {
        let m = 1 + (draw(&mut st, 4) % 5) as usize;
        let k = match ci % 5 {
            0 => 1,
            1 => 2,
            2 => 10,
            3 => 60,
            _ => 100,
        };
        let mut lists = Vec::with_capacity(m);
        for _ in 0..m {
            let mut pool: Vec<u128> = (1..=20).collect();
            for i in (1..pool.len()).rev() {
                let j = (draw(&mut st, 8) as usize) % (i + 1);
                pool.swap(i, j);
            }
            let len = (draw(&mut st, 6) as usize) % 16;
            pool.truncate(len);
            let w = match draw(&mut st, 4) % 6 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 7,
                _ => 25,
            };
            lists.push(mk(w, &pool));
        }
        let lim = match ci % 4 {
            0 => 0,
            1 => 3,
            2 => 8,
            _ => 50,
        };
        if ci.is_multiple_of(3) && m >= 2 {
            let mut perm = lists.clone();
            perm.reverse();
            cases.push((k, lim, perm));
        }
        cases.push((k, lim, lists));
    }

    let mut payload = String::new();
    for (qi, (k, lim, lists)) in cases.iter().enumerate() {
        let encoded: Vec<String> = lists
            .iter()
            .map(|l| {
                let ids: Vec<u128> = l.ids.iter().map(|&id| id_number(id)).collect();
                format!("{}:{}", l.weight, join_csv(&ids))
            })
            .collect();
        payload.push_str(&format!("{qi}\t{k}\t{lim}\t{}\n", encoded.join(";")));
    }

    let lines = run_lean_lines("rrf", payload);
    for (qi, ((k, lim, lists), line)) in cases.iter().zip(&lines).enumerate() {
        let rust = rrf_fuse(lists, *k, *lim).unwrap();
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 2, "rrf line {qi}: {line}");
        let lean_items: Vec<(u128, u128, u128)> = if cols[1].is_empty() {
            Vec::new()
        } else {
            cols[1]
                .split(',')
                .map(|tok| {
                    let p: Vec<&str> = tok.split(':').collect();
                    (
                        p[0].parse().unwrap(),
                        p[1].parse().unwrap(),
                        p[2].parse().unwrap(),
                    )
                })
                .collect()
        };
        assert_eq!(rust.len(), lean_items.len(), "rrf case {qi} len");
        for (hit, &(lid, lnum, lden)) in rust.iter().zip(&lean_items) {
            assert_eq!(id_number(hit.id), lid, "rrf case {qi} id");
            assert!(hit.den > 0, "rrf case {qi} den > 0");
            assert_eq!(gcd_u128(hit.num, hit.den), 1, "rrf case {qi} reduced");
            assert_eq!(
                hit.num * lden,
                lnum * hit.den,
                "rrf case {qi} fraction value"
            );
        }
    }
}

/// TTL read-time expiry, exact `now == expires_at_ms` boundary, clock rewind before vs after
/// `purge_expired` (`purge_sound` + `purge_complete`), `update_payload`, `delete`, `compact`,
/// `clear`, and disk reopen against Lean `Wal/Model.lean` (`--mode ttl`).
#[test]
fn differential_rust_vs_lean_ttl() {
    use std::sync::Arc;
    use tempfile::TempDir;
    use ultrafine_vec::ManualClock;

    const DIM: usize = 4;
    let vec_for = |vtag: usize| -> Vec<f32> {
        let a = (vtag % 17) as f32 + 1.0;
        let b = ((vtag * 7) % 13) as f32 - 6.0;
        vec![a, b, 1.0, -0.5]
    };
    let make_payload = |vtag: usize, ptag: usize, exp: Option<u64>| match exp {
        Some(e) => payload!({ "v": vtag, "p": ptag, "expires_at_ms": e }),
        None => payload!({ "v": vtag, "p": ptag }),
    };
    let exp_tok = |exp: Option<u64>| exp.map_or_else(|| "-".to_string(), |e| e.to_string());

    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("ttl_store");
    let clock = Arc::new(ManualClock::new(100));
    let mut store = VerifiedStore::options()
        .name("ttl")
        .dim(DIM)
        .metric(Metric::Cosine)
        .open_or_create(&dir)
        .unwrap();
    store.set_clock(Arc::clone(&clock) as Arc<dyn ultrafine_vec::Clock>);

    let ids = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"];
    let mut script = String::new();
    // Expected observations in exact script order: either `V` (visible list) or `P` (purge count).
    enum TtlObs {
        Visible(u64, Vec<String>),
        Purge(u64, usize),
    }
    let mut obs: Vec<TtlObs> = Vec::new();
    let mut ptag_seq = 1usize;
    let mut vtag_seq = 1usize;

    let record_read = |store: &VerifiedStore,
                       clock: &ManualClock,
                       now: u64,
                       script: &mut String,
                       obs: &mut Vec<TtlObs>| {
        clock.set(now);
        script.push_str(&format!("R\t{now}\n"));
        let listed: Vec<String> = store
            .list(None, None)
            .unwrap()
            .into_iter()
            .map(|r| {
                format!(
                    "{}:{}:{}",
                    r.id.name(),
                    r.payload["v"].as_u64().unwrap(),
                    r.payload["p"].as_u64().unwrap()
                )
            })
            .collect();
        // Also verify `get` and `search` agree with `list` at this instant.
        let listed_names: std::collections::BTreeSet<String> = listed
            .iter()
            .map(|s| s.split(':').next().unwrap().to_string())
            .collect();
        for id in &ids {
            assert_eq!(
                store.get(rid(id)).unwrap().is_some(),
                listed_names.contains(*id),
                "get vs list mismatch for {id} at t={now}"
            );
        }
        let sr = store
            .search(
                &[1.0f32, 0.0, 1.0, 0.0],
                &SearchOptions::default().with_k(20),
            )
            .unwrap();
        let search_names: std::collections::BTreeSet<String> =
            sr.hits.iter().map(|h| h.id.name()).collect();
        assert_eq!(search_names, listed_names, "search vs list at t={now}");
        obs.push(TtlObs::Visible(now, listed));
    };

    // Initial upserts: permanent, expiring at exact boundaries 100, 150, 200, 250, 300.
    let init: [(&str, Option<u64>); 6] = [
        ("r0", None),
        ("r1", Some(100)),
        ("r2", Some(150)),
        ("r3", Some(200)),
        ("r4", Some(250)),
        ("r5", Some(300)),
    ];
    for (id, exp) in init {
        let (v, p) = (vtag_seq, ptag_seq);
        vtag_seq += 1;
        ptag_seq += 1;
        store
            .upsert(vec![
                UpsertRecord::new(vec_for(v))
                    .with_id(rid(id))
                    .with_payload(make_payload(v, p, exp)),
            ])
            .unwrap();
        script.push_str(&format!("U\t{id}\t{v}\t{p}\t{}\n", exp_tok(exp)));
    }

    // Exact boundary check: at t = 99 r1 is visible; at t = 100 r1 is expired (e <= t).
    record_read(&store, &clock, 99, &mut script, &mut obs);
    record_read(&store, &clock, 100, &mut script, &mut obs);
    // Rewind before purge: r1 becomes visible again.
    record_read(&store, &clock, 50, &mut script, &mut obs);

    // Update payload on expired record r2 at t = 150 (returns false, logs nothing) and on
    // visible record r3 at t = 150 (succeeds, extends expiry to 400).
    clock.set(150);
    let p_ext = ptag_seq;
    ptag_seq += 1;
    assert!(store.get(rid("r2")).unwrap().is_none());
    assert!(
        !store
            .update_payload(rid("r2"), make_payload(0, p_ext, Some(500)))
            .unwrap()
    );
    let v_r3 = store.get(rid("r3")).unwrap().unwrap().payload["v"]
        .as_u64()
        .unwrap() as usize;
    assert!(
        store
            .update_payload(rid("r3"), make_payload(v_r3, p_ext, Some(400)))
            .unwrap()
    );
    script.push_str(&format!("P\tr3\t{p_ext}\t400\n"));

    // Purge at t = 160 (purges r1@100 and r2@150), then verify reads at t = 160, 200, AND rewind
    // to t = 50 (purged r1/r2 stay gone: `purge_complete`).
    clock.set(160);
    let purged1 = store.purge_expired().unwrap();
    assert_eq!(purged1, 2);
    script.push_str("G\t160\n");
    obs.push(TtlObs::Purge(160, purged1));
    record_read(&store, &clock, 160, &mut script, &mut obs);
    record_read(&store, &clock, 50, &mut script, &mut obs);

    // Randomized phase with upserts, deletes, payload updates, compact, reopen, and purges.
    let mut st = 0x7711_2026_u64;
    let mut now = 160u64;
    for step in 0usize..80 {
        let id = ids[(draw(&mut st, 4) as usize) % ids.len()];
        match draw(&mut st, 4) % 9 {
            0..=3 => {
                let exp = match draw(&mut st, 3) % 4 {
                    0 => None,
                    1 => Some(now),
                    2 => Some(now + 20 + (draw(&mut st, 6) % 60)),
                    _ => Some(now.saturating_sub(10)),
                };
                let (v, p) = (vtag_seq, ptag_seq);
                vtag_seq += 1;
                ptag_seq += 1;
                store
                    .upsert(vec![
                        UpsertRecord::new(vec_for(v))
                            .with_id(rid(id))
                            .with_payload(make_payload(v, p, exp)),
                    ])
                    .unwrap();
                script.push_str(&format!("U\t{id}\t{v}\t{p}\t{}\n", exp_tok(exp)));
            }
            4 => {
                store.delete(&[rid(id)]).unwrap();
                script.push_str(&format!("D\t{id}\n"));
            }
            5 => {
                let exp = if draw(&mut st, 1) == 0 {
                    None
                } else {
                    Some(now + 30)
                };
                let p = ptag_seq;
                ptag_seq += 1;
                clock.set(now);
                let cur_v = store
                    .get(rid(id))
                    .unwrap()
                    .map_or(0, |r| r.payload["v"].as_u64().unwrap() as usize);
                if store
                    .update_payload(rid(id), make_payload(cur_v, p, exp))
                    .unwrap()
                {
                    script.push_str(&format!("P\t{id}\t{p}\t{}\n", exp_tok(exp)));
                }
            }
            6 => {
                now += 25;
                clock.set(now);
                let n = store.purge_expired().unwrap();
                script.push_str(&format!("G\t{now}\n"));
                obs.push(TtlObs::Purge(now, n));
            }
            7 => {
                store.compact().unwrap();
                script.push_str("K\n");
            }
            _ => {
                // Reopen from disk to check WAL/segment expiry persistence.
                store.close().unwrap();
                store = VerifiedStore::options().load(&dir).unwrap();
                store.set_clock(Arc::clone(&clock) as Arc<dyn ultrafine_vec::Clock>);
            }
        }
        if step.is_multiple_of(7) {
            record_read(&store, &clock, now, &mut script, &mut obs);
            record_read(&store, &clock, now + 40, &mut script, &mut obs);
            clock.set(now);
        }
        if step == 55 {
            store.clear().unwrap();
            script.push_str("X\n");
            record_read(&store, &clock, now, &mut script, &mut obs);
        }
    }
    record_read(&store, &clock, now + 500, &mut script, &mut obs);

    let out = run_lean_script("ttl", script);
    assert_eq!(out.len(), obs.len());
    for (line, expected) in out.iter().zip(&obs) {
        let cols: Vec<&str> = line.split('\t').collect();
        match expected {
            TtlObs::Visible(t, entries) => {
                assert_eq!(cols[0], "V", "{line}");
                assert_eq!(cols[1].parse::<u64>().unwrap(), *t, "{line}");
                let lean_entries: Vec<String> = if cols.get(2).is_none_or(|s| s.is_empty()) {
                    Vec::new()
                } else {
                    cols[2].split(' ').map(str::to_string).collect()
                };
                assert_eq!(entries, &lean_entries, "visible mismatch at t={t}");
            }
            TtlObs::Purge(t, count) => {
                assert_eq!(cols, ["P", &t.to_string(), &count.to_string()]);
            }
        }
    }
}

fn copy_dir_without_lock(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == ".lock" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(name);
        if from.is_dir() {
            copy_dir_without_lock(&from, &to);
        } else {
            std::fs::copy(&from, &to).unwrap();
        }
    }
}

/// Crash-atomic multi-op WAL calls (`CALL_END` whole-call recovery, `Spec/Calls.lean`):
/// truncate the real WAL at every frame boundary, in the middle and before the last byte of every
/// frame, and inside the header;
/// reopen via `VerifiedStore::options().load` and compare against Lean `encodeCalls` +
/// `recoverWhole` + `replay` (`--mode calls`).
#[test]
fn differential_rust_vs_lean_wal_calls() {
    use tempfile::TempDir;
    use ultrafine_vec::disk::manifest::read_manifest;
    use ultrafine_vec::disk::wal::WAL_HEADER_LEN;

    const DIM: usize = 4;
    let vec_for = |v: usize| vec![(v + 1) as f32, -(v as f32), 0.5, 1.0];
    let rec = |id: &str, v: usize, p: usize| {
        UpsertRecord::new(vec_for(v))
            .with_id(rid(id))
            .with_payload(payload!({ "v": v, "p": p }))
    };

    let tmp = TempDir::new().unwrap();
    let src_dir = tmp.path().join("calls_src");
    let store = VerifiedStore::options()
        .name("calls")
        .dim(DIM)
        .metric(Metric::Cosine)
        .wal_max_ops(10_000)
        .open_or_create(&src_dir)
        .unwrap();

    // 9 API calls (22 WAL frames total): multi-record upserts, single upsert, update_payload,
    // multi-record overwrite + insert, multi-record delete, clear, and post-clear calls.
    let mut script = String::new();
    store
        .upsert(vec![rec("a", 1, 10), rec("b", 2, 20), rec("c", 3, 30)])
        .unwrap();
    script.push_str("C\tU:a:1:10;U:b:2:20;U:c:3:30\n");

    store.upsert(vec![rec("d", 4, 40)]).unwrap();
    script.push_str("C\tU:d:4:40\n");

    assert!(
        store
            .update_payload(rid("b"), payload!({ "v": 2, "p": 21 }))
            .unwrap()
    );
    script.push_str("C\tP:b:21\n");

    store
        .upsert(vec![
            rec("a", 5, 50),
            rec("e", 6, 60),
            rec("f", 7, 70),
            rec("g", 8, 80),
            rec("h", 9, 90),
        ])
        .unwrap();
    script.push_str("C\tU:a:5:50;U:e:6:60;U:f:7:70;U:g:8:80;U:h:9:90\n");

    assert_eq!(store.delete(&[rid("c"), rid("e"), rid("g")]).unwrap(), 3);
    script.push_str("C\tD:c;D:e;D:g\n");

    store
        .upsert(vec![rec("i", 10, 100), rec("j", 11, 110)])
        .unwrap();
    script.push_str("C\tU:i:10:100;U:j:11:110\n");

    store.clear().unwrap();
    script.push_str("C\tX\n");

    store
        .upsert(vec![
            rec("k", 12, 120),
            rec("l", 13, 130),
            rec("m", 14, 140),
            rec("n", 15, 150),
        ])
        .unwrap();
    script.push_str("C\tU:k:12:120;U:l:13:130;U:m:14:140;U:n:15:150\n");

    assert_eq!(store.delete(&[rid("l"), rid("m")]).unwrap(), 2);
    script.push_str("C\tD:l;D:m\n");

    store.close().unwrap();

    // Parse exact frame byte boundaries in the WAL file.
    let manifest = read_manifest(&src_dir).unwrap();
    let wal_bytes = std::fs::read(src_dir.join(&manifest.wal_file)).unwrap();
    let mut frame_starts = Vec::new();
    let mut frame_ends = Vec::new();
    let mut off = WAL_HEADER_LEN;
    while off < wal_bytes.len() {
        frame_starts.push(off);
        let body_len = u32::from_le_bytes(wal_bytes[off..off + 4].try_into().unwrap()) as usize;
        off += 4 + body_len + 4;
        frame_ends.push(off);
    }
    assert_eq!(off, wal_bytes.len());
    assert_eq!(frame_ends.len(), 22);

    // Build crash cuts: every exact frame boundary, and the middle and last byte of every frame.
    let mut cuts: Vec<(String, usize, usize)> = Vec::new();
    for n in 0..=frame_ends.len() {
        let byte_cut = if n == 0 {
            WAL_HEADER_LEN
        } else {
            frame_ends[n - 1]
        };
        cuts.push((format!("frame_{n}"), byte_cut, n));
    }
    for f in 0..frame_ends.len() {
        let mid = frame_starts[f] + (frame_ends[f] - frame_starts[f]) / 2;
        cuts.push((format!("torn_mid_{f}"), mid, f));
        cuts.push((format!("torn_end_{f}"), frame_ends[f] - 1, f));
    }

    let mut rust_out: Vec<(String, String)> = Vec::new();
    for (tag, byte_cut, lean_frames) in &cuts {
        script.push_str(&format!("T\t{tag}\t{lean_frames}\n"));
        let dst = tmp.path().join(format!("cut_{tag}"));
        copy_dir_without_lock(&src_dir, &dst);
        std::fs::write(dst.join(&manifest.wal_file), &wal_bytes[..*byte_cut]).unwrap();
        let reopened = VerifiedStore::options().load(&dst).unwrap();
        let entries: Vec<String> = reopened
            .list(None, None)
            .unwrap()
            .into_iter()
            .map(|r| {
                format!(
                    "{}:{}:{}",
                    r.id.name(),
                    r.payload["v"].as_u64().unwrap(),
                    r.payload["p"].as_u64().unwrap()
                )
            })
            .collect();
        rust_out.push((tag.clone(), entries.join(" ")));
    }

    let lean_out = run_lean_script("calls", script);
    assert_eq!(lean_out.len(), rust_out.len());
    for (line, (tag, rust_live)) in lean_out.iter().zip(&rust_out) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols[0], "O", "{line}");
        assert_eq!(cols[1], tag.as_str(), "{line}");
        let lean_live = cols.get(2).copied().unwrap_or("");
        assert_eq!(rust_live, lean_live, "crash recovery mismatch at cut {tag}");
    }
}

/// Cauchy-Schwarz L2 norm bounds and Stage-1 / Stage-1.5 exactness (`Spec/Dot.lean`,
/// `--mode dot-l2`) across sub-block, multi-block, extreme (`i16::MIN`/`i16::MAX` spikes),
/// and random `i16` vectors.
#[test]
fn differential_rust_vs_lean_dot_l2() {
    use ultrafine_vec::engine::lean_bridge::dot_l2_rows;

    let mut st = 0xD071_2026_u64;
    let mut payload = String::new();
    let mut real_rows = 0usize;
    let mut control_line = String::new();

    for dim in [1usize, 17, 32, 33, 64, 65, 130] {
        let mut spike = vec![0i16; dim];
        spike[dim - 1] = i16::MAX;
        let mut docs: Vec<Vec<i16>> = vec![
            vec![0i16; dim],
            vec![i16::MAX; dim],
            vec![i16::MIN; dim],
            (0..dim)
                .map(|j| {
                    if j.is_multiple_of(2) {
                        i16::MIN
                    } else {
                        i16::MAX
                    }
                })
                .collect(),
            spike,
        ];
        for d in 0usize..7 {
            let bits = if d.is_multiple_of(2) { 6 } else { 15 };
            let v: Vec<i16> = (0..dim)
                .map(|_| {
                    let mag = draw(&mut st, bits) as i16;
                    if draw(&mut st, 1) == 0 { mag } else { -mag }
                })
                .collect();
            docs.push(v);
        }
        let flat: Vec<i16> = docs.iter().flat_map(|v| v.iter().copied()).collect();
        let index = VerifiedIndex::from_i16_in_memory(dim, flat).unwrap();

        let queries: [Vec<i16>; 3] = [
            (0..dim)
                .map(|j| {
                    if j.is_multiple_of(2) {
                        i16::MIN
                    } else {
                        i16::MAX
                    }
                })
                .collect(),
            (0..dim)
                .map(|_| {
                    let mag = draw(&mut st, 15) as i16;
                    if draw(&mut st, 1) == 0 { mag } else { -mag }
                })
                .collect(),
            vec![i16::MIN; dim],
        ];

        for (qi, q) in queries.iter().enumerate() {
            let rows = dot_l2_rows(&index, q).unwrap();
            for (di, r) in rows.iter().enumerate() {
                let id = format!("d{dim}_q{qi}_r{di}");
                payload.push_str(&format!(
                    "{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    join_csv(&r.q_padded),
                    join_csv(&r.q_hat),
                    join_csv(&r.d_padded),
                    join_csv(&r.d_hat),
                    r.q_l2,
                    r.r_l2,
                    r.q_res_l2,
                    r.d_hat_l2,
                    r.stage1.0,
                    r.stage1.1,
                    r.stage15.0,
                    r.stage15.1,
                ));
                real_rows += 1;
                if control_line.is_empty() && r.stage1.1 > 0 {
                    control_line = format!(
                        "ctrl\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                        join_csv(&r.q_padded),
                        join_csv(&r.q_hat),
                        join_csv(&r.d_padded),
                        join_csv(&r.d_hat),
                        r.q_l2,
                        r.r_l2,
                        r.q_res_l2,
                        r.d_hat_l2,
                        r.stage1.0,
                        r.stage1.1 - 1,
                        r.stage15.0,
                        r.stage15.1,
                    );
                }
            }
        }
    }
    assert!(!control_line.is_empty());
    payload.push_str(&control_line);

    let lines = run_lean_lines("dot-l2", payload);
    assert_eq!(lines.len(), real_rows + 1);
    let (last, body) = lines.split_last().unwrap();
    for line in body {
        assert!(line.ends_with("\tOK"), "dot-l2 check failed: {line}");
    }
    assert!(
        last.starts_with("ctrl\tFAIL\t"),
        "control must fail: {last}"
    );
}

/// Multi-segment streaming scan (`search_segments_f32`, single-threaded and multi-threaded
/// parallel with atomic shared cutoffs) against Lean `scanSegmented` + `scanSegmentedRev` +
/// `certifyTopK` (`Spec/Streaming.lean`, `--mode streaming`).
#[test]
fn differential_rust_vs_lean_streaming_segments() {
    use std::num::NonZeroUsize;
    use ultrafine_vec::engine::search_segments_f32;

    let parallel = NonZeroUsize::new(4);
    let mut payload = String::new();
    let mut expected: Vec<(String, usize, SearchCertificate)> = Vec::new();
    let mut non_refined_checked = 0usize;

    // Part A: 3 uneven segments (73 + 19 + 148 = 240 docs, dim 64), unfiltered and filtered
    // (including one empty segment filter), across k = 0, 1, 5, 17, 50, total, total + 10.
    const DIM_A: usize = 64;
    let s0 = VerifiedIndex::from_f32_in_memory(DIM_A, &gen_vectors(73, DIM_A, 11)).unwrap();
    let s1 = VerifiedIndex::from_f32_in_memory(DIM_A, &gen_vectors(19, DIM_A, 22)).unwrap();
    let s2 = VerifiedIndex::from_f32_in_memory(DIM_A, &gen_vectors(148, DIM_A, 33)).unwrap();
    let segs_a = [&s0, &s1, &s2];
    let q_a = gen_vectors(2, DIM_A, 44);
    let a0: Vec<usize> = (0..73).step_by(3).collect();
    let a1: Vec<usize> = Vec::new(); // empty segment filter
    let a2: Vec<usize> = (1..148).step_by(2).collect();
    let allowed_a: [&[usize]; 3] = [&a0, &a1, &a2];

    for (fi, allowed) in [None, Some(&allowed_a[..])].into_iter().enumerate() {
        let total: usize = match allowed {
            None => 73 + 19 + 148,
            Some(a) => a.iter().map(|x| x.len()).sum(),
        };
        for k in [0usize, 1, 5, 17, 50, total, total + 10] {
            let r1 = search_segments_f32(&segs_a, allowed, &q_a, k, INLINE).unwrap();
            let r4 = search_segments_f32(&segs_a, allowed, &q_a, k, parallel).unwrap();
            assert_eq!(r1.len(), r4.len());
            for (qi, (a, b)) in r1.iter().zip(&r4).enumerate() {
                assert_eq!(a.indices, b.indices, "A fi={fi} k={k} q={qi} indices");
                assert_eq!(
                    a.raw_scores_i64, b.raw_scores_i64,
                    "A fi={fi} k={k} q={qi} scores"
                );
                assert_eq!(a.cert, b.cert, "A fi={fi} k={k} q={qi} cert");
                let mut q_i16 = vec![0i16; DIM_A];
                quantize_f32_to_i16(&q_a[qi * DIM_A..(qi + 1) * DIM_A], &mut q_i16).unwrap();
                let seg_strs: Vec<String> = segs_a
                    .iter()
                    .enumerate()
                    .map(|(si, ix)| {
                        let tv = match allowed {
                            None => ix.tracked_scores_i16(&q_i16).unwrap(),
                            Some(al) => ix.tracked_scores_filtered_i16(&q_i16, al[si]).unwrap(),
                        };
                        tv.iter()
                            .map(|(v, e)| format!("{v}:{e}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect();
                let eff_k = k.min(total);
                let qid = format!("A_f{fi}_k{k}_q{qi}");
                payload.push_str(&format!("{qid}\t{eff_k}\t{}\n", seg_strs.join("|")));
                expected.push((qid, total, a.cert.clone()));
            }
        }
    }

    // Part B: 3 segments totaling 8400 >= SCAN_PAR_MIN_DOCS (8192), dim 32, exercising real
    // rayon multi-threaded scanning with atomic shared cutoffs.
    const DIM_B: usize = 32;
    let p0 = VerifiedIndex::from_f32_in_memory(DIM_B, &gen_vectors(3100, DIM_B, 55)).unwrap();
    let p1 = VerifiedIndex::from_f32_in_memory(DIM_B, &gen_vectors(1700, DIM_B, 66)).unwrap();
    let p2 = VerifiedIndex::from_f32_in_memory(DIM_B, &gen_vectors(3600, DIM_B, 77)).unwrap();
    let segs_b = [&p0, &p1, &p2];
    let q_b = gen_vectors(1, DIM_B, 88);
    let mut q_b_i16 = vec![0i16; DIM_B];
    quantize_f32_to_i16(&q_b, &mut q_b_i16).unwrap();
    let total_b = 3100 + 1700 + 3600;
    let seg_b_strs: Vec<String> = segs_b
        .iter()
        .map(|ix| {
            ix.tracked_scores_i16(&q_b_i16)
                .unwrap()
                .iter()
                .map(|(v, e)| format!("{v}:{e}"))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let seg_b_joined = seg_b_strs.join("|");
    for k in [1usize, 10, 25] {
        let r1 = search_segments_f32(&segs_b, None, &q_b, k, INLINE).unwrap();
        let r4 = search_segments_f32(&segs_b, None, &q_b, k, parallel).unwrap();
        assert_eq!(r1[0].indices, r4[0].indices, "B k={k} indices");
        assert_eq!(r1[0].raw_scores_i64, r4[0].raw_scores_i64, "B k={k} scores");
        assert_eq!(r1[0].cert, r4[0].cert, "B k={k} cert");
        let qid = format!("B_k{k}");
        payload.push_str(&format!("{qid}\t{k}\t{seg_b_joined}\n"));
        expected.push((qid, total_b, r4[0].cert.clone()));
    }

    let lines = run_lean_lines("streaming", payload);
    for (line, (qid, total, cert)) in lines.iter().zip(&expected) {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 6, "streaming line: {line}");
        assert_eq!(cols[0], qid.as_str());
        assert_eq!(cols[1], "OK", "streaming failed: {line}");
        let lean_tau: i64 = cols[2].parse().unwrap();
        let lean_sigma: i64 = cols[3].parse().unwrap();
        let lean_w = parse_csv_usize(cols[4]);
        let lean_b = parse_csv_usize(cols[5]);
        if lean_b.len() <= 64 {
            non_refined_checked += 1;
            assert_eq!((cert.tau, cert.sigma), (lean_tau, lean_sigma), "{qid}");
            assert_eq!(cert.sure_winners_count, lean_w.len(), "{qid}");
            assert_eq!(cert.boundary_rescore_count, lean_b.len(), "{qid}");
            assert_eq!(
                cert.pruned_count,
                total - lean_w.len() - lean_b.len(),
                "{qid}"
            );
        } else {
            assert!(
                cert.sure_winners_count + cert.boundary_rescore_count
                    <= lean_w.len() + lean_b.len(),
                "{qid}"
            );
        }
    }
    assert!(
        non_refined_checked >= 25,
        "expected unrefined streaming checks, got {non_refined_checked}"
    );
}

/// Persisted delta chunks past `DELTA_MIN` (chunk creation, non-merging chunks, partial merge,
/// full merge, automatic disk fold into new Main, post-fold chunk, clear + full checkpoint, and
/// disk reopen in both RAM and mmap modes) against Lean `Wal/Delta.lean` (`--mode delta`).
#[test]
fn differential_rust_vs_lean_delta_chunks() {
    use tempfile::TempDir;

    const DIM: usize = 8;
    const BASE: usize = 1024;
    let vec_for = |vtag: usize| -> Vec<f32> {
        (0..DIM)
            .map(|d| ((((vtag * 131 + d * 17) % 41) as f32) - 20.0) + 0.25)
            .collect()
    };
    let ref_codes = |vtag: usize| -> Vec<i16> {
        let qs = VerifiedStore::in_memory(Some(DIM), Metric::Cosine).unwrap();
        qs.upsert(vec![UpsertRecord::new(vec_for(vtag)).with_id(rid("q"))])
            .unwrap();
        qs.list_page(None, 1, None, true)
            .unwrap()
            .vectors
            .unwrap()
            .pop()
            .unwrap()
            .codes
    };
    let dirs = |dir: &std::path::Path, prefix: &str| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.starts_with(prefix))
            .collect();
        v.sort();
        v
    };

    // Precompute quantized codes for every vector tag (0..40) to prove vector integrity across
    // payload patches, chunk merges, and disk folds.
    let code_table: Vec<Vec<i16>> = (0..40).map(ref_codes).collect();
    let code_to_tag: HashMap<Vec<i16>, usize> = code_table
        .iter()
        .enumerate()
        .map(|(t, c)| (c.clone(), t))
        .collect();
    assert_eq!(code_to_tag.len(), code_table.len());

    for mmap in [false, true] {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("delta_store");
        let mut store = VerifiedStore::options()
            .name("delta")
            .dim(DIM)
            .metric(Metric::Cosine)
            .mmap(mmap)
            .wal_max_ops(50_000)
            .open_or_create(&dir)
            .unwrap();

        let mut script = String::new();
        let mut snapshots: Vec<(String, Vec<String>)> = Vec::new();
        let mut ptag_seq = 1usize;

        // Track 80 representative ids spanning untouched Main, overwritten/patched/deleted Main,
        // and chunk-added ids.
        let mut tracked: Vec<String> = (0..60).map(|i| format!("k{i}")).collect();
        tracked.extend((1024..1044).map(|i| format!("k{i}")));
        let tracked_csv = tracked.join(",");

        let record_query = |store: &VerifiedStore,
                            label: &str,
                            script: &mut String,
                            snapshots: &mut Vec<(String, Vec<String>)>| {
            script.push_str(&format!("Q\t{tracked_csv}\n"));
            // Export all live records with exact vectors in one page to verify both vector and
            // payload tags without storing the vector tag inside the payload.
            let page = store.list_page(None, 1 << 20, None, true).unwrap();
            let by_name: HashMap<String, (usize, u64)> = page
                .records
                .into_iter()
                .zip(page.vectors.unwrap())
                .map(|(r, v)| {
                    (
                        r.id.name(),
                        (code_to_tag[&v.codes], r.payload["p"].as_u64().unwrap()),
                    )
                })
                .collect();
            let got: Vec<String> = tracked
                .iter()
                .filter_map(|id| by_name.get(id).map(|(vt, pt)| format!("{id}={vt}:{pt}")))
                .collect();
            snapshots.push((label.to_string(), got));
        };

        // Base Main: BASE = 1024 records (`>= DELTA_MIN`).
        let mut base_recs = Vec::with_capacity(BASE);
        for i in 0..BASE {
            let id = format!("k{i}");
            let vt = i % code_table.len();
            let pt = ptag_seq;
            ptag_seq += 1;
            base_recs.push(
                UpsertRecord::new(vec_for(vt))
                    .with_id(rid(&id))
                    .with_payload(payload!({ "p": pt })),
            );
            script.push_str(&format!("M\tU:{id}:{vt}:{pt}\n"));
        }
        store.upsert(base_recs).unwrap();
        store.checkpoint().unwrap();
        let mut cur_main = dirs(&dir, "gen_");
        assert_eq!(cur_main.len(), 1);
        assert!(dirs(&dir, "delta_").is_empty());
        record_query(&store, "base", &mut script, &mut snapshots);

        let mut next_new = BASE;
        let mut lean_chunks = 0usize;
        let mut max_chunks = 0usize;
        let mut saw_partial_merge = false;
        let mut saw_full_merge = false;
        let mut saw_fold = false;

        // Run a controlled delta batch: `n_new` inserts, `n_over` overwrites, `n_patch` payload
        // updates, `n_del` deletes, then checkpoint + reopen.
        let mut run_phase =
            |label: &str,
             n_new: usize,
             over_range: std::ops::Range<usize>,
             patch_range: std::ops::Range<usize>,
             del_range: std::ops::Range<usize>,
             store: &mut VerifiedStore,
             script: &mut String,
             snapshots: &mut Vec<(String, Vec<String>)>| {
                script.push_str("NEW\n");
                let mut batch = Vec::new();
                for _ in 0..n_new {
                    let id = format!("k{next_new}");
                    next_new += 1;
                    let vt = next_new % code_table.len();
                    let pt = ptag_seq;
                    ptag_seq += 1;
                    batch.push(
                        UpsertRecord::new(vec_for(vt))
                            .with_id(rid(&id))
                            .with_payload(payload!({ "p": pt })),
                    );
                    script.push_str(&format!("W\tU:{id}:{vt}:{pt}\n"));
                }
                for idx in over_range {
                    let id = format!("k{idx}");
                    let vt = (idx + ptag_seq) % code_table.len();
                    let pt = ptag_seq;
                    ptag_seq += 1;
                    batch.push(
                        UpsertRecord::new(vec_for(vt))
                            .with_id(rid(&id))
                            .with_payload(payload!({ "p": pt })),
                    );
                    script.push_str(&format!("W\tU:{id}:{vt}:{pt}\n"));
                }
                if !batch.is_empty() {
                    store.upsert(batch).unwrap();
                }
                for idx in patch_range {
                    let id = format!("k{idx}");
                    let pt = ptag_seq;
                    ptag_seq += 1;
                    let _ = store
                        .update_payload(rid(&id), payload!({ "p": pt }))
                        .unwrap();
                    script.push_str(&format!("W\tP:{id}:{pt}\n"));
                }
                let del_ids: Vec<RecordId> = del_range
                    .map(|idx| {
                        let id = format!("k{idx}");
                        script.push_str(&format!("W\tD:{id}\n"));
                        rid(&id)
                    })
                    .collect();
                if !del_ids.is_empty() {
                    store.delete(&del_ids).unwrap();
                }
                store.checkpoint().unwrap();

                let new_main = dirs(&dir, "gen_");
                let new_deltas = dirs(&dir, "delta_");
                if new_main != cur_main {
                    // Folded into a new Main generation.
                    lean_chunks += 1;
                    script.push_str(&format!("FOLD\t{lean_chunks}\n"));
                    lean_chunks = 0;
                    cur_main = new_main;
                    saw_fold = true;
                } else {
                    lean_chunks += 1;
                    let merges = lean_chunks.saturating_sub(new_deltas.len());
                    for _ in 0..merges {
                        script.push_str("MERGE\n");
                    }
                    if merges > 0 && new_deltas.len() >= 2 {
                        saw_partial_merge = true;
                    }
                    if merges > 0 && new_deltas.len() == 1 {
                        saw_full_merge = true;
                    }
                    lean_chunks = new_deltas.len();
                    max_chunks = max_chunks.max(lean_chunks);
                }
                record_query(store, label, script, snapshots);
                // Reopen from disk and check the exact same state.
                store.close().unwrap();
                *store = VerifiedStore::options()
                    .mmap(mmap)
                    .wal_max_ops(50_000)
                    .load(&dir)
                    .unwrap();
                record_query(store, &format!("{label}_reopen"), script, snapshots);
            };

        // Phase 1: chunk 1 (size 200) -> 1 chunk.
        run_phase(
            "c1",
            150,
            0..30,
            30..50,
            50..55,
            &mut store,
            &mut script,
            &mut snapshots,
        );
        // Phase 2: chunk 2 (size 60, 200 > 2*60) -> 2 chunks.
        run_phase(
            "c2",
            40,
            0..10,
            35..45,
            55..58,
            &mut store,
            &mut script,
            &mut snapshots,
        );
        // Phase 3: chunk 3 (size 35, 60 <= 2*35 -> 95, 200 > 2*95) -> partial merge, still 2 chunks.
        run_phase(
            "c3",
            20,
            5..15,
            40..45,
            58..60,
            &mut store,
            &mut script,
            &mut snapshots,
        );
        // Phase 4: chunk 4 (size 120, merges all into 1 chunk; deletes live + already-deleted).
        run_phase(
            "c4",
            100,
            10..20,
            30..40,
            48..52,
            &mut store,
            &mut script,
            &mut snapshots,
        );
        // Phase 5: size 690 -> total > 1024 -> automatic disk fold into new Main!
        run_phase(
            "fold",
            660,
            0..20,
            20..30,
            1024..1030,
            &mut store,
            &mut script,
            &mut snapshots,
        );
        // Phase 6: post-fold delta chunk (size 50).
        run_phase(
            "post_fold",
            35,
            1024..1034,
            1034..1039,
            1039..1042,
            &mut store,
            &mut script,
            &mut snapshots,
        );

        // Phase 7: Clear (`Delta.keep = false`) + re-insert + checkpoint + reopen.
        script.push_str("NEW\nW\tX\n");
        store.clear().unwrap();
        let mut after_clear = Vec::new();
        for idx in 0..8 {
            let id = format!("k{idx}");
            let vt = (idx + 3) % code_table.len();
            let pt = ptag_seq;
            ptag_seq += 1;
            after_clear.push(
                UpsertRecord::new(vec_for(vt))
                    .with_id(rid(&id))
                    .with_payload(payload!({ "p": pt })),
            );
            script.push_str(&format!("W\tU:{id}:{vt}:{pt}\n"));
        }
        store.upsert(after_clear).unwrap();
        store.checkpoint().unwrap();
        lean_chunks += 1;
        script.push_str(&format!("FOLD\t{lean_chunks}\n"));
        record_query(&store, "post_clear", &mut script, &mut snapshots);
        store.close().unwrap();
        let reopened = VerifiedStore::options().mmap(mmap).load(&dir).unwrap();
        record_query(&reopened, "post_clear_reopen", &mut script, &mut snapshots);

        assert!(max_chunks >= 2, "mmap={mmap} max_chunks={max_chunks}");
        assert!(saw_partial_merge, "mmap={mmap} partial merge");
        assert!(saw_full_merge, "mmap={mmap} full merge");
        assert!(saw_fold, "mmap={mmap} disk fold");

        let lean_out = run_lean_script("delta", script);
        assert_eq!(lean_out.len(), snapshots.len(), "mmap={mmap}");
        for (line, (label, rust_entries)) in lean_out.iter().zip(&snapshots) {
            let body = line.strip_prefix("R\t").unwrap_or_else(|| panic!("{line}"));
            let lean_entries: Vec<String> = if body.is_empty() {
                Vec::new()
            } else {
                body.split(' ').map(str::to_string).collect()
            };
            assert_eq!(
                rust_entries, &lean_entries,
                "delta mismatch mmap={mmap} phase={label}"
            );
        }
    }
}

/// The first slot at which a 3-valued plan breaks `Plan3.Sound` (`Guard/Layers.lean`): a definite
/// slot must match, and a slot neither definite nor uncertain must not.
fn plan3_unsound_slot(def: &[u32], unc: &[u32], truth: &[bool]) -> Option<usize> {
    let in_plan = |set: &[u32], s: usize| set.contains(&(s as u32));
    (0..truth.len()).find(|&s| match (in_plan(def, s), in_plan(unc, s)) {
        (true, _) => !truth[s],
        (false, false) => truth[s],
        (false, true) => false,
    })
}

/// Layered 3-valued metadata filter evaluation (`MetaLayers`, `Plan3` / `overlay3`) and layered
/// 2-valued expiry bitmaps (`ExpiryLayers`, `overlay`) across 0, 1, and 2 active delta layers
/// (`main` + `frozen` + `active`) against Lean `Guard/Layers.lean` (`--mode layers`).
#[test]
fn differential_rust_vs_lean_meta_and_expiry_layers() {
    use std::sync::Arc;
    use ultrafine_vec::{FieldIndexType, ManualClock};

    let clock = Arc::new(ManualClock::new(0));
    let store = VerifiedStore::in_memory(Some(4), Metric::Cosine).unwrap();
    store.set_clock(Arc::clone(&clock) as Arc<dyn ultrafine_vec::Clock>);
    store
        .create_payload_index("tag", FieldIndexType::Keyword)
        .unwrap();
    store
        .create_payload_index("score", FieldIndexType::Integer)
        .unwrap();
    store
        .create_payload_index("weight", FieldIndexType::Float)
        .unwrap();
    store
        .create_payload_index("active", FieldIndexType::Bool)
        .unwrap();
    store
        .create_payload_index("ts", FieldIndexType::Datetime)
        .unwrap();

    let tags = ["a", "b", "c"];
    let make_rec = |i: usize,
                    tag: &str,
                    score: i64,
                    weight: f64,
                    active: bool,
                    day: usize,
                    notes: &str,
                    exp: Option<u64>| {
        let ts = format!("2025-01-{:02}T00:00:00Z", 1 + (day % 20));
        let mut p = payload!({
            "tag": tag,
            "score": score,
            "weight": weight,
            "active": active,
            "ts": ts,
            "notes": notes,
        });
        if let Some(e) = exp {
            p["expires_at_ms"] = json!(e);
        }
        UpsertRecord::new(vec![1.0, (i % 7) as f32, 0.5, -0.25])
            .with_id(rid(format!("r{i}")))
            .with_payload(p)
    };

    // Phase 0: Main only (0 delta layers).
    let init: Vec<UpsertRecord> = (0usize..40)
        .map(|i| {
            let exp = match i % 5 {
                0 => None,
                1 => Some(500),
                2 => Some(1000),
                3 => Some(1500),
                _ => Some(2500),
            };
            let notes = if i.is_multiple_of(3) { "hi" } else { "lo" };
            make_rec(
                i,
                tags[i % 3],
                (i as i64) - 10,
                (i % 5) as f64 * 0.75,
                i.is_multiple_of(2),
                i,
                notes,
                exp,
            )
        })
        .collect();
    store.upsert(init).unwrap();
    // Fold the initial wave into Main so Phase 0 starts with 0 delta layers.
    store.compact().unwrap();

    // Filters covering every indexed field type plus unindexed `notes` (3-valued `uncertain`).
    let filters = [
        FilterExpr::eq("tag", "a"),
        FilterExpr::ne("tag", "b"),
        FilterExpr::gt("score", 10),
        FilterExpr::lte("score", 5),
        FilterExpr::gte("weight", 1.5),
        FilterExpr::eq("active", true),
        FilterExpr::gte("ts", "2025-01-08T00:00:00Z"),
        FilterExpr::eq("notes", "hi"),
        FilterExpr::eq("tag", "a").and(FilterExpr::eq("notes", "hi")),
        FilterExpr::eq("tag", "a").or(FilterExpr::eq("notes", "hi")),
        FilterExpr::eq("tag", "a")
            .or(FilterExpr::eq("notes", "hi"))
            .not(),
        FilterExpr::is_empty("tag"),
        FilterExpr::is_in("tag", ["a", "c"]),
        FilterExpr::icontains("tag", "a"),
    ];
    let times = [0u64, 499, 500, 900, 1000, 1500, 2000, 2500, 3000, 5000];

    let mut payload = String::new();
    enum LayerExp {
        P3 {
            id: String,
            def: Vec<u32>,
            unc: Vec<u32>,
        },
        P2 {
            id: String,
            exp: Vec<u32>,
        },
    }
    let mut expected: Vec<LayerExp> = Vec::new();
    let mut saw_both_def_and_unc = false;

    let mut collect_phase = |phase: &str, want_layers: usize| {
        // Read live records at t = 0 without a filter so auto-indexing never folds the layers.
        clock.set(0);
        let live_recs = store.list(None, None).unwrap();
        let live: HashMap<RecordId, _> = live_recs.iter().map(|r| (r.id, &r.payload)).collect();
        for (fi, expr) in filters.iter().enumerate() {
            let (slot_ids, snap) = store.meta_layer_eval_snapshot(expr);
            let n_slots = slot_ids.len();
            assert_eq!(slot_ids.iter().flatten().count(), live.len(), "{phase}");
            assert_eq!(snap.layers.len(), want_layers, "{phase} meta f{fi}");
            if !snap.combined.0.is_empty() && !snap.combined.1.is_empty() {
                saw_both_def_and_unc = true;
            }
            // Per slot, whether it is live and its payload matches (nothing is expired at t = 0).
            let truth: Vec<bool> = slot_ids
                .iter()
                .map(|id| id.is_some_and(|id| expr.matches(live[&id])))
                .collect();
            let actual_count = truth.iter().filter(|&&t| t).count();
            let (def, unc) = &snap.combined;
            assert_eq!(
                plan3_unsound_slot(def, unc, &truth),
                None,
                "{phase} f{fi} Plan3.Sound violated: def={def:?} unc={unc:?}"
            );
            if unc.is_empty() {
                assert_eq!(def.len(), actual_count, "{phase} f{fi} exact");
                assert_eq!(
                    store.count(Some(expr)).unwrap(),
                    actual_count,
                    "{phase} f{fi} count"
                );
            }
            let id = format!("{phase}_m{fi}");
            let layers_s: Vec<String> = snap
                .layers
                .iter()
                .map(|(t, d, u)| format!("{}:{}:{}", join_csv(t), join_csv(d), join_csv(u)))
                .collect();
            payload.push_str(&format!(
                "P3\t{id}\t{n_slots}\t{}:{}\t{}\n",
                join_csv(&snap.main.0),
                join_csv(&snap.main.1),
                layers_s.join(";")
            ));
            expected.push(LayerExp::P3 {
                id,
                def: snap.combined.0,
                unc: snap.combined.1,
            });
        }
        for &t in &times {
            let (n_slots, snap) = store.expiry_layer_snapshot(t);
            assert_eq!(snap.layers.len(), want_layers, "{phase} expiry t={t}");
            let id = format!("{phase}_e{t}");
            let layers_s: Vec<String> = snap
                .layers
                .iter()
                .map(|(touched, exp)| format!("{}:{}", join_csv(touched), join_csv(exp)))
                .collect();
            payload.push_str(&format!(
                "P2\t{id}\t{n_slots}\t{}\t{}\n",
                join_csv(&snap.main),
                layers_s.join(";")
            ));
            expected.push(LayerExp::P2 {
                id,
                exp: snap.combined,
            });
        }
    };

    collect_phase("main_only", 0);

    // Phase 1: Pin version so Main is shared -> writes go into `active` (1 delta layer).
    let _pin = store.pin_version();
    let wave1: Vec<UpsertRecord> = (40usize..55)
        .map(|i| {
            let exp = if i.is_multiple_of(2) {
                Some(1200)
            } else {
                Some(2000)
            };
            make_rec(i, tags[i % 3], i as i64, 2.0, true, i, "hi", exp)
        })
        .collect();
    store.upsert(wave1).unwrap();
    // Overwrite Main records r0..r4.
    let over1: Vec<UpsertRecord> = (0..5)
        .map(|i| make_rec(i, "c", 100, 3.0, false, 15, "lo", Some(800)))
        .collect();
    store.upsert(over1).unwrap();
    // Update payloads (changing indexed fields & expiries) on r5..r9.
    for i in 5..10 {
        let exp = if i == 6 { Some(2000) } else { None };
        let mut p = payload!({
            "tag": "a",
            "score": 25,
            "weight": 2.5,
            "active": true,
            "ts": "2025-01-12T00:00:00Z",
            "notes": "hi",
        });
        if let Some(e) = exp {
            p["expires_at_ms"] = json!(e);
        }
        assert!(store.update_payload(rid(format!("r{i}")), p).unwrap());
    }
    // Patch payloads on r10..r14 (dropping `tag` to empty on r10).
    assert!(
        store
            .patch_payload(rid("r10"), payload!({ "tag": null, "notes": "hi" }))
            .unwrap()
    );
    for i in 11..15 {
        assert!(
            store
                .patch_payload(rid(format!("r{i}")), payload!({ "score": -5 }))
                .unwrap()
        );
    }
    // Delete Main records r15..r19.
    let dels1: Vec<RecordId> = (15..20).map(|i| rid(format!("r{i}"))).collect();
    assert_eq!(store.delete(&dels1).unwrap(), 5);

    collect_phase("one_delta", 1);

    // Phase 2: Freeze `active` -> `frozen`, then write a second overlapping wave into `active`
    // (Main + frozen + active = 2 delta layers simultaneously).
    assert_eq!(store.freeze_side_deltas_for_test(), (true, true));
    let wave2: Vec<UpsertRecord> = (55..65)
        .map(|i| {
            make_rec(
                i,
                tags[i % 3],
                i as i64 - 20,
                1.5,
                false,
                i,
                "hi",
                Some(1800),
            )
        })
        .collect();
    store.upsert(wave2).unwrap();
    // Override slots already touched in `frozen` (r5..r7), including clearing expiry on r6.
    for i in 5..8 {
        let p = payload!({
            "tag": "b",
            "score": -2,
            "weight": 0.5,
            "active": false,
            "ts": "2025-01-02T00:00:00Z",
            "notes": "lo",
        });
        assert!(store.update_payload(rid(format!("r{i}")), p).unwrap());
    }
    // Override slots only in `main` (r20..r24): extend r21 expiry to 3000, add r22 expiry 900.
    for i in 20..25 {
        let mut p = payload!({
            "tag": "a",
            "score": 40,
            "weight": 2.25,
            "active": true,
            "ts": "2025-01-19T00:00:00Z",
            "notes": "hi",
        });
        if i == 21 {
            p["expires_at_ms"] = json!(3000);
        } else if i == 22 {
            p["expires_at_ms"] = json!(900);
        }
        assert!(store.update_payload(rid(format!("r{i}")), p).unwrap());
    }
    // Delete slots from `frozen` (r40..r42) and from `main` (r25..r27).
    let dels2: Vec<RecordId> = [40, 41, 42, 25, 26, 27]
        .into_iter()
        .map(|i| rid(format!("r{i}")))
        .collect();
    assert_eq!(store.delete(&dels2).unwrap(), 6);

    collect_phase("two_deltas", 2);
    assert!(
        saw_both_def_and_unc,
        "expected 3-valued plans with both def and unc"
    );

    // Negative controls: a wrong slot in a plan of the right size, for both halves of soundness.
    assert_eq!(plan3_unsound_slot(&[0], &[], &[false, true]), Some(0));
    assert_eq!(plan3_unsound_slot(&[], &[0], &[false, true]), Some(1));

    // Negative control rows: disjointness violation, P3 confinement violation, P2 confinement.
    payload.push_str("P3\tctrl_disj\t4\t0,1:1\t\n");
    payload.push_str("P3\tctrl_conf3\t4\t0:\t1:2:\n");
    payload.push_str("P2\tctrl_conf2\t4\t0\t1:2\n");

    let lines = run_lean_lines("layers", payload);
    assert_eq!(lines.len(), expected.len() + 3);
    let (body, ctrls) = lines.split_at(expected.len());
    for (line, exp) in body.iter().zip(&expected) {
        let cols: Vec<&str> = line.split('\t').collect();
        match exp {
            LayerExp::P3 { id, def, unc } => {
                assert_eq!(cols.len(), 4, "{line}");
                assert_eq!(cols[0], id.as_str());
                assert_eq!(cols[1], "OK", "{line}");
                let lean_def: Vec<u32> = parse_csv_usize(cols[2])
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
                let lean_unc: Vec<u32> = parse_csv_usize(cols[3])
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
                assert_eq!(def, &lean_def, "{id} definite");
                assert_eq!(unc, &lean_unc, "{id} uncertain");
            }
            LayerExp::P2 { id, exp } => {
                assert_eq!(cols.len(), 3, "{line}");
                assert_eq!(cols[0], id.as_str());
                assert_eq!(cols[1], "OK", "{line}");
                let lean_exp: Vec<u32> = parse_csv_usize(cols[2])
                    .into_iter()
                    .map(|x| x as u32)
                    .collect();
                assert_eq!(exp, &lean_exp, "{id} expired");
            }
        }
    }
    assert_eq!(ctrls[0], "ctrl_disj\tFAIL\t0\t1");
    assert_eq!(ctrls[1], "ctrl_conf3\tFAIL\t1\t0");
    assert_eq!(ctrls[2], "ctrl_conf2\tFAIL");
}
