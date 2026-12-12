//! Bit-for-bit differential tests between SIMD Rust (`ultrafine-vec`) and the compiled
//! zero-axiom Lean 4 kernel (`ultrafine-guard --mode topk`).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use ultrafine_vec::engine::{certify_topk_scores, quantize_f32_to_i16, VerifiedIndex};
use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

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
            .search_filtered_i16(&q_i16, &sub_empty, 10, true, false)
            .unwrap();
        assert!(r_empty.indices.is_empty());
        assert_eq!(r_empty.cert.total_docs, 0);
        assert!(r_empty.cert.certified_zero_read);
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
            let res = idx
                .search_filtered_i16(&q_i16, subset, k, true, false)
                .unwrap();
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

    let store = VerifiedStore::new("tomb", Some(384), Metric::Cosine, None, false, false).unwrap();
    let recs: Vec<UpsertRecord> = (0..32)
        .map(|i| UpsertRecord {
            id: Some(format!("doc_{i:02}")),
            doc_id: None,
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: serde_json::json!({"i": i}),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();
    let del_ids: Vec<String> = (0..10).map(|i| format!("doc_{i:02}")).collect();
    store.delete(&del_ids).unwrap();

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
            .search(
                q,
                &SearchOptions {
                    k: 5,
                    ordered: true,
                    ..Default::default()
                },
            )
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
/// Rust `wal::WalOp` / store maintenance call and onto a Lean `WalModel` op.
#[derive(Clone, Debug)]
enum DiffWalStep {
    /// `upsert(id, docs[vidx], {"vidx", "ptag"})` ↔ Lean `.upsert id "v<vidx>" "p<ptag>"`.
    Upsert(String, usize, usize),
    Delete(String),
    /// Payload-only update (`WalOp::UpdatePayload`) ↔ Lean `.updatePayload id "p<ptag>"`.
    /// Even tags go through `patch_payload`, odd tags through `update(id, None, Some(..))`.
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
    VerifiedStore::open_or_create("diff_wal", dir, Some(WAL_DIM), Metric::Cosine, true, true)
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
                    .upsert(vec![UpsertRecord {
                        id: Some(id.clone()),
                        doc_id: None,
                        vector: docs[vidx * WAL_DIM..(vidx + 1) * WAL_DIM].to_vec(),
                        payload: serde_json::json!({ "vidx": vidx, "ptag": ptag }),
                        sparse: None,
                    }])
                    .unwrap();
            }
            DiffWalStep::Delete(id) => {
                store.delete(std::slice::from_ref(id)).unwrap();
            }
            DiffWalStep::UpdatePayload(id, ptag) => {
                if ptag % 2 == 0 {
                    store
                        .patch_payload(id, serde_json::json!({ "ptag": ptag }))
                        .unwrap();
                } else {
                    // Full replacement payload, preserving the stored `vidx` when present.
                    let mut full = store
                        .get(id)
                        .map_or_else(|| serde_json::json!({}), |r| r.payload);
                    full["ptag"] = serde_json::json!(ptag);
                    store.update(id, None, Some(full)).unwrap();
                }
            }
            DiffWalStep::Clear => store.clear().unwrap(),
            DiffWalStep::Checkpoint => store.checkpoint().unwrap(),
            DiffWalStep::Compact => store.compact().unwrap(),
            DiffWalStep::Reopen => {
                drop(store);
                store = VerifiedStore::load(dir, true, true).unwrap();
            }
        }
    }
    drop(store);
    VerifiedStore::load(dir, true, true).unwrap()
}

fn assert_rust_matches_lean(reloaded: &VerifiedStore, lean_live: &[(String, usize, usize)]) {
    assert_eq!(
        reloaded.len(),
        lean_live.len(),
        "live count mismatch (Lean live set: {lean_live:?})"
    );
    for (id, vidx, ptag) in lean_live {
        let rec = reloaded
            .get(id)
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
    let oracle_store =
        VerifiedStore::new("oracle", Some(WAL_DIM), Metric::Cosine, None, false, false).unwrap();
    let oracle_recs: Vec<UpsertRecord> = lean_live
        .iter()
        .map(|(id, vidx, ptag)| UpsertRecord {
            id: Some(id.clone()),
            doc_id: None,
            vector: docs[vidx * WAL_DIM..(vidx + 1) * WAL_DIM].to_vec(),
            payload: serde_json::json!({ "vidx": vidx, "ptag": ptag }),
            sparse: None,
        })
        .collect();
    oracle_store.upsert(oracle_recs).unwrap();

    for qi in 0..8 {
        let q = &queries[qi * WAL_DIM..(qi + 1) * WAL_DIM];
        let opts = SearchOptions {
            k: 4,
            ordered: true,
            ..Default::default()
        };
        let got = reloaded.search(q, &opts).unwrap();
        let exp = oracle_store.search(q, &opts).unwrap();
        let got_ids: Vec<&str> = got.hits.iter().map(|h| h.id.as_str()).collect();
        let exp_ids: Vec<&str> = exp.hits.iter().map(|h| h.id.as_str()).collect();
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
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Random WAL scripts over all four `WalOp` kinds: the Rust store reloaded from
        /// checkpoint + WAL must hold exactly Lean `WalModel`'s live (id, vector, payload) set.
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
        let ro = VerifiedStore::open_readonly_at(&dir, true, seqs[i]).unwrap();
        assert_rust_matches_lean(&ro, &lean_live);
    }
}
