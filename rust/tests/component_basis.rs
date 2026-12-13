//! D-046: Stage-1 codes quantized under an integer PCA basis (progressive levels). The basis
//! changes only the scan, never a result: every search must match the unrotated index bit for bit.

use tempfile::TempDir;
use ultrafine_vec::engine::Basis;
use ultrafine_vec::{SearchResult, VerifiedIndex};

/// Unit vectors from a low-rank latent with decaying scales plus noise, mixed by a dense matrix,
/// so PCA concentrates the energy in the leading levels.
fn gen_lowrank(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut rnd = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0
    };
    const R: usize = 12;
    let mix: Vec<f64> = (0..R * dim).map(|_| rnd()).collect();
    let mut out = vec![0f32; n * dim];
    for i in 0..n {
        let z: Vec<f64> = (0..R).map(|k| rnd() / (1.0 + k as f64)).collect();
        let row: Vec<f64> = (0..dim)
            .map(|j| (0..R).map(|k| z[k] * mix[k * dim + j]).sum::<f64>() + 0.02 * rnd())
            .collect();
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        for j in 0..dim {
            out[i * dim + j] = (row[j] / norm) as f32;
        }
    }
    out
}

fn rotated(dim: usize, docs: &[f32]) -> VerifiedIndex {
    let idx = VerifiedIndex::from_f32_in_memory(dim, docs).unwrap();
    assert!(
        idx.basis().is_none(),
        "no basis unless opted in"
    );
    assert!(idx.estimate_levels(10, 4).is_none(), "no estimate without a basis");
    let idx = idx.with_fitted_basis();
    assert!(idx.basis().is_some());
    let e = idx.estimate_levels(10, 4).unwrap();
    assert!(e.work_fraction > 0.0 && e.work_fraction <= 1.0, "{e:?}");
    assert!(e.speedup() > 0.0);
    idx
}

fn same(a: &SearchResult, b: &SearchResult, what: &str) {
    assert_eq!(a.indices, b.indices, "{what}");
    assert_eq!(a.raw_scores_i64, b.raw_scores_i64, "{what}");
    let ab: Vec<u32> = a.scores.iter().map(|s| s.to_bits()).collect();
    let bb: Vec<u32> = b.scores.iter().map(|s| s.to_bits()).collect();
    assert_eq!(ab, bb, "{what}");
}

// 72 dims pad to 96 = 3 blocks: two levels, the last one a single block.
const DIM: usize = 72;
const N: usize = 9000;

#[test]
fn rotated_index_matches_unrotated_exactly() {
    let docs = gen_lowrank(N, DIM, 7);
    let queries = gen_lowrank(12, DIM, 99);
    let base = VerifiedIndex::from_f32_in_memory(DIM, &docs).unwrap();
    let rot = rotated(DIM, &docs);
    assert!(rot.quantized_ram_bytes() > base.quantized_ram_bytes());
    let filter: Vec<usize> = (0..N).filter(|i| i % 3 != 1).collect();
    for k in [1usize, 10, 64] {
        for parallel in [false, true] {
            for (qi, q) in queries.chunks(DIM).enumerate() {
                let what = format!("k={k} parallel={parallel} q{qi}");
                same(
                    &rot.search_f32(q, k, parallel).unwrap(),
                    &base.search_f32(q, k, parallel).unwrap(),
                    &what,
                );
                same(
                    &rot.search_filtered_f32(q, &filter, k, parallel).unwrap(),
                    &base.search_filtered_f32(q, &filter, k, parallel).unwrap(),
                    &what,
                );
            }
            let got = rot.search_batch_f32(&queries, k, parallel).unwrap();
            let want = base.search_batch_f32(&queries, k, parallel).unwrap();
            for (g, w) in got.iter().zip(&want) {
                same(g, w, "batch");
            }
            let got = rot
                .search_batch_filtered_f32(&queries, &filter, k, parallel)
                .unwrap();
            let want = base
                .search_batch_filtered_f32(&queries, &filter, k, parallel)
                .unwrap();
            for (g, w) in got.iter().zip(&want) {
                same(g, w, "batch filtered");
            }
        }
    }
    // Exact Stage-1 bounds hold doc by doc against the exact dot.
    let mut q16 = vec![0i16; DIM];
    ultrafine_vec::quantize_f32_to_i16(&queries[..DIM], &mut q16).unwrap();
    let tracked = rot.tracked_scores_i16(&q16).unwrap();
    let exact = base.search_i16(&q16, N, false).unwrap();
    for (&d, &dot) in exact.indices.iter().zip(&exact.raw_scores_i64) {
        let (v, e) = tracked[d];
        assert!(
            (v - dot).unsigned_abs() <= e,
            "doc {d}: |{v} - {dot}| > {e}"
        );
    }
    // Dropping the basis restores the unrotated codes.
    let back = rot.with_basis(None);
    assert!(back.basis().is_none());
    assert_eq!(back.quantized_ram_bytes(), base.quantized_ram_bytes());
    same(
        &back.search_f32(&queries[..DIM], 10, true).unwrap(),
        &base.search_f32(&queries[..DIM], 10, true).unwrap(),
        "back",
    );
}

#[test]
fn rotated_index_persists_and_compacts() {
    let docs = gen_lowrank(3000, DIM, 11);
    let queries = gen_lowrank(4, DIM, 12);
    let base = VerifiedIndex::from_f32_in_memory(DIM, &docs).unwrap();
    let rot = rotated(DIM, &docs);
    let tmp = TempDir::new().unwrap();
    rot.save(tmp.path()).unwrap();
    let loaded = VerifiedIndex::load(tmp.path(), true).unwrap();
    assert_eq!(
        loaded.basis().unwrap().matrix(),
        rot.basis().unwrap().matrix()
    );
    assert_eq!(
        loaded.basis().unwrap().gamma(),
        rot.basis().unwrap().gamma()
    );
    let live: Vec<usize> = (0..3000).filter(|i| i % 5 != 2).collect();
    let mem = rot.compact_in_memory(&live).unwrap();
    let base_c = base.compact_in_memory(&live).unwrap();
    let streamed = rot
        .compact_streaming_to_dir(&live, &tmp.path().join("c"), false)
        .unwrap();
    let reloaded = VerifiedIndex::load(&tmp.path().join("c"), false).unwrap();
    for q in queries.chunks(DIM) {
        let want = base.search_f32(q, 10, false).unwrap();
        same(&loaded.search_f32(q, 10, false).unwrap(), &want, "loaded");
        let want_c = base_c.search_f32(q, 10, false).unwrap();
        for c in [&mem, &streamed, &reloaded] {
            assert!(c.basis().is_some());
            same(&c.search_f32(q, 10, false).unwrap(), &want_c, "compacted");
        }
    }

    // A corrupted basis is rejected (the defect bound is recomputed on load, never trusted).
    let ufv = tmp.path().join("index.ufv");
    let mut bytes = std::fs::read(&ufv).unwrap();
    let pd = 96usize;
    let lvl = 3000usize.div_ceil(16) * 2 * 2 * 16 * 4;
    let m0 = bytes.len() - lvl - pd * pd * 4;
    bytes[m0..m0 + pd * pd * 4].fill(0x7f);
    std::fs::write(&ufv, &bytes).unwrap();
    assert!(VerifiedIndex::load(tmp.path(), false).is_err());
    // A wrong flag is rejected too.
    let flag = m0 - 4;
    bytes[flag] = 2;
    std::fs::write(&ufv, &bytes).unwrap();
    assert!(VerifiedIndex::load(tmp.path(), false).is_err());
}

#[test]
fn basis_rejects_bad_matrices_and_fits_degenerate_data() {
    // Not near-orthogonal: the defect bound exceeds the cap.
    assert!(Basis::from_matrix(32, vec![1 << 20; 32 * 32]).is_none());
    // Exact identity at scale 2^S has zero defect.
    let mut m = vec![0i32; 32 * 32];
    for i in 0..32 {
        m[i * 33] = 1 << ultrafine_vec::engine::BASIS_SHIFT;
    }
    let b = Basis::from_matrix(32, m).unwrap();
    assert_eq!(b.gamma(), 0);
    assert_eq!(b.dim(), 32);
    // All-zero docs: the Gram matrix is zero, any orthonormal basis is valid.
    let idx = VerifiedIndex::from_i16_in_memory(32, vec![0i16; 32 * 40]).unwrap();
    let b = idx.fit_basis();
    let idx = idx.with_basis(b);
    let r = idx.search_i16(&[1i16; 32], 3, false).unwrap();
    assert_eq!(r.raw_scores_i64, vec![0, 0, 0]);
}
