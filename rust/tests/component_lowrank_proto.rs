//! Step 9 prototype: rank-16 integer projection + certified INT4 residual, exact second pass.

use tempfile::TempDir;
use ultrafine_vec::lowrank_proto::{overflow_bound, LowRankProto, RANK};
use ultrafine_vec::{UltrafineError, VerifiedIndex};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// `n` unit vectors near `RANK` cluster directions (so a rank-16 basis captures most energy).
fn clustered(n: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<Vec<f64>>) {
    let mut r = Lcg(seed);
    let centers: Vec<Vec<f64>> = (0..RANK)
        .map(|_| (0..dim).map(|_| r.next()).collect())
        .collect();
    let mut out = Vec::with_capacity(n * dim);
    for i in 0..n {
        let c = &centers[i % RANK];
        let v: Vec<f64> = c.iter().map(|&x| x + 0.35 * r.next()).collect();
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        out.extend(v.iter().map(|&x| (x / nrm) as f32));
    }
    (out, centers)
}

/// Gram-Schmidt the centers, scale by `s`, round: an integer near-orthonormal basis.
fn basis(centers: &[Vec<f64>], padded_dim: usize, s: f64) -> Vec<i32> {
    let mut q: Vec<Vec<f64>> = Vec::new();
    for c in centers {
        let mut v = c.clone();
        v.resize(padded_dim, 0.0);
        for u in &q {
            let d: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(u).for_each(|(a, b)| *a -= d * b);
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        q.push(v.iter().map(|x| x / n).collect());
    }
    q.iter()
        .flat_map(|row| row.iter().map(|&x| (x * s).round() as i32))
        .collect()
}

fn setup(n: usize, dim: usize) -> (TempDir, VerifiedIndex, Vec<f32>, Vec<Vec<f64>>) {
    let (docs, centers) = clustered(n, dim, 11);
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_mmap(dim, &docs, &tmp.path().join("exact_i16.bin")).unwrap();
    (tmp, idx, docs, centers)
}

#[test]
fn bound_holds_for_every_doc_and_search_is_exact() {
    let dim = 200; // padded to 224: exercises zero padding
    let (tmp, idx, docs, centers) = setup(12_000, dim);
    let pd = idx.padded_dim();
    let proto = LowRankProto::open(
        &tmp.path().join("exact_i16.bin"),
        dim,
        pd,
        basis(&centers, pd, 128.0),
    )
    .unwrap();
    assert_eq!(proto.len(), 12_000);
    assert!(!proto.is_empty());
    assert!(proto.bound_log2() < 63.0 && proto.c() > 10_000);
    assert_eq!(proto.bytes_per_doc(), 7 * 16 + 7 * 4 + 64 + 16);
    assert_eq!(proto.ram_bytes(), 12_000 * proto.bytes_per_doc());

    let (qs, _) = clustered(6, dim, 99);
    let mut queries: Vec<&[f32]> = qs.chunks(dim).collect();
    queries.push(&docs[5 * dim..6 * dim]); // a query equal to a doc
    for q in queries {
        for (est, rad, exact) in proto.debug_bounds(q).unwrap() {
            assert!(rad >= 0);
            assert!((exact - est as i128).abs() <= rad as i128, "bound violated");
        }
        for (simd, scalar) in proto.debug_residual_paths(q).unwrap() {
            assert_eq!(simd, scalar);
        }
        let truth = proto.brute_force(q, 10).unwrap();
        for parallel in [false, true] {
            let (res, t) = proto.search_timed(q, 10, parallel).unwrap();
            let got: Vec<(usize, i64)> = res
                .indices
                .iter()
                .copied()
                .zip(res.raw_scores_i64.iter().copied())
                .collect();
            assert_eq!(got, truth);
            assert!(
                res.survivors >= 10 && res.survivors < 12_000 / 2,
                "{}",
                res.survivors
            );
            assert_eq!(res.scores.len(), 10);
            assert!(t.scan_ns > 0 && t.prepare_ns + t.scan_ns + t.exact_ns <= t.total_ns);
        }
        // The INT8 engine agrees on the same exact rows.
        let int8 = idx.search_f32(q, 10, true, false).unwrap();
        assert_eq!(int8.indices, truth.iter().map(|t| t.0).collect::<Vec<_>>());
    }
    let (res, _) = proto.search_timed(&qs[..dim], 0, true).unwrap();
    assert!(res.indices.is_empty() && res.survivors == 0);
    let (res, _) = proto.search_timed(&qs[..dim], 50_000, false).unwrap();
    assert_eq!(res.indices.len(), 12_000);
}

#[test]
fn rejects_bad_inputs_and_uncertifiable_scales() {
    let dim = 64;
    let (tmp, idx, _, centers) = setup(500, dim);
    let path = tmp.path().join("exact_i16.bin");
    let pd = idx.padded_dim();
    let b = basis(&centers, pd, 128.0);
    let err = |r: Result<LowRankProto, UltrafineError>| {
        assert!(matches!(r, Err(UltrafineError::InvalidParameter(_))));
    };
    err(LowRankProto::open(&path, dim, 48, b.clone()));
    err(LowRankProto::open(&path, 100, pd, b.clone()));
    err(LowRankProto::open(&path, dim, pd, b[..10].to_vec()));
    err(LowRankProto::open(&path, dim, pd, vec![0; RANK * pd]));
    // S = 2^12: the certificate fails (bound far above 2^63).
    err(LowRankProto::open(
        &path,
        dim,
        pd,
        basis(&centers, pd, 4096.0),
    ));
    std::fs::write(tmp.path().join("odd.bin"), [0u8; 3]).unwrap();
    err(LowRankProto::open(
        &tmp.path().join("odd.bin"),
        dim,
        pd,
        b.clone(),
    ));
    assert!(LowRankProto::open(&tmp.path().join("missing.bin"), dim, pd, b.clone()).is_err());

    let proto = LowRankProto::open(&path, dim, pd, b).unwrap();
    assert!(matches!(
        proto.search_timed(&[0.0; 3], 10, true),
        Err(UltrafineError::DimMismatch { .. })
    ));
    // Not unit norm: ‖q‖ = 32767·8 exceeds the certified x_max.
    assert!(matches!(
        proto.search_timed(&[1.0; 64], 10, true),
        Err(UltrafineError::InvalidParameter(_))
    ));
}

#[test]
fn overflow_bound_scales_as_s_to_the_eighth() {
    let mut m = [[0i64; RANK]; RANK];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 128 * 128;
    }
    let b7 = overflow_bound(&m, 128 * 128, 768, 32_781);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 256 * 256;
    }
    let b8 = overflow_bound(&m, 256 * 256, 768, 32_781);
    let (l7, l8) = ((b7 as f64).log2(), (b8 as f64).log2());
    assert!((59.5..61.0).contains(&l7), "{l7}");
    assert!((63.5..65.0).contains(&l8), "{l8}");
}
