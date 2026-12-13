//! D-046: an integer principal-component basis for the INT8 filter tier.
//!
//! The exact `i16` rows stay unrotated (they are the truth, D-022). Only the Stage-1 codes are
//! built from the rotated row `g = round(M u / 2^S)`, where `M = round(R 2^S)` is an integer
//! approximation of the orthonormal PCA basis `R`. The bridge back to the true dot is exact:
//!
//! `2^(2S) (q . u) = (M q) . (M u) - q^T E u`,  `E = M^T M - 2^(2S) I`,
//! `|q^T E u| <= ||q|| ||u|| ||E||_F` (Cauchy-Schwarz twice).
//!
//! `gamma = ceil(||E||_F)` is computed exactly in integers. Floats are used only to *choose* `M`
//! (eigenvectors of the sample Gram matrix); every bound is integer, so a poor or even a wrong
//! `M` can only make the filter slower, never a result wrong.

use rayon::prelude::*;

/// Fixed-point scale of the integer basis (`M = round(R 2^S)`).
pub const BASIS_SHIFT: u32 = 24;

/// Rows sampled (evenly spaced, deterministic) for the Gram matrix.
const FIT_SAMPLE: usize = 16_384;

/// An integer rotation `M` (row-major, `dim x dim`) with its exact Frobenius defect `gamma`.
#[derive(Clone)]
pub struct Basis {
    dim: usize,
    m: Vec<i32>,
    gamma: u64,
}

impl Basis {
    /// Padded dimension the basis acts on.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row-major integer matrix `M` (`dim * dim`).
    #[must_use]
    pub fn matrix(&self) -> &[i32] {
        &self.m
    }

    /// `ceil(||M^T M - 2^(2S) I||_F)`.
    #[must_use]
    pub fn gamma(&self) -> u64 {
        self.gamma
    }

    /// Fit the PCA basis of `n` rows (`row(i)` is a padded `i16` row of length `dim`). Returns
    /// `None` when the integer defect is too large for the bound to stay useful.
    pub fn fit(dim: usize, n: usize, row: impl Fn(usize) -> Vec<i16> + Sync) -> Option<Self> {
        if n == 0 || dim == 0 {
            return None;
        }
        let take = n.min(FIT_SAMPLE);
        let picks: Vec<usize> = (0..take).map(|i| i * n / take).collect();
        let rows: Vec<Vec<i16>> = picks.par_iter().map(|&i| row(i)).collect();
        // Gram matrix over contiguous sample columns. Exact in `f64`: each term < 2^30 and
        // take <= 2^14 terms keep every partial sum below 2^44 < 2^53, so any order agrees.
        let mut cols = vec![0f64; dim * take];
        for (r, row) in rows.iter().enumerate() {
            for (i, &x) in row.iter().enumerate() {
                cols[i * take + r] = f64::from(x);
            }
        }
        drop(rows);
        let upper: Vec<Vec<f64>> = (0..dim)
            .into_par_iter()
            .map(|i| {
                let ci = &cols[i * take..(i + 1) * take];
                (i..dim)
                    .map(|j| {
                        let cj = &cols[j * take..(j + 1) * take];
                        let mut acc = [0f64; 8];
                        let (ac, ar) = ci.as_chunks::<8>();
                        let (bc, br) = cj.as_chunks::<8>();
                        for (x, y) in ac.iter().zip(bc) {
                            for k in 0..8 {
                                acc[k] = x[k].mul_add(y[k], acc[k]);
                            }
                        }
                        acc.iter().sum::<f64>() + ar.iter().zip(br).map(|(x, y)| x * y).sum::<f64>()
                    })
                    .collect()
            })
            .collect();
        let mut a = vec![0f64; dim * dim];
        for (i, row) in upper.iter().enumerate() {
            for (o, &v) in row.iter().enumerate() {
                let j = i + o;
                a[i * dim + j] = v;
                a[j * dim + i] = v;
            }
        }
        let (vals, vecs_t) = symmetric_eigen(a, dim);
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&x, &y| vals[y].total_cmp(&vals[x]).then(x.cmp(&y)));
        let scale = f64::from(1u32 << BASIS_SHIFT);
        let mut m = vec![0i32; dim * dim];
        for (r, &src) in order.iter().enumerate() {
            for k in 0..dim {
                m[r * dim + k] = (vecs_t[src * dim + k] * scale).round() as i32;
            }
        }
        Self::from_matrix(dim, m)
    }

    /// Build from an integer matrix, computing `gamma` exactly. `None` if `gamma` is too large
    /// (`> 2^(2S - 10)`, i.e. a defect above ~1e-3 of a unit dot) or overflows.
    pub fn from_matrix(dim: usize, m: Vec<i32>) -> Option<Self> {
        // Entries of a rounded orthonormal matrix satisfy |M_ij| <= 2^S; with dim < 2^14 every
        // column dot below stays inside `i64` and `apply`'s `f64` sums stay exact.
        let lim = 1i32 << BASIS_SHIFT;
        if m.len() != dim * dim
            || dim == 0
            || dim >= 1 << 14
            || m.iter().any(|x| x.unsigned_abs() > lim.unsigned_abs())
        {
            return None;
        }
        let one = 1i128 << (2 * BASIS_SHIFT);
        // Columns of M as contiguous rows of M^T.
        let mut mt = vec![0i32; dim * dim];
        for i in 0..dim {
            for k in 0..dim {
                mt[i * dim + k] = m[k * dim + i];
            }
        }
        let frob_sq: Option<u128> = (0..dim)
            .into_par_iter()
            .map(|i| {
                let ci = &mt[i * dim..(i + 1) * dim];
                let mut s: u128 = 0;
                for j in i..dim {
                    let cj = &mt[j * dim..(j + 1) * dim];
                    let dot: i64 = ci
                        .iter()
                        .zip(cj)
                        .map(|(&a, &b)| i64::from(a) * i64::from(b))
                        .sum();
                    let e = i128::from(dot) - if i == j { one } else { 0 };
                    let sq = (e.unsigned_abs()).checked_mul(e.unsigned_abs())?;
                    let w = if i == j { sq } else { sq.checked_mul(2)? };
                    s = s.checked_add(w)?;
                }
                Some(s)
            })
            .try_reduce(|| 0u128, |a, b| a.checked_add(b));
        let gamma = ceilsqrt_u128(frob_sq?);
        if gamma > (1u128 << (2 * BASIS_SHIFT - 10)) {
            return None;
        }
        Some(Self {
            dim,
            m,
            gamma: gamma as u64,
        })
    }

    /// `h = M x` exactly. Every product `|M_ij x_j| <= 2^(S+15) = 2^39` and `dim < 2^14`
    /// (checked in `from_matrix`) keeps every partial sum below `2^53`, inside `i64` (and inside
    /// the exact-integer range of `f64` for the portable fallback, so any summation order works).
    pub fn apply(&self, x: &[i16], h: &mut [i64]) {
        debug_assert_eq!(x.len(), self.dim);
        debug_assert_eq!(h.len(), self.dim);
        self.apply_rows(x, 0, h);
    }

    /// [`Self::apply`] with the rows split across rayon threads: the matrix (`4 d^2` bytes,
    /// 9.4 MB at 1536d) is usually cold after a scan, so each thread streams its own share.
    pub fn apply_par(&self, x: &[i16], h: &mut [i64]) {
        debug_assert_eq!(x.len(), self.dim);
        debug_assert_eq!(h.len(), self.dim);
        let rows = (self.dim / rayon::current_num_threads().max(1))
            .next_multiple_of(4)
            .max(64);
        h.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(c, hc)| self.apply_rows(x, c * rows, hc));
    }

    /// Rows `row0 .. row0 + h.len()` of `M x`.
    fn apply_rows(&self, x: &[i16], row0: usize, h: &mut [i64]) {
        let d = self.dim;
        let m = &self.m[row0 * d..(row0 + h.len()) * d];
        #[cfg(target_arch = "aarch64")]
        if d % 8 == 0 {
            let xi: Vec<i32> = x.iter().map(|&v| i32::from(v)).collect();
            // SAFETY: NEON is baseline on aarch64; every load stays inside `m`/`xi` (`d % 8 == 0`).
            unsafe { apply_neon(m, &xi, d, h) };
            return;
        }
        let xs: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        for (hi, row) in h.iter_mut().zip(m.chunks_exact(d)) {
            let mut acc = [0f64; 8];
            let (rc, rr) = row.as_chunks::<8>();
            let (xc, xr) = xs.as_chunks::<8>();
            for (r, xv) in rc.iter().zip(xc) {
                for k in 0..8 {
                    acc[k] = f64::from(r[k]).mul_add(xv[k], acc[k]);
                }
            }
            let mut t: f64 = acc.iter().sum();
            for (r, xv) in rr.iter().zip(xr) {
                t = f64::from(*r).mul_add(*xv, t);
            }
            *hi = t as i64;
        }
    }
}

/// `h = m * xi` in exact integers (`i32 x i32 -> i64` multiply-accumulate), `d % 8 == 0`: four
/// rows per pass, 16 independent accumulators, one `x` load shared by the four rows.
#[cfg(target_arch = "aarch64")]
unsafe fn apply_neon(m: &[i32], xi: &[i32], d: usize, h: &mut [i64]) {
    use std::arch::aarch64::*;
    let rows = h.len();
    debug_assert!(d % 8 == 0 && m.len() == rows * d && xi.len() == d);
    let xp = xi.as_ptr();
    let mut i = 0;
    while i + 4 <= rows {
        let r = m.as_ptr().add(i * d);
        let z = vdupq_n_s64(0);
        let mut a = [[z; 4]; 4];
        let mut j = 0;
        while j < d {
            let x = vld1q_s32_x2(xp.add(j));
            for (ri, ar) in a.iter_mut().enumerate() {
                let mv = vld1q_s32_x2(r.add(ri * d + j));
                ar[0] = vmlal_s32(ar[0], vget_low_s32(mv.0), vget_low_s32(x.0));
                ar[1] = vmlal_high_s32(ar[1], mv.0, x.0);
                ar[2] = vmlal_s32(ar[2], vget_low_s32(mv.1), vget_low_s32(x.1));
                ar[3] = vmlal_high_s32(ar[3], mv.1, x.1);
            }
            j += 8;
        }
        for (ri, ar) in a.iter().enumerate() {
            let s = vaddq_s64(vaddq_s64(ar[0], ar[1]), vaddq_s64(ar[2], ar[3]));
            h[i + ri] = vaddvq_s64(s);
        }
        i += 4;
    }
    while i < rows {
        let r = m.as_ptr().add(i * d);
        let mut s = vdupq_n_s64(0);
        let mut j = 0;
        while j < d {
            s = vmlal_s32(s, vld1_s32(r.add(j)), vld1_s32(xp.add(j)));
            j += 2;
        }
        h[i] = vaddvq_s64(s);
        i += 1;
    }
}

/// Smallest `s` with `s * s >= n`.
#[must_use]
pub fn ceilsqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let s = (n - 1).isqrt() + 1;
    debug_assert!(s.checked_mul(s).is_none_or(|x| x >= n));
    s
}

/// `ceil(sqrt(x) / 2^shift)` as an upper bound: `ceilsqrt(ceil(x / 4^shift))`.
#[inline]
#[must_use]
pub fn scaled_norm(sq: u128, shift: u32) -> u64 {
    let div = if shift == 0 {
        sq
    } else {
        sq.div_ceil(1u128 << (2 * shift))
    };
    u64::try_from(ceilsqrt_u128(div)).unwrap_or(u64::MAX)
}

/// Deterministic `sqrt(a^2 + b^2)` (no libm `hypot`, so every platform agrees bit-for-bit).
fn hypot(a: f64, b: f64) -> f64 {
    let (a, b) = (a.abs(), b.abs());
    let (mx, mn) = if a > b { (a, b) } else { (b, a) };
    if mx == 0.0 {
        return 0.0;
    }
    let r = mn / mx;
    mx * (1.0 + r * r).sqrt()
}

/// Eigen-decomposition of a symmetric `n x n` matrix (row-major `a`): Householder
/// tridiagonalization + implicit QL (JAMA `tred2` / `tql2`). Returns `(values, vectors_t)` with
/// eigenvector `i` in row `i` of `vectors_t`. Unsorted.
fn symmetric_eigen(a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = a;
    let mut d = vec![0f64; n];
    let mut e = vec![0f64; n];
    let at = |i: usize, j: usize| i * n + j;

    // tred2, on transposed storage (`v[at(j, i)]` holds JAMA's `V[i][j]`; the input is
    // symmetric): every inner loop then walks a contiguous row, and the result is already the
    // transpose tql2 wants. Same operations in the same order as JAMA.
    for j in 0..n {
        d[j] = v[at(j, n - 1)];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[at(j, i - 1)];
                v[at(j, i)] = 0.0;
                v[at(i, j)] = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for x in e.iter_mut().take(i) {
                *x = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[at(i, j)] = f;
                g = e[j] + v[at(j, j)] * f;
                for k in j + 1..i {
                    g += v[at(j, k)] * d[k];
                    e[k] += v[at(j, k)] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[at(j, k)] -= f * e[k] + g * d[k];
                }
                d[j] = v[at(j, i - 1)];
                v[at(j, i)] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[at(i, n - 1)] = v[at(i, i)];
        v[at(i, i)] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[at(i + 1, k)] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[at(i + 1, k)] * v[at(j, k)];
                }
                for k in 0..=i {
                    v[at(j, k)] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[at(i + 1, k)] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[at(j, n - 1)];
        v[at(j, n - 1)] = 0.0;
    }
    v[at(n - 1, n - 1)] = 1.0;
    e[0] = 0.0;

    let mut vt = v;

    // tql2
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = hypot(p, 1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in d.iter_mut().skip(l + 2) {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (lo, hi) = vt.split_at_mut(at(i + 1, 0));
                    let row_i = &mut lo[at(i, 0)..at(i, 0) + n];
                    let row_i1 = &mut hi[..n];
                    for k in 0..n {
                        let hk = row_i1[k];
                        row_i1[k] = s * row_i[k] + c * hk;
                        row_i[k] = c * row_i[k] - s * hk;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 || iter > 60 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    (d, vt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_reconstructs_a_small_symmetric_matrix() {
        let n = 5;
        let mut a = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = ((i * 7 + j * 7 + i * j) % 11) as f64 - 5.0;
            }
        }
        for i in 0..n {
            for j in 0..i {
                a[i * n + j] = a[j * n + i];
            }
        }
        let (vals, vt) = symmetric_eigen(a.clone(), n);
        // A v_i = lambda_i v_i and the v_i are orthonormal.
        for i in 0..n {
            for r in 0..n {
                let av: f64 = (0..n).map(|k| a[r * n + k] * vt[i * n + k]).sum();
                assert!((av - vals[i] * vt[i * n + r]).abs() < 1e-9);
            }
            for j in 0..n {
                let dot: f64 = (0..n).map(|k| vt[i * n + k] * vt[j * n + k]).sum();
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn apply_is_exact_at_extreme_entries() {
        // Both the NEON path (dim % 8 == 0) and the portable path, with entries at +-2^S and
        // query values at the i16 extremes, against a naive i128 product.
        let mut s = 99u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        };
        let lim = 1i32 << BASIS_SHIFT;
        for dim in [8usize, 12, 36, 64, 72] {
            let m: Vec<i32> = (0..dim * dim)
                .map(|i| match i % 3 {
                    0 => lim,
                    1 => -lim,
                    _ => (next() % (2 * lim as u64 + 1)) as i32 - lim,
                })
                .collect();
            let b = Basis {
                dim,
                m: m.clone(),
                gamma: 0,
            };
            for pattern in 0..3 {
                let x: Vec<i16> = (0..dim)
                    .map(|j| match pattern {
                        0 => i16::MIN,
                        1 => {
                            if j % 2 == 0 {
                                i16::MAX
                            } else {
                                i16::MIN
                            }
                        }
                        _ => next() as i16,
                    })
                    .collect();
                let mut h = vec![0i64; dim];
                b.apply(&x, &mut h);
                let mut hp = vec![0i64; dim];
                b.apply_par(&x, &mut hp);
                assert_eq!(h, hp);
                for i in 0..dim {
                    let want: i128 = (0..dim)
                        .map(|j| i128::from(m[i * dim + j]) * i128::from(x[j]))
                        .sum();
                    assert_eq!(
                        i128::from(h[i]),
                        want,
                        "dim {dim} row {i} pattern {pattern}"
                    );
                }
            }
        }
    }
}
