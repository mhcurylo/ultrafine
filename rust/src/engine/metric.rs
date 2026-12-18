//! Score maps: how Stage-1 dot intervals and exact dots become ranking keys.

use super::certify::StreamingTopK;
use super::query::PreparedQuery;
use super::VerifiedIndex;
use crate::types::S_REF;

/// Per-doc record of the integer Dot / L2 map: one 16-byte stream per doc, so
/// Stage 1 touches one extra cache line per 4 docs, not two separate columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DocRec {
    /// Q20.20 norm `N_d` (`< 2^40`).
    pub(crate) norm_q20: u64,
    /// `U_d = ||u_d||^2` of the reference `i16` row (`<= u_sq_bound(dim) < 2^32`).
    pub(crate) u_sq: u32,
}

/// How Stage-1 dot intervals and exact dots become ranking keys. Cosine is the identity; Dot
/// and L2 are the exact integer maps of [`IntMap`]. Monomorphized, so the cosine scan pays
/// nothing for the Dot / L2 maps.
pub(crate) trait ScoreMap: Sync {
    /// `true` only for [`Identity`]: Stage-1 centres are then dot estimates themselves.
    const IDENTITY: bool;
    /// Map a tracked dot interval `D in [v - e, v + e]` of doc `doc` to a tracked `i64` key
    /// interval that encloses (a monotone image of) the doc's exact key.
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64);
    /// The exact ranking key of doc `doc` given its exact dot `D = <u_q, u_d>`.
    fn exact(&self, doc: usize, dot: i64) -> i128;
    /// Map and push one scored slice: `buf[j]` is position `pos0 + j`, doc `doc_of(j)`.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        for (j, &(v, e)) in buf.iter().enumerate() {
            let (v, e) = self.stage(doc_of(j), v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    /// Map and push one contiguous tile window: `buf[j]` is doc `doc0 + j` at position
    /// `pos0 + j`, skipped when `dead[j]`.
    #[inline(always)]
    fn push_range_masked(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: &[bool],
        buf: &[(i64, u64)],
    ) {
        debug_assert_eq!(dead.len(), buf.len());
        for (j, (&is_dead, &(v, e))) in dead.iter().zip(buf.iter()).enumerate() {
            if is_dead {
                continue;
            }
            let (v, e) = self.stage(doc0 + j, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
}

/// Live cutoffs are Stage-1 values (`|x| < 2^61 + 3`), so `c << shift` fits in `i128` below `M`;
/// the not-yet-pruning sentinel `i64::MIN` maps to `i128::MIN`.
#[inline(always)]
fn cutoff_threshold(c: i64, shift: u32) -> i128 {
    if c == i64::MIN {
        i128::MIN
    } else {
        i128::from(c) << shift
    }
}

/// Cosine: the key is the dot itself.
pub(crate) struct Identity;

impl ScoreMap for Identity {
    const IDENTITY: bool = true;
    #[inline(always)]
    fn stage(&self, _doc: usize, v: i64, e: u64) -> (i64, u64) {
        (v, e)
    }
    #[inline(always)]
    fn exact(&self, _doc: usize, dot: i64) -> i128 {
        i128::from(dot)
    }
}

/// Exact integer Dot / L2 keys over Q20.20 norms (no floats).
///
/// With `D = <u_q, u_d>` the exact `i16` dot, the keys are
/// - Dot: `K = N_d * D` (the query factor `N_q >= 0` is common to every doc),
/// - L2:  `K = 2 N_q N_d D - N_d^2 U_d` (`= -(||N_q u_q - N_d u_d||^2) + N_q^2 U_q`, so larger is
///   nearer),
///
/// both exact in `i128`. Stage 1 maps `D in [v - e, v + e]` to the exact interval
/// `[c - r, c + r]` and then shifts it by one per-query `s` so it fits the `i64`
/// `StreamingTopK`: centre `c >> s` (floor), radius `(r >> s) + 2`. Since
/// `floor(c / 2^s) - floor(r / 2^s) - 1 <= floor((c - r) / 2^s)` (and symmetrically above), the
/// shifted interval encloses `K >> s`, and `K_a >> s > K_b >> s` implies `K_a > K_b`: the
/// enclosure is exact, only coarser. Pass 2 ranks by the full `i128` `K`.
pub(crate) struct IntMap<'a, const L2: bool> {
    recs: &'a [DocRec],
    /// L2 only: `2 N_q` (`< 2^41`).
    a: i64,
    shift: u32,
}

/// What a store passes to build a per-query [`IntMap`] (`L2 = false`: Dot).
#[derive(Clone, Copy)]
pub(crate) struct IntMapSpec<'a, const L2: bool> {
    pub(crate) recs: &'a [DocRec],
    /// Upper bound on `N_d` over every doc (a running maximum is fine).
    pub(crate) max_norm_q20: u64,
}

/// What bounds every Stage-1 error term of the docs a map ranks: `(max r_l2, max d_hat_l2)`
/// over all of them, and their logical dimension. Every part of one search shares these, so
/// every part gets the same per-query shift and its keys compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MapBounds {
    pub(crate) max_rd: (u32, u32),
    pub(crate) logical_dim: usize,
}

impl MapBounds {
    /// The bounds of the union of `self`'s docs and `other`'s (same dimension).
    #[must_use]
    pub(crate) fn union(self, other: Self) -> Self {
        debug_assert_eq!(self.logical_dim, other.logical_dim);
        Self {
            max_rd: (
                self.max_rd.0.max(other.max_rd.0),
                self.max_rd.1.max(other.max_rd.1),
            ),
            logical_dim: self.logical_dim,
        }
    }
}

impl VerifiedIndex {
    /// This index's [`MapBounds`].
    #[must_use]
    pub(crate) fn map_bounds(&self) -> MapBounds {
        MapBounds {
            max_rd: self.max_rd(),
            logical_dim: self.logical_dim,
        }
    }
}

/// Builds the per-query map once the query is prepared (the shift depends on its error terms).
pub(crate) trait MapSpec: Sync {
    type Map: ScoreMap;
    fn build(&self, bounds: MapBounds, p: &PreparedQuery, n_q: u64) -> Self::Map;
}

impl MapSpec for Identity {
    type Map = Identity;
    fn build(&self, _bounds: MapBounds, _p: &PreparedQuery, _n_q: u64) -> Identity {
        Identity
    }
}

impl<'a, const L2: bool> MapSpec for IntMapSpec<'a, L2> {
    type Map = IntMap<'a, L2>;
    fn build(&self, bounds: MapBounds, p: &PreparedQuery, n_q: u64) -> IntMap<'a, L2> {
        // |D| <= sqrt(U_q U_d) <= U (both rows are quantized unit vectors), and every Stage-1 /
        // Stage-1.5 error is `e <= q_res_l2 * max d_hat_l2 + q_l2 * max r_l2`; soundness gives
        // |v| <= |D| + e, so |v| + e <= B = U + 2 e_max.
        let (max_r, max_dh) = bounds.max_rd;
        let u = u128::from(u_sq_bound(bounds.logical_dim));
        let e_max =
            u128::from(p.q_res_l2) * u128::from(max_dh) + u128::from(p.q_l2) * u128::from(max_r);
        let b = u + 2 * e_max;
        let n = u128::from(self.max_norm_q20);
        let a: u128 = if L2 { 2 * u128::from(n_q) } else { 1 };
        // |c| + r <= a n B + (L2) n^2 U = M  (~2^115 at the extremes: N < 2^40, B < 2^34).
        let m = a
            .checked_mul(n)
            .and_then(|x| x.checked_mul(b))
            .and_then(|x| x.checked_add(if L2 { n * n * u } else { 0 }))
            .expect("integer map bound fits u128");
        let shift = (128 - m.leading_zeros()).saturating_sub(61);
        IntMap {
            recs: self.recs,
            a: i64::try_from(a).expect("2 N_q < 2^41"),
            shift,
        }
    }
}

impl<const L2: bool> ScoreMap for IntMap<'_, L2> {
    const IDENTITY: bool = false;
    #[inline(always)]
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64) {
        self.stage_rec(self.recs[doc], v, e)
    }
    /// Lazy upper-bound pruning: the exact key is monotone non-decreasing in `D` (`a, N_d >= 0`),
    /// so `ub = key(v + e)` is its exact upper bound. A doc with `ub < cutoff * 2^s`, i.e.
    /// `floor(ub / 2^s) < cutoff`, is skipped before the full `(c, r)` map and both shifts; this
    /// prunes a superset of what the shifted `hi < cutoff` test in `push` would (`floor(ub/2^s)
    /// <= (c >> s) + (r >> s) + 1`) and is sound for the same reason: `cutoff * 2^s` is at most
    /// the exact key of a doc already held. Results are unchanged (exact); prune counts can only
    /// rise. `cutoff << s` is recomputed only when the running cutoff moves.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = cutoff_threshold(cut, self.shift);
        for (j, &(v, e)) in buf.iter().enumerate() {
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = cutoff_threshold(c, self.shift);
            }
            let rec = self.recs[doc_of(j)];
            if self.skips(rec, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage_rec(rec, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    #[inline(always)]
    fn push_range_masked(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: &[bool],
        buf: &[(i64, u64)],
    ) {
        debug_assert_eq!(dead.len(), buf.len());
        let mut cut = acc.running_cutoff();
        let mut tau = cutoff_threshold(cut, self.shift);
        for (j, (&is_dead, &(v, e))) in dead.iter().zip(buf.iter()).enumerate() {
            if is_dead {
                continue;
            }
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = cutoff_threshold(c, self.shift);
            }
            let rec = self.recs[doc0 + j];
            if self.skips(rec, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage_rec(rec, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    #[inline(always)]
    fn exact(&self, doc: usize, dot: i64) -> i128 {
        self.key(self.recs[doc], dot)
    }
}

impl<const L2: bool> IntMap<'_, L2> {
    /// The exact key at dot `d` (`|d| < 2^37`): Dot `N_d d`, L2 `N_d (a d - N_d U_d)`.
    #[inline(always)]
    fn key(&self, rec: DocRec, d: i64) -> i128 {
        let n = i128::from(rec.norm_q20);
        if L2 {
            (i128::from(self.a) * i128::from(d) - n * i128::from(rec.u_sq)) * n
        } else {
            n * i128::from(d)
        }
    }

    /// Lazy-prune test at threshold `tau = cutoff << s`: the key at the upper end `v + e`.
    #[inline(always)]
    fn skips(&self, rec: DocRec, v: i64, e: u64, tau: i128) -> bool {
        self.key(rec, v + e as i64) < tau
    }

    #[inline(always)]
    fn stage_rec(&self, rec: DocRec, v: i64, e: u64) -> (i64, u64) {
        let n = i128::from(rec.norm_q20);
        let (c, r) = if L2 {
            // `c = N_d (a v - N_d U_d)`, `r = N_d (a e)`: the inner terms are widening 64 x 64
            // products (`a < 2^41`, `|v|, e < 2^36`, `N_d < 2^40`, `U_d < 2^32`), leaving two
            // 128 x 64 products per doc. Same exact integers as `a N_d v - N_d^2 U_d`, `a N_d e`.
            let t = i128::from(self.a) * i128::from(v) - n * i128::from(rec.u_sq);
            let ae = i128::from(self.a) * i128::from(e);
            (t * n, ae * n)
        } else {
            // Widening 64 x 64 -> 128 products.
            (n * i128::from(v), n * i128::from(e))
        };
        // `|c| + r <= M < 2^s 2^61`, so both ends `(c >> s) -+ ((r >> s) + 2)` lie in
        // `(-2^61 - 4, 2^61 + 2)`: Lean `shift_range` (`Guard/Metric.lean`).
        ((c >> self.shift) as i64, ((r >> self.shift) as u64) + 2)
    }
}

/// Exact linear hybrid key `K = w_d D + c S_d` with `c = w_s S_REF^2` (cosine only): the
/// presented `w_d cos + w_s S` times `S_REF^2`. `S_d >= 0` is doc `d`'s exact sparse score.
/// Stage 1 maps `D in [v - e, v + e]` to `[w_d v + c S_d -+ w_d e]` and shifts it into `i64`
/// exactly as [`IntMap`] does (`|centre| + radius <= M < 2^s 2^61`).
pub(crate) struct HybridMap<'a, A> {
    sparse: &'a [A],
    w_d: i128,
    c: i128,
    shift: u32,
}

/// What a store passes to build a per-query [`HybridMap`].
#[derive(Clone, Copy)]
pub(crate) struct HybridMapSpec<'a, A> {
    /// `S_d` for every doc of the index (`u32` when every score fits, else `u64`).
    pub(crate) sparse: &'a [A],
    /// `max_d S_d`.
    pub(crate) sparse_max: u64,
    pub(crate) w_dense: u32,
    pub(crate) w_sparse: u32,
}

impl<'a, A: Copy + Into<u64> + Sync> MapSpec for HybridMapSpec<'a, A> {
    type Map = HybridMap<'a, A>;
    fn build(&self, bounds: MapBounds, p: &PreparedQuery, _n_q: u64) -> HybridMap<'a, A> {
        // `|v| + e <= B` as in `IntMapSpec::build`.
        let (max_r, max_dh) = bounds.max_rd;
        let u = u128::from(u_sq_bound(bounds.logical_dim));
        let e_max =
            u128::from(p.q_res_l2) * u128::from(max_dh) + u128::from(p.q_l2) * u128::from(max_r);
        let b = u + 2 * e_max;
        // `w_d B < 2^32 2^36` and `c max S < 2^62 2^64` (`S` is a `u64`), so `M < 2^127`:
        // no overflow for any weights, and every exact key fits `i128`.
        let c = u128::from(self.w_sparse) * (S_REF as u128) * (S_REF as u128);
        let m = u128::from(self.w_dense) * b + c * u128::from(self.sparse_max);
        let shift = (128 - m.leading_zeros()).saturating_sub(61);
        HybridMap {
            sparse: self.sparse,
            w_d: i128::from(self.w_dense),
            c: c as i128,
            shift,
        }
    }
}

impl<A: Copy + Into<u64> + Sync> ScoreMap for HybridMap<'_, A> {
    const IDENTITY: bool = false;
    #[inline(always)]
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64) {
        let c = self.w_d * i128::from(v) + self.c * i128::from(self.sparse[doc].into());
        let r = self.w_d * i128::from(e);
        ((c >> self.shift) as i64, ((r >> self.shift) as u64) + 2)
    }
    /// Lazy upper-bound pruning as in [`IntMap`]: the key is non-decreasing in `D` (`w_d >= 0`).
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = cutoff_threshold(cut, self.shift);
        for (j, &(v, e)) in buf.iter().enumerate() {
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = cutoff_threshold(c, self.shift);
            }
            let doc = doc_of(j);
            if self.skips(doc, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage(doc, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    #[inline(always)]
    fn push_range_masked(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: &[bool],
        buf: &[(i64, u64)],
    ) {
        debug_assert_eq!(dead.len(), buf.len());
        let mut cut = acc.running_cutoff();
        let mut tau = cutoff_threshold(cut, self.shift);
        for (j, (&is_dead, &(v, e))) in dead.iter().zip(buf.iter()).enumerate() {
            if is_dead {
                continue;
            }
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = cutoff_threshold(c, self.shift);
            }
            let doc = doc0 + j;
            if self.skips(doc, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage(doc, v, e);
            acc.push(pos0 + j, v, e);
        }
    }
    #[inline(always)]
    fn exact(&self, doc: usize, dot: i64) -> i128 {
        self.w_d * i128::from(dot) + self.c * i128::from(self.sparse[doc].into())
    }
}

impl<A: Copy + Into<u64> + Sync> HybridMap<'_, A> {
    /// Lazy-prune test at threshold `tau = cutoff << s`: the key at the upper end `v + e`.
    #[inline(always)]
    fn skips(&self, doc: usize, v: i64, e: u64, tau: i128) -> bool {
        self.exact(doc, v + e as i64) < tau
    }
}

/// One document through the engine's Dot / L2 / hybrid step, for the differential test against
/// `ultrafine-guard --mode metric` (Lean `StepOk`, `Guard/MetricCheck.lean`). Each function
/// runs the same `stage` and `skips` code as the scan loops and returns
/// `(c >> shift, (r >> shift) + 2, skip)`; `cut == i64::MIN` is the empty-heap sentinel.
#[doc(hidden)]
#[cfg(feature = "__internals")]
pub mod lean_bridge {
    use super::{DocRec, HybridMap, IntMap, ScoreMap, cutoff_threshold};

    /// Dot (`l2 == false`, key `N d`) or L2 (key `(a d - N U) N`) with `N = norm_q20`,
    /// `U = u_sq`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn int_step(
        l2: bool,
        a: i64,
        norm_q20: u64,
        u_sq: u32,
        shift: u32,
        v: i64,
        e: u64,
        cut: i64,
    ) -> (i64, u64, bool) {
        let recs = [DocRec { norm_q20, u_sq }];
        let tau = cutoff_threshold(cut, shift);
        if l2 {
            let m = IntMap::<true> {
                recs: &recs,
                a,
                shift,
            };
            let (cq, rq) = m.stage(0, v, e);
            (cq, rq, m.skips(recs[0], v, e, tau))
        } else {
            let m = IntMap::<false> {
                recs: &recs,
                a,
                shift,
            };
            let (cq, rq) = m.stage(0, v, e);
            (cq, rq, m.skips(recs[0], v, e, tau))
        }
    }

    /// Hybrid, key `w_d d + c s_d`.
    #[must_use]
    pub fn hybrid_step(
        w_d: u32,
        c: u128,
        s_d: u64,
        shift: u32,
        v: i64,
        e: u64,
        cut: i64,
    ) -> (i64, u64, bool) {
        let sparse = [s_d];
        let m = HybridMap {
            sparse: &sparse,
            w_d: i128::from(w_d),
            c: c as i128,
            shift,
        };
        let (cq, rq) = m.stage(0, v, e);
        (cq, rq, m.skips(0, v, e, cutoff_threshold(cut, shift)))
    }
}

/// Upper bound on `||u||_2^2` for a unit vector quantized to `i16` at `dim` coordinates.
///
/// Each coordinate is `round(S_REF * x_i)` of an `f64` unit vector, so it is off by at most
/// `1/2 + eps`, giving `||u|| <= S_REF + sqrt(dim)/2 + eps`. With `h = ceil((isqrt(dim)+1)/2)`
/// (> `sqrt(dim)/2`) and one unit for `eps`, the bound is `(S_REF + h + 1)^2`. This is slightly
/// above `S_REF^2`, so the Dot / L2 map's shift must use it (or the actual max), never `S_REF^2`.
#[must_use]
pub fn u_sq_bound(dim: usize) -> u64 {
    let h = ((dim as u64).isqrt() + 1).div_ceil(2);
    let n = S_REF as u64 + h + 1;
    n * n
}
