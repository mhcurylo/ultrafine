//! Score maps: how Stage-1 dot intervals and exact dots become ranking keys.

use super::VerifiedIndex;
use super::ceilsqrt_u64;
use super::certify::StreamingTopK;
use super::query::PreparedQuery;
use crate::quant::NORM_Q20_LIMIT;
use crate::simd::TILE_DOCS;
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

/// Docs per [`BlockBound`]: a whole number of tiles.
pub(crate) const BOUND_DOCS: usize = 8 * TILE_DOCS;

/// Bounds on the [`DocRec`]s of `BOUND_DOCS` consecutive docs, dead ones included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockBound {
    min_norm: u64,
    max_norm: u64,
    /// `min N_d^2 U_d` (`< 2^112`).
    min_n2_u: i128,
}

impl BlockBound {
    fn of(recs: &[DocRec]) -> Self {
        let mut b = Self {
            min_norm: u64::MAX,
            max_norm: 0,
            min_n2_u: i128::MAX,
        };
        for r in recs {
            let n = i128::from(r.norm_q20);
            b.min_norm = b.min_norm.min(r.norm_q20);
            b.max_norm = b.max_norm.max(r.norm_q20);
            b.min_n2_u = b.min_n2_u.min(n * n * i128::from(r.u_sq));
        }
        b
    }

    /// The bounds of all docs of `bounds`. Without any, a bound that no test is made against.
    pub(crate) fn over(bounds: &[Self]) -> Self {
        let mut all = Self::of(&[]);
        for b in bounds {
            all.min_norm = all.min_norm.min(b.min_norm);
            all.max_norm = all.max_norm.max(b.max_norm);
            all.min_n2_u = all.min_n2_u.min(b.min_n2_u);
        }
        all
    }

    /// Bring `bounds` up to date with `recs`, whose first `from` records are unchanged.
    pub(crate) fn refresh(bounds: &mut Vec<Self>, recs: &[DocRec], from: usize) {
        let b = from / BOUND_DOCS;
        bounds.truncate(b);
        bounds.extend(recs[b * BOUND_DOCS..].chunks(BOUND_DOCS).map(Self::of));
    }
}

/// How Stage-1 dot intervals and exact dots become ranking keys. Cosine is the identity; Dot
/// and L2 are the exact integer maps of [`IntMap`]. Monomorphized, so the cosine scan pays
/// nothing for the Dot / L2 maps.
pub(crate) trait ScoreMap: Sync {
    /// `true` only for [`Identity`]: Stage-1 centres are then dot estimates themselves.
    const IDENTITY: bool;
    /// Whether [`Self::push_tiles`] drops whole tiles on their largest centre.
    const TILE_REJECT: bool = false;
    /// Whether one query pushes scattered docs through [`Self::push_ids`]. For cosine this is no
    /// faster than reading every error bound.
    const PUSH_IDS_ONE: bool = false;
    /// Whether a batch does. For Dot and L2 this is slower when the bound of all docs drops few
    /// tiles.
    const PUSH_IDS_BATCH: bool = false;
    /// Push docs `doc0..doc0 + vals.len()` (`doc0` a multiple of `TILE_DOCS`, at most
    /// `BOUND_DOCS` docs) at positions `pos0..` from their Stage-1 centres `vals`, except those
    /// whose bit in `dead[t]` (`t = j / TILE_DOCS`, bit `j % TILE_DOCS`) is set. `top(t)` is at
    /// least every centre of tile `t`. With `TILE_REJECT`, a tile is dropped on `top(t)` when
    /// `e_max`, at least every error bound, shows that `acc` drops every doc. The test may use any
    /// earlier cutoff of the scan: `acc` never lowers its cutoff, so a tile below it stays below
    /// (Lean `cosine_tile_drop_is_push`, `block_drop_is_push_later`). `errs_of(d, out)` writes the
    /// error bounds of docs `d..d + out.len()`.
    #[allow(clippy::too_many_arguments)]
    fn push_tiles(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: Option<&[u16]>,
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        errs_of: impl Fn(usize, &mut [u64]),
    );
    /// [`Self::push_tiles`] for docs `ids`, in any order: `vals[j]` is the centre of doc `ids[j]`
    /// at position `pos_of(j)`, a tile is [`TILE_DOCS`] consecutive ids, and `err_of(doc)` is a
    /// doc's error bound. Only maps with `PUSH_IDS_ONE` or `PUSH_IDS_BATCH` have it.
    #[allow(clippy::too_many_arguments)]
    fn push_ids(
        &self,
        _acc: &mut StreamingTopK,
        _pos_of: impl Fn(usize) -> usize,
        _ids: &[usize],
        _vals: &[i64],
        _top: impl Fn(usize) -> i64,
        _e_max: i64,
        _err_of: impl Fn(usize) -> u64,
    ) {
        unreachable!("the map has no PUSH_IDS_*")
    }
    /// Map a tracked dot interval `D in [v - e, v + e]` of doc `doc` to a tracked `i64` key
    /// interval that encloses (a monotone image of) the doc's exact key.
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64);
    /// The exact ranking key of doc `doc` given its exact dot `D = <u_q, u_d>`.
    fn exact(&self, doc: usize, dot: i64) -> i128;
    /// Map and push one scored slice: `buf[j]` is global position `pos_of(j)`, local doc `doc_of(j)`.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos_of: impl Fn(usize) -> usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        for (j, &(v, e)) in buf.iter().enumerate() {
            let (v, e) = self.stage(doc_of(j), v, e);
            acc.push(pos_of(j), v, e);
        }
    }
    /// Map and push one contiguous tile window: `buf[j]` is doc `doc0 + j` at position
    /// `pos0 + j`, skipped when bit `j % TILE_DOCS` of `dead[j / TILE_DOCS]` is set.
    #[inline(always)]
    fn push_range_masked(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: &[u16],
        buf: &[(i64, u64)],
    ) {
        debug_assert_eq!(dead.len(), buf.len().div_ceil(TILE_DOCS));
        for (t, (&mask, tile)) in dead.iter().zip(buf.chunks(TILE_DOCS)).enumerate() {
            if mask == u16::MAX {
                continue;
            }
            let at = t * TILE_DOCS;
            let live = u32::from(!mask) & ((1u32 << tile.len()) - 1);
            for lane in set_bits(live) {
                let (v, e) = tile[lane];
                let (v, e) = self.stage(doc0 + at + lane, v, e);
                acc.push(pos0 + at + lane, v, e);
            }
        }
    }
}

/// The lazy-skip threshold `(c - 2) << shift` of running cutoff `c`: a doc whose exact upper key
/// `ub` is below it is one [`StreamingTopK::push`] drops. `push` tests the shifted upper end
/// `hi = (c' >> s) + (r >> s) + 2` of the key interval `c' -+ r`, and `ub = c' + r` gives
/// `floor(ub / 2^s) <= hi <= floor(ub / 2^s) + 2`, so `floor(ub / 2^s) < c - 2` implies `hi < c`
/// (Lean `lazy_skip_implies_push_drop`). A threshold of `c << shift` would also skip docs `push`
/// keeps, whose `hi` can be the certificate's `sigma`.
///
/// Live cutoffs are Stage-1 values (`|x| < 2^61 + 4`), so the shifted value fits in `i128`; the
/// not-yet-pruning sentinel `i64::MIN` maps to `i128::MIN`.
#[inline(always)]
fn skip_threshold(c: i64, shift: u32) -> i128 {
    if c == i64::MIN {
        i128::MIN
    } else {
        i128::from(c.saturating_sub(2)) << shift
    }
}

/// The positions of the set bits of `mask`, ascending.
#[inline(always)]
fn set_bits(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = mask.trailing_zeros() as usize;
        (mask != 0).then(|| {
            mask &= mask - 1;
            i
        })
    })
}

/// Cosine: the key is the dot itself.
pub(crate) struct Identity;

impl ScoreMap for Identity {
    const IDENTITY: bool = true;
    const TILE_REJECT: bool = true;
    const PUSH_IDS_BATCH: bool = true;
    #[inline(always)]
    fn push_tiles(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: Option<&[u16]>,
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        errs_of: impl Fn(usize, &mut [u64]),
    ) {
        let thresh = acc.cosine_lazy_v_thresh(e_max as u128);
        let tiles = 0..vals.len().div_ceil(TILE_DOCS);
        for t in set_bits(tiles.fold(0, |m, t| m | u32::from(top(t) >= thresh) << t)) {
            let dead_mask = dead.map_or(0u16, |d| d[t]);
            if dead_mask == u16::MAX {
                continue;
            }
            let at = t * TILE_DOCS;
            let tile = &vals[at..vals.len().min(at + TILE_DOCS)];
            let mut errs = [0u64; TILE_DOCS];
            let errs = &mut errs[..tile.len()];
            errs_of(doc0 + at, errs);
            // Which lanes reach the cutoff is unpredictable, so they are picked without a branch.
            let cut = acc.running_cutoff();
            let lanes = tile.iter().zip(&*errs).enumerate();
            let lanes = lanes.fold(0u32, |m, (lane, (&v, &e))| {
                m | u32::from(v + e as i64 >= cut) << lane
            });
            for lane in set_bits(lanes & !u32::from(dead_mask)) {
                acc.push(pos0 + at + lane, tile[lane], errs[lane]);
            }
        }
    }
    #[inline(always)]
    fn push_ids(
        &self,
        acc: &mut StreamingTopK,
        pos_of: impl Fn(usize) -> usize,
        ids: &[usize],
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        err_of: impl Fn(usize) -> u64,
    ) {
        let thresh = acc.cosine_lazy_v_thresh(e_max as u128);
        let tiles = 0..vals.len().div_ceil(TILE_DOCS);
        for t in set_bits(tiles.fold(0, |m, t| m | u32::from(top(t) >= thresh) << t)) {
            let at = t * TILE_DOCS;
            let tile = &vals[at..vals.len().min(at + TILE_DOCS)];
            // Without a branch, as in `push_tiles`; only these lanes read an error bound.
            let lanes = tile.iter().enumerate();
            let lanes = lanes.fold(0u32, |m, (l, &v)| m | u32::from(v >= thresh) << l);
            for lane in set_bits(lanes) {
                acc.push(pos_of(at + lane), tile[lane], err_of(ids[at + lane]));
            }
        }
    }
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
    bounds: &'a [BlockBound],
    /// [`BlockBound::over`] `bounds`.
    all: BlockBound,
    /// L2 only: `2 N_q` (`< 2^41`).
    a: i64,
    shift: u32,
}

/// What a store passes to build a per-query [`IntMap`] (`L2 = false`: Dot).
#[derive(Clone, Copy)]
pub(crate) struct IntMapSpec<'a, const L2: bool> {
    pub(crate) recs: &'a [DocRec],
    /// [`BlockBound::refresh`]ed from `recs`.
    pub(crate) bounds: &'a [BlockBound],
    /// [`BlockBound::over`] `bounds`.
    pub(crate) all: BlockBound,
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

impl MapBounds {
    /// Whether every key bound `M` of [`IntMapSpec`] and [`HybridMapSpec`] over docs with these
    /// bounds is below `2^127`, for any query, any norms `< 2^40` and any weights. The bounds of
    /// quantized unit rows pass up to dimension `2^30`; loaded columns are checked against it.
    #[must_use]
    pub(crate) fn maps_fit(self) -> bool {
        let u = u128::from(u_sq_bound(self.logical_dim));
        // `prepare_query` rounds each coordinate to a multiple of its scale (`<= 259`), so the
        // query residual is at most 130 per coordinate; `q_l2^2 <= U`.
        let q_res = u128::from(ceilsqrt_u64(self.logical_dim as u64 * 130 * 130));
        let q_l2 = u128::from(ceilsqrt_u64(u_sq_bound(self.logical_dim)));
        let (max_r, max_dh) = self.max_rd;
        let e_max = q_res * u128::from(max_dh) + q_l2 * u128::from(max_r);
        let n = u128::from(NORM_Q20_LIMIT);
        let l2 = (2 * n * n)
            .checked_mul(u + 2 * e_max)
            .and_then(|m| m.checked_add(n * n * u));
        l2.is_some_and(|m| m < 1 << 127)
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
        // `MapBounds::maps_fit` (checked when a segment is loaded) gives M < 2^127.
        let m = a
            .checked_mul(n)
            .and_then(|x| x.checked_mul(b))
            .and_then(|x| x.checked_add(if L2 { n * n * u } else { 0 }))
            .expect("integer map bound fits u128");
        let shift = (128 - m.leading_zeros()).saturating_sub(61);
        IntMap {
            recs: self.recs,
            bounds: self.bounds,
            all: self.all,
            a: i64::try_from(a).expect("2 N_q < 2^41"),
            shift,
        }
    }
}

impl<const L2: bool> ScoreMap for IntMap<'_, L2> {
    const IDENTITY: bool = false;
    const TILE_REJECT: bool = true;
    const PUSH_IDS_ONE: bool = true;
    #[inline(always)]
    fn push_tiles(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: Option<&[u16]>,
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        errs_of: impl Fn(usize, &mut [u64]),
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = skip_threshold(cut, self.shift);
        let mut cached_blk = usize::MAX;
        let mut cached = (0i128, 0i128, 0i128);
        for (t, tile) in vals.chunks(TILE_DOCS).enumerate() {
            let at = t * TILE_DOCS;
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = skip_threshold(c, self.shift);
            }
            if cut != i64::MIN {
                let blk = (doc0 + at) / BOUND_DOCS;
                if blk != cached_blk {
                    cached_blk = blk;
                    cached = self.block_coeff(self.bounds[blk]);
                }
                if Self::block_ub(cached, top(t) + e_max) < tau {
                    continue;
                }
            }
            let dead_mask = dead.map_or(0u16, |d| d[t]);
            if dead_mask == u16::MAX {
                continue;
            }
            let mut errs = [0u64; TILE_DOCS];
            let errs = &mut errs[..tile.len()];
            errs_of(doc0 + at, errs);
            let recs = &self.recs[doc0 + at..][..tile.len()];
            for (lane, ((&v, &e), &rec)) in tile.iter().zip(&*errs).zip(recs).enumerate() {
                if (dead_mask >> lane) & 1 != 0 {
                    continue;
                }
                let j = at + lane;
                let c = acc.running_cutoff();
                if c != cut {
                    cut = c;
                    tau = skip_threshold(c, self.shift);
                }
                if self.skips(rec, v, e, tau) {
                    continue;
                }
                let (v, e) = self.stage_rec(rec, v, e);
                acc.push(pos0 + j, v, e);
            }
        }
    }
    #[inline(always)]
    fn push_ids(
        &self,
        acc: &mut StreamingTopK,
        pos_of: impl Fn(usize) -> usize,
        ids: &[usize],
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        err_of: impl Fn(usize) -> u64,
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = skip_threshold(cut, self.shift);
        let coeff = self.block_coeff(self.all);
        for (t, tile) in vals.chunks(TILE_DOCS).enumerate() {
            let at = t * TILE_DOCS;
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = skip_threshold(c, self.shift);
            }
            if cut != i64::MIN && Self::block_ub(coeff, top(t) + e_max) < tau {
                continue;
            }
            for (j, &v) in (at..).zip(tile) {
                let rec = self.recs[ids[j]];
                let c = acc.running_cutoff();
                if c != cut {
                    cut = c;
                    tau = skip_threshold(c, self.shift);
                }
                // The key does not decrease with the error: most docs need no bound of their own.
                if self.skips(rec, v, e_max as u64, tau) {
                    continue;
                }
                let e = err_of(ids[j]);
                if self.skips(rec, v, e, tau) {
                    continue;
                }
                let (v, e) = self.stage_rec(rec, v, e);
                acc.push(pos_of(j), v, e);
            }
        }
    }
    #[inline(always)]
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64) {
        self.stage_rec(self.recs[doc], v, e)
    }
    /// Lazy upper-bound pruning: the exact key is monotone non-decreasing in `D` (`a, N_d >= 0`),
    /// so `ub = key(v + e)` is its exact upper bound. A doc with `ub` below [`skip_threshold`] is
    /// skipped before the full `(c, r)` map and both shifts. `push` would drop every such doc, so
    /// the partition and the certificate are those of pushing all docs. The threshold is
    /// recomputed only when the running cutoff moves.
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos_of: impl Fn(usize) -> usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = skip_threshold(cut, self.shift);
        for (j, &(v, e)) in buf.iter().enumerate() {
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = skip_threshold(c, self.shift);
            }
            let rec = self.recs[doc_of(j)];
            if self.skips(rec, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage_rec(rec, v, e);
            acc.push(pos_of(j), v, e);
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

    /// Per-block coefficients `(a * max_norm, a * min_norm, min_n2_u)` for [`Self::block_ub`],
    /// computed once per [`BOUND_DOCS`] block instead of once per [`TILE_DOCS`] tile.
    #[inline(always)]
    fn block_coeff(&self, b: BlockBound) -> (i128, i128, i128) {
        if L2 {
            let a = i128::from(self.a);
            (
                a * i128::from(b.max_norm),
                a * i128::from(b.min_norm),
                b.min_n2_u,
            )
        } else {
            (i128::from(b.max_norm), i128::from(b.min_norm), 0)
        }
    }

    /// Upper bound on [`Self::key`] at any dot `<= d` over the docs of a block whose cached
    /// coefficients are `c`: `N (a d) - N^2 U <= N* (a d) - min N^2 U`.
    #[inline(always)]
    fn block_ub((a_max, a_min, min_n2_u): (i128, i128, i128), d: i64) -> i128 {
        let a_n = if d >= 0 { a_max } else { a_min };
        if L2 {
            i128::from(d) * a_n - min_n2_u
        } else {
            i128::from(d) * a_n
        }
    }

    /// Upper bound on [`Self::key`] at any dot `<= d` over the docs of `b`.
    #[cfg(any(test, feature = "__internals"))]
    #[inline(always)]
    fn block_key(&self, b: BlockBound, d: i64) -> i128 {
        Self::block_ub(self.block_coeff(b), d)
    }

    /// Whether [`Self::skips`] holds for every doc of `b` whose upper end `v + e` is at most `d`
    /// (Lean `blockOk_skips`, `Guard/MetricCheck.lean`).
    #[cfg(any(test, feature = "__internals"))]
    #[inline(always)]
    fn skips_block(&self, b: BlockBound, d: i64, tau: i128) -> bool {
        self.block_key(b, d) < tau
    }

    /// Lazy-prune test at `tau` from [`skip_threshold`]: the key at the upper end `v + e`.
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

/// Per-window cursor over [`SparseScores`] for sequential Stage-1 scans.
pub(crate) trait SparseCursor {
    /// Upper bound on `score(d)` for every `d in doc0..doc0 + len` (`1 <= len <= TILE_DOCS`).
    fn tile_max(&mut self, doc0: usize, len: usize) -> u64;
    /// Exact sparse score of `doc`. Fast for non-decreasing `doc`; exact for any `doc`.
    fn score(&mut self, doc: usize) -> u64;
}

/// Sparse score lookup per segment-local doc for [`HybridMap`].
pub(crate) trait SparseScores: Copy + Sync {
    type Cursor: SparseCursor;
    fn score(&self, doc: usize) -> u64;
    fn cursor(&self, first_doc: usize) -> Self::Cursor;
}

#[cfg(any(test, feature = "__internals"))]
impl SparseCursor for &[u32] {
    #[inline(always)]
    fn tile_max(&mut self, doc0: usize, len: usize) -> u64 {
        self[doc0..doc0 + len]
            .iter()
            .copied()
            .max()
            .map_or(0, u64::from)
    }
    #[inline(always)]
    fn score(&mut self, doc: usize) -> u64 {
        u64::from(self[doc])
    }
}

#[cfg(any(test, feature = "__internals"))]
impl SparseScores for &[u32] {
    type Cursor = Self;
    #[inline(always)]
    fn score(&self, doc: usize) -> u64 {
        u64::from(self[doc])
    }
    #[inline(always)]
    fn cursor(&self, _first_doc: usize) -> Self {
        self
    }
}

#[cfg(any(test, feature = "__internals"))]
impl SparseCursor for &[u64] {
    #[inline(always)]
    fn tile_max(&mut self, doc0: usize, len: usize) -> u64 {
        self[doc0..doc0 + len].iter().copied().max().unwrap_or(0)
    }
    #[inline(always)]
    fn score(&mut self, doc: usize) -> u64 {
        self[doc]
    }
}

#[cfg(any(test, feature = "__internals"))]
impl SparseScores for &[u64] {
    type Cursor = Self;
    #[inline(always)]
    fn score(&self, doc: usize) -> u64 {
        self[doc]
    }
    #[inline(always)]
    fn cursor(&self, _first_doc: usize) -> Self {
        self
    }
}

/// Dense sparse scores covering a contiguous subrange of a segment (`0` outside), with
/// precomputed per-`TILE_DOCS` maxima indexed by global tile.
#[derive(Clone, Copy)]
pub(crate) struct OffsetScores<'a, A> {
    slice: &'a [A],
    offset: usize,
    tile_max: &'a [A],
    tile0: usize,
    seg_base: usize,
}

impl<'a, A> OffsetScores<'a, A> {
    /// View of a global dense score array `scores` starting at `dense_base` (and its per-tile
    /// maxima `tile_max`, starting at global tile `dense_base / TILE_DOCS`) restricted to the
    /// segment `seg_base..seg_base + seg_len`.
    #[inline]
    pub(crate) fn for_segment(
        scores: &'a [A],
        tile_max: &'a [A],
        dense_base: usize,
        seg_base: usize,
        seg_len: usize,
    ) -> Self {
        let dense_end = dense_base + scores.len();
        let lo = seg_base.max(dense_base);
        let hi = (seg_base + seg_len).min(dense_end);
        let tile0 = dense_base / TILE_DOCS;
        if lo >= hi {
            Self {
                slice: &[],
                offset: 0,
                tile_max: &[],
                tile0,
                seg_base,
            }
        } else {
            Self {
                slice: &scores[lo - dense_base..hi - dense_base],
                offset: lo - seg_base,
                tile_max,
                tile0,
                seg_base,
            }
        }
    }
}

impl<A: Copy + Into<u64> + Sync> SparseCursor for OffsetScores<'_, A> {
    #[inline(always)]
    fn tile_max(&mut self, doc0: usize, len: usize) -> u64 {
        debug_assert!(len > 0 && len <= TILE_DOCS);
        if self.slice.is_empty() {
            return 0;
        }
        let g_lo = self.seg_base + doc0;
        let g_hi = g_lo + len - 1;
        let t_lo = g_lo / TILE_DOCS;
        let t_hi = g_hi / TILE_DOCS;
        let get = |t: usize| {
            t.checked_sub(self.tile0)
                .and_then(|i| self.tile_max.get(i))
                .map_or(0, |&x| x.into())
        };
        let m = get(t_lo);
        if t_hi == t_lo { m } else { m.max(get(t_hi)) }
    }
    #[inline(always)]
    fn score(&mut self, doc: usize) -> u64 {
        SparseScores::score(self, doc)
    }
}

impl<A: Copy + Into<u64> + Sync> SparseScores for OffsetScores<'_, A> {
    type Cursor = Self;
    #[inline(always)]
    fn score(&self, doc: usize) -> u64 {
        doc.checked_sub(self.offset)
            .and_then(|i| self.slice.get(i))
            .map_or(0, |&x| x.into())
    }
    #[inline(always)]
    fn cursor(&self, _first_doc: usize) -> Self {
        *self
    }
}

/// Strictly ascending positive `(global_slot, score)` pairs restricted to one segment.
#[derive(Clone, Copy)]
pub(crate) struct SparsePairs<'a> {
    pairs: &'a [(u32, u64)],
    doc_base: usize,
}

/// Monotonic forward cursor over [`SparsePairs`]: `O(1)` amortized per ascending doc, falling back
/// to binary search only if queried out of order.
pub(crate) struct SparsePairsCursor<'a> {
    pairs: &'a [(u32, u64)],
    doc_base: usize,
    pos: usize,
}

impl SparsePairsCursor<'_> {
    #[inline(always)]
    fn seek(&mut self, slot: u32) {
        if self.pos > 0 && self.pairs[self.pos - 1].0 >= slot {
            self.pos = self.pairs.partition_point(|&(s, _)| s < slot);
        }
        while self.pos < self.pairs.len() && self.pairs[self.pos].0 < slot {
            self.pos += 1;
        }
    }
}

impl SparseCursor for SparsePairsCursor<'_> {
    #[inline(always)]
    fn tile_max(&mut self, doc0: usize, len: usize) -> u64 {
        if self.pairs.is_empty() {
            return 0;
        }
        let lo = (self.doc_base + doc0) as u32;
        let hi = lo + len as u32;
        self.seek(lo);
        let mut i = self.pos;
        let mut m = 0u64;
        while i < self.pairs.len() && self.pairs[i].0 < hi {
            m = m.max(self.pairs[i].1);
            i += 1;
        }
        m
    }

    #[inline(always)]
    fn score(&mut self, doc: usize) -> u64 {
        if self.pairs.is_empty() {
            return 0;
        }
        let slot = (self.doc_base + doc) as u32;
        self.seek(slot);
        if self.pos < self.pairs.len() && self.pairs[self.pos].0 == slot {
            let sc = self.pairs[self.pos].1;
            self.pos += 1;
            sc
        } else {
            0
        }
    }
}

impl<'a> SparsePairs<'a> {
    /// Sub-slice of sorted `pairs` falling inside `seg_base..seg_base + seg_len`.
    #[inline]
    pub(crate) fn for_segment(pairs: &'a [(u32, u64)], seg_base: usize, seg_len: usize) -> Self {
        let lo = pairs.partition_point(|&(s, _)| (s as usize) < seg_base);
        let hi = lo + pairs[lo..].partition_point(|&(s, _)| (s as usize) < seg_base + seg_len);
        Self {
            pairs: &pairs[lo..hi],
            doc_base: seg_base,
        }
    }
}

impl<'a> SparseScores for SparsePairs<'a> {
    type Cursor = SparsePairsCursor<'a>;
    #[inline(always)]
    fn score(&self, doc: usize) -> u64 {
        if self.pairs.is_empty() {
            return 0;
        }
        let slot = (self.doc_base + doc) as u32;
        self.pairs
            .binary_search_by_key(&slot, |&(s, _)| s)
            .map_or(0, |i| self.pairs[i].1)
    }
    #[inline(always)]
    fn cursor(&self, first_doc: usize) -> SparsePairsCursor<'a> {
        let first_slot = (self.doc_base + first_doc) as u32;
        let pos = self.pairs.partition_point(|&(s, _)| s < first_slot);
        SparsePairsCursor {
            pairs: self.pairs,
            doc_base: self.doc_base,
            pos,
        }
    }
}

/// Exact linear hybrid key `K = w_d D + c S_d` with `c = w_s S_REF^2` (cosine only): the
/// presented `w_d cos + w_s S` times `S_REF^2`. `S_d >= 0` is doc `d`'s exact sparse score.
/// Stage 1 maps `D in [v - e, v + e]` to `[w_d v + c S_d -+ w_d e]` and shifts it into `i64`
/// exactly as [`IntMap`] does (`|centre| + radius <= M < 2^s 2^61`).
pub(crate) struct HybridMap<S> {
    sparse: S,
    w_d: i128,
    c: i128,
    shift: u32,
}

/// What a store passes to build a per-query [`HybridMap`].
#[derive(Clone, Copy)]
pub(crate) struct HybridMapSpec<S> {
    /// `S_d` lookup for every doc of the index.
    pub(crate) sparse: S,
    /// `max_d S_d`.
    pub(crate) sparse_max: u64,
    pub(crate) w_dense: u32,
    pub(crate) w_sparse: u32,
}

impl<S: SparseScores> MapSpec for HybridMapSpec<S> {
    type Map = HybridMap<S>;
    fn build(&self, bounds: MapBounds, p: &PreparedQuery, _n_q: u64) -> HybridMap<S> {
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

impl<S: SparseScores> ScoreMap for HybridMap<S> {
    const IDENTITY: bool = false;
    const TILE_REJECT: bool = true;
    #[inline(always)]
    fn push_tiles(
        &self,
        acc: &mut StreamingTopK,
        pos0: usize,
        doc0: usize,
        dead: Option<&[u16]>,
        vals: &[i64],
        top: impl Fn(usize) -> i64,
        e_max: i64,
        errs_of: impl Fn(usize, &mut [u64]),
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = skip_threshold(cut, self.shift);
        let mut cursor = self.sparse.cursor(doc0);
        for (t, tile) in vals.chunks(TILE_DOCS).enumerate() {
            let at = t * TILE_DOCS;
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = skip_threshold(c, self.shift);
            }
            let s_max = cursor.tile_max(doc0 + at, tile.len());
            if cut != i64::MIN && self.skips_tile(top(t) + e_max, s_max, tau) {
                continue;
            }
            let dead_mask = dead.map_or(0u16, |d| d[t]);
            if dead_mask == u16::MAX {
                continue;
            }
            let mut errs = [0u64; TILE_DOCS];
            let errs = &mut errs[..tile.len()];
            errs_of(doc0 + at, errs);
            for (lane, (&v, &e)) in tile.iter().zip(&*errs).enumerate() {
                if (dead_mask >> lane) & 1 != 0 {
                    continue;
                }
                let j = at + lane;
                let c = acc.running_cutoff();
                if c != cut {
                    cut = c;
                    tau = skip_threshold(c, self.shift);
                }
                let s = if s_max == 0 {
                    0
                } else {
                    cursor.score(doc0 + j)
                };
                if self.skips_score(s, v, e, tau) {
                    continue;
                }
                let (v, e) = self.stage_score(s, v, e);
                acc.push(pos0 + j, v, e);
            }
        }
    }
    #[inline(always)]
    fn stage(&self, doc: usize, v: i64, e: u64) -> (i64, u64) {
        self.stage_score(self.sparse.score(doc), v, e)
    }
    /// Lazy upper-bound pruning as in [`IntMap`]: the key is non-decreasing in `D` (`w_d >= 0`).
    #[inline(always)]
    fn push_range(
        &self,
        acc: &mut StreamingTopK,
        pos_of: impl Fn(usize) -> usize,
        doc_of: impl Fn(usize) -> usize,
        buf: &[(i64, u64)],
    ) {
        let mut cut = acc.running_cutoff();
        let mut tau = skip_threshold(cut, self.shift);
        let mut cursor = self
            .sparse
            .cursor(if buf.is_empty() { 0 } else { doc_of(0) });
        for (j, &(v, e)) in buf.iter().enumerate() {
            let c = acc.running_cutoff();
            if c != cut {
                cut = c;
                tau = skip_threshold(c, self.shift);
            }
            let s = cursor.score(doc_of(j));
            if self.skips_score(s, v, e, tau) {
                continue;
            }
            let (v, e) = self.stage_score(s, v, e);
            acc.push(pos_of(j), v, e);
        }
    }
    #[inline(always)]
    fn exact(&self, doc: usize, dot: i64) -> i128 {
        self.key_score(self.sparse.score(doc), dot)
    }
}

impl<S: SparseScores> HybridMap<S> {
    #[inline(always)]
    fn key_score(&self, s: u64, d: i64) -> i128 {
        self.w_d * i128::from(d) + self.c * i128::from(s)
    }

    /// Tile-reject test at `tau` from [`skip_threshold`]: upper key at dot `<= d` and sparse score
    /// `<= s_max` (Lean `hybridBlockOk_skips`, `Guard/MetricCheck.lean`).
    #[inline(always)]
    fn skips_tile(&self, d: i64, s_max: u64, tau: i128) -> bool {
        self.key_score(s_max, d) < tau
    }

    /// Lazy-prune test at `tau` from [`skip_threshold`]: the key at the upper end `v + e`.
    #[inline(always)]
    fn skips_score(&self, s: u64, v: i64, e: u64, tau: i128) -> bool {
        self.key_score(s, v + e as i64) < tau
    }

    #[inline(always)]
    fn stage_score(&self, s: u64, v: i64, e: u64) -> (i64, u64) {
        let c = self.key_score(s, v);
        let r = self.w_d * i128::from(e);
        ((c >> self.shift) as i64, ((r >> self.shift) as u64) + 2)
    }

    #[cfg(feature = "__internals")]
    #[inline(always)]
    fn skips(&self, doc: usize, v: i64, e: u64, tau: i128) -> bool {
        self.skips_score(self.sparse.score(doc), v, e, tau)
    }
}

/// Single decisions of the scan loops, for the differential tests against `ultrafine-guard`. Each
/// function runs the code that the loops run; `cut == i64::MIN` is the empty-heap sentinel.
///
/// `int_step` and `hybrid_step` take one document through the Dot / L2 / hybrid step (`--mode
/// metric`, Lean `StepOk`, `Guard/MetricCheck.lean`) and return
/// `(c >> shift, (r >> shift) + 2, skip)`.
#[doc(hidden)]
#[cfg(feature = "__internals")]
pub mod lean_bridge {
    use std::cell::Cell;
    use std::sync::atomic::AtomicI64;

    use super::super::VerifiedIndex;
    use super::super::certify::StreamingTopK;
    use super::super::finish::STAGE15_REFINE_THRESHOLD;
    use super::{
        BlockBound, DocRec, HybridMap, HybridMapSpec, Identity, IntMap, IntMapSpec, MapSpec,
        OffsetScores, ScoreMap, SparseCursor, SparsePairs, SparseScores, TILE_DOCS, skip_threshold,
    };
    use crate::error::Result;
    use crate::simd::rows::tops_of;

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
        let bounds = [super::BlockBound::of(&recs)];
        let tau = skip_threshold(cut, shift);
        if l2 {
            let m = IntMap::<true> {
                recs: &recs,
                bounds: &bounds,
                all: BlockBound::over(&bounds),
                a,
                shift,
            };
            let (cq, rq) = m.stage(0, v, e);
            (cq, rq, m.skips(recs[0], v, e, tau))
        } else {
            let m = IntMap::<false> {
                recs: &recs,
                bounds: &bounds,
                all: BlockBound::over(&bounds),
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
            sparse: &sparse[..],
            w_d: i128::from(w_d),
            c: c as i128,
            shift,
        };
        let (cq, rq) = m.stage(0, v, e);
        (cq, rq, m.skips(0, v, e, skip_threshold(cut, shift)))
    }

    fn recs_of(docs: &[(u64, u32)]) -> Vec<DocRec> {
        docs.iter()
            .map(|&(norm_q20, u_sq)| DocRec { norm_q20, u_sq })
            .collect()
    }

    /// The bounds `(min N, max N, min N^2 U)` of a block of docs `(N, U)`, and whether a tile of
    /// it whose upper ends are at most `d` is dropped (`--mode block`, Lean `BlockOk`).
    #[must_use]
    pub fn block_step(
        l2: bool,
        a: i64,
        docs: &[(u64, u32)],
        shift: u32,
        d: i64,
        cut: i64,
    ) -> (u64, u64, i128, bool) {
        let b = BlockBound::of(&recs_of(docs));
        let tau = skip_threshold(cut, shift);
        let (recs, bounds) = (&[][..], &[][..]);
        let skip = if l2 {
            IntMap::<true> {
                recs,
                bounds,
                all: BlockBound::over(bounds),
                a,
                shift,
            }
            .skips_block(b, d, tau)
        } else {
            IntMap::<false> {
                recs,
                bounds,
                all: BlockBound::over(bounds),
                a,
                shift,
            }
            .skips_block(b, d, tau)
        };
        (b.min_norm, b.max_norm, b.min_n2_u, skip)
    }

    /// Merged bounds (`BlockBound::over`, used by `IntMap::push_ids`) across multiple blocks of
    /// docs `(N, U)`, and whether a tile whose upper ends are at most `d` is dropped (`--mode
    /// block`, Lean `BlockOk` / `Spec.block_over_covers`).
    #[must_use]
    pub fn block_over_step(
        l2: bool,
        a: i64,
        blocks: &[&[(u64, u32)]],
        shift: u32,
        d: i64,
        cut: i64,
    ) -> (u64, u64, i128, bool) {
        let per_block: Vec<BlockBound> = blocks
            .iter()
            .map(|docs| BlockBound::of(&recs_of(docs)))
            .collect();
        let all = BlockBound::over(&per_block);
        let tau = skip_threshold(cut, shift);
        let (recs, bounds) = (&[][..], &[][..]);
        let skip = if l2 {
            IntMap::<true> {
                recs,
                bounds,
                all,
                a,
                shift,
            }
            .skips_block(all, d, tau)
        } else {
            IntMap::<false> {
                recs,
                bounds,
                all,
                a,
                shift,
            }
            .skips_block(all, d, tau)
        };
        (all.min_norm, all.max_norm, all.min_n2_u, skip)
    }

    /// The per-tile sparse bound `s_max` (checked across both `OffsetScores` and `SparsePairs`)
    /// and whether a hybrid tile whose upper dot ends are at most `d` is dropped (`--mode
    /// hybrid-block`, Lean `HybridBlockOk`).
    #[must_use]
    pub fn hybrid_block_step(
        w_d: u32,
        c: u128,
        scores: &[u64],
        shift: u32,
        d: i64,
        cut: i64,
    ) -> (u64, bool) {
        let len = scores.len();
        let tile_max = vec![scores.iter().copied().max().unwrap_or(0)];
        let dense = OffsetScores::for_segment(scores, &tile_max, 0, 0, len);
        let pairs_vec: Vec<(u32, u64)> = scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0)
            .map(|(i, &s)| (i as u32, s))
            .collect();
        let pairs = SparsePairs::for_segment(&pairs_vec, 0, len);
        let s_max_dense = dense.cursor(0).tile_max(0, len);
        let s_max_pairs = pairs.cursor(0).tile_max(0, len);
        assert_eq!(s_max_dense, s_max_pairs);
        let m = HybridMap {
            sparse: dense,
            w_d: i128::from(w_d),
            c: c as i128,
            shift,
        };
        let skip = cut != i64::MIN && m.skips_tile(d, s_max_dense, skip_threshold(cut, shift));
        (s_max_dense, skip)
    }

    /// The centre below which the cosine scan skips a doc at cutoff `cut` when no error bound
    /// exceeds `e_max` (`--mode cosine-skip`, Lean `lazyVThresh`, `Guard/Streaming.lean`).
    #[must_use]
    pub fn cosine_v_thresh(cut: i64, e_max: u128) -> i64 {
        let mut acc = StreamingTopK::new(1, 2);
        acc.sync_cutoff(&AtomicI64::new(cut));
        acc.cosine_lazy_v_thresh(e_max)
    }

    /// The ranking key of a search, with what its map reads besides the vectors.
    #[derive(Debug, Clone, Copy)]
    pub enum SearchKey<'a> {
        Cosine,
        /// The Q20.20 norms `N_d`.
        Dot(&'a [u64]),
        /// The Q20.20 norms `N_d`, and `N_q`.
        L2(&'a [u64], u64),
        /// The sparse scores `S_d`, `w_dense` and `w_sparse`.
        Hybrid(&'a [u64], u32, u32),
    }

    /// One doc as the passes of a search see it.
    #[derive(Debug, Clone, Copy)]
    pub struct SearchRow {
        pub key: i128,
        /// Key interval `(centre, radius)` of the scan.
        pub first: (i64, u64),
        /// Key interval of the refinement pass.
        pub second: (i64, u64),
    }

    /// `--mode search` (Lean `searchRun`, `Guard/SearchCheck.lean`): the shift of the search for
    /// `q_i16` over all docs of `index`, the boundary size above which it refines, and its rows.
    ///
    /// # Errors
    /// `InvalidParameter` when the query has another dimension.
    pub fn search_rows(
        index: &VerifiedIndex,
        q_i16: &[i16],
        key: SearchKey<'_>,
    ) -> Result<(u32, usize, Vec<SearchRow>)> {
        let recs = |norms: &[u64]| -> Vec<DocRec> {
            let rec = |(d, &norm_q20)| DocRec {
                norm_q20,
                u_sq: u32::try_from(index.u_sq(d)).expect("U_d < 2^32"),
            };
            norms.iter().enumerate().map(rec).collect()
        };
        let (shift, rows) = match key {
            SearchKey::Cosine => rows_of(index, q_i16, &Identity, 0, |_| 0)?,
            SearchKey::Dot(norms) => {
                let spec = IntMapSpec::<false> {
                    recs: &recs(norms),
                    bounds: &[],
                    all: BlockBound::over(&[]),
                    max_norm_q20: norms.iter().copied().max().unwrap_or(0),
                };
                rows_of(index, q_i16, &spec, 0, |m| m.shift)?
            }
            SearchKey::L2(norms, n_q) => {
                let spec = IntMapSpec::<true> {
                    recs: &recs(norms),
                    bounds: &[],
                    all: BlockBound::over(&[]),
                    max_norm_q20: norms.iter().copied().max().unwrap_or(0),
                };
                rows_of(index, q_i16, &spec, n_q, |m| m.shift)?
            }
            SearchKey::Hybrid(sparse, w_dense, w_sparse) => {
                let spec = HybridMapSpec {
                    sparse,
                    sparse_max: sparse.iter().copied().max().unwrap_or(0),
                    w_dense,
                    w_sparse,
                };
                rows_of(index, q_i16, &spec, 0, |m| m.shift)?
            }
        };
        Ok((shift, STAGE15_REFINE_THRESHOLD, rows))
    }

    fn rows_of<S: MapSpec>(
        index: &VerifiedIndex,
        q_i16: &[i16],
        spec: &S,
        n_q: u64,
        shift_of: impl Fn(&S::Map) -> u32,
    ) -> Result<(u32, Vec<SearchRow>)> {
        let stage1 = index.tracked_scores_i16(q_i16)?;
        let q_padded = index.pad_i16_query(q_i16)?;
        let prepared = index.prepare_query(&q_padded);
        let map = spec.build(index.map_bounds(), &prepared, n_q);
        let row = |(d, (v, e)): (usize, (i64, u64))| {
            let (v2, e2) = index.score_doc_i16_tracked(d, &q_padded, &prepared);
            let dot = index.exact.dot_i16(d, index.padded_dim, &q_padded);
            SearchRow {
                key: map.exact(d, dot),
                first: map.stage(d, v, e),
                second: map.stage(d, v2, e2),
            }
        };
        let rows = stage1.into_iter().enumerate().map(row).collect();
        Ok((shift_of(&map), rows))
    }

    /// One doc's exact and quantized vectors, L2 norm bounds, and Stage-1 / Stage-1.5 intervals.
    #[derive(Debug, Clone)]
    pub struct DotL2Row {
        pub q_padded: Vec<i16>,
        pub q_hat: Vec<i32>,
        pub d_padded: Vec<i16>,
        pub d_hat: Vec<i32>,
        pub q_l2: u64,
        pub r_l2: u32,
        pub q_res_l2: u64,
        pub d_hat_l2: u32,
        pub stage1: (i64, u64),
        pub stage15: (i64, u64),
    }

    /// `--mode dot-l2`: per-doc exact and quantized vectors, L2 norm bounds, and Stage-1 /
    /// Stage-1.5 intervals for `q_i16` over every doc of `index`.
    ///
    /// # Errors
    /// `InvalidParameter` when the query has another dimension.
    pub fn dot_l2_rows(index: &VerifiedIndex, q_i16: &[i16]) -> Result<Vec<DotL2Row>> {
        let stage1 = index.tracked_scores_i16(q_i16)?;
        let q_padded = index.pad_i16_query(q_i16)?;
        let prepared = index.prepare_query(&q_padded);
        let q_hat = prepared.codes.unpack_hat(index.n_blocks);
        let view = index.rows.view();
        let mut scratch = vec![0i16; index.padded_dim];
        let mut out = Vec::with_capacity(index.n_docs);
        for (d, s1) in stage1.into_iter().enumerate() {
            let d_padded = index.exact_doc_slice(d, &mut scratch).to_vec();
            let d_hat = view.unpack_hat(d, index.n_blocks);
            let stage15 = index.score_doc_i16_tracked(d, &q_padded, &prepared);
            out.push(DotL2Row {
                q_padded: q_padded.clone(),
                q_hat: q_hat.clone(),
                d_padded,
                d_hat,
                q_l2: prepared.q_l2,
                r_l2: index.rows.r_l2[d],
                q_res_l2: prepared.q_res_l2,
                d_hat_l2: index.rows.d_hat_l2[d],
                stage1: s1,
                stage15,
            });
        }
        Ok(out)
    }

    /// Tiles that the unfiltered Dot (`l2 == false`) or L2 scan of docs `(N, U)` with Stage-1
    /// intervals `scores` drops at `k`: how tests show that their data reaches the tile reject.
    /// The scan's own `e_max` is at most twice the largest error bound, which is used here, so
    /// this does not count more tiles than the scan drops.
    #[must_use]
    pub fn dropped_tiles(
        l2: bool,
        a: i64,
        docs: &[(u64, u32)],
        scores: &[(i64, u64)],
        k: usize,
    ) -> usize {
        fn run<const L2: bool>(a: i64, recs: &[DocRec], scores: &[(i64, u64)], k: usize) -> usize {
            let mut bounds = Vec::new();
            BlockBound::refresh(&mut bounds, recs, 0);
            let e_max = 2 * scores.iter().map(|s| s.1).max().unwrap_or(0);
            let max = |f: &dyn Fn(usize) -> u64| (0..recs.len()).map(f).max().unwrap_or(0);
            let v = u128::from(max(&|i| scores[i].0.unsigned_abs()) + e_max);
            let n = u128::from(max(&|i| recs[i].norm_q20));
            let u = u128::from(max(&|i| u64::from(recs[i].u_sq)));
            let m = a as u128 * n * v + if L2 { n * n * u } else { 0 };
            let map = IntMap::<L2> {
                recs,
                bounds: &bounds,
                all: BlockBound::over(&bounds),
                a,
                shift: (128 - m.leading_zeros()).saturating_sub(61),
            };
            let vals: Vec<i64> = scores.iter().map(|s| s.0).collect();
            let mut acc = StreamingTopK::new(k.min(recs.len()), recs.len());
            // The scan reads the error bounds of the tiles that it does not drop.
            let kept = Cell::new(0);
            for (w, vals) in vals.chunks(super::BOUND_DOCS).enumerate() {
                let (at, tops) = (w * super::BOUND_DOCS, tops_of(vals));
                map.push_tiles(
                    &mut acc,
                    at,
                    at,
                    None,
                    vals,
                    |t| tops[t],
                    e_max as i64,
                    |d, out| {
                        kept.set(kept.get() + 1);
                        for (o, s) in out.iter_mut().zip(&scores[d..]) {
                            *o = s.1;
                        }
                    },
                );
            }
            recs.len().div_ceil(TILE_DOCS) - kept.get()
        }
        assert_eq!(docs.len(), scores.len());
        let recs = recs_of(docs);
        if l2 {
            run::<true>(a, &recs, scores, k)
        } else {
            run::<false>(1, &recs, scores, k)
        }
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

#[cfg(test)]
mod tests {
    use super::super::certify::{StreamingPartition, certify_topk_scores};
    use super::*;
    use crate::simd::rows::tops_of;
    use proptest::prelude::*;

    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    /// Push `scores` through the scan loop's `push_range` in the piece order and with the shared
    /// cutoff of a parallel scan, and compare the partition with certifying every mapped interval.
    fn assert_partition_is_certify<M: ScoreMap>(
        map: &M,
        scores: &[(i64, u64)],
        k: usize,
        rng: &mut Lcg,
        what: &str,
    ) {
        let n = scores.len();
        let staged: Vec<(i64, u64)> = (0..n)
            .map(|d| map.stage(d, scores[d].0, scores[d].1))
            .collect();
        let want = certify_topk_scores(k, &staged);

        let n_pieces = 1 + rng.below(8) as usize;
        let piece = n.div_ceil(n_pieces);
        let mut order: Vec<usize> = (0..n.div_ceil(piece)).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let shared = std::sync::atomic::AtomicI64::new(i64::MIN);
        let masked = rng.below(2) == 0;
        let mut pieces: Vec<Option<StreamingTopK>> = order.iter().map(|_| None).collect();
        for &p in &order {
            let mut acc = StreamingTopK::new(k, n);
            let end = ((p + 1) * piece).min(n);
            let mut at = p * piece;
            while at < end {
                let step = [
                    1 + rng.below(40) as usize,
                    TILE_DOCS * (1 + rng.below(3) as usize),
                ];
                let to = (at + step[rng.below(2) as usize]).min(end);
                acc.sync_cutoff(&shared);
                if M::TILE_REJECT && at.is_multiple_of(TILE_DOCS) && rng.below(4) != 0 {
                    let vals: Vec<i64> = scores[at..to].iter().map(|s| s.0).collect();
                    let dead = vec![0u16; (to - at).div_ceil(TILE_DOCS)];
                    let e_max = scores.iter().map(|s| s.1).max().unwrap() as i64;
                    let dead = masked.then_some(&dead[..]);
                    let tops = tops_of(&vals);
                    map.push_tiles(
                        &mut acc,
                        at,
                        at,
                        dead,
                        &vals,
                        |t| tops[t],
                        e_max,
                        |d, out| {
                            for (o, s) in out.iter_mut().zip(&scores[d..]) {
                                *o = s.1;
                            }
                        },
                    );
                } else if masked {
                    let dead = vec![0u16; (to - at).div_ceil(TILE_DOCS)];
                    map.push_range_masked(&mut acc, at, at, &dead, &scores[at..to]);
                } else {
                    map.push_range(&mut acc, |j| at + j, |j| at + j, &scores[at..to]);
                }
                acc.sync_cutoff(&shared);
                at = to;
            }
            pieces[p] = Some(acc);
        }
        let mut all = pieces.into_iter().flatten();
        let mut acc = all.next().unwrap();
        all.for_each(|p| acc.merge(p));
        let StreamingPartition {
            sure_winners,
            boundary,
            tau,
            sigma,
            pruned_count,
        } = acc.finalize(n);
        let winners: Vec<usize> = sure_winners.iter().map(|w| w.0).collect();
        assert_eq!(
            (winners, boundary, tau, sigma, pruned_count),
            (
                want.sure_winners,
                want.boundary,
                want.tau,
                want.sigma,
                want.pruned_count
            ),
            "{what} k={k} n={n}"
        );
    }

    /// The lazy skip never changes the certificate, for any split of the docs into pieces and any
    /// shared cutoff. Keys lie a few units apart, where the exact upper key and the shifted upper
    /// end straddle a cutoff, at shift 0 and above.
    #[test]
    fn lazy_skip_leaves_the_certificate_unchanged() {
        let mut rng = Lcg(17);
        for round in 0..600 {
            let n = 2 + rng.below(200) as usize;
            let k = 1 + rng.below(12.min(n as u64)) as usize;
            let shift = [0, 0, 1, 5][round % 4];
            let scores: Vec<(i64, u64)> = (0..n)
                .map(|_| (rng.below(12) as i64 - 6, rng.below(3)))
                .collect();
            let recs: Vec<DocRec> = (0..n)
                .map(|_| DocRec {
                    norm_q20: 1 + rng.below(3),
                    u_sq: rng.below(9) as u32,
                })
                .collect();
            let mut bounds = Vec::new();
            BlockBound::refresh(&mut bounds, &recs, 0);
            let sparse: Vec<u32> = (0..n).map(|_| rng.below(3) as u32).collect();
            let dot = IntMap::<false> {
                recs: &recs,
                bounds: &bounds,
                all: BlockBound::over(&bounds),
                a: 1,
                shift,
            };
            let l2 = IntMap::<true> {
                recs: &recs,
                bounds: &bounds,
                all: BlockBound::over(&bounds),
                a: 2,
                shift,
            };
            let hybrid = HybridMap {
                sparse: sparse.as_slice(),
                w_d: 3,
                c: 2,
                shift,
            };
            assert_partition_is_certify(&dot, &scores, k, &mut rng, "dot");
            assert_partition_is_certify(&l2, &scores, k, &mut rng, "l2");
            assert_partition_is_certify(&hybrid, &scores, k, &mut rng, "hybrid");
            assert_partition_is_certify(&Identity, &scores, k, &mut rng, "cosine");
        }
    }

    #[test]
    fn skip_threshold_does_not_underflow() {
        assert_eq!(skip_threshold(i64::MIN, 7), i128::MIN);
        assert_eq!(skip_threshold(i64::MIN + 1, 7), i128::from(i64::MIN) << 7);
        assert_eq!(skip_threshold(5, 3), 24);
        assert_eq!(skip_threshold(1, 3), -8);
    }

    #[test]
    fn maps_fit_accepts_unit_rows_and_refuses_forged_bounds() {
        for dim in [1usize, 384, 4096, 1 << 20, 1 << 30] {
            let r = ceilsqrt_u64(dim as u64 * 128 * 128) as u32;
            let max_rd = (r, ceilsqrt_u64(u_sq_bound(dim)) as u32 + r);
            let b = MapBounds {
                max_rd,
                logical_dim: dim,
            };
            assert!(b.maps_fit(), "dim {dim}");
        }
        let forged = MapBounds {
            max_rd: (u32::MAX, u32::MAX),
            logical_dim: 384,
        };
        assert!(!forged.maps_fit());
    }

    /// Docs of one scan and the map that ranks them. `big` cases use the largest norms, dots and
    /// query norms the engine admits; the others lie a few units apart, so that keys tie.
    #[derive(Clone, Debug)]
    struct TileCase {
        recs: Vec<DocRec>,
        scores: Vec<(i64, u64)>,
        dead: Vec<bool>,
        a: i64,
        k: usize,
        big: bool,
    }

    fn tile_case() -> impl Strategy<Value = TileCase> {
        let doc = |big: bool| {
            let (n, u, v, e) = if big {
                (
                    NORM_Q20_LIMIT - 1,
                    (1u32 << 30) + (1 << 20),
                    1i64 << 31,
                    1u64 << 28,
                )
            } else {
                (4, 9, 7, 2)
            };
            let norm = prop_oneof![1 => Just(0), 6 => 0..=n, 1 => Just(n)];
            (norm, 0..=u, -v..=v, 0..=e, prop::bool::weighted(0.2))
        };
        (any::<bool>(), 1usize..=420, 1usize..=12, -2i64..=2).prop_flat_map(
            move |(big, n, k, drift)| {
                let a = if big { 1..=(1i64 << 41) } else { 1..=4 };
                (prop::collection::vec(doc(big), n), a).prop_map(move |(docs, a)| {
                    // `drift` makes early or late docs better, so that later tiles are dropped or
                    // each tile raises the cutoff.
                    let unit = if big { 1i64 << 31 } else { 8 };
                    TileCase {
                        recs: docs
                            .iter()
                            .map(|d| DocRec {
                                norm_q20: d.0,
                                u_sq: d.1,
                            })
                            .collect(),
                        scores: docs
                            .iter()
                            .enumerate()
                            .map(|(i, d)| (d.2 + drift * unit * (i as i64 / 64), d.3))
                            .collect(),
                        dead: docs.iter().map(|d| d.4).collect(),
                        a,
                        k,
                        big,
                    }
                })
            },
        )
    }

    /// The partition after scanning `c` tile by tile, the one after pushing its live docs as an id
    /// list that descends, the partition of pushing every live doc, and the tiles dropped. `window`
    /// is the docs of one `push_tiles` call.
    fn int_both_ways<const L2: bool>(c: &TileCase, window: usize) -> BothWays {
        let n = c.recs.len();
        let mut bounds = Vec::new();
        BlockBound::refresh(&mut bounds, &c.recs, 0);
        // `M >= |centre| + radius` as in `IntMapSpec::build`.
        let max = |f: &dyn Fn(usize) -> u128| (0..n).map(f).max().unwrap();
        let v = max(&|i| u128::from(c.scores[i].0.unsigned_abs() + c.scores[i].1));
        let (nn, u) = (
            max(&|i| u128::from(c.recs[i].norm_q20)),
            max(&|i| u128::from(c.recs[i].u_sq)),
        );
        let a = if L2 { c.a } else { 1 };
        let m = a as u128 * nn * v + if L2 { nn * nn * u } else { 0 };
        let map = IntMap::<L2> {
            recs: &c.recs,
            bounds: &bounds,
            all: BlockBound::over(&bounds),
            a,
            shift: (128 - m.leading_zeros()).saturating_sub(61),
        };
        scan_both_ways(&map, c, window)
    }

    type BothWays = ([(Vec<(usize, i64)>, Vec<usize>, i64, i64, usize); 3], usize);

    fn pack_dead(dead: &[bool]) -> Vec<u16> {
        dead.chunks(TILE_DOCS)
            .map(|chunk| {
                let mut m = if chunk.len() < TILE_DOCS {
                    u16::MAX << chunk.len()
                } else {
                    0u16
                };
                for (i, &d) in chunk.iter().enumerate() {
                    if d {
                        m |= 1u16 << i;
                    }
                }
                m
            })
            .collect()
    }

    fn scan_both_ways<M: ScoreMap>(map: &M, c: &TileCase, window: usize) -> BothWays {
        let n = c.recs.len();
        let live = c.dead.iter().filter(|d| !**d).count();
        let k = c.k.min(live.max(1));
        let e_max = c.scores.iter().map(|s| s.1).max().unwrap() as i64;
        let vals: Vec<i64> = c.scores.iter().map(|s| s.0).collect();
        let scored = std::cell::Cell::new(0usize);
        let (mut tiles, mut every) = (StreamingTopK::new(k, live), StreamingTopK::new(k, live));
        for at in (0..n).step_by(window) {
            let to = (at + window).min(n);
            let (dead, vals) = (pack_dead(&c.dead[at..to]), &vals[at..to]);
            let tops = tops_of(vals);
            map.push_tiles(
                &mut tiles,
                at,
                at,
                Some(&dead),
                vals,
                |t| tops[t],
                e_max,
                |d, out| {
                    scored.set(scored.get() + 1);
                    for (o, s) in out.iter_mut().zip(&c.scores[d..]) {
                        *o = s.1;
                    }
                },
            );
        }
        let mut by_id = StreamingTopK::new(k, live);
        let ids: Vec<usize> = (0..n).rev().filter(|&d| !c.dead[d]).collect();
        for (w, part) in ids.chunks(window).enumerate() {
            let vals: Vec<i64> = part.iter().map(|&d| c.scores[d].0).collect();
            let (tops, pos_of) = (tops_of(&vals), |j| w * window + j);
            let err = |d: usize| c.scores[d].1;
            map.push_ids(&mut by_id, pos_of, part, &vals, |t| tops[t], e_max, err);
        }
        for (d, &(v, e)) in c.scores.iter().enumerate().filter(|(d, _)| !c.dead[*d]) {
            let (v, e) = map.stage(d, v, e);
            every.push(d, v, e);
        }
        let mut parts = [tiles, by_id, every].map(|acc| {
            let p = acc.finalize(live);
            (p.sure_winners, p.boundary, p.tau, p.sigma, p.pruned_count)
        });
        // From positions in the id list to docs, in the order of the docs.
        let (winners, boundary) = (&mut parts[1].0, &mut parts[1].1);
        winners.iter_mut().for_each(|w| w.0 = ids[w.0]);
        boundary.iter_mut().for_each(|b| *b = ids[*b]);
        winners.sort_unstable();
        boundary.sort_unstable();
        (parts, n.div_ceil(TILE_DOCS) - scored.get())
    }

    /// Scanning by tiles gives the certificate of pushing every live doc, whatever the norms
    /// (zero included), the signs of the dots, the dead docs and the window, and it drops tiles.
    #[test]
    fn dropped_tiles_leave_the_certificate_unchanged() {
        let mut dropped = [[0usize; 2]; 3];
        let config = crate::util::proptest_cases(400);
        let mut runner = proptest::test_runner::TestRunner::new(config);
        let window = (1usize..=8).prop_map(|t| t * TILE_DOCS);
        let counts = std::cell::RefCell::new(&mut dropped);
        runner
            .run(&(tile_case(), window), |(c, window)| {
                let ([tiles, by_id, every], d) = int_both_ways::<false>(&c, window);
                prop_assert_eq!(&tiles, &every, "dot");
                prop_assert_eq!(by_id, every, "dot ids");
                counts.borrow_mut()[0][usize::from(c.big)] += d;
                let ([tiles, by_id, every], d) = int_both_ways::<true>(&c, window);
                prop_assert_eq!(&tiles, &every, "l2");
                prop_assert_eq!(by_id, every, "l2 ids");
                counts.borrow_mut()[1][usize::from(c.big)] += d;
                let ([tiles, by_id, every], d) = scan_both_ways(&Identity, &c, window);
                prop_assert_eq!(&tiles, &every, "cosine");
                prop_assert_eq!(by_id, every, "cosine ids");
                counts.borrow_mut()[2][usize::from(c.big)] += d;
                Ok(())
            })
            .unwrap();
        assert!(dropped.iter().flatten().all(|&d| d > 50), "{dropped:?}");
    }

    proptest! {
        #![proptest_config(crate::util::proptest_cases(400))]

        /// `block_key` at `d` is at least the key of every doc of the block at every dot `<= d`.
        #[test]
        fn a_block_key_bounds_every_key_of_its_block(c in tile_case(), below in 0i64..=3) {
            let mut bounds = Vec::new();
            BlockBound::refresh(&mut bounds, &c.recs, 0);
            let dot = IntMap::<false> { recs: &c.recs, bounds: &bounds, all: BlockBound::over(&bounds), a: 1, shift: 0 };
            let l2 = IntMap::<true> { recs: &c.recs, bounds: &bounds, all: BlockBound::over(&bounds), a: c.a, shift: 0 };
            for (i, (&rec, &(v, e))) in c.recs.iter().zip(&c.scores).enumerate() {
                let (b, d) = (bounds[i / BOUND_DOCS], v + e as i64);
                prop_assert!(dot.block_key(b, d) >= dot.key(rec, d - below));
                prop_assert!(l2.block_key(b, d) >= l2.key(rec, d - below));
            }
        }
    }

    /// `SparsePairsCursor` and `OffsetScores` cursors match exact lookups across empty, aligned,
    /// unaligned multi-segment, and out-of-order accesses; `HybridMap::push_tiles` preserves the
    /// exact certificate and drops tiles across both score representations.
    #[test]
    fn hybrid_tile_reject_and_sparse_cursors_match_exact() {
        // 1. SparsePairsCursor: empty, ascending, duplicates, backward jump, tile_max.
        let empty = SparsePairs::for_segment(&[], 10, 32);
        let mut ec = empty.cursor(0);
        assert_eq!(ec.tile_max(0, TILE_DOCS), 0);
        assert_eq!(ec.score(0), 0);
        assert_eq!(empty.score(0), 0);

        let raw_pairs = vec![(10u32, 5u64), (15, 9), (20, 4), (42, 11), (60, 3)];
        let sp = SparsePairs::for_segment(&raw_pairs, 10, 64);
        let mut c = sp.cursor(0);
        assert_eq!(c.tile_max(0, TILE_DOCS), 9); // global 10..26 -> scores 5, 9, 4
        assert_eq!(c.tile_max(TILE_DOCS, TILE_DOCS), 0); // global 26..42 -> empty
        assert_eq!(c.tile_max(2 * TILE_DOCS, TILE_DOCS), 11); // global 42..58 -> score 11
        for doc in [0, 5, 10, 11, 32, 50, 5, 0, 32, 63] {
            assert_eq!(c.score(doc), sp.score(doc), "doc {doc}");
        }

        // 2. OffsetScores: disjoint segment, aligned single-tile, unaligned 2-tile span.
        let dense: Vec<u32> = (0..40u32)
            .map(|i| if i % 7 == 0 { i * 10 + 1 } else { 0 })
            .collect();
        let dense_base = 10usize;
        let tile0 = dense_base / TILE_DOCS;
        let n_tiles = (dense_base + dense.len() - 1) / TILE_DOCS - tile0 + 1;
        let mut tile_max = vec![0u32; n_tiles];
        for (i, &s) in dense.iter().enumerate() {
            let t = (dense_base + i) / TILE_DOCS - tile0;
            tile_max[t] = tile_max[t].max(s);
        }
        let disjoint = OffsetScores::for_segment(&dense, &tile_max, dense_base, 100, 32);
        assert_eq!(disjoint.cursor(0).tile_max(0, TILE_DOCS), 0);
        assert_eq!(disjoint.score(0), 0);
        // Segment starting at global slot 5 (not TILE_DOCS-aligned): local 0..16 spans global 5..21
        // (global tiles 0 and 1, exercising `t_hi != t_lo`).
        let unaligned = OffsetScores::for_segment(&dense, &tile_max, dense_base, 5, 64);
        let mut uc = unaligned.cursor(0);
        for d0 in [0, 16, 32] {
            let tm = uc.tile_max(d0, TILE_DOCS);
            let exact_max = (d0..d0 + TILE_DOCS)
                .map(|d| unaligned.score(d))
                .max()
                .unwrap();
            assert!(tm >= exact_max, "d0={d0}: {tm} < {exact_max}");
            for d in d0..d0 + TILE_DOCS {
                assert_eq!(uc.score(d), unaligned.score(d));
            }
        }

        // 3. HybridMap::push_tiles certificate equivalence + tile dropping (OffsetScores & SparsePairs).
        let n = 512usize;
        let mut rng = Lcg(99);
        let mut sparse_u64 = vec![0u64; n];
        // Put high sparse scores early and zero on most later tiles so tiles reject cleanly.
        for s in sparse_u64.iter_mut().take(32) {
            *s = 50 + rng.below(50);
        }
        for i in (64..n).step_by(37) {
            sparse_u64[i] = 1 + rng.below(5);
        }
        let scores: Vec<(i64, u64)> = (0..n)
            .map(|i| {
                let v = if i < 32 { 500 } else { -100 } + rng.below(40) as i64;
                (v, 1 + rng.below(10))
            })
            .collect();
        let dead: Vec<bool> = (0..n).map(|i| i % 9 == 4).collect();
        let live = dead.iter().filter(|d| !**d).count();
        let vals: Vec<i64> = scores.iter().map(|s| s.0).collect();
        let e_max = scores.iter().map(|s| s.1).max().unwrap() as i64;
        let k = 6usize;

        let mut tm = vec![0u64; n.div_ceil(TILE_DOCS)];
        for (i, &s) in sparse_u64.iter().enumerate() {
            tm[i / TILE_DOCS] = tm[i / TILE_DOCS].max(s);
        }
        let pairs_vec: Vec<(u32, u64)> = sparse_u64
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0)
            .map(|(i, &s)| (i as u32, s))
            .collect();

        let check_map = |map: &dyn Fn(&mut StreamingTopK, usize, usize) -> usize,
                         stage_fn: &dyn Fn(usize, i64, u64) -> (i64, u64),
                         name: &str| {
            let mut tiled = StreamingTopK::new(k, live);
            let kept = map(&mut tiled, k, live);
            assert!(kept < n.div_ceil(TILE_DOCS) / 2, "{name}: kept {kept}");
            let mut every = StreamingTopK::new(k, live);
            for (d, &(v, e)) in scores.iter().enumerate().filter(|(d, _)| !dead[*d]) {
                let (sv, se) = stage_fn(d, v, e);
                every.push(d, sv, se);
            }
            let p1 = tiled.finalize(live);
            let p2 = every.finalize(live);
            assert_eq!(
                (
                    p1.sure_winners,
                    p1.boundary,
                    p1.tau,
                    p1.sigma,
                    p1.pruned_count
                ),
                (
                    p2.sure_winners,
                    p2.boundary,
                    p2.tau,
                    p2.sigma,
                    p2.pruned_count
                ),
                "{name}"
            );
        };

        fn run_tiles<S: SparseScores>(
            m: &HybridMap<S>,
            acc: &mut StreamingTopK,
            dead: &[bool],
            vals: &[i64],
            scores: &[(i64, u64)],
            e_max: i64,
        ) -> usize {
            let n = vals.len();
            let kept = std::cell::Cell::new(0usize);
            for at in (0..n).step_by(BOUND_DOCS) {
                let to = (at + BOUND_DOCS).min(n);
                let tops = tops_of(&vals[at..to]);
                let dead = pack_dead(&dead[at..to]);
                m.push_tiles(
                    acc,
                    at,
                    at,
                    Some(&dead),
                    &vals[at..to],
                    |t| tops[t],
                    e_max,
                    |d, out| {
                        kept.set(kept.get() + 1);
                        for (o, s) in out.iter_mut().zip(&scores[d..]) {
                            *o = s.1;
                        }
                    },
                );
            }
            kept.get()
        }

        for shift in [0u32, 3] {
            let m_dense = HybridMap {
                sparse: OffsetScores::for_segment(&sparse_u64, &tm, 0, 0, n),
                w_d: 3,
                c: 5,
                shift,
            };
            check_map(
                &|acc, _, _| run_tiles(&m_dense, acc, &dead, &vals, &scores, e_max),
                &|d, v, e| m_dense.stage(d, v, e),
                "OffsetScores",
            );
            let m_pairs = HybridMap {
                sparse: SparsePairs::for_segment(&pairs_vec, 0, n),
                w_d: 3,
                c: 5,
                shift,
            };
            check_map(
                &|acc, _, _| run_tiles(&m_pairs, acc, &dead, &vals, &scores, e_max),
                &|d, v, e| m_pairs.stage(d, v, e),
                "SparsePairs",
            );
            // Empty push_range is a no-op.
            let mut acc = StreamingTopK::new(k, live);
            m_pairs.push_range(&mut acc, |j| j, |j| j, &[]);
        }
    }
}
