//! The row layout of the INT8 codes and its Stage-1 and Stage-1.5 kernels.
//!
//! Each doc is contiguous. Its 32-dim blocks are stored in groups of [`GROUP_BLOCKS`]. A group has
//! [`GROUP_CODES`] code bytes (`u8`): codes `0..16` of each of its 4 blocks, then codes `16..32` of
//! each, so a 128-bit lane holds codes of one block. Its [`GROUP_METAS`] metadata values (`i16`)
//! are the 4 zero points, then the 4 steps. Where the block count is not a multiple of 4, the last
//! group ends in blocks whose codes and metadata are 0, as are the query's.

mod scalar;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;

use super::{SimdTier, TILE_DOCS, TierKind};
use crate::types::BLOCK_SIZE;

/// Blocks per group.
pub const GROUP_BLOCKS: usize = 4;

/// Code bytes per doc and group.
pub const GROUP_CODES: usize = GROUP_BLOCKS * BLOCK_SIZE;

/// Metadata values per doc and group.
pub const GROUP_METAS: usize = 2 * GROUP_BLOCKS;

/// Most queries a [`RowBatch`] scores together.
pub const MAX_BATCH_Q: usize = 8;

/// Most docs one kernel call scores.
pub const MAX_DOCS: usize = 128;

/// The largest centre of each [`TILE_DOCS`] docs of a kernel call.
pub type Tops = [i64; MAX_DOCS / TILE_DOCS];

/// Codes of one block that lie together.
const HALF: usize = BLOCK_SIZE / 2;

/// Offset in a doc's codes of code `i` of block `b`.
#[inline(always)]
#[must_use]
pub const fn code_offset(b: usize, i: usize) -> usize {
    b / GROUP_BLOCKS * GROUP_CODES
        + i / HALF * (GROUP_CODES / 2)
        + b % GROUP_BLOCKS * HALF
        + i % HALF
}

/// Offset in a doc's metadata of block `b`'s zero point; its step is [`GROUP_BLOCKS`] behind.
#[inline(always)]
#[must_use]
pub const fn zp_offset(b: usize) -> usize {
    b / GROUP_BLOCKS * GROUP_METAS + b % GROUP_BLOCKS
}

/// Integer width in which a kernel may accumulate `v = <q_hat, d_hat>` over the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpilogueWidth {
    /// Modulo `2^32`, sign-extended at the end. Partial sums may wrap; the score is exact iff
    /// `-2^31 <= v < 2^31` (Lean `wrap32_exact`, `Spec/Dot.lean`).
    I32,
    /// Exact for every input. Kernels without an `i32` form use it at either width.
    I64,
}

impl EpilogueWidth {
    /// The narrowest width that is exact for one query against docs with `||d_hat|| <=
    /// max_d_hat_l2`. By Cauchy-Schwarz and `||q_hat|| <= ||q|| + ||q - q_hat||`,
    /// `|v| <= (q_l2 + q_res_l2) * max_d_hat_l2` (Lean `score_natAbs_le`); no row or query has
    /// to be a unit vector.
    #[inline]
    #[must_use]
    pub const fn for_query(q_l2: u64, q_res_l2: u64, max_d_hat_l2: u32) -> Self {
        if (q_l2 as u128 + q_res_l2 as u128) * (max_d_hat_l2 as u128) < 1 << 31 {
            Self::I32
        } else {
            Self::I64
        }
    }
}

/// Where block `k` of a group has its query scale in [`QueryGroup::scales`]. The x86 kernels
/// multiply the low halves of 64-bit elements, whose blocks are in the order 0, 2, 1, 3.
const SCALE_AT: [usize; GROUP_BLOCKS] = if cfg!(target_arch = "x86_64") {
    [0, 4, 2, 6]
} else {
    [0, 1, 2, 3]
};

/// As [`SCALE_AT`] for [`QueryGroup::scaled_sums`], in block order.
const SUM_AT: [usize; GROUP_BLOCKS] = if cfg!(target_arch = "x86_64") {
    [0, 2, 4, 6]
} else {
    [0, 1, 2, 3]
};

/// One query's part of a block group.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct QueryGroup {
    /// In the order of the docs' codes.
    codes: [i8; GROUP_CODES],
    /// Query scale per block, at [`SCALE_AT`].
    scales: [i32; 8],
    /// Query scale times code sum per block, at [`SUM_AT`].
    scaled_sums: [i32; 8],
}

impl QueryGroup {
    const ZERO: Self = Self {
        codes: [0; GROUP_CODES],
        scales: [0; 8],
        scaled_sums: [0; 8],
    };
}

/// Groups held inline: 2048 dims.
const INLINE_GROUPS: usize = 16;

#[allow(clippy::large_enum_variant)]
enum Groups {
    Inline([QueryGroup; INLINE_GROUPS], usize),
    Heap(Vec<QueryGroup>),
}

/// A quantized query in row order. Up to 2048 dims it holds no heap memory.
// Aligning to 1024 B on aarch64 avoids a 1024-byte stack-offset conflict with 2 MiB-aligned
// `codes`/`metas` buffers on Neoverse V2 (`values_i8mm` L2 demand refills and backend memory stalls).
#[cfg_attr(target_arch = "aarch64", repr(align(1024)))]
pub struct RowQuery {
    groups: Groups,
    /// `ceil(||q||)`
    pub q_l2: u64,
    /// `ceil(||q - q_hat||)`
    pub q_res_l2: u64,
}

impl RowQuery {
    /// A query of `n_blocks` blocks with zero codes; [`Self::set_block`] fills them.
    #[must_use]
    pub fn zeroed(n_blocks: usize) -> Self {
        let n = n_blocks.div_ceil(GROUP_BLOCKS);
        let groups = if n <= INLINE_GROUPS {
            Groups::Inline([QueryGroup::ZERO; INLINE_GROUPS], n)
        } else {
            Groups::Heap(vec![QueryGroup::ZERO; n])
        };
        Self {
            groups,
            q_l2: 0,
            q_res_l2: 0,
        }
    }

    /// [`EpilogueWidth::for_query`] of this query.
    #[inline]
    fn width(&self, max_d_hat_l2: u32) -> EpilogueWidth {
        EpilogueWidth::for_query(self.q_l2, self.q_res_l2, max_d_hat_l2)
    }

    /// Codes and scale of block `b`. `|scale * sum(codes)|` and `scale * |dot|` of the block with
    /// any `u8` codes must fit `i32`, which holds for scales up to 259.
    #[inline(always)]
    pub fn set_block(&mut self, b: usize, codes: &[i8; BLOCK_SIZE], scale: i32) {
        let k = b % GROUP_BLOCKS;
        let g = match &mut self.groups {
            Groups::Inline(g, n) => &mut g[..*n][b / GROUP_BLOCKS],
            Groups::Heap(g) => &mut g[b / GROUP_BLOCKS],
        };
        let mut sum = 0;
        for h in 0..2 {
            let half = &codes[h * HALF..(h + 1) * HALF];
            let at = h * (GROUP_CODES / 2) + k * HALF;
            g.codes[at..at + HALF].copy_from_slice(half);
            sum += half.iter().map(|&c| i32::from(c)).sum::<i32>();
        }
        g.scales[SCALE_AT[k]] = scale;
        g.scaled_sums[SUM_AT[k]] = scale * sum;
        // On x86_64, `vpmuldq` and `sum_order` only read even lanes (`SUM_AT`); the odd lanes
        // carry the unscaled code sum so `avx512::pack` avoids dividing back by `scale`.
        #[cfg(target_arch = "x86_64")]
        {
            g.scaled_sums[SUM_AT[k] + 1] = sum;
        }
    }

    /// Codes, scales and scaled sums of every group.
    #[cfg(test)]
    pub(crate) fn contents(&self) -> Vec<i32> {
        let mut all = Vec::new();
        for g in self.groups() {
            all.extend(g.codes.map(i32::from));
            all.extend(g.scales);
            all.extend(g.scaled_sums);
        }
        all
    }

    #[inline(always)]
    fn groups(&self) -> &[QueryGroup] {
        match &self.groups {
            Groups::Inline(g, n) => &g[..*n],
            Groups::Heap(g) => g,
        }
    }

    /// Reconstruct the quantized query vector `q_hat` (`n_blocks * BLOCK_SIZE` `i32`s).
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn unpack_hat(&self, n_blocks: usize) -> Vec<i32> {
        let gs = self.groups();
        let mut out = Vec::with_capacity(n_blocks * BLOCK_SIZE);
        for b in 0..n_blocks {
            let k = b % GROUP_BLOCKS;
            let g = &gs[b / GROUP_BLOCKS];
            let scale = g.scales[SCALE_AT[k]];
            for h in 0..2 {
                let at = h * (GROUP_CODES / 2) + k * HALF;
                for &c in &g.codes[at..at + HALF] {
                    out.push(scale * i32::from(c));
                }
            }
        }
        out
    }
}

/// The quantized rows of an index.
#[derive(Clone, Copy)]
pub struct RowCodes<'a> {
    n_groups: usize,
    codes: &'a [u8],
    metas: &'a [i16],
    r_l2: &'a [u32],
    d_hat_l2: &'a [u32],
}

impl<'a> RowCodes<'a> {
    /// `r_l2.len()` docs of `n_blocks` blocks. Steps are read as `u16`.
    ///
    /// # Panics
    /// When a slice has the wrong length.
    #[inline]
    #[must_use]
    pub fn new(
        n_blocks: usize,
        codes: &'a [u8],
        metas: &'a [i16],
        r_l2: &'a [u32],
        d_hat_l2: &'a [u32],
    ) -> Self {
        let (n_groups, n) = (n_blocks.div_ceil(GROUP_BLOCKS), r_l2.len());
        assert!(n_groups > 0 && d_hat_l2.len() == n);
        assert!(Some(codes.len()) == n.checked_mul(n_groups * GROUP_CODES));
        assert!(metas.len() == n * n_groups * GROUP_METAS);
        Self {
            n_groups,
            codes,
            metas,
            r_l2,
            d_hat_l2,
        }
    }

    /// Number of docs.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.r_l2.len()
    }

    /// `len() == 0`.
    #[inline]
    #[must_use]
    #[cfg(feature = "__internals")]
    pub const fn is_empty(&self) -> bool {
        self.r_l2.is_empty()
    }

    /// Reconstruct the quantized document vector `d_hat` of `doc` (`n_blocks * BLOCK_SIZE` `i32`s).
    #[cfg(feature = "__internals")]
    #[must_use]
    pub fn unpack_hat(&self, doc: usize, n_blocks: usize) -> Vec<i32> {
        let c_base = doc * self.n_groups * GROUP_CODES;
        let m_base = doc * self.n_groups * GROUP_METAS;
        let mut out = Vec::with_capacity(n_blocks * BLOCK_SIZE);
        for b in 0..n_blocks {
            let zp = i32::from(self.metas[m_base + zp_offset(b)]);
            let step = i32::from(self.metas[m_base + zp_offset(b) + GROUP_BLOCKS] as u16);
            for i in 0..BLOCK_SIZE {
                let c = i32::from(self.codes[c_base + code_offset(b, i)]);
                out.push(zp + step * c);
            }
        }
        out
    }

    /// Codes and metadata of doc `id`. For an id that is not a doc, addresses that may be hinted
    /// and not read.
    #[inline(always)]
    fn at(&self, id: usize) -> (*const u8, *const i16) {
        let g = id.wrapping_mul(self.n_groups);
        (
            self.codes
                .as_ptr()
                .wrapping_add(g.wrapping_mul(GROUP_CODES)),
            self.metas
                .as_ptr()
                .wrapping_add(g.wrapping_mul(GROUP_METAS)),
        )
    }

    /// Stage-1 centres `<q_hat, d_hat>` of docs `start..start + out.len()`, whose `||d_hat||` are at
    /// most `max_d_hat_l2`.
    ///
    /// # Panics
    /// When the range exceeds the docs or `q` has another block count.
    #[inline]
    pub fn values(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        max_d_hat_l2: u32,
        start: usize,
        out: &mut [i64],
    ) {
        self.values_in(tier, q, q.width(max_d_hat_l2), start, out);
    }

    /// [`Self::values`] for a width that is exact for `q` and the docs.
    #[inline]
    fn values_in(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        width: EpilogueWidth,
        start: usize,
        out: &mut [i64],
    ) {
        assert!(q.groups().len() == self.n_groups);
        assert!(start <= self.len() && out.len() <= self.len() - start);
        match tier.kind() {
            // SAFETY (all arms): a tier is only minted when the CPU has its features; the docs are
            // in range and `q` has the rows' group count.
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512Vnni => unsafe {
                match width {
                    EpilogueWidth::I32 => avx512::values::<true>(self, q, start, out),
                    EpilogueWidth::I64 => avx512::values::<false>(self, q, start, out),
                }
            },
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512 | TierKind::Avx2 => unsafe { avx2::values(self, q, start, out) },
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm => unsafe {
                match width {
                    EpilogueWidth::I32 => neon::values_i8mm::<true>(self, q, start, out),
                    EpilogueWidth::I64 => neon::values_i8mm::<false>(self, q, start, out),
                }
            },
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonDotprod => unsafe {
                match width {
                    EpilogueWidth::I32 => neon::values_dotprod::<true>(self, q, start, out),
                    EpilogueWidth::I64 => neon::values_dotprod::<false>(self, q, start, out),
                }
            },
            _ => scalar::values(self, q, start, out),
        }
        let _ = width;
    }

    /// Stage-1 centres of docs `ids[..out.len()]`, whose `||d_hat||` are at most `max_d_hat_l2`;
    /// later ids are hints for the prefetcher.
    ///
    /// # Panics
    /// When one of the ids is not a doc or `q` has another block count.
    #[inline]
    pub fn gather_values(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        max_d_hat_l2: u32,
        ids: &[usize],
        out: &mut [i64],
    ) {
        self.gather_values_in(tier, q, q.width(max_d_hat_l2), ids, out);
    }

    /// [`Self::gather_values`] for a width that is exact for `q` and the docs.
    #[inline]
    fn gather_values_in(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        width: EpilogueWidth,
        ids: &[usize],
        out: &mut [i64],
    ) {
        assert!(q.groups().len() == self.n_groups);
        assert!(ids[..out.len()].iter().all(|&id| id < self.len()));
        if let Some(start) = run_start(&ids[..out.len()]) {
            return self.values_in(tier, q, width, start, out);
        }
        match tier.kind() {
            // SAFETY (all arms): as in `values`; every scored id is a doc.
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512Vnni => unsafe {
                match width {
                    EpilogueWidth::I32 => avx512::gather_values::<true>(self, q, ids, out),
                    EpilogueWidth::I64 => avx512::gather_values::<false>(self, q, ids, out),
                }
            },
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512 | TierKind::Avx2 => unsafe { avx2::gather_values(self, q, ids, out) },
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm => unsafe {
                match width {
                    EpilogueWidth::I32 => neon::gather_values_i8mm::<true>(self, q, ids, out),
                    EpilogueWidth::I64 => neon::gather_values_i8mm::<false>(self, q, ids, out),
                }
            },
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonDotprod => unsafe {
                match width {
                    EpilogueWidth::I32 => neon::gather_values_dotprod::<true>(self, q, ids, out),
                    EpilogueWidth::I64 => neon::gather_values_dotprod::<false>(self, q, ids, out),
                }
            },
            _ => scalar::gather_values(self, q, ids, out),
        }
        let _ = width;
    }

    /// Stage-1 `(centre, error bound)` of docs `start..start + out.len()`.
    ///
    /// # Panics
    /// As [`Self::values`].
    pub fn score(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        max_d_hat_l2: u32,
        start: usize,
        out: &mut [(i64, u64)],
    ) {
        let mut vals = [0i64; MAX_DOCS];
        for (i, out) in out.chunks_mut(MAX_DOCS).enumerate() {
            let at = start + i * MAX_DOCS;
            let vals = &mut vals[..out.len()];
            self.values(tier, q, max_d_hat_l2, at, vals);
            self.with_errors(tier, q, at, vals, out);
        }
    }

    /// Stage-1 `(centre, error bound)` of docs `ids[..out.len()]`; later ids are hints for the
    /// prefetcher. A centre below `v_skip` gives `(i64::MIN, 0)`: with Cosine's lazy cutoff
    /// `StreamingTopK::push` drops the doc either way (Lean `cosine_lazy_skip_is_push`,
    /// `Guard/Streaming.lean`).
    ///
    /// # Panics
    /// As [`Self::gather_values`].
    pub fn score_ids(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        max_d_hat_l2: u32,
        v_skip: i64,
        ids: &[usize],
        out: &mut [(i64, u64)],
    ) {
        let mut vals = [0i64; MAX_DOCS];
        for (i, out) in out.chunks_mut(MAX_DOCS).enumerate() {
            let ids = &ids[i * MAX_DOCS..];
            let vals = &mut vals[..out.len()];
            self.gather_values(tier, q, max_d_hat_l2, ids, vals);
            for ((o, &v), &id) in out.iter_mut().zip(&*vals).zip(ids) {
                *o = if v < v_skip {
                    (i64::MIN, 0)
                } else {
                    (v, self.error(q, id))
                };
            }
        }
    }

    /// Stage-1 error bound of doc `id`.
    #[inline(always)]
    fn error(&self, q: &RowQuery, id: usize) -> u64 {
        q.q_res_l2 * u64::from(self.d_hat_l2[id]) + q.q_l2 * u64::from(self.r_l2[id])
    }

    /// `vals`, the centres of docs `start..`, with their error bounds.
    #[inline]
    fn with_errors(
        &self,
        tier: SimdTier,
        q: &RowQuery,
        start: usize,
        vals: &[i64],
        out: &mut [(i64, u64)],
    ) {
        let n = out.len();
        let (r, d) = (
            &self.r_l2[start..start + n],
            &self.d_hat_l2[start..start + n],
        );
        zip_errors(tier, q, vals, r, d, out);
    }

    /// Stage-1.5 centre `<q, d_hat>` of doc `id` for the full `i16` query `q` (one value per
    /// dimension) with the sum of each of its blocks in `q_sums`.
    ///
    /// # Panics
    /// When `id` is not a doc or the query has another dimension.
    #[inline]
    #[must_use]
    pub fn value_i16(&self, tier: SimdTier, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
        let nb = q_sums.len();
        assert!(id < self.len());
        assert!(q.len() == nb * BLOCK_SIZE && nb.div_ceil(GROUP_BLOCKS) == self.n_groups);
        match tier.kind() {
            // SAFETY (all arms): as in `values`; `q` and `q_sums` have `nb` blocks.
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512Vnni | TierKind::Avx512 => unsafe {
                avx512::value_i16(self, id, q, q_sums)
            },
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx2 => unsafe { avx2::value_i16(self, id, q, q_sums) },
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm | TierKind::NeonDotprod | TierKind::Neon => unsafe {
                neon::value_i16(self, id, q, q_sums)
            },
            TierKind::Scalar => scalar::value_i16(self, id, q, q_sums),
        }
    }
}

/// `(v, error bound)` per doc from its centre and norms.
#[inline]
fn zip_errors(
    tier: SimdTier,
    q: &RowQuery,
    vals: &[i64],
    r_l2: &[u32],
    d_hat_l2: &[u32],
    out: &mut [(i64, u64)],
) {
    assert!(vals.len() == out.len() && r_l2.len() == out.len() && d_hat_l2.len() == out.len());
    #[cfg(target_arch = "x86_64")]
    if matches!(tier.kind(), TierKind::Avx512 | TierKind::Avx512Vnni)
        && let (Ok(q_l2), Ok(q_res_l2)) = (u32::try_from(q.q_l2), u32::try_from(q.q_res_l2))
    {
        // SAFETY: the tier has AVX-512; the lengths are equal.
        unsafe { avx512::zip_errors(vals, r_l2, d_hat_l2, q_l2, q_res_l2, out) };
        return;
    }
    let _ = tier;
    for (((o, &v), &r), &d) in out.iter_mut().zip(vals).zip(r_l2).zip(d_hat_l2) {
        *o = (v, q.q_res_l2 * u64::from(d) + q.q_l2 * u64::from(r));
    }
}

/// The docs a batch scores.
#[derive(Clone, Copy)]
pub enum Docs<'a> {
    /// Consecutive docs from this one on.
    From(usize),
    /// These docs; ids past the scored ones are hints for the prefetcher.
    Ids(&'a [usize]),
}

/// Packed queries of the batch kernel a tier has.
enum Table {
    /// Queries are scored one at a time.
    Single,
    #[cfg(target_arch = "x86_64")]
    Avx512(Vec<avx512::BatchGroup>),
    /// Rows are widened once for up to 4 queries.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    I8mm(Vec<neon::PairGroup>),
    /// Rows are loaded once for up to 4 queries.
    #[cfg(target_arch = "aarch64")]
    Dotprod,
}

/// Buffers of [`RowBatch::score`], reused between calls.
pub struct BatchBufs {
    vals: [[i64; MAX_DOCS]; MAX_BATCH_Q],
    tops: [Tops; MAX_BATCH_Q],
    scores: [[(i64, u64); MAX_DOCS]; MAX_BATCH_Q],
}

impl BatchBufs {
    /// Zeroed buffers.
    #[must_use]
    pub fn new() -> Box<Self> {
        Box::new(Self {
            vals: [[0; MAX_DOCS]; MAX_BATCH_Q],
            tops: [[0; MAX_DOCS / TILE_DOCS]; MAX_BATCH_Q],
            scores: [[(0, 0); MAX_DOCS]; MAX_BATCH_Q],
        })
    }
}

/// Up to [`MAX_BATCH_Q`] queries, packed to score docs together.
pub struct RowBatch<'a> {
    tier: SimdTier,
    queries: Vec<&'a RowQuery>,
    /// Exact for every query.
    width: EpilogueWidth,
    table: Table,
}

/// Smallest batch the `usmmla` kernel scores. On Apple cores `usdot` is faster at 2 and 3 queries,
/// where an odd batch also pairs its last query with itself.
#[cfg(target_arch = "aarch64")]
const I8MM_MIN_Q: usize = if cfg!(target_vendor = "apple") { 4 } else { 2 };

impl<'a> RowBatch<'a> {
    /// Pack `queries`, all of one block count, for docs with `||d_hat|| <= max_d_hat_l2`.
    ///
    /// # Panics
    /// For more than [`MAX_BATCH_Q`] queries.
    #[must_use]
    pub fn new(
        tier: SimdTier,
        queries: impl Iterator<Item = &'a RowQuery>,
        max_d_hat_l2: u32,
    ) -> Self {
        let queries: Vec<&RowQuery> = queries.collect();
        assert!(queries.len() <= MAX_BATCH_Q);
        assert!(
            queries
                .windows(2)
                .all(|w| w[0].groups().len() == w[1].groups().len())
        );
        let narrow = queries
            .iter()
            .all(|q| q.width(max_d_hat_l2) == EpilogueWidth::I32);
        let table = match tier.kind() {
            _ if queries.len() < 2 => Table::Single,
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512Vnni if narrow => Table::Avx512(avx512::pack(&queries)),
            #[cfg(target_arch = "x86_64")]
            TierKind::Avx512 | TierKind::Avx2 => Table::Avx2,
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm if narrow && queries.len() >= I8MM_MIN_Q => {
                Table::I8mm(neon::pack(&queries))
            }
            #[cfg(target_arch = "aarch64")]
            TierKind::NeonI8mm | TierKind::NeonDotprod => Table::Dotprod,
            _ => Table::Single,
        };
        Self {
            tier,
            queries,
            width: if narrow {
                EpilogueWidth::I32
            } else {
                EpilogueWidth::I64
            },
            table,
        }
    }

    /// Number of queries.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.queries.len()
    }

    /// `len() == 0`.
    #[inline]
    #[must_use]
    #[cfg(feature = "__internals")]
    pub fn is_empty(&self) -> bool {
        self.queries.is_empty()
    }

    /// Stage-1 centres of the first `count` of `docs`, `result.0[i][..count]` for query `i`, and
    /// the largest of each [`TILE_DOCS`] of them, `result.1[i][..count.div_ceil(TILE_DOCS)]`.
    ///
    /// # Panics
    /// When a doc is out of range, `count > MAX_DOCS`, or the queries have another block count
    /// than `rows`.
    #[inline]
    pub fn values<'b>(
        &self,
        rows: &RowCodes<'_>,
        docs: Docs<'_>,
        count: usize,
        bufs: &'b mut BatchBufs,
    ) -> (&'b [[i64; MAX_DOCS]], &'b [Tops]) {
        let BatchBufs { vals, tops, .. } = bufs;
        if !self.values_into(rows, docs, count, vals, tops) {
            for (tops, vals) in tops.iter_mut().zip(&*vals).take(self.len()) {
                *tops = tile_tops(self.tier, &vals[..count]);
            }
        }
        (&vals[..self.len()], &tops[..self.len()])
    }

    /// Stage-1 `(centre, error bound)` of the first `count` of `docs`: `result[i][..count]` for
    /// query `i`.
    ///
    /// # Panics
    /// As [`Self::values`].
    #[inline]
    pub fn score<'b>(
        &self,
        rows: &RowCodes<'_>,
        docs: Docs<'_>,
        count: usize,
        bufs: &'b mut BatchBufs,
    ) -> &'b [[(i64, u64); MAX_DOCS]] {
        let BatchBufs { vals, tops, scores } = bufs;
        self.values_into(rows, docs, count, vals, tops);
        let scores = &mut scores[..self.len()];
        let (mut r, mut d) = ([0u32; MAX_DOCS], [0u32; MAX_DOCS]);
        let (r, d): (&[u32], &[u32]) = match docs {
            Docs::From(s) => (&rows.r_l2[s..s + count], &rows.d_hat_l2[s..s + count]),
            Docs::Ids(ids) => {
                for ((r, d), &id) in r.iter_mut().zip(&mut d).zip(&ids[..count]) {
                    (*r, *d) = (rows.r_l2[id], rows.d_hat_l2[id]);
                }
                (&r[..count], &d[..count])
            }
        };
        for ((q, vals), out) in self.queries.iter().zip(&*vals).zip(&mut *scores) {
            zip_errors(self.tier, q, &vals[..count], r, d, &mut out[..count]);
        }
        scores
    }

    /// Whether the kernel also wrote `tops`.
    fn values_into(
        &self,
        rows: &RowCodes<'_>,
        docs: Docs<'_>,
        count: usize,
        vals: &mut [[i64; MAX_DOCS]; MAX_BATCH_Q],
        tops: &mut [Tops; MAX_BATCH_Q],
    ) -> bool {
        assert!(count <= MAX_DOCS);
        assert!(
            self.queries
                .iter()
                .all(|q| q.groups().len() == rows.n_groups)
        );
        match docs {
            Docs::From(s) => assert!(s <= rows.len() && count <= rows.len() - s),
            Docs::Ids(ids) => assert!(ids[..count].iter().all(|&id| id < rows.len())),
        }
        let docs = match docs {
            Docs::Ids(ids) => run_start(&ids[..count]).map_or(docs, Docs::From),
            Docs::From(_) => docs,
        };
        // SAFETY (all arms): the table is built for the tier, whose features the CPU has, and for
        // these queries; the docs are in range.
        match &self.table {
            Table::Single => {
                for (q, out) in self.queries.iter().zip(vals) {
                    match docs {
                        Docs::From(s) => {
                            rows.values_in(self.tier, q, self.width, s, &mut out[..count]);
                        }
                        Docs::Ids(ids) => {
                            rows.gather_values_in(self.tier, q, self.width, ids, &mut out[..count]);
                        }
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            Table::Avx512(t) => unsafe {
                avx512::batch(rows, t, self.len(), docs, count, vals, tops);
                return true;
            },
            #[cfg(target_arch = "x86_64")]
            Table::Avx2 => unsafe { avx2::batch(rows, &self.queries, docs, count, vals) },
            #[cfg(target_arch = "aarch64")]
            Table::I8mm(t) => unsafe {
                neon::batch_i8mm(rows, t, self.len(), docs, count, vals, tops);
                return true;
            },
            #[cfg(target_arch = "aarch64")]
            Table::Dotprod => unsafe {
                match (self.tier.kind() == TierKind::NeonI8mm, self.width) {
                    (true, EpilogueWidth::I32) => {
                        neon::batch_usdot::<true>(rows, &self.queries, docs, count, vals);
                    }
                    (true, EpilogueWidth::I64) => {
                        neon::batch_usdot::<false>(rows, &self.queries, docs, count, vals);
                    }
                    (false, EpilogueWidth::I32) => {
                        neon::batch_dotprod::<true>(rows, &self.queries, docs, count, vals);
                    }
                    (false, EpilogueWidth::I64) => {
                        neon::batch_dotprod::<false>(rows, &self.queries, docs, count, vals);
                    }
                }
            },
        }
        let _ = tops;
        false
    }
}

/// The largest of each [`TILE_DOCS`] centres of `vals`, at most [`MAX_DOCS`] of them.
#[inline]
#[must_use]
pub fn tile_tops(tier: SimdTier, vals: &[i64]) -> Tops {
    match tier.kind() {
        // SAFETY (both arms): the tier has the feature.
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx512Vnni | TierKind::Avx512 => unsafe { avx512::tile_tops(vals) },
        #[cfg(target_arch = "x86_64")]
        TierKind::Avx2 => unsafe { avx2::tile_tops(vals) },
        _ => tops_of(vals),
    }
}

#[inline(always)]
pub(crate) fn tops_of(vals: &[i64]) -> Tops {
    let mut tops = [i64::MIN; MAX_DOCS / TILE_DOCS];
    let (tiles, rest) = vals.as_chunks::<TILE_DOCS>();
    for (top, tile) in tops.iter_mut().zip(tiles) {
        *top = tile.iter().fold(i64::MIN, |m, &v| m.max(v));
    }
    if let Some(top) = tops.get_mut(tiles.len()) {
        *top = rest.iter().fold(i64::MIN, |m, &v| m.max(v));
    }
    tops
}

/// Fewest consecutive docs of an id list that are scored as a range: a scan hints past its end.
const RUN_DOCS: usize = 32;

/// The first of `ids` when they are at least [`RUN_DOCS`] consecutive docs. The test of the last
/// one rejects most other lists at once.
#[inline]
fn run_start(ids: &[usize]) -> Option<usize> {
    let (&start, &last) = (ids.first()?, ids.last()?);
    let run = ids.len() >= RUN_DOCS
        && last == start.wrapping_add(ids.len() - 1)
        && ids.windows(2).all(|w| w[1] == w[0].wrapping_add(1));
    run.then_some(start)
}

/// Docs between the one a gather scores and the one it hints.
pub const GATHER_AHEAD: usize = 8;

/// The id to hint `ahead` places behind `ids[j]`; the last one near the end.
#[inline(always)]
fn hinted(ids: &[usize], j: usize) -> usize {
    ids[j.min(ids.len() - 1)]
}
