//! The quantized rows of an index: doc-contiguous INT8 codes with their block parameters, and the
//! integer norms that bound each row's error.

use super::ceilsqrt_u64;
use crate::simd::SimdTier;
use crate::simd::quantize::quantize_block;
use crate::simd::rows::{GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, RowCodes, code_offset, zp_offset};
use crate::threads::{Threads, fan_out};
use crate::types::BLOCK_SIZE;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use std::ops::Range;

/// Minimum row count for parallel ingest and compaction.
pub(crate) const BULK_PAR_MIN_DOCS: usize = 256;

/// Rows per piece of parallel ingest and compaction.
pub(super) const CHUNK_DOCS: usize = 16;

/// A cache line of codes: keeps every code group of a row 64-byte aligned, so that no kernel load
/// crosses a line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

const _: () = assert!(GROUP_CODES.is_multiple_of(size_of::<Line>()));

/// A cache line of metadata: starts the array on a line, so that a row covers as few as it can.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct MetaLine([i16; 32]);

/// Metadata lines that hold `groups` groups.
const fn meta_lines(groups: usize) -> usize {
    (groups * GROUP_METAS).div_ceil(size_of::<MetaLine>() / size_of::<i16>())
}

/// See [`crate::simd::rows`] for the order of codes and metadata within a row.
#[derive(Clone)]
pub(crate) struct QuantRows {
    n_blocks: usize,
    codes: Vec<Line>,
    /// The last line may end in unused zeros.
    metas: Vec<MetaLine>,
    /// `ceilsqrt(||d_ref - d_hat||^2)` per doc.
    pub(super) r_l2: Vec<u32>,
    /// `ceilsqrt(||d_hat||^2)` per doc.
    pub(super) d_hat_l2: Vec<u32>,
    /// `||u_d||^2` of the exact `i16` row per doc. The integer Dot / L2 map needs it; it is
    /// persisted so that an open never scans `exact_i16.bin`.
    pub(super) u_sq: Vec<u64>,
}

impl QuantRows {
    /// `n` rows of zeros, or `None` if their codes or metadata cannot be allocated.
    pub(super) fn zeroed(n_blocks: usize, n: usize) -> Option<Self> {
        let code_bytes = n
            .checked_mul(n_blocks.div_ceil(GROUP_BLOCKS))
            .and_then(|g| g.checked_mul(GROUP_CODES))
            .filter(|&b| isize::try_from(b).is_ok())?;
        let groups = code_bytes / GROUP_CODES;
        Some(Self {
            n_blocks,
            codes: huge_vec(code_bytes / size_of::<Line>(), Line([0; 64]))?,
            metas: huge_vec(meta_lines(groups), MetaLine([0; 32]))?,
            r_l2: vec![0; n],
            d_hat_l2: vec![0; n],
            u_sq: vec![0; n],
        })
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.r_l2.len()
    }

    #[inline]
    fn codes(&self) -> &[u8] {
        let n = size_of_val(self.codes.as_slice());
        // SAFETY: `Line` is 64 bytes without padding, all initialized.
        unsafe { std::slice::from_raw_parts(self.codes.as_ptr().cast(), n) }
    }

    /// Metadata values of all rows.
    #[inline]
    fn n_metas(&self) -> usize {
        self.len() * self.n_blocks.div_ceil(GROUP_BLOCKS) * GROUP_METAS
    }

    #[inline]
    fn metas(&self) -> &[i16] {
        let n = self.n_metas();
        assert!(n <= size_of_val(self.metas.as_slice()) / size_of::<i16>());
        // SAFETY: `MetaLine` is 32 `i16`s without padding, all initialized; `n` of them exist.
        unsafe { std::slice::from_raw_parts(self.metas.as_ptr().cast(), n) }
    }

    /// The rows as the kernels read them.
    #[inline]
    pub(super) fn view(&self) -> RowCodes<'_> {
        RowCodes::new(
            self.n_blocks,
            self.codes(),
            self.metas(),
            &self.r_l2,
            &self.d_hat_l2,
        )
    }

    pub(super) fn ram_bytes(&self) -> usize {
        size_of_val(self.codes.as_slice())
            + size_of_val(self.metas.as_slice())
            + size_of_val(self.r_l2.as_slice())
            + size_of_val(self.d_hat_l2.as_slice())
            + size_of_val(self.u_sq.as_slice())
    }

    /// Append `n` rows of zeros.
    pub(super) fn grow(&mut self, n: usize) {
        let n = self.len() + n;
        let groups = n * self.n_blocks.div_ceil(GROUP_BLOCKS);
        let old = self.codes.as_ptr();
        self.codes
            .resize(groups * (GROUP_CODES / size_of::<Line>()), Line([0; 64]));
        self.metas.resize(meta_lines(groups), MetaLine([0; 32]));
        // Advised again only when growth moved the buffer: one call per doubling.
        if self.codes.as_ptr() != old {
            advise_hugepages(&self.codes);
            advise_hugepages(&self.metas);
        }
        self.r_l2.resize(n, 0);
        self.d_hat_l2.resize(n, 0);
        self.u_sq.resize(n, 0);
    }

    /// Rows `from..` for writing.
    pub(super) fn tail_mut(&mut self, from: usize) -> RowsMut<'_> {
        let n = size_of_val(self.codes.as_slice());
        // SAFETY: as in `codes`; every byte pattern is a `Line`.
        let codes = unsafe { std::slice::from_raw_parts_mut(self.codes.as_mut_ptr().cast(), n) };
        let n = self.n_metas();
        assert!(n <= size_of_val(self.metas.as_slice()) / size_of::<i16>());
        // SAFETY: as in `metas`; every bit pattern is a `MetaLine`.
        let metas = unsafe { std::slice::from_raw_parts_mut(self.metas.as_mut_ptr().cast(), n) };
        let g = from * self.n_blocks.div_ceil(GROUP_BLOCKS);
        RowsMut {
            n_blocks: self.n_blocks,
            codes: &mut codes[g * GROUP_CODES..],
            metas: &mut metas[g * GROUP_METAS..],
            r_l2: &mut self.r_l2[from..],
            d_hat_l2: &mut self.d_hat_l2[from..],
            u_sq: &mut self.u_sq[from..],
        }
    }

    /// Codes and metadata of all rows.
    pub(super) fn cells(&self) -> (&[u8], &[i16]) {
        (self.codes(), self.metas())
    }
}

/// Consecutive rows of a [`QuantRows`] for writing.
pub(super) struct RowsMut<'a> {
    n_blocks: usize,
    codes: &'a mut [u8],
    metas: &'a mut [i16],
    pub(super) r_l2: &'a mut [u32],
    pub(super) d_hat_l2: &'a mut [u32],
    pub(super) u_sq: &'a mut [u64],
}

impl<'a> RowsMut<'a> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.r_l2.len()
    }

    /// Codes and metadata of all rows.
    pub(super) fn cells_mut(&mut self) -> (&mut [u8], &mut [i16]) {
        (self.codes, self.metas)
    }

    /// The first `n` rows.
    pub(super) fn first(self, n: usize) -> Self {
        let g = n * self.n_blocks.div_ceil(GROUP_BLOCKS);
        Self {
            n_blocks: self.n_blocks,
            codes: &mut self.codes[..g * GROUP_CODES],
            metas: &mut self.metas[..g * GROUP_METAS],
            r_l2: &mut self.r_l2[..n],
            d_hat_l2: &mut self.d_hat_l2[..n],
            u_sq: &mut self.u_sq[..n],
        }
    }

    /// Codes and metadata of row `i`.
    #[inline]
    pub(super) fn row_mut(&mut self, i: usize) -> (&mut [u8], &mut [i16]) {
        let ng = self.n_blocks.div_ceil(GROUP_BLOCKS);
        let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
        (
            &mut self.codes[i * nc..][..nc],
            &mut self.metas[i * nm..][..nm],
        )
    }

    /// Quantize the padded exact row `doc` into row `i`, which is zero.
    pub(super) fn quantize(&mut self, i: usize, doc: &[i16]) {
        let tier = SimdTier::detect();
        let (mut res_sq, mut d_hat_sq, mut u_sq) = (0u64, 0u64, 0u64);
        let (codes, metas) = self.row_mut(i);
        for (b, block) in doc.as_chunks::<BLOCK_SIZE>().0.iter().enumerate() {
            let q = quantize_block(tier, block);
            for (h, half) in q
                .codes
                .as_chunks::<{ BLOCK_SIZE / 2 }>()
                .0
                .iter()
                .enumerate()
            {
                codes[code_offset(b, h * half.len())..][..half.len()].copy_from_slice(half);
            }
            metas[zp_offset(b)] = q.zp;
            metas[zp_offset(b) + GROUP_BLOCKS] = q.step as i16;
            res_sq += q.res_sq;
            d_hat_sq += q.d_hat_sq;
            u_sq += q.u_sq;
        }
        self.r_l2[i] = ceilsqrt_u64(res_sq) as u32;
        self.d_hat_l2[i] = ceilsqrt_u64(d_hat_sq) as u32;
        self.u_sq[i] = u_sq;
    }

    /// Copy rows `from` of `src`, which has as many blocks, to the rows from `at` on.
    pub(super) fn copy(&mut self, at: usize, src: &QuantRows, from: Range<usize>) {
        debug_assert_eq!(self.n_blocks, src.n_blocks);
        let ng = self.n_blocks.div_ceil(GROUP_BLOCKS);
        let to = at..at + from.len();
        let scaled = |r: &Range<usize>, by: usize| r.start * by..r.end * by;
        let (nc, nm) = (ng * GROUP_CODES, ng * GROUP_METAS);
        self.codes[scaled(&to, nc)].copy_from_slice(&src.codes()[scaled(&from, nc)]);
        self.metas[scaled(&to, nm)].copy_from_slice(&src.metas()[scaled(&from, nm)]);
        self.r_l2[to.clone()].copy_from_slice(&src.r_l2[from.clone()]);
        self.d_hat_l2[to.clone()].copy_from_slice(&src.d_hat_l2[from.clone()]);
        self.u_sq[to].copy_from_slice(&src.u_sq[from]);
    }

    /// Pieces of `docs` rows, the last one shorter.
    pub(super) fn par_chunks(
        self,
        docs: usize,
    ) -> impl IndexedParallelIterator<Item = RowsMut<'a>> {
        let n_blocks = self.n_blocks;
        let ng = n_blocks.div_ceil(GROUP_BLOCKS);
        self.codes
            .par_chunks_mut(docs * ng * GROUP_CODES)
            .zip(self.metas.par_chunks_mut(docs * ng * GROUP_METAS))
            .zip(self.r_l2.par_chunks_mut(docs))
            .zip(self.d_hat_l2.par_chunks_mut(docs))
            .zip(self.u_sq.par_chunks_mut(docs))
            .map(move |((((codes, metas), r_l2), d_hat_l2), u_sq)| RowsMut {
                n_blocks,
                codes,
                metas,
                r_l2,
                d_hat_l2,
                u_sq,
            })
    }

    /// Call `f(first, rows)` for pieces of the rows, `first` being the index of a piece's first
    /// row: in parallel from [`BULK_PAR_MIN_DOCS`] rows on where `threads` allows it, else once on
    /// the calling thread, which then never starts a pool.
    pub(super) fn for_each_piece(
        self,
        threads: Threads,
        f: impl Fn(usize, RowsMut<'_>) + Send + Sync,
    ) {
        let n = self.len();
        if n >= BULK_PAR_MIN_DOCS
            && let Some(nw) = fan_out(threads)
        {
            self.par_chunks(CHUNK_DOCS)
                .enumerate()
                .with_min_len(n.div_ceil(CHUNK_DOCS).div_ceil(nw * 4))
                .for_each(|(i, rows)| f(i * CHUNK_DOCS, rows));
        } else {
            f(0, self);
        }
    }
}

/// A `Vec` of `n` copies of `fill` for a large RAM-resident array, or `None` if the allocator
/// refuses it. On Linux it is advised `MADV_HUGEPAGE` before its pages are first touched, so that
/// they fault in as transparent hugepages where THP is in `madvise` mode (the common default): a
/// scan then takes far fewer TLB misses (1M x 768d, EPYC 7763: 70.9 -> 45.5 ms per single-thread
/// scan; neutral on Neoverse N2). Advisory only.
fn huge_vec<T: Copy>(n: usize, fill: T) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    advise_hugepages(&v);
    v.resize(n, fill);
    Some(v)
}

/// `madvise(MADV_HUGEPAGE)` over the 2 MiB-aligned interior of `v`'s allocation (Linux only;
/// errors ignored, results never depend on it).
#[inline]
fn advise_hugepages<T>(v: &Vec<T>) {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        let start = v.as_ptr() as usize;
        let end = start + v.capacity() * std::mem::size_of::<T>();
        let (a, b) = (start.next_multiple_of(HUGE), end / HUGE * HUGE);
        if a < b {
            // SAFETY: `[a, b)` lies inside `v`'s live allocation; MADV_HUGEPAGE only changes
            // how the kernel backs those pages, never their contents.
            unsafe {
                libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = v;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_that_cannot_be_allocated_are_refused() {
        for n in [1 << 48, usize::MAX / GROUP_CODES, usize::MAX] {
            assert!(QuantRows::zeroed(1, n).is_none(), "{n}");
        }
    }
}
