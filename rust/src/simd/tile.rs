//! Tile layout helpers: code offsets, prefetch and scratch-tile packing.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;

/// Rolling in-loop prefetch distance (in 32-dim quantization blocks) for sparse gathers.
/// 6 blocks hides DRAM latency across 4 interleaved docs without overflowing 64 B LFBs.
pub(super) const SPARSE_PF_DIST: usize = 6;

/// Precomputed base pointers for rolling per-block prefetch of one upcoming document or subtile.
#[derive(Clone, Copy)]
pub(super) struct PrefetchTarget {
    pub(super) cp: *const i8,
    pub(super) zp: *const i16,
    pub(super) sp: *const u16,
    /// Row-major `zps | steps` of an isolated doc and its line count, or null: tile metadata.
    pub(super) row: *const i16,
    pub(super) row_lines: usize,
}

impl PrefetchTarget {
    pub(super) const EMPTY: Self = Self {
        cp: core::ptr::null(),
        zp: core::ptr::null(),
        sp: core::ptr::null(),
        row: core::ptr::null(),
        row_lines: 0,
    };

    /// Hint block `b`: its codes and tile metadata, or its codes and, at `b == 0`, the whole
    /// metadata row.
    #[inline(always)]
    pub(super) fn prefetch(&self, b: usize) {
        if self.row.is_null() {
            prefetch_doc_block(self.cp, self.zp, self.sp, b);
            return;
        }
        if b == 0 {
            for l in 0..self.row_lines {
                prefetch_read_l1(self.row.cast::<u8>().wrapping_add(l * META_LINE));
            }
        }
        prefetch_doc_codes(self.cp, b);
    }
}

#[cfg(target_vendor = "apple")]
const META_LINE: usize = 128;
#[cfg(not(target_vendor = "apple"))]
const META_LINE: usize = 64;

/// Hint block `b`'s 128 B subtile codes for one document.
#[inline(always)]
pub(super) fn prefetch_doc_codes(cp: *const i8, b: usize) {
    let p = cp.cast::<u8>().wrapping_add(b * TILE_BLOCK_BYTES);
    prefetch_read_l1(p);
    #[cfg(not(target_vendor = "apple"))]
    prefetch_read_l1(p.wrapping_add(64));
}

/// The row-major `(zps, steps)` of doc `id` in `row_meta` (`2 * n_blocks` values per doc).
#[inline(always)]
pub(super) fn meta_row(row_meta: &[i16], n_blocks: usize, id: usize) -> (&[i16], &[u16]) {
    let row = &row_meta[id * 2 * n_blocks..(id + 1) * 2 * n_blocks];
    let (z, s) = row.split_at(n_blocks);
    // SAFETY: `i16` and `u16` have the same size and alignment.
    (z, unsafe {
        core::slice::from_raw_parts(s.as_ptr().cast(), s.len())
    })
}

/// Hint block `b`'s 128 B subtile codes and metadata (`zps`/`steps`) for one document.
/// One cache line of `zps` or `steps` spans 2 blocks on 64 B-line CPUs and 4 blocks on Apple 128 B.
#[inline(always)]
pub(super) fn prefetch_doc_block(cp: *const i8, zp: *const i16, sp: *const u16, b: usize) {
    let p = cp.cast::<u8>().wrapping_add(b * TILE_BLOCK_BYTES);
    prefetch_read_l1(p);
    #[cfg(not(target_vendor = "apple"))]
    prefetch_read_l1(p.wrapping_add(64));
    #[cfg(target_vendor = "apple")]
    let meta_hit = b.is_multiple_of(4);
    #[cfg(not(target_vendor = "apple"))]
    let meta_hit = b.is_multiple_of(2);
    if meta_hit {
        let meta = b * TILE_DOCS;
        prefetch_read_l1(zp.wrapping_add(meta).cast());
        prefetch_read_l1(sp.wrapping_add(meta).cast());
    }
}

/// Hint block `b`'s 512 B tile codes and metadata (`zps`/`steps`) for a full 16-doc tile.
#[inline(always)]
pub(super) fn prefetch_tile_block(tc: *const i8, tz: *const i16, ts: *const u16, b: usize) {
    let p = tc.cast::<u8>().wrapping_add(b * TILE_BLOCK_BYTES);
    #[cfg(target_vendor = "apple")]
    for line in 0..TILE_BLOCK_BYTES / 128 {
        prefetch_read_l1(p.wrapping_add(line * 128));
    }
    #[cfg(not(target_vendor = "apple"))]
    for line in 0..TILE_BLOCK_BYTES / 64 {
        prefetch_read_l1(p.wrapping_add(line * 64));
    }
    #[cfg(target_vendor = "apple")]
    let meta_hit = b.is_multiple_of(4);
    #[cfg(not(target_vendor = "apple"))]
    let meta_hit = b.is_multiple_of(2);
    if meta_hit {
        let meta = b * TILE_DOCS;
        prefetch_read_l1(tz.wrapping_add(meta).cast());
        prefetch_read_l1(ts.wrapping_add(meta).cast());
    }
}

/// Collect up to 4 upcoming prefetch targets from `ids[from..]` whose tile is more than 2 tiles
/// from `cur_tile`, skipping consecutive docs in the same 4-doc subtile.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_prefetch_targets(
    ids: &[usize],
    from: usize,
    cur_tile: usize,
    max_tiles: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    row_meta: &[i16],
    n_blocks: usize,
    out: &mut [PrefetchTarget; 4],
) -> usize {
    let mut n = 0usize;
    let mut prev_sub = usize::MAX;
    let end = (from + 8).min(ids.len());
    for (i, &id) in ids[from..end].iter().enumerate() {
        let tile = id / TILE_DOCS;
        if tile >= max_tiles || tile.abs_diff(cur_tile) <= 2 {
            continue;
        }
        let sub_id = id / SUBTILE_DOCS;
        if sub_id == prev_sub {
            continue;
        }
        prev_sub = sub_id;
        let lane = id % TILE_DOCS;
        let sub = lane >> 2;
        // A doc that shares its subtile with the next one is scored from the tile metadata.
        let isolated = ids
            .get(from + i + 1)
            .is_none_or(|&x| x / SUBTILE_DOCS != sub_id);
        let (row, row_lines) = if row_meta.is_empty() || !isolated {
            (core::ptr::null(), 0)
        } else {
            let p = row_meta.as_ptr().wrapping_add(id * 2 * n_blocks);
            let first = p as usize / META_LINE;
            let last = (p as usize + 4 * n_blocks - 1) / META_LINE;
            (p, last - first + 1)
        };
        out[n] = PrefetchTarget {
            row,
            row_lines,
            cp: tile_codes
                .as_ptr()
                .wrapping_add(tile * tile_code_stride + sub * SUBTILE_BLOCK_BYTES),
            zp: tile_zps
                .as_ptr()
                .wrapping_add(tile * tile_meta_stride + lane),
            sp: tile_steps
                .as_ptr()
                .wrapping_add(tile * tile_meta_stride + lane),
        };
        n += 1;
        if n == 4 {
            break;
        }
    }
    n
}

/// Whether `ids` (ascending, non-empty) average fewer than one per 32 slots. Unsorted ids only
/// change which copy of the metadata is read.
#[inline(always)]
pub(super) fn is_scattered(ids: &[usize]) -> bool {
    const MIN_SLOTS_PER_DOC: usize = 32;
    ids[ids.len() - 1].abs_diff(ids[0]) >= ids.len().saturating_mul(MIN_SLOTS_PER_DOC)
}

/// Whether the ids following `ids[pos]` average at least one per 6 slots (over the next 8 ids, or
/// the 4 to 7 that remain). Such streams visit almost every tile, so an isolated doc is cheaper
/// in order with the single-doc kernel than gathered with docs from other tiles.
#[inline(always)]
pub(super) fn is_dense_at(ids: &[usize], pos: usize) -> bool {
    const WINDOW: usize = 8;
    const MAX_SLOTS_PER_DOC: usize = 6;
    let n = (ids.len() - 1 - pos).min(WINDOW);
    n >= WINDOW / 2 && ids[pos + n].abs_diff(ids[pos]) <= n * MAX_SLOTS_PER_DOC
}

/// Store `(v, err)` into `out[out_idx]`, skipping `r_l2`/`d_hat_l2` loads when Cosine's lazy
/// cutoff `v < v_skip_thresh` guarantees `StreamingTopK::push` drops the doc
/// (Lean `cosine_lazy_skip_is_push`, `Guard/Streaming.lean`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_tracked(
    out: &mut [(i64, u64)],
    out_idx: usize,
    id: usize,
    v: i64,
    v_skip_thresh: i64,
    q_l2: u64,
    q_res_l2: u64,
    r_l2: &[u32],
    d_hat_l2: &[u32],
) {
    if v < v_skip_thresh {
        out[out_idx] = (i64::MIN, 0);
    } else {
        let err = q_res_l2 * (d_hat_l2[id] as u64) + q_l2 * (r_l2[id] as u64);
        out[out_idx] = (v, err);
    }
}

#[inline(always)]
pub(crate) fn tile_code_offset(
    tile: usize,
    n_blocks: usize,
    b: usize,
    lane: usize,
    g: usize,
) -> usize {
    let sub = lane >> 2;
    let d = lane & 3;
    ((tile * n_blocks + b) * 4 + sub) * SUBTILE_BLOCK_BYTES + g * 16 + d * 4
}

/// Hint L1d read prefetch for `ptr` (no-op on targets without a prefetch intrinsic).
#[inline(always)]
pub(super) fn prefetch_read_l1(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a non-faulting hint instruction; no memory is read by Rust.
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint available on all x86_64 CPUs (SSE).
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

/// Hint L2 read prefetch for `ptr`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) fn prefetch_read_l2(ptr: *const u8) {
    // SAFETY: `prfm pldl2keep` is a non-faulting hint instruction; no memory is read by Rust.
    unsafe {
        core::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
}

/// Prefetch the leading blocks and quantization metadata of `doc_id` ahead of a sparse gather
/// when its tile is more than 2 tiles from `cur_tile` (both 64 B halves per 128 B subtile on
/// non-Apple targets).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn prefetch_doc_in_tile(
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    cur_tile: usize,
    doc_id: usize,
) {
    let tile = doc_id / TILE_DOCS;
    if tile.abs_diff(cur_tile) <= 2 {
        return;
    }
    debug_assert!(n_blocks > 0);
    debug_assert!((tile + 1) * tile_code_stride <= tile_codes.len());
    debug_assert!((tile + 1) * tile_meta_stride <= tile_zps.len().min(tile_steps.len()));
    let lane = doc_id % TILE_DOCS;
    let sub = lane >> 2;
    let base = tile * tile_code_stride + sub * SUBTILE_BLOCK_BYTES;
    let meta = tile * tile_meta_stride + lane;
    // `wrapping_add`: callers prefetch ids they have not bounds-checked yet, so the address may
    // lie outside the slices. It is only a hint and is never dereferenced.
    prefetch_read_l1(tile_zps.as_ptr().wrapping_add(meta).cast());
    prefetch_read_l1(tile_steps.as_ptr().wrapping_add(meta).cast());
    let cp = tile_codes.as_ptr().cast::<u8>().wrapping_add(base);
    for b in 0..n_blocks.min(4) {
        let p = cp.wrapping_add(b * TILE_BLOCK_BYTES);
        prefetch_read_l1(p);
        #[cfg(not(target_vendor = "apple"))]
        prefetch_read_l1(p.wrapping_add(64));
    }
}

/// Copy one document (`src_id`) from `tile_codes`/`tile_zps`/`tile_steps` into `dst_lane` of a
/// single-tile L1 scratch buffer (`UFV3` layout), so batched scans can score sparse filtered rows
/// with the full vertical batch kernel.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn pack_doc_into_scratch_tile(
    n_blocks: usize,
    tile_code_stride: usize,
    tile_meta_stride: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    src_id: usize,
    dst_lane: usize,
    sc_codes: &mut [i8],
    sc_zps: &mut [i16],
    sc_steps: &mut [u16],
) {
    debug_assert_eq!(tile_code_stride, n_blocks * TILE_BLOCK_BYTES);
    debug_assert_eq!(tile_meta_stride, n_blocks * TILE_DOCS);
    let src_tile = src_id / TILE_DOCS;
    let src_lane = src_id % TILE_DOCS;
    assert!(n_blocks > 0);
    assert!(dst_lane < TILE_DOCS);
    assert!((src_tile + 1) * tile_code_stride <= tile_codes.len());
    assert!((src_tile + 1) * tile_meta_stride <= tile_zps.len().min(tile_steps.len()));
    assert!(sc_codes.len() >= tile_code_stride);
    assert!(sc_zps.len() >= tile_meta_stride);
    assert!(sc_steps.len() >= tile_meta_stride);

    let src_sub = src_lane >> 2;
    let src_d = src_lane & 3;
    let dst_sub = dst_lane >> 2;
    let dst_d = dst_lane & 3;
    let src_code_off = src_tile * tile_code_stride + src_sub * SUBTILE_BLOCK_BYTES + src_d * 4;
    let dst_code_off = dst_sub * SUBTILE_BLOCK_BYTES + dst_d * 4;
    let src_meta_off = src_tile * tile_meta_stride + src_lane;
    let dst_meta_off = dst_lane;

    // SAFETY: All bounds for `b in 0..n_blocks` and `g in 0..QUADS_PER_BLOCK` (4 bytes at
    // `code_off + b * TILE_BLOCK_BYTES + g * 16`, strictly inside each tile's `tile_code_stride`)
    // and meta offsets (`meta_off + b * TILE_DOCS < tile_meta_stride`) are asserted above.
    unsafe {
        let s_codes = tile_codes.as_ptr().add(src_code_off);
        let d_codes = sc_codes.as_mut_ptr().add(dst_code_off);
        let s_zps = tile_zps.as_ptr().add(src_meta_off);
        let d_zps = sc_zps.as_mut_ptr().add(dst_meta_off);
        let s_steps = tile_steps.as_ptr().add(src_meta_off);
        let d_steps = sc_steps.as_mut_ptr().add(dst_meta_off);
        for b in 0..n_blocks {
            let sp = s_codes.add(b * TILE_BLOCK_BYTES);
            let dp = d_codes.add(b * TILE_BLOCK_BYTES);
            for g in 0..QUADS_PER_BLOCK {
                let v = core::ptr::read_unaligned(sp.add(g * 16) as *const u32);
                core::ptr::write_unaligned(dp.add(g * 16) as *mut u32, v);
            }
            let mo = b * TILE_DOCS;
            *d_zps.add(mo) = *s_zps.add(mo);
            *d_steps.add(mo) = *s_steps.add(mo);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_window_edges() {
        let every = |step: usize, n: usize| (0..n).map(|i| i * step).collect::<Vec<_>>();
        assert!(is_dense_at(&every(6, 20), 0));
        assert!(!is_dense_at(&every(7, 20), 0));
        // 4 following ids suffice, 3 do not.
        assert!(is_dense_at(&every(6, 5), 0));
        assert!(!is_dense_at(&every(1, 4), 0));
        assert!(!is_dense_at(&[3], 0));
        // Unsorted ids.
        assert!(is_dense_at(&[24, 18, 12, 6, 0], 0));
    }

    /// The addresses of an id past the arrays are formed without pointer overflow and never read.
    /// Release builds only: the debug assertions refuse such an id.
    #[cfg(not(debug_assertions))]
    #[test]
    fn prefetching_an_unchecked_id_is_harmless() {
        for doc in [TILE_DOCS * 5, usize::MAX / 1024] {
            prefetch_doc_in_tile(1, TILE_BLOCK_BYTES, TILE_DOCS, &[], &[], &[], 0, doc);
        }
    }

    #[test]
    fn prefetching_every_doc_stays_in_bounds() {
        let (n_blocks, tiles) = (6, 5);
        let codes = vec![0i8; tiles * n_blocks * TILE_BLOCK_BYTES];
        let (zps, steps) = (
            vec![0i16; tiles * n_blocks * TILE_DOCS],
            vec![1u16; tiles * n_blocks * TILE_DOCS],
        );
        for doc in 0..tiles * TILE_DOCS {
            let (cs, ms) = (n_blocks * TILE_BLOCK_BYTES, n_blocks * TILE_DOCS);
            prefetch_doc_in_tile(n_blocks, cs, ms, &codes, &zps, &steps, 100, doc);
            prefetch_doc_in_tile(n_blocks, cs, ms, &codes, &zps, &steps, 0, doc);
        }
    }
}
