//! Rolling prefetch for sparse gathers. Only the AVX-512 VNNI and NEON kernels call it, so the
//! coverage gate skips this file on x86 hosts without AVX-512 VNNI: code that other tiers can reach
//! belongs in `tile.rs`.

use super::tile::prefetch_read_l1;
use crate::simd::{SUBTILE_BLOCK_BYTES, SUBTILE_DOCS, TILE_BLOCK_BYTES, TILE_DOCS};

/// Rolling in-loop prefetch distance (in 32-dim quantization blocks) for sparse gathers.
/// 6 blocks hides DRAM latency across 4 interleaved docs without overflowing 64 B LFBs.
pub(super) const SPARSE_PF_DIST: usize = 6;

/// Precomputed base pointers for rolling per-block prefetch of one upcoming document or subtile.
#[derive(Clone, Copy)]
pub(super) struct PrefetchTarget {
    pub(super) cp: *const i8,
    pub(super) zp: *const i16,
    pub(super) sp: *const u16,
}

impl PrefetchTarget {
    pub(super) const EMPTY: Self = Self {
        cp: core::ptr::null(),
        zp: core::ptr::null(),
        sp: core::ptr::null(),
    };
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
    out: &mut [PrefetchTarget; 4],
) -> usize {
    let mut n = 0usize;
    let mut prev_sub = usize::MAX;
    let end = (from + 8).min(ids.len());
    for &id in &ids[from..end] {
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
        out[n] = PrefetchTarget {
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
