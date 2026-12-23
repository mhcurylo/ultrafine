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

#[cfg(test)]
mod tests {
    use crate::simd::{
        EpilogueWidth, QUADS_PER_BLOCK, SimdTier, TILE_BLOCK_BYTES, TILE_DOCS,
        score_doc_in_tile_sdot_scalar, score_filtered_tracked_opts,
    };
    use proptest::prelude::*;

    const TILES: usize = 40;

    /// Ids as runs of near slots, so that the docs of a tile, of a 4-doc stripe, dense streams and
    /// isolated docs meet in one batch, at any distance; ascending or in any order.
    fn id_stream() -> impl Strategy<Value = Vec<usize>> {
        let n = TILES * TILE_DOCS;
        let run = (
            0..n,
            1usize..7,
            prop_oneof![3 => Just(1usize), 1 => 2usize..20],
        );
        (prop::collection::vec(run, 1..14), any::<bool>()).prop_map(move |(runs, sorted)| {
            let mut ids: Vec<usize> = runs
                .iter()
                .flat_map(|&(at, len, step)| (0..len).map(move |i| (at + i * step) % n))
                .collect();
            if sorted {
                ids.sort_unstable();
                ids.dedup();
            }
            ids
        })
    }

    proptest! {
        #![proptest_config(crate::util::proptest_cases(300))]

        /// Whatever the grouping of the ids, the batch edge, the tier and the width: every output
        /// is the doc's scalar score and error, or `(i64::MIN, 0)` if that score is below the
        /// cutoff. Scores fit `i32`, as `EpilogueWidth::I32` requires.
        #[test]
        fn a_gather_scores_each_id_alone(
            ids in id_stream(),
            from in 0.0f64..1.0,
            len in 0.0f64..=1.0,
            n_blocks in prop_oneof![Just(1usize), Just(2), Just(3), Just(5), Just(12), Just(24)],
            seed: u64,
            cut in 0usize..90,
            off in -1i64..=1,
        ) {
            let mut s = seed;
            let mut next = |lo: i64, hi: i64| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(0x1234_5677);
                lo + ((s >> 33) % (hi - lo + 1) as u64) as i64
            };
            let n = TILES * TILE_DOCS;
            let codes: Vec<i8> =
                (0..TILES * n_blocks * TILE_BLOCK_BYTES).map(|_| next(-128, 127) as i8).collect();
            let zps: Vec<i16> = (0..n * n_blocks).map(|_| next(-900, 900) as i16).collect();
            let steps: Vec<u16> = (0..n * n_blocks).map(|_| next(1, 24) as u16).collect();
            let r_l2: Vec<u32> = (0..n).map(|_| next(0, 1 << 31) as u32).collect();
            let d_hat: Vec<u32> = (0..n).map(|_| next(0, 1 << 31) as u32).collect();
            let q: Vec<i8> = (0..n_blocks * 32).map(|_| next(-127, 127) as i8).collect();
            let quads: Vec<i32> = q
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_ne_bytes(c.map(|x| x as u8)))
                .collect();
            prop_assert_eq!(quads.len(), n_blocks * QUADS_PER_BLOCK);
            let scales: Vec<i32> = (0..n_blocks).map(|_| next(1, 7) as i32).collect();
            let q_sums: Vec<i32> =
                q.chunks(32).map(|b| b.iter().map(|&x| i32::from(x)).sum()).collect();
            let sums: Vec<i32> = q_sums.iter().zip(&scales).map(|(a, c)| a * c).collect();
            let bias: Vec<i32> = q_sums.iter().map(|a| 128 * a).collect();
            let (q_l2, q_res) = (next(0, 1 << 20) as u64, next(0, 1 << 20) as u64);
            let (cs, ms) = (n_blocks * TILE_BLOCK_BYTES, n_blocks * TILE_DOCS);

            let base = (from * ids.len() as f64) as usize;
            let count = (len * (ids.len() - base) as f64).ceil() as usize;
            let alone: Vec<(i64, u64)> = ids[base..base + count]
                .iter()
                .map(|&id| {
                    let t = id / TILE_DOCS;
                    let v = score_doc_in_tile_sdot_scalar(
                        n_blocks,
                        &codes[t * cs..(t + 1) * cs],
                        &zps[t * ms..(t + 1) * ms],
                        &steps[t * ms..(t + 1) * ms],
                        id % TILE_DOCS,
                        &q,
                        &scales,
                        &sums,
                        &bias,
                    );
                    (v, q_res * u64::from(d_hat[id]) + q_l2 * u64::from(r_l2[id]))
                })
                .collect();
            prop_assert!(alone.iter().all(|x| i32::try_from(x.0).is_ok()));
            // No cutoff, or one next to a score.
            let thresh = alone.get(cut).map_or(i64::MIN, |x| x.0 + off);
            let want: Vec<(i64, u64)> = alone
                .iter()
                .map(|&x| if x.0 < thresh { (i64::MIN, 0) } else { x })
                .collect();
            for tier in SimdTier::supported() {
                for width in [EpilogueWidth::I32, EpilogueWidth::I64] {
                    let mut out = vec![(7i64, 7u64); count + 3];
                    score_filtered_tracked_opts(
                        tier, width, thresh, &ids, base, count, n_blocks, &codes, &zps, &steps,
                        &r_l2, &d_hat, &q, &quads, &scales, &sums, &bias, q_l2, q_res, &mut out,
                    );
                    prop_assert_eq!(&out[..count], &want[..], "{:?} {:?}", tier, width);
                    prop_assert_eq!(&out[count..], &[(7i64, 7u64); 3][..]);
                }
            }
        }
    }
}
