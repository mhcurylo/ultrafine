//! Portable scalar reference kernels; the SIMD tiers are tested for equality against these.

use crate::simd::QUADS_PER_BLOCK;
use crate::simd::SUBTILE_BLOCK_BYTES;
use crate::simd::SUBTILE_DOCS;
use crate::simd::TILE_BLOCK_BYTES;
use crate::simd::TILE_DOCS;

/// Portable scalar reference for a 32-element `i16 · u8` dot product.
#[inline]
#[cfg(feature = "__internals")]
pub fn dot_i16_u8_32_scalar(q: &[i16], dq: &[u8]) -> i32 {
    assert!(q.len() >= 32 && dq.len() >= 32);
    let mut acc: i32 = 0;
    for i in 0..32 {
        acc += (q[i] as i32) * (dq[i] as i32);
    }
    acc
}

/// Row-major whole-document reference (`sum_b zp_b * q_sum_b + step_b * (q_b · c_b)`); tests use it
/// to check the UFV3 tile kernels.
#[inline]
#[cfg(feature = "__internals")]
pub fn score_doc_blocks_scalar(
    q_padded: &[i16],
    codes: &[u8],
    zps: &[i16],
    steps: &[u16],
    q_sums: &[i32],
) -> i64 {
    let n_blocks = zps.len();
    assert_eq!(steps.len(), n_blocks);
    assert_eq!(q_sums.len(), n_blocks);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(codes.len(), n_blocks * 32);

    let mut val: i64 = 0;
    for b in 0..n_blocks {
        let off = b * 32;
        let dot_b = dot_i16_u8_32_scalar(&q_padded[off..off + 32], &codes[off..off + 32]);
        val += (zps[b] as i64) * (q_sums[b] as i64) + (steps[b] as i64) * (dot_b as i64);
    }
    val
}

/// Portable scalar exact `i16 · i16 -> i64` dot product.
#[inline]
pub fn dot_i16_i16_scalar(a: &[i16], b: &[i16]) -> i64 {
    assert_eq!(a.len(), b.len());
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i64) * (y as i64);
    }
    acc
}

/// Portable scalar exact `i16 · le_bytes_i16 -> i64` dot product.
#[inline]
pub fn dot_i16_le_bytes_scalar(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    assert_eq!(doc_le_bytes.len(), q.len() * 2);
    let mut acc: i64 = 0;
    for (&x, chunk) in q.iter().zip(doc_le_bytes.as_chunks::<2>().0.iter()) {
        acc += (x as i64) * (i16::from_le_bytes(*chunk) as i64);
    }
    acc
}

/// Portable scalar reference for scoring one 16-doc vertical tile using shifted `i8` codes
/// (`c_s = (c_u8 as i32 - 128) as i8`) and per-block symmetric `i8` query quantization.
///
/// Matches [`score_tile_sdot`] bit-for-bit across the entire valid `i8`/`i16`/`u16` domain
/// provided `bias_128[b] == 128 * sum_{j=0..32} q_i8[b*32 + j]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_tile_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; TILE_DOCS],
) {
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    out.fill(0);
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let qsum = qhat_sums[b] as i64;
        let bias = bias_128[b];
        let qscale = q_scales[b];
        let meta_base = b * TILE_DOCS;
        let code_blk_base = b * TILE_BLOCK_BYTES;

        for lane in 0..TILE_DOCS {
            let sub = lane >> 2;
            let d = lane & 3;
            let sub_base = code_blk_base + sub * SUBTILE_BLOCK_BYTES + d * 4;
            let mut dot_s: i32 = 0;
            for g in 0..QUADS_PER_BLOCK {
                let c_off = sub_base + g * 16;
                let q_off = g * 4;
                for k in 0..4 {
                    dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
                }
            }
            let scaled_dot = (dot_s + bias) * qscale;
            let zp = tile_zps[meta_base + lane] as i64;
            let step = tile_steps[meta_base + lane] as i64;
            out[lane] += zp * qsum + step * (scaled_dot as i64);
        }
    }
}

/// Portable scalar reference for scoring one 4-doc vertical sub-stripe (`sub in 0..4`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_subtile4_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    sub: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
    out: &mut [i64; SUBTILE_DOCS],
) {
    assert!(sub < 4);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    out.fill(0);
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let qsum = qhat_sums[b] as i64;
        let bias = bias_128[b];
        let qscale = q_scales[b];
        let meta_base = b * TILE_DOCS + sub * SUBTILE_DOCS;
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES;

        for d in 0..SUBTILE_DOCS {
            let mut dot_s: i32 = 0;
            for g in 0..QUADS_PER_BLOCK {
                let c_off = sub_base + g * 16 + d * 4;
                let q_off = g * 4;
                for k in 0..4 {
                    dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
                }
            }
            let scaled_dot = (dot_s + bias) * qscale;
            let zp = tile_zps[meta_base + d] as i64;
            let step = tile_steps[meta_base + d] as i64;
            out[d] += zp * qsum + step * (scaled_dot as i64);
        }
    }
}

/// Portable scalar reference for scoring a single document `(lane in 0..16)` inside a tile
/// using `q_i8` (touches only its 128-byte sub-stripe per block).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn score_doc_in_tile_sdot_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_i8: &[i8],
    q_scales: &[i32],
    qhat_sums: &[i32],
    bias_128: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_i8.len(), n_blocks * 32);
    assert_eq!(q_scales.len(), n_blocks);
    assert_eq!(qhat_sums.len(), n_blocks);
    assert_eq!(bias_128.len(), n_blocks);

    let sub = lane >> 2;
    let d = lane & 3;
    let mut acc: i64 = 0;
    for b in 0..n_blocks {
        let q_blk = &q_i8[b * 32..(b + 1) * 32];
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + d * 4;
        let mut dot_s: i32 = 0;
        for g in 0..QUADS_PER_BLOCK {
            let c_off = sub_base + g * 16;
            let q_off = g * 4;
            for k in 0..4 {
                dot_s += (q_blk[q_off + k] as i32) * (tile_codes[c_off + k] as i32);
            }
        }
        let scaled_dot = (dot_s + bias_128[b]) * q_scales[b];
        let meta_idx = b * TILE_DOCS + lane;
        acc += (tile_zps[meta_idx] as i64) * (qhat_sums[b] as i64)
            + (tile_steps[meta_idx] as i64) * (scaled_dot as i64);
    }
    acc
}

/// Portable scalar reference for exact-`q_i16` single-document scoring inside a vertical tile
/// (recovers `c_u8 = (c_s as u8) ^ 0x80` for Stage-1.5 exact-query refinement).
#[inline]
pub fn score_doc_in_tile_i16_scalar(
    n_blocks: usize,
    tile_codes: &[i8],
    tile_zps: &[i16],
    tile_steps: &[u16],
    lane: usize,
    q_padded: &[i16],
    q_sums: &[i32],
) -> i64 {
    assert!(lane < TILE_DOCS);
    assert!(tile_codes.len() >= n_blocks * TILE_BLOCK_BYTES);
    assert!(tile_zps.len() >= n_blocks * TILE_DOCS);
    assert!(tile_steps.len() >= n_blocks * TILE_DOCS);
    assert_eq!(q_padded.len(), n_blocks * 32);
    assert_eq!(q_sums.len(), n_blocks);

    let sub = lane >> 2;
    let d = lane & 3;
    let mut val: i64 = 0;
    for b in 0..n_blocks {
        let q_blk = &q_padded[b * 32..(b + 1) * 32];
        let sub_base = b * TILE_BLOCK_BYTES + sub * SUBTILE_BLOCK_BYTES + d * 4;
        let mut dot_b: i32 = 0;
        for g in 0..QUADS_PER_BLOCK {
            let c_off = sub_base + g * 16;
            let q_off = g * 4;
            for k in 0..4 {
                let c_u8 = (tile_codes[c_off + k] as u8) ^ 0x80;
                dot_b += (q_blk[q_off + k] as i32) * (c_u8 as i32);
            }
        }
        let meta_idx = b * TILE_DOCS + lane;
        val += (tile_zps[meta_idx] as i64) * (q_sums[b] as i64)
            + (tile_steps[meta_idx] as i64) * (dot_b as i64);
    }
    val
}
