//! `aarch64` NEON `i16` dot products.

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn dot_i16_i16_neon(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::aarch64::{
        vaddq_s64, vaddvq_s64, vdupq_n_s64, vget_low_s16, vld1q_s16, vmull_high_s16, vmull_s16,
        vpadalq_s32,
    };
    assert_eq!(a.len(), b.len());
    // SAFETY: NEON is mandatory on aarch64, `a` and `b` have length `n`, and every `vld1q_s16`
    // reads 8 elements within `i + 32 <= n` or `i + 16 <= n`.
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut acc2 = vdupq_n_s64(0);
        let mut acc3 = vdupq_n_s64(0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 32 <= n {
            let a0 = vld1q_s16(pa.add(i));
            let b0 = vld1q_s16(pb.add(i));
            let a1 = vld1q_s16(pa.add(i + 8));
            let b1 = vld1q_s16(pb.add(i + 8));
            let a2 = vld1q_s16(pa.add(i + 16));
            let b2 = vld1q_s16(pb.add(i + 16));
            let a3 = vld1q_s16(pa.add(i + 24));
            let b3 = vld1q_s16(pb.add(i + 24));

            let p0_lo = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
            let p0_hi = vmull_high_s16(a0, b0);
            let p1_lo = vmull_s16(vget_low_s16(a1), vget_low_s16(b1));
            let p1_hi = vmull_high_s16(a1, b1);
            let p2_lo = vmull_s16(vget_low_s16(a2), vget_low_s16(b2));
            let p2_hi = vmull_high_s16(a2, b2);
            let p3_lo = vmull_s16(vget_low_s16(a3), vget_low_s16(b3));
            let p3_hi = vmull_high_s16(a3, b3);

            acc0 = vpadalq_s32(acc0, p0_lo);
            acc1 = vpadalq_s32(acc1, p0_hi);
            acc2 = vpadalq_s32(acc2, p1_lo);
            acc3 = vpadalq_s32(acc3, p1_hi);
            acc0 = vpadalq_s32(acc0, p2_lo);
            acc1 = vpadalq_s32(acc1, p2_hi);
            acc2 = vpadalq_s32(acc2, p3_lo);
            acc3 = vpadalq_s32(acc3, p3_hi);

            i += 32;
        }

        while i + 16 <= n {
            let a0 = vld1q_s16(pa.add(i));
            let b0 = vld1q_s16(pb.add(i));
            let a1 = vld1q_s16(pa.add(i + 8));
            let b1 = vld1q_s16(pb.add(i + 8));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

            i += 16;
        }

        let sum01 = vaddq_s64(acc0, acc1);
        let sum23 = vaddq_s64(acc2, acc3);
        let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
pub(super) fn dot_i16_le_bytes_neon(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::aarch64::{
        vaddq_s64, vaddvq_s64, vdupq_n_s64, vget_low_s16, vld1q_s16, vld1q_u8, vmull_high_s16,
        vmull_s16, vpadalq_s32, vreinterpretq_s16_u8,
    };
    assert_eq!(doc_le_bytes.len(), q.len() * 2);
    // SAFETY: NEON is mandatory on aarch64, `doc_le_bytes` has `2 * n` little-endian bytes, and
    // every load stays within `i + 32 <= n` or `i + 16 <= n`.
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut acc2 = vdupq_n_s64(0);
        let mut acc3 = vdupq_n_s64(0);
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 32 <= n {
            let a0 = vld1q_s16(pq.add(i));
            let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
            let a1 = vld1q_s16(pq.add(i + 8));
            let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));
            let a2 = vld1q_s16(pq.add(i + 16));
            let b2 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 16) * 2)));
            let a3 = vld1q_s16(pq.add(i + 24));
            let b3 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 24) * 2)));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));
            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a2), vget_low_s16(b2)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a2, b2));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a3), vget_low_s16(b3)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a3, b3));

            i += 32;
        }

        while i + 16 <= n {
            let a0 = vld1q_s16(pq.add(i));
            let b0 = vreinterpretq_s16_u8(vld1q_u8(pb.add(i * 2)));
            let a1 = vld1q_s16(pq.add(i + 8));
            let b1 = vreinterpretq_s16_u8(vld1q_u8(pb.add((i + 8) * 2)));

            acc0 = vpadalq_s32(acc0, vmull_s16(vget_low_s16(a0), vget_low_s16(b0)));
            acc1 = vpadalq_s32(acc1, vmull_high_s16(a0, b0));
            acc2 = vpadalq_s32(acc2, vmull_s16(vget_low_s16(a1), vget_low_s16(b1)));
            acc3 = vpadalq_s32(acc3, vmull_high_s16(a1, b1));

            i += 16;
        }

        let sum01 = vaddq_s64(acc0, acc1);
        let sum23 = vaddq_s64(acc2, acc3);
        let mut total = vaddvq_s64(vaddq_s64(sum01, sum23));
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}
