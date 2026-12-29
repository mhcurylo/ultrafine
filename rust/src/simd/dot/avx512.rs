//! `x86_64` AVX-512 `i16` dot products.

/// # Safety
/// The CPU has AVX-512 F and BW, and `a.len() == b.len()`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_i16_avx512(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask,
        _mm512_cvtepi32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_reduce_add_epi64, _mm512_set1_epi32, _mm512_setzero_si512,
    };
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let min_i32 = _mm512_set1_epi32(i32::MIN);
        let mut ovf_count: i64 = 0;
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 32 <= n {
            let a0 = _mm512_loadu_si512(pa.add(i) as *const __m512i);
            let b0 = _mm512_loadu_si512(pb.add(i) as *const __m512i);
            // Note: a_k*b_k + a_{k+1}*b_{k+1} overflows i32 iff both pairs are (-32768, -32768),
            // wrapping +2^31 uniquely to i32::MIN. Counting i32::MIN lanes restores exact i64.
            let prod = _mm512_madd_epi16(a0, b0);
            ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
            let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
            let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
            acc0 = _mm512_add_epi64(acc0, lo64);
            acc1 = _mm512_add_epi64(acc1, hi64);
            i += 32;
        }

        let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

/// # Safety
/// The CPU has AVX-512 F and BW, and `doc_le_bytes.len() == q.len() * 2`.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn dot_i16_le_bytes_avx512(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cmpeq_epi32_mask,
        _mm512_cvtepi32_epi64, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_madd_epi16,
        _mm512_reduce_add_epi64, _mm512_set1_epi32, _mm512_setzero_si512,
    };
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let min_i32 = _mm512_set1_epi32(i32::MIN);
        let mut ovf_count: i64 = 0;
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 32 <= n {
            let a0 = _mm512_loadu_si512(pq.add(i) as *const __m512i);
            let b0 = _mm512_loadu_si512(pb.add(i * 2) as *const __m512i);
            let prod = _mm512_madd_epi16(a0, b0);
            ovf_count += _mm512_cmpeq_epi32_mask(prod, min_i32).count_ones() as i64;
            let lo64 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(prod));
            let hi64 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(prod, 1));
            acc0 = _mm512_add_epi64(acc0, lo64);
            acc1 = _mm512_add_epi64(acc1, hi64);
            i += 32;
        }

        let mut total = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) + (ovf_count << 32);
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}
