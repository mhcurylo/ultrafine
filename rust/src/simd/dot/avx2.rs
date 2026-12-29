//! `x86_64` AVX2 `i16` dot products.

/// # Safety
/// The CPU has AVX2 and `a.len() == b.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i16_i16_avx2(a: &[i16], b: &[i16]) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };
    unsafe {
        let n = a.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let min_i32 = _mm256_set1_epi32(i32::MIN);
        let mut ovf = _mm256_setzero_si256();
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(pa.add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(pb.add(i) as *const __m256i);
            let prod = _mm256_madd_epi16(a0, b0);
            // Only (+2^31) overflows signed 32-bit madd_epi16, wrapping uniquely to i32::MIN.
            let eq = _mm256_cmpeq_epi32(prod, min_i32);
            ovf = _mm256_sub_epi32(ovf, eq);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc0 = _mm256_add_epi64(acc0, lo64);
            acc1 = _mm256_add_epi64(acc1, hi64);
            i += 16;
        }

        let acc = _mm256_add_epi64(acc0, acc1);
        let mut tmp = [0i64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        let mut ovf_lanes = [0u32; 8];
        _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
        let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
        let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
        while i < n {
            total += (a[i] as i64) * (b[i] as i64);
            i += 1;
        }
        total
    }
}

/// # Safety
/// The CPU has AVX2 and `doc_le_bytes.len() == q.len() * 2`.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_i16_le_bytes_avx2(q: &[i16], doc_le_bytes: &[u8]) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_si256, _mm256_sub_epi32,
    };
    unsafe {
        let n = q.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let min_i32 = _mm256_set1_epi32(i32::MIN);
        let mut ovf = _mm256_setzero_si256();
        let pq = q.as_ptr();
        let pb = doc_le_bytes.as_ptr();

        while i + 16 <= n {
            let a0 = _mm256_loadu_si256(pq.add(i) as *const __m256i);
            let b0 = _mm256_loadu_si256(pb.add(i * 2) as *const __m256i);
            let prod = _mm256_madd_epi16(a0, b0);
            let eq = _mm256_cmpeq_epi32(prod, min_i32);
            ovf = _mm256_sub_epi32(ovf, eq);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc0 = _mm256_add_epi64(acc0, lo64);
            acc1 = _mm256_add_epi64(acc1, hi64);
            i += 16;
        }

        let acc = _mm256_add_epi64(acc0, acc1);
        let mut tmp = [0i64; 4];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
        let mut ovf_lanes = [0u32; 8];
        _mm256_storeu_si256(ovf_lanes.as_mut_ptr() as *mut __m256i, ovf);
        let ovf_total: i64 = ovf_lanes.iter().map(|&x| x as i64).sum();
        let mut total = tmp[0] + tmp[1] + tmp[2] + tmp[3] + (ovf_total << 32);
        while i < n {
            let v = i16::from_le_bytes([doc_le_bytes[i * 2], doc_le_bytes[i * 2 + 1]]);
            total += (q[i] as i64) * (v as i64);
            i += 1;
        }
        total
    }
}
