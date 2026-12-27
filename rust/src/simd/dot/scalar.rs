//! Portable scalar reference kernels; the SIMD tiers are tested for equality against these.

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
