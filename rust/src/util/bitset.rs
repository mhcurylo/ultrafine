//! Copy-on-write chunked bitset: a clone shares every chunk, and a write copies only the
//! 4096-bit chunk it touches (`Arc::make_mut`). A store snapshot clones it in `O(len / 4096)`.

use std::sync::Arc;

/// `u64` words per chunk.
const CHUNK_WORDS: usize = 64;
/// Bits per chunk.
pub(crate) const CHUNK_BITS: usize = CHUNK_WORDS * 64;

#[derive(Clone, Default, Debug)]
pub(crate) struct ChunkedBitset {
    chunks: Vec<Arc<[u64; CHUNK_WORDS]>>,
    len: usize,
    ones: usize,
}

impl ChunkedBitset {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_bools(bits: &[bool]) -> Self {
        let mut s = Self::new();
        s.reserve(bits.len());
        for &b in bits {
            s.push(b);
        }
        s
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// `len` bits from little-endian words (bit `i` of word `i / 64`); bits past `len` must be 0.
    #[must_use]
    pub(crate) fn from_words(words: &[u64], len: usize) -> Self {
        debug_assert_eq!(words.len(), len.div_ceil(64));
        let chunks = words
            .chunks(CHUNK_WORDS)
            .map(|c| {
                let mut a = [0u64; CHUNK_WORDS];
                a[..c.len()].copy_from_slice(c);
                Arc::new(a)
            })
            .collect();
        let ones = words.iter().map(|w| w.count_ones() as usize).sum();
        Self { chunks, len, ones }
    }

    /// The bits as `len.div_ceil(64)` little-endian words.
    #[must_use]
    pub(crate) fn words(&self) -> Vec<u64> {
        let n = self.len.div_ceil(64);
        self.chunks
            .iter()
            .flat_map(|c| c.iter().copied())
            .take(n)
            .collect()
    }

    /// Number of set bits.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn count_ones(&self) -> usize {
        self.ones
    }

    pub(crate) fn reserve(&mut self, add: usize) {
        let need = (self.len + add).div_ceil(CHUNK_BITS);
        self.chunks.reserve(need.saturating_sub(self.chunks.len()));
    }

    /// Bit `i` (`i < len`).
    #[inline]
    #[must_use]
    pub(crate) fn get(&self, i: usize) -> bool {
        debug_assert!(i < self.len);
        let w = self.chunks[i / CHUNK_BITS][(i % CHUNK_BITS) / 64];
        (w >> (i % 64)) & 1 == 1
    }

    /// Set bit `i` (`i < len`) to `v`, copying its chunk if a clone shares it.
    pub(crate) fn set(&mut self, i: usize, v: bool) {
        debug_assert!(i < self.len);
        if self.get(i) == v {
            return;
        }
        let w = &mut Arc::make_mut(&mut self.chunks[i / CHUNK_BITS])[(i % CHUNK_BITS) / 64];
        *w ^= 1 << (i % 64);
        if v {
            self.ones += 1;
        } else {
            self.ones -= 1;
        }
    }

    pub(crate) fn push(&mut self, v: bool) {
        if self.len.is_multiple_of(CHUNK_BITS) {
            self.chunks.push(Arc::new([0; CHUNK_WORDS]));
        }
        self.len += 1;
        if v {
            self.set(self.len - 1, true);
        }
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::new();
    }

    /// Bits `pos..pos + count` (`count <= 128`, within `len`) packed in the low `count` bits of a
    /// `u128` (upper bits zero).
    #[inline]
    pub(crate) fn copy_bits_128(&self, pos: usize, count: usize) -> u128 {
        debug_assert!(count <= 128 && pos + count <= self.len);
        let mut out = 0u128;
        let mut i = pos;
        let mut shift = 0usize;
        while shift < count {
            let w = self.chunks[i / CHUNK_BITS][(i % CHUNK_BITS) / 64] >> (i % 64);
            let take = (64 - i % 64).min(count - shift);
            let mask = if take == 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            out |= u128::from(w & mask) << shift;
            i += take;
            shift += take;
        }
        out
    }

    /// Set bits among `range` (within `len`).
    #[must_use]
    pub(crate) fn count_ones_range(&self, range: std::ops::Range<usize>) -> usize {
        if range.start == 0 && range.end == self.len {
            return self.ones;
        }
        let mut n = 0usize;
        let mut i = range.start;
        while i < range.end {
            let take = (64 - i % 64).min(range.end - i);
            let w = self.chunks[i / CHUNK_BITS][(i % CHUNK_BITS) / 64] >> (i % 64);
            let m = if take == 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            n += (w & m).count_ones() as usize;
            i += take;
        }
        n
    }

    /// Every bit, ascending.
    pub(crate) fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        (0..self.len).map(|i| self.get(i))
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn to_bools(&self) -> Vec<bool> {
        self.iter().collect()
    }
}

impl PartialEq for ChunkedBitset {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_copy_only_the_touched_chunk() {
        let bools: Vec<bool> = (0..10_000).map(|i| i % 7 == 0).collect();
        let a = ChunkedBitset::from_bools(&bools);
        assert_eq!(a.len(), 10_000);
        assert_eq!(a.count_ones(), bools.iter().filter(|&&b| b).count());
        assert_eq!(a.to_bools(), bools);
        let mut b = a.clone();
        b.set(5000, true);
        b.set(0, false);
        b.set(0, false);
        assert!(!a.get(5000) && b.get(5000));
        assert!(a.get(0) && !b.get(0));
        assert_eq!(b.count_ones(), a.count_ones());
        assert!(Arc::ptr_eq(&a.chunks[2], &b.chunks[2]));
        assert!(!Arc::ptr_eq(&a.chunks[1], &b.chunks[1]));
        let bits = b.copy_bits_128(4995, 9);
        let w: [bool; 9] = std::array::from_fn(|j| (bits >> j) & 1 == 1);
        assert_eq!(
            w,
            [false, false, false, true, false, true, false, false, false]
        );
        // Crosses both a 64-bit word boundary and a 4096-bit chunk boundary.
        let cross = b.copy_bits_128(4080, 128);
        for j in 0..128 {
            assert_eq!((cross >> j) & 1 == 1, b.get(4080 + j));
        }
        assert_eq!(
            b.count_ones_range(4990..5010),
            b.iter().skip(4990).take(20).filter(|&x| x).count()
        );
        assert_eq!(b.count_ones_range(0..b.len()), b.count_ones());
        assert_eq!(
            b.count_ones_range(64..200),
            (64..200).filter(|&i| b.get(i)).count()
        );
        assert_ne!(a, b);
        let mut c = b.clone();
        c.clear();
        assert_eq!(c.len(), 0);
        assert_eq!(c, ChunkedBitset::new());
    }
}
