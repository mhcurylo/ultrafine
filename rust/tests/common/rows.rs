//! Quantized rows and queries for kernel tests, with a reference that reads them block by block.

use ultrafine_vec::simd::SimdTier;
use ultrafine_vec::simd::rows::{
    GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, RowCodes, RowQuery, code_offset, zp_offset,
};

pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() as i64).rem_euclid(hi - lo + 1)
    }
}

/// Docs in block order, and the same docs in row order.
pub struct Rows {
    pub n_blocks: usize,
    /// `[doc][block]`: codes, zero point, step.
    pub blocks: Vec<Vec<([u8; 32], i16, u16)>>,
    /// Row codes from byte `at` on.
    codes: Vec<u8>,
    at: usize,
    metas: Vec<i16>,
    pub r_l2: Vec<u32>,
    pub d_hat_l2: Vec<u32>,
}

impl Rows {
    pub fn new(blocks: Vec<Vec<([u8; 32], i16, u16)>>, r_l2: Vec<u32>, d_hat_l2: Vec<u32>) -> Self {
        let n_blocks = blocks[0].len();
        let ng = n_blocks.div_ceil(GROUP_BLOCKS);
        let mut codes = vec![0; blocks.len() * ng * GROUP_CODES + 64];
        let at = codes.as_ptr().align_offset(64);
        let mut metas = vec![0; blocks.len() * ng * GROUP_METAS];
        for (d, doc) in blocks.iter().enumerate() {
            for (b, (c, zp, step)) in doc.iter().enumerate() {
                for (i, &c) in c.iter().enumerate() {
                    codes[at + d * ng * GROUP_CODES + code_offset(b, i)] = c;
                }
                let m = d * ng * GROUP_METAS + zp_offset(b);
                metas[m] = *zp;
                metas[m + GROUP_BLOCKS] = *step as i16;
            }
        }
        Self {
            n_blocks,
            blocks,
            codes,
            at,
            metas,
            r_l2,
            d_hat_l2,
        }
    }

    /// The same rows, with codes that start one byte past a 64-byte boundary.
    pub fn unaligned(mut self) -> Self {
        let mut codes = vec![0; self.codes_len() + 65];
        let at = codes.as_ptr().align_offset(64) + 1;
        codes[at..at + self.codes_len()]
            .copy_from_slice(&self.codes[self.at..][..self.codes_len()]);
        (self.codes, self.at) = (codes, at);
        self
    }

    /// Any values the arrays can hold.
    pub fn random(rng: &mut Lcg, n: usize, n_blocks: usize) -> Self {
        let block = |rng: &mut Lcg| {
            (
                std::array::from_fn(|_| rng.range(0, 255) as u8),
                rng.range(-32768, 32767) as i16,
                rng.range(0, 65535) as u16,
            )
        };
        let blocks = (0..n)
            .map(|_| (0..n_blocks).map(|_| block(rng)).collect())
            .collect();
        let norms = |rng: &mut Lcg| {
            (0..n)
                .map(|_| rng.range(0, 1 << 20) as u32)
                .collect::<Vec<_>>()
        };
        let (r, d) = (norms(rng), norms(rng));
        Self::new(blocks, r, d)
    }

    pub fn view(&self) -> RowCodes<'_> {
        let (codes, metas) = self.cells();
        RowCodes::new(self.n_blocks, codes, metas, &self.r_l2, &self.d_hat_l2)
    }

    /// Row codes and metadata.
    pub fn cells(&self) -> (&[u8], &[i16]) {
        (&self.codes[self.at..][..self.codes_len()], &self.metas)
    }

    fn codes_len(&self) -> usize {
        self.metas.len() / GROUP_METAS * GROUP_CODES
    }
}

/// Codes and scale per block, and the same query in row order.
pub struct Query {
    pub blocks: Vec<([i8; 32], i32)>,
    pub row: RowQuery,
}

impl Query {
    pub fn new(blocks: Vec<([i8; 32], i32)>, q_l2: u64, q_res_l2: u64) -> Self {
        let mut row = RowQuery::zeroed(blocks.len());
        for (b, (codes, scale)) in blocks.iter().enumerate() {
            row.set_block(b, codes, *scale);
        }
        (row.q_l2, row.q_res_l2) = (q_l2, q_res_l2);
        Self { blocks, row }
    }

    pub fn random(rng: &mut Lcg, n_blocks: usize) -> Self {
        let blocks = (0..n_blocks)
            .map(|_| {
                let codes = std::array::from_fn(|_| rng.range(-128, 127) as i8);
                (codes, rng.range(1, 259) as i32)
            })
            .collect();
        let (l2, res) = (rng.range(0, 1 << 22), rng.range(0, 1 << 22));
        Self::new(blocks, l2 as u64, res as u64)
    }

    /// The exact `(centre, error bound)` of every doc.
    pub fn scores(&self, rows: &Rows) -> Vec<(i64, u64)> {
        (0..rows.blocks.len())
            .map(|d| self.score(rows, d))
            .collect()
    }

    fn score(&self, rows: &Rows, d: usize) -> (i64, u64) {
        let v = rows.blocks[d]
            .iter()
            .zip(&self.blocks)
            .map(|((codes, zp, step), (q, scale))| {
                let dot: i64 = codes
                    .iter()
                    .zip(q)
                    .map(|(&c, &q)| i64::from(c) * i64::from(q))
                    .sum();
                let sum: i64 = q.iter().map(|&q| i64::from(q)).sum();
                i64::from(*scale) * (i64::from(*step) * dot + i64::from(*zp) * sum)
            })
            .sum();
        let e = self.row.q_res_l2 * u64::from(rows.d_hat_l2[d])
            + self.row.q_l2 * u64::from(rows.r_l2[d]);
        (v, e)
    }
}

/// Whether a tier of this CPU has a batch kernel that accumulates in `i32`.
pub fn has_i32_batch() -> bool {
    SimdTier::supported().iter().any(|t| {
        let t = format!("{t:?}");
        ["Vnni", "Dotprod", "I8mm"].iter().any(|k| t.contains(k))
    })
}
