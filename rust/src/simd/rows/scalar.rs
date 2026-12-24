//! Portable kernels.

use super::{
    BLOCK_SIZE, GROUP_BLOCKS, GROUP_CODES, GROUP_METAS, HALF, RowCodes, RowQuery, SCALE_AT, SUM_AT,
};
use super::{code_offset, zp_offset};

fn value(rows: &RowCodes<'_>, q: &RowQuery, id: usize) -> i64 {
    let (nc, nm) = (rows.n_groups * GROUP_CODES, rows.n_groups * GROUP_METAS);
    let codes = rows.codes[id * nc..][..nc].as_chunks::<GROUP_CODES>().0;
    let metas = rows.metas[id * nm..][..nm].as_chunks::<GROUP_METAS>().0;
    let mut v = 0i64;
    for ((c, m), q) in codes.iter().zip(metas).zip(q.groups()) {
        for k in 0..GROUP_BLOCKS {
            let mut dot = 0i32;
            for h in 0..2 {
                let at = h * (GROUP_CODES / 2) + k * HALF;
                for (&c, &q) in c[at..at + HALF].iter().zip(&q.codes[at..at + HALF]) {
                    dot += i32::from(c) * i32::from(q);
                }
            }
            let step = i64::from(m[k + GROUP_BLOCKS] as u16);
            v += i64::from(dot * q.scales[SCALE_AT[k]]) * step
                + i64::from(m[k]) * i64::from(q.scaled_sums[SUM_AT[k]]);
        }
    }
    v
}

pub(super) fn values(rows: &RowCodes<'_>, q: &RowQuery, start: usize, out: &mut [i64]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = value(rows, q, start + i);
    }
}

pub(super) fn gather_values(rows: &RowCodes<'_>, q: &RowQuery, ids: &[usize], out: &mut [i64]) {
    for (o, &id) in out.iter_mut().zip(ids) {
        *o = value(rows, q, id);
    }
}

pub(super) fn value_i16(rows: &RowCodes<'_>, id: usize, q: &[i16], q_sums: &[i32]) -> i64 {
    let codes = &rows.codes[id * rows.n_groups * GROUP_CODES..];
    let metas = &rows.metas[id * rows.n_groups * GROUP_METAS..];
    q.as_chunks::<BLOCK_SIZE>()
        .0
        .iter()
        .zip(q_sums)
        .enumerate()
        .map(|(b, (q, &sum))| {
            // `32 * 255 * 32768 < 2^31`.
            let dot: i32 = q
                .iter()
                .enumerate()
                .map(|(i, &q)| i32::from(codes[code_offset(b, i)]) * i32::from(q))
                .sum();
            let m = zp_offset(b);
            i64::from(metas[m]) * i64::from(sum)
                + i64::from(metas[m + GROUP_BLOCKS] as u16) * i64::from(dot)
        })
        .sum()
}
