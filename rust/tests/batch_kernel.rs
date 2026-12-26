//! Row kernels of every tier against a reference that reads the rows block by block: single
//! queries, id lists, batches and the `i16` query, and that none of them allocates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use ultrafine_vec::simd::rows::{
    BatchBufs, Docs, EpilogueWidth, MAX_BATCH_Q, MAX_DOCS, RowBatch, RowCodes, tile_tops,
};
use ultrafine_vec::simd::{SimdTier, TILE_DOCS};

#[path = "common/rows.rs"]
mod rows;
use rows::{Lcg, Query, Rows};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn no_allocs<T>(what: &str, f: impl FnOnce() -> T) -> T {
    THREAD_ALLOCS.with(|c| c.set(0));
    let r = f();
    assert_eq!(THREAD_ALLOCS.with(Cell::get), 0, "{what} allocated");
    r
}

/// Whole groups, a padded last group, and more groups than a query holds inline.
const BLOCKS: [usize; 7] = [1, 3, 4, 7, 24, 48, 65];

/// Largest norm that lets a batch of these queries accumulate in `i32`, and one that does not.
const MAX_NORMS: [u32; 2] = [0, u32::MAX];

#[test]
fn single_query_kernels_equal_the_reference() {
    let mut rng = Lcg(7);
    for n_blocks in BLOCKS {
        let n = 2 * MAX_DOCS + 9;
        let rows = Rows::random(&mut rng, n, n_blocks);
        let rows = if n_blocks % 2 == 1 {
            rows.unaligned()
        } else {
            rows
        };
        let q = Query::random(&mut rng, n_blocks);
        let want = q.scores(&rows);
        let ids: Vec<usize> = (0..n + 40)
            .map(|_| rng.range(0, n as i64 - 1) as usize)
            .collect();
        // Consecutive docs, and a list that only starts and ends like them.
        let run: Vec<usize> = (3..n).collect();
        let mut near_run = run.clone();
        near_run.swap(5, 9);
        // Drops about half of the docs.
        let mut sorted: Vec<i64> = want.iter().map(|w| w.0).collect();
        sorted.sort_unstable();
        let v_skip = sorted[n / 2];
        for tier in SimdTier::supported() {
            for (start, len) in [(0, n), (5, 1), (n - 6, 6), (n, 0), (3, MAX_DOCS + 1)] {
                let mut got = vec![(0, 0); len];
                no_allocs("score", || rows.view().score(tier, &q.row, start, &mut got));
                assert_eq!(got, want[start..start + len], "{tier:?} {n_blocks} {start}");
                let mut vals = vec![0; len];
                rows.view().values(tier, &q.row, start, &mut vals);
                assert!(
                    vals.iter().eq(got.iter().map(|g| &g.0)),
                    "{tier:?} {n_blocks}"
                );
            }
            for list in [&run, &near_run] {
                for len in [31, 32, 100, list.len()] {
                    let mut got = vec![(0, 0); len];
                    rows.view()
                        .score_ids(tier, &q.row, i64::MIN, list, &mut got);
                    let all: Vec<_> = list[..len].iter().map(|&d| want[d]).collect();
                    assert_eq!(got, all, "{tier:?} {n_blocks} {len}");
                }
            }
            for len in [0, 1, 7, n, ids.len()] {
                let mut got = vec![(0, 0); len];
                no_allocs("score_ids", || {
                    rows.view()
                        .score_ids(tier, &q.row, i64::MIN, &ids, &mut got);
                });
                let all: Vec<_> = ids[..len].iter().map(|&d| want[d]).collect();
                assert_eq!(got, all, "{tier:?} {n_blocks} {len}");
                rows.view()
                    .score_ids(tier, &q.row, v_skip, &ids[..len], &mut got);
                let kept = |w: (i64, u64)| if w.0 < v_skip { (i64::MIN, 0) } else { w };
                assert!(
                    got.iter()
                        .eq(all.iter().map(|&w| kept(w)).collect::<Vec<_>>().iter())
                );
            }
        }
    }
}

/// With `i32` accumulation a score outside `[-2^31, 2^31)` is off by a multiple of `2^32`.
#[test]
fn batch_kernels_equal_the_reference() {
    let mut rng = Lcg(11);
    let mut wrapped = 0;
    for n_blocks in BLOCKS {
        let n = 200;
        let rows = Rows::random(&mut rng, n, n_blocks);
        let qs: Vec<Query> = (0..MAX_BATCH_Q)
            .map(|_| Query::random(&mut rng, n_blocks))
            .collect();
        let want: Vec<_> = qs.iter().map(|q| q.scores(&rows)).collect();
        let ids: Vec<usize> = (0..n)
            .map(|_| rng.range(0, n as i64 - 1) as usize)
            .collect();
        let mut run: Vec<usize> = (0..n).collect();
        run.swap(150, 151);
        let mut bufs = BatchBufs::new();
        for tier in SimdTier::supported() {
            for (nq, max_norm) in (0..=MAX_BATCH_Q).flat_map(|q| MAX_NORMS.map(|m| (q, m))) {
                let batch = RowBatch::new(tier, qs[..nq].iter().map(|q| &q.row), max_norm);
                assert_eq!((batch.len(), batch.is_empty()), (nq, nq == 0));
                for count in [0, 1, 3, 4, 71, MAX_DOCS] {
                    for start in [0, 2, n - count] {
                        for docs in [
                            Docs::From(start),
                            Docs::Ids(&ids[start..]),
                            Docs::Ids(&run[start..]),
                        ] {
                            let got = no_allocs("RowBatch::score", || {
                                batch.score(&rows.view(), docs, count, &mut bufs)
                            });
                            assert_eq!(got.len(), nq);
                            let mut centres = BatchBufs::new();
                            let (vals, tops) = no_allocs("RowBatch::values", || {
                                batch.values(&rows.view(), docs, count, &mut centres)
                            });
                            assert_eq!((vals.len(), tops.len()), (nq, nq));
                            for (vals, tops) in vals.iter().zip(tops) {
                                let want = tile_tops(tier, &vals[..count]);
                                let n = count.div_ceil(TILE_DOCS);
                                assert_eq!(tops[..n], want[..n], "{tier:?} {nq} {count}");
                            }
                            for (vals, got) in vals.iter().zip(got) {
                                let got = got[..count].iter().map(|g| &g.0);
                                assert!(vals[..count].iter().eq(got), "{tier:?} {nq}");
                            }
                            for (want, got) in want.iter().zip(got) {
                                for (j, &(v, e)) in got[..count].iter().enumerate() {
                                    let d = match docs {
                                        Docs::From(s) => s + j,
                                        Docs::Ids(ids) => ids[j],
                                    };
                                    let want = want[d];
                                    let same =
                                        v == want.0 || max_norm == 0 && v as i32 == want.0 as i32;
                                    wrapped += usize::from(v != want.0);
                                    assert!(same && e == want.1, "{tier:?} {nq} {max_norm} {d}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(wrapped > 0, rows::has_i32_batch());
}

#[test]
fn tile_tops_are_the_largest_centres() {
    let mut rng = Lcg(19);
    let vals: Vec<i64> = (0..MAX_DOCS)
        .map(|_| rng.next() as i64 - (1 << 30))
        .collect();
    for tier in SimdTier::supported() {
        for n in [0, 1, 15, 16, 17, 100, MAX_DOCS] {
            let tops = no_allocs("tile_tops", || tile_tops(tier, &vals[..n]));
            for (t, &top) in tops.iter().enumerate() {
                let tile = vals[..n].iter().skip(t * TILE_DOCS).take(TILE_DOCS);
                assert_eq!(
                    top,
                    tile.fold(i64::MIN, |m, &v| m.max(v)),
                    "{tier:?} {n} {t}"
                );
            }
        }
    }
}

#[test]
fn i16_query_kernel_equals_the_reference() {
    let mut rng = Lcg(13);
    for n_blocks in BLOCKS {
        let rows = Rows::random(&mut rng, 5, n_blocks);
        for extreme in [false, true] {
            let q: Vec<i16> = (0..n_blocks * 32)
                .map(|_| {
                    if extreme {
                        i16::MIN
                    } else {
                        rng.range(-32768, 32767) as i16
                    }
                })
                .collect();
            let sums: Vec<i32> = q
                .chunks(32)
                .map(|b| b.iter().map(|&x| i32::from(x)).sum())
                .collect();
            for (d, doc) in rows.blocks.iter().enumerate() {
                let want: i64 = doc
                    .iter()
                    .zip(q.chunks(32))
                    .flat_map(|((codes, zp, step), q)| {
                        codes.iter().zip(q).map(|(&c, &q)| {
                            (i64::from(*zp) + i64::from(*step) * i64::from(c)) * i64::from(q)
                        })
                    })
                    .sum();
                for tier in SimdTier::supported() {
                    let got = no_allocs("value_i16", || rows.view().value_i16(tier, d, &q, &sums));
                    assert_eq!(got, want, "{tier:?} {n_blocks} {extreme}");
                }
            }
        }
    }
}

#[test]
fn epilogue_width_is_i32_exactly_when_the_score_bound_fits() {
    let of = EpilogueWidth::for_query;
    // (2^15 + 2^15) * 2^15 = 2^31 is the first bound that does not fit.
    assert_eq!(of(1 << 15, 1 << 15, (1 << 15) - 1), EpilogueWidth::I32);
    assert_eq!(of(1 << 15, 1 << 15, 1 << 15), EpilogueWidth::I64);
    // Either norm alone can cross the bound.
    assert_eq!(of(32767, 300, 32900), EpilogueWidth::I32);
    assert_eq!(of(1 << 17, 0, 32900), EpilogueWidth::I64);
    assert_eq!(of(0, 1 << 17, 32900), EpilogueWidth::I64);
    // No overflow at the ends of the types.
    assert_eq!(of(u64::MAX, u64::MAX, u32::MAX), EpilogueWidth::I64);
}

#[test]
fn kernels_reject_out_of_range_inputs_on_every_tier() {
    fn panics<T>(what: &str, f: impl FnOnce() -> T) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f();
        }));
        assert!(r.is_err(), "{what} accepted");
    }
    let mut rng = Lcg(17);
    let rows = Rows::random(&mut rng, 20, 5);
    let v = rows.view();
    let (q, other) = (Query::random(&mut rng, 5), Query::random(&mut rng, 9));
    let (codes, metas, norms) = (vec![0u8; 512], vec![0i16; 32], vec![0u32; 2]);
    for (n, len) in [(0, 0), (1, 256), (2, 512)] {
        let v = RowCodes::new(5, &codes[..len], &metas[..n * 16], &norms[..n], &norms[..n]);
        assert_eq!((v.len(), v.is_empty()), (n, n == 0));
    }
    panics("short codes", || {
        RowCodes::new(5, &codes[1..], &metas, &norms, &norms)
    });
    panics("short metas", || {
        RowCodes::new(5, &codes, &metas[1..], &norms, &norms)
    });
    panics("short r_l2", || {
        RowCodes::new(5, &codes, &metas, &norms[1..], &norms)
    });
    panics("short d_hat_l2", || {
        RowCodes::new(5, &codes, &metas, &norms, &norms[1..])
    });
    panics("no blocks", || RowCodes::new(0, &[], &[], &norms, &norms));
    let mut bufs = BatchBufs::new();
    let many = [&q.row; MAX_BATCH_Q + 1];
    let q16 = vec![1i16; 5 * 32];
    for tier in SimdTier::supported() {
        let mut out = [(0, 0); 2];
        panics("range past the end", || v.score(tier, &q.row, 19, &mut out));
        panics("start past the end", || {
            v.score(tier, &q.row, usize::MAX, &mut out)
        });
        panics("id past the end", || {
            v.score_ids(tier, &q.row, i64::MIN, &[3, 20], &mut out)
        });
        panics("too few ids", || {
            v.score_ids(tier, &q.row, i64::MIN, &[3], &mut out)
        });
        panics("query of other rows", || {
            v.score(tier, &other.row, 0, &mut out)
        });
        panics("i16 id", || v.value_i16(tier, 20, &q16, &[32; 5]));
        panics("i16 dims", || v.value_i16(tier, 0, &q16[1..], &[32; 5]));
        panics("i16 blocks", || v.value_i16(tier, 0, &q16[..128], &[32; 4]));
        // Ids past the scored ones are only hints.
        let ids = [3, 4, 20, usize::MAX, 1 << 60];
        v.score_ids(tier, &q.row, i64::MIN, &ids, &mut out);
        panics("batch size", || RowBatch::new(tier, many.into_iter(), 0));
        for nq in [1, 2, MAX_BATCH_Q] {
            let batch = RowBatch::new(tier, many[..nq].iter().copied(), 0);
            let mut score = |docs, count| batch.score(&v, docs, count, &mut bufs).len();
            assert_eq!(score(Docs::Ids(&ids), 2), nq);
            panics("batch range", || score(Docs::From(19), 2));
            panics("batch start", || score(Docs::From(usize::MAX), 1));
            panics("batch id", || score(Docs::Ids(&[20]), 1));
            panics("batch ids", || score(Docs::Ids(&[3]), 2));
            let many = Rows::random(&mut Lcg(1), MAX_DOCS + 1, 5);
            panics("batch count", || {
                batch
                    .score(&many.view(), Docs::From(0), MAX_DOCS + 1, &mut bufs)
                    .len()
            });
            let batch = RowBatch::new(tier, [&other.row; 2][..nq.min(2)].iter().copied(), 0);
            panics("batch of other rows", || {
                batch.score(&v, Docs::From(0), 1, &mut bufs).len()
            });
        }
    }
}
