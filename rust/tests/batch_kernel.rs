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
                no_allocs("score", || {
                    rows.view().score(tier, &q.row, u32::MAX, start, &mut got)
                });
                assert_eq!(got, want[start..start + len], "{tier:?} {n_blocks} {start}");
                let mut vals = vec![0; len];
                rows.view().values(tier, &q.row, u32::MAX, start, &mut vals);
                assert!(
                    vals.iter().eq(got.iter().map(|g| &g.0)),
                    "{tier:?} {n_blocks}"
                );
                // A norm of 0 selects `i32`, exact modulo `2^32`.
                rows.view().values(tier, &q.row, 0, start, &mut vals);
                assert!(
                    vals.iter()
                        .map(|&v| v as i32)
                        .eq(got.iter().map(|g| g.0 as i32)),
                    "{tier:?} {n_blocks} i32"
                );
            }
            for list in [&run, &near_run] {
                for len in [31, 32, 100, list.len()] {
                    let mut got = vec![(0, 0); len];
                    rows.view()
                        .score_ids(tier, &q.row, u32::MAX, i64::MIN, list, &mut got);
                    let all: Vec<_> = list[..len].iter().map(|&d| want[d]).collect();
                    assert_eq!(got, all, "{tier:?} {n_blocks} {len}");
                }
            }
            for len in [0, 1, 7, n, ids.len()] {
                let mut got = vec![(0, 0); len];
                no_allocs("score_ids", || {
                    rows.view()
                        .score_ids(tier, &q.row, u32::MAX, i64::MIN, &ids, &mut got);
                });
                let all: Vec<_> = ids[..len].iter().map(|&d| want[d]).collect();
                assert_eq!(got, all, "{tier:?} {n_blocks} {len}");
                let mut vals = vec![0; len];
                rows.view().gather_values(tier, &q.row, 0, &ids, &mut vals);
                assert!(
                    vals.iter()
                        .map(|&v| v as i32)
                        .eq(all.iter().map(|g| g.0 as i32)),
                    "{tier:?} {n_blocks} {len} gather i32"
                );
                rows.view()
                    .score_ids(tier, &q.row, u32::MAX, v_skip, &ids[..len], &mut got);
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

/// Values that end where the mapping does, so that an access past the last one is a `SIGBUS`: a
/// file is mapped past its end.
#[cfg(unix)]
struct AtEnd<T> {
    map: memmap2::MmapMut,
    at: usize,
    of: std::marker::PhantomData<T>,
}

#[cfg(unix)]
impl<T: Copy> AtEnd<T> {
    /// A multiple of every page size.
    const PAGE: usize = 64 * 1024;

    fn new(values: &[T]) -> Self {
        let len = size_of_val(values);
        let file_len = len.next_multiple_of(Self::PAGE).max(Self::PAGE);
        let file = tempfile::tempfile().unwrap();
        file.set_len(file_len as u64).unwrap();
        let mut options = memmap2::MmapOptions::new();
        let map = unsafe { options.len(file_len + Self::PAGE).map_mut(&file).unwrap() };
        let mut s = Self {
            map,
            at: file_len - len,
            of: std::marker::PhantomData,
        };
        s.get_mut(values.len()).copy_from_slice(values);
        s
    }

    fn get_mut(&mut self, n: usize) -> &mut [T] {
        let p = self.map[self.at..].as_mut_ptr().cast::<T>();
        assert!(p.is_aligned());
        // SAFETY: `n` values were written there, the last one ending where the file does.
        unsafe { std::slice::from_raw_parts_mut(p, n) }
    }
}

/// No kernel reads or writes past its slices. Hints past them are harmless.
#[cfg(unix)]
#[test]
fn kernels_stay_inside_their_slices() {
    let mut rng = Lcg(23);
    let mut bufs = BatchBufs::new();
    for n_blocks in BLOCKS {
        for n in [1, 2, 3, 4, 5, 7, 16, 18, 33, MAX_DOCS] {
            let rows = Rows::random(&mut rng, n, n_blocks);
            let (codes, metas) = rows.cells();
            let (mut c, mut m) = (AtEnd::new(codes), AtEnd::new(metas));
            let (mut r, mut d) = (AtEnd::new(&rows.r_l2), AtEnd::new(&rows.d_hat_l2));
            let (c, m) = (c.get_mut(codes.len()), m.get_mut(metas.len()));
            let v = RowCodes::new(n_blocks, c, m, r.get_mut(n), d.get_mut(n));
            let qs: Vec<Query> = (0..MAX_BATCH_Q)
                .map(|_| Query::random(&mut rng, n_blocks))
                .collect();
            let want: Vec<_> = qs.iter().map(|q| q.scores(&rows)).collect();
            // Every list ends in the last doc; no hint follows it.
            let ids: Vec<usize> = (0..n).map(|i| (i * 7 + 6) % n).chain([n - 1]).collect();
            let ids = &ids[ids.len() - n..];
            let mut ids = AtEnd::new(ids);
            let ids = &*ids.get_mut(n);
            let q16 = vec![-3i16; n_blocks * 32];
            let (mut q16, mut sums) = (AtEnd::new(&q16), AtEnd::new(&vec![-96i32; n_blocks]));
            let (q16, sums) = (&*q16.get_mut(n_blocks * 32), &*sums.get_mut(n_blocks));
            for tier in SimdTier::supported() {
                let (q, want0) = (&qs[0].row, &want[0]);
                for start in [0, n / 2, n - 1] {
                    let len = n - start;
                    let mut out = AtEnd::new(&vec![(0i64, 0u64); len]);
                    v.score(tier, q, u32::MAX, start, out.get_mut(len));
                    assert_eq!(out.get_mut(len), &want0[start..], "{tier:?} {n_blocks} {n}");
                    let mut out = AtEnd::new(&vec![0i64; len]);
                    for max_norm in MAX_NORMS {
                        v.values(tier, q, max_norm, start, out.get_mut(len));
                        let centres = want0[start..].iter().map(|w| w.0 as i32);
                        assert!(out.get_mut(len).iter().map(|&v| v as i32).eq(centres));
                    }
                }
                let mut out = AtEnd::new(&vec![0i64; n]);
                for max_norm in MAX_NORMS {
                    v.gather_values(tier, q, max_norm, ids, out.get_mut(n));
                    let centres = ids.iter().map(|&i| want0[i].0 as i32);
                    assert!(out.get_mut(n).iter().map(|&v| v as i32).eq(centres));
                }
                let last = v.value_i16(tier, n - 1, q16, sums);
                assert_eq!(last, rows.view().value_i16(tier, n - 1, q16, sums));
                for (nq, max_norm) in (1..=MAX_BATCH_Q).flat_map(|q| MAX_NORMS.map(|m| (q, m))) {
                    let batch = RowBatch::new(tier, qs[..nq].iter().map(|q| &q.row), max_norm);
                    for (docs, id) in [
                        (Docs::From(0), None),
                        (Docs::From(n / 2), None),
                        (Docs::Ids(ids), Some(ids)),
                    ] {
                        let start = if let Docs::From(s) = docs { s } else { 0 };
                        let got = batch.score(&v, docs, n - start, &mut bufs);
                        for (got, want) in got.iter().zip(&want) {
                            for (j, g) in got[..n - start].iter().enumerate() {
                                let w = want[id.map_or(start + j, |ids| ids[j])];
                                assert_eq!(g.0 as i32, w.0 as i32, "{tier:?} {n_blocks} {n} {nq}");
                                assert_eq!(g.1, w.1, "{tier:?} {n_blocks} {n} {nq}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Scores that reach the bound of [`EpilogueWidth::for_query`]: docs and queries are parallel, and
/// 64 equal coordinates have a norm of 8 times one. The last bound below `2^31` accumulates in
/// `i32`, the next in `i64`; both are exact, and so are the tops.
#[test]
fn batches_are_exact_on_both_sides_of_the_i32_bound() {
    let mut bufs = BatchBufs::new();
    // `64 * 127 * 16 * 16513 < 2^31 < 64 * 127 * 16 * 16514`.
    let scale = 16;
    for (x, width) in [(16513i32, EpilogueWidth::I32), (16514, EpilogueWidth::I64)] {
        let (q_l2, d_l2) = (8 * 127 * scale as u64, 8 * x as u32);
        assert_eq!(EpilogueWidth::for_query(q_l2, 0, d_l2), width);
        // `x` and `-x` from different codes, zero points and steps.
        let doc = |d: usize| {
            let x = if d.is_multiple_of(3) { -x } else { x };
            let (code, step) = [(0, 1), (255, 1), (64, 250), (100, 160)][d % 4];
            let zp = i16::try_from(x - i32::from(code) * step).unwrap();
            vec![([code; 32], zp, step as u16); 2]
        };
        let n = 37;
        let rows = Rows::new((0..n).map(doc).collect(), vec![0; n], vec![d_l2; n]);
        let query = |i: usize| {
            let code = if i.is_multiple_of(2) { 127 } else { -127 };
            Query::new(vec![([code; 32], scale); 2], q_l2, 0)
        };
        let qs: Vec<Query> = (0..MAX_BATCH_Q).map(query).collect();
        let v = 64 * 127 * i64::from(scale) * i64::from(x);
        assert_eq!(qs[0].scores(&rows)[..2], [(-v, 0), (v, 0)]);
        for tier in SimdTier::supported() {
            for nq in 1..=MAX_BATCH_Q {
                let batch = RowBatch::new(tier, qs[..nq].iter().map(|q| &q.row), d_l2);
                let (vals, tops) = batch.values(&rows.view(), Docs::From(0), n, &mut bufs);
                for ((vals, tops), q) in vals.iter().zip(tops).zip(&qs) {
                    let want: Vec<i64> = q.scores(&rows).iter().map(|s| s.0).collect();
                    assert_eq!(vals[..n], want, "{tier:?} {nq} {x}");
                    assert_eq!(tops[..3], [v; 3], "{tier:?} {nq} {x}");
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
        panics("range past the end", || {
            v.score(tier, &q.row, 0, 19, &mut out)
        });
        panics("start past the end", || {
            v.score(tier, &q.row, 0, usize::MAX, &mut out)
        });
        panics("id past the end", || {
            v.score_ids(tier, &q.row, 0, i64::MIN, &[3, 20], &mut out)
        });
        panics("too few ids", || {
            v.score_ids(tier, &q.row, 0, i64::MIN, &[3], &mut out)
        });
        panics("query of other rows", || {
            v.score(tier, &other.row, 0, 0, &mut out)
        });
        panics("i16 id", || v.value_i16(tier, 20, &q16, &[32; 5]));
        panics("i16 dims", || v.value_i16(tier, 0, &q16[1..], &[32; 5]));
        panics("i16 blocks", || v.value_i16(tier, 0, &q16[..128], &[32; 4]));
        // Ids past the scored ones are only hints.
        let ids = [3, 4, 20, usize::MAX, 1 << 60];
        v.score_ids(tier, &q.row, 0, i64::MIN, &ids, &mut out);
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
