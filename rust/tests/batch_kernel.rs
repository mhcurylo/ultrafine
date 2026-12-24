//! Step 7: batched multi-query tile kernel — bit-parity with the single-query kernel, plus an
//! `#[ignore]` throughput kill test (`cargo test --release --test batch_kernel -- --ignored --nocapture`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;
use ultrafine_vec::simd::{
    BatchQuery, BatchQueryPack, EpilogueWidth, MAX_BATCH_Q, QUADS_PER_BLOCK, SimdTier,
    TILE_BLOCK_BYTES, TILE_DOCS, TileCentres, WINDOW_TILES, score_tiles_batch_tracked_with_tier,
    score_tiles_tracked_with_tier,
};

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

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() as i64).rem_euclid(hi - lo + 1)
    }
}

struct Tiles {
    n_blocks: usize,
    codes: Vec<i8>,
    zps: Vec<i16>,
    steps: Vec<u16>,
    r_l2: Vec<u32>,
    d_hat_l2: Vec<u32>,
}

fn tiles(rng: &mut Lcg, n_tiles: usize, n_blocks: usize) -> Tiles {
    let n = n_tiles * TILE_DOCS;
    Tiles {
        n_blocks,
        codes: (0..n_tiles * n_blocks * TILE_BLOCK_BYTES)
            .map(|_| rng.range(-128, 127) as i8)
            .collect(),
        zps: (0..n * n_blocks)
            .map(|_| rng.range(-32768, 32767) as i16)
            .collect(),
        steps: (0..n * n_blocks)
            .map(|_| rng.range(0, 65535) as u16)
            .collect(),
        r_l2: (0..n).map(|_| rng.range(0, 1 << 20) as u32).collect(),
        d_hat_l2: (0..n).map(|_| rng.range(0, 1 << 20) as u32).collect(),
    }
}

struct Q {
    q_i8: Vec<i8>,
    q_quads: Vec<i32>,
    q_scales: Vec<i32>,
    qhat_sums: Vec<i32>,
    bias_128: Vec<i32>,
    q_l2: u64,
    q_res_l2: u64,
}

fn query(rng: &mut Lcg, n_blocks: usize) -> Q {
    let q_i8: Vec<i8> = (0..n_blocks * 32)
        .map(|_| rng.range(-127, 127) as i8)
        .collect();
    let q_quads = q_i8
        .chunks(4)
        .map(|c| i32::from_ne_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
        .collect::<Vec<_>>();
    assert_eq!(q_quads.len(), n_blocks * QUADS_PER_BLOCK);
    let q_scales: Vec<i32> = (0..n_blocks).map(|_| rng.range(1, 259) as i32).collect();
    let sums: Vec<i32> = q_i8
        .chunks(32)
        .map(|c| c.iter().map(|&v| v as i32).sum())
        .collect();
    Q {
        qhat_sums: sums.iter().zip(&q_scales).map(|(s, c)| s * c).collect(),
        bias_128: sums.iter().map(|s| 128 * s).collect(),
        q_i8,
        q_quads,
        q_scales,
        q_l2: rng.range(0, 1 << 22) as u64,
        q_res_l2: rng.range(0, 1 << 22) as u64,
    }
}

fn view(q: &Q) -> BatchQuery<'_> {
    BatchQuery {
        q_i8: &q.q_i8,
        q_quads: &q.q_quads,
        q_scales: &q.q_scales,
        qhat_sums: &q.qhat_sums,
        bias_128: &q.bias_128,
        q_l2: q.q_l2,
        q_res_l2: q.q_res_l2,
    }
}

fn single(
    tier: SimdTier,
    t: &Tiles,
    start: usize,
    nt: usize,
    valid: usize,
    q: &Q,
) -> Vec<(i64, u64)> {
    let mut out = vec![(0, 0); valid];
    score_tiles_tracked_with_tier(
        tier,
        start,
        nt,
        valid,
        t.n_blocks,
        &t.codes,
        &t.zps,
        &t.steps,
        &t.r_l2,
        &t.d_hat_l2,
        &q.q_i8,
        &q.q_quads,
        &q.q_scales,
        &q.qhat_sums,
        &q.bias_128,
        q.q_l2,
        q.q_res_l2,
        &mut out,
    );
    out
}

fn batch(
    tier: SimdTier,
    width: EpilogueWidth,
    t: &Tiles,
    start: usize,
    nt: usize,
    valid: usize,
    qs: &[Q],
) -> Vec<Vec<(i64, u64)>> {
    let mut outs: Vec<Vec<(i64, u64)>> = qs.iter().map(|_| vec![(0, 0); valid]).collect();
    let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
    let mut refs: Vec<&mut [(i64, u64)]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    score_tiles_batch_tracked_with_tier(
        tier,
        width,
        start,
        nt,
        valid,
        t.n_blocks,
        &t.codes,
        &t.zps,
        &t.steps,
        &t.r_l2,
        &t.d_hat_l2,
        &views,
        &mut refs,
    );
    outs
}

fn batch_packed(
    pack: &BatchQueryPack<'_>,
    t: &Tiles,
    start: usize,
    nt: usize,
    valid: usize,
) -> (Vec<Vec<(i64, u64)>>, usize) {
    let mut outs: Vec<Vec<(i64, u64)>> = (0..pack.len()).map(|_| vec![(0, 0); valid]).collect();
    let mut refs: Vec<&mut [(i64, u64)]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    THREAD_ALLOCS.with(|c| c.set(0));
    pack.score_tiles_tracked(
        start,
        nt,
        valid,
        &t.codes,
        &t.zps,
        &t.steps,
        &t.r_l2,
        &t.d_hat_l2,
        &mut refs,
    );
    let allocs = THREAD_ALLOCS.with(|c| c.get());
    (outs, allocs)
}

const WIDTHS: [EpilogueWidth; 2] = [EpilogueWidth::I64, EpilogueWidth::I32];

/// `got` is what a kernel of `width` may return for the exact pairs `want`: at `I32`, a score
/// outside `[-2^31, 2^31)` may be off by a multiple of `2^32`.
fn matches(width: EpilogueWidth, got: &[(i64, u64)], want: &[(i64, u64)]) -> bool {
    got.len() == want.len()
        && got.iter().zip(want).all(|(g, w)| {
            let wraps = width == EpilogueWidth::I32 && i32::try_from(w.0).is_err();
            g.1 == w.1 && (g.0 == w.0 || wraps && g.0 as i32 == w.0 as i32)
        })
}

#[test]
fn epilogue_width_is_i32_exactly_when_the_score_bound_fits() {
    let q = |q_l2, q_res_l2| BatchQuery {
        q_i8: &[],
        q_quads: &[],
        q_scales: &[],
        qhat_sums: &[],
        bias_128: &[],
        q_l2,
        q_res_l2,
    };
    let of = |qs: &[BatchQuery<'_>], d| EpilogueWidth::for_norms(qs, d);
    // (2^15 + 2^15) * 2^15 = 2^31 is the first bound that does not fit.
    let edge = q(1 << 15, 1 << 15);
    assert_eq!(of(&[edge], (1 << 15) - 1), EpilogueWidth::I32);
    assert_eq!(of(&[edge], 1 << 15), EpilogueWidth::I64);
    // Either norm alone can cross the bound, and one query is enough.
    let unit = q(32767, 300);
    assert_eq!(of(&[unit, unit], 32900), EpilogueWidth::I32);
    assert_eq!(of(&[unit, q(1 << 17, 0)], 32900), EpilogueWidth::I64);
    assert_eq!(of(&[unit, q(0, 1 << 17)], 32900), EpilogueWidth::I64);
    // No overflow at the ends of the types.
    assert_eq!(of(&[q(u64::MAX, u64::MAX)], u32::MAX), EpilogueWidth::I64);
    assert_eq!(of(&[], u32::MAX), EpilogueWidth::I32);
}

#[test]
fn batch_kernel_is_bit_identical_to_single_query_kernel() {
    let tiers = SimdTier::supported();
    eprintln!("batch parity tiers: {tiers:?}");
    let mut rng = Lcg(7);
    for &n_blocks in &[1usize, 3, 24] {
        let t = tiles(&mut rng, 5, n_blocks);
        for nq in 0..=MAX_BATCH_Q {
            let qs: Vec<Q> = (0..nq).map(|_| query(&mut rng, n_blocks)).collect();
            let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
            for (tier, width) in tiers.iter().flat_map(|&t| WIDTHS.map(|w| (t, w))) {
                let pack = BatchQueryPack::new(tier, width, t.n_blocks, &views);
                assert_eq!(pack.len(), nq);
                assert_eq!(pack.is_empty(), nq == 0);
                // Full range, a ragged tail (valid not a multiple of 4 or 16), an offset start,
                // and an empty valid slice.
                for &(start, nt, valid) in &[
                    (0usize, 5usize, 80usize),
                    (0, 5, 71),
                    (2, 3, 33),
                    (4, 1, 1),
                    (0, 0, 0),
                ] {
                    let (got, allocs) = batch_packed(&pack, &t, start, nt, valid);
                    assert_eq!(
                        allocs, 0,
                        "BatchQueryPack::score_tiles_tracked allocated {allocs} times on {tier:?} (nq={nq}, valid={valid})"
                    );
                    for (q, g) in qs.iter().zip(&got) {
                        let want = single(SimdTier::scalar(), &t, start, nt, valid, q);
                        assert_eq!(single(tier, &t, start, nt, valid, q), want, "{tier:?}");
                        assert!(matches(width, g, &want), "{tier:?} {width:?}");
                    }
                }
                if n_blocks == 24 && (nq == 0 || nq == 3 || nq == MAX_BATCH_Q) {
                    assert_eq!(
                        batch(tier, width, &t, 0, 5, 71, &qs),
                        batch_packed(&pack, &t, 0, 5, 71).0
                    );
                }
            }
        }
    }
    // Above MAX_BLOCKS_INLINE (64) to exercise 65-block batch parity across tiers.
    let t65 = tiles(&mut rng, 1, 65);
    let qs65: Vec<Q> = (0..2).map(|_| query(&mut rng, 65)).collect();
    let views65: Vec<BatchQuery<'_>> = qs65.iter().map(view).collect();
    for (tier, width) in tiers.iter().flat_map(|&t| WIDTHS.map(|w| (t, w))) {
        let pack = BatchQueryPack::new(tier, width, t65.n_blocks, &views65);
        let (got, allocs) = batch_packed(&pack, &t65, 0, 1, TILE_DOCS);
        assert_eq!(allocs, 0, "65-block batch allocated on {tier:?}");
        for (q, g) in qs65.iter().zip(&got) {
            let want = single(SimdTier::scalar(), &t65, 0, 1, TILE_DOCS, q);
            assert_eq!(single(tier, &t65, 0, 1, TILE_DOCS, q), want, "{tier:?}");
            assert!(matches(width, g, &want), "{tier:?} {width:?}");
        }
    }
}

/// The centres of the tracked kernel without its error terms, and tops that bound them, on every
/// tier that scores `i32` groups this way.
#[test]
fn tile_centres_are_the_tracked_centres_and_tops_bound_them() {
    let mut rng = Lcg(23);
    let mut scored = 0;
    for &n_blocks in &[1usize, 4, 24, 65] {
        let t = tiles(&mut rng, WINDOW_TILES + 2, n_blocks);
        for nq in 1..=MAX_BATCH_Q {
            let qs: Vec<Q> = (0..nq).map(|_| query(&mut rng, n_blocks)).collect();
            let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
            for (tier, width) in SimdTier::supported()
                .into_iter()
                .flat_map(|t| WIDTHS.map(|w| (t, w)))
            {
                let pack = BatchQueryPack::new(tier, width, n_blocks, &views);
                for (start, valid) in [(0usize, 128usize), (2, 128), (1, 71), (9, 1), (3, 100)] {
                    let nt = valid.div_ceil(TILE_DOCS);
                    let mut got = [TileCentres::ZERO; MAX_BATCH_Q];
                    THREAD_ALLOCS.with(|c| c.set(0));
                    let ran = pack.score_tile_centres(
                        start,
                        nt,
                        valid,
                        &t.codes,
                        &t.zps,
                        &t.steps,
                        &mut got[..nq],
                    );
                    assert_eq!(THREAD_ALLOCS.with(|c| c.get()), 0);
                    if !ran {
                        continue;
                    }
                    scored += 1;
                    assert!(width == EpilogueWidth::I32 && nq > 1, "{tier:?} {width:?}");
                    let want = batch_packed(&pack, &t, start, nt, valid).0;
                    for (c, want) in got.iter().zip(&want) {
                        let ctx = format!("{tier:?} nq={nq} start={start} valid={valid}");
                        let want: Vec<i64> = want.iter().map(|p| p.0).collect();
                        assert_eq!(&c.vals.as_flattened()[..valid], want, "{ctx}");
                        for (&top, docs) in c.tops.iter().zip(want.chunks(TILE_DOCS)) {
                            let max = *docs.iter().max().unwrap();
                            let full = docs.len() == TILE_DOCS;
                            assert!(if full { top == max } else { top >= max }, "{ctx}");
                        }
                    }
                }
            }
        }
    }
    eprintln!("tile centres: {scored} calls");
    let best = format!("{:?}", SimdTier::detect());
    if best.contains("Avx512Vnni") || best.contains("NeonI8mm") {
        assert!(scored > 0, "{best}");
    }
}

#[test]
#[ignore = "throughput kill test; run in release with --ignored --nocapture"]
fn batch_kernel_throughput_kill_test() {
    let (tier, width) = (SimdTier::detect(), EpilogueWidth::I32);
    let n_blocks = 24; // 768 dims
    for &n_docs in &[100_000usize, 1_000_000] {
        let mut rng = Lcg(11);
        let nt = n_docs / TILE_DOCS;
        let t = tiles(&mut rng, nt, n_blocks);
        let qs: Vec<Q> = (0..MAX_BATCH_Q)
            .map(|_| query(&mut rng, n_blocks))
            .collect();
        let reps = if n_docs > 200_000 { 3 } else { 20 };
        let _ = batch(tier, width, &t, 0, nt, n_docs, &qs[..1]);
        let t0 = Instant::now();
        for _ in 0..reps {
            for q in &qs {
                std::hint::black_box(single(tier, &t, 0, nt, n_docs, q));
            }
        }
        let s = t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64;
        let par = |bq: usize| {
            use rayon::prelude::*;
            let chunk_tiles = 256usize;
            let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
            let packs: Vec<BatchQueryPack<'_>> = views
                .chunks(bq)
                .map(|chunk| BatchQueryPack::new(tier, width, n_blocks, chunk))
                .collect();
            let t0 = Instant::now();
            for _ in 0..reps {
                for (group, pack) in qs.chunks(bq).zip(&packs) {
                    (0..nt.div_ceil(chunk_tiles))
                        .into_par_iter()
                        .for_each(|ci| {
                            let st = ci * chunk_tiles;
                            let n = chunk_tiles.min(nt - st);
                            if group.len() == 1 {
                                std::hint::black_box(single(
                                    tier,
                                    &t,
                                    st,
                                    n,
                                    n * TILE_DOCS,
                                    &group[0],
                                ));
                            } else {
                                let mut outs: Vec<Vec<(i64, u64)>> = (0..pack.len())
                                    .map(|_| vec![(0, 0); n * TILE_DOCS])
                                    .collect();
                                let mut refs: Vec<&mut [(i64, u64)]> =
                                    outs.iter_mut().map(|o| o.as_mut_slice()).collect();
                                pack.score_tiles_tracked(
                                    st,
                                    n,
                                    n * TILE_DOCS,
                                    &t.codes,
                                    &t.zps,
                                    &t.steps,
                                    &t.r_l2,
                                    &t.d_hat_l2,
                                    &mut refs,
                                );
                                std::hint::black_box(outs);
                            }
                        });
                }
            }
            t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64
        };
        let p1 = par(1);
        for &bq in &[2usize, 4, 8] {
            let pb = par(bq);
            println!(
                "n={n_docs} {}T: single {:.2} ms/q | batch Q={bq} {:.2} ms/q  ({:.2}x)",
                rayon::current_num_threads(),
                p1 * 1e3,
                pb * 1e3,
                p1 / pb
            );
        }
        let views: Vec<BatchQuery<'_>> = qs.iter().map(view).collect();
        for &bq in &[1usize, 2, 4, 8] {
            let packs: Vec<BatchQueryPack<'_>> = views
                .chunks(bq)
                .map(|chunk| BatchQueryPack::new(tier, width, n_blocks, chunk))
                .collect();
            let t0 = Instant::now();
            for _ in 0..reps {
                for pack in &packs {
                    std::hint::black_box(batch_packed(pack, &t, 0, nt, n_docs).0);
                }
            }
            let b = t0.elapsed().as_secs_f64() / (reps * qs.len()) as f64;
            println!(
                "n={n_docs} 1T: single {:.2} ms/q | batch Q={bq} {:.2} ms/q  ({:.2}x)",
                s * 1e3,
                b * 1e3,
                s / b
            );
        }
    }
}
