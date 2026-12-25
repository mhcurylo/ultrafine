//! Scan probe: INT8 codes split into a high and a low 4-bit plane, against one 8-bit pass.
//!
//! args: docs.f32 queries.f32 dim n_docs [rounds]. One thread, one cosine query, top 10, no filter.
//! Arms, alternating per round: `engine` (`VerifiedIndex::search_f32`), `u8` (one 8-bit pass) and
//! `split` (high nibbles for every doc, low nibbles only for docs that can still reach the top 10).
//! `u8` and `split` share the layout, the float epilogue, the prefetch and the exact rescoring, so
//! they differ in the split alone. `+N` is the prefetch distance in bytes. Nibbles stay unsigned
//! and the query signed, so unpacking is a mask and a shift, with no subtraction.
//! x86 needs AVX-512 VNNI, aarch64 needs dotprod.
#![allow(clippy::incompatible_msrv)] // `vdotq_s32`: this example needs a newer compiler than the crate.
use std::time::Instant;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn main() {}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn main() {
    probe::main();
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod probe {
    use super::Instant;
    use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
    use std::hint::black_box;
    use std::io::Read;
    use ultrafine_vec::{INLINE, VerifiedIndex};

    const BLOCK: usize = 32;
    const TILE: usize = 16;
    const WINDOW: usize = 128;
    const K: usize = 10;
    const MIN_UNIT: f32 = 1.0 / 32768.0;
    const STEP_UNIT: f32 = 1.0 / 4_194_304.0;
    /// `sdot` reads the 8-bit codes as signed, so they are stored less 128.
    const CODE_SHIFT: u8 = if cfg!(target_arch = "aarch64") {
        128
    } else {
        0
    };

    fn sq(v: f64) -> f64 {
        v * v
    }

    /// A zeroed array on 2 MiB boundaries, with transparent huge pages on Linux.
    struct Huge<T: Copy>(*mut T, usize);
    impl<T: Copy> Huge<T> {
        fn new(n: usize) -> Self {
            let l = Layout::array::<T>(n).unwrap().align_to(1 << 21).unwrap();
            // SAFETY: `n > 0`; every `T` used here is a plain number, for which zero is valid.
            let p = unsafe { alloc_zeroed(l) };
            if p.is_null() {
                handle_alloc_error(l);
            }
            #[cfg(target_os = "linux")]
            // SAFETY: the range is this allocation.
            unsafe {
                libc::madvise(p.cast(), l.size(), libc::MADV_HUGEPAGE);
            }
            Self(p.cast(), n)
        }
    }
    impl<T: Copy> std::ops::Deref for Huge<T> {
        type Target = [T];
        fn deref(&self) -> &[T] {
            // SAFETY: `new` allocated `self.1` initialised elements, never freed.
            unsafe { std::slice::from_raw_parts(self.0, self.1) }
        }
    }
    impl<T: Copy> std::ops::DerefMut for Huge<T> {
        fn deref_mut(&mut self) -> &mut [T] {
            // SAFETY: as in `deref`, and `&mut self` is exclusive.
            unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
        }
    }

    /// Per tile and block: 16 docs side by side, 4 dims (`codes`) or 2 x 4 dims (`hi`) per dword.
    struct Store {
        d: usize,
        n: usize,
        nb: usize,
        docs: Vec<f32>,
        codes: Huge<u8>,
        hi: Huge<u8>,
        /// One doc after the other: `16 * nb` packed bytes, then `nb` steps.
        lo: Huge<u8>,
        mins: Huge<i16>,
        steps: Huge<u16>,
        err8: Huge<f32>,
        err4: Huge<f32>,
    }

    impl Store {
        fn lo_row(nb: usize) -> usize {
            nb * 18
        }
        fn new(d: usize, docs: Vec<f32>) -> Self {
            let (n, nb) = (docs.len() / d, d / BLOCK);
            let lr = Self::lo_row(nb);
            let mut s = Self {
                d,
                n,
                nb,
                codes: Huge::new(n * d),
                hi: Huge::new(n * d / 2),
                lo: Huge::new(n * lr),
                mins: Huge::new(n * nb),
                steps: Huge::new(n * nb),
                err8: Huge::new(n),
                err4: Huge::new(n),
                docs,
            };
            for i in 0..n {
                let (t, lane) = (i / TILE, i % TILE);
                let (mut e8, mut e4) = (0f64, 0f64);
                for b in 0..nb {
                    let x = &s.docs[i * d + b * BLOCK..][..BLOCK];
                    let min = x.iter().copied().fold(f32::MAX, f32::min);
                    let max = x.iter().copied().fold(f32::MIN, f32::max);
                    let mq = (min / MIN_UNIT).floor().clamp(-32768.0, 32767.0);
                    let sq = ((max - mq * MIN_UNIT) / 255.0 / STEP_UNIT)
                        .ceil()
                        .clamp(1.0, 65535.0);
                    let (min, step) = (mq * MIN_UNIT, sq * STEP_UNIT);
                    let m = (t * nb + b) * TILE + lane;
                    s.mins[m] = mq as i16;
                    s.steps[m] = sq as u16;
                    s.lo[i * lr + nb * 16 + b * 2..][..2]
                        .copy_from_slice(&(sq as u16).to_le_bytes());
                    for (j, &v) in x.iter().enumerate() {
                        let c = ((v - min) / step).round().clamp(0.0, 255.0) as u8;
                        let (quad, byte) = (j / 4, j % 4);
                        s.codes[((t * nb + b) * 8 + quad) * 64 + lane * 4 + byte] =
                            c.wrapping_sub(CODE_SHIFT);
                        s.hi[((t * nb + b) * 4 + quad / 2) * 64 + lane * 4 + byte] |=
                            (c >> 4) << (4 * (quad % 2));
                        s.lo[i * lr + b * 16 + j % 16] |= (c & 15) << (4 * (j / 16));
                        let r8 = f64::from(v) - f64::from(min + step * f32::from(c));
                        let c4 = f32::from(c & 0xf0) + 7.5;
                        let r4 = f64::from(v) - f64::from(min + step * c4);
                        e8 += r8 * r8;
                        e4 += r4 * r4;
                    }
                }
                s.err8[i] = e8.sqrt() as f32;
                s.err4[i] = e4.sqrt() as f32;
            }
            s
        }
    }

    struct Query {
        x: Vec<f32>,
        quads: Vec<i32>,
        scale: f32,
        sums: Vec<f32>,
        /// Norm of the query's own rounding error.
        err: f32,
    }
    impl Query {
        fn new(x: &[f32]) -> Self {
            let scale = x.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
            let c: Vec<i8> = x.iter().map(|v| (v / scale).round() as i8).collect();
            let err = x
                .iter()
                .zip(&c)
                .map(|(v, &c)| sq(f64::from(v - scale * f32::from(c))))
                .sum::<f64>()
                .sqrt() as f32;
            Self {
                x: x.to_vec(),
                quads: c
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|q| i32::from_le_bytes(q.map(|v| v as u8)))
                    .collect(),
                scale,
                sums: c
                    .as_chunks::<BLOCK>()
                    .0
                    .iter()
                    .map(|b| scale * b.iter().map(|&v| f32::from(v)).sum::<f32>())
                    .collect(),
                err,
            }
        }
        /// A bound on the score error of a doc whose codes are off by `e`, plus float rounding.
        fn slack(&self, e: f32) -> f32 {
            e * (1.0 + self.err) + self.err + 1e-5
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod arch {
        use super::{MIN_UNIT, Query, STEP_UNIT, Store};
        use core::arch::x86_64::*;

        /// Scores of tile `t` into `out`; bit `i` of the result is set if doc `i` can reach `cut`.
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub unsafe fn tile<const SPLIT: bool>(
            s: &Store,
            q: &Query,
            t: usize,
            cut: f32,
            ahead: usize,
            out: &mut [f32; 16],
        ) -> u32 {
            unsafe {
                let nb = s.nb;
                let rows = if SPLIT { 4 } else { 8 };
                let p = if SPLIT {
                    s.hi.as_ptr()
                } else {
                    s.codes.as_ptr()
                }
                .add(t * nb * rows * 64);
                let (mp, sp) = (
                    s.mins.as_ptr().add(t * nb * 16),
                    s.steps.as_ptr().add(t * nb * 16),
                );
                let low = _mm512_set1_epi8(15);
                let mul = _mm512_set1_ps(q.scale * if SPLIT { 16.0 } else { 1.0 });
                let mut acc = _mm512_setzero_ps();
                let meta_ahead = ahead / (rows * 64) * 32;
                for b in 0..nb {
                    let r = p.add(b * rows * 64);
                    let qq = q.quads.as_ptr().add(b * 8);
                    if ahead != 0 {
                        for i in 0..rows {
                            _mm_prefetch::<_MM_HINT_T0>(r.wrapping_add(ahead + i * 64).cast());
                        }
                        _mm_prefetch::<_MM_HINT_T0>(
                            mp.wrapping_add(b * 16).wrapping_byte_add(meta_ahead).cast(),
                        );
                        _mm_prefetch::<_MM_HINT_T0>(
                            sp.wrapping_add(b * 16).wrapping_byte_add(meta_ahead).cast(),
                        );
                    }
                    let mut dot = _mm512_setzero_si512();
                    for i in 0..rows {
                        let v = _mm512_loadu_si512(r.add(i * 64).cast());
                        if SPLIT {
                            let h = _mm512_and_si512(_mm512_srli_epi16::<4>(v), low);
                            dot = _mm512_dpbusd_epi32(
                                dot,
                                _mm512_and_si512(v, low),
                                _mm512_set1_epi32(*qq.add(i * 2)),
                            );
                            dot =
                                _mm512_dpbusd_epi32(dot, h, _mm512_set1_epi32(*qq.add(i * 2 + 1)));
                        } else {
                            dot = _mm512_dpbusd_epi32(dot, v, _mm512_set1_epi32(*qq.add(i)));
                        }
                    }
                    let sum = _mm512_set1_ps(q.sums[b]);
                    let min = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(
                        mp.add(b * 16).cast(),
                    )));
                    let step = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                        sp.add(b * 16).cast(),
                    )));
                    let mut v = _mm512_mul_ps(_mm512_cvtepi32_ps(dot), mul);
                    if SPLIT {
                        v = _mm512_fmadd_ps(sum, _mm512_set1_ps(7.5), v);
                    }
                    acc = _mm512_fmadd_ps(_mm512_mul_ps(step, _mm512_set1_ps(STEP_UNIT)), v, acc);
                    acc = _mm512_fmadd_ps(_mm512_mul_ps(min, _mm512_set1_ps(MIN_UNIT)), sum, acc);
                }
                _mm512_storeu_ps(out.as_mut_ptr(), acc);
                let e = _mm512_loadu_ps(if SPLIT { &s.err4 } else { &s.err8 }.as_ptr().add(t * 16));
                let e =
                    _mm512_fmadd_ps(e, _mm512_set1_ps(1.0 + q.err), _mm512_set1_ps(q.err + 1e-5));
                u32::from(_mm512_cmp_ps_mask::<_CMP_GE_OQ>(
                    _mm512_add_ps(acc, e),
                    _mm512_set1_ps(cut),
                ))
            }
        }

        /// What the low nibbles of doc `i` add to its high-nibble score.
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub unsafe fn low(s: &Store, q: &Query, i: usize) -> f32 {
            unsafe {
                let p = s.lo.as_ptr().add(i * Store::lo_row(s.nb));
                let steps = p.add(s.nb * 16).cast::<u16>();
                let mask = _mm256_set1_epi8(15);
                let (mut acc, mut off) = (_mm256_setzero_ps(), 0f32);
                for b in 0..s.nb {
                    let v = _mm_loadu_si128(p.add(b * 16).cast());
                    let w = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(v),
                        _mm_srli_epi16::<4>(v),
                    );
                    let qv = _mm256_loadu_si256(q.quads.as_ptr().add(b * 8).cast());
                    let dot =
                        _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_and_si256(w, mask), qv);
                    let step = f32::from(steps.add(b).read_unaligned());
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(step), acc);
                    off += step * q.sums[b];
                }
                STEP_UNIT
                    * (q.scale * _mm512_reduce_add_ps(_mm512_zextps256_ps512(acc)) - 7.5 * off)
            }
        }

        pub fn prefetch(p: *const u8, bytes: usize) {
            for o in (0..bytes).step_by(64) {
                // SAFETY: a prefetch never faults.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(o).cast()) };
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod arch {
        use super::{CODE_SHIFT, MIN_UNIT, Query, STEP_UNIT, Store};
        use core::arch::aarch64::*;

        /// Scores of tile `t` into `out`; bit `i` of the result is set if doc `i` can reach `cut`.
        #[target_feature(enable = "neon,dotprod")]
        pub unsafe fn tile<const SPLIT: bool>(
            s: &Store,
            q: &Query,
            t: usize,
            cut: f32,
            ahead: usize,
            out: &mut [f32; 16],
        ) -> u32 {
            unsafe {
                let nb = s.nb;
                let rows = if SPLIT { 4 } else { 8 };
                let p = if SPLIT {
                    s.hi.as_ptr()
                } else {
                    s.codes.as_ptr()
                }
                .add(t * nb * rows * 64);
                let (mp, sp) = (
                    s.mins.as_ptr().add(t * nb * 16),
                    s.steps.as_ptr().add(t * nb * 16),
                );
                let low = vdupq_n_u8(15);
                let mul = vdupq_n_f32(q.scale * if SPLIT { 16.0 } else { 1.0 });
                let shift = if SPLIT { 7.5 } else { f32::from(CODE_SHIFT) };
                let mut acc = [vdupq_n_f32(0.0); 4];
                for b in 0..nb {
                    let r = p.add(b * rows * 64);
                    let qq = q.quads.as_ptr().add(b * 8);
                    if ahead != 0 {
                        prefetch(r.wrapping_add(ahead), rows * 64);
                    }
                    let mut dot = [vdupq_n_s32(0); 4];
                    for i in 0..rows {
                        let (qa, qb) = if SPLIT {
                            (*qq.add(i * 2), *qq.add(i * 2 + 1))
                        } else {
                            (*qq.add(i), 0)
                        };
                        let (qa, qb) = (
                            vreinterpretq_s8_s32(vdupq_n_s32(qa)),
                            vreinterpretq_s8_s32(vdupq_n_s32(qb)),
                        );
                        for (l, d) in dot.iter_mut().enumerate() {
                            let v = vld1q_u8(r.add(i * 64 + l * 16));
                            if SPLIT {
                                *d = vdotq_s32(*d, vreinterpretq_s8_u8(vandq_u8(v, low)), qa);
                                *d = vdotq_s32(*d, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), qb);
                            } else {
                                *d = vdotq_s32(*d, vreinterpretq_s8_u8(v), qa);
                            }
                        }
                    }
                    let sum = vdupq_n_f32(q.sums[b]);
                    let off = vdupq_n_f32(q.sums[b] * shift);
                    for l in 0..4 {
                        let min = vcvtq_f32_s32(vmovl_s16(vld1_s16(mp.add(b * 16 + l * 4))));
                        let step = vcvtq_f32_u32(vmovl_u16(vld1_u16(sp.add(b * 16 + l * 4))));
                        let v = vfmaq_f32(off, vcvtq_f32_s32(dot[l]), mul);
                        acc[l] = vfmaq_f32(acc[l], vmulq_n_f32(step, STEP_UNIT), v);
                        acc[l] = vfmaq_f32(acc[l], vmulq_n_f32(min, MIN_UNIT), sum);
                    }
                }
                let errs = if SPLIT { &s.err4 } else { &s.err8 }.as_ptr().add(t * 16);
                let bits = vld1q_u32([1, 2, 4, 8].as_ptr());
                let mut hit = 0;
                for (l, a) in acc.iter().enumerate() {
                    vst1q_f32(out.as_mut_ptr().add(l * 4), *a);
                    let e = vfmaq_n_f32(
                        vdupq_n_f32(q.err + 1e-5),
                        vld1q_f32(errs.add(l * 4)),
                        1.0 + q.err,
                    );
                    let ge = vcgeq_f32(vaddq_f32(*a, e), vdupq_n_f32(cut));
                    hit |= vaddvq_u32(vandq_u32(ge, bits)) << (l * 4);
                }
                hit
            }
        }

        /// What the low nibbles of doc `i` add to its high-nibble score.
        #[target_feature(enable = "neon,dotprod")]
        pub unsafe fn low(s: &Store, q: &Query, i: usize) -> f32 {
            unsafe {
                let p = s.lo.as_ptr().add(i * Store::lo_row(s.nb));
                let steps = p.add(s.nb * 16).cast::<u16>();
                let mask = vdupq_n_u8(15);
                let (mut acc, mut off) = (vdupq_n_f32(0.0), 0f32);
                for b in 0..s.nb {
                    let v = vld1q_u8(p.add(b * 16));
                    let qp = q.quads.as_ptr().add(b * 8).cast::<i8>();
                    let dot = vdotq_s32(
                        vdupq_n_s32(0),
                        vreinterpretq_s8_u8(vandq_u8(v, mask)),
                        vld1q_s8(qp),
                    );
                    let dot = vdotq_s32(
                        dot,
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)),
                        vld1q_s8(qp.add(16)),
                    );
                    let step = f32::from(steps.add(b).read_unaligned());
                    acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dot), step);
                    off += step * q.sums[b];
                }
                STEP_UNIT * (q.scale * vaddvq_f32(acc) - 7.5 * off)
            }
        }

        pub fn prefetch(p: *const u8, bytes: usize) {
            for o in (0..bytes).step_by(64) {
                // SAFETY: a prefetch never faults.
                unsafe {
                    core::arch::asm!("prfm pldl1keep, [{}]", in(reg) p.wrapping_add(o), options(nostack, readonly, preserves_flags));
                }
            }
        }
    }

    fn exact(a: &[f32], b: &[f32]) -> f32 {
        let mut s = [0f32; 16];
        for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
            for i in 0..16 {
                s[i] += a[i] * b[i];
            }
        }
        s.iter().sum()
    }

    /// The top 10 (score, doc), and how many docs needed the low nibbles and the exact score.
    fn search<const SPLIT: bool>(
        s: &Store,
        q: &Query,
        ahead: usize,
    ) -> (Vec<(f32, u32)>, [usize; 2]) {
        let (mut top, mut cut, mut used) = (Vec::with_capacity(K + 1), f32::MIN, [0; 2]);
        let mut out = [0f32; TILE];
        let mut left = [(0f32, 0u32); WINDOW];
        let tiles = s.n / TILE;
        let mut t = 0;
        while t < tiles {
            let mut m = 0;
            for t in t..(t + WINDOW / TILE).min(tiles) {
                // SAFETY: `main` checked the CPU features; `t` is a whole tile of the store.
                let mut hit = unsafe { arch::tile::<SPLIT>(s, q, t, cut, ahead, &mut out) };
                while hit != 0 {
                    let l = hit.trailing_zeros() as usize;
                    hit &= hit - 1;
                    let i = t * TILE + l;
                    if SPLIT {
                        let row = Store::lo_row(s.nb);
                        arch::prefetch(s.lo.as_ptr().wrapping_add(i * row), row);
                    }
                    left[m] = (out[l], i as u32);
                    m += 1;
                }
            }
            t += WINDOW / TILE;
            if SPLIT {
                used[0] += m;
            }
            for &(score, i) in &left[..m] {
                let id = i as usize;
                if SPLIT {
                    // SAFETY: as above; `id` is a doc of the store.
                    let full = score + unsafe { arch::low(s, q, id) };
                    if full + q.slack(s.err8[id]) < cut {
                        continue;
                    }
                }
                used[1] += 1;
                let x = exact(&q.x, &s.docs[id * s.d..][..s.d]);
                if top.len() < K || x > cut {
                    let at = top.partition_point(|&(y, _): &(f32, u32)| y >= x);
                    top.insert(at, (x, i));
                    top.truncate(K);
                    if top.len() == K {
                        cut = top[K - 1].0;
                    }
                }
            }
        }
        (top, used)
    }

    fn read(path: &str, floats: usize) -> Vec<f32> {
        let mut b = Vec::new();
        let f = std::fs::File::open(path).unwrap();
        f.take(floats as u64 * 4).read_to_end(&mut b).unwrap();
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    }
    fn unit(v: &mut [f32], d: usize) {
        for x in v.chunks_exact_mut(d) {
            let n = x.iter().map(|v| sq(f64::from(*v))).sum::<f64>().sqrt() as f32;
            x.iter_mut().for_each(|v| *v /= n);
        }
    }

    pub fn main() {
        #[cfg(target_arch = "x86_64")]
        assert!(is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw"));
        #[cfg(target_arch = "aarch64")]
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        let a: Vec<String> = std::env::args().collect();
        let (d, n): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
        let rounds: usize = a.get(5).map_or(5, |r| r.parse().unwrap());
        assert!(d.is_multiple_of(BLOCK) && n.is_multiple_of(TILE));
        let mut docs = read(&a[1], n * d);
        assert_eq!(docs.len(), n * d, "docs file too short");
        unit(&mut docs, d);
        let mut qs = read(&a[2], 48 * d);
        unit(&mut qs, d);
        let ix = VerifiedIndex::from_f32_in_memory(d, &docs).unwrap();
        let s = Store::new(d, docs);
        let qs: Vec<&[f32]> = qs.chunks_exact(d).collect();

        let mut used = [[0usize; 2]; 2];
        let mut same = 0;
        for x in &qs {
            let q = Query::new(x);
            let (a, ua) = search::<false>(&s, &q, 0);
            let (b, ub) = search::<true>(&s, &q, 0);
            assert_eq!(a, b, "the split pass changed a result");
            for (u, v) in used.iter_mut().zip([ua, ub]) {
                u[0] += v[0];
                u[1] += v[1];
            }
            let r = ix.search_f32(x, K, INLINE).unwrap();
            same += r
                .indices
                .iter()
                .filter(|&&i| a.iter().any(|t| t.1 as usize == i))
                .count();
        }
        let per = |u: usize| u as f64 / qs.len() as f64;
        println!(
            "INFO n={n} d={d} queries={} ids shared with the engine {same}/{} | u8: exact {:.0} | split: low nibbles {:.0} ({:.2}% of docs), exact {:.0}",
            qs.len(),
            qs.len() * K,
            per(used[0][1]),
            per(used[1][0]),
            100.0 * per(used[1][0]) / n as f64,
            per(used[1][1])
        );

        let dist = [0, 1024, 2048, 4096];
        let arms: Vec<(String, u8, usize)> = std::iter::once(("engine".into(), 0, 0))
            .chain(dist.iter().map(|&p| (format!("u8+{p}"), 1, p)))
            .chain(dist.iter().map(|&p| (format!("split+{p}"), 2, p)))
            .collect();
        let mut p50 = vec![Vec::new(); arms.len()];
        for r in 0..rounds {
            for k in 0..arms.len() {
                let k = if r % 2 == 0 { k } else { arms.len() - 1 - k };
                let (_, kind, ahead) = &arms[k];
                let mut us: Vec<f64> = qs
                    .iter()
                    .map(|x| {
                        let t = Instant::now();
                        match kind {
                            0 => drop(black_box(ix.search_f32(x, K, INLINE).unwrap())),
                            1 => drop(black_box(search::<false>(&s, &Query::new(x), *ahead))),
                            _ => drop(black_box(search::<true>(&s, &Query::new(x), *ahead))),
                        }
                        t.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                us.sort_by(f64::total_cmp);
                p50[k].push(us[us.len() / 2]);
            }
        }
        for ((name, ..), v) in arms.iter().zip(&mut p50) {
            let x = v.clone();
            v.sort_by(f64::total_cmp);
            println!(
                "RESULT {name:10} p50={:9.1} us  rounds {x:.0?}",
                v[v.len() / 2]
            );
        }
    }
}
