//! The ingest boundary must not depend on the thread's floating-point mode. A C extension built
//! with `-ffast-math` can set flush-to-zero / denormals-are-zero (x86 MXCSR, aarch64 FPCR.FZ) in
//! the Python thread that calls us; the stored state must be the same as in a default thread.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use crate::ids;
use ids::rid;

use std::hint::black_box;

use ultrafine_vec::engine::u_sq_bound;
use ultrafine_vec::quantize_weights;
use ultrafine_vec::{Metric, UpsertRecord, VerifiedStore};

/// Enable FTZ+DAZ (x86) / FZ (aarch64) on the current thread until dropped.
///
/// Rust assumes the default environment; this stands in for a foreign library that changed it.
struct FlushToZeroGuard {
    #[cfg(target_arch = "aarch64")]
    saved: u64,
    #[cfg(target_arch = "x86_64")]
    saved: u32,
}

impl FlushToZeroGuard {
    fn enable() -> Self {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: saves `fpcr` and sets FZ (bit 24) on this thread; `Drop` restores it.
        unsafe {
            let saved: u64;
            std::arch::asm!("mrs {}, fpcr", out(reg) saved);
            let ftz = saved | (1 << 24);
            std::arch::asm!("msr fpcr, {}", in(reg) ftz);
            Self { saved }
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: saves `mxcsr` and sets FTZ+DAZ on this thread; `Drop` restores it.
        unsafe {
            let mut saved: u32 = 0;
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut saved);
            let ftz = saved | 0x8040;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &ftz);
            Self { saved }
        }
    }
}

impl Drop for FlushToZeroGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: restores the `fpcr` saved by `enable`.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) self.saved);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: restores the `mxcsr` saved by `enable`.
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &self.saved);
        }
    }
}

/// `2^-511`: its square is `f64::MIN_POSITIVE`, the smallest normal.
const TWO_POW_M511: f64 = f64::from_bits(512 << 52);
/// The next `f64` below `2^-511`: normal, but its square rounds to a subnormal.
const BELOW_TWO_POW_M511: f64 = f64::from_bits((512 << 52) - 1);

fn state(dim: usize) -> [u8; 32] {
    let tiny32 = f32::from_bits(1); // smallest subnormal f32
    let f32_rows: Vec<Vec<f32>> = vec![
        vec![tiny32; dim],                                   // all subnormal
        [vec![2.0e-38_f32], vec![tiny32; dim - 1]].concat(), // one normal, rest subnormal
        [vec![0.5_f32], vec![-tiny32; dim - 1]].concat(),
    ];
    let f64_rows: Vec<Vec<f64>> = vec![
        vec![1.0e-160; dim], // squares underflow into f64 subnormals
        vec![f64::from_bits(3); dim],
        [vec![1.0e-150], vec![1.0e-170; dim - 1]].concat(),
        [vec![TWO_POW_M511], vec![BELOW_TWO_POW_M511; dim - 1]].concat(),
    ];
    let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
    let recs = black_box(f32_rows)
        .into_iter()
        .enumerate()
        .map(|(i, vector)| UpsertRecord::new(vector).with_id(rid(format!("f32_{i}"))))
        .collect();
    store.upsert(recs).unwrap();
    let recs = black_box(f64_rows)
        .into_iter()
        .enumerate()
        .map(|(i, vector)| UpsertRecord::<f64>::new(vector).with_id(rid(format!("f64_{i}"))))
        .collect();
    store.upsert(recs).unwrap();
    store.state_hash(None).unwrap()
}

#[test]
fn ingest_is_independent_of_flush_to_zero() {
    let default_mode = state(8);
    let ftz = {
        let _ftz = FlushToZeroGuard::enable();
        state(8)
    };
    assert_eq!(default_mode, ftz);
}

/// A coordinate whose square would be subnormal is dropped from the norm and from the codes
/// alike; dropping it from the norm only would give `[a, b, b, b, b]` five codes of `32767`.
#[test]
fn tiny_f64_coordinates_keep_unit_length() {
    for dim in [2, 5] {
        let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
        let vector = [vec![TWO_POW_M511], vec![BELOW_TWO_POW_M511; dim - 1]].concat();
        store
            .upsert(vec![UpsertRecord::<f64>::new(vector).with_id(rid("x"))])
            .unwrap();
        let page = store.list_page(None, 1, None, true).unwrap();
        let codes = &page.vectors.unwrap()[0].codes;
        let u_sq: u64 = codes
            .iter()
            .map(|&c| (i64::from(c) * i64::from(c)) as u64)
            .sum();
        assert!(u_sq <= u_sq_bound(dim), "dim {dim}: U_d = {u_sq}");
        assert_eq!(codes[0], 32767);
        assert!(codes[1..].iter().all(|&c| c == 0));
    }
}

#[test]
fn negative_subnormal_sparse_weight_is_independent_of_flush_to_zero() {
    let w = [-f64::from_bits(1), 0.5];
    let default_mode = quantize_weights(vec![1, 2], black_box(&w), 100).map_err(|e| e.to_string());
    let ftz = {
        let _ftz = FlushToZeroGuard::enable();
        quantize_weights(vec![1, 2], black_box(&w), 100).map_err(|e| e.to_string())
    };
    assert_eq!(default_mode, ftz);
}
