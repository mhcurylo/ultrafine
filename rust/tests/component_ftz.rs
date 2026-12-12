//! The ingest boundary must not depend on the thread's floating-point mode. A C extension built
//! with `-ffast-math` can set flush-to-zero / denormals-are-zero (x86 MXCSR, aarch64 FPCR.FZ) in
//! the Python thread that calls us; the stored state must be the same as in a default thread.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use std::hint::black_box;

use serde_json::json;
use ultrafine_vec::{Metric, UpsertRecord, UpsertRecordF64, VerifiedStore};

/// Set or clear FTZ+DAZ (x86) / FZ (aarch64) on the current thread.
///
/// Rust assumes the default environment; this stands in for a foreign library that changed it.
fn set_flush_to_zero(on: bool) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut r: u64;
        std::arch::asm!("mrs {}, fpcr", out(reg) r);
        r = if on { r | (1 << 24) } else { r & !(1 << 24) };
        std::arch::asm!("msr fpcr, {}", in(reg) r);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut m: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut m);
        m = if on { m | 0x8040 } else { m & !0x8040 };
        std::arch::asm!("ldmxcsr [{}]", in(reg) &m);
    }
}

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
    ];
    let store = VerifiedStore::in_memory(Some(dim), Metric::Cosine).unwrap();
    let recs = black_box(f32_rows)
        .into_iter()
        .enumerate()
        .map(|(i, vector)| UpsertRecord {
            id: Some(format!("f32_{i}")),
            doc_id: None,
            vector,
            payload: json!({}),
            sparse: None,
        })
        .collect();
    store.upsert(recs).unwrap();
    let recs = black_box(f64_rows)
        .into_iter()
        .enumerate()
        .map(|(i, vector)| UpsertRecordF64 {
            id: Some(format!("f64_{i}")),
            doc_id: None,
            vector,
            payload: json!({}),
            sparse: None,
        })
        .collect();
    store.upsert_f64(recs).unwrap();
    store.state_hash(None).unwrap()
}

#[test]
fn ingest_is_independent_of_flush_to_zero() {
    let default_mode = state(8);
    set_flush_to_zero(true);
    let ftz = state(8);
    set_flush_to_zero(false);
    assert_eq!(default_mode, ftz);
}
