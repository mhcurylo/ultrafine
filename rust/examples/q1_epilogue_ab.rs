//! One build's side of D-159's kill test; `bench/kill_q1_epilogue.py` builds two commits and runs
//! them in alternation. Prints p50 and p10 in us per cell and a hash of 16 results (hits, raw
//! scores, certificates). `ctl_*` cells do not run the `Q=1` full-scan kernel.
//!
//! ```sh
//! cargo run --release -p ultrafine-vec --features __internals --example q1_epilogue_ab -- \
//!     docs.f32 queries.f32 DIM cos|l2 LABEL THREADS
//! ```

use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::simd::SimdTier;
use ultrafine_vec::{
    INLINE, Metric, SearchOptions, Threads, UpsertRecord, VerifiedIndex, VerifiedStore,
    threads_from,
};

fn rd(p: &str) -> Vec<f32> {
    let bytes = std::fs::read(p).unwrap();
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}
fn mix(h: &mut u64, s: &str) {
    for b in s.bytes() {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
}
/// `call(i)` runs query `i` and returns what must not change between builds.
fn cell(label: &str, name: &str, ms: f64, mut call: impl FnMut(usize) -> String) {
    let mut h = 0xcbf29ce484222325u64;
    for i in 0..16 {
        mix(&mut h, &call(i));
    }
    let (mut v, s, mut i) = (vec![], Instant::now(), 0);
    while i < 15 || s.elapsed().as_secs_f64() * 1e3 < ms {
        let t = Instant::now();
        black_box(call(i));
        v.push(t.elapsed().as_secs_f64() * 1e6);
        i += 1;
    }
    v.sort_by(f64::total_cmp);
    println!(
        "RESULT {label} {name} p50={:.2} p10={:.2} n={i} hash={h:016x}",
        v[v.len() / 2],
        v[v.len() / 10]
    );
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (docs, q) = (rd(&a[1]), rd(&a[2]));
    let (d, l2, label): (usize, bool, &str) = (a[3].parse().unwrap(), a[4] == "l2", &a[5]);
    let ft: usize = a[6].parse().unwrap();
    let (n, nq) = (docs.len() / d, q.len() / d);
    let full: Threads = threads_from(Some(ft)).unwrap();
    println!(
        "INFO {label} n={n} d={d} ft={ft} tier={:?}",
        SimdTier::detect()
    );
    let qv = |i: usize| &q[(i % nq) * d..(i % nq + 1) * d];
    let threads = [("1T", INLINE), ("FT", full)];
    if l2 {
        let recs = docs
            .chunks_exact(d)
            .enumerate()
            .map(|(i, v)| UpsertRecord::new(v.to_vec()).with_id(i as u64))
            .collect();
        let st = VerifiedStore::in_memory(Some(d), Metric::L2).unwrap();
        st.upsert(recs).unwrap();
        st.compact().unwrap();
        for (t, th) in threads {
            let mut o = SearchOptions::default();
            o.threads = th;
            cell(label, &format!("q1_{t}"), 1500.0, |i| {
                format!("{:?}", st.search(qv(i), &o).unwrap())
            });
        }
        return;
    }
    let ix = VerifiedIndex::from_f32_in_memory(d, &docs).unwrap();
    drop(docs);
    let show = |r: &ultrafine_vec::SearchResult| {
        format!("{:?}{:?}{:?}", r.indices, r.raw_scores_i64, r.cert)
    };
    for (t, th) in threads {
        cell(label, &format!("q1_{t}"), 1500.0, |i| {
            show(&ix.search_f32(qv(i), 10, th).unwrap())
        });
    }
    let ids: Vec<usize> = (0..n).step_by(100).collect();
    cell(label, "ctl_filt1pct_1T", 400.0, |i| {
        show(&ix.search_filtered_f32(qv(i), &ids, 10, INLINE).unwrap())
    });
    let b8: Vec<f32> = q[..8 * d].to_vec();
    cell(label, "ctl_q8_FT", 800.0, |_| {
        ix.search_batch_f32(&b8, 10, full)
            .unwrap()
            .iter()
            .map(show)
            .collect()
    });
}
