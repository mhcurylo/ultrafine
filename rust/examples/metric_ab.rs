//! Unfiltered single-query latency of a store, for A/B runs of two builds.
//! args: docs.f32 queries.f32 dim n_docs label threads scale|plain metrics(l2,dot,cos)
//! `scale`: multiply doc `i` by a factor in 0.5..1.5, so norms vary within every block.

use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::{INLINE, Metric, SearchOptions, UpsertRecord, VerifiedStore, threads_from};

fn read_f32(path: &str, max: usize) -> Vec<f32> {
    use std::io::Read;
    let mut b = Vec::new();
    std::fs::File::open(path)
        .expect("open")
        .take(max as u64 * 4)
        .read_to_end(&mut b)
        .expect("read");
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() -> ultrafine_vec::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dim: usize = a[3].parse().unwrap();
    let n: usize = a[4].parse().unwrap();
    let label = &a[5];
    let ft: usize = a[6].parse().unwrap();
    let scaled = a.get(7).is_some_and(|s| s == "scale");
    let docs = read_f32(&a[1], n * dim);
    let q = read_f32(&a[2], 256 * dim);
    let nq = q.len() / dim;
    assert_eq!(docs.len(), n * dim);

    for (mname, metric) in [
        ("l2", Metric::L2),
        ("dot", Metric::Dot),
        ("cos", Metric::Cosine),
    ] {
        if !a[8].split(',').any(|m| m == mname) {
            continue;
        }
        let store = VerifiedStore::in_memory(Some(dim), metric)?;
        for (c, chunk) in docs.chunks(65_536 * dim).enumerate() {
            let recs = chunk
                .chunks_exact(dim)
                .enumerate()
                .map(|(i, v)| {
                    let id = (c * 65_536 + i) as u64;
                    let s = if scaled {
                        0.5 + (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 16_777_216.0
                    } else {
                        1.0
                    };
                    UpsertRecord::new(v.iter().map(|x| x * s).collect::<Vec<f32>>()).with_id(id)
                })
                .collect();
            store.upsert(recs)?;
        }
        store.compact()?;
        for (tname, th) in [("1T", INLINE), ("FT", threads_from(Some(ft))?)] {
            let opts = SearchOptions::default().with_k(10).with_threads(th);
            let reps = if n * dim > 300_000_000 { 48 } else { 400 };
            let (mut ts, mut h) = (Vec::with_capacity(reps), 0xcbf2_9ce4_8422_2325u64);
            for i in 0..reps + 8 {
                let j = i % nq;
                let t = Instant::now();
                let r = store.search(&q[j * dim..(j + 1) * dim], &opts)?;
                let us = t.elapsed().as_secs_f64() * 1e6;
                if i >= 8 {
                    ts.push(us);
                }
                for x in format!(
                    "{:?}{:?}",
                    r.cert,
                    r.hits
                        .iter()
                        .map(|x| (&x.id, x.raw_score.to_bits()))
                        .collect::<Vec<_>>()
                )
                .bytes()
                {
                    h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
                }
                black_box(r);
            }
            ts.sort_by(f64::total_cmp);
            println!(
                "RESULT {label} {mname}{}_{tname} p50={:.1} p99={:.1} hash={h:016x}",
                if scaled { "_scaled" } else { "" },
                ts[ts.len() / 2],
                ts[ts.len() * 99 / 100]
            );
        }
    }
    Ok(())
}
