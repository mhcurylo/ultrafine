//! Prefetch sweep on arm. args: docs.f32 queries.f32 dim label rounds queries
//! One index per process; every setting scans the same pages, in an order rotated per round.
use std::hint::black_box;
use std::time::Instant;
use ultrafine_vec::{INLINE, Threads, VerifiedIndex, threads_from};

fn read_f32(p: &str) -> Vec<f32> {
    let bytes = std::fs::read(p).expect("readable input");
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p) as usize]
}

fn set(hint: usize, dist: usize) {
    #[cfg(target_arch = "aarch64")]
    ultrafine_vec::simd::SCAN_PREFETCH
        .store(dist << 2 | hint, std::sync::atomic::Ordering::Relaxed);
    let _ = (hint, dist);
}

/// GB/s of summing `buf` split over `t` threads: the VM's plain read bandwidth.
fn read_gbs(buf: &[u64], t: usize) -> f64 {
    let s = Instant::now();
    std::thread::scope(|sc| {
        for c in buf.chunks(buf.len().div_ceil(t)) {
            sc.spawn(move || black_box(c.iter().fold(0u64, |a, x| a.wrapping_add(*x))));
        }
    });
    (buf.len() * 8) as f64 / s.elapsed().as_secs_f64() / 1e9
}

fn huge_kb() -> String {
    std::fs::read_to_string("/proc/self/smaps_rollup")
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with("AnonHugePages") || l.starts_with("Rss"))
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join(", ")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a[3].parse().expect("dim");
    let rounds: usize = a[5].parse().expect("rounds");
    let ix = {
        let docs = read_f32(&a[1]);
        VerifiedIndex::from_f32_in_memory(d, &docs).expect("index")
    };
    let q = read_f32(&a[2]);
    let nq = (q.len() / d).min(a[6].parse().expect("queries"));
    let pool = |t| threads_from(Some(t)).expect("threads");
    let (four, eight): (Threads, Threads) = (pool(4), pool(8));
    println!("# {} n={} d={d} nq={nq} {}", a[4], ix.len(), huge_kb());

    // Off twice: the spread between the two is the noise floor.
    let mut settings = vec![("off", 0, 0), ("off2", 0, 0)];
    for dist in [1024, 2048, 4096, 8192] {
        settings.push(("l1", 1, dist));
    }
    for dist in [8192, 16384] {
        settings.push(("l2", 2, dist));
    }

    let run = |th: Threads, i: usize| {
        ix.search_f32(&q[i * d..(i + 1) * d], 10, th)
            .expect("search")
    };
    set(0, 0);
    let want: Vec<_> = (0..nq)
        .map(|i| {
            let r = run(INLINE, i);
            (r.indices, r.raw_scores_i64, r.cert)
        })
        .collect();
    let probe = vec![1u64; 125_000_000];
    println!("label,threads,round,setting,dist,p50_ms,p90_ms,read_gbs");
    for r in 0..rounds {
        for (tn, th) in [(1usize, INLINE), (4, four), (8, eight)] {
            for s in 0..settings.len() {
                let (name, hint, dist) = settings[(s + r) % settings.len()];
                let gbs = read_gbs(&probe, tn);
                set(hint, dist);
                run(th, 0);
                let mut ms = Vec::with_capacity(nq);
                for (i, w) in want.iter().enumerate() {
                    let t = Instant::now();
                    let got = run(th, i);
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!((&got.indices, &got.raw_scores_i64), (&w.0, &w.1));
                    assert_eq!(got.cert, w.2);
                }
                let (p50, p90) = (pct(&mut ms, 0.5), pct(&mut ms, 0.9));
                println!("{},{tn},{r},{name},{dist},{p50:.3},{p90:.3},{gbs:.1}", a[4]);
            }
        }
    }
}
