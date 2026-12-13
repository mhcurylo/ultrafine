//! Roadmap 11 remainder: Linux I/O kill tests (run by `.github/workflows/linux-io-bench.yml`).
//!
//! `linux_io_bench <dir> <n> <dim> <n_queries> warm|cold`
//!
//! Builds (once) a clustered synthetic index with an mmap-backed exact store, then runs
//! single-threaded `k = 10` queries and prints median pass timings. `cold` drops the
//! page cache before every query (`sudo`), so the exact reads (`exact_ns`) hit the disk; the
//! in-RAM code arrays (`scan_ns`) are unaffected. Hugepages are toggled outside, via
//! `/sys/kernel/mm/transparent_hugepage/enabled`.

use std::path::Path;
use std::process::Command;
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::INLINE;

fn lcg(s: &mut u64) -> f32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

fn median(mut v: Vec<u64>) -> f64 {
    v.sort_unstable();
    v[v.len() / 2] as f64 / 1e6
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let (n, dim, nq): (usize, usize, usize) = (
        a[2].parse().unwrap(),
        a[3].parse().unwrap(),
        a[4].parse().unwrap(),
    );
    let cold = a[5] == "cold";
    let n_centres = 1000;
    let mut s = 7u64;
    let centres: Vec<f32> = (0..n_centres * dim).map(|_| lcg(&mut s)).collect();
    if !dir.join("index.ufv").exists() {
        let mut docs = Vec::with_capacity(n * dim);
        for i in 0..n {
            let c = &centres[(i % n_centres) * dim..][..dim];
            docs.extend(c.iter().map(|&x| x + 0.35 * lcg(&mut s)));
        }
        std::fs::create_dir_all(dir).unwrap();
        let tmp = dir.join("build_exact.tmp");
        let idx = VerifiedIndex::from_f32_mmap(dim, &docs, &tmp).unwrap();
        idx.save(dir).unwrap();
        drop(idx);
        let _ = std::fs::remove_file(tmp);
    }
    let idx = VerifiedIndex::load(dir, true).unwrap();
    let queries: Vec<Vec<f32>> = (0..nq)
        .map(|i| {
            let c = &centres[((i * 37) % n_centres) * dim..][..dim];
            c.iter().map(|&x| x + 0.35 * lcg(&mut s)).collect()
        })
        .collect();
    // Warm-up (also faults the code arrays in).
    for q in queries.iter().take(5) {
        idx.search_f32(q, 10, INLINE).unwrap();
    }
    let (mut scan, mut exact, mut total, mut reads) = (vec![], vec![], vec![], vec![]);
    for q in &queries {
        if cold {
            let ok = Command::new("sudo")
                .args(["sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"])
                .status()
                .map(|st| st.success())
                .unwrap_or(false);
            assert!(ok, "drop_caches failed");
        }
        let (r, t) = idx.search_f32_timed(q, 10, INLINE).unwrap();
        scan.push(t.scan_ns);
        exact.push(t.exact_ns);
        total.push(t.total_ns);
        reads.push(r.cert.exact_reads_performed as u64);
    }
    println!(
        "n={n} dim={dim} q={nq} {}: scan {:.3} ms | exact {:.3} ms | total {:.3} ms | exact reads {} (median)",
        if cold { "cold" } else { "warm" },
        median(scan),
        median(exact),
        median(total),
        {
            reads.sort_unstable();
            reads[reads.len() / 2]
        }
    );
    // Linux: how much of this process is backed by transparent hugepages.
    if let Ok(r) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        if let Some(l) = r.lines().find(|l| l.starts_with("AnonHugePages")) {
            println!("  {}", l.split_whitespace().collect::<Vec<_>>().join(" "));
        }
    }
}
