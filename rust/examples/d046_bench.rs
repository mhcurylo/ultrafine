//! D-046 bench: the same exact rows searched with rotated progressive codes and with the
//! unrotated codes (identical results asserted). Inputs: raw little-endian `f32` files.
//! Usage: d046_bench <docs.f32> <queries.f32> <dim> <exact.bin>
use std::time::Instant;
use ultrafine_vec::VerifiedIndex;

fn read_f32(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn time(
    idx: &VerifiedIndex,
    qs: &[f32],
    dim: usize,
    parallel: bool,
) -> (f64, f64, Vec<Vec<usize>>) {
    let mut xs = Vec::new();
    let mut res = Vec::new();
    for rep in 0..4 {
        for q in qs.chunks(dim) {
            let t0 = Instant::now();
            let r = idx.search_f32(q, 10, parallel).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if rep > 0 {
                xs.push(dt);
            } else {
                res.push(r.indices);
            }
        }
    }
    xs.sort_by(f64::total_cmp);
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    (xs[xs.len() / 2], mean, res)
}

fn split(idx: &VerifiedIndex, qs: &[f32], dim: usize) -> String {
    let mut t = [0u64; 5];
    let mut nsurv = 0usize;
    let nq = qs.len() / dim;
    for q in qs.chunks(dim) {
        let (r, p) = idx.search_f32_timed(q, 10, false).unwrap();
        for (a, b) in
            t.iter_mut()
                .zip([p.prepare_ns, p.scan_ns, p.refine_ns, p.exact_ns, p.total_ns])
        {
            *a += b;
        }
        nsurv += r.cert.exact_reads_performed;
    }
    let f = |x: u64| x as f64 / nq as f64 / 1e3;
    format!(
        "prep {:.0}us scan {:.0}us refine {:.0}us exact {:.0}us total {:.0}us cand {:.0}",
        f(t[0]),
        f(t[1]),
        f(t[2]),
        f(t[3]),
        f(t[4]),
        nsurv as f64 / nq as f64
    )
}

#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
}

fn main() {
    // USER_INTERACTIVE: P cores even when launched from a background shell (threads inherit).
    #[cfg(target_os = "macos")]
    unsafe {
        if std::env::var("NOQOS").is_err() {
            pthread_set_qos_class_self_np(0x21, 0);
        }
    }
    ultrafine_vec::set_fsync_enabled(false);
    let a: Vec<String> = std::env::args().collect();
    let dim: usize = a[3].parse().unwrap();
    let qs = read_f32(&a[2]);
    let dir = std::path::PathBuf::from(format!("{}.idx", a[1]));
    let t0 = Instant::now();
    let idx = if dir.join("index.ufv").exists() {
        VerifiedIndex::load(&dir, false).unwrap()
    } else {
        let docs = read_f32(&a[1]);
        let idx = VerifiedIndex::from_f32_mmap(dim, &docs, std::path::Path::new(&a[4])).unwrap();
        drop(docs);
        let idx = idx.with_fitted_basis();
        idx.save(&dir).unwrap();
        idx
    };
    let build = t0.elapsed().as_secs_f64();
    let b = idx.basis().map_or(0, |b| b.gamma());
    println!(
        "n={} dim={dim} build {build:.1}s basis={} gamma={b} nq={}",
        idx.len(),
        idx.basis().is_some(),
        qs.len() / dim
    );
    println!("rotated split: {}", split(&idx, &qs, dim));
    if let Some(e) = idx.estimate_levels(10, 32) {
        println!(
            "estimate: W {:.3} prep {:.0}us levels {:.0}us flat {:.0}us -> predicted 1T {:.2}x",
            e.work_fraction,
            e.prep_us,
            e.levels_us,
            e.flat_us,
            e.speedup()
        );
    }
    let rot = [time(&idx, &qs, dim, false), time(&idx, &qs, dim, true)];
    let t1 = Instant::now();
    let idx = idx.with_basis(None);
    println!("requantize to identity {:.1}s", t1.elapsed().as_secs_f64());
    println!("flat    split: {}", split(&idx, &qs, dim));
    let flat = [time(&idx, &qs, dim, false), time(&idx, &qs, dim, true)];
    for (i, name) in ["1T", "par"].iter().enumerate() {
        assert_eq!(rot[i].2, flat[i].2, "results differ");
        println!(
            "{name}: rotated p50 {:.3} mean {:.3} | flat p50 {:.3} mean {:.3} ms | speedup p50 {:.2}x",
            rot[i].0,
            rot[i].1,
            flat[i].0,
            flat[i].1,
            flat[i].0 / rot[i].0
        );
    }
}
