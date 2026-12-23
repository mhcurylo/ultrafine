//! Throwaway: per-pass split. args: docs.f32 queries.f32 dim
use std::time::Instant; use ultrafine_vec::*;
fn med(mut v: Vec<f64>) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }
fn rd(p: &str) -> Vec<f32> { std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[3].parse().unwrap();
    let (docs, q) = (rd(&a[1]), rd(&a[2])); let nq = q.len() / d;
    let tmp = std::env::temp_dir().join(format!("pass_split_{}", std::process::id()));
    for (nm, ix) in [("ram ", VerifiedIndex::from_f32_in_memory(d, &docs).unwrap()), ("mmap", VerifiedIndex::from_f32_mmap(d, &docs, &tmp).unwrap())] {
        let (mut w, mut r, mut e, mut s, mut b) = (vec![], vec![], vec![], vec![], vec![]);
        for i in 0..3 * nq { let qq = &q[(i % nq) * d..(i % nq + 1) * d]; let t = Instant::now(); let (res, p) = ix.search_f32_timed(qq, 10, INLINE).unwrap();
            if i < nq { continue; }
            w.push(t.elapsed().as_nanos() as f64 / 1e3); r.push(p.refine_ns as f64 / 1e3); e.push(p.exact_ns as f64 / 1e3); s.push(p.prepare_ns as f64 / 1e3); b.push(res.cert.exact_reads_performed as f64); }
        println!("{nm} median us: total {:.0} stage1 {:.0} refine {:.1} exact {:.1}; exact reads {}", med(w), med(s), med(r), med(e), med(b));
    }
    let _ = std::fs::remove_file(tmp);
}
