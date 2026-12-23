//! Cost of a keyword index over near-unique or repeated keys, inside a store: index bytes, bulk
//! upsert, `eq`, `in` and `ne` latency, and single-row writes with and without a held view.
//!
//! `keyword_index <mem|disk> <rows> <distinct keys> <dim> <text bytes>` prints one JSON line. It
//! uses the public API only, so the same file runs against another commit for an A/B comparison.
//!
//! `disk` reloads the store after the bulk load, so payloads are parsed from `payloads.bin`.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, SearchOptions, UpsertRecord, VerifiedStore, payload,
};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to `System`, only counting requested bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size(), Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn key(i: u64) -> String {
    let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{:08x}-{:04x}-4000-8000-{:012x}", h >> 32, h & 0xFFFF, i)
}

fn vector(i: u64, dim: usize) -> Vec<f32> {
    let mut x = i.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
    (0..dim)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

fn record(id: u64, k: u64, dim: usize, text: &str) -> UpsertRecord<f32> {
    UpsertRecord::new(vector(id, dim))
        .with_id(id)
        .with_payload(payload!({"uid": key(k), "text": text}))
}

/// `(p50, p99, max)` in microseconds.
fn quantiles(mut ns: Vec<u64>) -> (f64, f64, f64) {
    ns.sort_unstable();
    let at = |q: f64| ns[((ns.len() - 1) as f64 * q) as usize] as f64 / 1e3;
    (at(0.5), at(0.99), at(1.0))
}

fn timed(n: u64, mut f: impl FnMut(u64)) -> (f64, f64, f64) {
    quantiles(
        (0..n)
            .map(|i| {
                let t = Instant::now();
                f(i);
                t.elapsed().as_nanos() as u64
            })
            .collect(),
    )
}

fn main() -> ultrafine_vec::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let disk = args[0] == "disk";
    let n: u64 = args[1].parse().expect("rows");
    let keys: u64 = args[2].parse().expect("distinct keys");
    let dim: usize = args[3].parse().expect("dim");
    let text = "lorem ipsum ".repeat(args[4].parse::<usize>().expect("text bytes") / 12);
    let dir = tempfile::tempdir()?;
    let options = || {
        VerifiedStore::options()
            .dim(dim)
            .metric(Metric::Cosine)
            .auto_compact_tombstone_ratio(None)
    };
    let mut store = if disk {
        options().create(dir.path().join("s"))?
    } else {
        options().in_memory()?
    };
    store.create_payload_index("uid", FieldIndexType::Keyword)?;

    let mut upsert_s = 0.0;
    for lo in (0..n).step_by(10_000) {
        let batch: Vec<_> = (lo..(lo + 10_000).min(n))
            .map(|i| record(i, i % keys, dim, &text))
            .collect();
        let t = Instant::now();
        store.upsert(batch)?;
        upsert_s += t.elapsed().as_secs_f64();
    }

    // Index bytes as the bulk load left them, then as a build over existing rows leaves them.
    let with = LIVE.load(Relaxed);
    store.drop_payload_index("uid")?;
    let loaded_mb = (with - LIVE.load(Relaxed)) as f64 / 1e6;
    let without = LIVE.load(Relaxed);
    let t = Instant::now();
    store.create_payload_index("uid", FieldIndexType::Keyword)?;
    let build_s = t.elapsed().as_secs_f64();
    let built_mb = (LIVE.load(Relaxed) - without) as f64 / 1e6;

    if disk {
        store.checkpoint()?;
        store.close()?;
        drop(store);
        store = options().load(dir.path().join("s"))?;
    }

    let pick = |i: u64| key(i.wrapping_mul(7_368_787) % keys);
    let per_key = (n / keys) as usize;
    let new_key = |i: u64| {
        if keys == n {
            i
        } else {
            i.wrapping_mul(31) % keys
        }
    };
    let q = vector(n + 1, dim);
    let opts = |f: FilterExpr| {
        SearchOptions::default()
            .with_k(10)
            .with_threads(std::num::NonZero::new(1))
            .with_filter(f)
    };
    for i in 0..20_000 {
        assert_eq!(store.count(Some(&FilterExpr::eq("uid", pick(i))))?, per_key);
    }
    let eq_opts: Vec<_> = (0..50_000)
        .map(|i| opts(FilterExpr::eq("uid", pick(i + 20_000))))
        .collect();
    let eq_search = timed(50_000, |i| {
        let r = store.search(&q, &eq_opts[i as usize]).expect("search");
        assert_eq!(r.hits.len(), per_key.min(10));
    });
    let eqs: Vec<_> = (0..50_000)
        .map(|i| FilterExpr::eq("uid", pick(i + 70_000)))
        .collect();
    let eq_count = timed(50_000, |i| {
        assert_eq!(store.count(Some(&eqs[i as usize])).expect("count"), per_key);
    });
    let ins: Vec<_> = (0..2_000)
        .map(|i| {
            opts(FilterExpr::In {
                key: "uid".into(),
                values: (0..100).map(|j| pick(i * 100 + j).into()).collect(),
            })
        })
        .collect();
    let in_search = timed(2_000, |i| {
        assert_eq!(
            store
                .search(&q, &ins[i as usize])
                .expect("search")
                .hits
                .len(),
            10
        );
    });
    let ne = opts(FilterExpr::ne("uid", pick(3)));
    let ne_search = timed(100, |_| {
        store.search(&q, &ne).expect("search");
    });

    // Single-row updates to new keys. A held view sends them to the Delta; the write that brings
    // it to 16 Ki slots runs the fold.
    let mut fresh = n;
    let mut write = |held: bool, writes: u64| {
        let mut view = held.then(|| store.view().expect("view"));
        timed(writes, |i| {
            if held && i % 64 == 0 {
                view = Some(store.view().expect("view"));
            }
            fresh += 1;
            store
                .upsert(vec![record(fresh % n, new_key(fresh), dim, &text)])
                .expect("upsert");
        })
    };
    let folding = write(true, 40_000);
    let in_place = write(false, 200_000);

    let t3 = |(a, b, c): (f64, f64, f64)| format!("[{a:.3},{b:.3},{c:.3}]");
    println!(
        "{{\"mode\":\"{}\",\"rows\":{n},\"keys\":{keys},\"dim\":{dim},\"text\":{},\"index_loaded_mb\":{loaded_mb:.1},\
         \"index_built_mb\":{built_mb:.1},\"build_s\":{build_s:.3},\"upsert_s\":{upsert_s:.3},\
         \"eq_search_us\":{},\"eq_count_us\":{},\"in100_search_us\":{},\"ne_search_us\":{},\
         \"write_view_us\":{},\"write_in_place_us\":{}}}",
        args[0],
        text.len(),
        t3(eq_search),
        t3(eq_count),
        t3(in_search),
        t3(ne_search),
        t3(folding),
        t3(in_place),
    );
    Ok(())
}
