//! Roadmap 14 kill test: single-record upsert throughput with `EveryOp` fsync, 1 vs N writers.
//!
//! `wal_concurrency <dir> <threads> <ops_per_thread>`

use std::sync::Arc;
use std::time::Instant;
use ultrafine_vec::{FsyncPolicy, Metric, StoreConfig, UpsertRecord, VerifiedStore};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let (threads, per): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    // Examples build with dev-deps (`test-nosync`): turn real barriers back on.
    ultrafine_vec::set_fsync_enabled(true);
    let _ = std::fs::remove_dir_all(&dir);
    let store = Arc::new(
        VerifiedStore::open_or_create_with_config(
            "w",
            &dir,
            Some(64),
            Metric::Cosine,
            true,
            false,
            StoreConfig::default()
                .with_fsync_policy(match a.get(4).map(String::as_str) {
                    Some(p) => FsyncPolicy::from_str_name(
                        p,
                        a.get(5).map_or(64, |b| b.parse().unwrap()),
                        None,
                    )
                    .unwrap(),
                    None => FsyncPolicy::EveryOp,
                })
                .with_wal_max_ops(1 << 30)
                .with_wal_max_bytes(1 << 40),
        )
        .unwrap(),
    );
    store
        .upsert(vec![UpsertRecord {
            id: Some("seed".into()),
            doc_id: None,
            vector: vec![1.0; 64],
            payload: serde_json::json!({}),
            sparse: None,
        }])
        .unwrap();
    let t = Instant::now();
    std::thread::scope(|s| {
        for th in 0..threads {
            let store = store.clone();
            s.spawn(move || {
                for i in 0..per {
                    let mut v = vec![0.5f32; 64];
                    v[(th + i) % 64] = 1.0;
                    store
                        .upsert(vec![UpsertRecord {
                            id: Some(format!("t{th}_{i}")),
                            doc_id: None,
                            vector: v,
                            payload: serde_json::json!({"i": i}),
                            sparse: None,
                        }])
                        .unwrap();
                }
            });
        }
    });
    let secs = t.elapsed().as_secs_f64();
    println!(
        "threads={threads} ops={} {:.0} ops/s ({:.1} us/op)",
        threads * per,
        (threads * per) as f64 / secs,
        secs * 1e6 / (threads * per) as f64
    );
}
