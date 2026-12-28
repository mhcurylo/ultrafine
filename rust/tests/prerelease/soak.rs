//! Writes, deletes, searches and maintenance for a time, with what the process holds sampled.
//!
//! The live rows stay about as many, so memory, descriptors and mapped files must too. The first
//! fifth of the samples is warm-up; the last third is compared with the third after it. The samples
//! go to `target/prerelease-soak.json`.

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tempfile::TempDir;
use ultrafine_vec::{
    FilterExpr, FsyncPolicy, SearchOptions, UpsertRecord, VerifiedStore, payload, set_fsync_enabled,
};

use crate::common::ids::rid;
use crate::common::model::sparse;
use crate::{Rng, save, secs, seed};

const DIM: usize = 64;
const ROWS: usize = 20_000;

#[derive(Clone, Debug, Serialize)]
struct Sample {
    at_secs: f64,
    /// Resident memory; on Linux without file pages, which the kernel keeps as it likes.
    rss_mib: f64,
    descriptors: usize,
    /// Mapped files of the store.
    mapped: usize,
    rows: usize,
    tombstone_ratio: f64,
    searches: usize,
    p99_ms: f64,
}

#[cfg(target_os = "linux")]
fn rss_mib() -> f64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let anon = status.lines().find_map(|l| l.strip_prefix("RssAnon:"));
    let kib = anon.unwrap().trim().trim_end_matches(" kB");
    kib.parse::<f64>().unwrap() / 1024.0
}

#[cfg(not(target_os = "linux"))]
fn rss_mib() -> f64 {
    let pid = std::process::id().to_string();
    let mut ps = std::process::Command::new("ps");
    let out = ps.args(["-o", "rss=", "-p", &pid]).output().unwrap().stdout;
    let kib = String::from_utf8(out).unwrap();
    kib.trim().parse::<f64>().unwrap() / 1024.0
}

fn descriptors() -> usize {
    fs::read_dir("/dev/fd").unwrap().count()
}

/// Mappings of files under `dir`, removed ones included.
fn mapped(dir: &Path) -> usize {
    let dir = dir.canonicalize().unwrap();
    let dir = dir.to_str().unwrap();
    let text = if cfg!(target_os = "linux") {
        fs::read_to_string("/proc/self/maps").unwrap()
    } else {
        // `txt` is what lsof calls a mapped file.
        let pid = std::process::id().to_string();
        let mut lsof = std::process::Command::new("lsof");
        let out = lsof.args(["-a", "-d", "txt", "-p", &pid]).output().unwrap();
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    text.lines().filter(|l| l.contains(dir)).count()
}

fn now_ms() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    now.as_millis() as u64
}

fn vector(rng: &mut Rng) -> Vec<f32> {
    (0..DIM).map(|_| rng.below(2000) as f32 - 999.5).collect()
}

fn records(rng: &mut Rng, ids: impl Iterator<Item = usize>) -> Vec<UpsertRecord> {
    ids.map(|i| {
        let mut p = payload!({"tenant": format!("t{}", i % 20), "n": rng.below(1000)});
        if rng.below(10) == 0 {
            let at = now_ms() + rng.below(5000) as u64;
            p.insert("expires_at_ms".into(), at.into());
        }
        UpsertRecord::new(vector(rng))
            .with_id(rid(format!("r{i}")))
            .with_doc_id(format!("d{}", i / 8))
            .with_sparse(sparse(i))
            .with_payload(p)
    })
    .collect()
}

fn median(of: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = of.collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn nothing_grows() {
    let _serial = crate::common::threads::serial();
    let seed = seed();
    let life = Duration::from_secs(secs(60).max(10));
    let every = (life / 20).min(Duration::from_secs(15));
    set_fsync_enabled(true);
    let tmp = TempDir::new().unwrap();
    let before = descriptors();
    let s = VerifiedStore::options()
        .dim(DIM)
        .fsync_policy(FsyncPolicy::GroupCommit)
        .open_or_create(tmp.path().join("s"))
        .unwrap();
    s.upsert(records(&mut Rng::new(seed), 0..ROWS)).unwrap();
    s.checkpoint().unwrap();

    let stop = AtomicBool::new(false);
    let times: Mutex<Vec<Duration>> = Mutex::default();
    let mut samples: Vec<Sample> = Vec::new();
    thread::scope(|t| {
        let (s, stop, times) = (&s, &stop, &times);
        for w in 0..2 {
            t.spawn(move || {
                let mut rng = Rng::new(seed + 1 + w);
                while !stop.load(Relaxed) {
                    let from = rng.below(ROWS - 64);
                    if rng.below(4) == 0 {
                        s.delete_by_doc_id(&format!("d{}", from / 8)).unwrap();
                    } else {
                        let n = 1 + rng.below(64);
                        s.upsert(records(&mut rng, from..from + n)).unwrap();
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            });
        }
        for r in 0..2 {
            t.spawn(move || {
                let mut rng = Rng::new(seed + 10 + r);
                while !stop.load(Relaxed) {
                    let q = vector(&mut rng);
                    let tenant = format!("t{}", rng.below(20));
                    let filter = (rng.below(2) == 0).then(|| FilterExpr::eq("tenant", tenant));
                    let opts = SearchOptions::default().with_filter(filter);
                    let start = Instant::now();
                    let view = s.view().unwrap();
                    let hits = view.search(&q, &opts).unwrap().hits;
                    times.lock().unwrap().push(start.elapsed());
                    assert_eq!(hits.len(), 10);
                    if rng.below(200) == 0 {
                        // A reader that keeps an old version for a while.
                        thread::sleep(Duration::from_millis(300));
                        assert_eq!(view.search(&q, &opts).unwrap().hits, hits);
                    }
                }
            });
        }
        t.spawn(move || {
            for i in 1.. {
                if stop.load(Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(200));
                s.purge_expired().unwrap();
                if i % 40 == 0 {
                    s.compact().unwrap();
                } else {
                    s.checkpoint().unwrap();
                }
            }
        });
        let start = Instant::now();
        while start.elapsed() < life {
            thread::sleep(every);
            let mut took = std::mem::take(&mut *times.lock().unwrap());
            took.sort();
            let info = s.info();
            let slots = (info.count + info.tombstones).max(1);
            samples.push(Sample {
                at_secs: start.elapsed().as_secs_f64(),
                rss_mib: rss_mib(),
                descriptors: descriptors(),
                mapped: mapped(tmp.path()),
                rows: info.count,
                tombstone_ratio: info.tombstones as f64 / slots as f64,
                searches: took.len(),
                p99_ms: took
                    .get(took.len() * 99 / 100)
                    .map_or(0.0, |d| d.as_secs_f64() * 1e3),
            });
        }
        stop.store(true, Relaxed);
    });
    let path = save(
        "soak",
        &serde_json::json!({"seed": seed, "samples": samples}),
    );

    let warm = &samples[samples.len() / 5..];
    let third = warm.len() / 3;
    let (first, last) = (&warm[..third], &warm[warm.len() - third..]);
    let compare = |what: &str, of: fn(&Sample) -> f64, factor: f64, slack: f64| {
        let (a, b) = (median(first.iter().map(of)), median(last.iter().map(of)));
        println!("{what}: {a:.2} after warm-up, {b:.2} at the end");
        assert!(
            b <= a * factor + slack,
            "{what} grows: see {}",
            path.display()
        );
    };
    compare("resident MiB", |s| s.rss_mib, 1.25, 32.0);
    compare("descriptors", |s| s.descriptors as f64, 1.0, 8.0);
    compare("mapped files", |s| s.mapped as f64, 1.0, 12.0);
    compare("tombstone ratio", |s| s.tombstone_ratio, 1.0, 0.25);
    compare("p99 ms", |s| s.p99_ms, 3.0, 5.0);

    // With no reader left, only files of the current version are mapped, and closing frees all.
    assert!(s.verify().unwrap().is_ok());
    s.compact().unwrap();
    let live = mapped(tmp.path());
    assert!(live <= 8, "{live} files of one generation are mapped");
    s.close().unwrap();
    drop(s);
    assert_eq!(mapped(tmp.path()), 0, "files stay mapped after the store");
    assert!(descriptors() <= before + 1, "descriptors stay open");
}

/// The counters above see a version that is kept.
#[test]
fn control_a_kept_version_is_seen() {
    let _serial = crate::common::threads::serial();
    let mut rng = Rng::new(seed());
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("s");
    let s = VerifiedStore::options()
        .dim(DIM)
        .open_or_create(&dir)
        .unwrap();
    let mut kept = Vec::new();
    let mut seen = Vec::new();
    for _ in 0..4 {
        s.upsert(records(&mut rng, 0..2000)).unwrap();
        s.compact().unwrap();
        kept.push(s.view().unwrap());
        seen.push(mapped(tmp.path()));
    }
    assert!(seen.is_sorted_by(|a, b| a < b), "{seen:?}");
    drop(kept);
    assert!(mapped(tmp.path()) <= seen[0], "old versions stay mapped");
}
