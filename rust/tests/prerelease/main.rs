//! Adversarial tests of the store's durability, isolation and search answers, too slow for every
//! change: `cargo xtask verify --prerelease`.
//!
//! - `crash`: every power loss the POSIX rules allow, at every file system call of a run.
//! - `history`: concurrent histories checked for durable linearizability.
//! - `faults`: `EIO` and `ENOSPC` at every file system call.
//! - `lazyfs`: `SIGKILL`, then a lost page cache or device cache, on a real mount (Linux).
//! - `fuzz`: random calls and searches against a brute-force store.
//! - `soak`: memory, descriptors, mappings and latency over time.
//!
//! Each test prints `PRERELEASE_SEED=<n>`. The same seed gives the same calls and the same crash
//! points; the schedule of threads is the machine's. A failure writes its trace to
//! `target/prerelease-repro*.json`.
//!
//! Variables: `PRERELEASE_SEED`, `PRERELEASE_SECS` (budget of `fuzz` and `soak`),
//! `PRERELEASE_REPLAY` (a trace of `fuzz` to run instead), `PRERELEASE_REQUIRE_LINUX_FAULTS`
//! (fail instead of skip where a Linux fault device is missing), `PRERELEASE_LAZYFS` and
//! `PRERELEASE_FLAKEY` (the directories that `linux.sh` set up).
//!
//! An ignored test, except `worker::worker`, reproduces an open bug and fails.

#[path = "../common/mod.rs"]
mod common;

mod crash;
mod disk;
mod faults;
mod fuzz;
mod history;
mod lazyfs;
mod ops;
mod soak;
mod sys;
mod worker;

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// SplitMix64.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n`, up to a bias of `n / 2^64`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.word() % n as u64) as usize
    }

    pub fn pick<'a, T>(&mut self, of: &'a [T]) -> &'a T {
        &of[self.below(of.len())]
    }
}

/// The seed of this run, printed.
pub fn seed() -> u64 {
    let seed = std::env::var("PRERELEASE_SEED").map_or_else(
        |_| {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            now.as_nanos() as u64 % 1_000_000_007
        },
        |s| s.parse().expect("PRERELEASE_SEED is a u64"),
    );
    println!("PRERELEASE_SEED={seed}");
    seed
}

/// The budget of a suite that runs for a time, or `default`.
pub fn secs(default: u64) -> u64 {
    std::env::var("PRERELEASE_SECS").map_or(default, |s| {
        s.parse().expect("PRERELEASE_SECS is a number of seconds")
    })
}

/// Whether to skip a test that needs `what`; panics if such tests are required.
pub fn skip(what: &str) {
    assert!(
        std::env::var_os("PRERELEASE_REQUIRE_LINUX_FAULTS").is_none(),
        "--require-linux-faults: {what} is missing"
    );
    println!("SKIPPED (requires Linux + LazyFS/dm-flakey): {what}");
}

/// Write `value` to `target/prerelease-<name>.json` and return the path.
pub fn save(name: &str, value: &impl Serialize) -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&target).unwrap();
    let path = target
        .canonicalize()
        .unwrap()
        .join(format!("prerelease-{name}.json"));
    std::fs::write(&path, serde_json::to_string_pretty(value).unwrap()).unwrap();
    path
}
