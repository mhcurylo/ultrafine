//! Processes killed at random points on devices that lose what was not synced.
//!
//! `linux.sh` sets the devices up and names them in variables:
//! - `PRERELEASE_LAZYFS`: a directory with a LazyFS mount `mnt` and its pipes. LazyFS keeps written
//!   data in a cache of its own until a sync and drops it on command. Renames and new names go
//!   through at once, so it loses data, not names.
//! - `PRERELEASE_FLAKEY`: a directory with an ext4 mount `mnt` on `dm-flakey`. The device drops
//!   every write from the cut on, and the remount replays the journal: what a machine finds after
//!   it lost power, names included.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use crate::worker::Victim;
use crate::{Rng, seed, skip};

pub struct Device {
    pub dir: PathBuf,
    flakey: bool,
}

impl Device {
    /// The device a variable names; `None` after [`skip`] if it is not set.
    pub fn get(var: &str) -> Option<Self> {
        let dir = std::env::var_os(var).map(PathBuf::from);
        if dir.is_none() {
            skip(var);
        }
        dir.map(|dir| Self {
            dir,
            flakey: var == "PRERELEASE_FLAKEY",
        })
    }

    /// An empty directory of the device.
    pub fn fresh(&self, name: &str) -> PathBuf {
        let dir = self.dir.join("mnt").join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        for d in [&dir, &self.dir.join("mnt")] {
            fs::File::open(d).unwrap().sync_all().unwrap();
        }
        dir.join("s")
    }

    /// Run a command of `linux.sh` on a `dm-flakey` device.
    pub fn set(&self, command: &str) {
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/prerelease/linux.sh");
        let done = Command::new("bash")
            .args([script, command])
            .arg(&self.dir)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&done.stderr);
        assert!(done.status.success(), "linux.sh {command}: {err}");
    }

    /// Lose power.
    pub fn cut(&self) {
        if self.flakey {
            return self.set("cut");
        }
        // Open the reply pipe first: LazyFS drops a reply that nobody waits for. It keeps its own
        // end open, so there is no end of file to read to.
        let reply = fs::File::open(self.dir.join("done.fifo")).unwrap();
        fs::write(self.dir.join("faults.fifo"), "lazyfs::clear-cache\n").unwrap();
        let mut done = String::new();
        BufReader::new(reply).read_line(&mut done).unwrap();
        assert!(done.contains("finished"), "LazyFS said {done:?}");
    }
}

/// `cycles` deaths of a store under each policy that promises durable acknowledgements.
fn gauntlet(dev: &Device, cycles: usize) {
    let seed = seed();
    let mut rng = Rng::new(seed);
    for policy in [0, 1] {
        let mut v = Victim::new(dev.fresh("gauntlet"), policy, seed);
        for _ in 0..cycles {
            let life = Duration::from_millis(20 + rng.below(700) as u64);
            v.live(&[], life, || Duration::ZERO, || dev.cut());
        }
        assert!(v.errors.is_empty(), "{:?}", v.errors);
        assert!(v.refused.is_empty(), "{:?}", v.refused);
        assert!(v.acked > cycles, "the workers did nothing");
        println!(
            "policy {policy}: {cycles} deaths, {} calls acknowledged, {} kept unacknowledged",
            v.acked, v.kept
        );
    }
}

#[test]
fn acknowledged_calls_survive_a_lost_page_cache() {
    if let Some(dev) = Device::get("PRERELEASE_LAZYFS") {
        gauntlet(&dev, 40);
    }
}

#[test]
fn acknowledged_calls_survive_a_lost_device_cache() {
    if let Some(dev) = Device::get("PRERELEASE_FLAKEY") {
        gauntlet(&dev, 25);
    }
}

/// A device that loses nothing would pass the tests above.
#[test]
fn control_devices_lose_what_was_not_synced() {
    for var in ["PRERELEASE_LAZYFS", "PRERELEASE_FLAKEY"] {
        let Some(dev) = Device::get(var) else {
            continue;
        };
        let path = dev.fresh("control").with_file_name("file");
        fs::write(&path, b"synced").unwrap();
        fs::File::open(&path).unwrap().sync_all().unwrap();
        fs::File::open(path.parent().unwrap())
            .unwrap()
            .sync_all()
            .unwrap();
        fs::write(&path, b"longer and not synced").unwrap();
        dev.cut();
        let left = fs::read(&path).unwrap();
        assert_ne!(left, b"longer and not synced", "{var} loses nothing");
    }
}
