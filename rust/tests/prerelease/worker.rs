//! A process of concurrent writers for a parent to kill, and the check of what it leaves.
//!
//! Each writer has keys and documents of its own, and call `i` of writer `w` depends on the seed,
//! `w` and `i` alone. A writer prints `@s <w> <i>` before a call and `@a <w> <i>` after it; what a
//! pipe holds outlives its writer. So the parent knows, for every writer, that the store must hold
//! the acknowledged calls and may hold the one that was under way.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use ultrafine_vec::{FsyncPolicy, SearchOptions, set_fsync_enabled};

use crate::Rng;
use crate::common::model::{Model, vector};
use crate::crash::leftovers;
use crate::faults::is_poisoned;
use crate::ops::{self, Op, State, options, print, run};

const WRITERS: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Job {
    dir: PathBuf,
    /// 0 for `EveryOp`, 1 for `GroupCommit`, 2 for `None`.
    policy: u8,
    seed: u64,
    /// The first call of each writer.
    next: [usize; WRITERS],
}

fn policy(p: u8) -> FsyncPolicy {
    [
        FsyncPolicy::EveryOp,
        FsyncPolicy::GroupCommit,
        FsyncPolicy::None,
    ][p as usize]
}

/// Call `i` of writer `w`.
fn call(seed: u64, w: usize, i: usize) -> Op {
    let mut rng = Rng::new(seed ^ ((w as u64) << 56) ^ ((i as u64) << 24));
    if w == 0 && rng.below(6) == 0 {
        // Enough rows to make checkpoints fold, and calls of many pages.
        return Op::Fill(100 * rng.below(8), 100 + rng.below(300));
    }
    let own = |s: &String| format!("w{w}{s}");
    let rows = |m: Model| -> Model {
        m.into_iter()
            .map(|(id, mut r)| {
                r.doc = r.doc.as_ref().map(own);
                (own(&id), r)
            })
            .collect()
    };
    match ops::write(&mut rng, 0) {
        Op::Upsert(m) => Op::Upsert(rows(m)),
        Op::Replace(d, m) => Op::Replace(d.iter().map(own).collect(), rows(m)),
        Op::Update(id, v, p) => Op::Update(own(&id), v, p),
        Op::UpdateVector(id, v) => Op::UpdateVector(own(&id), v),
        Op::UpdatePayload(id, p) => Op::UpdatePayload(own(&id), p),
        Op::Patch(id, p) => Op::Patch(own(&id), p),
        Op::Delete(ids) => Op::Delete(ids.iter().map(own).collect()),
        // A filter would reach the rows of other writers.
        _ => Op::DeleteDoc(own(&"d1".to_string())),
    }
}

/// One line in one `write`.
fn say(what: &str, w: usize, i: usize) {
    let line = format!("@{what} {w} {i}\n");
    std::io::stdout().lock().write_all(line.as_bytes()).unwrap();
}

/// The writers of `PRERELEASE_WORKER`, until killed or refused.
#[test]
#[ignore = "run as a process by the tests that kill it"]
fn worker() {
    let Ok(job) = std::env::var("PRERELEASE_WORKER") else {
        return;
    };
    let job: Job = serde_json::from_str(&job).unwrap();
    // The test harness ends its line only after the test.
    println!();
    // Off by default in test builds, here and in the parent.
    set_fsync_enabled(true);
    let s = match options().fsync_policy(policy(job.policy)).load(&job.dir) {
        Ok(s) => s,
        Err(e) => return println!("@refused {e}"),
    };
    let stop = AtomicBool::new(false);
    thread::scope(|t| {
        for w in 0..WRITERS {
            let (s, stop, job) = (&s, &stop, &job);
            t.spawn(move || {
                for i in job.next[w].. {
                    say("s", w, i);
                    if let Err(e) = run(s, &call(job.seed, w, i)) {
                        println!("@e {w} {i} poisoned={} {e}", is_poisoned(s));
                        stop.store(true, Relaxed);
                        return;
                    }
                    say("a", w, i);
                }
            });
        }
        t.spawn(|| {
            let mut rng = Rng::new(job.seed ^ job.next[0] as u64);
            while !stop.load(Relaxed) {
                let op = [Op::Checkpoint, Op::Checkpoint, Op::Compact, Op::Flush];
                if let Err(e) = run(&s, rng.pick(&op)) {
                    println!("@m {e}");
                    if is_poisoned(&s) {
                        break;
                    }
                }
                let hits = s.search(&vector(rng.below(99)), &SearchOptions::default());
                if let Ok(hits) = hits {
                    assert!(!hits.hits.is_empty(), "the base rows are never deleted");
                }
                thread::sleep(Duration::from_millis(rng.below(12) as u64));
            }
        });
    });
}

/// A store that lives through the deaths of its processes.
#[derive(Serialize)]
pub struct Victim {
    job: Job,
    #[serde(skip)]
    state: State,
    /// Calls acknowledged in all.
    pub acked: usize,
    /// Calls that were under way at a death and are in the store.
    pub kept: usize,
    /// Calls that failed.
    pub errors: Vec<String>,
    /// Checkpoints, compactions and flushes that failed.
    pub maintenance: Vec<String>,
    /// Workers that could not open the store.
    pub refused: Vec<String>,
}

impl Victim {
    pub fn new(dir: PathBuf, policy: u8, seed: u64) -> Self {
        set_fsync_enabled(true);
        let (state, op) = State::base();
        let s = options().open_or_create(&dir).unwrap();
        run(&s, &op).unwrap();
        s.checkpoint().unwrap();
        s.close().unwrap();
        let next = [0; WRITERS];
        Self {
            job: Job {
                dir,
                policy,
                seed,
                next,
            },
            state,
            acked: 0,
            kept: 0,
            errors: Vec::new(),
            maintenance: Vec::new(),
            refused: Vec::new(),
        }
    }

    /// Run the worker, under the command `wrap` if any, for `life`. Call `end`, give the worker
    /// the time it returns to end by itself, then kill it. Lose power by `cut`. Panics unless the
    /// store then holds what it must.
    pub fn live(
        &mut self,
        wrap: &[&str],
        life: Duration,
        end: impl FnOnce() -> Duration,
        cut: impl FnOnce(),
    ) {
        let exe = std::env::current_exe().unwrap();
        let mut line: Vec<_> = wrap.iter().map(OsString::from).collect();
        line.push(exe.into_os_string());
        let mut child = Command::new(&line[0])
            .args(&line[1..])
            .args(["worker::worker", "--exact", "--ignored", "--nocapture"])
            .env(
                "PRERELEASE_WORKER",
                serde_json::to_string(&self.job).unwrap(),
            )
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id() as i32;
        let out = BufReader::new(child.stdout.take().unwrap());
        let (tx, rx) = mpsc::channel();
        let reader = thread::spawn(move || {
            let lines: Vec<String> = out.lines().map_while(Result::ok).collect();
            let _ = tx.send(());
            lines
        });
        let ended = rx.recv_timeout(life).is_ok();
        let grace = end();
        if !ended && rx.recv_timeout(grace).is_err() {
            // SAFETY: `pid` is our child, not yet waited for.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
        }
        let died = child.wait_with_output().unwrap();
        let said = reader.join().unwrap();
        cut();

        let err = String::from_utf8_lossy(&died.stderr);
        assert!(!err.contains("panicked"), "the worker panicked: {err}");
        let refused = said.iter().filter_map(|l| l.strip_prefix("@refused "));
        self.refused.extend(refused.map(String::from));
        let mut started = self.job.next;
        let mut acked = self.job.next;
        for l in &said {
            let f: Vec<&str> = l.split(' ').collect();
            let call = || {
                (
                    f[1].parse::<usize>().unwrap(),
                    f[2].parse::<usize>().unwrap(),
                )
            };
            match f[0] {
                "@s" => started[call().0] = call().1 + 1,
                "@a" => {
                    acked[call().0] = call().1 + 1;
                    self.acked += 1;
                }
                "@e" => self.errors.push(l.clone()),
                "@m" => self.maintenance.push(l.clone()),
                _ => {}
            }
        }
        self.check(&acked, &started);
        self.job.next = started;
    }

    /// Keep the calls and the store, and panic.
    fn fail(&self, acked: &[usize; WRITERS], started: &[usize; WRITERS], what: &str) -> ! {
        let to = crate::save("repro.worker", &(self, acked, started));
        let kept = to.with_extension("store");
        let _ = std::fs::remove_dir_all(&kept);
        crate::common::model::copy_dir(&self.job.dir, &kept);
        panic!("{what}; see {} and {}", to.display(), kept.display());
    }

    /// Reopen the store: it holds every acknowledged call, and each other as a whole or not.
    fn check(&mut self, acked: &[usize; WRITERS], started: &[usize; WRITERS]) {
        for w in 0..WRITERS {
            for i in self.job.next[w]..acked[w] {
                self.state.apply(&call(self.job.seed, w, i));
            }
        }
        let s = match options().load(&self.job.dir) {
            Ok(s) => s,
            Err(e) => self.fail(acked, started, &format!("the store does not open: {e}")),
        };
        let got = print(&s, 0).unwrap();
        // The writers share no row, so the calls under way are independent.
        let open: Vec<usize> = (0..WRITERS).filter(|&w| started[w] > acked[w]).collect();
        let found = (0..1_usize << open.len()).find_map(|set| {
            let mut m = self.state.clone();
            for (bit, &w) in open.iter().enumerate() {
                if set >> bit & 1 == 1 {
                    m.apply(&call(self.job.seed, w, acked[w]));
                }
            }
            (m.print() == got).then_some((m, set.count_ones() as usize))
        });
        match found {
            Some((m, kept)) => {
                self.state = m;
                self.kept += kept;
            }
            None => self.fail(acked, started, "the store holds no state the calls allow"),
        }
        if !s.verify().unwrap().is_ok() {
            self.fail(acked, started, &format!("{:#?}", s.verify().unwrap()));
        }
        s.close().unwrap();
        if let Err(e) = leftovers(&self.job.dir) {
            self.fail(acked, started, &e);
        }
    }
}
