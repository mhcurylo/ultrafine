//! Two variants of one operation, timed in turns with a control arm and counted by the CPU.

use std::time::Instant;

/// Arms of a round: variant 0, variant 1, and variant 0 again. The third arm is the control: the
/// two runs of variant 0 differ only by noise.
const ARMS: [usize; 3] = [0, 1, 0];
/// Instruction counts of two arms closer than this are the same work.
const SAME_WORK: f64 = 0.003;
/// No difference below this is resolved, however quiet the control is: code placement alone moves
/// a scan by several percent.
const FLOOR: f64 = 0.01;

/// Running totals.
#[derive(Clone, Copy)]
pub struct Counts {
    pub instructions: f64,
    pub cycles: f64,
    /// NaN where the system does not report them.
    pub branch_misses: f64,
}

const NO_COUNTS: Counts = Counts {
    instructions: f64::NAN,
    cycles: f64::NAN,
    branch_misses: f64::NAN,
};

/// User-mode counters of this process and the threads it starts later.
pub struct Counters(imp::Source);

impl Counters {
    /// Open before the first search, which starts the thread pool. `None` without counters.
    pub fn open() -> Option<Self> {
        let source = imp::open()?;
        let c = imp::read(&source)?;
        (c.instructions > 0.0 && c.cycles > 0.0).then_some(Self(source))
    }
    fn read(&self) -> Counts {
        imp::read(&self.0).unwrap_or(NO_COUNTS)
    }
}

/// What a cell says about variant 1.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reading {
    /// The two variants returned different results.
    Differs,
    /// Same instructions, same time: this cell never ran the changed code, or it is off.
    NotExercised,
    Unresolved,
    Faster,
    /// Slower, although it executes fewer instructions.
    StalledSlower,
    /// Fewer instructions, no resolved gain in time.
    StalledEven,
    Slower,
}

impl Reading {
    pub fn text(self) -> &'static str {
        match self {
            Self::Differs => "INVALID: results differ",
            Self::NotExercised => "NOT EXERCISED: same instructions, same time",
            Self::Unresolved => "unresolved: inside the control's noise",
            Self::Faster => "faster",
            Self::StalledSlower => "slower on FEWER instructions: stalls, not work",
            Self::StalledEven => "fewer instructions, same time: something else limits this cell",
            Self::Slower => "slower",
        }
    }
}

pub struct Row {
    pub p50_us: [f64; 2],
    /// p50 of variant 0 over p50 of variant 1, median and range over the rounds.
    pub speedup: (f64, f64, f64),
    /// Largest distance from 1 of the control's ratio over the rounds.
    pub noise: f64,
    /// Instructions of variant 1 over those of variant 0.
    pub instructions: f64,
    pub ipc: [f64; 2],
    /// Mispredicted branches per call of each variant.
    pub branch_misses: [f64; 2],
    pub reading: Reading,
}

fn p50(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Runs `op(variant, i)` for `rounds` rounds of `secs` seconds per arm. `i` selects the input;
/// `digest` must cover everything the operation returns.
pub fn compare<R>(
    counters: Option<&Counters>,
    rounds: usize,
    secs: f64,
    mut op: impl FnMut(usize, usize) -> R,
    digest: impl Fn(&R) -> u64,
) -> Row {
    for i in 0..3 {
        op(0, i);
        op(1, i);
    }
    let mut same_results = true;
    let (mut speedups, mut noise) = (Vec::new(), 0.0f64);
    let mut p50s = [Vec::new(), Vec::new()];
    let (mut total, mut calls) = ([[0.0f64; 3]; 3], 0.0);
    for _ in 0..rounds {
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let (start, mut i) = (Instant::now(), 0);
        while i < 6 || start.elapsed().as_secs_f64() < secs * ARMS.len() as f64 {
            let mut digests = [0; 3];
            for turn in 0..ARMS.len() {
                // Every arm runs first, second and last equally often.
                let arm = (turn + i) % ARMS.len();
                let before = counters.map(Counters::read);
                let t = Instant::now();
                let out = op(ARMS[arm], i);
                times[arm].push(t.elapsed().as_secs_f64() * 1e6);
                if let (Some(c), Some(b)) = (counters, before) {
                    let after = c.read();
                    total[arm][0] += after.instructions - b.instructions;
                    total[arm][1] += after.cycles - b.cycles;
                    total[arm][2] += after.branch_misses - b.branch_misses;
                }
                digests[arm] = digest(&out);
            }
            same_results &= digests[0] == digests[1] && digests[0] == digests[2];
            i += 1;
            calls += 1.0;
        }
        let [a, b, control] = times.each_mut().map(|t| p50(t));
        speedups.push(a / b);
        noise = noise.max((control / a - 1.0).abs());
        p50s[0].push(a);
        p50s[1].push(b);
    }
    let speedup = p50(&mut speedups);
    // `p50` sorted them.
    let speedup = (speedup, speedups[0], speedups[rounds - 1]);
    let instructions = total[1][0] / total[0][0];
    Row {
        p50_us: p50s.each_mut().map(|v| p50(v)),
        speedup,
        noise,
        instructions,
        ipc: [0, 1].map(|arm| total[arm][0] / total[arm][1]),
        branch_misses: [0, 1].map(|arm| total[arm][2] / calls),
        reading: read(same_results, speedup, noise, instructions),
    }
}

fn read(same: bool, (mid, lo, hi): (f64, f64, f64), noise: f64, instructions: f64) -> Reading {
    let band = noise.max(FLOOR);
    // Without counters `instructions` is NaN and every comparison with it is false.
    let less_work = instructions < 1.0 - 0.02;
    if !same {
        Reading::Differs
    } else if mid > 1.0 + band && lo > 1.0 {
        Reading::Faster
    } else if mid < 1.0 - band && hi < 1.0 {
        if less_work {
            Reading::StalledSlower
        } else {
            Reading::Slower
        }
    } else if (instructions - 1.0).abs() < SAME_WORK {
        Reading::NotExercised
    } else if less_work {
        Reading::StalledEven
    } else {
        Reading::Unresolved
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::Counts;
    use std::fs::File;
    use std::io::Read;
    use std::os::fd::FromRawFd;

    pub type Source = [File; 3];

    /// `config`: 0 cycles, 1 instructions, 5 branch misses (`PERF_TYPE_HARDWARE`).
    fn event(config: u64) -> Option<File> {
        // `perf_event_attr`, version 0 (64 bytes): type and size, config, period, sample_type,
        // read_format, flags (inherit, exclude_kernel, exclude_hv), two unused fields.
        let attr: [u64; 8] = [64 << 32, config, 0, 0, 0, 0b110_0010, 0, 0];
        // SAFETY: `attr` is a valid version 0 attribute and outlives the call; pid 0, cpu -1
        // measure this process on every CPU.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                attr.as_ptr(),
                0i32,
                -1i32,
                -1i32,
                0u64,
            )
        };
        // SAFETY: a non-negative result is a new file descriptor that nothing else owns.
        (fd >= 0).then(|| unsafe { File::from_raw_fd(fd as i32) })
    }

    pub fn open() -> Option<Source> {
        Some([event(1)?, event(0)?, event(5)?])
    }

    pub fn read(source: &Source) -> Option<Counts> {
        let one = |mut f: &File| {
            let mut b = [0u8; 8];
            f.read_exact(&mut b).ok()?;
            Some(u64::from_ne_bytes(b) as f64)
        };
        Some(Counts {
            instructions: one(&source[0])?,
            cycles: one(&source[1])?,
            branch_misses: one(&source[2])?,
        })
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::Counts;

    pub struct Source;

    pub fn open() -> Option<Source> {
        Some(Source)
    }

    /// Counts kernel work too, unlike the Linux source.
    pub fn read(_: &Source) -> Option<Counts> {
        let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `info` is writable for one `rusage_info_v4` and zeroed so `assume_init` is
        // valid on success.
        let rc = unsafe {
            libc::proc_pid_rusage(
                std::process::id() as libc::c_int,
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast(),
            )
        };
        (rc == 0).then(|| {
            // SAFETY: `proc_pid_rusage` succeeded and wrote `info`.
            let info = unsafe { info.assume_init() };
            Counts {
                instructions: info.ri_instructions as f64,
                cycles: info.ri_cycles as f64,
                branch_misses: f64::NAN,
            }
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod imp {
    pub struct Source;
    pub fn open() -> Option<Source> {
        None
    }
    pub fn read(_: &Source) -> Option<super::Counts> {
        None
    }
}
