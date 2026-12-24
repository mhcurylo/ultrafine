//! `cargo xtask perf`: what the CPU does in a microbenchmark (`count`) and what the compiler made
//! of a kernel (`asm`). Both explain a timing; neither replaces one.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const USAGE: &str = "cargo xtask perf count <bench regex> [--base REF] | \
                         perf asm <symbol substring> [--target TRIPLE] [--show]";

/// Runs of each length, per build and benchmark.
const REPEATS: usize = 3;
/// Samples in the short and the long run. Their difference leaves out start-up and set-up.
const SAMPLES: (u64, u64) = (20, 120);
/// Time the extra samples of a long run should take.
const TARGET_NS: f64 = 300e6;

pub fn run(root: &Path, args: &[String]) -> Result<(), String> {
    let mut words = args.iter().map(String::as_str);
    let (cmd, pattern) = (words.next(), words.next());
    let (Some(cmd @ ("count" | "asm")), Some(pattern)) = (cmd, pattern) else {
        return Err(format!("usage: {USAGE}"));
    };
    let (mut base, mut target, mut show) = (None, None, false);
    while let Some(flag) = words.next() {
        match (cmd, flag) {
            ("count", "--base") => base = Some(words.next().ok_or("--base needs a ref")?),
            ("asm", "--target") => target = Some(words.next().ok_or("--target needs a triple")?),
            ("asm", "--show") => show = true,
            _ => return Err(format!("unknown flag {flag}\nusage: {USAGE}")),
        }
    }
    match cmd {
        "count" => count(root, pattern, base),
        _ => asm(root, pattern, target, show),
    }
}

fn stdout_of(cmd: &mut Command) -> Result<String, String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{cmd:?}: {}\n{err}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ---------------------------------------------------------------------------------------- count

#[derive(Clone, Copy)]
struct Counts {
    instructions: f64,
    cycles: f64,
}

/// One leaf of divan's result tree.
struct Leaf {
    path: String,
    median_ns: f64,
    iters: u64,
}

fn count(root: &Path, pattern: &str, base: Option<&str>) -> Result<(), String> {
    let mut builds = vec![("head", build_bench(root, &root.join("target/perf/head"))?)];
    if let Some(rev) = base {
        builds.insert(0, ("base", build_base(root, rev)?));
    }
    let head = &builds[builds.len() - 1].1;
    let leaves = divan(head, pattern, 10, 1)?.0;
    if leaves.is_empty() {
        return Err(format!("no benchmark matches {pattern:?}"));
    }
    println!(
        "Per iteration, median of {REPEATS} (cycles: +- half their range). Whole process, {}.\n",
        if cfg!(target_os = "macos") {
            "user and kernel"
        } else {
            "user mode"
        }
    );
    println!(
        "{:<52}{:>5}{:>14}{:>14}{:>7}{:>6}",
        "benchmark", "", "instructions", "cycles", "+-", "IPC"
    );
    for leaf in &leaves {
        let size = (TARGET_NS / (SAMPLES.1 - SAMPLES.0) as f64 / leaf.median_ns.max(0.1))
            .clamp(1.0, 1e7) as u64;
        // Anchored: `tracked::neon` must not also run `tracked::neon_dotprod`.
        let exact = format!("{}$", leaf.path);
        let mut runs: Vec<Vec<Counts>> = vec![Vec::new(); builds.len()];
        for _ in 0..REPEATS {
            for ((_, bin), runs) in builds.iter().zip(&mut runs) {
                runs.push(per_iter(bin, &exact, size)?);
            }
        }
        let mut first: Option<Counts> = None;
        for ((name, _), runs) in builds.iter().zip(&runs) {
            let (instructions, _) = median_and_spread(runs.iter().map(|c| c.instructions));
            let (cycles, spread) = median_and_spread(runs.iter().map(|c| c.cycles));
            print!(
                "{:<52}{name:>5}{instructions:>14.0}{cycles:>14.0}{:>6.1}%{:>6.2}",
                leaf.path,
                100.0 * spread / cycles,
                instructions / cycles
            );
            if let Some(b) = first {
                print!(
                    "  instructions {:+.1}%, cycles {:+.1}%",
                    100.0 * (instructions / b.instructions - 1.0),
                    100.0 * (cycles / b.cycles - 1.0)
                );
            }
            println!();
            first.get_or_insert(Counts {
                instructions,
                cycles,
            });
        }
    }
    Ok(())
}

fn median_and_spread(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], (v[v.len() - 1] - v[0]) / 2.0)
}

fn build_bench(tree: &Path, target_dir: &Path) -> Result<PathBuf, String> {
    eprintln!(">> building the microbenchmarks of {}", tree.display());
    let out = stdout_of(
        Command::new("cargo")
            .current_dir(tree)
            .args([
                "bench",
                "-q",
                "-p",
                "ultrafine-vec",
                "--bench",
                "microbench",
            ])
            .args(["--no-run", "--message-format=json", "--target-dir"])
            .arg(target_dir),
    )?;
    out.lines()
        .filter_map(|l| l.split("\"executable\":\"").nth(1)?.split('"').next())
        .next_back()
        .map(PathBuf::from)
        .ok_or_else(|| "cargo named no benchmark executable".to_owned())
}

fn build_base(root: &Path, rev: &str) -> Result<PathBuf, String> {
    let tree = root.join("target/perf/base-tree");
    let git = |args: &[&str]| {
        let mut cmd = Command::new("git");
        stdout_of(cmd.current_dir(root).args(args).arg(&tree))
    };
    if tree.exists() {
        git(&["worktree", "remove", "--force"])?;
    }
    fs::create_dir_all(root.join("target/perf")).map_err(|e| e.to_string())?;
    stdout_of(
        Command::new("git")
            .current_dir(root)
            .args(["worktree", "add", "--detach"])
            .arg(&tree)
            .arg(rev),
    )?;
    let bin = build_bench(&tree, &root.join("target/perf/base"));
    git(&["worktree", "remove", "--force"])?;
    bin
}

fn per_iter(bin: &Path, exact: &str, size: u64) -> Result<Counts, String> {
    let mut ends = Vec::new();
    for samples in [SAMPLES.0, SAMPLES.1] {
        let (leaves, counts) = divan(bin, exact, samples, size)?;
        let [leaf] = leaves.as_slice() else {
            return Err(format!("{exact} is not one benchmark in {}", bin.display()));
        };
        ends.push((leaf.iters, counts.ok_or("no counters")?));
    }
    let [(n0, a), (n1, b)] = ends[..] else {
        unreachable!("two runs")
    };
    let n = (n1 - n0) as f64;
    Ok(Counts {
        instructions: (b.instructions - a.instructions) / n,
        cycles: (b.cycles - a.cycles) / n,
    })
}

/// Runs the benchmarks that match `filter`, `samples` times `size` iterations each, under the
/// platform's counters.
fn divan(
    bin: &Path,
    filter: &str,
    samples: u64,
    size: u64,
) -> Result<(Vec<Leaf>, Option<Counts>), String> {
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = Command::new("/usr/bin/time");
        c.arg("-l");
        c
    } else {
        let mut c = Command::new("perf");
        c.args(["stat", "-x,", "-e", "instructions:u,cycles:u", "--"]);
        c
    };
    let out = cmd
        .arg(bin)
        .args(["--bench", filter, "--color", "never"])
        .args(["--sample-count", &samples.to_string()])
        .args(["--sample-size", &size.to_string()])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("{cmd:?}: {e}"))?;
    let (text, err) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    if !out.status.success() {
        return Err(format!("{cmd:?}: {}\n{err}", out.status));
    }
    let leaves = parse_tree(&text);
    if leaves.is_empty() {
        return Ok((leaves, None));
    }
    let (instructions, cycles) = if cfg!(target_os = "macos") {
        (
            counter(&err, "instructions retired"),
            counter(&err, "cycles elapsed"),
        )
    } else {
        (counter(&err, "instructions"), counter(&err, "cycles"))
    };
    match (instructions, cycles) {
        (Some(instructions), Some(cycles)) => Ok((
            leaves,
            Some(Counts {
                instructions,
                cycles,
            }),
        )),
        _ => Err(format!(
            "no hardware counters (a cloud VM needs --performance-monitoring-unit=standard):\n{err}"
        )),
    }
}

/// The number that starts the line naming `event`: `  123  cycles elapsed` or `123,,cycles:u,...`.
fn counter(text: &str, event: &str) -> Option<f64> {
    text.lines()
        .find(|l| l.contains(event))?
        .trim_start()
        .split([' ', ','])
        .next()?
        .parse()
        .ok()
        .filter(|&v| v > 0.0)
}

/// The rows of divan's tree that hold results, with paths that work as divan filters.
fn parse_tree(text: &str) -> Vec<Leaf> {
    let mut path: Vec<&str> = Vec::new();
    let mut leaves = Vec::new();
    for line in text.lines() {
        let Some(at) = line.find("├─ ").or_else(|| line.find("╰─ ")) else {
            continue;
        };
        let depth = line[..at].chars().count() / 3;
        let row = &line[at + "├─ ".len()..];
        let cells: Vec<&str> = row.split('│').map(str::trim).collect();
        let mut first = cells[0].split_whitespace();
        path.truncate(depth);
        path.push(first.next().unwrap_or_default());
        let iters = cells.get(5).and_then(|c| c.parse().ok());
        if let (Some(iters), Some(median_ns)) = (iters, cells.get(2).and_then(|c| nanos(c))) {
            leaves.push(Leaf {
                path: path.join("::"),
                median_ns,
                iters,
            });
        }
    }
    leaves
}

fn nanos(cell: &str) -> Option<f64> {
    let (value, unit) = cell.split_once(' ')?;
    let scale = match unit {
        "ps" => 1e-3,
        "ns" => 1.0,
        "µs" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        _ => return None,
    };
    Some(value.parse::<f64>().ok()? * scale)
}

// ------------------------------------------------------------------------------------------ asm

fn asm(root: &Path, pattern: &str, target: Option<&str>, show: bool) -> Result<(), String> {
    let dir = root.join("target/perf/asm");
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .args(["rustc", "-q", "-p", "ultrafine-vec", "--lib", "--release"])
        .args(["--features", "__internals", "--target-dir"])
        .arg(&dir);
    if let Some(t) = target {
        cmd.args(["--target", t]);
    }
    let file = dir.join(format!("{}.s", target.unwrap_or("host")));
    stdout_of(cmd.arg("--").arg(format!("--emit=asm={}", file.display())))?;
    let text = fs::read_to_string(&file).map_err(|e| e.to_string())?;
    let mut out = format!(
        "{}\nStatic counts. `stack`: instructions that address the stack; `vec`: those that move a\n\
         vector register to or from it (spills).\n",
        file.display()
    );
    let mut found = false;
    for (symbol, body) in functions(&text) {
        let name = readable(symbol);
        if !name.contains(pattern) {
            continue;
        }
        found = true;
        report(&mut out, &name, &body, show);
    }
    if found {
        // An early `head` closes the pipe; that is not an error.
        let _ = std::io::stdout().write_all(out.as_bytes());
        Ok(())
    } else {
        Err(format!(
            "no function contains {pattern:?}; it may be inlined into its caller"
        ))
    }
}

/// Each function's symbol and the lines up to its end marker.
fn functions(text: &str) -> Vec<(&str, Vec<&str>)> {
    let mut out: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut open = false;
    for line in text.lines() {
        let label = line.split(':').next().unwrap_or_default();
        if line.contains(".cfi_endproc") || label.contains("func_end") {
            open = false;
        } else if line.contains(':') && label.trim_start_matches('_').starts_with(['R', 'Z']) {
            out.push((label, Vec::new()));
            open = true;
        } else if open {
            out.last_mut().expect("pushed above").1.push(line);
        }
    }
    out
}

/// The last three path segments of a v0-mangled symbol (each is prefixed with its length), the
/// name itself for any other symbol, `(indirect)` for a register or memory operand.
fn readable(symbol: &str) -> String {
    let name = symbol
        .trim_start_matches('*')
        .split('@')
        .next()
        .unwrap_or("");
    if name.starts_with(['%', '(', 'x']) || name.contains("(%") {
        return "(indirect)".to_owned();
    }
    let Some(mangled) = name.trim_start_matches('_').strip_prefix('R') else {
        return name.to_owned();
    };
    let bytes = mangled.as_bytes();
    let (mut parts, mut i) = (Vec::new(), 0);
    while i < bytes.len() {
        // `s..._` (disambiguator) and `B..._` (back reference) hold base-62 digits, not lengths.
        if matches!(bytes[i], b's' | b'B') {
            i += mangled[i..].find('_').map_or(1, |n| n + 1);
            continue;
        }
        let digits = bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count();
        let len: usize = mangled[i..i + digits].parse().unwrap_or(0);
        let start = i + digits + usize::from(bytes.get(i + digits) == Some(&b'_'));
        match mangled.get(start..start + len) {
            Some(part) if len > 0 => {
                parts.push(part);
                i = start + len;
            }
            _ => i += digits.max(1),
        }
    }
    parts[parts.len().saturating_sub(3)..].join("::")
}

fn is_instruction(line: &str) -> bool {
    let t = line.trim_start();
    line.starts_with('\t') && !t.starts_with(['.', '#', ';', '/']) && !t.is_empty()
}

/// `%rbp` is an ordinary register in builds without frame pointers, so it does not count.
fn on_stack(line: &str) -> bool {
    ["(%rsp", "[sp", "[x29"].iter().any(|s| line.contains(s))
}

fn moves_vector(line: &str) -> bool {
    let mut words = line.split([' ', '\t', ',', '{', '[', '(']);
    line.contains("mm")
        || words.any(|w| {
            w.strip_prefix(['q', 'v', 'd'])
                .is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()))
        })
}

/// The target label of a branch that is not a call.
fn branch_target(line: &str) -> Option<&str> {
    let mut words = line.split_whitespace();
    let op = words.next()?;
    let branch = op.starts_with('j')
        || op == "b"
        || op.starts_with("b.")
        || op.starts_with("cb")
        || op.starts_with("tb");
    let label = words.last()?;
    (branch && label.trim_start_matches('.').starts_with("LBB")).then_some(label)
}

fn summary(lines: &[&str]) -> String {
    let code: Vec<&&str> = lines.iter().filter(|l| is_instruction(l)).collect();
    let stack: Vec<&&&str> = code.iter().filter(|l| on_stack(l)).collect();
    let vec = stack.iter().filter(|l| moves_vector(l)).count();
    format!(
        "{:>5} instructions, {:>3} stack, {vec:>3} vec",
        code.len(),
        stack.len()
    )
}

fn report(out: &mut String, name: &str, body: &[&str], show: bool) {
    *out += &format!("\n{name}\n  function        {}\n", summary(body));
    let mut calls: Vec<String> = body
        .iter()
        .filter(|l| is_instruction(l))
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            let op = w.next()?;
            (op.starts_with("call") || op == "bl" || op == "blr")
                .then(|| readable(w.next().unwrap_or_default()))
        })
        .collect();
    calls.sort();
    calls.dedup();
    if !calls.is_empty() {
        *out += &format!("  calls           {}\n", calls.join(", "));
    }
    let labels: HashMap<&str, usize> = body
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('\t'))
        .filter_map(|(i, l)| Some((l.split_once(':')?.0, i)))
        .collect();
    let mut loops: Vec<(usize, usize)> = body
        .iter()
        .enumerate()
        .filter_map(|(end, l)| {
            let start = *labels.get(branch_target(l)?)?;
            (start < end).then_some((start, end))
        })
        .collect();
    let all = loops.clone();
    loops.retain(|&(s, e)| {
        !all.iter()
            .any(|&(s2, e2)| (s2, e2) != (s, e) && s <= s2 && e2 <= e)
    });
    for (start, end) in loops {
        let lines = &body[start..=end];
        *out += &format!("  innermost loop  {}\n", summary(lines));
        if show {
            *out += &format!("{}\n", lines.join("\n"));
        }
    }
}
