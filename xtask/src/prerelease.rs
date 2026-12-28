//! `cargo xtask verify --prerelease`: the suites of `rust/tests/prerelease`.

use std::env;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{resolve_bin, run_cmd, run_cmd_status};

/// In the order they run: the first failure to look at is in the simplest suite.
const SUITES: [&str; 6] = ["crash", "history", "faults", "lazyfs", "fuzz", "soak"];
/// Seconds of `soak` alone, and of `soak` with the others.
const SOAK_SECS: &str = "1800";
const SMOKE_SECS: &str = "60";

const USAGE: &str = "Usage: cargo xtask verify --prerelease \
    [--only <crash|history|faults|lazyfs|fuzz|soak>] [--duration <secs>] [--require-linux-faults]";

/// Run the suites that `args` select, each to its end, and fail if one did.
pub fn run(root: &Path, args: &[String]) -> Result<(), String> {
    let mut only = None;
    let mut duration = None;
    let mut require = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value\n{USAGE}"));
        match flag.as_str() {
            "--prerelease" => {}
            "--only" => {
                let suite = value()?;
                let known = SUITES.iter().find(|s| *s == suite);
                only = Some(*known.ok_or(format!("no suite {suite}\n{USAGE}"))?);
            }
            "--duration" => {
                let secs = value()?;
                secs.parse::<u64>()
                    .map_err(|e| format!("--duration {secs}: {e}\n{USAGE}"))?;
                duration = Some(secs.as_str());
            }
            "--require-linux-faults" => require = true,
            other => return Err(format!("{other} does not go with --prerelease\n{USAGE}")),
        }
    }
    let seed = env::var("PRERELEASE_SEED").unwrap_or_else(|_| {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        (now.map_or(0, |d| d.as_nanos()) % 1_000_000_007).to_string()
    });
    println!("PRERELEASE_SEED={seed}");

    // No other command builds the target, so this one lints it.
    let lint = ["clippy", "-p", "ultrafine-vec", "--test", "prerelease"];
    let lint = [&lint[..], &["--", "-D", "warnings"]].concat();
    run_cmd(root, Path::new("cargo"), &lint, &[]);

    let nextest = resolve_bin(root, Path::new(".tools/bin/cargo-nextest"), "cargo-nextest");
    let mut failed = Vec::new();
    for suite in SUITES {
        if only.is_some_and(|o| o != suite) {
            continue;
        }
        let mut vars = vec![("PRERELEASE_SEED", seed.as_str())];
        let soak = if only.is_some() {
            SOAK_SECS
        } else {
            SMOKE_SECS
        };
        match (suite, duration) {
            ("fuzz" | "soak", Some(d)) => vars.push(("PRERELEASE_SECS", d)),
            ("soak", None) => vars.push(("PRERELEASE_SECS", soak)),
            _ => {}
        }
        if require {
            vars.push(("PRERELEASE_REQUIRE_LINUX_FAULTS", "1"));
        }
        let filter = format!("test(/^{suite}::/)");
        let args = [
            "nextest",
            "run",
            "--profile",
            "prerelease",
            "--cargo-profile",
            "prerelease",
            "-p",
            "ultrafine-vec",
            "--test",
            "prerelease",
            "-E",
            &filter,
        ];
        if !run_cmd_status(root, root, &nextest, &args, &vars).success() {
            failed.push(suite);
        }
    }
    if failed.is_empty() {
        return Ok(());
    }
    Err(format!(
        "failed: {}. Again: PRERELEASE_SEED={seed} cargo xtask verify --prerelease --only {}",
        failed.join(", "),
        failed[0]
    ))
}
