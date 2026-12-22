use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
mod bug;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask must live directly under repo root")
        .to_path_buf()
}

fn augmented_path(root: &Path) -> String {
    let mut parts: Vec<PathBuf> = vec![root.join(".tools").join("bin")];
    if let Ok(home) = env::var("HOME") {
        parts.push(PathBuf::from(&home).join(".elan").join("bin"));
        parts.push(PathBuf::from(&home).join(".cargo").join("bin"));
    }
    if let Ok(existing) = env::var("PATH") {
        parts.extend(env::split_paths(&existing));
    }
    env::join_paths(parts)
        .expect("valid PATH entries")
        .to_string_lossy()
        .into_owned()
}

fn run_cmd_in(root: &Path, cwd: &Path, program: &Path, args: &[&str], extra_env: &[(&str, &str)]) {
    let status = run_cmd_status(root, cwd, program, args, extra_env);
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
}

fn run_cmd_status(
    root: &Path,
    cwd: &Path,
    program: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> std::process::ExitStatus {
    let mut cmd = Command::new(program);
    cmd.current_dir(cwd)
        .args(args)
        .env("PATH", augmented_path(root))
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    eprintln!(">> {} {}", program.display(), args.join(" "));
    cmd.status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", program.display()))
}

/// Coverage outcome files read by `.github/scripts/coverage_badges.py`, one per suite in
/// `target/coverage/`: `<suite>.state` is `failed` from the moment the suite starts until it is
/// measured, then `pass` or `below` (under the 99% gate). A missing state file means the suite
/// never started.
fn write_coverage_state(root: &Path, suite: &str, state: &str) {
    let dir = root.join("target/coverage");
    fs::create_dir_all(&dir).expect("create target/coverage");
    fs::write(dir.join(format!("{suite}.state")), state).expect("write coverage state");
}

fn run_cmd(root: &Path, program: &Path, args: &[&str], extra_env: &[(&str, &str)]) {
    run_cmd_in(root, root, program, args, extra_env);
}

fn run_cmd_capture(root: &Path, cwd: &Path, program: &Path, args: &[&str]) -> String {
    let output = Command::new(program)
        .current_dir(cwd)
        .args(args)
        .env("PATH", augmented_path(root))
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", program.display()));
    if !output.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        std::process::exit(output.status.code().unwrap_or(1));
    }
    String::from_utf8(output.stdout).expect("UTF-8 command output")
}

fn resolve_bin(root: &Path, local_rel: &Path, fallback: &str) -> PathBuf {
    let local = root.join(local_rel);
    if local.exists() {
        return local;
    }
    if let Ok(home) = env::var("HOME") {
        let elan = PathBuf::from(&home)
            .join(".elan")
            .join("bin")
            .join(fallback);
        if elan.exists() {
            return elan;
        }
    }
    PathBuf::from(fallback)
}

fn verify_lean(root: &Path) {
    let lake = resolve_bin(root, Path::new(".tools/bin/lake"), "lake");
    let lean_dir = root.join("lean");
    run_cmd_in(root, &lean_dir, &lake, &["build"], &[]);

    let axiom_out = run_cmd_capture(root, &lean_dir, &lake, &["env", "lean", "AxiomCheck.lean"]);
    print!("{axiom_out}");
    if axiom_out.contains("depends on axioms") {
        eprintln!("ERROR: Zero-axiom Lean 4 policy violated!");
        std::process::exit(1);
    }
    let clean_count = axiom_out
        .lines()
        .filter(|line| line.contains("does not depend on any axioms"))
        .count();
    if clean_count < 199 {
        eprintln!("ERROR: Expected >= 199 clean axiom checks, found {clean_count}");
        std::process::exit(1);
    }
    eprintln!(">> Lean 4 zero-axiom gate passed ({clean_count} clean symbols).");

    let guard = root.join("lean/.lake/build/bin/ultrafine-guard");
    run_cmd(root, &guard, &["--self-test"], &[]);
}

fn has_rig_crate(root: &Path) -> bool {
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).unwrap_or_default();
    cargo_toml.contains("crates/rig-ultrafine")
}

fn maturin_develop(root: &Path, venv: &Path) {
    let maturin = resolve_bin(root, Path::new(".venv-test/bin/maturin"), "maturin");
    let venv_str = venv.to_string_lossy().into_owned();
    let mut args = vec![
        "develop",
        "--profile",
        "pytest",
        "--manifest-path",
        "python/Cargo.toml",
    ];
    // Prefer --uv if running inside a uv-managed venv without pip
    if !venv.join("bin/pip").exists() {
        args.insert(1, "--uv");
    }
    run_cmd(root, &maturin, &args, &[("VIRTUAL_ENV", &venv_str)]);
}

fn typecheck(root: &Path, venv: &Path) {
    let mypy = venv.join("bin/mypy");
    if !mypy.exists() {
        eprintln!(
            "ERROR: {} not found; install mypy in .venv-test",
            mypy.display()
        );
        std::process::exit(1);
    }
    run_cmd(
        root,
        &mypy,
        &[
            "--config-file",
            "python/pyproject.toml",
            "python/ultrafine_vec",
            "python/tests",
        ],
        &[],
    );
    // No `Any` in the public API. The integrations are exempt: upstream signatures need it.
    run_cmd(
        root,
        &mypy,
        &[
            "--config-file",
            "python/pyproject.toml",
            "--disallow-any-explicit",
            "python/ultrafine_vec/__init__.py",
            "python/ultrafine_vec/_native.pyi",
            "python/ultrafine_vec/texts.py",
            "python/ultrafine_vec/types.py",
        ],
        &[],
    );
    let py = venv.join("bin/python");
    // The stub's names, signatures and defaults against the built extension.
    run_cmd(
        root,
        &py,
        &[
            "-m",
            "mypy.stubtest",
            "--mypy-config-file",
            "python/pyproject.toml",
            "ultrafine_vec._native",
        ],
        &[],
    );
    verify_type_completeness(root, &py);
}

/// Fails unless every symbol a type checker sees in the installed package has a known type.
///
/// basedpyright finds third-party packages through the `python` on `PATH`, and does not follow
/// the editable install's `.pth`, hence the two variables.
fn verify_type_completeness(root: &Path, py: &Path) {
    let script = r#"import json, os, subprocess, sys
bin_dir = os.path.dirname(sys.executable)
env = {**os.environ, 'PATH': bin_dir + os.pathsep + os.environ['PATH'], 'PYTHONPATH': os.path.abspath('python')}
out = subprocess.run(
    [os.path.join(bin_dir, 'basedpyright'), '--verifytypes', 'ultrafine_vec', '--ignoreexternal', '--outputjson'],
    env=env, capture_output=True, text=True)
report = json.loads(out.stdout)['typeCompleteness']
symbols = {s['name']: s for s in report['symbols'] if s['isExported']}
if 'ultrafine_vec.VerifiedStore' not in symbols and 'ultrafine_vec._native.VerifiedStore' not in symbols:
    sys.exit('type completeness: ultrafine_vec was not found')
# mem0 ships no type information, so the base class of its adapter is unknown.
unknown = [s for n, s in symbols.items()
           if not s['isTypeKnown'] and n != 'ultrafine_vec.integrations.mem0.UltrafineMem0VectorStore']
for s in unknown:
    print(s['name'], *(d['message'] for d in s['diagnostics']), sep='\n    ')
if unknown:
    sys.exit(f'type completeness: {len(unknown)} of {len(symbols)} symbols lack a known type')
print(f'type completeness: {len(symbols)} symbols known')"#;
    run_cmd(root, py, &["-c", script], &[]);
}

/// mypy and unit tests for `bench/invariance`, resolved against `bench/.venv` (mypy itself runs
/// from `.venv-test`; bench/pyproject.toml does not list it). Skipped when `bench/.venv` is absent.
fn bench_invariance(root: &Path, venv: &Path) {
    let bench_py = root.join("bench/.venv/bin/python");
    if !bench_py.exists() {
        eprintln!(
            ">> bench/invariance skipped: {} not found (mise run bench-venv)",
            bench_py.display()
        );
        return;
    }
    run_cmd(
        root,
        &venv.join("bin/mypy"),
        &[
            "--python-executable",
            &bench_py.to_string_lossy(),
            "--config-file",
            "bench/pyproject.toml",
            "bench/invariance",
        ],
        &[],
    );
    run_cmd(
        root,
        &bench_py,
        &[
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "bench/invariance",
        ],
        &[],
    );
}

fn check_wheel_typing_files(root: &Path, py: &Path, wheels_dir: &Path) {
    let script = r#"import glob, sys, zipfile
whl = glob.glob(sys.argv[1] + '/ultrafine_vec-*.whl')[0]
names = set(zipfile.ZipFile(whl).namelist())
missing = {'ultrafine_vec/py.typed', 'ultrafine_vec/_native.pyi'} - names
has_license = any(n.endswith('/licenses/LICENSE') for n in names)
if missing or not has_license:
    sys.exit(f'wheel check failed: missing={sorted(missing)}, has_license={has_license}')"#;
    let wheels_str = wheels_dir.to_string_lossy().into_owned();
    run_cmd(root, py, &["-c", script, &wheels_str], &[]);
}

fn wheel_e2e(root: &Path) {
    let tmp = env::temp_dir().join(format!("ultrafine_wheel_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let wheels_dir = tmp.join("wheels");
    let e2e_venv = tmp.join("venv");
    fs::create_dir_all(&wheels_dir).expect("create wheels dir");

    let maturin = resolve_bin(root, Path::new(".venv-test/bin/maturin"), "maturin");
    let wheels_str = wheels_dir.to_string_lossy().into_owned();
    let py_interp = resolve_bin(root, Path::new(".venv-test/bin/python"), "python3");
    let py_str = py_interp.to_string_lossy().into_owned();
    run_cmd(
        root,
        &maturin,
        &[
            "build",
            "--release",
            "-i",
            &py_str,
            "--manifest-path",
            "python/Cargo.toml",
            "--out",
            &wheels_str,
        ],
        &[],
    );
    check_wheel_typing_files(root, &py_interp, &wheels_dir);

    let mise = PathBuf::from("mise");
    let venv_str = e2e_venv.to_string_lossy().into_owned();
    run_cmd(
        root,
        &mise,
        &["exec", "--", "uv", "venv", "--python", "3.12", &venv_str],
        &[],
    );

    let e2e_py = e2e_venv.join("bin/python");
    let e2e_py_str = e2e_py.to_string_lossy().into_owned();
    run_cmd(
        root,
        &mise,
        &[
            "exec",
            "--",
            "uv",
            "pip",
            "install",
            "--python",
            &e2e_py_str,
            "--no-index",
            "--no-deps",
            "--find-links",
            &wheels_str,
            "ultrafine-vec",
        ],
        &[],
    );
    run_cmd(
        root,
        &mise,
        &[
            "exec",
            "--",
            "uv",
            "pip",
            "install",
            "--python",
            &e2e_py_str,
            "numpy",
            "langchain-core",
            "fastembed",
        ],
        &[],
    );

    let smoke = r#"
import numpy as np
from fastembed import TextEmbedding
from ultrafine_vec import VerifiedIndex, VerifiedStore
from ultrafine_vec.integrations.langchain import UltrafineVectorStore
from langchain_core.embeddings import Embeddings

class FastEmbedAdapter(Embeddings):
    def __init__(self):
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5")
    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]
    def embed_query(self, text):
        return next(iter(self.model.embed([text]))).tolist()

emb = FastEmbedAdapter()
vecs = np.ascontiguousarray(emb.embed_documents(["alpha vaccine trial", "beta genomic study"]), dtype=np.float32)
idx = VerifiedIndex.from_numpy(vecs)
q = np.ascontiguousarray(emb.embed_query("vaccine clinical"), dtype=np.float32)
ids, scores, cert = idx.search(q, k=1)
assert int(ids[0]) == 0 and cert.total_docs == 2

vs = UltrafineVectorStore.from_texts(["alpha vaccine trial", "beta genomic study"], embedding=emb)
docs = vs.similarity_search("vaccine clinical", k=1)
assert len(docs) == 1 and "vaccine" in docs[0].page_content
print("WHEEL_E2E_OK")
"#;
    run_cmd(root, &e2e_py, &["-c", smoke], &[]);
    let cli = e2e_venv.join("bin/ultrafine");
    run_cmd(root, &cli, &["inspect", "--help"], &[]);
    let _ = fs::remove_dir_all(&tmp);
}

/// The version in the `[section]` table of a manifest.
fn manifest_version(path: &Path, section: &str) -> String {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.split(section)
        .nth(1)
        .and_then(|table| table.split("\nversion = \"").nth(1))
        .and_then(|rest| rest.split('"').next())
        .unwrap_or_else(|| panic!("{}: no version in {section}", path.display()))
        .to_owned()
}

/// `crates/ultrafine-migrate`, which is outside the workspace: lints, tests, and its wheel
/// converting stores that the 0.3.2 Python adapters wrote for the current ones. Needs network
/// access and the current extension in `.venv-test`.
fn verify_migrate(root: &Path) {
    let dir = root.join("crates/ultrafine-migrate");
    let own = manifest_version(&dir.join("Cargo.toml"), "[package]");
    let workspace = manifest_version(&root.join("Cargo.toml"), "[workspace.package]");
    if own != workspace {
        eprintln!("ERROR: ultrafine-migrate is {own}, the workspace is {workspace}");
        std::process::exit(1);
    }
    let cargo = PathBuf::from("cargo");
    let lint = [
        "clippy",
        "--locked",
        "--all-targets",
        "--",
        "-D",
        "warnings",
    ];
    run_cmd_in(root, &dir, &cargo, &["fmt", "--", "--check"], &[]);
    run_cmd_in(root, &dir, &cargo, &lint, &[]);
    run_cmd_in(root, &dir, &cargo, &["test", "--locked"], &[]);

    let tmp = env::temp_dir().join(format!("ultrafine_migrate_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let path = |rel: &str| tmp.join(rel).to_string_lossy().into_owned();
    fs::create_dir_all(tmp.join("new/mem0")).expect("create temp dirs");
    let maturin = resolve_bin(root, Path::new(".venv-test/bin/maturin"), "maturin");
    let manifest = "crates/ultrafine-migrate/Cargo.toml";
    run_cmd(
        root,
        &maturin,
        &[
            "build",
            "--release",
            "--locked",
            "-m",
            manifest,
            "--out",
            &path("wheels"),
        ],
        &[],
    );
    let mise = PathBuf::from("mise");
    let uv = |args: &[&str]| run_cmd(root, &mise, &[&["exec", "--", "uv"], args].concat(), &[]);
    uv(&["venv", "--python", "3.12", &path("venv")]);
    uv(&[
        "pip",
        "install",
        "--python",
        &path("venv/bin/python"),
        "--no-index",
        "--find-links",
        &path("wheels"),
        "ultrafine-migrate",
    ]);
    uv(&[
        "run",
        "--no-project",
        "--python",
        "3.12",
        "--with",
        "ultrafine-vec==0.3.2",
        "--with",
        "langchain-core",
        "--with",
        "llama-index-core",
        "--with",
        "mem0ai",
        "crates/ultrafine-migrate/tests/adapters/write_v1.py",
        &path("old"),
    ]);
    for store in ["langchain", "llamaindex", "mem0/memories"] {
        run_cmd(
            root,
            &tmp.join("venv/bin/ultrafine-migrate"),
            &[
                &path(&format!("old/{store}")),
                &path(&format!("new/{store}")),
            ],
            &[],
        );
    }
    run_cmd(
        root,
        &root.join(".venv-test/bin/python"),
        &[
            "crates/ultrafine-migrate/tests/adapters/read.py",
            &path("new"),
        ],
        &[],
    );
    let _ = fs::remove_dir_all(&tmp);
}

fn main() {
    let root = repo_root();
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Usage: cargo xtask <verify [--coverage] [--full] [--local-st] | verify-lean | verify-migrate | wheel-e2e | bug <new|test>>"
        );
        std::process::exit(2);
    }

    match args[0].as_str() {
        "bug" => {
            if let Err(e) = bug::run(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "verify-lean" => verify_lean(&root),
        "verify-migrate" => verify_migrate(&root),
        "wheel-e2e" => wheel_e2e(&root),
        "verify" => {
            let mut coverage = false;
            let mut full = false;
            let mut local_st = false;
            for flag in &args[1..] {
                match flag.as_str() {
                    "--coverage" => coverage = true,
                    "--full" => {
                        full = true;
                        coverage = true;
                    }
                    "--local-st" => local_st = true,
                    other => {
                        eprintln!("Unknown flag: {other}");
                        std::process::exit(2);
                    }
                }
            }

            let cargo = PathBuf::from("cargo");
            let nextest = resolve_bin(
                &root,
                Path::new(".tools/bin/cargo-nextest"),
                "cargo-nextest",
            );
            let llvm_cov = resolve_bin(
                &root,
                Path::new(".tools/bin/cargo-llvm-cov"),
                "cargo-llvm-cov",
            );
            let test_venv = root.join(".venv-test");
            let pytest = test_venv.join("bin/pytest");
            let pyo3_python = test_venv.join("bin/python").to_string_lossy().into_owned();

            if coverage {
                // Stale state files would publish a previous run's outcome.
                let _ = fs::remove_dir_all(root.join("target/coverage"));
            }

            // 1. Format + Clippy + Rustdoc + Doctests. `--all-targets` on the pure-Rust crates is
            // also the compile-only gate for the `rig-ultrafine` examples.
            run_cmd(&root, &cargo, &["fmt", "--all", "--", "--check"], &[]);
            run_cmd(
                &root,
                &cargo,
                &[
                    "clippy",
                    "-p",
                    "ultrafine-vec",
                    "-p",
                    "rig-ultrafine",
                    "-p",
                    "xtask",
                    "--all-targets",
                    "--",
                    "-D",
                    "warnings",
                ],
                &[],
            );
            // `--all-targets` builds the library with its dev-dependency features (`__internals`);
            // this run lints the build users get, where test-only items must be gated out.
            run_cmd(
                &root,
                &cargo,
                &[
                    "clippy",
                    "-p",
                    "ultrafine-vec",
                    "--lib",
                    "--",
                    "-D",
                    "warnings",
                ],
                &[],
            );
            run_cmd(
                &root,
                &cargo,
                &[
                    "clippy",
                    "-p",
                    "ultrafine-vec-py",
                    "--lib",
                    "--",
                    "-D",
                    "warnings",
                ],
                &[("PYO3_PYTHON", &pyo3_python)],
            );
            run_cmd(
                &root,
                &cargo,
                &["doc", "--workspace", "--no-deps"],
                &[("RUSTDOCFLAGS", "-D warnings")],
            );
            run_cmd(
                &root,
                &cargo,
                &[
                    "test",
                    "--doc",
                    "-p",
                    "ultrafine-vec",
                    "-p",
                    "rig-ultrafine",
                ],
                &[],
            );

            // 2. Lean 4 kernel + zero-axiom check
            verify_lean(&root);

            // 3. Rust test suite (with or without llvm-cov)
            if coverage {
                // `rust/src/simd/avx512.rs` holds exactly the kernels that cannot execute without
                // AVX-512 (F/BW/VL/VNNI). On a host that lacks them those lines are unreachable,
                // so they are excluded there (loudly); on AVX-512 hosts they count like any other.
                let ignore = if host_has_avx512_vnni() {
                    "xtask/|python/"
                } else {
                    eprintln!(
                        "xtask: NOTE host CPU lacks AVX-512 VNNI: rust/src/simd/avx512.rs is \
                         excluded from the coverage gate on this run (it cannot execute here)"
                    );
                    "xtask/|python/|rust/src/simd/avx512\\.rs"
                };
                write_coverage_state(&root, "rust", "failed");
                // `--no-report` keeps earlier binaries and profiles, whose lines would be merged
                // into this report.
                run_cmd(&root, &llvm_cov, &["llvm-cov", "clean", "--workspace"], &[]);
                run_cmd(
                    &root,
                    &llvm_cov,
                    &[
                        "llvm-cov",
                        "nextest",
                        "--no-report",
                        "-p",
                        "ultrafine-vec",
                        "-p",
                        "rig-ultrafine",
                    ],
                    &[],
                );
                run_cmd(
                    &root,
                    &llvm_cov,
                    &[
                        "llvm-cov",
                        "report",
                        "--json",
                        "--summary-only",
                        "--output-path",
                        "target/coverage/rust.json",
                        "--ignore-filename-regex",
                        ignore,
                    ],
                    &[],
                );
                let gate = run_cmd_status(
                    &root,
                    &root,
                    &llvm_cov,
                    &[
                        "llvm-cov",
                        "report",
                        "--ignore-filename-regex",
                        ignore,
                        "--fail-under-lines",
                        "99",
                        // CI runners differ per arch / CPU: print what is missed where.
                        "--show-missing-lines",
                    ],
                    &[],
                );
                write_coverage_state(&root, "rust", if gate.success() { "pass" } else { "below" });
                if !gate.success() {
                    std::process::exit(gate.code().unwrap_or(1));
                }
            } else {
                run_cmd(
                    &root,
                    &nextest,
                    &[
                        "nextest",
                        "run",
                        "-p",
                        "ultrafine-vec",
                        "-p",
                        "rig-ultrafine",
                        "--profile",
                        "local",
                    ],
                    &[],
                );
            }

            // 4. Rebuild Python wheel + pytest component & contract suites
            if coverage {
                write_coverage_state(&root, "python", "failed");
            }
            maturin_develop(&root, &test_venv);
            typecheck(&root, &test_venv);
            bench_invariance(&root, &test_venv);
            if coverage {
                run_cmd(
                    &root,
                    &pytest,
                    &[
                        "-v",
                        "-m",
                        "not real_embed and not local_st",
                        "--cov=ultrafine_vec",
                        "--cov-branch",
                        "--cov-report=term-missing",
                        "python/tests",
                    ],
                    &[],
                );
                // The gate runs as its own step so a test failure (state stays `failed`) and a
                // coverage shortfall (`below`) stay distinguishable; pytest-cov exits 1 for both.
                let out = Command::new(test_venv.join("bin/coverage"))
                    .current_dir(&root)
                    .args([
                        "report",
                        "--format=total",
                        "--precision=2",
                        "--fail-under=99",
                    ])
                    .output()
                    .expect("failed to run coverage report");
                let total = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                eprintln!("xtask: Python statement+branch coverage {total}% (gate 99%)");
                fs::write(root.join("target/coverage/python.total"), &total)
                    .expect("write python.total");
                // `coverage report` exits 2 only for a fail-under miss; other codes are errors.
                let passed = out.status.success();
                if passed || out.status.code() == Some(2) {
                    write_coverage_state(&root, "python", if passed { "pass" } else { "below" });
                }
                if !passed {
                    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
                    std::process::exit(out.status.code().unwrap_or(1));
                }
            } else {
                run_cmd(
                    &root,
                    &pytest,
                    &[
                        "-v",
                        "-m",
                        "not real_embed and not local_st",
                        "python/tests",
                    ],
                    &[],
                );
            }

            // 5. Full release checks
            if full {
                run_cmd(
                    &root,
                    &pytest,
                    &["-v", "-m", "real_embed", "python/tests"],
                    &[],
                );
                if has_rig_crate(&root) {
                    run_cmd(
                        &root,
                        &nextest,
                        &[
                            "nextest",
                            "run",
                            "-p",
                            "rig-ultrafine",
                            "--features",
                            "real-embed",
                        ],
                        &[],
                    );
                }
                wheel_e2e(&root);
                verify_migrate(&root);
                // Baseline: the newest crates.io release of each crate. The release type is
                // read from the version bump, so a `0.x` minor bump may break the API and a
                // patch bump may not.
                let semver_checks = resolve_bin(
                    &root,
                    Path::new(".tools/bin/cargo-semver-checks"),
                    "cargo-semver-checks",
                );
                run_cmd(
                    &root,
                    &semver_checks,
                    &[
                        "semver-checks",
                        "check-release",
                        "-p",
                        "ultrafine-vec",
                        "-p",
                        "rig-ultrafine",
                    ],
                    &[],
                );
                run_cmd(
                    &root,
                    &cargo,
                    &["package", "--list", "--allow-dirty", "-p", "ultrafine-vec"],
                    &[],
                );
                run_cmd(
                    &root,
                    &cargo,
                    &["package", "--list", "--allow-dirty", "-p", "rig-ultrafine"],
                    &[],
                );
                run_cmd(
                    &root,
                    &cargo,
                    &[
                        "publish",
                        "--dry-run",
                        "--allow-dirty",
                        "-p",
                        "ultrafine-vec",
                    ],
                    &[],
                );
            }

            if local_st {
                // `.venv-test` carries the `local-st` group (sentence-transformers); the
                // extension was built into it above.
                run_cmd(
                    &root,
                    &pytest,
                    &["-v", "-m", "local_st", "python/tests/test_local_st.py"],
                    &[],
                );
            }
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}

/// Whether this machine can execute every kernel in `rust/src/simd/avx512.rs`. Non-x86 hosts
/// never compile that file, so excluding it there is a no-op.
fn host_has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
