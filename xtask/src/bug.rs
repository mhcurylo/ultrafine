use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("new") => cmd_new(&args[1..]),
        Some("test") => cmd_test(&args[1..]),
        _ => Err(usage()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    Python,
}

fn parse_lang(tok: &str) -> Option<Lang> {
    match tok {
        "rs" | "rust" | "--rs" | "--rust" => Some(Lang::Rust),
        "py" | "python" | "--py" | "--python" => Some(Lang::Python),
        _ => None,
    }
}

const DEFAULT_RUST_TEMPLATE: &str = "\
#[test]
fn royal_bug() {
    panic!(\"TODO: reproduce royal_bug\");
}
";

const DEFAULT_PYTHON_TEMPLATE: &str = "\
def test_royal_bug() -> None:
    assert False, \"TODO: reproduce royal_bug\"
";

fn default_template(lang: Lang) -> &'static str {
    match lang {
        Lang::Rust => DEFAULT_RUST_TEMPLATE,
        Lang::Python => DEFAULT_PYTHON_TEMPLATE,
    }
}

fn usage() -> String {
    "Usage:\n  \
     cargo xtask bug new <name>.rs | <name>.py\n  \
     cargo xtask bug new [rs|py] <name>\n  \
     cargo xtask bug test <name-or-path>"
        .to_string()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives directly under repo root")
        .to_path_buf()
}

fn normalize_name(raw: &str) -> Result<String, String> {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == '-' || c == ' ' { '_' } else { c })
        .collect();
    if !s.starts_with(|c: char| c.is_ascii_lowercase())
        || !s
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        return Err(format!(
            "invalid bug name '{raw}': must start with a letter and use only letters, digits, spaces, hyphens, or underscores"
        ));
    }
    Ok(s)
}

fn cmd_new(args: &[String]) -> Result<(), String> {
    let (flag_lang, raw_name) = match args {
        [a, b] if parse_lang(a).is_some() && !b.starts_with('-') && parse_lang(b).is_none() => {
            (parse_lang(a), b.trim())
        }
        [a, b] if parse_lang(b).is_some() && !a.starts_with('-') && parse_lang(a).is_none() => {
            (parse_lang(b), a.trim())
        }
        [name] if !name.starts_with('-') && parse_lang(name).is_none() => (None, name.trim()),
        _ => return Err(usage()),
    };

    let (ext_lang, base) = if let Some(b) = raw_name.strip_suffix(".rs") {
        (Some(Lang::Rust), b)
    } else if let Some(b) = raw_name.strip_suffix(".py") {
        (Some(Lang::Python), b)
    } else {
        (None, raw_name)
    };

    let lang = match (flag_lang, ext_lang) {
        (Some(a), Some(b)) if a != b => {
            return Err(format!(
                "conflicting language flag and file extension in '{raw_name}'"
            ));
        }
        (Some(l), _) | (_, Some(l)) => l,
        (None, None) => {
            return Err(format!(
                "specify Rust or Python:\n  \
                 cargo xtask bug new {raw_name}.rs\n  \
                 cargo xtask bug new {raw_name}.py"
            ));
        }
    };

    let stem = normalize_name(base)?;
    let root = repo_root();
    let tests_dir = root.join("terrarium/tests");

    let (template, dest, clean_stem) = match lang {
        Lang::Python => {
            let stripped = stem.strip_prefix("test_").unwrap_or(&stem).to_string();
            if !stripped.starts_with(|c: char| c.is_ascii_lowercase()) {
                return Err("Python bug name after 'test_' must start with a letter".to_string());
            }
            (
                tests_dir.join("test_royal_bug.py"),
                tests_dir.join(format!("test_{stripped}.py")),
                stripped,
            )
        }
        Lang::Rust => (
            tests_dir.join("royal_bug.rs"),
            tests_dir.join(format!("{stem}.rs")),
            stem,
        ),
    };

    if dest.exists() {
        return Err(format!("already exists: {}", dest.display()));
    }

    let body = fs::read_to_string(&template).unwrap_or_else(|_| default_template(lang).to_string());
    let rendered = body.replace("royal_bug", &clean_stem);

    fs::create_dir_all(&tests_dir)
        .map_err(|e| format!("failed to create {}: {e}", tests_dir.display()))?;
    fs::write(&dest, rendered).map_err(|e| format!("failed to write {}: {e}", dest.display()))?;

    let rel = dest.strip_prefix(&root).unwrap_or(&dest);
    println!("Created {}", rel.display());
    println!("Edit the specimen, then verify it fails red with:");
    println!("  cargo xtask bug test {}", rel.display());
    Ok(())
}

fn cmd_test(args: &[String]) -> Result<(), String> {
    let [target] = args else {
        return Err(usage());
    };
    let root = repo_root();
    let tests_dir = root.join("terrarium/tests");

    let normalized = target.replace('\\', "/");
    let trimmed = normalized.strip_prefix("./").unwrap_or(&normalized);
    let trimmed = trimmed.strip_prefix("terrarium/tests/").unwrap_or(trimmed);

    if let Some(base) = trimmed.strip_suffix(".py") {
        let exact = tests_dir.join(trimmed);
        if exact.exists() {
            return test_python(&root, &exact);
        }
        let stem = normalize_name(base)?;
        let stripped = stem.strip_prefix("test_").unwrap_or(&stem);
        let py_prefixed = tests_dir.join(format!("test_{stripped}.py"));
        if py_prefixed.exists() {
            return test_python(&root, &py_prefixed);
        }
        return Err(format!("specimen not found: {}", exact.display()));
    }
    if let Some(base) = trimmed.strip_suffix(".rs") {
        let stem = normalize_name(base)?;
        let rs_path = tests_dir.join(format!("{stem}.rs"));
        if !rs_path.exists() {
            return Err(format!("specimen not found: {}", rs_path.display()));
        }
        return test_rust(&root, &stem);
    }

    let stem = normalize_name(trimmed)?;
    let rs_path = tests_dir.join(format!("{stem}.rs"));
    let py_exact = tests_dir.join(format!("{stem}.py"));
    let py_prefixed = tests_dir.join(format!("test_{stem}.py"));

    let rs_hit = rs_path.exists().then_some(stem.as_str());
    let py_hit = if py_exact.exists() {
        Some(py_exact)
    } else if py_prefixed.exists() {
        Some(py_prefixed)
    } else {
        None
    };

    match (rs_hit, py_hit) {
        (Some(stem), None) => test_rust(&root, stem),
        (None, Some(path)) => test_python(&root, &path),
        (Some(stem), Some(path)) => Err(format!(
            "ambiguous specimen '{trimmed}': matches both {stem}.rs and {} — pass the extension",
            path.file_name().unwrap_or_default().to_string_lossy()
        )),
        (None, None) => Err(format!(
            "specimen not found: checked {stem}.rs, {stem}.py, and test_{stem}.py in {}",
            tests_dir.display()
        )),
    }
}

fn test_rust(root: &Path, stem: &str) -> Result<(), String> {
    let manifest = root.join("terrarium/Cargo.toml");

    // 1. Must compile cleanly.
    let status = Command::new("cargo")
        .args(["test", "--manifest-path"])
        .arg(&manifest)
        .args(["--test", stem, "--no-run"])
        .status()
        .map_err(|e| format!("failed to invoke cargo: {e}"))?;
    if !status.success() {
        return Err(format!("specimen '{stem}' failed to compile"));
    }

    // 2. Must define at least one #[test].
    let list_out = Command::new("cargo")
        .args(["test", "--manifest-path"])
        .arg(&manifest)
        .args(["--test", stem, "--", "--list"])
        .output()
        .map_err(|e| format!("failed to list tests: {e}"))?;
    if !list_out.status.success() {
        return Err(format!("failed to list tests in specimen '{stem}'"));
    }
    let stdout = String::from_utf8_lossy(&list_out.stdout);
    let count = stdout
        .lines()
        .filter(|line| line.ends_with(": test"))
        .count();
    if count == 0 {
        return Err(format!("specimen '{stem}' defines 0 #[test] functions"));
    }

    // 3. Must fail when executed.
    let run_status = Command::new("cargo")
        .args(["test", "--manifest-path"])
        .arg(&manifest)
        .args(["--test", stem])
        .status()
        .map_err(|e| format!("failed to run specimen: {e}"))?;
    if run_status.success() {
        return Err(format!(
            "specimen '{stem}' PASSED, but a terrarium bug must FAIL"
        ));
    }

    println!("OK: Rust specimen '{stem}' compiled ({count} test(s)) and failed as expected.");
    Ok(())
}

fn test_python(root: &Path, path: &Path) -> Result<(), String> {
    if !path.exists() {
        return Err(format!("specimen not found: {}", path.display()));
    }

    let pytest = if cfg!(windows) {
        root.join(".venv-test/Scripts/pytest.exe")
    } else {
        root.join(".venv-test/bin/pytest")
    };
    if !pytest.exists() {
        return Err("missing .venv-test — run `mise run venv` first".to_string());
    }

    // 1. Must parse, import cleanly, and collect >= 1 test (exit 0).
    let collect = Command::new(&pytest)
        .args(["--collect-only", "-q", "--import-mode=importlib"])
        .arg(path)
        .status()
        .map_err(|e| format!("failed to invoke pytest: {e}"))?;
    if !collect.success() {
        return Err(format!(
            "specimen {} failed collection (syntax/import error or 0 tests)",
            path.display()
        ));
    }

    // 2. Must execute and fail with pytest exit code 1 (test failure, not crash).
    let run = Command::new(&pytest)
        .args(["-q", "--import-mode=importlib"])
        .arg(path)
        .status()
        .map_err(|e| format!("failed to run pytest: {e}"))?;
    if run.code() != Some(1) {
        return Err(format!(
            "specimen {} exited with {:?} (expected 1 = test failure)",
            path.display(),
            run.code()
        ));
    }

    println!(
        "OK: Python specimen {} collected and failed as expected.",
        path.display()
    );
    Ok(())
}
