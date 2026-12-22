//! Generates `stub_doc!`, which maps a stub member such as `"VerifiedStore.search"` (or
//! `"VerifiedStore", "search"`) to its docstring, so `help()` shows the text of `_native.pyi`
//! without a second copy in the Rust sources.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

/// The stub in the repository, and beside the crate directory in an sdist.
const STUBS: [&str; 2] = ["ultrafine_vec/_native.pyi", "../ultrafine_vec/_native.pyi"];

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let stub = STUBS
        .iter()
        .map(|p| root.join(p))
        .find(|p| p.is_file())
        .expect("_native.pyi not found");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={}", stub.display());
    let text = fs::read_to_string(&stub).expect("_native.pyi is readable");

    let mut out = String::from("macro_rules! stub_doc {\n");
    for (name, doc) in docstrings(&text) {
        writeln!(out, "    ({name:?}) => {{ {doc:?} }};").expect("writing to a String");
        if let Some((class, member)) = name.split_once('.') {
            writeln!(out, "    ({class:?}, {member:?}) => {{ {doc:?} }};")
                .expect("writing to a String");
        }
    }
    out.push_str("}\n");
    let out_dir = env::var_os("OUT_DIR").expect("set by cargo");
    fs::write(Path::new(&out_dir).join("stub_doc.rs"), out).expect("OUT_DIR is writable");
}

/// `(qualified name, docstring)` of every documented class, method, property and function, for a
/// stub indented by four spaces with one `class` level.
fn docstrings(stub: &str) -> Vec<(String, String)> {
    let mut docs = Vec::new();
    let mut class = "";
    let mut lines = stub.lines();
    while let Some(line) = lines.next() {
        let body = line.trim_start();
        let top_level = body.len() == line.len();
        let name = if let Some(rest) = body.strip_prefix("class ") {
            class = identifier(rest);
            class.to_string()
        } else if let Some(rest) = body.strip_prefix("def ") {
            if top_level {
                identifier(rest).to_string()
            } else {
                format!("{class}.{}", identifier(rest))
            }
        } else {
            continue;
        };
        // The signature ends in `:`, or in `: ...` without a docstring.
        let mut end = line;
        while !end.ends_with(':') && !end.ends_with(": ...") {
            end = lines.next().expect("a signature ends");
        }
        if !end.ends_with(':') {
            continue;
        }
        let first = lines.next().unwrap_or_default().trim_start();
        let Some(first) = first.strip_prefix("\"\"\"") else {
            continue;
        };
        docs.push((name, docstring(first, &mut lines)));
    }
    docs
}

fn identifier(s: &str) -> &str {
    let end = s.find(|c: char| !c.is_alphanumeric() && c != '_');
    &s[..end.unwrap_or(s.len())]
}

/// The docstring opened on the line `first`, dedented as `inspect.cleandoc` does.
fn docstring<'a>(first: &'a str, lines: &mut impl Iterator<Item = &'a str>) -> String {
    if let Some(doc) = first.strip_suffix("\"\"\"") {
        return doc.to_string();
    }
    let mut rest = Vec::new();
    loop {
        let line = lines.next().expect("a docstring is closed");
        if let Some(last) = line.strip_suffix("\"\"\"") {
            rest.push(last);
            break;
        }
        rest.push(line);
    }
    let indent = |l: &&str| l.len() - l.trim_start().len();
    let margin = rest
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(indent)
        .min()
        .unwrap_or(0);
    let mut doc = first.to_string();
    for line in rest {
        doc.push('\n');
        doc.push_str(line.get(margin..).unwrap_or_default());
    }
    doc.truncate(doc.trim_end().len());
    doc
}
