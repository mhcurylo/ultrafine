//! The integration tests, one module per file, linked as one binary.

mod component_concurrent;
mod component_rig;

/// Cargo does not discover the files in `tests/` (`autotests = false`): an undeclared one would
/// never run.
#[test]
fn every_test_file_is_a_target_or_a_module() {
    let manifest = include_str!("../Cargo.toml");
    let this = include_str!("it.rs");
    for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests")).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let Some(stem) = name.strip_suffix(".rs") else {
            continue;
        };
        assert!(
            this.contains(&format!("\nmod {stem};"))
                || manifest.contains(&format!("path = \"tests/{name}\"")),
            "tests/{name} is neither a module of tests/it.rs nor a [[test]] target"
        );
    }
}
