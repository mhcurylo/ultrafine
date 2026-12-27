//! The integration tests, one module per file, linked as one binary.
//!
//! A test is in another `[[test]]` target only if it needs its own process image or prerequisites:
//! `batch_kernel` replaces the global allocator, `differential_lean` needs the Lean guard binary,
//! `faults` and `concurrency` inject sync faults process-wide.
//!
//! Not named `main.rs`: proptest would then look for `*.proptest-regressions` elsewhere.

mod common;
use common::ids;

mod audit_concurrency_repros;
mod audit_repros;
mod component_api;
mod component_auto_index;
mod component_cross_arch;
mod component_engine;
mod component_filter;
mod component_float_paths;
mod component_ftz;
mod component_hybrid;
mod component_int_metric;
mod component_meta_index;
mod component_payload_compact;
mod component_payload_files;
mod component_persistence;
mod component_record_ids;
mod component_segment_file;
mod component_segments;
mod component_sparse;
mod component_state_hash;
mod component_store;
mod component_store_backup;
mod component_store_checksums;
mod component_store_chunk_files;
mod component_store_chunks;
mod component_store_cluster;
mod component_store_concurrent;
mod component_store_delta;
mod component_store_errors;
mod component_store_fuzz;
mod component_store_io_errors;
mod component_store_lifecycle;
mod component_store_manager;
mod component_store_options;
mod component_store_pagination;
mod component_store_readonly;
mod component_store_ttl;
mod component_store_verify;
mod component_store_view;
mod component_threads;
mod component_tie_order;
mod component_wal;
mod component_with_ties;
mod fuzz_engine;
mod proptest_invariants;
mod simd_parity;
mod storage_review;

/// Cargo does not discover the files in `tests/` (`autotests = false`): an undeclared one would
/// never run.
#[test]
fn every_test_file_is_a_target_or_a_module() {
    let manifest = include_str!("../Cargo.toml");
    let mods = concat!(include_str!("it.rs"), include_str!("faults.rs"));
    for entry in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests")).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let Some(stem) = name.strip_suffix(".rs") else {
            continue;
        };
        assert!(
            mods.contains(&format!("\nmod {stem};"))
                || manifest.contains(&format!("path = \"tests/{name}\"")),
            "tests/{name} is neither a module of tests/it.rs or tests/faults.rs nor a [[test]] target"
        );
    }
}
