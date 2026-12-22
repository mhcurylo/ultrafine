//! The integration tests that inject sync faults or turn syncs on, linked as one binary. Both act on
//! the whole process, so these tests run one at a time (`common::threads::serial`) and apart from
//! those of `it`.

mod common;
use common::ids;

mod component_group_commit;
mod component_store_maintenance;
mod component_wal_damage;

/// A test without `serial()` would run beside one that injects faults.
#[test]
fn every_test_is_serial() {
    for (name, src) in [
        (
            "component_group_commit",
            include_str!("component_group_commit.rs"),
        ),
        (
            "component_store_maintenance",
            include_str!("component_store_maintenance.rs"),
        ),
        (
            "component_wal_damage",
            include_str!("component_wal_damage.rs"),
        ),
    ] {
        for test in src.split("#[test]\n").skip(1) {
            let first = |l: &&str| !l.trim_start().starts_with("use ");
            let body = test.lines().skip(1).find(first).unwrap_or_default();
            assert!(
                body.contains("serial()"),
                "{name}: {} does not start with serial()",
                test.lines().next().unwrap_or_default()
            );
        }
    }
}
