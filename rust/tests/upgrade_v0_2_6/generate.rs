//! Writes `tests/fixtures/store_v0_2_6/` with `ultrafine-vec 0.2.6`. From a `v0.2.6` checkout:
//! copy this file and `workload.rs` to `rust/examples/`, then
//! `cargo run -p ultrafine-vec --example generate -- <out_dir>`.

#[path = "workload.rs"]
mod workload;

use ultrafine_vec::{Metric, VerifiedStore};

fn main() {
    let dir = std::env::args().nth(1).expect("usage: generate <out_dir>");
    let store =
        VerifiedStore::open_or_create("v026", &dir, Some(workload::DIM), Metric::Cosine, true, false)
            .unwrap();
    workload::written_by_v0_2_6(&store);
    store.close().unwrap();
}
