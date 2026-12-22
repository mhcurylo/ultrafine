//! The Rust snippet in README.md; `cargo run --example readme_quickstart` keeps it compiling.
use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

fn main() -> ultrafine_vec::Result<()> {
    let store = VerifiedStore::in_memory(Some(3), Metric::Cosine)?;
    store.upsert(vec![
        UpsertRecord::new(vec![1.0f32, 0.0, 0.0]).with_id(1),
        UpsertRecord::new(vec![0.6f32, 0.8, 0.0]).with_id(2),
    ])?;
    let res = store.search(&[1.0f32, 0.1, 0.0], &SearchOptions::default().with_k(1))?;
    assert_eq!(res.hits[0].id, 1.into());
    println!("ties_beyond_k = {}", res.cert.ties_beyond_k);
    Ok(())
}
