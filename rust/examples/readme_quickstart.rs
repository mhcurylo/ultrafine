//! The Rust snippet in README.md; `cargo run --example readme_quickstart` keeps it compiling.
use serde_json::json;
use ultrafine_vec::{Metric, SearchOptions, UpsertRecord, VerifiedStore};

fn main() -> ultrafine_vec::Result<()> {
    let store = VerifiedStore::in_memory(Some(3), Metric::Cosine)?;
    let rec = |id: &str, v: Vec<f32>| UpsertRecord {
        id: Some(id.into()),
        doc_id: None,
        vector: v,
        payload: json!({}),
        sparse: None,
    };
    store.upsert(vec![
        rec("a", vec![1.0, 0.0, 0.0]),
        rec("b", vec![0.6, 0.8, 0.0]),
    ])?;
    let res = store.search(
        &[1.0, 0.1, 0.0],
        &SearchOptions {
            k: 1,
            ..Default::default()
        },
    )?;
    assert_eq!(res.hits[0].id, "a");
    println!("ties_beyond_k = {}", res.cert.ties_beyond_k);
    Ok(())
}
