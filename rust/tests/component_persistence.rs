//! Persistence roundtrip, and hostile/corrupt file matrix.

use std::path::PathBuf;
use ultrafine_vec::Durability;
use ultrafine_vec::INLINE;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::{
    Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedIndex, VerifiedStore,
};

/// An encoded `store_state.bin` with one live slot `"a"` (no payload, no index file).
fn one_slot_state(metric: Metric, dim: usize, norm_q20: u64) -> Vec<u8> {
    let state = ultrafine_vec::disk::state_file::StoreState {
        name: "x".into(),
        metric,
        dim: Some(dim),
        slot_to_id: vec![Some("a".into())],
        slot_to_doc_id: vec![None],
        payload_spans: vec![None],
        doc_norms_q20: vec![norm_q20],
        tombstones: vec![false],
        indexed_fields: vec![],
        expiries: vec![],
        sparse_nnz: 0,
    };
    let mut out = Vec::new();
    ultrafine_vec::disk::state_file::encode(&state.as_ref(), &mut out).unwrap();
    out
}

fn load_f32_fixture(filename: &str) -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(filename);
    let bytes = std::fs::read(&path).expect("fixture binary must exist");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn gen_unit_f32(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let mut sq = 0.0f64;
        for j in 0..dim {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0;
            out[i * dim + j] = u as f32;
            sq += u * u;
        }
        let norm = sq.sqrt() as f32;
        for j in 0..dim {
            out[i * dim + j] /= norm;
        }
    }
    out
}

#[test]
fn component_ufv_save_load_roundtrip_and_inplace() {
    let base = TempDir::new().unwrap();

    for &dim in &[1usize, 6, 33, 384] {
        for &n_docs in &[0usize, 16] {
            let docs = gen_unit_f32(n_docs, dim, 42 + dim as u64);
            let q = gen_unit_f32(1, dim, 99 + dim as u64);
            let dir = base.path().join(format!("d{dim}_n{n_docs}"));

            let idx = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
            idx.save(&dir).unwrap();

            let loaded_mmap = VerifiedIndex::load(&dir, true).unwrap();
            let loaded_mem = VerifiedIndex::load(&dir, false).unwrap();
            assert_eq!(loaded_mmap.dim(), dim);
            assert_eq!(loaded_mmap.len(), n_docs);

            // In-place save on active mmap must not corrupt files
            loaded_mmap.save(&dir).unwrap();
            let reloaded = VerifiedIndex::load(&dir, true).unwrap();

            let r0 = idx.search_f32(&q, 5, INLINE).unwrap();
            for other in [&loaded_mmap, &loaded_mem, &reloaded] {
                let r1 = other.search_f32(&q, 5, INLINE).unwrap();
                assert_eq!(r0.indices, r1.indices);
                assert_eq!(r0.raw_scores_i64, r1.raw_scores_i64);
            }
        }
    }
}

#[test]
fn component_hostile_corrupt_files_rejected() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let tmp = TempDir::new().unwrap();
    let valid_dir = tmp.path().join("valid");
    let idx = VerifiedIndex::from_f32_in_memory(384, &docs[..384 * 8]).unwrap();
    idx.save(&valid_dir).unwrap();

    let orig_ufv = std::fs::read(valid_dir.join("index.ufv")).unwrap();
    let orig_exact = std::fs::read(valid_dir.join("exact_i16.bin")).unwrap();

    let try_corrupt = |name: &str, ufv_bytes: &[u8], exact_bytes: Option<&[u8]>| {
        let d = tmp.path().join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("index.ufv"), ufv_bytes).unwrap();
        if let Some(eb) = exact_bytes {
            std::fs::write(d.join("exact_i16.bin"), eb).unwrap();
        }
        let res = VerifiedIndex::load(&d, true);
        assert!(res.is_err(), "corrupt case '{name}' unexpectedly succeeded");
    };

    // Truncated header
    try_corrupt("trunc_hdr", &orig_ufv[..16], Some(&orig_exact));
    // Truncated UFV3 header (41 bytes)
    try_corrupt("trunc_ufv3_hdr", &orig_ufv[..41], Some(&orig_exact));
    // Bad magic
    let mut bad_magic = orig_ufv.clone();
    bad_magic[0] = b'X';
    try_corrupt("bad_magic", &bad_magic, Some(&orig_exact));
    // Bad UFV3 version
    let mut bad_ver = orig_ufv.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    try_corrupt("bad_ver", &bad_ver, Some(&orig_exact));
    // Invalid logical_dim == 0
    let mut zero_dim = orig_ufv.clone();
    zero_dim[12..16].copy_from_slice(&0u32.to_le_bytes());
    try_corrupt("zero_dim", &zero_dim, Some(&orig_exact));
    // Padded dim mismatch
    let mut bad_pad = orig_ufv.clone();
    bad_pad[16..20].copy_from_slice(&416u32.to_le_bytes());
    try_corrupt("bad_pad", &bad_pad, Some(&orig_exact));
    // Block size mismatch
    let mut bad_blk = orig_ufv.clone();
    bad_blk[28..32].copy_from_slice(&16u32.to_le_bytes());
    try_corrupt("bad_blk", &bad_blk, Some(&orig_exact));
    // Tile docs mismatch
    let mut bad_tile_docs = orig_ufv.clone();
    bad_tile_docs[32..36].copy_from_slice(&8u32.to_le_bytes());
    try_corrupt("bad_tile_docs", &bad_tile_docs, Some(&orig_exact));
    // S_REF mismatch
    let mut bad_sref = orig_ufv.clone();
    bad_sref[36..44].copy_from_slice(&1000i64.to_le_bytes());
    try_corrupt("bad_sref", &bad_sref, Some(&orig_exact));
    // Trailing byte in index.ufv
    let mut trailing = orig_ufv.clone();
    trailing.push(0);
    try_corrupt("trailing", &trailing, Some(&orig_exact));
    // Truncated body
    try_corrupt(
        "trunc_body",
        &orig_ufv[..orig_ufv.len() - 4],
        Some(&orig_exact),
    );
    // Zero step inside index.ufv
    let n_tiles = 1usize;
    let padded_dim = 384usize;
    let n_blocks = padded_dim / 32;
    let steps_offset = 44 + n_tiles * 16 * padded_dim + n_tiles * 16 * n_blocks * 2;
    let mut zero_step = orig_ufv.clone();
    zero_step[steps_offset..steps_offset + 2].copy_from_slice(&0u16.to_le_bytes());
    try_corrupt("zero_step", &zero_step, Some(&orig_exact));
    // Missing exact_i16.bin
    try_corrupt("missing_exact", &orig_ufv, None);
    // Mismatched exact_i16.bin size
    try_corrupt(
        "bad_exact_len",
        &orig_ufv,
        Some(&orig_exact[..orig_exact.len() - 2]),
    );

    assert!(matches!(
        VerifiedIndex::load(&tmp.path().join("nonexistent"), true),
        Err(UltrafineError::Io(_))
    ));
}

#[test]
fn component_store_persistence_delta_compact_and_corrupt_state() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("store_persist");

    let store = VerifiedStore::options()
        .name("p")
        .dim(384)
        .metric(Metric::Cosine)
        .durability(Durability::Manual)
        .create(&dir)
        .unwrap();
    let initial: Vec<UpsertRecord> = (0..12)
        .map(|i| UpsertRecord {
            id: Some(format!("id_{i}")),
            doc_id: None,
            vector: docs[i * 384..(i + 1) * 384].to_vec(),
            payload: json!({"i": i}),
            sparse: None,
        })
        .collect();
    store.upsert(initial).unwrap();
    store.save(&dir).unwrap();
    drop(store);

    let loaded = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&dir)
        .unwrap();
    assert!(loaded.info().is_mmap);
    loaded
        .upsert(vec![
            UpsertRecord {
                id: Some("id_12".into()),
                doc_id: None,
                vector: docs[12 * 384..13 * 384].to_vec(),
                payload: json!({"i": 12}),
                sparse: None,
            },
            UpsertRecord {
                id: Some("id_13".into()),
                doc_id: None,
                vector: docs[13 * 384..14 * 384].to_vec(),
                payload: json!({"i": 13}),
                sparse: None,
            },
        ])
        .unwrap();
    loaded.delete(&["id_0".into(), "id_1".into()]).unwrap();
    let pre_compact = loaded
        .search(
            &queries[..384],
            &SearchOptions {
                k: 12,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(pre_compact.hits.len(), 12);
    loaded.save(&dir).unwrap();
    drop(loaded);

    let reloaded = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&dir)
        .unwrap();
    assert_eq!(reloaded.len(), 12);
    assert_eq!(reloaded.info().tombstones, 2);
    reloaded.compact().unwrap();
    reloaded.save(&dir).unwrap();
    drop(reloaded);

    let post_compact = VerifiedStore::options()
        .durability(Durability::Manual)
        .load(&dir)
        .unwrap();
    assert_eq!(post_compact.len(), 12);
    assert_eq!(post_compact.info().tombstones, 0);
    let r = post_compact
        .search(
            &queries[..384],
            &SearchOptions {
                k: 3,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r.hits.len(), 3);

    // A fresh persisted store (`n_docs` rows of dimension `dim`) whose active generation's
    // `store_state.bin` is then replaced.
    let corrupt_state = |name: &str, dim: usize, n_docs: usize, state: &[u8]| {
        let d = tmp.path().join(name);
        let s = VerifiedStore::options()
            .name("x")
            .dim(dim)
            .metric(Metric::Cosine)
            .mmap(false)
            .open_or_create(&d)
            .unwrap();
        if n_docs > 0 {
            s.upsert(
                (0..n_docs)
                    .map(|i| UpsertRecord {
                        id: Some(format!("d{i}")),
                        doc_id: None,
                        vector: docs[i * 384..(i + 1) * 384].to_vec(),
                        payload: json!({}),
                        sparse: None,
                    })
                    .collect(),
            )
            .unwrap();
            s.checkpoint().unwrap();
        }
        s.close().unwrap();
        drop(s);
        let gen_path = d.join(format!("gen_{:06}", read_manifest(&d).unwrap().gen_id));
        std::fs::write(gen_path.join("store_state.bin"), state).unwrap();
        (d, gen_path)
    };
    let load = |(d, _): (PathBuf, PathBuf)| {
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&d)
    };
    assert!(matches!(
        load(corrupt_state("bad_state", 4, 0, b"{bad")),
        Err(UltrafineError::CorruptIndex(_))
    ));
    assert!(matches!(
        load(corrupt_state(
            "slots_without_index",
            4,
            0,
            &one_slot_state(Metric::Cosine, 4, 1 << 20),
        )),
        Err(UltrafineError::CorruptIndex(_))
    ));
    // A Q20.20 norm at or above 2^40 (‖x‖ >= 2^20) is corruption, not a value to load.
    assert!(matches!(
        load(corrupt_state(
            "norm_state",
            4,
            0,
            &one_slot_state(Metric::Dot, 4, 1 << 40),
        )),
        Err(UltrafineError::CorruptIndex(m)) if m.contains("2^40")
    ));

    let idx_dir_a = tmp.path().join("idx_a");
    let idx_dir_b = tmp.path().join("idx_b");
    let idx_a = ultrafine_vec::VerifiedIndex::from_f32_mmap(
        384,
        &docs[..8 * 384],
        &idx_dir_a.join("exact_i16.bin"),
    )
    .unwrap();
    idx_a.save(&idx_dir_a).unwrap();
    let idx_mmap = ultrafine_vec::VerifiedIndex::load(&idx_dir_a, true).unwrap();
    idx_mmap.save(&idx_dir_b).unwrap();
    let idx_b = ultrafine_vec::VerifiedIndex::load(&idx_dir_b, true).unwrap();
    assert_eq!(idx_b.len(), 8);

    let mut overflow_ufv = std::fs::read(idx_dir_a.join("index.ufv")).unwrap();
    overflow_ufv[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    let overflow_dir = tmp.path().join("overflow_ufv");
    std::fs::create_dir_all(&overflow_dir).unwrap();
    std::fs::write(overflow_dir.join("index.ufv"), &overflow_ufv).unwrap();
    assert!(matches!(
        ultrafine_vec::VerifiedIndex::load(&overflow_dir, false),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let one_slot = &one_slot_state(Metric::Cosine, 384, 1 << 20);
    assert!(matches!(
        load(corrupt_state("slot_mismatch", 384, 8, one_slot)),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let (missing_ufv_dir, missing_ufv_gen) = corrupt_state("missing_ufv", 384, 0, one_slot);
    let _ = std::fs::remove_file(missing_ufv_gen.join("index.ufv"));
    assert!(matches!(
        VerifiedStore::options()
            .mmap(false)
            .durability(Durability::Manual)
            .load(&missing_ufv_dir),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let empty_dir = tmp.path().join("empty_store");
    let empty_store = VerifiedStore::options()
        .name("empty")
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    empty_store.save(&empty_dir).unwrap();
    let empty_loaded = VerifiedStore::options()
        .mmap(false)
        .durability(Durability::Manual)
        .load(&empty_dir)
        .unwrap();
    assert!(empty_loaded.is_empty());
    assert_eq!(empty_loaded.dim(), None);
}
