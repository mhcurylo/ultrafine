//! Persistence roundtrip, golden UFV1 backward-compatibility, and hostile/corrupt file matrix.

use std::path::PathBuf;

use serde_json::json;
use tempfile::TempDir;
use ultrafine_vec::{
    Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedIndex, VerifiedStore,
};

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
fn component_golden_ufv1_backward_compatibility() {
    let golden_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("ufv_v1_golden");
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let queries = load_f32_fixture("scifact_mini_bge_queries.f32");

    let fresh = VerifiedIndex::from_f32_in_memory(384, &docs).unwrap();
    let v1_mmap = VerifiedIndex::load(&golden_dir, true).unwrap();
    let v1_mem = VerifiedIndex::load(&golden_dir, false).unwrap();

    assert_eq!(v1_mmap.dim(), 384);
    assert_eq!(v1_mmap.len(), 64);
    assert!(v1_mmap.is_mmap_backed());
    assert!(!v1_mem.is_mmap_backed());

    for qi in 0..8 {
        let q = &queries[qi * 384..(qi + 1) * 384];
        let rf = fresh.search_f32(q, 10, true, false).unwrap();
        let r1 = v1_mmap.search_f32(q, 10, true, false).unwrap();
        let r2 = v1_mem.search_f32(q, 10, true, false).unwrap();
        assert_eq!(rf.indices, r1.indices);
        assert_eq!(rf.raw_scores_i64, r1.raw_scores_i64);
        assert_eq!(rf.cert, r1.cert);
        assert_eq!(rf.indices, r2.indices);
    }
}

#[test]
fn component_ufv2_backward_compatibility_and_corrupt() {
    use ultrafine_vec::engine::{ceilsqrt_u64, quantize_f32_to_i16_padded};
    use ultrafine_vec::{BLOCK_SIZE, S_REF};

    let tmp = TempDir::new().unwrap();
    for &(dim, n_docs) in &[(384usize, 20usize), (33usize, 18usize)] {
        let padded_dim = dim.next_multiple_of(BLOCK_SIZE);
        let n_blocks = padded_dim / BLOCK_SIZE;
        let docs = gen_unit_f32(n_docs, dim, 777 + dim as u64);
        let q = gen_unit_f32(1, dim, 888 + dim as u64);

        let mut codes = vec![0u8; n_docs * padded_dim];
        let mut zps = vec![0i16; n_docs * n_blocks];
        let mut steps = vec![1u16; n_docs * n_blocks];
        let mut r_l2 = vec![0u32; n_docs];
        let mut exact_bytes = Vec::with_capacity(n_docs * padded_dim * 2);

        for i in 0..n_docs {
            let mut doc_i16 = vec![0i16; padded_dim];
            quantize_f32_to_i16_padded(&docs[i * dim..(i + 1) * dim], &mut doc_i16).unwrap();
            for &v in &doc_i16 {
                exact_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut res_sq: u64 = 0;
            for b in 0..n_blocks {
                let blk = &doc_i16[b * 32..(b + 1) * 32];
                let mn = *blk.iter().min().unwrap();
                let mx = *blk.iter().max().unwrap();
                let zp = mn as i32;
                let step = (((mx as i32) - zp + 254) / 255).max(1);
                let half = step / 2;
                zps[i * n_blocks + b] = mn;
                steps[i * n_blocks + b] = step as u16;
                for j in 0..32 {
                    let x = blk[j] as i32;
                    let dq = (x - zp + half) / step;
                    codes[i * padded_dim + b * 32 + j] = dq as u8;
                    let r = (x - (zp + dq * step)) as i64;
                    res_sq += (r * r) as u64;
                }
            }
            r_l2[i] = ceilsqrt_u64(res_sq) as u32;
        }

        let mut ufv2 = Vec::new();
        ufv2.extend_from_slice(b"UFV2\0\0\0\0");
        ufv2.extend_from_slice(&2u32.to_le_bytes());
        ufv2.extend_from_slice(&(dim as u32).to_le_bytes());
        ufv2.extend_from_slice(&(padded_dim as u32).to_le_bytes());
        ufv2.extend_from_slice(&(n_docs as u64).to_le_bytes());
        ufv2.extend_from_slice(&(BLOCK_SIZE as u32).to_le_bytes());
        ufv2.extend_from_slice(&S_REF.to_le_bytes());
        ufv2.extend_from_slice(&codes);
        for &z in &zps {
            ufv2.extend_from_slice(&z.to_le_bytes());
        }
        for &s in &steps {
            ufv2.extend_from_slice(&s.to_le_bytes());
        }
        for &r in &r_l2 {
            ufv2.extend_from_slice(&r.to_le_bytes());
        }

        let dir = tmp.path().join(format!("ufv2_d{dim}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.ufv"), &ufv2).unwrap();
        std::fs::write(dir.join("exact_i16.bin"), &exact_bytes).unwrap();

        let fresh = VerifiedIndex::from_f32_in_memory(dim, &docs).unwrap();
        let v2_mmap = VerifiedIndex::load(&dir, true).unwrap();
        let v2_mem = VerifiedIndex::load(&dir, false).unwrap();

        let rf = fresh.search_f32(&q, 5, true, false).unwrap();
        let r1 = v2_mmap.search_f32(&q, 5, true, false).unwrap();
        let r2 = v2_mem.search_f32(&q, 5, true, false).unwrap();
        assert_eq!(rf.indices, r1.indices);
        assert_eq!(rf.raw_scores_i64, r1.raw_scores_i64);
        assert_eq!(rf.cert, r1.cert);
        assert_eq!(rf.indices, r2.indices);

        if dim == 384 {
            let try_bad = |name: &str, bytes: &[u8]| {
                let d = tmp.path().join(name);
                std::fs::create_dir_all(&d).unwrap();
                std::fs::write(d.join("index.ufv"), bytes).unwrap();
                std::fs::write(d.join("exact_i16.bin"), &exact_bytes).unwrap();
                assert!(
                    VerifiedIndex::load(&d, false).is_err(),
                    "{name} should fail"
                );
            };
            try_bad("v2_trunc_hdr", &ufv2[..37]);
            let mut bad_ver = ufv2.clone();
            bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
            try_bad("v2_bad_ver", &bad_ver);
            let mut bad_dims = ufv2.clone();
            bad_dims[16..20].copy_from_slice(&416u32.to_le_bytes());
            try_bad("v2_bad_dims", &bad_dims);
            let mut bad_blk = ufv2.clone();
            bad_blk[28..32].copy_from_slice(&16u32.to_le_bytes());
            try_bad("v2_bad_blk", &bad_blk);
            let mut bad_sref = ufv2.clone();
            bad_sref[32..40].copy_from_slice(&1i64.to_le_bytes());
            try_bad("v2_bad_sref", &bad_sref);
            try_bad("v2_trunc_body", &ufv2[..ufv2.len() - 4]);
            let mut zero_step = ufv2.clone();
            let s_off = 40 + n_docs * padded_dim + n_docs * n_blocks * 2;
            zero_step[s_off..s_off + 2].copy_from_slice(&0u16.to_le_bytes());
            try_bad("v2_zero_step", &zero_step);
        }
    }
}

#[test]
fn component_ufv2_save_load_roundtrip_and_inplace() {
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

            let r0 = idx.search_f32(&q, 5, true, false).unwrap();
            for other in [&loaded_mmap, &loaded_mem, &reloaded] {
                let r1 = other.search_f32(&q, 5, true, false).unwrap();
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

    // 1. Truncated header
    try_corrupt("trunc_hdr", &orig_ufv[..16], Some(&orig_exact));
    // 2. Truncated UFV3 header (41 bytes)
    try_corrupt("trunc_ufv3_hdr", &orig_ufv[..41], Some(&orig_exact));
    // 3. Bad magic
    let mut bad_magic = orig_ufv.clone();
    bad_magic[0] = b'X';
    try_corrupt("bad_magic", &bad_magic, Some(&orig_exact));
    // 4. Bad UFV3 version
    let mut bad_ver = orig_ufv.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    try_corrupt("bad_ver", &bad_ver, Some(&orig_exact));
    // 5. Invalid logical_dim == 0
    let mut zero_dim = orig_ufv.clone();
    zero_dim[12..16].copy_from_slice(&0u32.to_le_bytes());
    try_corrupt("zero_dim", &zero_dim, Some(&orig_exact));
    // 6. Padded dim mismatch
    let mut bad_pad = orig_ufv.clone();
    bad_pad[16..20].copy_from_slice(&416u32.to_le_bytes());
    try_corrupt("bad_pad", &bad_pad, Some(&orig_exact));
    // 7. Block size mismatch
    let mut bad_blk = orig_ufv.clone();
    bad_blk[28..32].copy_from_slice(&16u32.to_le_bytes());
    try_corrupt("bad_blk", &bad_blk, Some(&orig_exact));
    // 8. Tile docs mismatch
    let mut bad_tile_docs = orig_ufv.clone();
    bad_tile_docs[32..36].copy_from_slice(&8u32.to_le_bytes());
    try_corrupt("bad_tile_docs", &bad_tile_docs, Some(&orig_exact));
    // 9. S_REF mismatch
    let mut bad_sref = orig_ufv.clone();
    bad_sref[36..44].copy_from_slice(&1000i64.to_le_bytes());
    try_corrupt("bad_sref", &bad_sref, Some(&orig_exact));
    // 10. Trailing byte in index.ufv
    let mut trailing = orig_ufv.clone();
    trailing.push(0);
    try_corrupt("trailing", &trailing, Some(&orig_exact));
    // 11. Truncated body
    try_corrupt(
        "trunc_body",
        &orig_ufv[..orig_ufv.len() - 4],
        Some(&orig_exact),
    );
    // 12. Zero step inside index.ufv
    let n_tiles = 1usize;
    let padded_dim = 384usize;
    let n_blocks = padded_dim / 32;
    let steps_offset = 44 + n_tiles * 16 * padded_dim + n_tiles * 16 * n_blocks * 2;
    let mut zero_step = orig_ufv.clone();
    zero_step[steps_offset..steps_offset + 2].copy_from_slice(&0u16.to_le_bytes());
    try_corrupt("zero_step", &zero_step, Some(&orig_exact));
    // 12. Missing exact_i16.bin
    try_corrupt("missing_exact", &orig_ufv, None);
    // 13. Mismatched exact_i16.bin size
    try_corrupt(
        "bad_exact_len",
        &orig_ufv,
        Some(&orig_exact[..orig_exact.len() - 2]),
    );

    // 14. UFV1 corrupt version & invalid dim
    let v1_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("ufv_v1_golden");
    let v1_ufv = std::fs::read(v1_dir.join("index.ufv")).unwrap();
    let v1_exact = std::fs::read(v1_dir.join("exact_i16.bin")).unwrap();
    let mut v1_bad_ver = v1_ufv.clone();
    v1_bad_ver[8..12].copy_from_slice(&7u32.to_le_bytes());
    try_corrupt("v1_bad_ver", &v1_bad_ver, Some(&v1_exact));
    let mut v1_bad_dim = v1_ufv;
    v1_bad_dim[12..16].copy_from_slice(&33u32.to_le_bytes());
    try_corrupt("v1_bad_dim", &v1_bad_dim, Some(&v1_exact));

    // Verify missing directory returns UltrafineError::Io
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

    let store = VerifiedStore::new(
        "p",
        Some(384),
        Metric::Cosine,
        Some(dir.clone()),
        false,
        true,
    )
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

    // Load with mmap=true, then upsert two vectors into MmapPlusDelta and search BEFORE compact/save
    let loaded = VerifiedStore::load(&dir, true, false).unwrap();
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
                ordered: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(pre_compact.hits.len(), 12);
    loaded.save(&dir).unwrap();
    drop(loaded);

    let reloaded = VerifiedStore::load(&dir, true, false).unwrap();
    assert_eq!(reloaded.len(), 12);
    assert_eq!(reloaded.info().tombstones, 2);
    reloaded.compact().unwrap();
    reloaded.save(&dir).unwrap();
    drop(reloaded);

    let post_compact = VerifiedStore::load(&dir, true, false).unwrap();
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

    // Corrupt store_state.json cases
    let bad_json_dir = tmp.path().join("bad_json");
    std::fs::create_dir_all(&bad_json_dir).unwrap();
    std::fs::write(bad_json_dir.join("store_state.json"), b"{bad").unwrap();
    assert!(matches!(
        VerifiedStore::load(&bad_json_dir, true, false),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let mismatch_dir = tmp.path().join("mismatch_state");
    std::fs::create_dir_all(&mismatch_dir).unwrap();
    std::fs::write(
        mismatch_dir.join("store_state.json"),
        br#"{"name":"x","metric":"cosine","dim":4,"slot_to_id":["a"],"slot_to_doc_id":[],"payloads":[{}],"doc_norms_q20":[1048576],"tombstones":[false]}"#,
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&mismatch_dir, false, false),
        Err(UltrafineError::CorruptIndex(_))
    ));
    // A Q20.20 norm at or above 2^40 (‖x‖ >= 2^20) is corruption, not a value to load.
    std::fs::write(
        mismatch_dir.join("store_state.json"),
        br#"{"name":"x","metric":"dot","dim":4,"slot_to_id":["a"],"slot_to_doc_id":[null],"payloads":[{}],"doc_norms_q20":[1099511627776],"tombstones":[false]}"#,
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&mismatch_dir, false, false),
        Err(UltrafineError::CorruptIndex(m)) if m.contains("2^40")
    ));

    // Save mmap-backed VerifiedIndex to a brand-new directory + n_docs overflow header check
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

    // VerifiedStore::load slot count mismatch & missing index.ufv & empty dim=None roundtrip
    let slot_mismatch_dir = tmp.path().join("slot_mismatch");
    std::fs::create_dir_all(&slot_mismatch_dir).unwrap();
    idx_a.save(&slot_mismatch_dir).unwrap();
    std::fs::write(
        slot_mismatch_dir.join("store_state.json"),
        br#"{"name":"x","metric":"cosine","dim":384,"slot_to_id":["a"],"slot_to_doc_id":[null],"payloads":[{}],"doc_norms_q20":[1048576],"tombstones":[false]}"#,
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&slot_mismatch_dir, false, false),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let missing_ufv_dir = tmp.path().join("missing_ufv");
    std::fs::create_dir_all(&missing_ufv_dir).unwrap();
    std::fs::write(
        missing_ufv_dir.join("store_state.json"),
        br#"{"name":"x","metric":"cosine","dim":384,"slot_to_id":["a"],"slot_to_doc_id":[null],"payloads":[{}],"doc_norms_q20":[1048576],"tombstones":[false]}"#,
    )
    .unwrap();
    assert!(matches!(
        VerifiedStore::load(&missing_ufv_dir, false, false),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let empty_dir = tmp.path().join("empty_store");
    let empty_store =
        VerifiedStore::new("empty", None, Metric::Cosine, None, false, false).unwrap();
    empty_store.save(&empty_dir).unwrap();
    let empty_loaded = VerifiedStore::load(&empty_dir, false, false).unwrap();
    assert!(empty_loaded.is_empty());
    assert_eq!(empty_loaded.dim(), None);
}
