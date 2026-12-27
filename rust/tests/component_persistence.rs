//! Persistence roundtrip, and hostile/corrupt file matrix.

use crate::common::ufv4;
use crate::ids;
use ids::rid;

use std::path::PathBuf;
use ultrafine_vec::Durability;
use ultrafine_vec::INLINE;

use tempfile::TempDir;
use ultrafine_vec::disk::manifest::read_manifest;
use ultrafine_vec::disk::segment::{self, Segment};
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::payload::PayloadSpan;
use ultrafine_vec::{Metric, SearchOptions, UltrafineError, UpsertRecord, VerifiedStore, payload};

/// An encoded `segment.bin` with one live slot (the store has no index file).
fn one_slot_segment(dim: usize, norm_q20: u64) -> Vec<u8> {
    let segment = Segment {
        dim: Some(dim),
        ids: vec![1.into()],
        doc_ids: vec![None],
        payload_spans: vec![Some(PayloadSpan { offset: 8, len: 2 })],
        doc_norms_q20: vec![norm_q20],
        tombstone_words: vec![0],
        ..Segment::default()
    };
    let mut out = Vec::new();
    segment::encode(&segment, &mut out).unwrap();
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

/// `index.ufv` bytes with the CRC32 trailer recomputed, so a changed value reaches the checks
/// behind it.
fn reseal_ufv(mut b: Vec<u8>) -> Vec<u8> {
    let n = b.len() - 4;
    let crc = crc32fast::hash(&b[..n]);
    b[n..].copy_from_slice(&crc.to_le_bytes());
    b
}

/// Where the codes start in `index.ufv`: a 44-byte header and 20 zeros.
const UFV_CODES: usize = 64;

/// Byte offsets of the block metadata, `r_l2`, `d_hat_l2` and `u_sq` columns of an index of
/// `n` rows of `padded_dim`. The first steps are 8 bytes into the metadata.
fn ufv_columns(n: usize, padded_dim: usize) -> [usize; 4] {
    let groups = n * padded_dim.div_ceil(128);
    let metas = UFV_CODES + groups * 128;
    let r = metas + groups * 16;
    [metas, r, r + 4 * n, r + 8 * n]
}

fn corrupt_message(dir: &std::path::Path) -> String {
    match VerifiedIndex::load(dir, true) {
        Err(UltrafineError::CorruptIndex(m)) => m,
        Err(e) => panic!("expected CorruptIndex, got {e}"),
        Ok(_) => panic!("damaged index loaded"),
    }
}

/// `VerifiedIndex::load` checks the CRC32 at the end of `index.ufv`: one flipped bit in any column
/// or in the trailer fails the load, zeroed error bounds included.
#[test]
fn index_load_rejects_flipped_bytes() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let tmp = TempDir::new().unwrap();
    let (n, dim) = (40, 384);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs[..dim * n]).unwrap();
    idx.save(tmp.path()).unwrap();
    let ufv = tmp.path().join("index.ufv");
    let good = std::fs::read(&ufv).unwrap();
    let cols = ufv_columns(n, dim);
    assert_eq!(cols[3] + 8 * n + 4, good.len());

    for at in [
        UFV_CODES - 1,
        UFV_CODES,
        5000,
        cols[0],
        cols[0] + 8,
        cols[1],
        cols[2],
        cols[3],
        good.len() - 1,
    ] {
        for bit in [0x01, 0x80] {
            let mut b = good.clone();
            b[at] ^= bit;
            std::fs::write(&ufv, &b).unwrap();
            assert!(corrupt_message(tmp.path()).contains("CRC32"), "byte {at}");
        }
    }
    let mut b = good.clone();
    b[cols[1]..cols[3]].fill(0);
    std::fs::write(&ufv, &b).unwrap();
    assert!(corrupt_message(tmp.path()).contains("CRC32"));

    std::fs::write(&ufv, &good).unwrap();
    assert_eq!(VerifiedIndex::load(tmp.path(), true).unwrap().len(), n);
}

/// Values no index has are refused even under a matching CRC32, and a file of the previous
/// version is named as such.
#[test]
fn index_load_range_checks_resealed_columns() {
    let docs = load_f32_fixture("scifact_mini_bge_docs.f32");
    let tmp = TempDir::new().unwrap();
    let (n, dim) = (20, 384);
    let idx = VerifiedIndex::from_f32_in_memory(dim, &docs[..dim * n]).unwrap();
    idx.save(tmp.path()).unwrap();
    let ufv = tmp.path().join("index.ufv");
    let good = std::fs::read(&ufv).unwrap();
    assert_eq!(reseal_ufv(good.clone()), good, "the trailer is the CRC32");
    let [metas, r, d_hat, u_sq] = ufv_columns(n, dim);
    let steps = metas + 8;
    let last = 4 * (n - 1);
    let cases: [(&str, usize, Vec<u8>); 6] = [
        ("block step 0", steps, 0u16.to_le_bytes().to_vec()),
        ("block step 258", steps, 258u16.to_le_bytes().to_vec()),
        ("r_l2", r + last, u32::MAX.to_le_bytes().to_vec()),
        ("r_l2", r, 2510u32.to_le_bytes().to_vec()),
        ("d_hat_l2", d_hat + last, u32::MAX.to_le_bytes().to_vec()),
        ("u_sq", u_sq, u64::MAX.to_le_bytes().to_vec()),
    ];
    for (what, at, value) in cases {
        let mut b = good.clone();
        b[at..at + value.len()].copy_from_slice(&value);
        std::fs::write(&ufv, reseal_ufv(b)).unwrap();
        let m = corrupt_message(tmp.path());
        assert!(m.contains(what) && !m.contains("CRC32"), "{what}: {m}");
    }

    // Version 3 had no trailer.
    let mut old = good[..good.len() - 4].to_vec();
    old[8..12].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(&ufv, &old).unwrap();
    let m = corrupt_message(tmp.path());
    assert!(m.contains("version 3") && m.contains("rebuild"), "{m}");
}

/// An `index.ufv` of version 4, written by 0.4.1, loads as the index its vectors give, and is saved
/// in the current version. Its values are checked like those of the current version.
#[test]
fn index_load_reads_version_4() {
    const DIM: usize = 200;
    let old = include_bytes!("fixtures/index_v0_4_1.ufv");
    let rows: Vec<f32> = (0..37usize)
        .flat_map(|i| (0..DIM).map(move |j| ((i * 31 + j * 17 + i * j) % 23) as f32 - 11.0))
        .collect();
    let tmp = TempDir::new().unwrap();
    let [fresh, dir, again] = ["fresh", "old", "again"].map(|d| tmp.path().join(d));
    let idx = VerifiedIndex::from_f32_in_memory(DIM, &rows).unwrap();
    idx.save(&fresh).unwrap();
    idx.save(&dir).unwrap();
    std::fs::write(dir.join("index.ufv"), old).unwrap();
    let loaded = VerifiedIndex::load(&dir, true).unwrap();
    for q in rows.chunks(DIM) {
        let [a, b] = [&idx, &loaded].map(|x| x.search_f32(q, 5, INLINE).unwrap());
        assert_eq!((a.indices, a.raw_scores_i64), (b.indices, b.raw_scores_i64));
    }
    loaded.save(&again).unwrap();
    let [want, got] = [&fresh, &again].map(|d| std::fs::read(d.join("index.ufv")).unwrap());
    assert_eq!(got[8..12], 5u32.to_le_bytes());
    assert!(got == want);

    let ufv = std::fs::read(fresh.join("index.ufv")).unwrap();
    assert!(
        ufv4::to_version_4(&ufv) == old,
        "the writer other tests use"
    );

    // 3 tiles of 7 blocks: 512 code bytes, 16 zero points and 16 steps each.
    let steps = 44 + 3 * 7 * (512 + 32); // version 4 has no zeros after the header
    let mut damaged = old.to_vec();
    damaged[steps..steps + 2].copy_from_slice(&258u16.to_le_bytes());
    std::fs::write(dir.join("index.ufv"), &damaged).unwrap();
    assert!(corrupt_message(&dir).contains("CRC32"));
    std::fs::write(dir.join("index.ufv"), reseal_ufv(damaged)).unwrap();
    assert!(corrupt_message(&dir).contains("block step 258"));
    let mut wrong_tile = old.to_vec();
    wrong_tile[32..36].copy_from_slice(&8u32.to_le_bytes());
    std::fs::write(dir.join("index.ufv"), reseal_ufv(wrong_tile)).unwrap();
    assert!(corrupt_message(&dir).contains("tile_docs"));
}

/// A step that no block has is found in the last, partly used group of a row, and what its padding
/// holds is not.
#[test]
fn index_load_checks_the_steps_of_a_partial_group() {
    let (n, dim) = (3, 200);
    let rows: Vec<f32> = (0..n * dim).map(|i| (i * 7 % 23) as f32 - 11.0).collect();
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_in_memory(dim, &rows).unwrap();
    idx.save(tmp.path()).unwrap();
    let ufv = tmp.path().join("index.ufv");
    let good = std::fs::read(&ufv).unwrap();
    // Blocks 4..7 of the last row, then the padding block.
    let steps = ufv_columns(n, dim)[1] - 8;
    for b in 0..4 {
        let mut bad = good.clone();
        bad[steps + 2 * b..][..2].copy_from_slice(&300u16.to_le_bytes());
        std::fs::write(&ufv, reseal_ufv(bad)).unwrap();
        if b < 3 {
            assert!(corrupt_message(tmp.path()).contains("block step 300"));
            continue;
        }
        let loaded = VerifiedIndex::load(tmp.path(), true).unwrap();
        for q in rows.chunks(dim) {
            let [a, b] = [&idx, &loaded].map(|x| x.search_f32(q, 3, INLINE).unwrap());
            assert_eq!((a.indices, a.raw_scores_i64), (b.indices, b.raw_scores_i64));
        }
    }
}

/// The range checks accept every index the quantizer can build: rows over the whole `i16` range,
/// far above a unit vector's norm, load and search as saved.
#[test]
fn index_load_accepts_extreme_i16_rows() {
    let dim = 64;
    let mut rows = vec![i16::MIN; dim];
    rows.extend(vec![i16::MAX; dim]);
    // Spans of 65535 take the largest step, 257; `128 + 257 j` lies halfway between two codes.
    rows.extend((0..dim).map(|j| match j % 32 {
        0 => i16::MIN,
        1 => i16::MAX,
        j => (-32768 + 128 + 257 * (j as i32 * 8)) as i16,
    }));
    rows.extend(vec![0; dim]);
    let idx = VerifiedIndex::from_i16_in_memory(dim, rows.clone()).unwrap();
    let tmp = TempDir::new().unwrap();
    idx.save(tmp.path()).unwrap();
    let loaded = VerifiedIndex::load(tmp.path(), true).unwrap();
    for q in rows.chunks(dim) {
        let (a, b) = (
            idx.search_i16(q, 2, INLINE).unwrap(),
            loaded.search_i16(q, 2, INLINE).unwrap(),
        );
        assert_eq!((a.indices, a.raw_scores_i64), (b.indices, b.raw_scores_i64));
    }
}

/// Files with no data behind their length, whose header matches it: more rows than can be allocated
/// is an error, not an abort. Linux file systems refuse files of this length.
#[cfg(target_os = "macos")]
#[test]
fn index_load_refuses_more_rows_than_fit_in_memory() {
    let tmp = TempDir::new().unwrap();
    let idx = VerifiedIndex::from_f32_in_memory(32, &[1.0; 32]).unwrap();
    idx.save(tmp.path()).unwrap();
    let ufv = tmp.path().join("index.ufv");
    let v5 = std::fs::read(&ufv).unwrap();
    // 144 bytes of codes and metadata and 16 of norms per row, or 36 and 16.
    for (header, codes, row) in [
        (ufv4::to_version_4(&v5), 44, 52),
        (v5, UFV_CODES as u64, 160),
    ] {
        let n = (1u64 << 54) / row / 16 * 16;
        let mut b = header[..44].to_vec();
        b[20..28].copy_from_slice(&n.to_le_bytes());
        std::fs::write(&ufv, &b).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&ufv).unwrap();
        file.set_len(codes + n * row + 4).unwrap();
        let Err(UltrafineError::Io(e)) = VerifiedIndex::load(tmp.path(), true) else {
            panic!("expected an I/O error");
        };
        assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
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
    // Codes per group mismatch
    let mut bad_group = orig_ufv.clone();
    bad_group[32..36].copy_from_slice(&64u32.to_le_bytes());
    try_corrupt("bad_group", &bad_group, Some(&orig_exact));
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
    let steps_offset = ufv_columns(8, 384)[0] + 8;
    let mut zero_step = orig_ufv.clone();
    zero_step[steps_offset..steps_offset + 2].copy_from_slice(&0u16.to_le_bytes());
    try_corrupt("zero_step", &reseal_ufv(zero_step), Some(&orig_exact));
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
        .map(|i| {
            UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                .with_id(rid(format!("id_{i}")))
                .with_payload(payload!({"i": i}))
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
            UpsertRecord::new(docs[12 * 384..13 * 384].to_vec())
                .with_id(rid("id_12"))
                .with_payload(payload!({"i": 12})),
            UpsertRecord::new(docs[13 * 384..14 * 384].to_vec())
                .with_id(rid("id_13"))
                .with_payload(payload!({"i": 13})),
        ])
        .unwrap();
    loaded.delete(&[rid("id_0"), rid("id_1")]).unwrap();
    let pre_compact = loaded
        .search(&queries[..384], &SearchOptions::default().with_k(12))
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
        .search(&queries[..384], &SearchOptions::default().with_k(3))
        .unwrap();
    assert_eq!(r.hits.len(), 3);

    // A fresh persisted store (`n_docs` rows of dimension `dim`) whose active generation's
    // `segment.bin` is then replaced.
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
                    .map(|i| {
                        UpsertRecord::new(docs[i * 384..(i + 1) * 384].to_vec())
                            .with_id(rid(format!("d{i}")))
                    })
                    .collect(),
            )
            .unwrap();
            s.checkpoint().unwrap();
        }
        s.close().unwrap();
        drop(s);
        let gen_path = d.join(format!("gen_{:06}", read_manifest(&d).unwrap().gen_id));
        std::fs::write(gen_path.join("segment.bin"), state).unwrap();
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
            &one_slot_segment(4, 1 << 20),
        )),
        Err(UltrafineError::CorruptIndex(m)) if m.contains("rows")
    ));
    // A Q20.20 norm at or above 2^40 (‖x‖ >= 2^20) is corruption, not a value to load.
    assert!(matches!(
        load(corrupt_state(
            "norm_state",
            4,
            0,
            &one_slot_segment(4, 1 << 40),
        )),
        Err(UltrafineError::CorruptIndex(m)) if m.contains("2^40")
    ));

    let idx_dir_a = tmp.path().join("idx_a");
    let idx_dir_b = tmp.path().join("idx_b");
    let idx_a = ultrafine_vec::engine::VerifiedIndex::from_f32_mmap(
        384,
        &docs[..8 * 384],
        &idx_dir_a.join("exact_i16.bin"),
    )
    .unwrap();
    idx_a.save(&idx_dir_a).unwrap();
    let idx_mmap = ultrafine_vec::engine::VerifiedIndex::load(&idx_dir_a, true).unwrap();
    idx_mmap.save(&idx_dir_b).unwrap();
    let idx_b = ultrafine_vec::engine::VerifiedIndex::load(&idx_dir_b, true).unwrap();
    assert_eq!(idx_b.len(), 8);

    let mut overflow_ufv = std::fs::read(idx_dir_a.join("index.ufv")).unwrap();
    overflow_ufv[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    let overflow_dir = tmp.path().join("overflow_ufv");
    std::fs::create_dir_all(&overflow_dir).unwrap();
    std::fs::write(overflow_dir.join("index.ufv"), &overflow_ufv).unwrap();
    assert!(matches!(
        ultrafine_vec::engine::VerifiedIndex::load(&overflow_dir, false),
        Err(UltrafineError::CorruptIndex(_))
    ));

    let one_slot = &one_slot_segment(384, 1 << 20);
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
