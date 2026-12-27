//! On-disk delta chunks: a healthy chunked store verifies and scrubs clean; every way of
//! damaging a chunk or the manifest that names it is refused at open with `CorruptIndex` (and,
//! where the file layer can see it, reported by `verify_dir`), never a panic or a wrong read.

use crate::common::ufv4;
use crate::ids;
use ids::{IdName, rid, rids};

use std::fs;
use std::path::{Path, PathBuf};

use tempfile::TempDir;
use ultrafine_vec::Durability;
use ultrafine_vec::disk::checksum::write_checksums;
use ultrafine_vec::disk::manifest::{Manifest, read_manifest, write_manifest_atomic};
use ultrafine_vec::disk::segment::{self, Segment};
use ultrafine_vec::engine::VerifiedIndex;
use ultrafine_vec::{
    FieldIndexType, FilterExpr, Metric, Payload, SearchOptions, SparseVector, UltrafineError,
    UpsertRecord, VerifiedStore, payload,
};

const DIM: usize = 8;
const BASE: usize = 1500;

fn rec(id: &str, seed: u64, payload: Payload) -> UpsertRecord {
    UpsertRecord::new(
        (0..DIM as u64)
            .map(|d| (((seed * 131 + d * 17) % 41) as f32) - 20.0)
            .collect(),
    )
    .with_id(rid(id))
    .with_doc_id(format!("d{}", seed % 5))
    .with_payload(payload)
    .with_sparse(
        seed.is_multiple_of(3)
            .then(|| SparseVector::new(vec![seed as u32 % 50, 77], vec![2, 3]).unwrap()),
    )
}

fn open(dir: &Path, mmap: bool) -> VerifiedStore {
    VerifiedStore::options()
        .name("f")
        .dim(DIM)
        .metric(Metric::Cosine)
        .mmap(mmap)
        .open_or_create(dir)
        .unwrap()
}

fn chunk_dirs(dir: &Path) -> Vec<PathBuf> {
    let m = read_manifest(dir).unwrap();
    m.chunks
        .iter()
        .map(|&id| dir.join(format!("delta_{id:06}")))
        .collect()
}

/// Main of `BASE` slots with one slot deleted before it was written; then a chunk of rows,
/// patches, deletions and TTLs; then a chunk of patches only. Returns the state hash.
fn fixture(dir: &Path) -> [u8; 32] {
    let s = open(dir, false);
    for (field, kind) in [
        ("tag", FieldIndexType::Keyword),
        ("i", FieldIndexType::Integer),
        ("x", FieldIndexType::Float),
        ("on", FieldIndexType::Bool),
        ("at", FieldIndexType::Datetime),
    ] {
        s.create_payload_index(field, kind).unwrap();
    }
    s.upsert(
        (0..BASE)
            .map(|i| {
                let p = payload!({ "tag": "a", "i": i, "x": i as f64 / 2.0, "on": i % 2 == 0,
                    "at": "2026-12-18T00:00:00Z" });
                rec(&format!("k{i}"), i as u64, p)
            })
            .collect(),
    )
    .unwrap();
    s.delete(&[rid("k0")]).unwrap();
    s.checkpoint().unwrap();
    s.upsert(
        (0..30)
            .map(|i| {
                rec(
                    &format!("n{i}"),
                    i,
                    payload!({ "tag": "b", "expires_at_ms": 1u64 << 50 }),
                )
            })
            .collect(),
    )
    .unwrap();
    for i in 1..6 {
        s.update_payload(rid(format!("k{i}")), payload!({ "tag": "c" }))
            .unwrap();
    }
    s.delete(&[rid("k10"), rid("k11")]).unwrap();
    s.checkpoint().unwrap();
    for i in [20, 40, 60] {
        s.update_payload(rid(format!("k{i}")), payload!({ "tag": "d" }))
            .unwrap();
    }
    s.checkpoint().unwrap();
    assert_eq!(
        chunk_dirs(dir).len(),
        2,
        "{:?}",
        read_manifest(dir).unwrap()
    );
    let hash = s.state_hash(Some(0)).unwrap();
    s.close().unwrap();
    hash
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap() {
        let e = e.unwrap();
        let out = dst.join(e.file_name());
        if e.path().is_dir() {
            copy_dir(&e.path(), &out);
        } else if e.file_name() != ".lock" {
            fs::copy(e.path(), &out).unwrap();
        }
    }
}

fn assert_refused(dir: &Path, what: &str) {
    for mmap in [false, true] {
        let res = VerifiedStore::options().mmap(mmap).load(dir);
        assert!(
            matches!(res, Err(UltrafineError::CorruptIndex(_))),
            "{what} mmap {mmap}: {:?}",
            res.map(|_| ())
        );
    }
}

fn assert_reported(dir: &Path, what: &str) {
    let rep = VerifiedStore::verify_dir(dir).unwrap();
    assert!(!rep.is_ok(), "{what}: {rep:#?}");
}

/// Rewrite chunk `i`'s `segment.bin` from an edited decode, with fresh block checksums.
fn edit_delta(dir: &Path, i: usize, f: impl FnOnce(&mut Segment)) {
    let c = &chunk_dirs(dir)[i];
    let mut s = segment::read(c).unwrap();
    f(&mut s);
    segment::write(c, &s).unwrap();
    write_checksums(c).unwrap();
}

/// Edit chunk `i`'s `segment.bin` body bytes and restore its CRC, with fresh block checksums.
fn edit_bytes(dir: &Path, i: usize, f: impl FnOnce(&mut Vec<u8>)) {
    let c = &chunk_dirs(dir)[i];
    let path = c.join("segment.bin");
    let bytes = fs::read(&path).unwrap();
    let mut body = bytes[..bytes.len() - 4].to_vec();
    f(&mut body);
    let crc = crc32fast::hash(&body);
    body.extend_from_slice(&crc.to_le_bytes());
    fs::write(&path, &body).unwrap();
    write_checksums(c).unwrap();
}

#[test]
fn chunked_store_verifies_and_scrubs_clean() {
    let tmp = TempDir::new().unwrap();
    let hash = fixture(tmp.path());
    let rep = VerifiedStore::verify_dir(tmp.path()).unwrap();
    assert!(rep.is_ok(), "{rep:#?}");
    assert!(
        rep.checks
            .iter()
            .any(|c| c.file.ends_with("index.ufv") && c.file.starts_with("delta_")),
        "{rep:#?}"
    );
    for mmap in [false, true] {
        let s = open(tmp.path(), mmap);
        assert_eq!(s.state_hash(Some(0)).unwrap(), hash);
        assert!(s.verify().unwrap().is_ok());
        let mut cursor = None;
        loop {
            let p = s.scrub(cursor, 4096).unwrap();
            assert!(p.issues.is_empty(), "{:?}", p.issues);
            assert!(!p.restarted);
            let Some(next) = p.next else { break };
            cursor = Some(next);
        }
        s.close().unwrap();
    }
}

/// State hash and the hits of single, batched and filtered searches.
fn answers(s: &VerifiedStore) -> String {
    let queries: Vec<f32> = (0..9u64)
        .flat_map(|q| (0..DIM as u64).map(move |d| ((q * 37 + d * 11) % 29) as f32 - 14.0))
        .collect();
    let all = SearchOptions::default().with_k(25);
    let tagged = all
        .clone()
        .with_filter(FilterExpr::eq("tag", serde_json::json!("b")));
    let mut hits = Vec::new();
    for o in [&all, &tagged] {
        for q in queries.chunks(DIM) {
            hits.push(s.search(q, o).unwrap().hits);
        }
        let batch = s.search_batch(&queries, DIM, o).unwrap();
        hits.extend(batch.into_iter().map(|r| r.hits));
    }
    format!("{:?} {hits:?}", s.state_hash(Some(0)).unwrap())
}

/// `index.ufv` versions of Main and the chunks with rows.
fn ufv_versions(dir: &Path) -> Vec<u32> {
    let main = dir.join(format!("gen_{:06}", read_manifest(dir).unwrap().main_gen));
    std::iter::once(main)
        .chain(chunk_dirs(dir))
        .filter_map(|d| fs::read(d.join("index.ufv")).ok())
        .map(|b| ufv4::version(&b))
        .collect()
}

/// A store of 0.4.x, and one whose newer chunks lie on a Main of 0.4.x, answer like a store of this
/// version through reopen, backup, append, checkpoint, disk fold and compaction.
#[test]
fn stores_of_both_index_versions_answer_like_a_new_one() {
    let tmp = TempDir::new().unwrap();
    let new = tmp.path().join("new");
    fixture(&new);
    let more = |s: &VerifiedStore, from: u64, n: u64| {
        let row = |i| rec(&format!("m{i}"), i, payload!({ "tag": "b" }));
        s.upsert((from..from + n).map(row).collect()).unwrap();
    };
    for mmap in [false, true] {
        let mut want: Option<Vec<String>> = None;
        for (name, main_only) in [("n", None), ("old", Some(false)), ("mixed", Some(true))] {
            let dir = tmp.path().join(format!("{name}{mmap}"));
            copy_dir(&new, &dir);
            if let Some(main_only) = main_only {
                ufv4::age_store(&dir, main_only);
            }
            let versions = match main_only {
                None => [5, 5],
                Some(false) => [4, 4],
                Some(true) => [4, 5],
            };
            assert_eq!(ufv_versions(&dir), versions, "{name}");
            let format = if main_only == Some(false) { 2 } else { 3 };
            assert_eq!(read_manifest(&dir).unwrap().format_version, format);
            assert!(VerifiedStore::verify_dir(&dir).unwrap().is_ok(), "{name}");

            let mut got = Vec::new();
            let s = open(&dir, mmap);
            got.push(answers(&s));
            // A backup links the files as they are.
            let copy = tmp.path().join(format!("{name}{mmap}-backup"));
            s.backup(&copy).unwrap();
            assert_eq!(ufv_versions(&copy), versions, "{name}");
            assert_eq!(read_manifest(&copy).unwrap().format_version, format);
            assert!(VerifiedStore::verify_dir(&copy).unwrap().is_ok(), "{name}");
            got.push(answers(&open(&copy, mmap)));

            more(&s, 0, 40);
            got.push(answers(&s));
            s.checkpoint().unwrap();
            assert_eq!(ufv_versions(&dir)[0], versions[0], "{name}: Main is kept");
            assert_eq!(ufv_versions(&dir).last(), Some(&5), "{name}");
            assert_eq!(read_manifest(&dir).unwrap().format_version, 3);
            s.close().unwrap();
            drop(s);
            assert!(VerifiedStore::verify_dir(&dir).unwrap().is_ok(), "{name}");
            let s = open(&dir, mmap);
            got.push(answers(&s));

            // More rows than Main has: the checkpoint folds the chunks into a new Main.
            more(&s, 40, BASE as u64 + 100);
            s.checkpoint().unwrap();
            assert!(chunk_dirs(&dir).is_empty(), "{name}");
            assert_eq!(ufv_versions(&dir), [5], "{name}");
            got.push(answers(&s));
            s.compact().unwrap();
            got.push(answers(&s));
            s.close().unwrap();
            drop(s);
            got.push(answers(&open(&dir, mmap)));
            match &want {
                None => want = Some(got),
                Some(want) => {
                    for (step, (got, want)) in got.iter().zip(want).enumerate() {
                        assert!(got == want, "{name} mmap {mmap} step {step}");
                    }
                }
            }
        }
    }
}

#[test]
fn damaged_delta_files_are_refused() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    type Case = (&'static str, bool, Box<dyn Fn(&Path)>);
    let cases: Vec<Case> = vec![
        (
            "truncated",
            true,
            Box::new(|d| fs::write(chunk_dirs(d)[0].join("segment.bin"), [1u8, 2]).unwrap()),
        ),
        (
            "bad magic",
            true,
            Box::new(|d| edit_bytes(d, 0, |b| b[0] ^= 1)),
        ),
        (
            "bad version",
            true,
            Box::new(|d| edit_bytes(d, 0, |b| b[4] ^= 1)),
        ),
        (
            // magic, version, from, rows, dim, sparse nnz, field count, then "tag" (u32 len).
            "unknown field index type",
            true,
            Box::new(|d| edit_bytes(d, 0, |b| b[4 + 4 + 8 * 4 + 4 + 4 + 3] = 99)),
        ),
        (
            "trailing bytes",
            true,
            Box::new(|d| edit_bytes(d, 0, |b| b.push(0))),
        ),
        (
            "bitmap a word short",
            true,
            Box::new(|d| edit_bytes(d, 1, |b| b.truncate(b.len() - 8))),
        ),
        (
            "expiry count",
            true,
            Box::new(|d| {
                let words = segment::read(&chunk_dirs(d)[1])
                    .unwrap()
                    .tombstone_words
                    .len();
                edit_bytes(d, 1, |b| {
                    let at = b.len() - 8 * words - 8;
                    b[at] ^= 1;
                });
            }),
        ),
        (
            "bits past the last slot",
            true,
            Box::new(|d| {
                edit_delta(d, 1, |s| {
                    assert_ne!(s.end() % 64, 0);
                    *s.tombstone_words.last_mut().unwrap() |= 1 << 63;
                })
            }),
        ),
        (
            "patches not ascending",
            true,
            Box::new(|d| {
                edit_delta(d, 1, |s| {
                    assert!(s.patches.len() > 1);
                    s.patches.reverse();
                })
            }),
        ),
        (
            "gap between chunks",
            true,
            Box::new(|d| {
                edit_delta(d, 0, |s| {
                    s.from += 1;
                    if s.tombstone_words.len() as u64 != s.end().div_ceil(64) {
                        s.tombstone_words.push(0);
                    }
                })
            }),
        ),
        (
            "index rows",
            true,
            Box::new(|d| {
                edit_delta(d, 0, |s| {
                    s.ids.push(rid("ghost"));
                    s.doc_ids.push(None);
                    s.payload_spans.push(s.payload_spans[0]);
                    s.doc_norms_q20.push(0);
                    if s.tombstone_words.len() as u64 != s.end().div_ceil(64) {
                        s.tombstone_words.push(0);
                    }
                })
            }),
        ),
        (
            "dim",
            false,
            Box::new(|d| edit_delta(d, 0, |s| s.dim = Some(DIM + 1))),
        ),
        (
            "dim of a chunk without rows",
            false,
            Box::new(|d| {
                edit_delta(d, 1, |s| {
                    assert!(s.ids.is_empty());
                    s.dim = Some(DIM + 1);
                })
            }),
        ),
        (
            "norm out of range",
            true,
            Box::new(|d| edit_delta(d, 0, |s| s.doc_norms_q20[0] = 1 << 40)),
        ),
        (
            "sparse nnz",
            false,
            Box::new(|d| edit_delta(d, 0, |s| s.sparse_nnz += 1)),
        ),
        (
            "Main deletion revived",
            false,
            Box::new(|d| edit_delta(d, 1, |s| s.tombstone_words[0] &= !1)),
        ),
        (
            "live slot without payload",
            true,
            Box::new(|d| edit_delta(d, 0, |s| s.payload_spans[0] = None)),
        ),
    ];
    for (what, file_level, damage) in cases {
        let case = TempDir::new().unwrap();
        copy_dir(tmp.path(), case.path());
        damage(case.path());
        assert_refused(case.path(), what);
        if file_level {
            assert_reported(case.path(), what);
        }
    }
}

#[test]
fn inconsistent_manifests_are_refused() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    let m0 = read_manifest(tmp.path()).unwrap();
    let main = m0.main_gen;
    type Edit = Box<dyn Fn(&mut Manifest)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("chunks end before gen_id", Box::new(|m| m.gen_id += 1)),
        (
            "chunk not after Main",
            Box::new(move |m| m.chunks[0] = main),
        ),
        ("chunks not increasing", Box::new(|m| m.chunks.swap(0, 1))),
        ("Main without chunks", Box::new(|m| m.chunks.clear())),
        ("Main generation zero", Box::new(|m| m.main_gen = 0)),
    ];
    for (what, edit) in cases {
        let case = TempDir::new().unwrap();
        copy_dir(tmp.path(), case.path());
        let mut m = m0.clone();
        edit(&mut m);
        write_manifest_atomic(case.path(), &m).unwrap();
        let res = VerifiedStore::options().mmap(false).load(case.path());
        assert!(res.is_err(), "{what}");
    }
}

/// A chunk of more rows than one copy batch (4096), and a chunk of patches only, reopen to
/// the same state in both modes.
#[test]
fn large_and_patch_only_chunks_reopen() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), true);
    s.upsert(
        (0..6000)
            .map(|i| rec(&format!("k{i}"), i, payload!({ "i": i })))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    s.upsert(
        (0..4500)
            .map(|i| rec(&format!("n{i}"), i + 7, payload!({ "n": i })))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    s.update_payload(rid("k5"), payload!({ "p": 1 })).unwrap();
    s.checkpoint().unwrap();
    let m = read_manifest(tmp.path()).unwrap();
    assert_eq!(m.chunks.len(), 2, "{m:?}");
    let hash = s.state_hash(Some(0)).unwrap();
    s.close().unwrap();
    drop(s);
    for mmap in [false, true] {
        let re = open(tmp.path(), mmap);
        assert_eq!(re.state_hash(Some(0)).unwrap(), hash);
        assert_eq!(
            re.get(rid("k5")).unwrap().unwrap().payload,
            payload!({ "p": 1 })
        );
        re.close().unwrap();
    }
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
}

/// A cursor inside a chunk that a merge removes resumes at the start of the merged chunk, and
/// the pass ends.
#[test]
fn scrub_cursor_survives_a_chunk_merge() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    let s = open(tmp.path(), false);
    let mut cursor = None;
    let inside = loop {
        let p = s.scrub(cursor, 4096).unwrap();
        let next = p.next.expect("the chunks are not reached in one block");
        let (_, chunk, _, _) = next.into();
        if chunk != 0 {
            break next;
        }
        cursor = Some(next);
    };
    s.upsert(
        (0..200)
            .map(|i| rec(&format!("m{i}"), i, payload!({ "tag": "m" })))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    let ids = read_manifest(tmp.path()).unwrap().chunks;
    let (_, chunk, _, _) = inside.into();
    assert!(!ids.contains(&chunk), "merged away: {ids:?}");
    let mut cursor = Some(inside);
    let mut steps = 0;
    while let Some(c) = cursor {
        let p = s.scrub(Some(c), 4096).unwrap();
        assert!(!p.restarted && p.issues.is_empty(), "{p:?}");
        cursor = p.next;
        steps += 1;
        assert!(steps < 1000);
    }
    s.close().unwrap();
}

/// A store of several vector parts with every row deleted answers searches with no hits.
#[test]
fn all_deleted_parts_search_empty() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    let s = open(tmp.path(), true);
    let ids: Vec<String> = s
        .list(None, None)
        .unwrap()
        .into_iter()
        .map(|r| r.id.name())
        .collect();
    s.delete(&rids(&ids)).unwrap();
    let opts = ultrafine_vec::SearchOptions::default();
    let res = s.search(&[1.0; DIM], &opts).unwrap();
    assert!(res.hits.is_empty());
    s.close().unwrap();
}

/// An index row beyond the unit-vector bound (a vector no ingest path writes), in Main or in a
/// chunk, is refused at open: the integer map sizes its shift from that bound.
#[test]
fn rows_past_the_unit_bound_are_refused() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    let huge = |n: usize| {
        let mut codes = vec![0i16; n * DIM];
        codes[..DIM].fill(i16::MAX);
        VerifiedIndex::from_i16_in_memory(DIM, codes).unwrap()
    };
    let m = read_manifest(tmp.path()).unwrap();
    let main = tmp.path().join(format!("gen_{:06}", m.main_gen));
    let chunk = chunk_dirs(tmp.path())[0].clone();
    let rows = segment::read(&chunk).unwrap().ids.len();
    for (dir, n) in [(main, BASE), (chunk, rows)] {
        let case = TempDir::new().unwrap();
        copy_dir(tmp.path(), case.path());
        let at = case.path().join(dir.file_name().unwrap());
        for f in ["index.ufv", "exact_i16.bin"] {
            fs::remove_file(at.join(f)).unwrap();
        }
        huge(n).save(&at).unwrap();
        write_checksums(&at).unwrap();
        assert_refused(case.path(), &format!("{at:?}"));
    }
}

/// Directories left at the next chunk or fold name (a crash between creating and naming them)
/// are replaced, not trusted.
#[test]
fn leftover_work_directories_are_replaced() {
    let tmp = TempDir::new().unwrap();
    let s = open(tmp.path(), false);
    s.upsert(
        (0..1100)
            .map(|i| rec(&format!("k{i}"), i, payload!({ "i": i })))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    let mut model = 1100;
    for round in 0..3u64 {
        let next = read_manifest(tmp.path()).unwrap().gen_id + 1;
        for name in [format!("delta_{next:06}"), format!(".fold_gen_{next:06}")] {
            let junk = tmp.path().join(name);
            fs::create_dir_all(&junk).unwrap();
            fs::write(junk.join("segment.bin"), b"junk").unwrap();
        }
        s.upsert(
            (0..500)
                .map(|i| rec(&format!("r{round}x{i}"), i, payload!({ "r": round })))
                .collect(),
        )
        .unwrap();
        model += 500;
        s.checkpoint().unwrap();
        assert_eq!(s.info().count, model);
    }
    let hash = s.state_hash(Some(0)).unwrap();
    s.close().unwrap();
    drop(s);
    let re = open(tmp.path(), true);
    assert_eq!(re.state_hash(Some(0)).unwrap(), hash);
    re.close().unwrap();
    assert!(VerifiedStore::verify_dir(tmp.path()).unwrap().is_ok());
}

/// Without a WAL (`Durability::Manual`) there is no disk fold: once chunks pass the cap the
/// checkpoint itself writes a full generation.
#[test]
fn manual_persist_rewrites_main_past_the_cap() {
    let tmp = TempDir::new().unwrap();
    let s = VerifiedStore::options()
        .name("m")
        .dim(DIM)
        .metric(Metric::Cosine)
        .durability(Durability::Manual)
        .mmap(false)
        .open_or_create(tmp.path())
        .unwrap();
    s.upsert(
        (0..1100)
            .map(|i| rec(&format!("k{i}"), i, payload!({ "i": i })))
            .collect(),
    )
    .unwrap();
    s.checkpoint().unwrap();
    let first = read_manifest(tmp.path()).unwrap().gen_id;
    let mut saw_chunk = false;
    for round in 0..4u64 {
        s.upsert(
            (0..400)
                .map(|i| rec(&format!("r{round}x{i}"), i, payload!({ "r": round })))
                .collect(),
        )
        .unwrap();
        s.checkpoint().unwrap();
        saw_chunk |= !read_manifest(tmp.path()).unwrap().chunks.is_empty();
    }
    let m = read_manifest(tmp.path()).unwrap();
    assert!(saw_chunk && m.main_gen > first, "Main rewritten: {m:?}");
    let hash = s.state_hash(Some(0)).unwrap();
    drop(s);
    let re = open(tmp.path(), false);
    assert_eq!(re.state_hash(Some(0)).unwrap(), hash);
}

/// Main files that disagree with each other or with `checksums.bin` are refused at open.
#[test]
fn inconsistent_main_files_are_refused() {
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    let m = read_manifest(tmp.path()).unwrap();
    let main_name = format!("gen_{:06}", m.main_gen);
    type Damage = Box<dyn Fn(&Path)>;
    let cases: Vec<(&str, Damage)> = vec![
        (
            "index.ufv longer than its checksum entry",
            Box::new(|g| {
                let mut b = fs::read(g.join("index.ufv")).unwrap();
                b.push(0);
                fs::write(g.join("index.ufv"), b).unwrap();
            }),
        ),
        (
            "index of another dimension",
            Box::new(|g| {
                for f in ["index.ufv", "exact_i16.bin"] {
                    fs::remove_file(g.join(f)).unwrap();
                }
                let codes = vec![1i16; BASE * 2 * DIM];
                VerifiedIndex::from_i16_in_memory(2 * DIM, codes)
                    .unwrap()
                    .save(g)
                    .unwrap();
                write_checksums(g).unwrap();
            }),
        ),
        (
            "index.ufv without a checksum entry",
            Box::new(|g| {
                let (ufv, aside) = (g.join("index.ufv"), g.with_extension("aside"));
                fs::rename(&ufv, &aside).unwrap();
                write_checksums(g).unwrap();
                fs::rename(&aside, &ufv).unwrap();
            }),
        ),
        (
            "live slot marked deleted",
            Box::new(|g| {
                let mut s = segment::read(g).unwrap();
                assert!(!s.is_deleted(1));
                s.tombstone_words[0] |= 1 << 1;
                segment::write(g, &s).unwrap();
                write_checksums(g).unwrap();
            }),
        ),
    ];
    for (what, damage) in cases {
        let case = TempDir::new().unwrap();
        copy_dir(tmp.path(), case.path());
        damage(&case.path().join(&main_name));
        assert_refused(case.path(), what);
    }
}

/// A damaged `payloads.bin` or `index.ufv` inside a delta chunk (with block checksums
/// rewritten to match) is reported by `verify_dir` against that file.
#[test]
fn damaged_chunk_payloads_and_index_are_reported() {
    use ultrafine_vec::CheckStatus;
    let tmp = TempDir::new().unwrap();
    fixture(tmp.path());
    type Case = (&'static str, &'static str, Box<dyn Fn(&Path)>);
    let rewrite = |d: &Path, file: &str, f: &dyn Fn(&mut Vec<u8>)| {
        let c = &chunk_dirs(d)[0];
        let mut b = fs::read(c.join(file)).unwrap();
        f(&mut b);
        fs::write(c.join(file), &b).unwrap();
        write_checksums(c).unwrap();
    };
    let cases: Vec<Case> = vec![
        (
            "payload frame",
            "payloads.bin",
            Box::new(move |d| rewrite(d, "payloads.bin", &|b| *b.last_mut().unwrap() ^= 0x5a)),
        ),
        (
            "payloads truncated",
            "payloads.bin",
            Box::new(move |d| rewrite(d, "payloads.bin", &|b| b.truncate(3))),
        ),
        (
            "index truncated",
            "index.ufv",
            Box::new(move |d| rewrite(d, "index.ufv", &|b| b.truncate(b.len() / 2))),
        ),
    ];
    for (what, file, damage) in cases {
        let case = TempDir::new().unwrap();
        copy_dir(tmp.path(), case.path());
        damage(case.path());
        let rep = VerifiedStore::verify_dir(case.path()).unwrap();
        let bad: Vec<_> = rep
            .checks
            .iter()
            .filter(|c| c.status != CheckStatus::Ok)
            .collect();
        assert!(
            !bad.is_empty()
                && bad
                    .iter()
                    .all(|c| c.file.ends_with(file) && c.file.contains("delta_")),
            "{what}: {bad:#?}"
        );
    }
}
