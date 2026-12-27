//! Tests for sparse vectors, rows, search, top-k ties and layers.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::fs;

use proptest::prelude::*;
use roaring::RoaringBitmap;

use crate::types::TiePolicy;

use super::SPARSE_FILE;
use super::index::{Postings, SlotScores, SparseIndex};
use super::layers::{SparseLayers, TAIL_CHUNK};
use super::topk::top_k_with_ties;
use super::vector::SparseVector;

fn sv(t: &[(u32, u16)]) -> SparseVector {
    SparseVector::new(
        t.iter().map(|x| x.0).collect(),
        t.iter().map(|x| x.1).collect(),
    )
    .unwrap()
}

/// One row per `(weight, id)` in slot (scan) order, all on dim 0; the query `(0, 1)` scores
/// each row its weight. Returns `(ids, ties_beyond_k)` under `policy`.
fn tie_case(rows: &[(u16, &str)], k: usize, policy: TiePolicy) -> (Vec<String>, usize) {
    let mut ix = SparseIndex::with_empty_rows(0);
    for &(w, _) in rows {
        ix.push_row(Some(&sv(&[(0, w)])));
    }
    let (got, st) = ix.search_by(
        &sv(&[(0, 1)]),
        k,
        None,
        |_| true,
        |slot| rows[slot].1,
        policy,
    );
    (
        got.iter()
            .map(|&(slot, _)| rows[slot].1.to_string())
            .collect(),
        st.ties_beyond_k,
    )
}

/// The `k`-th score's tie class under each policy, whatever the scan order.
#[test]
fn tie_class_policies() {
    let all = TiePolicy::IncludeAll;
    // Three equal scores: "d" is the tie beyond k.
    let rows = [(10, "c"), (10, "d"), (10, "a")];
    assert_eq!(
        tie_case(&rows, 2, TiePolicy::Cut),
        (vec!["a".into(), "c".into()], 1)
    );
    assert_eq!(tie_case(&rows, 2, all).0, ["a", "c", "d"]);
    // "c" ties the k-th score of "a".
    let rows = [(10, "a"), (10, "c"), (20, "x")];
    assert_eq!(
        tie_case(&rows, 2, TiePolicy::Cut),
        (vec!["x".into(), "a".into()], 1)
    );
    assert_eq!(tie_case(&rows, 2, all).0, ["x", "a", "c"]);
    assert_eq!(
        tie_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
        (vec!["x".into(), "a".into(), "c".into()], 0)
    );
    // k-th score 20: the 10s are not tied.
    let rows = [(10, "a"), (10, "b"), (20, "x")];
    assert_eq!(tie_case(&rows, 1, all), (vec!["x".into()], 0));
    // Two ties beyond k, ranked by key.
    let rows = [(20, "x"), (10, "a"), (10, "z"), (10, "m")];
    assert_eq!(
        tie_case(&rows, 2, TiePolicy::Cut),
        (vec!["x".into(), "a".into()], 2)
    );
    assert_eq!(
        tie_case(&rows, 2, TiePolicy::IncludeUpTo(3)),
        (vec!["x".into(), "a".into(), "m".into()], 1)
    );
    assert_eq!(tie_case(&rows, 2, all).0, ["x", "a", "m", "z"]);
    // Fewer than k candidates: no k-th score, no ties.
    assert_eq!(tie_case(&rows, 9, TiePolicy::Cut).1, 0);
}

#[test]
fn canonicalizes_and_rejects() {
    let v = sv(&[(9, 2), (3, 0), (1, 5)]);
    assert_eq!((v.indices(), v.weights()), (&[1u32, 9][..], &[5u16, 2][..]));
    assert_eq!(v.nnz(), 2);
    assert!(SparseVector::new(vec![1, 1], vec![1, 2]).is_err());
    assert!(SparseVector::new(vec![1], vec![]).is_err());
    assert_eq!(v.dot(&sv(&[(1, 3), (4, 7), (9, 10)])), 35);
    assert_eq!(v.dot(&sv(&[(0, 3), (2, 7)])), 0);
}

/// Rows of slot `s` for the layer tests: every third slot empty, small weights so ties
/// are common.
fn layer_row(s: usize) -> Option<SparseVector> {
    (s % 3 != 2).then(|| {
        sv(&[
            ((s % 5) as u32, 1 + (s % 4) as u16),
            (7, 1 + (s % 2) as u16),
        ])
    })
}

/// Layered search, scores and rows equal those of one index over the same rows.
fn same_as_flat(l: &SparseLayers, n: usize) {
    let mut flat = SparseIndex::with_empty_rows(0);
    for s in 0..n {
        flat.push_row(layer_row(s).as_ref());
    }
    assert_eq!(l.nnz(), flat.nnz());
    for s in 0..n + 3 {
        assert_eq!(l.row(s), flat.row(s));
        assert_eq!(l.row_nnz(s), flat.row_nnz(s));
    }
    let cands: Vec<usize> = (0..n).filter(|s| s % 4 != 1).collect();
    for q in [sv(&[(0, 2), (7, 1)]), sv(&[(3, 1)]), sv(&[(9, 1)])] {
        let (sc, max, _) = l.scores_all(&q);
        let (fsc, fmax, _) = flat.scores_all(&q);
        assert_eq!(
            (0..n).map(|s| sc.get(s)).collect::<Vec<_>>(),
            (0..n).map(|s| fsc.get(s)).collect::<Vec<_>>()
        );
        assert_eq!(max, fmax);
        for k in [1, 3, 50] {
            for policy in [
                TiePolicy::Cut,
                TiePolicy::IncludeAll,
                TiePolicy::IncludeUpTo(k + 2),
            ] {
                for c in [None, Some(cands.as_slice())] {
                    let ok = |s: usize| s % 7 != 3;
                    let key = |s: usize| Reverse(s);
                    let (a, sa) = l.search_by(&q, k, c, ok, key, policy);
                    let (b, sb) = flat.search_by(&q, k, c, ok, key, policy);
                    assert_eq!((a, sa.ties_beyond_k), (b, sb.ties_beyond_k));
                }
            }
        }
        assert!(
            l.search_by(&q, 0, None, |_| true, |s| s, TiePolicy::Cut)
                .0
                .is_empty()
        );
    }
}

/// Appends to a shared Main land in tail chunks, a fold seals and installs them while
/// appends continue, and a reset makes it give up.
#[test]
fn layers_append_fold_and_give_up() {
    fn push(l: &mut SparseLayers, n: &mut usize, upto: usize) {
        while *n < upto {
            l.push_row(layer_row(*n).as_ref());
            *n += 1;
        }
    }
    let mut l = SparseLayers::default();
    let mut n = 0;
    push(&mut l, &mut n, 40);
    assert_eq!(l.delta_len(), 0);
    let reader = l.clone();
    push(&mut l, &mut n, 40 + TAIL_CHUNK + 300);
    assert!(l.tail.len() >= 2);
    same_as_flat(&l, n);
    same_as_flat(&reader, 40);
    assert!(l.freeze());
    let fold = l.build_next_main();
    // A second freeze keeps the sealed chunks of the fold in progress.
    let sealed = l.sealed;
    assert!(l.freeze() && l.sealed == sealed);
    let upto = n + 10;
    push(&mut l, &mut n, upto);
    let sealed_end = l.tail[l.sealed - 1].0 + l.tail[l.sealed - 1].1.n_slots;
    assert!(l.tail.last().unwrap().0 >= sealed_end);
    same_as_flat(&l, n);
    assert!(l.install_main(fold));
    assert_eq!(l.sealed, 0);
    same_as_flat(&l, n);
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("sparse.bin");
    l.write(&path).unwrap();
    let back =
        SparseLayers::from_main(SparseIndex::decode(&std::fs::read(&path).unwrap(), n).unwrap());
    same_as_flat(&back, n);
    // Trailing empty rows past every layer still count as slots.
    let _shared = l.clone();
    let upto = n + (2 + 3 - n % 3) % 3;
    push(&mut l, &mut n, upto);
    assert!(layer_row(n).is_none());
    l.push_row(None);
    n += 1;
    same_as_flat(&l, n);
    l.write(&path).unwrap();
    assert_eq!(
        SparseIndex::decode(&std::fs::read(&path).unwrap(), n)
            .unwrap()
            .n_slots(),
        n
    );
    assert!(l.freeze());
    let fold = l.build_next_main();
    l = l.compacted(&(0..n).collect::<Vec<_>>());
    assert!(!l.install_main(fold));
    same_as_flat(&l, n);
    l.clear();
    assert!(!l.freeze());
}

/// Scores past `u32` in one layer widen every layer's scores to `u64`.
#[test]
fn layers_widen_scores_to_u64() {
    let mut l = SparseLayers::default();
    l.push_row(Some(&sv(&[(0, 3), (1, 2)])));
    let _reader = l.clone();
    l.push_row(Some(&sv(&[(0, u16::MAX), (1, u16::MAX)])));
    l.push_row(None);
    let q = sv(&[(0, u16::MAX), (1, u16::MAX)]);
    let (sc, max, _) = l.scores_all(&q);
    let big = 2 * u64::from(u16::MAX) * u64::from(u16::MAX);
    assert!(matches!(sc, SlotScores::U64(_)));
    assert_eq!(
        (sc.get(0), sc.get(1), sc.get(2), max),
        (5 * u64::from(u16::MAX), big, 0, big)
    );
}

fn brute(
    ix: &SparseIndex,
    q: &SparseVector,
    k: usize,
    ok: &dyn Fn(usize) -> bool,
) -> Vec<(usize, u64)> {
    let mut all: Vec<(usize, u64)> = (0..ix.n_slots())
        .filter(|&s| ok(s))
        .filter_map(|s| ix.row(s).map(|r| (s, r.dot(q))))
        .filter(|&(_, x)| x > 0)
        .collect();
    all.sort_unstable_by_key(|&(s, x)| (Reverse(x), s));
    all.truncate(k);
    all
}

#[test]
fn search_equals_brute_force() {
    let mut s = 99u64;
    let mut next = |m: u64| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) % m
    };
    let mut ix = SparseIndex::with_empty_rows(0);
    for slot in 0..3000usize {
        if slot % 17 == 0 {
            ix.push_row(None);
            continue;
        }
        let nnz = 1 + next(12) as usize;
        let t: Vec<(u32, u16)> = (0..nnz)
            .map(|_| {
                (
                    next(400) as u32,
                    1 + next(if slot % 5 == 0 { 60000 } else { 30 }) as u16,
                )
            })
            .collect::<HashMap<_, _>>()
            .into_iter()
            .collect();
        ix.push_row(Some(&sv(&t)));
    }
    for qi in 0..60 {
        let t: Vec<(u32, u16)> = (0..1 + qi % 6)
            .map(|_| (next(400) as u32, 1 + next(500) as u16))
            .collect::<HashMap<_, _>>()
            .into_iter()
            .collect();
        let q = sv(&t);
        for k in [1usize, 3, 10, 100] {
            let ok = |s: usize| s % 3 != 1 || qi % 2 == 0;
            let (got, _) = ix.search(&q, k, ok);
            assert_eq!(got, brute(&ix, &q, k, &ok), "q={qi} k={k}");
        }
    }
    // Ties: identical rows, the smaller slot wins.
    let mut tie = SparseIndex::with_empty_rows(0);
    for _ in 0..300 {
        tie.push_row(Some(&sv(&[(5, 2)])));
    }
    let (got, _) = tie.search(&sv(&[(5, 1)]), 2, |_| true);
    assert_eq!(got, vec![(0, 2), (1, 2)]);
    assert!(tie.search(&sv(&[(5, 1)]), 0, |_| true).0.is_empty());
}

/// The forward (row) and term-at-a-time paths score the same slots identically, so every
/// tie policy cuts them the same way.
#[test]
fn forward_and_taat_agree() {
    let mut s = 7u64;
    let mut next = |m: u64| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) % m
    };
    let mut ix = SparseIndex::with_empty_rows(0);
    for slot in 0..2000usize {
        if slot % 13 == 0 {
            ix.push_row(None);
            continue;
        }
        let t: Vec<(u32, u16)> = (0..1 + next(20))
            .map(|_| {
                (
                    next(300) as u32,
                    1 + next(if slot % 7 == 0 { 65535 } else { 4 }) as u16,
                )
            })
            .collect::<HashMap<_, _>>()
            .into_iter()
            .collect();
        ix.push_row(Some(&sv(&t)));
    }
    let policies = [
        TiePolicy::Cut,
        TiePolicy::IncludeAll,
        TiePolicy::IncludeUpTo(12),
    ];
    for qi in 0..80 {
        let t: Vec<(u32, u16)> = (0..1 + qi % 9)
            .map(|_| {
                (
                    next(300) as u32,
                    1 + next(if qi % 4 == 0 { 65535 } else { 3 }) as u16,
                )
            })
            .collect::<HashMap<_, _>>()
            .into_iter()
            .collect();
        let q = sv(&t);
        let stride = 1 + next(40) as usize;
        let cands: Vec<usize> = (0..ix.n_slots())
            .filter(|s| s % stride == qi % stride)
            .collect();
        let dead = |s: usize| s % 11 == 3;
        let allowed = |s: usize| !dead(s) && cands.binary_search(&s).is_ok();
        let terms: Vec<(u16, &Postings)> = q
            .indices()
            .iter()
            .zip(q.weights())
            .filter_map(|(d, &w)| ix.postings.get(d).map(|p| (w, p)))
            .collect();
        let mut fwd = ix.score_forward(&q, &cands, &allowed);
        let mut taat = ix.score_taat(&terms, Some(&cands), ix.n_slots(), &allowed);
        // `allowed` admits no slot outside `cands`, so scoring every slot finds the same ones.
        let mut every = ix.score_taat(&terms, None, ix.n_slots(), &allowed);
        every.sort_unstable();
        assert!(ix.score_taat(&terms, Some(&[]), 5, &allowed).is_empty());
        fwd.sort_unstable();
        taat.sort_unstable();
        assert_eq!(fwd, taat, "q={qi}");
        assert_eq!(fwd, every, "q={qi}");
        for k in [1usize, 5, 10] {
            let taat_k = ix.score_taat(&terms, Some(&cands), k, &allowed);
            for &p in &policies {
                let key = |slot: usize| (slot * 31) % 97;
                assert_eq!(
                    top_k_with_ties(fwd.clone(), k, key, p),
                    top_k_with_ties(taat_k.clone(), k, key, p),
                    "q={qi} k={k}"
                );
                assert_eq!(
                    ix.search_by(&q, k, Some(&cands), allowed, key, p).0,
                    top_k_with_ties(fwd.clone(), k, key, p).0,
                    "q={qi} k={k}"
                );
            }
        }
    }
    // `search_by` takes the forward path for a few candidates of a common term, scores a
    // candidate sharing no term as absent, and returns nothing for an empty candidate set.
    let mut tied = SparseIndex::with_empty_rows(0);
    for slot in 0..3000usize {
        tied.push_row(Some(&sv(&[(1, 2), (2 + (slot % 5) as u32, 1)])));
    }
    let q = sv(&[(1, 3), (9, 1)]);
    let cands = [4usize, 10, 11, 2999];
    assert!(tied.forward_is_cheaper(&q, &cands, 3000));
    let all = |_: usize| true;
    let (got, st) = tied.search_by(&q, 2, Some(&cands), all, Reverse, TiePolicy::Cut);
    assert_eq!((got, st.ties_beyond_k), (vec![(2999, 6), (11, 6)], 2));
    let (got, _) = tied.search_by(&sv(&[(9, 1)]), 2, Some(&cands), all, |s| s, TiePolicy::Cut);
    assert!(got.is_empty());
    let (got, st) = tied.search_by(&q, 2, Some(&[]), |_| false, |s| s, TiePolicy::IncludeAll);
    assert!(got.is_empty() && st.ties_beyond_k == 0);

    // Filtered TAAT (!forward_is_cheaper) with > 64 ascending scores and ties at kth threshold,
    // plus k=0 fast return on collect_top_k.
    let mut asc = SparseIndex::with_empty_rows(0);
    for slot in 0..160usize {
        let w = if slot >= 150 { 200 } else { (slot + 1) as u16 };
        asc.push_row(Some(&sv(&[(1, w)])));
    }
    let q_taat = sv(&[(1, 1)]);
    let cands_taat: Vec<usize> = (0..160usize).filter(|s| s % 2 == 0).collect();
    assert!(!asc.forward_is_cheaper(&q_taat, &cands_taat, asc.postings[&1].slots.len()));
    assert!(
        asc.score_taat(&[(1, &asc.postings[&1])], Some(&cands_taat), 0, &|_| true)
            .is_empty()
    );
    for p in policies {
        let taat_res = asc.search_by(&q_taat, 3, Some(&cands_taat), |s| s < 158, |s| s, p);
        let fwd_res = top_k_with_ties(
            asc.score_forward(&q_taat, &cands_taat, &|s| s < 158),
            3,
            |s| s,
            p,
        );
        assert_eq!(taat_res.0, fwd_res.0);
        assert_eq!(taat_res.1.ties_beyond_k, fwd_res.1);
    }
}

/// Large tie classes with higher scores arriving late, over every policy: the collector's hits and
/// tie counts equal ranking every score.
#[test]
fn late_higher_scores_over_large_ties_match_full_ranking() {
    let n = 6000usize;
    for (k, late) in [(1usize, 1usize), (10, 9), (10, 10), (100, 99), (100, 250)] {
        let mut ix = SparseIndex::with_empty_rows(0);
        for slot in 0..n {
            let w = if slot >= n - late {
                2 + (slot % 3) as u16
            } else {
                1
            };
            ix.push_row(Some(&sv(&[(3, w)])));
        }
        let every: Vec<(u64, usize)> = (0..n)
            .map(|s| (u64::from(ix.row_parts(s).1[0]), s))
            .collect();
        for p in [
            TiePolicy::Cut,
            TiePolicy::IncludeAll,
            TiePolicy::IncludeUpTo(k + 7),
        ] {
            let (got, st) = ix.search_by(&sv(&[(3, 1)]), k, None, |_| true, Reverse, p);
            let (want, beyond) = top_k_with_ties(every.clone(), k, Reverse, p);
            assert_eq!((got, st.ties_beyond_k), (want, beyond), "k={k} late={late}");
        }
    }
}

#[test]
fn default_index_grows_from_no_rows() {
    let mut idx = SparseIndex::default();
    idx.push_row(None);
    idx.push_row(Some(&sv(&[(4, 2)])));
    assert_eq!(idx.n_slots(), 2);
    assert_eq!(
        idx.scores_all(&sv(&[(4, 3), (9, 1)])),
        (SlotScores::U32(vec![0, 6]), 6, 1)
    );
}

#[test]
fn persist_compact_clear() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join(SPARSE_FILE);
    let mut ix = SparseIndex::with_empty_rows(0);
    ix.push_row(Some(&sv(&[(1, 2), (7, 3)])));
    ix.push_row(None);
    ix.push_row(Some(&sv(&[(7, 9)])));
    ix.write(&p).unwrap();
    let back = SparseIndex::decode(&std::fs::read(&p).unwrap(), 3).unwrap();
    assert_eq!(back.row(0), ix.row(0));
    assert_eq!(back.row(1), None);
    assert_eq!(back.row(2), ix.row(2));
    assert!(SparseIndex::decode(&std::fs::read(&p).unwrap(), 4).is_err());
    let c = back.compacted(&[0, 2]);
    assert_eq!((c.n_slots(), c.nnz()), (2, 3));
    assert_eq!(
        c.search(&sv(&[(7, 1)]), 5, |_| true).0,
        vec![(1, 9), (0, 3)]
    );
    let mut e = c.clone();
    e.clear();
    assert_eq!((e.n_slots(), e.nnz()), (0, 0));
    SparseIndex::default().write(&p).unwrap();
    assert_eq!(
        SparseIndex::decode(&std::fs::read(&p).unwrap(), 0)
            .unwrap()
            .n_slots(),
        0
    );
    let good = fs::read(&p).unwrap();
    for (i, bad) in [
        b"XXXX".to_vec(),
        [&good[..4], &2u32.to_le_bytes()[..], &good[8..]].concat(),
        good[..good.len() - 1].to_vec(),
    ]
    .into_iter()
    .enumerate()
    {
        let q = dir.path().join(format!("bad{i}.bin"));
        fs::write(&q, bad).unwrap();
        assert!(SparseIndex::decode(&std::fs::read(&q).unwrap(), 0).is_err());
    }
    // Non-canonical row and non-monotone offsets.
    let mut ix2 = SparseIndex::with_empty_rows(0);
    ix2.push_row(Some(&sv(&[(1, 2), (7, 3)])));
    ix2.write(&p).unwrap();
    let mut raw = fs::read(&p).unwrap();
    let dims0 = 24 + 2 * 8;
    raw[dims0..dims0 + 4].copy_from_slice(&9u32.to_le_bytes());
    fs::write(&p, &raw).unwrap();
    assert!(SparseIndex::decode(&std::fs::read(&p).unwrap(), 1).is_err());
    raw[24 + 8..24 + 16].copy_from_slice(&1u64.to_le_bytes());
    fs::write(&p, &raw).unwrap();
    assert!(SparseIndex::decode(&std::fs::read(&p).unwrap(), 1).is_err());
}

#[test]
fn filtered_forward_query_table_and_taat_range_clipping() {
    let mut ix = SparseIndex::with_empty_rows(0);
    // Long rows (40 terms) + empty rows + disjoint high-dim rows to exercise O(1) range reject,
    // short-query binary search (`q_nnz * 4 < row_nnz`), and hash-table probe with collisions.
    for slot in 0..200usize {
        if slot % 17 == 0 {
            ix.push_row(None);
        } else if slot % 19 == 0 {
            ix.push_row(Some(&sv(&[(10_000, 5), (20_000, 7)])));
        } else {
            let terms: Vec<(u32, u16)> = (0..40u32)
                .map(|j| {
                    (
                        j * 3 + (slot % 3) as u32,
                        1 + ((slot + j as usize) % 7) as u16,
                    )
                })
                .collect();
            ix.push_row(Some(&sv(&terms)));
        }
    }
    let empty_q = SparseVector::default();
    assert!(ix.score_forward(&empty_q, &[1, 2, 3], &|_| true).is_empty());

    // Short query (2 terms) against 40-term rows hits the binary-search branch (including
    // miss past row end: dim 500 > max row dim).
    let q_short = sv(&[(6, 3), (500, 2)]);
    // Large query (24 terms) hits QueryTable hash probes and collisions, while staying forward.
    let q_wide = sv(&(0..24u32)
        .map(|j| (j * 5 + 1, (j + 1) as u16))
        .collect::<Vec<_>>());
    // High-weight query forcing u64 TAAT accumulator over a narrow clustered candidate slice.
    let mut wide_ix = SparseIndex::with_empty_rows(0);
    for slot in 0..160usize {
        wide_ix.push_row(Some(&sv(&[
            (0, 65_535),
            (1, 65_535),
            (2, 1 + (slot % 5) as u16),
        ])));
    }
    let q_u64 = sv(&[(0, 65_535), (1, 65_535), (2, 1)]);
    let clustered: Vec<usize> = (80..120).collect();
    let terms_u64: Vec<(u16, &Postings)> = q_u64
        .indices()
        .iter()
        .zip(q_u64.weights())
        .map(|(d, &w)| (w, &wide_ix.postings[d]))
        .collect();
    let mut taat_u64 = wide_ix.score_taat(&terms_u64, Some(&clustered), 160, &|_| true);
    let mut fwd_u64 = wide_ix.score_forward(&q_u64, &clustered, &|_| true);
    taat_u64.sort_unstable();
    fwd_u64.sort_unstable();
    assert_eq!(taat_u64, fwd_u64);
    assert!(
        wide_ix
            .score_taat(&terms_u64, Some(&[]), 5, &|_| true)
            .is_empty()
    );
    assert_eq!(
        wide_ix.score_taat(&terms_u64, None, 160, &|_| true).len(),
        160
    );

    for q in [&q_short, &q_wide] {
        let terms: Vec<(u16, &Postings)> = q
            .indices()
            .iter()
            .zip(q.weights())
            .filter_map(|(d, &w)| ix.postings.get(d).map(|p| (w, p)))
            .collect();
        for cands in [vec![1, 17, 19, 80, 95, 110], (70..130).collect::<Vec<_>>()] {
            let mut fwd = ix.score_forward(q, &cands, &|_| true);
            let mut taat = ix.score_taat(&terms, Some(&cands), 200, &|_| true);
            fwd.sort_unstable();
            taat.sort_unstable();
            assert_eq!(fwd, taat);
        }
    }

    // `SparseLayers::search_by_bitmap` matches `search_by` across Main + Tail, including
    // empty, single-slot, and multi-slot bitmaps, and k == 0.
    let mut layers = SparseLayers::default();
    for s in 0..TAIL_CHUNK + 40 {
        layers.push_row(layer_row(s).as_ref());
    }
    let q_layer = sv(&[(0, 2), (7, 1)]);
    for slots in [
        vec![],
        vec![5],
        vec![TAIL_CHUNK + 10],
        (0..TAIL_CHUNK + 40).filter(|s| s % 5 == 0).collect(),
    ] {
        let bm: roaring::RoaringBitmap = slots.iter().map(|&s| s as u32).collect();
        let (a, sa) = layers.search_by(&q_layer, 5, Some(&slots), |_| true, |s| s, TiePolicy::Cut);
        let (b, sb) =
            layers.search_by_bitmap(&q_layer, 5, Some(&bm), |_| true, |s| s, TiePolicy::Cut);
        assert_eq!((a, sa.ties_beyond_k), (b, sb.ties_beyond_k));
    }
    assert!(
        layers
            .search_by_bitmap(&q_layer, 0, None, |_| true, |s| s, TiePolicy::Cut)
            .0
            .is_empty()
    );
}

/// Terms over few dims, over dims that agree in their low or high bits, and at both ends of the
/// range; weights small (ties) or at the maximum (scores past `u32`).
fn terms(len: std::ops::Range<usize>) -> impl Strategy<Value = Vec<(u32, u16)>> {
    let dim = prop_oneof![
        6 => 0u32..40,
        2 => (0u32..40).prop_map(|d| d << 26),
        1 => (0u32..40).prop_map(|d| u32::MAX - d),
        1 => any::<u32>(),
    ];
    let weight = prop_oneof![6 => 0u16..4, 1 => Just(u16::MAX), 1 => any::<u16>()];
    prop::collection::btree_map(dim, weight, len).prop_map(|m| m.into_iter().collect())
}

proptest! {
    #![proptest_config(crate::util::proptest_cases(256))]

    /// Forward and term-at-a-time scoring, the slice and the bitmap path, and all-slot scoring
    /// give the dot product of the stored row, whatever the layers; and so does the top-k.
    #[test]
    fn every_scoring_path_is_the_dot_product(
        rows in prop::collection::vec(prop::option::weighted(0.8, terms(0..60)), 1..60),
        query in prop_oneof![terms(0..4), terms(1..80)],
        shared in prop::collection::vec(any::<bool>(), 60),
        gaps in prop::collection::vec(prop_oneof![5 => Just(0usize), 1 => 1000usize..1100], 60),
        pick in prop::collection::vec(any::<bool>(), 60),
        allow in prop::collection::vec(prop::bool::weighted(0.8), 60),
        k in 1usize..20,
        up_to in 0usize..10,
    ) {
        let q = sv(&query);
        let mut l = SparseLayers::default();
        let mut flat = SparseIndex::with_empty_rows(0);
        let mut readers = Vec::new();
        // `(slot, row)` of the rows given; the slots between are empty.
        let mut stored = Vec::new();
        let mut n = 0;
        for (i, r) in rows.iter().enumerate() {
            if shared[i] {
                readers.push(l.clone());
            }
            for _ in 0..gaps[i] {
                l.push_row(None);
                flat.push_row(None);
            }
            n += gaps[i];
            let r = r.as_ref().map(|t| sv(t));
            l.push_row(r.as_ref());
            flat.push_row(r.as_ref());
            stored.push((n, r.unwrap_or_default()));
            n += 1;
        }
        let score: HashMap<usize, u64> = stored.iter().map(|(s, r)| (*s, q.dot(r))).collect();
        let of = |s: usize| score.get(&s).copied().unwrap_or(0);
        for (s, r) in &stored {
            prop_assert_eq!(l.row(*s).unwrap_or_default(), r.clone());
        }
        for (sc, max, _) in [l.scores_all(&q), flat.scores_all(&q)] {
            prop_assert_eq!(max, score.values().copied().max().unwrap_or(0));
            for s in 0..n {
                prop_assert_eq!(sc.get(s), of(s));
            }
        }
        let some: Vec<usize> =
            stored.iter().zip(&pick).filter(|(_, p)| **p).map(|((s, _), _)| *s).collect();
        let ok = |s: usize| allow[s % 60];
        let tie = |s: usize| Reverse(s);
        prop_assert!(flat.search_by(&q, 0, None, ok, tie, TiePolicy::Cut).0.is_empty());
        prop_assert!(l.search_by(&q, 0, None, ok, tie, TiePolicy::Cut).0.is_empty());
        for cands in [None, Some(&some), Some(&Vec::new())] {
            let mut among: Vec<(u64, usize)> = (0..n)
                .filter(|&s| ok(s) && of(s) > 0 && cands.is_none_or(|c| c.contains(&s)))
                .map(|s| (of(s), s))
                .collect();
            if let Some(c) = cands {
                let mut fwd = flat.score_forward(&q, c, &ok);
                fwd.sort_unstable_by_key(|x| x.1);
                prop_assert_eq!(&fwd, &among, "forward");
            }
            among.sort_unstable_by_key(|&(sc, s)| (Reverse(sc), tie(s)));
            let class = among
                .get(k - 1)
                .map_or(among.len(), |kth| among.iter().filter(|x| x.0 >= kth.0).count());
            let bm: Option<RoaringBitmap> = cands.map(|c| c.iter().map(|&s| s as u32).collect());
            for (policy, take) in [
                (TiePolicy::Cut, k),
                (TiePolicy::IncludeAll, class),
                (TiePolicy::IncludeUpTo(k + up_to), class.min(k + up_to)),
            ] {
                let take = take.min(among.len());
                let want: Vec<(usize, u64)> = among[..take].iter().map(|x| (x.1, x.0)).collect();
                let slice = cands.map(Vec::as_slice);
                for (what, (got, st)) in [
                    ("flat", flat.search_by(&q, k, slice, ok, tie, policy)),
                    ("layers", l.search_by(&q, k, slice, ok, tie, policy)),
                    ("bitmap", l.search_by_bitmap(&q, k, bm.as_ref(), ok, tie, policy)),
                ] {
                    prop_assert_eq!(&got, &want, "{} {:?}", what, policy);
                    prop_assert_eq!(st.ties_beyond_k, class - take, "{} {:?}", what, policy);
                }
            }
        }
    }
}

#[test]
fn scores_for_bitmap_and_filtered_hybrid_cover_all_paths() {
    use super::layers::HybridScores;
    use crate::{
        FieldIndexType, FilterExpr, HybridSearchOptions, Metric, UpsertRecord, VerifiedStore,
        payload,
    };

    // Build Main + tail layers: 120 slots in Main, then a shared reader forces a tail chunk.
    let mut layers = SparseLayers::default();
    for s in 0..120u32 {
        let mut terms = vec![(1, ((s % 7) + 1) as u16)];
        if s % 3 == 0 {
            terms.push((2, 5));
        }
        layers.push_row(Some(&sv(&terms)));
    }
    let _shared = layers.clone();
    for s in 120..180u32 {
        layers.push_row(Some(&sv(&[(1, 3), (3, (s % 5 + 1) as u16)])));
    }
    let q = sv(&[(1, 4), (2, 2), (3, 1)]);
    let (all, all_max, all_postings) = layers.scores_all(&q);

    // `scores_all_hybrid` matches `scores_all` across Main + tail and populates per-tile maxima.
    let (empty_h, empty_max, empty_p) = layers.scores_all_hybrid(&sv(&[(999, 1)]));
    assert!(
        matches!(empty_h, HybridScores::Sparse(ref v) if v.is_empty())
            && empty_max == 0
            && empty_p == 0
    );
    let (all_h, all_h_max, all_h_postings) = layers.scores_all_hybrid(&q);
    assert_eq!((all_h_max, all_h_postings), (all_max, all_postings));
    if let HybridScores::DenseU32 {
        base: 0,
        ref scores,
        ref tile_max,
    } = all_h
    {
        for (s, &sc) in scores.iter().enumerate() {
            assert_eq!(u64::from(sc), all.get(s));
        }
        for (t, &tm) in tile_max.iter().enumerate() {
            let want = scores[t * 16..(t * 16 + 16).min(scores.len())]
                .iter()
                .copied()
                .max()
                .unwrap();
            assert_eq!(tm, want, "tile {t}");
        }
    } else {
        panic!("expected DenseU32");
    }

    // Empty query, empty bitmap, and disjoint query term all return empty Sparse with 0 work.
    let bm_small: RoaringBitmap = [10u32, 110].into_iter().collect();
    let (sc, max, work) = layers.scores_for_bitmap(&SparseVector::default(), &bm_small);
    assert!(matches!(sc, HybridScores::Sparse(ref v) if v.is_empty()) && max == 0 && work == 0);
    let (sc, max, work) = layers.scores_for_bitmap(&q, &RoaringBitmap::new());
    assert!(matches!(sc, HybridScores::Sparse(ref v) if v.is_empty()) && max == 0 && work == 0);
    let (sc, max, work) = layers.scores_for_bitmap(&sv(&[(999, 1)]), &bm_small);
    assert!(matches!(sc, HybridScores::Sparse(ref v) if v.is_empty()) && max == 0 && work == 0);

    // Sparse forward path: 2 candidates across 101-slot span with ~100 postings => 8*work < postings.
    let (sc, max, work) = layers.scores_for_bitmap(&q, &bm_small);
    assert!(matches!(sc, HybridScores::Sparse(_)));
    assert!(work <= 4);
    assert_eq!(
        max,
        bm_small.iter().map(|s| all.get(s as usize)).max().unwrap()
    );
    for s in &bm_small {
        assert_eq!(sc.get(s as usize), all.get(s as usize));
    }
    assert_eq!(sc.get(0), 0);

    // Bounded TAAT DenseU32 path: dense candidate slice spanning Main + tail (with base > 0).
    let bm_dense: RoaringBitmap = (80u32..160).collect();
    let (sc, max, work) = layers.scores_for_bitmap(&q, &bm_dense);
    assert!(matches!(sc, HybridScores::DenseU32 { base: 80, .. }));
    assert!(work > 0);
    assert_eq!(
        max,
        bm_dense.iter().map(|s| all.get(s as usize)).max().unwrap()
    );
    for s in &bm_dense {
        assert_eq!(sc.get(s as usize), all.get(s as usize));
    }
    assert_eq!(sc.get(10), 0);

    // Bounded TAAT DenseU64 path: weights large enough that sum(q * max_w) overflows u32.
    let mut wide = SparseLayers::default();
    for i in 0..80u32 {
        wide.push_row(Some(&sv(&[(1, 60_000), (2, 60_000 + (i % 5) as u16)])));
    }
    let q_wide = sv(&[(1, 60_000), (2, 60_000)]);
    let bm_wide: RoaringBitmap = (20u32..70).collect();
    let (sc, max, _) = wide.scores_for_bitmap(&q_wide, &bm_wide);
    assert!(matches!(sc, HybridScores::DenseU64 { base: 20, .. }));
    let (wide_all, wide_max, wide_p) = wide.scores_all(&q_wide);
    let (wide_h, wide_h_max, wide_h_p) = wide.scores_all_hybrid(&q_wide);
    assert_eq!((wide_h_max, wide_h_p), (wide_max, wide_p));
    if let HybridScores::DenseU64 {
        base: 0,
        ref scores,
        ref tile_max,
    } = wide_h
    {
        for (t, &tm) in tile_max.iter().enumerate() {
            let want = scores[t * 16..(t * 16 + 16).min(scores.len())]
                .iter()
                .copied()
                .max()
                .unwrap();
            assert_eq!(tm, want, "wide tile {t}");
        }
    } else {
        panic!("expected DenseU64");
    }
    assert_eq!(
        max,
        bm_wide
            .iter()
            .map(|s| wide_all.get(s as usize))
            .max()
            .unwrap()
    );
    for s in &bm_wide {
        assert_eq!(sc.get(s as usize), wide_all.get(s as usize));
    }
    assert_eq!(sc.get(0), 0);

    // Component check through VerifiedStore::search_hybrid across Main + Delta segments:
    // covers SparsePairs (forward), OffsetScores<u32> (bounded TAAT), and OffsetScores<u64>.
    let store = VerifiedStore::options()
        .name("hybrid_filtered")
        .dim(32)
        .metric(Metric::Cosine)
        .in_memory()
        .unwrap();
    store
        .create_payload_index("g", FieldIndexType::Keyword)
        .unwrap();
    let make_vec = |i: usize| -> Vec<f32> {
        let mut v = vec![0.0f32; 32];
        v[i % 32] = 1.0;
        v[(i + 1) % 32] = 0.25;
        v
    };
    let batch1: Vec<UpsertRecord> = (0..120usize)
        .map(|i| {
            let tag = if i == 5 || i == 115 {
                "tiny"
            } else if (40..100).contains(&i) {
                "mid"
            } else {
                "rest"
            };
            UpsertRecord::new(make_vec(i))
                .with_id(i as u64)
                .with_payload(payload!({ "g": tag }))
                .with_sparse(sv(&[(1, 60_000), (2, 60_000 + (i % 11) as u16)]))
        })
        .collect();
    store.upsert(batch1).unwrap();
    // Second upsert creates a second segment (Delta) in memory so multi-segment offsets run.
    let batch2: Vec<UpsertRecord> = (120..160usize)
        .map(|i| {
            let tag = if i == 150 { "tiny" } else { "tail" };
            UpsertRecord::new(make_vec(i))
                .with_id(i as u64)
                .with_payload(payload!({ "g": tag }))
                .with_sparse(sv(&[(1, 10), (3, (i % 7 + 1) as u16)]))
        })
        .collect();
    store.upsert(batch2).unwrap();

    let q_dense = make_vec(5);
    for (tag, sp_q) in [
        ("tiny", sv(&[(1, 4), (2, 2)])),          // forward -> SparsePairs
        ("tiny", sv(&[(999, 1)])),                // disjoint -> empty SparsePairs
        ("mid", sv(&[(1, 4), (2, 2)])),           // bounded TAAT -> OffsetScores<u32>
        ("mid", sv(&[(1, 60_000), (2, 60_000)])), // wide bounded TAAT -> OffsetScores<u64>
        ("tail", sv(&[(1, 4), (3, 5)])),          // tail-only segment -> OffsetScores<u32>
    ] {
        let all_res = store
            .search_hybrid(&q_dense, &sp_q, &HybridSearchOptions::default().with_k(160))
            .unwrap();
        let filt_res = store
            .search_hybrid(
                &q_dense,
                &sp_q,
                &HybridSearchOptions::default()
                    .with_k(10)
                    .with_filter(FilterExpr::eq("g", serde_json::json!(tag))),
            )
            .unwrap();
        let expected: Vec<_> = all_res
            .hits
            .iter()
            .filter(|h| match tag {
                "tiny" => [5u64, 115, 150].into_iter().any(|x| h.id == x.into()),
                "mid" => (40u64..100).any(|x| h.id == x.into()),
                "tail" => (120u64..160).any(|x| x != 150 && h.id == x.into()),
                _ => unreachable!(),
            })
            .take(10)
            .map(|h| (h.id, h.sparse_score, h.score.to_bits()))
            .collect();
        let got: Vec<_> = filt_res
            .hits
            .iter()
            .map(|h| (h.id, h.sparse_score, h.score.to_bits()))
            .collect();
        assert_eq!(got, expected, "tag={tag}");
    }
}
