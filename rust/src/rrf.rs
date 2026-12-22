//! Exact Reciprocal Rank Fusion.
//!
//! `score(d) = Σ_m w_m / (k + r_m(d))` over the input lists that contain `d` (1-based rank
//! `r_m`; a list without `d` contributes nothing). Each score is kept as one exact fraction
//! `num / den` with `den = Π_m (k + r_m)` over the lists containing `d`, and two docs are
//! compared by cross-multiplication in `u128`, ties broken by id. So the fused order is exact
//! (ranks (1, 3) and (3, 1) tie exactly instead of by float luck) and independent of the order
//! of the input lists. Lean `Guard/Rrf.lean`: cross-multiplication plus the id tie-break is a strict
//! total order. RRF itself remains a heuristic: this fixes the arithmetic, not the quality.
//!
//! Overflow is ruled out up front: with `M` lists, `D = k + L` (`L` the longest list) and `W`
//! the largest weight, every `num·den'` product is at most `M·W·D^(2M−1)`; inputs where that
//! exceeds `u128` are rejected (`M = 2` fits at any realistic `L`, `M = 3` up to `D ≈ 10⁷`).

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::error::{Result, UltrafineError};

/// One ranked input list (best first) and its integer weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedList {
    /// Document ids, best first.
    pub ids: Vec<String>,
    /// Weight `w_m` of this list.
    pub weight: u32,
}

/// One fused result: the exact score `num / den` (reduced), and each input list's rank.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FusedHit {
    /// Document id.
    pub id: String,
    /// Numerator of the reduced score.
    pub num: u128,
    /// Denominator of the reduced score (`> 0`).
    pub den: u128,
    /// 1-based rank in each input list (parallel to the input), `None` where absent.
    pub ranks: Vec<Option<u32>>,
}

impl FusedHit {
    /// The score as a float, for presentation only (ordering uses the exact fraction).
    #[must_use]
    pub fn score(&self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `a` ranks before `b`: larger fraction first, then smaller id.
fn fused_cmp(a: &FusedHit, b: &FusedHit) -> Ordering {
    // In range by the up-front bound check.
    (b.num * a.den)
        .cmp(&(a.num * b.den))
        .then_with(|| a.id.cmp(&b.id))
}

/// Exact weighted RRF of `lists` with constant `k`, best first, at most `limit` hits.
///
/// # Errors
/// `InvalidParameter` when `k = 0`, a list repeats an id, or the inputs could overflow the
/// exact `u128` comparison (too many / too long lists, or too large `k`).
pub fn rrf_fuse(lists: &[RankedList], k: u32, limit: usize) -> Result<Vec<FusedHit>> {
    if k == 0 {
        return Err(UltrafineError::InvalidParameter(
            "rrf k must be positive".to_string(),
        ));
    }
    let m = lists.len();
    let max_len = lists.iter().map(|l| l.ids.len()).max().unwrap_or(0);
    // `max(W, 1)`: the bound also covers `den ≤ D^M` alone, which grows with zero weights too.
    let max_w = lists.iter().map(|l| l.weight).max().unwrap_or(0).max(1);
    // Bound M·W·D^(2M−1) on every cross product (num ≤ M·W·D^(M−1), den ≤ D^M).
    let d = u128::from(k) + max_len as u128;
    let bound = (0..(2 * m).saturating_sub(1))
        .try_fold(m as u128 * u128::from(max_w), |acc, _| acc.checked_mul(d));
    if bound.is_none() {
        return Err(UltrafineError::InvalidParameter(format!(
            "rrf over {m} lists of up to {max_len} ids (k = {k}) could overflow the exact \
             comparison; fuse fewer or shorter lists"
        )));
    }

    let mut slot_of: HashMap<&str, usize> = HashMap::new();
    let mut ranks: Vec<Vec<Option<u32>>> = Vec::new();
    let mut ids: Vec<&str> = Vec::new();
    for (li, list) in lists.iter().enumerate() {
        for (r, id) in list.ids.iter().enumerate() {
            let s = *slot_of.entry(id.as_str()).or_insert_with(|| {
                ids.push(id.as_str());
                ranks.push(vec![None; m]);
                ids.len() - 1
            });
            if ranks[s][li].is_some() {
                return Err(UltrafineError::InvalidParameter(format!(
                    "rrf list {li} contains id {id:?} more than once"
                )));
            }
            ranks[s][li] = Some(r as u32 + 1);
        }
    }

    let mut hits: Vec<FusedHit> = ids
        .into_iter()
        .zip(ranks)
        .map(|(id, rk)| {
            // Σ w_m / q_m with q_m = k + r_m, as one fraction: num/den with den = Π q_m.
            let (mut num, mut den) = (0u128, 1u128);
            for (l, r) in lists.iter().zip(&rk) {
                if let Some(r) = r {
                    let q = u128::from(k) + u128::from(*r);
                    num = num * q + u128::from(l.weight) * den;
                    den *= q;
                }
            }
            let g = gcd(num, den).max(1);
            FusedHit {
                id: id.to_string(),
                num: num / g,
                den: den / g,
                ranks: rk,
            }
        })
        .collect();
    hits.sort_unstable_by(fused_cmp);
    hits.truncate(limit);
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(ids: &[&str], weight: u32) -> RankedList {
        RankedList {
            ids: ids.iter().map(|s| s.to_string()).collect(),
            weight,
        }
    }

    #[test]
    fn exact_ties_are_broken_by_id_and_fusion_ignores_list_order() {
        // b: ranks (3, 1), a: ranks (1, 3) -> exactly equal; tie -> id order.
        let l1 = list(&["a", "x", "b"], 1);
        let l2 = list(&["b", "y", "a"], 1);
        let f = rrf_fuse(&[l1.clone(), l2.clone()], 60, 10).unwrap();
        let ids: Vec<&str> = f.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "x", "y"]);
        assert_eq!((f[0].num, f[0].den), (f[1].num, f[1].den));
        // 1/61 + 1/63 = 124/3843.
        assert_eq!((f[0].num, f[0].den), (124, 3843));
        assert_eq!(f[0].ranks, [Some(1), Some(3)]);
        let g = rrf_fuse(&[l2, l1], 60, 10).unwrap();
        assert_eq!(
            g.iter().map(|h| (&h.id, h.num, h.den)).collect::<Vec<_>>(),
            f.iter().map(|h| (&h.id, h.num, h.den)).collect::<Vec<_>>()
        );
        assert!((f[0].score() - 124.0 / 3843.0).abs() < 1e-15);
    }

    #[test]
    fn weights_missing_lists_limit_and_errors() {
        let f = rrf_fuse(&[list(&["a", "b"], 3), list(&["b"], 1), list(&[], 9)], 1, 1).unwrap();
        // a: 3/2; b: 3/3 + 1/2 = 3/2 -> tie, id order.
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].id.as_str(), f[0].num, f[0].den), ("a", 3, 2));
        assert_eq!(rrf_fuse(&[], 60, 5).unwrap(), Vec::new());
        assert!(rrf_fuse(&[list(&["a"], 1)], 0, 5).is_err());
        assert!(rrf_fuse(&[list(&["a", "a"], 1)], 60, 5).is_err());
        // Zero weights give zero scores, still ordered by id.
        let z = rrf_fuse(&[list(&["b", "a"], 0)], 60, 5).unwrap();
        assert_eq!((z[0].id.as_str(), z[0].num, z[0].den), ("a", 0, 1));
        // Overflow precondition (M·W·D^(2M−1) ≤ u128::MAX), probed through k: M = 2 fits at
        // any k; M = 3 fits at D ≈ 10^7 but not 10^8; zero weights still bound den = D^M.
        let one = list(&["a"], 1);
        assert!(rrf_fuse(&[one.clone(), one.clone()], u32::MAX - 1, 3).is_ok());
        assert!(rrf_fuse(&[one.clone(), one.clone(), one.clone()], 10_000_000, 3).is_ok());
        assert!(rrf_fuse(&[one.clone(), one.clone(), one.clone()], 100_000_000, 3).is_err());
        assert!(rrf_fuse(&vec![list(&["a"], 0); 40], 60, 3).is_err());
    }

    #[test]
    fn exact_order_matches_rational_brute_force() {
        // Random small lists over 30 ids; compare against an independent exact oracle that
        // sums with a common denominator over all lists.
        let mut s = 5u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        };
        for _ in 0..300 {
            let m = 1 + (next() % 3) as usize;
            let lists: Vec<RankedList> = (0..m)
                .map(|_| {
                    let mut ids: Vec<String> = (0..30).map(|i| format!("d{i:02}")).collect();
                    for i in (1..ids.len()).rev() {
                        ids.swap(i, (next() % (i as u64 + 1)) as usize);
                    }
                    ids.truncate((next() % 30) as usize);
                    RankedList {
                        ids,
                        weight: (next() % 4) as u32,
                    }
                })
                .collect();
            let k = 1 + (next() % 70) as u32;
            let got = rrf_fuse(&lists, k, usize::MAX).unwrap();
            // Oracle: common denominator Π over all lists of (k + L_m + 1)!-free form: use
            // lcm-free scaling by the product of all possible (k + r) values ≤ k + 30.
            let big: u128 = (1..=30u128).map(|r| u128::from(k) + r).fold(1, |a, q| {
                let g = gcd(a, q);
                a / g * q
            });
            let mut want: Vec<(u128, String)> = got
                .iter()
                .map(|h| {
                    let v: u128 = lists
                        .iter()
                        .zip(&h.ranks)
                        .filter_map(|(l, r)| {
                            r.map(|r| {
                                u128::from(l.weight) * (big / (u128::from(k) + u128::from(r)))
                            })
                        })
                        .sum();
                    (v, h.id.clone())
                })
                .collect();
            want.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let got_ids: Vec<&String> = got.iter().map(|h| &h.id).collect();
            let want_ids: Vec<&String> = want.iter().map(|w| &w.1).collect();
            assert_eq!(got_ids, want_ids);
            for (h, w) in got.iter().zip(&want) {
                assert_eq!(h.num * big, w.0 * h.den, "fraction value");
            }
        }
    }
}
