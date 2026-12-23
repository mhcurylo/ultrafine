//! Top-k selection with tie classes over sparse scores.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::index::SparseCands;
use crate::types::TiePolicy;

/// Streaming collector that retains at least the top-`k` positive scores plus the entire tie
/// class at the `k`-th score without keeping millions of lower-scoring entries.
pub(super) struct TopKCollector {
    k: usize,
    thresh: u64,
    heap: BinaryHeap<Reverse<u64>>,
    kept: Vec<(u64, usize)>,
    /// Length of `kept` at which entries below `thresh` are next dropped. At least twice what the
    /// last drop kept, so all drops together read `O(pushes)` entries however large the tie
    /// class is.
    compact_at: usize,
}

impl TopKCollector {
    pub(super) fn new(k: usize) -> Self {
        let cap = k.min(64);
        Self {
            k,
            thresh: 1,
            heap: BinaryHeap::with_capacity(cap),
            kept: Vec::with_capacity(cap),
            compact_at: Self::min_compact_at(k),
        }
    }

    fn min_compact_at(k: usize) -> usize {
        k.saturating_mul(8).max(64)
    }

    pub(super) fn push(&mut self, score: u64, slot: usize) {
        if self.heap.len() < self.k {
            self.heap.push(Reverse(score));
            self.kept.push((score, slot));
            if self.heap.len() == self.k {
                self.thresh = self.heap.peek().unwrap().0;
            }
        } else if score == self.thresh {
            self.kept.push((score, slot));
        } else {
            *self.heap.peek_mut().unwrap() = Reverse(score);
            self.thresh = self.heap.peek().unwrap().0;
            self.kept.push((score, slot));
            if self.kept.len() >= self.compact_at {
                self.kept.retain(|x| x.0 >= self.thresh);
                self.compact_at = (self.kept.len() * 2).max(Self::min_compact_at(self.k));
            }
        }
    }

    pub(super) fn finish(mut self) -> Vec<(u64, usize)> {
        self.kept.retain(|x| x.0 >= self.thresh);
        self.kept
    }
}

/// `(score, slot)` covering top-`k` positive allowed candidates and the `k`-th score's tie class.
/// `acc[s - base]` holds the score of slot `s`.
pub(super) fn collect_top_k<T: Copy + Into<u64>>(
    acc: &[T],
    base: usize,
    candidates: Option<SparseCands<'_>>,
    k: usize,
    allowed: &impl Fn(usize) -> bool,
) -> Vec<(u64, usize)> {
    let mut top = TopKCollector::new(k);
    match candidates {
        Some(cands) => {
            cands.for_each(|slot| {
                let a: u64 = acc[slot - base].into();
                if a >= top.thresh && allowed(slot) {
                    top.push(a, slot);
                }
            });
        }
        None => {
            for (slot, &a) in acc.iter().enumerate() {
                let a: u64 = a.into();
                if a >= top.thresh && allowed(slot) {
                    top.push(a, slot);
                }
            }
        }
    }
    top.finish()
}

/// The top `k` of `scored` by (score desc, `tie_key` asc), plus the `k`-th score's tie class
/// as `policy` allows. Returns the hits and the count of that class left out.
pub(super) fn top_k_with_ties<K: Ord>(
    mut scored: Vec<(u64, usize)>,
    k: usize,
    tie_key: impl Fn(usize) -> K,
    policy: TiePolicy,
) -> (Vec<(usize, u64)>, usize) {
    if scored.len() > k {
        scored.select_nth_unstable_by(k - 1, |a, b| b.0.cmp(&a.0));
        let kth = scored[k - 1].0;
        scored.retain(|x| x.0 >= kth);
    }
    let mut ranked: Vec<(u64, Reverse<K>, usize)> = scored
        .into_iter()
        .map(|(sc, slot)| (sc, Reverse(tie_key(slot)), slot))
        .collect();
    let beyond = ranked.len().saturating_sub(k);
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => beyond,
        TiePolicy::IncludeUpTo(cap) => beyond.min(cap.saturating_sub(k)),
    };
    // A tie class can be far larger than the result: order only the rows returned.
    if ranked.len() > k + take {
        ranked.select_nth_unstable_by(k + take, |a, b| b.cmp(a));
        ranked.truncate(k + take);
    }
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    (
        ranked.into_iter().map(|(s, _, slot)| (slot, s)).collect(),
        beyond - take,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries read by `retain` while `scores` are pushed: all of `kept`, at each score above the
    /// `k`-th that finds `kept` at `compact_at`.
    fn entries_rescanned(top: &mut TopKCollector, scores: impl Iterator<Item = u64>) -> usize {
        let mut read = 0;
        for (slot, s) in scores.enumerate() {
            if s < top.thresh {
                continue;
            }
            let len = top.kept.len() + 1;
            if top.heap.len() == top.k && s > top.thresh && len >= top.compact_at {
                read += len;
            }
            top.push(s, slot);
        }
        read
    }

    /// A large tie class at the `k`-th score, then higher scores one by one, each of which leaves
    /// the class in place: the rescans together stay linear in the pushes.
    #[test]
    fn late_higher_scores_do_not_rescan_a_large_tie_class() {
        let (k, ties) = (1000usize, 100_000usize);
        let mut top = TopKCollector::new(k);
        let scores = std::iter::repeat_n(1, ties).chain((2..).take(k - 1));
        let read = entries_rescanned(&mut top, scores);
        assert!(read <= 3 * (ties + k), "{read} entries rescanned");
        assert_eq!(top.finish().len(), ties + k - 1);
    }

    /// Once the class is dropped the next rescan comes at the small size again.
    #[test]
    fn dropping_the_tie_class_lowers_the_next_rescan() {
        let k = 10;
        let mut top = TopKCollector::new(k);
        let ties = std::iter::repeat_n(1u64, 50_000);
        entries_rescanned(&mut top, ties.chain((2..).take(200_000)));
        assert_eq!(top.compact_at, 8 * k);
        assert!(top.kept.len() <= 8 * k);
        assert_eq!(top.finish().len(), k);
    }
}
