//! Top-k selection with tie classes over sparse scores.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::types::TiePolicy;

/// Streaming collector that retains at least the top-`k` positive scores plus the entire tie
/// class at the `k`-th score without keeping millions of lower-scoring entries.
pub(super) struct TopKCollector {
    k: usize,
    thresh: u64,
    heap: BinaryHeap<Reverse<u64>>,
    kept: Vec<(u64, usize)>,
}

impl TopKCollector {
    pub(super) fn new(k: usize) -> Self {
        let cap = k.min(64);
        Self {
            k,
            thresh: 1,
            heap: BinaryHeap::with_capacity(cap),
            kept: Vec::with_capacity(cap),
        }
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
            if self.kept.len() >= self.k.saturating_mul(8).max(64) {
                self.kept.retain(|x| x.0 >= self.thresh);
            }
        }
    }

    pub(super) fn finish(mut self) -> Vec<(u64, usize)> {
        self.kept.retain(|x| x.0 >= self.thresh);
        self.kept
    }
}

/// `(score, slot)` covering top-`k` positive allowed candidates and the `k`-th score's tie class.
pub(super) fn collect_top_k<T: Copy + Into<u64>>(
    acc: &[T],
    candidates: Option<&[usize]>,
    k: usize,
    allowed: &impl Fn(usize) -> bool,
) -> Vec<(u64, usize)> {
    if k == 0 {
        return Vec::new();
    }
    let mut top = TopKCollector::new(k);
    match candidates {
        Some(cands) => {
            for &slot in cands {
                let a: u64 = acc[slot].into();
                if a >= top.thresh && allowed(slot) {
                    top.push(a, slot);
                }
            }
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
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let beyond = ranked.len().saturating_sub(k);
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => beyond,
        TiePolicy::IncludeUpTo(cap) => beyond.min(cap.saturating_sub(k)),
    };
    ranked.truncate(k + take);
    (
        ranked.into_iter().map(|(s, _, slot)| (slot, s)).collect(),
        beyond - take,
    )
}
