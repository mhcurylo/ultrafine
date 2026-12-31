//! Top-k trichotomy: certification, tie policy and streaming partitions.

use crate::types::TiePolicy;

/// Order of two candidates whose exact keys are equal, applied only in Pass 2
/// (the boundary cut and the final sort). Pass 1 never decides a tie at the `k`-th key (a pruned
/// doc has `k` keys strictly above it, a sure winner at most `k` keys `≥` its own), so any
/// strict order here yields an exact top-`k` under `(key desc, tie)`.
///
/// It also carries the [`TiePolicy`] for the `k`-th key's tie class, so every Pass-2 entry
/// point that takes a tie order takes the policy with it.
pub(crate) trait TieOrder: Sync {
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering;
    #[inline]
    fn policy(&self) -> TiePolicy {
        TiePolicy::Cut
    }
}

/// Ascending row slot, for tests: a store breaks ties by record id.
#[cfg(feature = "__internals")]
pub(crate) struct BySlot;

#[cfg(feature = "__internals")]
impl TieOrder for BySlot {
    #[inline]
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        a.cmp(&b)
    }
}

/// Low-level Top-k trichotomy partition mirroring `TopKResult` (`Guard/TopK.lean`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKPartition {
    pub sure_winners: Vec<usize>,
    pub boundary: Vec<usize>,
    pub tau: i64,
    pub sigma: i64,
    pub pruned_count: usize,
}

/// How a top-k was decided: counts and integer bounds of the scan, returned by every search.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SearchCertificate {
    /// Size of the top set: the requested `k` (or the store's overfetch for
    /// `dedup_by_doc_id` / `score_threshold`) capped at `total_docs`.
    pub k: usize,
    /// Candidates scanned: documents left after the filter, allowed ids or mask.
    pub total_docs: usize,
    /// Candidates in the top set on bounds alone (lower bound `> sigma`).
    pub sure_winners_count: usize,
    /// Candidates neither sure nor pruned, decided by an exact `INT16` rescore.
    pub boundary_rescore_count: usize,
    /// INT16 rows read: the boundary set plus the sure winners, which are rescored for their
    /// exact scores.
    pub exact_reads_performed: usize,
    /// Candidates excluded without an exact read (upper bound `< tau`).
    pub pruned_count: usize,
    /// The intervals alone decided the top-k set (`boundary_rescore_count == 0`).
    pub boundary_empty: bool,
    /// `k`-th largest Stage-1 lower bound `v - e`, in the scan's integer score units (`0` for
    /// no candidates).
    pub tau: i64,
    /// `(k+1)`-th largest Stage-1 upper bound `v + e`; when `total_docs <= k`, the smallest
    /// lower bound minus one (`0` for no candidates).
    pub sigma: i64,
    /// Candidates whose exact key equals the `k`-th returned key but that were not returned;
    /// `0` when fewer than `k` candidates exist or under `TiePolicy::IncludeAll`.
    pub ties_beyond_k: usize,
}

impl SearchCertificate {
    /// The certificate of a search with no candidates or `k == 0`.
    pub(crate) fn empty(k: usize, total_docs: usize) -> Self {
        Self {
            k: k.min(total_docs),
            total_docs,
            sure_winners_count: 0,
            boundary_rescore_count: 0,
            exact_reads_performed: 0,
            pruned_count: total_docs,
            boundary_empty: true,
            tau: 0,
            sigma: 0,
            ties_beyond_k: 0,
        }
    }

    /// The candidate scan's certificate for an MMR result of `k` hits. MMR re-ranks with its own
    /// `k` and has no score cut, so no tie is left out.
    pub(crate) fn for_mmr(self, k: usize) -> Self {
        Self {
            k,
            ties_beyond_k: 0,
            ..self
        }
    }
}

/// Inline descending top-`cap` capacity: covers `k <= 15` (`top_hi` needs `k + 1 <= 16`)
/// without heap allocation per query worker.
const INLINE_TOP: usize = 16;

enum TopDesc {
    Inline { buf: [i64; INLINE_TOP], len: usize },
    Heap(Vec<i64>),
}

impl TopDesc {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        if cap <= INLINE_TOP {
            Self::Inline {
                buf: [0; INLINE_TOP],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[i64] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline(always)]
    fn last(&self) -> Option<i64> {
        match self {
            Self::Inline { buf, len } => buf[..*len].last().copied(),
            Self::Heap(v) => v.first().copied(),
        }
    }

    #[inline]
    fn insert(&mut self, cap: usize, v: i64) {
        debug_assert!(cap > 0);
        match self {
            Self::Inline { buf, len } => {
                if *len == cap && v <= buf[*len - 1] {
                    return;
                }
                let pos = buf[..*len].partition_point(|&x| x >= v);
                let new_len = (*len + 1).min(cap);
                buf.copy_within(pos..new_len - 1, pos + 1);
                buf[pos] = v;
                *len = new_len;
            }
            Self::Heap(vec) => insert_top_min_heap(vec, cap, v),
        }
    }

    #[inline]
    fn merge(&mut self, src: &Self, cap: usize) {
        for &v in src.as_slice() {
            self.insert(cap, v);
        }
    }
}

/// Maintain the top-`cap` largest `i64` values in an in-place binary min-heap (`heap[0]` is the
/// minimum of the retained values): `O(1)` reject when full and `O(log cap)` replace with no shifts.
#[inline]
fn insert_top_min_heap(heap: &mut Vec<i64>, cap: usize, v: i64) {
    debug_assert!(cap > 0);
    if heap.len() < cap {
        heap.push(v);
        let mut i = heap.len() - 1;
        while i > 0 {
            let p = (i - 1) >> 1;
            if heap[p] <= v {
                break;
            }
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = v;
        return;
    }
    if v <= heap[0] {
        return;
    }
    let n = heap.len();
    let mut i = 0;
    loop {
        let mut c = (i << 1) + 1;
        if c >= n {
            break;
        }
        if c + 1 < n && heap[c + 1] < heap[c] {
            c += 1;
        }
        if v <= heap[c] {
            break;
        }
        heap[i] = heap[c];
        i = c;
    }
    heap[i] = v;
}

/// Maintain a small descending top-`cap` buffer of `i64` values (matches Lean `insertTopDesc`).
#[inline]
fn insert_top_desc(buf: &mut Vec<i64>, cap: usize, v: i64) {
    debug_assert!(cap > 0);
    if buf.len() == cap && v <= *buf.last().unwrap() {
        return;
    }
    let pos = buf.partition_point(|&x| x >= v);
    if buf.len() == cap {
        buf.pop();
    }
    buf.insert(pos, v);
}

pub(crate) struct StreamingPartition {
    pub(crate) sure_winners: Vec<(usize, i64)>,
    pub(crate) boundary: Vec<usize>,
    pub(crate) tau: i64,
    pub(crate) sigma: i64,
    pub(crate) pruned_count: usize,
}

pub(crate) struct StreamingTopK {
    eff_k: usize,
    allow_prune: bool,
    top_lo: TopDesc,
    top_hi: TopDesc,
    min_lo: i64,
    running_cutoff: i64,
    survivors: Vec<(usize, i64, u64)>,
    /// Length of `survivors` at which entries below `running_cutoff` are next dropped. At least
    /// twice what the last compaction kept, keeping total rescans `O(pushes)`.
    compact_at: usize,
    /// `running_cutoff` at the last compaction; rescanning without a higher cutoff drops nothing.
    compact_cutoff: i64,
}

impl StreamingTopK {
    #[inline]
    fn min_compact_at(eff_k: usize) -> usize {
        eff_k.saturating_mul(16).max(256)
    }

    #[inline]
    pub(crate) fn new(eff_k: usize, total_m: usize) -> Self {
        Self {
            eff_k,
            allow_prune: total_m > eff_k,
            top_lo: TopDesc::with_capacity(eff_k),
            top_hi: TopDesc::with_capacity(eff_k + 1),
            min_lo: i64::MAX,
            running_cutoff: i64::MIN,
            survivors: Vec::with_capacity(eff_k.saturating_mul(4).clamp(32, 256)),
            compact_at: Self::min_compact_at(eff_k),
            compact_cutoff: i64::MIN,
        }
    }

    /// `hi < running_cutoff` is pruned by [`Self::push`] (`i64::MIN` until pruning starts).
    #[inline(always)]
    pub(crate) fn running_cutoff(&self) -> i64 {
        self.running_cutoff
    }

    /// Cosine (identity map) lazy error-skip threshold: `v < thresh` implies
    /// `v + e <= v + e_max < running_cutoff` without `i64` overflow, so [`Self::push`] drops the
    /// doc (Lean `cosine_lazy_skip_is_push`, `Guard/Streaming.lean`). Returns `i64::MIN` (never
    /// skips) until pruning starts or when `running_cutoff - e_max <= i64::MIN`.
    #[inline(always)]
    pub(crate) fn cosine_lazy_v_thresh(&self, e_max: u128) -> i64 {
        let cut = self.running_cutoff;
        if cut == i64::MIN || e_max > u128::from(u64::MAX) {
            return i64::MIN;
        }
        let diff = i128::from(cut) - (e_max as i128);
        if diff <= i128::from(i64::MIN) {
            i64::MIN
        } else {
            diff as i64
        }
    }

    /// Shares the pruning cutoff with the other fold pieces scanning the same query:
    /// raises `shared` to this piece's cutoff, or this piece's cutoff to `shared`. Every piece's
    /// cutoff is `min(k-th lo, (k+1)-th hi)` of a subset of the docs, so it never exceeds the
    /// final cutoff, and a doc it prunes is outside the global top-k lo and top-(k+1) hi, as
    /// with a piece's own cutoff; the partition is unchanged (Lean `streaming_eq_certify`).
    #[inline]
    pub(crate) fn sync_cutoff(&mut self, shared: &std::sync::atomic::AtomicI64) {
        if !self.allow_prune {
            return;
        }
        let s = shared.load(std::sync::atomic::Ordering::Relaxed);
        if s > self.running_cutoff {
            self.running_cutoff = s;
        } else if self.running_cutoff > s {
            shared.fetch_max(self.running_cutoff, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, pos: usize, v: i64, e: u64) {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if hi < self.running_cutoff {
            return;
        }
        if lo < self.min_lo {
            self.min_lo = lo;
        }
        let mut updated = false;
        if self.top_lo.len() < self.eff_k || lo > self.top_lo.last().unwrap() {
            self.top_lo.insert(self.eff_k, lo);
            updated = true;
        }
        if self.top_hi.len() < self.eff_k + 1 || hi > self.top_hi.last().unwrap() {
            self.top_hi.insert(self.eff_k + 1, hi);
            updated = true;
        }
        if updated
            && self.allow_prune
            && self.top_lo.len() == self.eff_k
            && self.top_hi.len() == self.eff_k + 1
        {
            self.running_cutoff = self
                .running_cutoff
                .max(self.top_lo.last().unwrap().min(self.top_hi.last().unwrap()));
        }
        self.survivors.push((pos, v, e));
        if self.running_cutoff > self.compact_cutoff && self.survivors.len() >= self.compact_at {
            let cutoff = self.running_cutoff;
            self.survivors.retain(|&(_, v, e)| v + e as i64 >= cutoff);
            self.compact_cutoff = cutoff;
            self.compact_at = (self.survivors.len() * 2).max(Self::min_compact_at(self.eff_k));
        }
    }

    #[inline]
    pub(crate) fn merge(&mut self, other: Self) {
        self.top_lo.merge(&other.top_lo, self.eff_k);
        self.top_hi.merge(&other.top_hi, self.eff_k + 1);
        if other.min_lo < self.min_lo {
            self.min_lo = other.min_lo;
        }
        if self.allow_prune
            && self.top_lo.len() == self.eff_k
            && self.top_hi.len() == self.eff_k + 1
        {
            self.running_cutoff = self
                .running_cutoff
                .max(self.top_lo.last().unwrap().min(self.top_hi.last().unwrap()));
        }
        let cutoff = self.running_cutoff;
        self.survivors.retain(|&(_, v, e)| v + e as i64 >= cutoff);
        self.survivors.extend(
            other
                .survivors
                .into_iter()
                .filter(|&(_, v, e)| v + e as i64 >= cutoff),
        );
        self.compact_cutoff = cutoff;
        self.compact_at = (self.survivors.len() * 2).max(Self::min_compact_at(self.eff_k));
    }

    #[inline]
    pub(crate) fn finalize(self, total_m: usize) -> StreamingPartition {
        let tau = self.top_lo.last().unwrap_or(0);
        let sigma = if total_m <= self.eff_k {
            self.min_lo - 1
        } else {
            self.top_hi.last().unwrap_or(0)
        };

        let mut count_lo_ge = 0usize;
        let mut count_hi_gt = 0usize;
        for &(_, v, e) in &self.survivors {
            let e_i = e as i64;
            if v - e_i >= tau {
                count_lo_ge += 1;
            }
            if v + e_i > sigma {
                count_hi_gt += 1;
            }
        }
        let use_tau = count_lo_ge >= self.eff_k;
        let use_sigma = count_hi_gt <= self.eff_k;

        let mut sure_winners = Vec::with_capacity(self.eff_k);
        let mut boundary = Vec::new();
        for &(pos, v, e) in &self.survivors {
            let e_i = e as i64;
            let lo = v - e_i;
            let hi = v + e_i;
            if use_sigma && lo > sigma {
                sure_winners.push((pos, v));
            } else if !(use_tau && hi < tau) {
                boundary.push(pos);
            }
        }
        let pruned_count = total_m - sure_winners.len() - boundary.len();
        StreamingPartition {
            sure_winners,
            boundary,
            tau,
            sigma,
            pruned_count,
        }
    }

    /// Merge `rest[..][qi]` into `self` and finalize without copying intermediate survivor
    /// buffers. Piece order is preserved.
    #[inline]
    pub(crate) fn finalize_with_rest(
        mut self,
        rest: &[Vec<Self>],
        qi: usize,
        total_m: usize,
    ) -> StreamingPartition {
        if rest.is_empty() {
            return self.finalize(total_m);
        }
        for piece in rest {
            let other = &piece[qi];
            self.top_lo.merge(&other.top_lo, self.eff_k);
            self.top_hi.merge(&other.top_hi, self.eff_k + 1);
            if other.min_lo < self.min_lo {
                self.min_lo = other.min_lo;
            }
        }
        let tau = self.top_lo.last().unwrap_or(0);
        let sigma = if total_m <= self.eff_k {
            self.min_lo - 1
        } else {
            self.top_hi.last().unwrap_or(0)
        };
        if self.allow_prune
            && self.top_lo.len() == self.eff_k
            && self.top_hi.len() == self.eff_k + 1
        {
            self.running_cutoff = self.running_cutoff.max(tau.min(sigma));
        }
        let cutoff = self.running_cutoff;

        let mut count_lo_ge = 0usize;
        let mut count_hi_gt = 0usize;
        let mut scan_counts = |surv: &[(usize, i64, u64)]| {
            for &(_, v, e) in surv {
                let e_i = e as i64;
                let hi = v + e_i;
                if hi < cutoff {
                    continue;
                }
                if v - e_i >= tau {
                    count_lo_ge += 1;
                }
                if hi > sigma {
                    count_hi_gt += 1;
                }
            }
        };
        scan_counts(&self.survivors);
        for piece in rest {
            scan_counts(&piece[qi].survivors);
        }
        let use_tau = count_lo_ge >= self.eff_k;
        let use_sigma = count_hi_gt <= self.eff_k;

        let mut sure_winners = Vec::with_capacity(self.eff_k);
        let mut boundary = Vec::new();
        let mut classify = |surv: &[(usize, i64, u64)]| {
            for &(pos, v, e) in surv {
                let e_i = e as i64;
                let hi = v + e_i;
                if hi < cutoff {
                    continue;
                }
                let lo = v - e_i;
                if use_sigma && lo > sigma {
                    sure_winners.push((pos, v));
                } else if !(use_tau && hi < tau) {
                    boundary.push(pos);
                }
            }
        };
        classify(&self.survivors);
        for piece in rest {
            classify(&piece[qi].survivors);
        }
        let pruned_count = total_m - sure_winners.len() - boundary.len();
        StreamingPartition {
            sure_winners,
            boundary,
            tau,
            sigma,
            pruned_count,
        }
    }
}

/// Verified Top-k trichotomy matching `certifyTopK` (`Guard/TopK.lean`) bit-for-bit.
///
/// Validates `count(lo >= tau) >= k` and `count(hi > sigma) <= k` directly before classifying
/// any index as `sure_winners` (`W_sure`) or pruned (`L_sure`).
#[must_use]
pub fn certify_topk_scores(k: usize, scores: &[(i64, u64)]) -> TopKPartition {
    let n = scores.len();
    if n == 0 || k == 0 {
        return TopKPartition {
            sure_winners: Vec::new(),
            boundary: Vec::new(),
            tau: 0,
            sigma: 0,
            pruned_count: n,
        };
    }

    let mut top_lo: Vec<i64> = Vec::with_capacity(k);
    let mut top_hi: Vec<i64> = Vec::with_capacity(k + 1);
    let mut min_lo: i64 = i64::MAX;

    for &(v, e) in scores {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if lo < min_lo {
            min_lo = lo;
        }
        insert_top_desc(&mut top_lo, k, lo);
        insert_top_desc(&mut top_hi, k + 1, hi);
    }

    let tau = *top_lo.last().unwrap_or(&0);
    let sigma = if n <= k {
        min_lo - 1
    } else {
        *top_hi.last().unwrap_or(&0)
    };

    partition_with_thresholds(k, tau, sigma, scores)
}

/// Threshold-validated partitioner matching `certifyTopKWithThresholds` (`Guard/TopK.lean`).
#[must_use]
pub fn partition_with_thresholds(
    k: usize,
    tau: i64,
    sigma: i64,
    scores: &[(i64, u64)],
) -> TopKPartition {
    let mut count_lo_ge: usize = 0;
    let mut count_hi_gt: usize = 0;
    for &(v, e) in scores {
        let e_i = e as i64;
        if v - e_i >= tau {
            count_lo_ge += 1;
        }
        if v + e_i > sigma {
            count_hi_gt += 1;
        }
    }
    let use_tau = count_lo_ge >= k;
    let use_sigma = count_hi_gt <= k;

    let mut sure_winners = Vec::with_capacity(k);
    let mut boundary = Vec::new();
    let mut pruned_count = 0usize;

    for (idx, &(v, e)) in scores.iter().enumerate() {
        let e_i = e as i64;
        let lo = v - e_i;
        let hi = v + e_i;
        if use_sigma && lo > sigma {
            sure_winners.push(idx);
        } else if use_tau && hi < tau {
            pruned_count += 1;
        } else {
            boundary.push(idx);
        }
    }

    TopKPartition {
        sure_winners,
        boundary,
        tau,
        sigma,
        pruned_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_lazy_v_thresh_edge_cases() {
        let mut st = StreamingTopK::new(2, 10);
        // Before pruning starts (`running_cutoff == i64::MIN`), never skips.
        assert_eq!(st.cosine_lazy_v_thresh(0), i64::MIN);
        assert_eq!(st.cosine_lazy_v_thresh(100), i64::MIN);
        // Seed a known cutoff: 3 docs with (lo, hi) = (10, 20), (10, 20), (10, 20) -> cut = 10.
        for pos in 0..3 {
            st.push(pos, 15, 5);
        }
        assert_eq!(st.running_cutoff(), 10);
        assert_eq!(st.cosine_lazy_v_thresh(4), 6);
        // Overflowing `e_max > u64::MAX` or underflowing `cut - e_max <= i64::MIN` -> `i64::MIN`.
        assert_eq!(st.cosine_lazy_v_thresh(u128::from(u64::MAX) + 1), i64::MIN);
        assert_eq!(st.cosine_lazy_v_thresh(u128::from(u64::MAX)), i64::MIN);
    }

    #[test]
    fn streaming_topk_inline_heap_and_compaction_match_certify() {
        // Ascending scores trigger repeated survivor compaction (`survivors.len() >= compact_at`)
        // for both `TopDesc::Inline` (`k <= 15`) and `TopDesc::Heap` (`k > 15`).
        let scores: Vec<(i64, u64)> = (0..600).map(|i| (i * 10, (i % 7) as u64)).collect();
        for k in [5usize, 15, 20, 50, 100] {
            let mut st = StreamingTopK::new(k, scores.len());
            for (pos, &(v, e)) in scores.iter().enumerate() {
                st.push(pos, v, e);
            }
            let part = st.finalize(scores.len());
            let exact = certify_topk_scores(k, &scores);
            let mut got_w: Vec<usize> = part.sure_winners.iter().map(|&(p, _)| p).collect();
            got_w.sort_unstable();
            let mut got_b = part.boundary;
            got_b.sort_unstable();
            assert_eq!(got_w, exact.sure_winners, "k={k}");
            assert_eq!(got_b, exact.boundary, "k={k}");
            assert_eq!(
                (part.tau, part.sigma, part.pruned_count),
                (exact.tau, exact.sigma, exact.pruned_count),
                "k={k}"
            );

            // Split merge exercises `TopDesc::merge` (including discarding values <= tail) for
            // both `Inline` and `Heap`.
            let mid = scores.len() / 2;
            let mut left = StreamingTopK::new(k, scores.len());
            let mut right = StreamingTopK::new(k, scores.len());
            for (pos, &(v, e)) in scores[..mid].iter().enumerate() {
                left.push(pos, v, e);
            }
            for (off, &(v, e)) in scores[mid..].iter().enumerate() {
                right.push(mid + off, v, e);
            }
            left.merge(right);
            let merged = left.finalize(scores.len());
            let mut got_w: Vec<usize> = merged.sure_winners.iter().map(|&(p, _)| p).collect();
            got_w.sort_unstable();
            let mut got_b = merged.boundary;
            got_b.sort_unstable();
            assert_eq!(got_w, exact.sure_winners, "merged k={k}");
            assert_eq!(got_b, exact.boundary, "merged k={k}");
            assert_eq!(
                (merged.tau, merged.sigma, merged.pruned_count),
                (exact.tau, exact.sigma, exact.pruned_count),
                "merged k={k}"
            );

            // Multi-piece `finalize_with_rest` matches `certify_topk_scores` for inline and heap.
            let third = scores.len() / 3;
            let mut p0 = StreamingTopK::new(k, scores.len());
            let mut p1 = StreamingTopK::new(k, scores.len());
            let mut p2 = StreamingTopK::new(k, scores.len());
            for (pos, &(v, e)) in scores[..third].iter().enumerate() {
                p0.push(pos, v, e);
            }
            for (off, &(v, e)) in scores[third..2 * third].iter().enumerate() {
                p1.push(third + off, v, e);
            }
            for (off, &(v, e)) in scores[2 * third..].iter().enumerate() {
                p2.push(2 * third + off, v, e);
            }
            let part = p0.finalize_with_rest(&[vec![p1], vec![p2]], 0, scores.len());
            let mut got_w: Vec<usize> = part.sure_winners.iter().map(|&(p, _)| p).collect();
            got_w.sort_unstable();
            let mut got_b = part.boundary;
            got_b.sort_unstable();
            assert_eq!(got_w, exact.sure_winners, "rest k={k}");
            assert_eq!(got_b, exact.boundary, "rest k={k}");
            assert_eq!(
                (part.tau, part.sigma, part.pruned_count),
                (exact.tau, exact.sigma, exact.pruned_count),
                "rest k={k}"
            );
        }

        // `finalize_with_rest` when `total_m <= eff_k` (no pruning; `sigma = min_lo - 1`).
        let small = [(100i64, 2u64), (50, 1), (80, 3), (20, 4)];
        let mut a = StreamingTopK::new(5, small.len());
        let mut b = StreamingTopK::new(5, small.len());
        for (pos, &(v, e)) in small[..2].iter().enumerate() {
            a.push(pos, v, e);
        }
        for (off, &(v, e)) in small[2..].iter().enumerate() {
            b.push(2 + off, v, e);
        }
        let part = a.finalize_with_rest(&[vec![b]], 0, small.len());
        let exact = certify_topk_scores(5, &small);
        assert_eq!(
            (part.tau, part.sigma, part.pruned_count),
            (exact.tau, exact.sigma, exact.pruned_count)
        );
    }
}
