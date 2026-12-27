//! Segmented and single-index search drivers over a map spec and tie order.

use super::certify::{SearchCertificate, StreamingPartition, TieOrder};
use super::finish::FINISH_PAR_MIN_DOCS;
use super::metric::{MapBounds, MapSpec};
use super::query::PreparedQuery;
use super::scan::{
    ScanMask, Seg, batch_split_min_docs, batch_split_min_work, clustered_rule, scan_par_min_docs,
};
use super::{SearchResult, VerifiedIndex};
use crate::simd::SimdTier;
use crate::threads::{INLINE, Threads, fan_out};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, ParallelIterator, ParallelSlice,
};

/// One part of a segmented search: an index, its candidates, its map spec, and the global doc
/// of its local doc 0. Parts are in ascending `doc_base` order with disjoint doc ranges, all of
/// one padded dimension.
pub(crate) struct Segment<'a, S> {
    pub(crate) index: &'a VerifiedIndex,
    pub(crate) mask: ScanMask<'a>,
    pub(crate) spec: &'a S,
    pub(crate) doc_base: usize,
}

/// Bounds shared by every part, and each part's candidate count and scan offset.
fn seg_layout<S>(parts: &[Segment<'_, S>]) -> (MapBounds, usize, Vec<usize>) {
    debug_assert!(parts.windows(2).all(|w| {
        w[0].index.padded_dim == w[1].index.padded_dim
            && w[0].doc_base + w[0].index.n_docs <= w[1].doc_base
    }));
    let mut bounds = parts[0].index.map_bounds();
    let mut m = 0usize;
    let mut pos_bases = Vec::with_capacity(parts.len());
    let mut pos = 0usize;
    for p in parts {
        bounds = bounds.union(p.index.map_bounds());
        m += p.mask.candidate_count(p.index.n_docs);
        pos_bases.push(pos);
        pos += p.index.n_docs;
    }
    (bounds, m, pos_bases)
}

fn empty_result(k: usize, m: usize) -> SearchResult {
    SearchResult {
        indices: Vec::new(),
        raw_scores_i64: Vec::new(),
        cert: SearchCertificate::empty(k, m),
    }
}

/// Top-`k` over the union of `parts` (non-empty): one query preparation, one
/// Stage-1 scan of every part (largest first is the caller's order) into one partition with one
/// shared cutoff, one finish. Identical in indices and scores to one index holding every part's
/// docs at their global doc ids, under the same spec and tie order.
pub(crate) fn search_segments<S: MapSpec, T: TieOrder>(
    parts: &[Segment<'_, S>],
    q_padded: &[i16],
    n_q: u64,
    k: usize,
    threads: Threads,
    tie: &T,
) -> SearchResult {
    let (bounds, m, pos_bases) = seg_layout(parts);
    if m == 0 || k == 0 {
        return empty_result(k, m);
    }
    let eff_k = k.min(m);
    let prepared = parts[0].index.prepare_query(q_padded);
    let tier = SimdTier::detect();
    let maps: Vec<S::Map> = parts
        .iter()
        .map(|p| p.spec.build(bounds, &prepared, n_q))
        .collect();
    let segs: Vec<Seg<'_, S::Map>> = parts
        .iter()
        .zip(&maps)
        .zip(&pos_bases)
        .map(|((p, map), &pos_base)| Seg {
            index: p.index,
            mask: p.mask,
            maps: std::slice::from_ref(map),
            pos_base,
            doc_base: p.doc_base,
        })
        .collect();
    let part = VerifiedIndex::scan_segments(&segs, &prepared, tier, eff_k, m, threads);
    VerifiedIndex::finish_segments(q_padded, &prepared, &segs, 0, eff_k, m, part, tie)
}

/// Batched [`search_segments`]: each result is identical to `search_segments` on that query.
pub(crate) fn search_segments_batch<S: MapSpec, T: TieOrder>(
    parts: &[Segment<'_, S>],
    queries: &[&[i16]],
    n_q: &[u64],
    k: usize,
    threads: Threads,
    tie: &T,
) -> Vec<SearchResult> {
    debug_assert!(queries.iter().all(|q| q.len() == parts[0].index.padded_dim));
    debug_assert_eq!(queries.len(), n_q.len());
    let (bounds, m, pos_bases) = seg_layout(parts);
    let single = |q: &[i16], n: u64| {
        if let [p] = parts {
            p.index
                .search_padded_mapped(q, n, p.mask, k, threads, p.spec, tie)
        } else {
            search_segments(parts, q, n, k, threads, tie)
        }
    };
    if m == 0 || k == 0 || queries.len() <= 1 {
        // Nothing to share: single-query searches, which the batch must match exactly anyway.
        return queries
            .iter()
            .zip(n_q)
            .map(|(q, &n)| single(q, n))
            .collect();
    }
    // Below `SCAN_PAR_MIN_DOCS` the scan runs inline for small `m`. Clustered filters use
    // zero-merge query fan-out; non-clustered filters fan out over `MAX_BATCH_Q`-aligned query
    // strips only when `m < BATCH_SPLIT_MIN_DOCS` or the strips use more than half the `n`
    // workers, otherwise falling through to `scan_chunk_size_batch` (`m`-split).
    let scan_len: usize = parts.iter().map(|p| p.mask.scan_len(p.index.n_docs)).sum();
    if scan_len < scan_par_min_docs()
        && m * queries.len() >= batch_split_min_work()
        && let Some(n) = fan_out(threads)
    {
        let clustered_filter = match parts {
            [p] if clustered_rule() != 0 => match p.mask {
                ScanMask::Bitmap {
                    bitmap,
                    base,
                    count,
                } => {
                    count >= 16 && {
                        let lo = base as u32;
                        let hi = (base + p.index.n_docs) as u32;
                        let mut it = bitmap.range(lo..hi);
                        it.next()
                            .zip(it.next_back())
                            .is_some_and(|(first, last)| ((last - first) as usize) < count * 4)
                    }
                }
                ScanMask::All | ScanMask::DeadMask { .. } => false,
            },
            _ => false,
        };
        let mut chunk = queries.len().div_ceil(n);
        if !clustered_filter {
            chunk = chunk.next_multiple_of(crate::simd::rows::MAX_BATCH_Q);
        }
        let use_query_fanout = chunk < queries.len()
            && (clustered_filter
                || m < batch_split_min_docs()
                || queries.len().div_ceil(chunk) * 2 > n);
        if use_query_fanout {
            let parts_out: Vec<Vec<SearchResult>> = queries
                .par_chunks(chunk)
                .zip(n_q.par_chunks(chunk))
                .map(|(qs, ns)| search_segments_batch(parts, qs, ns, k, INLINE, tie))
                .collect();
            return parts_out.into_iter().flatten().collect();
        }
    }
    let eff_k = k.min(m);
    let tier = SimdTier::detect();
    let prepared: Vec<PreparedQuery> = queries
        .iter()
        .map(|q| parts[0].index.prepare_query(q))
        .collect();
    let maps: Vec<Vec<S::Map>> = parts
        .iter()
        .map(|p| {
            prepared
                .iter()
                .zip(n_q)
                .map(|(pq, &n)| p.spec.build(bounds, pq, n))
                .collect()
        })
        .collect();
    let segs: Vec<Seg<'_, S::Map>> = parts
        .iter()
        .zip(&maps)
        .zip(&pos_bases)
        .map(|((p, maps), &pos_base)| Seg {
            index: p.index,
            mask: p.mask,
            maps,
            pos_base,
            doc_base: p.doc_base,
        })
        .collect();
    let parts_scanned =
        VerifiedIndex::scan_segments_batch(&segs, &prepared, tier, eff_k, m, threads);
    let finish = |(i, part): (usize, StreamingPartition)| {
        VerifiedIndex::finish_segments(queries[i], &prepared[i], &segs, i, eff_k, m, part, tie)
    };
    // Finishing a query over a handful of candidates takes microseconds: below
    // `FINISH_PAR_MIN_DOCS` a rayon fan-out costs more than it saves (0.6-0.7x at m = 107, 5T).
    let workers = (m >= FINISH_PAR_MIN_DOCS)
        .then(|| fan_out(threads))
        .flatten();
    if let Some(n) = workers {
        // At most `n` pieces, so at most `n` threads.
        let min_len = parts_scanned.len().div_ceil(n);
        parts_scanned
            .into_par_iter()
            .enumerate()
            .with_min_len(min_len)
            .map(finish)
            .collect()
    } else {
        parts_scanned.into_iter().enumerate().map(finish).collect()
    }
}

impl VerifiedIndex {
    /// Pre-padded search under a [`MapSpec`] (`n_q`: the query's Q20.20 norm); `mask` must be
    /// pre-validated.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_padded_mapped<S: MapSpec, T: TieOrder>(
        &self,
        q_padded: &[i16],
        n_q: u64,
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        spec: &S,
        tie: &T,
    ) -> SearchResult {
        debug_assert_eq!(q_padded.len(), self.padded_dim);
        let m = mask.candidate_count(self.n_docs);
        if m == 0 || k == 0 {
            return empty_result(k, m);
        }
        let eff_k = k.min(m);
        let prepared = self.prepare_query(q_padded);
        let tier = SimdTier::detect();
        let map = spec.build(self.map_bounds(), &prepared, n_q);
        let segs = [Seg {
            index: self,
            mask,
            maps: std::slice::from_ref(&map),
            pos_base: 0,
            doc_base: 0,
        }];
        let part = Self::scan_segments(&segs, &prepared, tier, eff_k, m, threads);
        Self::finish_segments(q_padded, &prepared, &segs, 0, eff_k, m, part, tie)
    }

    /// Batch search under a [`MapSpec`] (`n_q[i]`: query `i`'s Q20.20 norm). Each result is
    /// identical to the single-query search of that query under the same spec.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_batch_mapped<S: MapSpec, T: TieOrder>(
        &self,
        queries: &[&[i16]],
        n_q: &[u64],
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        spec: &S,
        tie: &T,
    ) -> Vec<SearchResult> {
        let part = [Segment {
            index: self,
            mask,
            spec,
            doc_base: 0,
        }];
        search_segments_batch(&part, queries, n_q, k, threads, tie)
    }
}

#[cfg(test)]
mod tests {
    use super::super::certify::{BySlot, StreamingTopK};
    use super::super::metric::ScoreMap;
    use super::*;
    use crate::threads::ThreadBudget;
    use std::collections::HashSet;
    use std::num::NonZeroUsize;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::thread::{self, ThreadId};
    use std::time::Duration;

    /// Which threads work in one phase of a search, and the most that did at once.
    #[derive(Default)]
    struct Load {
        now: AtomicUsize,
        peak: AtomicUsize,
        seen: Mutex<HashSet<ThreadId>>,
    }

    impl Load {
        /// Work long enough for every other free thread to take a piece meanwhile.
        fn work(&self, time: Duration) {
            self.peak
                .fetch_max(self.now.fetch_add(1, SeqCst) + 1, SeqCst);
            self.seen.lock().unwrap().insert(thread::current().id());
            thread::sleep(time);
            self.now.fetch_sub(1, SeqCst);
        }
    }

    /// The dot product, with the threads of the scan and of the finish step recorded.
    #[derive(Clone, Copy)]
    struct Recorded<'a> {
        scan: &'a Load,
        finish: &'a Load,
    }

    impl ScoreMap for Recorded<'_> {
        const IDENTITY: bool = false;
        fn push_tiles(
            &self,
            _acc: &mut StreamingTopK,
            _pos0: usize,
            _doc0: usize,
            _dead: Option<&[bool]>,
            _vals: &[i64],
            _top: impl Fn(usize) -> i64,
            _e_max: i64,
            _errs_of: impl Fn(usize, &mut [u64]),
        ) {
            unreachable!("Recorded has TILE_REJECT = false")
        }
        fn stage(&self, _doc: usize, v: i64, e: u64) -> (i64, u64) {
            (v, e)
        }
        fn exact(&self, _doc: usize, dot: i64) -> i128 {
            self.finish.work(Duration::from_millis(1));
            dot.into()
        }
        fn push_range(
            &self,
            acc: &mut StreamingTopK,
            pos_of: impl Fn(usize) -> usize,
            _doc_of: impl Fn(usize) -> usize,
            buf: &[(i64, u64)],
        ) {
            self.scan.work(Duration::from_micros(50));
            for (j, &(v, e)) in buf.iter().enumerate() {
                acc.push(pos_of(j), v, e);
            }
        }
    }

    impl<'a> MapSpec for Recorded<'a> {
        type Map = Recorded<'a>;
        fn build(&self, _: MapBounds, _: &PreparedQuery, _: u64) -> Self {
            *self
        }
    }

    /// Search `nq` queries over parts of `lens` rows on a pool of 8 threads with the cap `cap`:
    /// the scan's load and the finish step's.
    fn load(lens: &[usize], nq: usize, cap: usize) -> [Load; 2] {
        let index = |(i, &n): (usize, &usize)| {
            let mut rows = vec![1i16; 4 * n];
            if i == 0 {
                rows[..4].fill(1000); // the only hit of every query
            }
            VerifiedIndex::from_i16_in_memory(4, rows).unwrap()
        };
        let indexes: Vec<_> = lens.iter().enumerate().map(index).collect();
        let [scan, finish] = [Load::default(), Load::default()];
        let spec = Recorded {
            scan: &scan,
            finish: &finish,
        };
        let mut doc_base = 0;
        let parts: Vec<_> = indexes
            .iter()
            .map(|index| {
                doc_base += index.n_docs;
                Segment {
                    index,
                    mask: ScanMask::All,
                    spec: &spec,
                    doc_base: doc_base - index.n_docs,
                }
            })
            .collect();
        let q = vec![1000i16; indexes[0].padded_dim];
        let budget = ThreadBudget::new(NonZeroUsize::new(8)).unwrap();
        let found = budget.run(NonZeroUsize::new(cap), |t| {
            if nq == 1 {
                return vec![search_segments(&parts, &q, 0, 1, t, &BySlot)];
            }
            search_segments_batch(&parts, &vec![&q[..]; nq], &vec![0; nq], 1, t, &BySlot)
        });
        assert_eq!(found.len(), nq);
        assert!(found.iter().all(|r| r.indices == [0]));
        [scan, finish]
    }

    const LAYOUTS: [&[usize]; 4] = [
        &[40_000],
        &[20_000, 20_000],
        &[30_000, 5000, 5000],
        &[5000; 8],
    ];

    #[test]
    fn a_scan_of_many_parts_keeps_to_its_thread_cap() {
        for lens in LAYOUTS {
            for cap in [2, 3, 7] {
                let [scan, _] = load(lens, 1, cap);
                let peak = scan.peak.into_inner();
                assert!(peak <= cap, "{peak} threads for {cap}, parts {lens:?}");
            }
        }
    }

    #[test]
    fn a_batch_keeps_to_its_thread_cap_in_the_scan_and_the_finish_step() {
        // The last layout is below `SCAN_PAR_MIN_DOCS`, where only batches are split.
        for lens in LAYOUTS.into_iter().chain([&[700; 8][..]]) {
            for cap in [2, 3] {
                for (step, load) in ["scan", "finish"].iter().zip(load(lens, 8, cap)) {
                    let peak = load.peak.into_inner();
                    assert!(
                        peak <= cap,
                        "{step}: {peak} threads for {cap}, parts {lens:?}"
                    );
                }
            }
        }
    }

    /// Also when the store has a pool.
    #[test]
    fn an_inline_search_runs_on_the_calling_thread() {
        for nq in [1, 8] {
            for load in load(&[5000; 3], nq, 1) {
                let seen = load.seen.into_inner().unwrap();
                assert_eq!(seen, HashSet::from([thread::current().id()]));
            }
        }
    }
}
