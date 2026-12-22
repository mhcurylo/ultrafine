//! Store search: ranked-hit types, tie handling and the `StoreInner` search path.

use super::inner::StoreInner;
use super::types::{Scope, SearchOptions, StoreSearchHit, StoreSearchResult};
use super::vectors::{VectorPart, Vectors};
use crate::engine::{Identity, IntMapSpec, ScanMask, SearchCertificate, TieOrder};
use crate::error::Result;
use crate::filter::FilterExpr;
use crate::filter::index::{EvalPlan, FieldIndexType};
use crate::record_id::RecordId;
use crate::threads::Threads;
use crate::threshold;
use crate::types::{Metric, S_REF, TiePolicy};
use crate::util::bitset::ChunkedBitset;
use crate::util::cow_vec::ChunkedVec;
use roaring::RoaringBitmap;
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct RankedHit {
    pub(super) slot: usize,
    pub(super) id: RecordId,
    pub(super) doc_id: Option<String>,
    pub(super) score: f64,
    pub(super) raw_score: f64,
    /// The exact integer behind `score` / `raw_score` (`score_threshold` compares this).
    pub(super) exact: ExactScore,
}

/// What a presented score is a rounding of. Equal values are an exact tie.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExactScore {
    /// Cosine: the exact `INT16`-ref dot `D` (value `D / S_REF^2`; `0` for a zero vector).
    Cosine(i64),
    /// Dot: `P = N_q N_d D`, score `P / (S_REF^2 2^40)`.
    Dot(i128),
    /// L2: `num = S_REF^2 2^40 dist^2 >= 0`.
    L2(u128),
}

/// Cosine value `D / S_REF^2` of an exact `INT16`-ref dot, unclamped. Unit codes give
/// `|D| <= ‖c_q‖ ‖c_d‖ ≈ S_REF^2 < 2^53`, so both conversions are exact and the result is one
/// correctly rounded IEEE-754 division: distinct `D` map to distinct values, on every target.
pub(super) fn cosine_value(d: i64) -> f64 {
    d as f64 / (S_REF * S_REF) as f64
}

impl ExactScore {
    /// The exact dot of a cosine hit.
    pub(super) fn cosine_dot(self) -> i64 {
        match self {
            Self::Cosine(d) => d,
            Self::Dot(_) | Self::L2(_) => unreachable!("hit of a cosine store"),
        }
    }
}

impl RankedHit {
    /// `score >= t`; with `on_raw`, `raw_score >= t` (Cosine, Dot) or `raw_score <= t` (L2, a
    /// distance). Decided on the exact integers. A hit that fails implies that every hit ranked
    /// below it fails, which the fetch loop of [`StoreInner::ranked_in`] relies on to stop.
    pub(super) fn passes(&self, t: f64, on_raw: bool) -> bool {
        match self.exact {
            ExactScore::Cosine(d) => {
                threshold::cosine_at_least(d, t, if on_raw { -1.0 } else { 0.0 })
            }
            ExactScore::Dot(p) => threshold::dot_at_least(p, t),
            ExactScore::L2(num) if on_raw => threshold::l2_dist_at_most(num, t),
            ExactScore::L2(num) => threshold::l2_score_at_least(num, t),
        }
    }
}

pub(super) fn empty_cert(k: usize, total_docs: usize) -> SearchCertificate {
    SearchCertificate {
        k,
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

/// Store tie order: equal exact keys rank by record id, never by slot, so results do not depend
/// on insertion order, re-upserts or compaction.
/// It also carries the search's [`TiePolicy`] into Pass 2.
pub(super) struct ById<'a> {
    pub(super) ids: &'a ChunkedVec<RecordId>,
    pub(super) policy: TiePolicy,
}

impl<'a> ById<'a> {
    pub(super) fn new(ids: &'a ChunkedVec<RecordId>, policy: TiePolicy) -> Self {
        Self { ids, policy }
    }
}

impl TieOrder for ById<'_> {
    #[inline]
    fn tie_cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.ids[a].cmp(&self.ids[b])
    }

    #[inline]
    fn policy(&self) -> TiePolicy {
        self.policy
    }
}

/// Apply `policy` to an exact ranking that holds the whole `k`-th tie class: keep the
/// top `k`, then the class members the policy admits (already in id order). Returns
/// `ties_beyond_k`, the class members left out.
pub(super) fn cut_tie_class(ranked: &mut Vec<RankedHit>, k: usize, policy: TiePolicy) -> usize {
    if k == 0 || ranked.len() <= k {
        return 0;
    }
    let key_k = ranked[k - 1].exact;
    let run = ranked[k..].iter().take_while(|h| h.exact == key_k).count();
    let take = match policy {
        TiePolicy::Cut => 0,
        TiePolicy::IncludeAll => run,
        TiePolicy::IncludeUpTo(cap) => run.min(cap.saturating_sub(k)),
    };
    ranked.truncate(k + take);
    run - take
}

/// Keep the best hit of each doc id; a hit without one is always kept.
pub(super) fn dedup_ranked_by_doc_id(mut hits: Vec<RankedHit>) -> Vec<RankedHit> {
    let mut seen: HashSet<String> = HashSet::with_capacity(hits.len());
    hits.retain(|h| h.doc_id.as_ref().is_none_or(|d| seen.insert(d.clone())));
    hits
}

/// Resolved search candidates: full scan, live-masked scan, or an explicit slot list.
pub(super) enum OwnedCandidates {
    All,
    DeadMask {
        expired: Option<RoaringBitmap>,
        visible_count: usize,
    },
    Slots(Vec<usize>),
}

impl OwnedCandidates {
    pub(super) fn as_mask<'a>(&'a self, tombstones: &'a ChunkedBitset) -> ScanMask<'a> {
        match self {
            Self::All => ScanMask::All,
            Self::DeadMask {
                expired,
                visible_count,
            } => ScanMask::DeadMask {
                tombstones,
                base: 0,
                expired: expired.as_ref(),
                visible_count: *visible_count,
            },
            Self::Slots(slots) => ScanMask::Slots(slots),
        }
    }

    pub(super) fn len(&self, total_slots: usize) -> usize {
        match self {
            Self::All => total_slots,
            Self::DeadMask { visible_count, .. } => *visible_count,
            Self::Slots(slots) => slots.len(),
        }
    }
}

/// The integer Dot (`L2 = false`) / L2 map spec over one part's records; `max_norm_q20` bounds
/// `N_d` over the whole store, so every part gets the same shift.
pub(super) fn int_spec<const L2: bool>(p: &VectorPart, max_norm_q20: u64) -> IntMapSpec<'_, L2> {
    IntMapSpec {
        recs: &p.recs,
        max_norm_q20,
    }
}

pub(super) struct FetchPlan {
    needs_dedup: bool,
    post_filters: bool,
    policy: TiePolicy,
    initial_fetch: usize,
}

impl StoreInner {
    /// Create and fill the payload index `field` of `kind` over every live slot.
    pub(super) fn build_payload_index(&mut self, field: &str, kind: FieldIndexType) -> Result<()> {
        let meta = Arc::make_mut(&mut self.meta_index).create_empty_field(field.to_string(), kind);
        for slot in meta.live_slots_vec() {
            self.payloads
                .with_value(slot, |p| meta.index_slot_for_field(field, slot, p))?;
        }
        Ok(())
    }

    /// Index every key `expr` uses that has no payload index ([`MetaLayers::missing_indexes`]).
    pub(super) fn build_missing_indexes(&mut self, expr: &FilterExpr) -> Result<()> {
        for (field, kind) in self.meta_index.missing_indexes(expr) {
            self.build_payload_index(&field, kind)?;
        }
        Ok(())
    }

    pub(super) fn eval_filter_bitmap(
        &self,
        expr: &FilterExpr,
        scope: Option<&RoaringBitmap>,
    ) -> Result<RoaringBitmap> {
        let EvalPlan {
            mut definite,
            mut uncertain,
        } = self.meta_index.evaluate(expr);
        if let Some(mask) = scope {
            definite &= mask;
            uncertain &= mask;
        }
        for slot_u32 in uncertain {
            if self
                .payloads
                .with_value(slot_u32 as usize, |p| expr.matches(p))?
            {
                definite.insert(slot_u32);
            }
        }
        Ok(definite)
    }

    /// Candidate slots for a search: when unfiltered and `>= 50%` of slots are visible, keep the
    /// scan on the contiguous masked tile path (`OwnedCandidates::DeadMask`) with zero slot-list
    /// allocation; otherwise return sorted live, unexpired slot indices.
    pub(super) fn scan_candidates(&self, scope: Scope<'_>) -> Result<OwnedCandidates> {
        let expired = self.expired_now();
        if scope.filter.is_none() && scope.allowed_ids.is_none() && scope.allowed_doc_ids.is_none()
        {
            let n = self.tombstones.len();
            let visible_count = self.live_count - expired.as_ref().map_or(0, |b| b.len() as usize);
            if visible_count == n {
                return Ok(OwnedCandidates::All);
            }
            if visible_count > 0 && visible_count * 2 >= n {
                return Ok(OwnedCandidates::DeadMask {
                    expired,
                    visible_count,
                });
            }
            let mut slots = self.meta_index.live_slots_vec();
            if let Some(exp) = expired {
                slots.retain(|&s| !exp.contains(s as u32));
            }
            return Ok(OwnedCandidates::Slots(slots));
        }

        let mut id_scope: Option<RoaringBitmap> = None;
        if let Some(ids) = scope.allowed_ids {
            let mut bm = RoaringBitmap::new();
            for &id in ids {
                if let Some(slot) = self.slot_of(id) {
                    bm.insert(slot as u32);
                }
            }
            id_scope = Some(bm);
        }
        if let Some(doc_ids) = scope.allowed_doc_ids {
            let mut bm = RoaringBitmap::new();
            for doc_id in doc_ids {
                bm.extend(self.doc_slots_of(doc_id));
            }
            id_scope = Some(match id_scope {
                Some(prev) => prev & bm,
                None => bm,
            });
        }

        let mut matching = if let Some(expr) = scope.filter {
            self.eval_filter_bitmap(expr, id_scope.as_ref())?
        } else {
            id_scope.expect("filter or id scope must be set")
        };
        if let Some(exp) = expired {
            matching -= exp;
        }
        Ok(OwnedCandidates::Slots(
            matching.iter().map(|s| s as usize).collect(),
        ))
    }

    pub(super) fn search_padded(
        &self,
        q_padded: &[i16],
        n_q: u64,
        opts: &SearchOptions,
        threads: Threads,
    ) -> Result<StoreSearchResult> {
        let cands = self.scan_candidates(opts.scope())?;
        self.search_padded_in(
            q_padded,
            n_q,
            opts,
            threads,
            cands.as_mask(&self.tombstones),
            None,
        )
    }

    /// Resolve post-filtering and the engine fetch policy/size for a query.
    ///
    /// When `dedup_by_doc_id` is set and no `doc_id` has two live slots, dedup is the identity, so we bypass `4×k` overfetch and
    /// `IncludeAll` expansion for dedup. `score_threshold` still uses `IncludeAll` so the fetch
    /// stays key-closed down to its last key and holds the whole `k`-th tie class.
    pub(super) fn fetch_plan(
        &self,
        opts: &SearchOptions,
        k: usize,
        policy: TiePolicy,
        total_candidates: usize,
    ) -> FetchPlan {
        let needs_dedup = opts.dedup_by_doc_id && !self.ids.doc_ids_unique();
        let post_filters = needs_dedup || opts.score_threshold.is_some();
        let policy = if post_filters {
            TiePolicy::IncludeAll
        } else {
            policy
        };
        let initial_fetch = if post_filters {
            (k.saturating_mul(4))
                .min(total_candidates)
                .max(k.min(total_candidates))
        } else {
            k.min(total_candidates)
        };
        FetchPlan {
            needs_dedup,
            post_filters,
            policy,
            initial_fetch,
        }
    }

    /// [`Self::search_padded`] over pre-resolved candidate `mask`. `first`, when given, is the
    /// `run_metric_topk` result for `fetch_plan.initial_fetch` (computed by a shared batch scan).
    pub(super) fn search_padded_in(
        &self,
        q_padded: &[i16],
        n_q: u64,
        opts: &SearchOptions,
        threads: Threads,
        mask: ScanMask<'_>,
        first: Option<(Vec<RankedHit>, SearchCertificate)>,
    ) -> Result<StoreSearchResult> {
        let policy = opts.tie_policy()?;
        let (ranked, cert) =
            self.ranked_in(q_padded, n_q, opts, opts.k, policy, threads, mask, first);
        Ok(StoreSearchResult {
            hits: self.read_hits(ranked)?,
            cert,
        })
    }

    /// Read the payloads of `ranked`.
    pub(super) fn read_hits(&self, ranked: Vec<RankedHit>) -> Result<Vec<StoreSearchHit>> {
        let mut hits = Vec::with_capacity(ranked.len());
        for r in ranked {
            let payload = self.payloads.read_value(r.slot)?;
            hits.push(StoreSearchHit {
                id: r.id,
                doc_id: r.doc_id,
                score: r.score,
                raw_score: r.raw_score,
                payload,
            });
        }
        Ok(hits)
    }

    /// The top `k` of `mask` under `policy`, after the `score_threshold` and `dedup_by_doc_id` of
    /// `opts`. The `k` and tie options of `opts` are not read. `first` as in
    /// [`Self::search_padded_in`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ranked_in(
        &self,
        q_padded: &[i16],
        n_q: u64,
        opts: &SearchOptions,
        k: usize,
        policy: TiePolicy,
        threads: Threads,
        mask: ScanMask<'_>,
        mut first: Option<(Vec<RankedHit>, SearchCertificate)>,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let vectors = self
            .vectors
            .as_ref()
            .expect("vectors initialized when dim is set");
        let total_candidates = mask.candidate_count(vectors.len());
        if total_candidates == 0 || k == 0 {
            return (Vec::new(), empty_cert(k, total_candidates));
        }

        let plan = self.fetch_plan(opts, k, policy, total_candidates);
        let mut target_fetch = plan.initial_fetch;

        loop {
            let (raw_hits, mut cert) = first.take().unwrap_or_else(|| {
                self.run_metric_topk(
                    vectors,
                    q_padded,
                    n_q,
                    mask,
                    target_fetch,
                    threads,
                    plan.policy,
                )
            });

            let lowest_below_thresh = opts.score_threshold.is_some_and(|t| {
                raw_hits
                    .last()
                    .is_some_and(|h| !h.passes(t, opts.threshold_on_raw))
            });

            let mut ranked = if plan.needs_dedup {
                dedup_ranked_by_doc_id(raw_hits)
            } else {
                raw_hits
            };

            if let Some(thresh) = opts.score_threshold {
                ranked.retain(|h| h.passes(thresh, opts.threshold_on_raw));
            }

            if ranked.len() >= k || target_fetch >= total_candidates || lowest_below_thresh {
                // Without post-filters the engine already applied the policy. With them the
                // fetch is key-closed, so `ranked` is exact down to its last key and holds the
                // whole `k`-th tie class: cut it here.
                if plan.post_filters {
                    cert.ties_beyond_k = cut_tie_class(&mut ranked, k, policy);
                }
                return (ranked, cert);
            }
            target_fetch = (target_fetch * 2).min(total_candidates);
        }
    }

    /// Map an engine cosine result onto store hits (ids, clamped scores).
    pub(super) fn cosine_hits(
        &self,
        n_q: u64,
        res: crate::SearchResult,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, d) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let zero = n_q == 0 || self.doc_norms_q20[slot] == 0;
            let (cos, d) = if zero {
                (0.0, 0)
            } else {
                (cosine_value(d).clamp(-1.0, 1.0), d)
            };
            hits.push(RankedHit {
                slot,
                id: self.slot_to_id[slot],
                doc_id: self.slot_to_doc_id[slot].clone(),
                score: cos.clamp(0.0, 1.0),
                raw_score: cos,
                exact: ExactScore::Cosine(d),
            });
        }
        (hits, res.cert)
    }

    /// Batch [`Self::search_padded`]: candidate slots are resolved once (one filter / TTL
    /// snapshot for the whole batch) and the first fetch of every query comes from
    /// one shared engine batch scan. Each result is identical to `search_padded` on that query.
    pub(super) fn search_batch_padded(
        &self,
        queries: &[Vec<i16>],
        q_norms: &[u64],
        opts: &SearchOptions,
        threads: Threads,
    ) -> Result<Vec<StoreSearchResult>> {
        let cands = self.scan_candidates(opts.scope())?;
        self.search_batch_padded_in(
            queries,
            q_norms,
            opts,
            threads,
            cands.as_mask(&self.tombstones),
        )
    }

    /// [`Self::search_batch_padded`] over pre-resolved candidate `mask`.
    pub(super) fn search_batch_padded_in(
        &self,
        queries: &[Vec<i16>],
        q_norms: &[u64],
        opts: &SearchOptions,
        threads: Threads,
        mask: ScanMask<'_>,
    ) -> Result<Vec<StoreSearchResult>> {
        debug_assert_eq!(queries.len(), q_norms.len());
        let vectors = self
            .vectors
            .as_ref()
            .expect("vectors initialized when dim is set");
        let total_candidates = mask.candidate_count(vectors.len());
        let plan = self.fetch_plan(opts, opts.k, opts.tie_policy()?, total_candidates);
        let tie = ById::new(&self.slot_to_id, plan.policy);
        let mut firsts: Vec<Option<(Vec<RankedHit>, SearchCertificate)>> = if queries.len() > 1
            && total_candidates > 0
            && opts.k > 0
        {
            let fetch = plan.initial_fetch;
            let max_n = self.max_norm_q20;
            let results = if self.metric == Metric::Cosine {
                let zeros = vec![0u64; queries.len()];
                vectors.search_batch(mask, |_, _| Identity, queries, &zeros, fetch, threads, &tie)
            } else if self.metric == Metric::L2 {
                let spec = |p, _| int_spec::<true>(p, max_n);
                vectors.search_batch(mask, spec, queries, q_norms, fetch, threads, &tie)
            } else {
                let spec = |p, _| int_spec::<false>(p, max_n);
                vectors.search_batch(mask, spec, queries, q_norms, fetch, threads, &tie)
            };
            results
                .into_iter()
                .zip(queries.iter().zip(q_norms))
                .map(|(res, (q, &n_q))| {
                    Some(if self.metric == Metric::Cosine {
                        self.cosine_hits(n_q, res)
                    } else {
                        self.metric_hits(q, n_q, res)
                    })
                })
                .collect()
        } else {
            std::iter::repeat_with(|| None)
                .take(queries.len())
                .collect()
        };
        queries
            .iter()
            .zip(q_norms)
            .zip(firsts.iter_mut())
            .map(|((q, &n_q), first)| {
                self.search_padded_in(q, n_q, opts, threads, mask, first.take())
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_metric_topk(
        &self,
        vectors: &Vectors,
        q_padded: &[i16],
        n_q: u64,
        mask: ScanMask<'_>,
        k: usize,
        threads: Threads,
        policy: TiePolicy,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let tie = ById::new(&self.slot_to_id, policy);
        if self.metric == Metric::Cosine {
            let res = vectors.search(mask, |_, _| Identity, q_padded, 0, k, threads, &tie);
            return self.cosine_hits(n_q, res);
        }
        let max_n = self.max_norm_q20;
        let res = if self.metric == Metric::L2 {
            let spec = |p, _| int_spec::<true>(p, max_n);
            vectors.search(mask, spec, q_padded, n_q, k, threads, &tie)
        } else {
            let spec = |p, _| int_spec::<false>(p, max_n);
            vectors.search(mask, spec, q_padded, n_q, k, threads, &tie)
        };
        self.metric_hits(q_padded, n_q, res)
    }

    /// Map an engine Dot / L2 result (already ranked by the exact integer key) onto store hits.
    /// Scores are presentations of exact integers: with `x = N u / (2^20 S_REF)`,
    /// `<x_q, x_d> = N_q N_d D / (S_REF^2 2^40)` and
    /// `||x_q - x_d||^2 = (N_q^2 U_q + N_d^2 U_d - 2 N_q N_d D) / (S_REF^2 2^40)`.
    pub(super) fn metric_hits(
        &self,
        q_padded: &[i16],
        n_q: u64,
        res: crate::SearchResult,
    ) -> (Vec<RankedHit>, SearchCertificate) {
        let denom = (S_REF as f64) * (S_REF as f64) * ((1u64 << 40) as f64);
        let nq = i128::from(n_q);
        let u_q: i128 = q_padded
            .iter()
            .map(|&x| i128::from(x) * i128::from(x))
            .sum();
        let mut hits = Vec::with_capacity(res.indices.len());
        for (slot, dot) in res.indices.into_iter().zip(res.raw_scores_i64) {
            let rec = self
                .vectors
                .as_ref()
                .expect("a hit implies vectors")
                .rec(slot);
            let nd = i128::from(rec.norm_q20);
            let cross = nq * nd * i128::from(dot);
            let (score, raw_score, exact) = if self.metric == Metric::Dot {
                let d = cross as f64 / denom;
                (d, d, ExactScore::Dot(cross))
            } else {
                // Exactly `||N_q u_q - N_d u_d||^2 >= 0`: every returned dot is exact.
                let num = (nq * nq * u_q + nd * nd * i128::from(rec.u_sq) - 2 * cross).max(0);
                let dist = (num as f64 / denom).sqrt();
                (1.0 / (1.0 + dist), dist, ExactScore::L2(num as u128))
            };
            hits.push(RankedHit {
                slot,
                id: self.slot_to_id[slot],
                doc_id: self.slot_to_doc_id[slot].clone(),
                score,
                raw_score,
                exact,
            });
        }
        (hits, res.cert)
    }
}
