//! Stages 2-3 of a search: refinement and certification of Stage-1 survivors.

use super::certify::{SearchCertificate, StreamingPartition, TieOrder, certify_topk_scores};
use super::exact::ExactReadProbe;
use super::metric::ScoreMap;
use super::query::PreparedQuery;
use super::scan::{PREFETCH_WINDOW, Seg};
use super::{SearchResult, VerifiedIndex};
use crate::types::{S_REF, TiePolicy};

/// The refinement pass runs when Stage 1 leaves more boundary docs than this.
pub(super) const STAGE15_REFINE_THRESHOLD: usize = 64;

/// Minimum candidate count for finishing a query batch (stages 2-3) across rayon workers.
pub(super) const FINISH_PAR_MIN_DOCS: usize = 4096;

/// `f32` presentation of an exact `INT16` dot: `dot / S_REF^2`.
#[inline]
pub(super) fn dot_score(dot: i64) -> f32 {
    const INV_SCALE_SQ: f64 = 1.0 / ((S_REF as f64) * (S_REF as f64));
    (dot as f64 * INV_SCALE_SQ) as f32
}

impl VerifiedIndex {
    /// Stage 1.5 (in-RAM `i16` refine) and Stage 2 (exact reads) for query `qi`'s partition over
    /// `segs` (`maps[qi]` of each). Returned indices are global docs; ties order by global doc.
    /// Lean: `searchRun` (`Guard/SearchCheck.lean`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_segments<M: ScoreMap, T: TieOrder>(
        q_padded: &[i16],
        prepared: &PreparedQuery,
        segs: &[Seg<'_, M>],
        qi: usize,
        eff_k: usize,
        m: usize,
        part: StreamingPartition,
        tie: &T,
    ) -> SearchResult {
        let padded_dim = segs[0].index.padded_dim;
        // `(segment, local doc)` of a global scan position.
        let resolve = |pos: usize| -> (usize, usize) {
            let si = segs.partition_point(|s| s.pos_base <= pos) - 1;
            (si, pos - segs[si].pos_base)
        };
        let StreamingPartition {
            mut sure_winners,
            mut boundary,
            mut tau,
            mut sigma,
            mut pruned_count,
        } = part;

        // Stage-1.5: In-RAM exact-`q_i16` refinement when Stage-1 `q_i8` leaves > 64 boundary docs.
        if boundary.len() > STAGE15_REFINE_THRESHOLD {
            let mut survivors_pos = Vec::with_capacity(sure_winners.len() + boundary.len());
            for &(pos, _) in &sure_winners {
                survivors_pos.push(pos);
            }
            survivors_pos.extend_from_slice(&boundary);

            let mut refined: Vec<(i64, u64)> = Vec::with_capacity(survivors_pos.len());
            for &pos in &survivors_pos {
                let (si, doc) = resolve(pos);
                let seg = &segs[si];
                let (v, e) = seg.index.score_doc_i16_tracked(doc, q_padded, prepared);
                refined.push(seg.maps[qi].stage(doc, v, e));
            }

            let part2 = certify_topk_scores(eff_k, &refined);
            sure_winners = part2
                .sure_winners
                .into_iter()
                .map(|ri| (survivors_pos[ri], refined[ri].0))
                .collect();
            boundary = part2
                .boundary
                .into_iter()
                .map(|ri| survivors_pos[ri])
                .collect();
            pruned_count += part2.pruned_count;
            tau = part2.tau;
            sigma = part2.sigma;
        }

        let mut exact_reads = 0usize;

        // Read every exact INT16 row (boundary and sure winners) in one ascending global doc
        // pass (segments are in doc order): monotone forward I/O for mmap readahead and tighter
        // `madvise` granule coalescing. Ranking is by `(key, tie)`, so read order cannot change
        // any result.
        let located = |pos: usize, is_winner: bool| {
            let (si, doc) = resolve(pos);
            (segs[si].doc_base + doc, si, doc, is_winner)
        };
        let mut docs_to_read: Vec<(usize, usize, usize, bool)> =
            Vec::with_capacity(boundary.len() + sure_winners.len());
        docs_to_read.extend(boundary.iter().map(|&pos| located(pos, false)));
        docs_to_read.extend(sure_winners.iter().map(|&(pos, _)| located(pos, true)));
        docs_to_read.sort_unstable_by_key(|d| d.0);

        // Page-ins are hinted a rolling window ahead of the reads so a degenerate many-survivor
        // query never issues thousands of hints up front.
        let mut hinted = 0usize;
        let mut hint_ahead = |read_idx: usize| {
            if read_idx + PREFETCH_WINDOW / 2 >= hinted && hinted < docs_to_read.len() {
                let upto = (read_idx + PREFETCH_WINDOW).min(docs_to_read.len());
                let mut run = hinted;
                while run < upto {
                    let si = docs_to_read[run].1;
                    let len = docs_to_read[run..upto]
                        .iter()
                        .take_while(|r| r.1 == si)
                        .count();
                    let exact = &segs[si].index.exact;
                    if exact.is_mmap() {
                        exact.prefetch_doc_iter(
                            docs_to_read[run..run + len].iter().map(|r| r.2),
                            padded_dim,
                        );
                    }
                    run += len;
                }
                hinted = upto;
            }
        };
        let tier = crate::simd::SimdTier::detect();
        // `(global doc, dot, key)`: ranked by the exact key, reported by the dot.
        let keyed = |gdoc: usize, si: usize, doc: usize| {
            let seg = &segs[si];
            let dot = seg
                .index
                .exact
                .dot_i16_with_tier(tier, doc, padded_dim, q_padded);
            (gdoc, dot, seg.maps[qi].exact(doc, dot))
        };
        let by_key = |a: &(usize, i64, i128), b: &(usize, i64, i128)| {
            b.2.cmp(&a.2).then_with(|| tie.tie_cmp(a.0, b.0))
        };
        let mut boundary_scored: Vec<(usize, i64, i128)> = Vec::with_capacity(boundary.len());
        let mut final_pairs: Vec<(usize, i64, i128)> = Vec::with_capacity(eff_k);
        let reads_mmap = !docs_to_read.is_empty()
            && segs.iter().any(|s| s.index.exact.is_mmap())
            && docs_to_read
                .iter()
                .any(|&(_, si, _, _)| segs[si].index.exact.is_mmap());
        let probe = ExactReadProbe::start(reads_mmap);
        for (i, &(gdoc, si, doc, is_winner)) in docs_to_read.iter().enumerate() {
            hint_ahead(i);
            if let Some(&(_, next_si, next_doc, _)) = docs_to_read.get(i + 1) {
                segs[next_si]
                    .index
                    .exact
                    .prefetch_doc_cpu(next_doc, padded_dim);
            }
            let scored = keyed(gdoc, si, doc);
            if is_winner {
                final_pairs.push(scored);
            } else {
                boundary_scored.push(scored);
            }
            exact_reads += 1;
        }
        probe.finish(segs.iter().map(|seg| &seg.index.exact));
        boundary_scored.sort_unstable_by(by_key);

        let need = eff_k.saturating_sub(sure_winners.len());
        final_pairs.extend(boundary_scored.iter().take(need).copied());
        final_pairs.sort_unstable_by(by_key);

        // The rest of the `k`-th key's tie class. A pruned doc has `k` keys strictly above
        // it and a sure winner at `key_k` makes the class fit inside the top `k` (Lean
        // `tie_class_survives` / `tie_class_complete`), so the class beyond the cut is exactly
        // the equal-key prefix of the boundary after `need`, already read and in tie order.
        let mut ties_beyond_k = 0usize;
        if eff_k > 0 && final_pairs.len() == eff_k {
            let key_k = final_pairs[eff_k - 1].2;
            let rest = boundary_scored.get(need..).unwrap_or(&[]);
            let run = rest.iter().take_while(|p| p.2 == key_k).count();
            let take = match tie.policy() {
                TiePolicy::Cut => 0,
                TiePolicy::IncludeAll => run,
                TiePolicy::IncludeUpTo(cap) => run.min(cap.saturating_sub(eff_k)),
            };
            final_pairs.extend_from_slice(&rest[..take]);
            ties_beyond_k = run - take;
        }

        let indices: Vec<usize> = final_pairs.iter().map(|&(i, _, _)| i).collect();
        let raw_scores_i64: Vec<i64> = final_pairs.iter().map(|&(_, s, _)| s).collect();

        let cert = SearchCertificate {
            k: eff_k,
            total_docs: m,
            sure_winners_count: sure_winners.len(),
            boundary_rescore_count: boundary.len(),
            exact_reads_performed: exact_reads,
            pruned_count,
            boundary_empty: boundary.is_empty(),
            tau,
            sigma,
            ties_beyond_k,
        };

        SearchResult {
            indices,
            raw_scores_i64,
            cert,
        }
    }
}
