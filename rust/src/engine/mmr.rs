//! Maximal-marginal-relevance search and re-rank.

use super::certify::{BySlot, SearchCertificate, TieOrder};
use super::metric::Identity;
use super::scan::ScanMask;
use super::{SearchResult, VerifiedIndex};
use crate::error::{Result, UltrafineError};
use crate::simd::dot_i16_i16;
use crate::threads::Threads;

/// Maximal-marginal-relevance re-rank of `base_res` (candidates in score order) to `k` hits;
/// `row(i)` is the padded exact row of hit index `i`. `lambda_mult` must be in `[0, 1]`.
pub(crate) fn mmr_select(
    base_res: SearchResult,
    k: usize,
    lambda_mult: f32,
    mut row: impl FnMut(usize) -> Vec<i16>,
) -> SearchResult {
    if k == 0 || base_res.indices.is_empty() {
        return SearchResult {
            indices: Vec::new(),
            scores: Vec::new(),
            raw_scores_i64: Vec::new(),
            cert: SearchCertificate {
                k: 0,
                ties_beyond_k: 0,
                ..base_res.cert
            },
        };
    }

    let m = base_res.indices.len();
    let out_k = k.min(m);
    let mut cand_vecs: Vec<Vec<i16>> = Vec::with_capacity(m);
    let mut cand_norms: Vec<f64> = Vec::with_capacity(m);
    for &idx in &base_res.indices {
        let v = row(idx);
        let norm_sq = dot_i16_i16(&v, &v) as f64;
        cand_norms.push(norm_sq.sqrt());
        cand_vecs.push(v);
    }

    let lam = lambda_mult as f64;
    let mut selected: Vec<usize> = Vec::with_capacity(out_k);
    let mut used = vec![false; m];
    selected.push(0);
    used[0] = true;

    let mut max_sim_to_sel = vec![f64::NEG_INFINITY; m];
    while selected.len() < out_k {
        let last_sel = *selected.last().unwrap();
        let mut best_pos: Option<usize> = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for pos in 0..m {
            if used[pos] {
                continue;
            }
            let denom = cand_norms[pos] * cand_norms[last_sel];
            let sim_last = if denom == 0.0 {
                0.0
            } else {
                (dot_i16_i16(&cand_vecs[pos], &cand_vecs[last_sel]) as f64) / denom
            };
            if sim_last > max_sim_to_sel[pos] {
                max_sim_to_sel[pos] = sim_last;
            }
            let q_sim = base_res.scores[pos] as f64;
            let mmr = lam * q_sim - (1.0 - lam) * max_sim_to_sel[pos];
            if best_pos.is_none() || mmr > best_mmr {
                best_mmr = mmr;
                best_pos = Some(pos);
            }
        }
        let p = best_pos.expect("unselected MMR candidate must exist");
        used[p] = true;
        selected.push(p);
    }

    let mut indices = Vec::with_capacity(out_k);
    let mut scores = Vec::with_capacity(out_k);
    let mut raw_scores_i64 = Vec::with_capacity(out_k);
    for &pos in &selected {
        indices.push(base_res.indices[pos]);
        scores.push(base_res.scores[pos]);
        raw_scores_i64.push(base_res.raw_scores_i64[pos]);
    }

    SearchResult {
        indices,
        scores,
        raw_scores_i64,
        cert: SearchCertificate {
            k: out_k,
            // MMR re-ranks with its own `k` and has no score cut.
            ties_beyond_k: 0,
            ..base_res.cert
        },
    }
}

impl VerifiedIndex {
    /// Maximal Marginal Relevance (MMR) search over `fetch_k` exact `i16`-rescored candidates.
    ///
    /// # Errors
    /// As [`Self::search_filtered_f32`]; `InvalidParameter` for `lambda_mult` outside `[0, 1]`.
    pub fn search_mmr_f32(
        &self,
        query_f32: &[f32],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f32_query(query_f32)?;
        if let Some(ids) = allowed_ids {
            self.validate_allowed_ids(ids)?;
        }
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            fetch_k,
            lambda_mult,
            threads,
            &BySlot,
        )
    }

    /// MMR search from `f64` query vector.
    ///
    /// # Errors
    /// As [`Self::search_mmr_f32`].
    pub fn search_mmr_f64(
        &self,
        query_f64: &[f64],
        allowed_ids: Option<&[usize]>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
    ) -> Result<SearchResult> {
        let q_padded = self.pad_f64_query(query_f64)?;
        if let Some(ids) = allowed_ids {
            self.validate_allowed_ids(ids)?;
        }
        self.search_mmr_padded_i16(
            &q_padded,
            allowed_ids.map_or(ScanMask::All, ScanMask::Slots),
            k,
            fetch_k,
            lambda_mult,
            threads,
            &BySlot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_mmr_padded_i16<T: TieOrder>(
        &self,
        q_padded: &[i16],
        mask: ScanMask<'_>,
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        threads: Threads,
        tie: &T,
    ) -> Result<SearchResult> {
        if !lambda_mult.is_finite() || !(0.0..=1.0).contains(&lambda_mult) {
            return Err(UltrafineError::InvalidParameter(format!(
                "lambda_mult must be in [0.0, 1.0], got {lambda_mult}"
            )));
        }
        let eff_fetch = fetch_k.max(k);
        let base_res = self
            .search_indexed_i16_timed(q_padded, mask, eff_fetch, threads, None, &Identity, 0, tie);
        let mut scratch = vec![0i16; self.padded_dim];
        Ok(mmr_select(base_res, k, lambda_mult, |idx| {
            self.exact
                .doc_slice(idx, self.padded_dim, &mut scratch)
                .to_vec()
        }))
    }
}
