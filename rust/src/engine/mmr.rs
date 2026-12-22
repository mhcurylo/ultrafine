//! Maximal-marginal-relevance search and re-rank.

use super::certify::{BySlot, TieOrder};
use super::finish::dot_score;
use super::metric::Identity;
use super::scan::ScanMask;
use super::{SearchResult, VerifiedIndex};
use crate::error::{Result, UltrafineError};
use crate::simd::dot_i16_i16;
use crate::threads::Threads;

/// Maximal-marginal-relevance re-rank of candidates in score order. `dots` holds their exact
/// query dots, `row(i)` is the padded exact row of candidate `i`. Returns the positions of the
/// `min(k, dots.len())` selected candidates in selection order. `lambda_mult` must be in `[0, 1]`.
pub(crate) fn mmr_select(
    dots: &[i64],
    k: usize,
    lambda_mult: f32,
    row: impl FnMut(usize) -> Vec<i16>,
) -> Vec<usize> {
    let m = dots.len();
    let out_k = k.min(m);
    if out_k == 0 {
        return Vec::new();
    }
    let cand_vecs: Vec<Vec<i16>> = (0..m).map(row).collect();
    let cand_norms: Vec<f64> = cand_vecs
        .iter()
        .map(|v| (dot_i16_i16(v, v) as f64).sqrt())
        .collect();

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
            let q_sim = dot_score(dots[pos]) as f64;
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
    selected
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
        let q_padded = self.pad_float_query(query_f32)?;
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
        let q_padded = self.pad_float_query(query_f64)?;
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
        let selected = mmr_select(&base_res.raw_scores_i64, k, lambda_mult, |pos| {
            self.exact
                .doc_slice(base_res.indices[pos], self.padded_dim, &mut scratch)
                .to_vec()
        });
        Ok(SearchResult {
            indices: selected.iter().map(|&p| base_res.indices[p]).collect(),
            scores: selected.iter().map(|&p| base_res.scores[p]).collect(),
            raw_scores_i64: selected
                .iter()
                .map(|&p| base_res.raw_scores_i64[p])
                .collect(),
            cert: base_res.cert.for_mmr(selected.len()),
        })
    }
}
