//! Maximal-marginal-relevance re-rank.

use super::finish::dot_score;
use crate::simd::dot_i16_i16;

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
