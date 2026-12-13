"""Kill test (step 3 of the sparse plan): exact linear hybrid `w·cos + (1-w)·sparse/C`.

The dense side is modelled by INT8 block-32 intervals `est ± |q|·|d - dq|` (the model of
`kill_lowrank_projection.py`). The sparse side is exact, so the combined interval is the dense
one scaled by `w` and shifted by `(1-w)·sparse/C`. Survivors are the docs whose upper bound
reaches the k-th best lower bound, which is what the engine would read exactly. `C` is a
fixed per-corpus constant (the median top-1 sparse score), the kind of weight a caller tunes once.

Reports, per weight: mean survivors, and nDCG@10 of the exact linear hybrid next to RRF
(dense top-50 + sparse top-50, k=60, as in `bench_sparse_hybrid.py`).

Gate: survivors at most 3x the dense-only count at every weight, and a linear weight that
beats RRF nDCG@10 on both corpora.

Usage (repo root):
  python bench/kill_linear_hybrid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_sparse_hybrid import CACHE, H, K, load_qrels, ndcg10, rows_of, rrf  # noqa: E402
from kill_lowrank_projection import quant  # noqa: E402

WEIGHTS = (1.0, 0.9, 0.7, 0.5, 0.3, 0.1)


def sparse_scores(sp: dict, n_d: int) -> np.ndarray:
    """(n_q, n_d) float brute-force sparse scores."""
    order = np.argsort(sp["D_indices"], kind="stable")
    terms = sp["D_indices"][order]
    docs = np.repeat(np.arange(n_d), np.diff(sp["D_indptr"]))[order]
    vals = sp["D_values"][order].astype(np.float64)
    bounds = np.searchsorted(terms, np.arange(terms.max() + 2))
    n_q = len(sp["Q_indptr"]) - 1
    out = np.zeros((n_q, n_d))
    for qi in range(n_q):
        for t, w in zip(*rows_of(sp["Q_indptr"], sp["Q_indices"], sp["Q_values"], qi)):
            if t + 1 < len(bounds):
                a, b = bounds[t], bounds[t + 1]
                np.add.at(out[qi], docs[a:b], w * vals[a:b])
    return out


def top(scores: np.ndarray, n: int) -> list[int]:
    return np.lexsort((np.arange(len(scores)), -scores))[:n].tolist()


def run(ds: str) -> None:
    dense = np.load(CACHE / f"{ds}__BAAI__bge-small-en-v1.5.npz")
    sp = dict(np.load(CACHE / f"{ds}__splade.npz"))
    D = dense["D_fp32"].astype(np.float64)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q = dense["Q_fp32"].astype(np.float64)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    n_d = len(D)
    qrels = load_qrels(CACHE / ds / "qrels" / "test.tsv")
    dq, r = quant(D, 8)
    S = sparse_scores(sp, n_d)
    C = float(np.median(S.max(1)))
    print(f"\n{ds}: n={n_d} queries={len(Q)} C={C:.2f}")

    rrf_preds = []
    for qi in range(len(Q)):
        rrf_preds.append(rrf([top(D @ Q[qi], H), [d for d in top(S[qi], H) if S[qi, d] > 0]], K))
    print(f"  RRF                         nDCG@10 {ndcg10(rrf_preds, dense['doc_ids'], dense['query_ids'], qrels):.4f}")

    for w in WEIGHTS:
        surv, preds = [], []
        for qi in range(len(Q)):
            off = (1 - w) * S[qi] / C
            est = w * (dq @ Q[qi]) + off
            rad = w * r
            lb, ub = est - rad, est + rad
            tau = np.partition(lb, n_d - K)[n_d - K]
            surv.append(int((ub >= tau).sum()))
            preds.append(top(w * (D @ Q[qi]) + off, K))
        nd = ndcg10(preds, dense["doc_ids"], dense["query_ids"], qrels)
        print(
            f"  w={w:.1f}  survivors mean {np.mean(surv):7.1f}  p95 {np.percentile(surv, 95):7.1f}"
            f"  max {max(surv):6d}   nDCG@10 {nd:.4f}"
        )


def main() -> None:
    for ds in ("scifact", "fiqa"):
        run(ds)


if __name__ == "__main__":
    main()
