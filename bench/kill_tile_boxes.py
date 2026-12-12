"""Kill test (roadmap step 10): can per-tile bounding boxes skip whole tiles in exact top-k?

Docs are ordered for locality (assigned to the nearest of `C` sampled centroids after a few
Lloyd steps, then grouped), cut into tiles of `T` docs, and each tile stores per-dim
`[lo_i, hi_i]`. A tile is skippable iff  sum_i max(q_i lo_i, q_i hi_i) < tau, where tau is
the true k-th best exact score (an optimistic oracle threshold: real engines know it later).

Usage (repo root): python bench/kill_tile_boxes.py arxiv768_100k dbpedia1536_100k
"""

from __future__ import annotations

import sys

import numpy as np

K = 10
N_QUERIES = 50


def main() -> None:
    rng = np.random.default_rng(0)
    for name in sys.argv[1:]:
        z = np.load(f"bench/cache/{name}.npz")
        D = z["D_fp32"].astype(np.float32)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        Q = z["Q_fp32"][:N_QUERIES].astype(np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        n = len(D)
        tau = -np.partition(-(Q @ D.T), K - 1, axis=1)[:, K - 1]
        for C in (256, 4096):
            cent = D[rng.choice(n, C, replace=False)]
            for _ in range(5):
                assign = np.argmax(D @ cent.T, axis=1)
                for c in range(C):
                    m = assign == c
                    if m.any():
                        v = D[m].sum(0)
                        cent[c] = v / np.linalg.norm(v)
            order = np.argsort(assign, kind="stable")
            Ds = D[order]
            for T in (16, 256):
                nt = n // T
                tiles = Ds[: nt * T].reshape(nt, T, -1)
                lo, hi = tiles.min(1), tiles.max(1)
                ub = np.maximum(Q[:, None, :] * lo[None], Q[:, None, :] * hi[None]).sum(2)
                skip = (ub < tau[:, None]).mean()
                print(f"{name}: C={C:<5} tile={T:<4} skippable tiles {100 * skip:6.2f}%")


if __name__ == "__main__":
    main()
