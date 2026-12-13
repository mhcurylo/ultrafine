"""Kill test (D-038): norm-sorted tiles with an early exit for L2 and dot.

Docs are sorted by norm and packed into tiles of 16. With the exact k-th threshold given
by an oracle (an upper bound on what any engine can skip):
  L2:  a tile is skippable if every doc d in it has (|q| - |d|)^2 > tau, tau = k-th best |q-d|^2.
  dot: a tile is skippable if |q| * max|d| < tau, tau = k-th best q.d.
Gate: at least 20% of tiles skippable on average.

Usage (repo root):
  python bench/kill_norm_sorted.py
"""

from __future__ import annotations

import h5py
import numpy as np

K = 10
TILE = 16
N_QUERIES = 200


def l2_skippable(D: np.ndarray, Q: np.ndarray) -> float:
    dn = np.sort(np.linalg.norm(D, axis=1))
    n_tiles = len(dn) // TILE
    lo = dn[: n_tiles * TILE].reshape(n_tiles, TILE)[:, 0]
    hi = dn[: n_tiles * TILE].reshape(n_tiles, TILE)[:, -1]
    d2 = (D * D).sum(1)
    out = []
    for q in Q:
        dist = d2 - 2.0 * (D @ q) + q @ q
        tau = np.partition(dist, K - 1)[K - 1]
        qn = np.linalg.norm(q)
        gap = np.where(qn < lo, lo - qn, np.where(qn > hi, qn - hi, 0.0))
        out.append(np.mean(gap * gap > tau))
    return float(np.mean(out))


def dot_skippable(D: np.ndarray, Q: np.ndarray) -> float:
    dn = np.sort(np.linalg.norm(D, axis=1))[::-1]
    n_tiles = len(dn) // TILE
    tile_max = dn[: n_tiles * TILE].reshape(n_tiles, TILE)[:, 0]
    out = []
    for q in Q:
        tau = np.partition(D @ q, len(D) - K)[len(D) - K]
        out.append(np.mean(np.linalg.norm(q) * tile_max < tau))
    return float(np.mean(out))


def spread(D: np.ndarray) -> str:
    n = np.linalg.norm(D, axis=1)
    return f"norm p1/p50/p99 {np.percentile(n, 1):.3g}/{np.median(n):.3g}/{np.percentile(n, 99):.3g}"


def main() -> None:
    with h5py.File("bench/cache/sift-128-euclidean.hdf5", "r") as f:
        D = np.asarray(f["train"], dtype=np.float32)
        Q = np.asarray(f["test"][:N_QUERIES], dtype=np.float32)
    print(f"sift_1m L2:   {spread(D)}  skippable tiles {100 * l2_skippable(D, Q):5.2f}%")
    for name in ("arxiv768_100k", "dbpedia1536_100k", "scifact__BAAI__bge-small-en-v1.5"):
        z = np.load(f"bench/cache/{name}.npz")
        D = z["D_fp32"].astype(np.float32)
        Q = z["Q_fp32"][:N_QUERIES].astype(np.float32)
        print(f"{name} dot: {spread(D)}  skippable tiles {100 * dot_skippable(D, Q):5.2f}%")


if __name__ == "__main__":
    main()
