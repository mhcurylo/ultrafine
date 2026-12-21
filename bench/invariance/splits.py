"""Deterministic fixture splits. Every function is a pure function of its arguments and `seed`."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

I64 = NDArray[np.int64]


def permutation(n: int, seed: int) -> I64:
    """Ingest order: a permutation of `range(n)`."""
    return np.random.default_rng(seed).permutation(n).astype(np.int64)


def churn_subset(n: int, frac: float, seed: int) -> I64:
    """Sorted ids of `round(frac * n)` rows to delete and re-insert."""
    if not 0.0 < frac < 1.0:
        raise ValueError(f"frac must be in (0, 1), got {frac}")
    m = round(frac * n)
    if m < 1:
        raise ValueError("subset is empty")
    return np.sort(np.random.default_rng(seed).choice(n, size=m, replace=False)).astype(np.int64)


def shard_split(n: int, seed: int) -> tuple[I64, I64]:
    """Disjoint sorted id sets A, B with A ⊔ B = range(n); |A| = n // 2."""
    p = permutation(n, seed)
    h = n // 2
    return np.sort(p[:h]), np.sort(p[h:])


def distinct_queries(Q: NDArray[np.float32], n: int) -> NDArray[np.float32]:
    """First `n` rows of `Q`; rejects duplicates and short input instead of tiling."""
    if len(Q) < n:
        raise ValueError(f"{len(Q)} queries < requested {n}; tiling is not allowed")
    out = Q[:n]
    if len(np.unique(out, axis=0)) != n:
        raise ValueError("queries are not distinct")
    return out
