"""Corpora produced by the dataset fetchers (fetch_datasets_v2.py, embed_beir.py) in bench/cache.

`npz(name)`: `<name>.npz` with float32 `D_fp32` (n, d) and `Q_fp32` (q, d), unit norm, cosine.
`sift()`: `sift-128-euclidean.hdf5` train / test, L2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .provenance import CACHE
from .types import Dataset, Metric

SCIFACT = "scifact__BAAI__bge-small-en-v1.5"


def _f32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def npz(name: str, n_queries: int | None = None, label: str | None = None, metric: Metric = "cosine") -> Dataset:
    """`label` names the dataset in rows and cache keys (default `name`)."""
    z = np.load(CACHE / f"{name}.npz", allow_pickle=False)
    return Dataset(label or name, _f32(z["D_fp32"]), _f32(z["Q_fp32"][:n_queries]), metric)


def sift(n_queries: int = 500, label: str = "sift_1m_128d_l2") -> Dataset:
    import h5py

    with h5py.File(CACHE / "sift-128-euclidean.hdf5", "r") as f:
        return Dataset(label, _f32(f["train"][:]), _f32(f["test"][:n_queries]), "l2")
