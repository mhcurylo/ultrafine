"""Corpora produced by the dataset fetchers (fetch_datasets_v2.py, embed_beir.py) in bench/cache.

`npz(name)`: `<name>.npz` with float32 `D_fp32` (n, d) and `Q_fp32` (q, d), unit norm, cosine.
`sift()`: `sift-128-euclidean.hdf5` train / test, L2. BEIR npz files also hold `doc_ids` and
`query_ids` for qrel scoring (`qrels`, `beir_ndcg10`).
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


def beir_ids(name: str) -> tuple[list[str], list[str]]:
    z = np.load(CACHE / f"{name}.npz", allow_pickle=False)
    return [str(x) for x in z["doc_ids"]], [str(x) for x in z["query_ids"]]


def qrels(path: Path) -> dict[str, dict[str, int]]:
    """BEIR `qrels/test.tsv` (header line, then `query-id corpus-id score`), positive scores only."""
    out: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and (s := int(float(parts[2]))) > 0:
                out.setdefault(parts[0], {})[parts[1]] = s
    return out


def beir_ndcg10(preds: list[list[int]], doc_ids: list[str], query_ids: list[str],
                rel: dict[str, dict[str, int]], k: int = 10) -> float:
    """Mean graded nDCG@k (gain 2^rel - 1) over queries with at least one positive qrel."""
    out: list[float] = []
    for qid, pred in zip(query_ids, preds, strict=False):
        r = rel.get(qid)
        if not r:
            continue
        gains = [r.get(doc_ids[i], 0) for i in pred[:k] if 0 <= i < len(doc_ids)]
        ideal = sorted(r.values(), reverse=True)[:k]
        dcg = sum((2.0**g - 1) / np.log2(j + 2) for j, g in enumerate(gains) if g > 0)
        idcg = sum((2.0**g - 1) / np.log2(j + 2) for j, g in enumerate(ideal) if g > 0)
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(out)) if out else 0.0
