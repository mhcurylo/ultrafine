"""FAISS `IndexFlatIP` (exact FP32 inner product) inside `IndexIDMap2`, so every perturbation
carries explicit ids and `remove_ids` is the native delete. OpenMP threads are set per process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np

from . import F32, I64, Hits, NotApplicable


class Faiss:
    name = "FAISS Flat FP32"

    def __init__(self, threads: int) -> None:
        faiss.omp_set_num_threads(threads)
        self.ix: Any = None

    def build(self, D: F32, ids: I64) -> None:
        self.ix = faiss.IndexIDMap2(faiss.IndexFlatIP(D.shape[1]))
        self.add(D, ids)

    def add(self, D: F32, ids: I64) -> None:
        self.ix.add_with_ids(np.ascontiguousarray(D), np.ascontiguousarray(ids, dtype=np.int64))

    def delete(self, ids: I64) -> None:
        n = int(self.ix.remove_ids(np.ascontiguousarray(ids, dtype=np.int64)))
        if n != len(ids):
            raise RuntimeError(f"removed {n} of {len(ids)} ids")

    def compact(self) -> None:
        raise NotApplicable("remove_ids shifts storage at delete time; no separate compaction")

    def search(self, Q: F32, k: int, batch: bool) -> Hits:
        if batch:
            S, I = self.ix.search(np.ascontiguousarray(Q), k)
        else:
            parts = [self.ix.search(np.ascontiguousarray(Q[j : j + 1]), k) for j in range(len(Q))]
            S, I = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        return Hits(I.astype(np.int64).tolist(), S.astype(np.float64).tolist())

    def save(self, path: Path) -> None:
        path.mkdir()
        faiss.write_index(self.ix, str(path / "index.faiss"))

    def load(self, path: Path) -> None:
        self.ix = faiss.read_index(str(path / "index.faiss"))

    def state_hash(self) -> str | None:
        return None


def make(threads: int, workdir: Path) -> Faiss:
    return Faiss(threads)
