from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import pytest

from invariance.engines import faiss_


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("nq", [1, 256])
def test_idmap2_matches_flat(threads: int, nq: int, tmp_path: Path) -> None:
    """`IndexIDMap2(IndexFlatIP)` with ids `0..n-1` returns the ids and scores of plain `IndexFlatIP`
    for one `search` call over `nq` queries."""
    rng = np.random.default_rng(0)
    D = rng.standard_normal((3000, 64)).astype(np.float32)
    Q = rng.standard_normal((nq, 64)).astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    w = faiss_.make(threads, tmp_path)
    w.build(D, np.arange(len(D), dtype=np.int64))
    flat = faiss.IndexFlatIP(64)
    flat.add(D)
    S, I = flat.search(Q, 10)
    h = w.search(Q, 10, batch=True)
    assert h.ids == I.astype(np.int64).tolist()
    assert h.scores == S.astype(np.float64).tolist()
