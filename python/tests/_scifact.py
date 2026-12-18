"""The checked-in SciFact-mini BGE fixture shared by the adapter contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "rust" / "tests" / "fixtures"
META_KEYS = ("tenant", "score_rank", "weight", "title", "created_at", "tags", "optional_note")

_NPZ = np.load(FIXTURES_DIR / "scifact_mini_bge.npz", allow_pickle=False)
D = np.ascontiguousarray(_NPZ["D_fp32"], dtype=np.float32)
Q = np.ascontiguousarray(_NPZ["Q_fp32"], dtype=np.float32)
META = json.loads((FIXTURES_DIR / "scifact_mini_bge.json").read_text(encoding="utf-8"))
DOCS: list[dict[str, Any]] = META["docs"]
QUERIES: list[dict[str, Any]] = META["queries"]


def brute_force(
    q: np.ndarray, k: int, keep: Callable[[dict[str, Any]], bool] = lambda _d: True
) -> list[str]:
    """Ids of the `k` docs nearest to `q` by float cosine among those `keep` accepts."""
    qn = q / np.linalg.norm(q)
    dn = D / np.linalg.norm(D, axis=1, keepdims=True)
    order = np.argsort(-(dn @ qn), kind="stable")
    return [DOCS[i]["id"] for i in order if keep(DOCS[i])][:k]
