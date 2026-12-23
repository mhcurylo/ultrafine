from __future__ import annotations

import json

import numpy as np
import pytest

from invariance import grade as g
from invariance import report, splits


def test_set_ord() -> None:
    a = [[1, 2, 3], [4, 5, 6]]
    b = [[3, 2, 1], [4, 5, 7]]
    assert g.self_set(a, b, 3) == pytest.approx((1 + 2 / 3) / 2)
    assert g.self_ord(a, b, 3) == 0.0
    assert g.self_ord(a, a, 3) == 1.0 and g.self_set(a, a, 3) == 1.0


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        g.self_set([[1, 2]], [[1, 2], [3, 4]], 2)
    with pytest.raises(ValueError):
        g.self_ord([[1, 1]], [[1, 2]], 2)
    with pytest.raises(ValueError):
        g.self_set([[1]], [[1]], 0)
    with pytest.raises(ValueError):
        g.self_set([], [], 1)
    with pytest.raises(ValueError):
        g.self_set([[1, 2, 3]], [[1, 2, 3]], 2)


def test_merge_tie_break() -> None:
    s1 = [(5, 0.9), (2, 0.5)]
    s2 = [(3, 0.9), (1, 0.5), (9, 0.1)]
    assert g.merge_topk([s1, s2], 4) == [3, 5, 1, 2]
    with pytest.raises(ValueError):
        g.merge_topk([[(1, 0.0)], [(1, 0.0)]], 1)
    with pytest.raises(ValueError):
        g.merge_topk([s1, s2], 6)


def test_splits_deterministic() -> None:
    assert (splits.permutation(100, 7) == splits.permutation(100, 7)).all()
    assert (splits.permutation(100, 7) != splits.permutation(100, 8)).any()
    assert sorted(splits.permutation(50, 1).tolist()) == list(range(50))
    c = splits.churn_subset(100, 0.15, 3)
    assert len(c) == 15 and len(set(c.tolist())) == 15
    a, b = splits.shard_split(101, 2)
    assert len(a) == 50 and sorted([*a.tolist(), *b.tolist()]) == list(range(101))
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            splits.churn_subset(10, bad, 0)
    with pytest.raises(ValueError):
        splits.churn_subset(10, 0.01, 0)


def test_distinct_queries() -> None:
    q = np.eye(4, dtype=np.float32)
    assert len(splits.distinct_queries(q, 3)) == 3
    with pytest.raises(ValueError):
        splits.distinct_queries(q, 5)
    with pytest.raises(ValueError):
        splits.distinct_queries(np.ones((3, 2), dtype=np.float32), 3)


def test_report() -> None:
    a = [[1, 2]]
    cells = [g.grade("uf", "P0", a, a, 2, True), g.not_applicable("pdx", "P1t", "single-threaded"),
             g.grade("pdx", "P0", a, [[2, 1]], 2)]
    meta = {"k": 2, "n_docs": 10}
    md = report.to_markdown(meta, cells, ["f32 -> i16 at ingest"])
    assert "1.0000 / 1.0000 / same hash" in md and "N/A" in md and "0.5000" not in md and "1.0000 / 0.0000" in md
    differs = report.to_markdown(meta, [g.grade("uf", "P0", a, a, 2, False)])
    assert "1.0000 / 1.0000 / hash differs" in differs
    assert "qps" not in md.lower() and "latency" not in md.lower()
    assert json.loads(report.to_json(meta, cells))["cells"][1]["na"] == "single-threaded"
