from __future__ import annotations

import gc

import numpy as np
import pytest

from harness import cores, metrics, runner


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("dim", [96, 768, 1001])
def test_exset_does_not_depend_on_the_order_of_a_correct_answer(metric: str, dim: int) -> None:
    rng = np.random.default_rng(7)
    D = rng.standard_normal((2_000, dim), dtype=np.float32)
    Q = rng.standard_normal((64, dim), dtype=np.float32)
    gt = metrics.topk_f64(D, Q, 10, metric=metric)
    for _ in range(8):
        shuffled = [rng.permutation(g).tolist() for g in gt]
        assert metrics.exset_tie_safe(D, Q, shuffled, gt, metric=metric) == 1.0


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("dim", [96, 768, 1001])
def test_a_row_scores_the_same_alone_and_among_others(metric: str, dim: int) -> None:
    rng = np.random.default_rng(7)
    D = rng.standard_normal((500, dim), dtype=np.float32)
    q = rng.standard_normal(dim, dtype=np.float32)
    alone = [metrics.row_scores(D, q, [i], metric)[0] for i in range(len(D))]
    for at in range(0, len(D), 10):
        ids = range(at, at + 10)
        assert metrics.row_scores(D, q, ids, metric).tolist() == alone[at : at + 10]


def test_exset_fails_a_wrong_row_and_passes_a_tie() -> None:
    D = np.asarray([[4, 0], [3, 0], [2, 0], [2, 0], [1, 0]], dtype=np.float32)
    Q = np.asarray([[1, 0]], dtype=np.float32)
    gt = np.asarray([[0, 1, 2]], dtype=np.int64)
    assert metrics.exset_tie_safe(D, Q, [[3, 1, 0]], gt) == 1.0
    assert metrics.exset_tie_safe(D, Q, [[0, 1, 4]], gt) == 0.0
    assert metrics.exset_tie_safe(D, Q, [[0, 2, 3]], gt) == 0.0


def test_timed_freezes_the_heap_only_while_it_runs() -> None:
    cores.budget(cores.max_cores())
    seen: list[int] = []

    def one_pass(_: int) -> runner.Pass:
        seen.append(gc.get_freeze_count())
        if len(seen) == 3:
            raise RuntimeError("stop")
        return [1.0], 0.0, [[0]]

    before = gc.get_freeze_count()
    with pytest.raises(RuntimeError, match="stop"):
        runner.timed(one_pass)
    assert min(seen) > 1_000
    assert gc.get_freeze_count() <= before and gc.isenabled()


def test_median_run_keeps_one_run_and_sums_failures() -> None:
    def run(ops: float, errors: int) -> dict[str, object]:
        return {"ops_per_sec": ops, "errors": errors, "sample_errors": ["e"] * errors, "resurrections": errors,
                "op_latencies": {"search": {"max_ms": ops / 10}, "delete": {}}}

    row = metrics.median_run([run(30, 1), run(10, 0), run(20, 0), run(40, 4)])
    assert row["ops_per_sec"] == 20 and row["op_latencies"]["search"]["max_ms"] == 2
    assert row["ops_per_sec_runs"] == [30, 10, 20, 40] and row["max_ms_runs"] == [3, 1, 2, 4]
    assert (row["reps"], row["errors"], row["resurrections"], len(row["sample_errors"])) == (4, 5, 5, 3)


def test_columns_and_faiss_answer_filters_like_brute_force() -> None:
    from harness.adapters import faiss_
    from harness.columns import Columns
    from harness.types import Cond, Dataset, Filter

    rng = np.random.default_rng(5)
    n = 3000
    D = rng.normal(size=(n, 32)).astype(np.float32)
    Q = rng.normal(size=(8, 32)).astype(np.float32)
    tenant, cat, month = rng.integers(0, 40, n), rng.integers(0, 100, n), rng.integers(1, 13, n)
    ds = Dataset("d", D, Q, "dot", [{"tenant": f"t{t}", "cat": int(c), "created_ts": 20240001 + 100 * int(m)}
                                    for t, c, m in zip(tenant, cat, month, strict=True)])
    since = Cond("created_at", "gte", "2024-06-01T00:00:00Z")
    cases = [
        ((Cond("tenant", "eq", "t3"),), (), tenant == 3),
        ((Cond("cat", "eq", 7), Cond("tenant", "in", ("t1", "t2", "none"))), (), (cat == 7) & ((tenant == 1) | (tenant == 2))),
        ((Cond("cat", "lt", 60), since), (), (cat < 60) & (month >= 6)),
        ((Cond("cat", "lt", 3), since), (Cond("tenant", "eq", "t1"), Cond("cat", "lt", 2)), (cat < 3) & (month >= 6) & ((tenant == 1) | (cat < 2))),
        ((), (Cond("tenant", "eq", "t1"), Cond("cat", "gte", 98)), (tenant == 1) | (cat >= 98)),
        ((Cond("tenant", "eq", "none"),), (), np.zeros(n, dtype=bool)),
    ]
    index, build = faiss_.flat(ds)
    eng = faiss_.Faiss(index, "FAISS", build, ds, 2, "exact_fp32", "")
    columns = Columns(ds.payloads or ())
    for i, (must, any_of, keep) in enumerate(cases):
        rows = np.flatnonzero(keep)
        flt = Filter(str(i), rows, must, any_of)
        columns.prepare(flt)
        assert columns.rows(flt).tolist() == rows.tolist()
        want = [rows[np.argsort(-(D[rows] @ q))[:10]].tolist() for q in Q]
        assert eng.run(eng.prepare(Q, flt, 10)) == want
        assert [eng.run(eng.prepare(Q[j : j + 1], flt, 10))[0] for j in range(len(Q))] == want
        for kind in (faiss_.faiss.IDSelectorArray, eng._bitmap):
            assert faiss_.ids(eng._search(Q, flt, 10, kind)) == want
