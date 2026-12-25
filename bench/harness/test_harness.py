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
