"""Grading against references computed from the f32 inputs, and latency statistics.

Two references:
  - `topk_f64`: scores in f64 (each f32 product is exact in f64; sums round at 53 bits), ties by
    row ascending. Every engine's `exact_set_fp32` / `recall_fp32` is against it.
  - `int16_ref`: the engine's INT16 fixed-point brute force recomputed here in integers
    (`round_ties_even(clamp(x / ‖x‖, -1, 1) * 32767)` in f64, the unit rule of
    `quant::prepare_unit_into`; for L2 also the Q20.20 norms), ties by row ascending. An
    `exact_int16_ref` engine must match it on every query.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .types import F32, I64

S_REF = 32767.0
_CHUNK = 50_000


def _chunked_topk(n_q: int, rows: I64, k: int, score: Callable[[I64], np.ndarray]) -> I64:
    """Top-`k` rows per query of `score(chunk_rows) -> (n_q, len(chunk)) scores` (larger is
    better), ties by row ascending, streamed over `rows` in chunks."""
    best_s = np.empty((n_q, 0))
    best_i = np.empty((n_q, 0), dtype=np.int64)
    for s in range(0, len(rows), _CHUNK):
        r = rows[s : s + _CHUNK]
        sc = score(r)
        cs = np.concatenate([best_s, sc], axis=1)
        ci = np.concatenate([best_i, np.broadcast_to(r, sc.shape)], axis=1)
        kk = min(k, cs.shape[1])
        thr = -np.partition(-cs, kk - 1, axis=1)[:, kk - 1]
        best_s, best_i = np.empty((n_q, kk), dtype=cs.dtype), np.empty((n_q, kk), dtype=np.int64)
        for i in range(n_q):
            c = np.flatnonzero(cs[i] >= thr[i])
            o = c[np.lexsort((ci[i, c], -cs[i, c]))[:kk]]
            best_s[i], best_i[i] = cs[i, o], ci[i, o]
    return best_i


def topk_f64(D: F32, Q: F32, k: int, rows: I64 | None = None, metric: str = "ip") -> I64:
    """`(len(Q), k)` reference rows of `Q` over `D[rows]` scored in f64. `metric`: "ip" (largest
    dot) or "l2" (smallest squared distance)."""
    Q64 = np.asarray(Q, dtype=np.float64)
    rows = np.arange(len(D), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)

    def score(r: I64) -> np.ndarray:
        B = np.asarray(D[r], dtype=np.float64)
        sc = Q64 @ B.T
        if metric == "l2":  # larger is better: -(|b|^2 - 2 q.b); |q|^2 is constant per query
            sc = 2.0 * sc - np.einsum("ij,ij->i", B, B)[None, :]
        return sc

    return _chunked_topk(len(Q64), rows, k, score)


def _i16(x: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0) * S_REF).astype(np.int64)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    out: np.ndarray = np.divide(x, n, out=np.zeros_like(x), where=n > 0)
    return out


def int16_ref(D: F32, Q: F32, k: int, rows: I64 | None = None, metric: str = "ip") -> I64:
    """`(len(Q), k)` INT16 brute-force top-k rows over `D[rows]` (exact dot products of unit codes:
    every vector divided by its f64 norm before quantizing, as `VerifiedIndex` and `VerifiedStore`
    do on write and query). `metric`: "ip" (cosine) or "l2" (`_int16_ref_l2`)."""
    if metric == "l2":
        return _int16_ref_l2(D, Q, k, rows)
    Qi = _i16(_unit(Q))
    rows = np.arange(len(D), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    return _chunked_topk(len(Qi), rows, k, lambda r: _dots(Qi, _i16(_unit(D[r]))))


def _dots(a: I64, b: I64) -> I64:
    """`a @ b.T` of INT16 codes, through f64 BLAS: exact, every partial sum is an integer below 2^53."""
    out: I64 = (a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
    return out


def _int16_ref_l2(D: F32, Q: F32, k: int, rows: I64 | None) -> I64:
    """Top-k by the store's exact L2 key `N_d (2 N_q dot - N_d |u_d|^2)` (larger is nearer; `N` Q20.20
    norms, `u` INT16 unit codes). The key needs about 90 bits, so each chunk is preselected in f64:
    a row further below the chunk's k-th score than the f64 error bound cannot be in its top k; the
    rest are compared as Python integers."""
    def norms(x: np.ndarray) -> I64:
        n: I64 = np.rint(np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1) * 2.0**20).astype(np.int64)
        return n

    Qi, nq = _i16(_unit(Q)), norms(Q)
    rows = np.arange(len(D), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    best: list[list[tuple[int, int]]] = [[] for _ in Qi]
    for s in range(0, len(rows), _CHUNK):
        r = rows[s : s + _CHUNK]
        Di, nd = _i16(_unit(D[r])), norms(D[r])
        dots = _dots(Qi, Di)
        u = np.einsum("ij,ij->i", Di, Di)
        cross, own = 2.0 * nq[:, None] * nd * dots, nd.astype(np.float64) ** 2 * u
        key = cross - own
        slack = (np.abs(cross) + own).max(axis=1) * 2.0**-48
        kk = min(k, len(r))
        floor = -np.partition(-key, kk - 1, axis=1)[:, kk - 1] - slack
        for i, b in enumerate(best):
            for j in np.flatnonzero(key[i] >= floor[i]).tolist():
                n = int(nd[j])
                b.append((-n * (2 * int(nq[i]) * int(dots[i, j]) - n * int(u[j])), int(r[j])))
            best[i] = sorted(b)[:k]
    return np.asarray([[row for _, row in b] for b in best], dtype=np.int64)


def row_scores(D: F32, q: F32, ids: Sequence[int], metric: str) -> np.ndarray:
    """f64 scores of rows `ids` of `D` for `q`: squared distances for "l2", else dot products. A
    row's score does not depend on the rows scored with it: `einsum` sums each row alone, while
    BLAS `gemv` (`sub @ q64`) can round a row differently by its position in `sub`."""
    q64 = np.asarray(q, dtype=np.float64)
    sub = np.asarray(D[np.asarray(ids)], dtype=np.float64)
    if metric == "l2":
        diff = sub - q64
        d2: np.ndarray = np.einsum("ij,ij->i", diff, diff)
        return d2
    ip: np.ndarray = np.einsum("ij,j->i", sub, q64)
    return ip


def exset_tie_safe(
    D: F32, Q: F32, preds: Sequence[Sequence[int]], gt: I64, allowed: I64 | None = None, metric: str = "ip"
) -> float:
    """Share of queries whose prediction has k distinct allowed rows whose sorted f64 score
    multiset equals `gt`'s. Any tie-break at rank k passes; dropping a strict winner (> k-th
    score) for extra tied rows fails. Zero epsilon, which :func:`row_scores` allows."""
    ok = 0
    allow = None if allowed is None else set(np.asarray(allowed).tolist())
    n_docs = len(D)
    for q, p_raw, g in zip(Q, preds, gt, strict=True):
        p = [int(x) for x in p_raw[: len(g)]]
        if (
            len(set(p)) != len(g)
            or min(p, default=-1) < 0
            or max(p, default=-1) >= n_docs
            or (allow is not None and not allow.issuperset(p))
        ):
            continue
        got, want = (row_scores(D, q, ids, metric) for ids in (p, [int(x) for x in g]))
        ok += bool(np.array_equal(np.sort(got), np.sort(want)))
    return ok / len(gt)


def recall_at_k(preds: Sequence[Sequence[int]], gt: I64) -> float:
    """Mean |pred[:k] & gt| / k over the queries in `gt`."""
    return sum(
        len(set(map(int, p[: len(g)])) & set(map(int, g))) / len(g) for p, g in zip(preds, gt, strict=True)
    ) / len(gt)


def set_match(preds: Sequence[Sequence[int]], gt: I64) -> float:
    """Share of queries whose top-k id set equals `gt`'s (no tie tolerance: the INT16 reference
    and an `exact_int16_ref` engine break ties identically)."""
    return sum(set(map(int, p[: len(g)])) == set(map(int, g)) for p, g in zip(preds, gt, strict=True)) / len(gt)


def ndcg_vs(preds: Sequence[Sequence[int]], gt: I64) -> float:
    """Mean binary nDCG@k of `preds` against the reference set `gt` (rank-discounted recall)."""
    k = gt.shape[1]
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(k))
    tot = 0.0
    for p, g in zip(preds, gt, strict=True):
        gs = set(map(int, g))
        tot += sum(1.0 / np.log2(r + 2.0) for r, x in enumerate(p[:k]) if int(x) in gs) / idcg
    return tot / len(gt)


def latency_stats(lats_ms: Sequence[float]) -> dict[str, float]:
    """mean / p50 / p95 / p99 / max in ms and `qps = 1000 / mean` (closed loop, one caller)."""
    a = np.asarray(lats_ms, dtype=np.float64)
    if a.size == 0:
        return {}
    mean = float(a.mean())
    return {
        "mean_ms": mean,
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
        "qps": 1000.0 / mean if mean > 0 else 0.0,
    }


def rss_mb() -> float:
    import psutil

    return float(psutil.Process().memory_info().rss) / 1e6


def rss_split_mb() -> dict[str, float | None]:
    """Linux `/proc/self/status` RssAnon (heap, anonymous maps) and RssFile (file-backed pages,
    including mmap'd index files). `None` elsewhere."""
    out: dict[str, float | None] = {"anon": None, "file": None}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                key, _, val = line.partition(":")
                if key in ("RssAnon", "RssFile"):
                    out[key[3:].lower()] = int(val.split()[0]) * 1024 / 1e6
    except OSError:
        pass
    return out


def median_run(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The run with the median `ops_per_sec` (the lower one of an even count), so its latencies belong
    to one real run, plus every run's `ops_per_sec` in run order. `errors` and `resurrections` are
    summed over all runs."""
    row = dict(sorted(runs, key=lambda r: r["ops_per_sec"])[(len(runs) - 1) // 2])
    row["reps"] = len(runs)
    row["ops_per_sec_runs"] = [r["ops_per_sec"] for r in runs]
    row["max_ms_runs"] = [max((v["max_ms"] for v in r["op_latencies"].values() if v), default=0.0) for r in runs]
    row["errors"] = sum(r["errors"] for r in runs)
    row["sample_errors"] = [e for r in runs for e in r["sample_errors"]][:3]
    row["resurrections"] = sum(r["resurrections"] for r in runs)
    return row
