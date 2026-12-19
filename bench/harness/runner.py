"""The one timing loop: activate -> per block size (untimed full pass, then timed passes: prepare | run) -> grade.

Timer boundaries: only `Engine.run` is inside `perf_counter()`; `Engine.prepare` (request
construction) is timed separately and reported as `prep_share`. Warmup: one full untimed pass
over every timing query after `activate()` and at each block size, so page faults, server buffer
misses and lazy pool start-up never land on a timed pass; every filter change re-activates and
re-warms. Timed passes repeat until `MIN_TIMED_S` of wall time: `cores_used` (process-tree CPU
over wall) is noise on a pass of a few ms, and a Q = 256 block needs more than one sample.
Grading: only the `QuerySet.distinct` prefix is graded (tiled repeats are timed, not counted),
against the f64 top-k and, for cosine / dot, the INT16 reference, both over `Filter.allowed`.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import metrics
from .adapters import Engine
from .cores import tree_cpu_s
from .types import I64, NO_FILTER, Dataset, Filter, QuerySet, Timing

MIN_TIMED_S = 0.5
GROUND_TRUTH = "f64 oracle (topk_f64, ties by row; ExSet tie-safe, zero epsilon); *_ref: INT16 brute force (int16_ref)"


@dataclass(frozen=True)
class Reference:
    ds: Dataset
    qs: QuerySet
    k: int
    fp: Mapping[str, I64]
    ref: Mapping[str, I64]
    _unit: dict[str, I64] = field(default_factory=dict, compare=False)

    @property
    def kind(self) -> str:
        return "l2" if self.ds.metric == "l2" else "ip"

    def int16(self, flt: Filter, unit: bool) -> I64 | None:
        """The INT16 reference for `flt` (None for L2); `unit` (computed on first use) normalizes
        before quantizing, the reference `VerifiedStore` is exact against."""
        if flt.name not in self.ref or not unit:
            return self.ref.get(flt.name)
        if flt.name not in self._unit:
            self._unit[flt.name] = metrics.int16_ref(self.ds.D, self.qs.distinct, self.k, rows=flt.allowed, unit=True)
        return self._unit[flt.name]


def reference(ds: Dataset, qs: QuerySet, k: int, filters: Iterable[Filter] = (NO_FILTER,)) -> Reference:
    """f64 top-k (and INT16 top-k unless L2) of the distinct queries for each filter."""
    kind = "l2" if ds.metric == "l2" else "ip"
    fp: dict[str, I64] = {}
    ref: dict[str, I64] = {}
    for f in filters:
        fp[f.name] = metrics.topk_f64(ds.D, qs.distinct, k, rows=f.allowed, metric=kind)
        if ds.metric != "l2":
            ref[f.name] = metrics.int16_ref(ds.D, qs.distinct, k, rows=f.allowed)
    return Reference(ds, qs, k, fp, ref)


def _pass(eng: Engine[Any], Q: np.ndarray, flt: Filter, k: int, q: int) -> tuple[list[float], float, list[list[int]]]:
    lats: list[float] = []
    prep = 0.0
    preds: list[list[int]] = []
    for i in range(0, len(Q), q):
        t0 = time.perf_counter()
        req = eng.prepare(Q[i : i + q], flt, k)
        t1 = time.perf_counter()
        out = eng.run(req)
        t2 = time.perf_counter()
        lats.append((t2 - t1) * 1e3)
        prep += t1 - t0
        preds += out
    return lats, prep, preds


def measure(eng: Engine[Any], ref: Reference, flt: Filter = NO_FILTER, batches: Sequence[int] = (1,),
            timing: np.ndarray | None = None) -> list[tuple[Timing, list[list[int]]]]:
    """Time `eng` on `ref.qs.timing` (or `timing`) under `flt` at each block size in `batches`;
    returns `(Timing, predictions for the distinct queries)` per block size."""
    Q = ref.qs.timing if timing is None else timing
    k, nd = ref.k, ref.qs.n_distinct
    eng.activate()
    out: list[tuple[Timing, list[list[int]]]] = []
    n_allowed = ref.ds.n if flt.allowed is None else len(flt.allowed)
    for q in batches:
        _pass(eng, Q, flt, k, q)  # full untimed pass at this block size: batch paths warm their own pools
        eng.reads.clear()
        c0, w0 = tree_cpu_s(), time.perf_counter()
        lats, prep, preds = _pass(eng, Q, flt, k, q)
        reps = 1
        while time.perf_counter() - w0 < MIN_TIMED_S:
            more, p, _ = _pass(eng, Q, flt, k, q)
            lats += more
            prep += p
            reps += 1
        wall, cpu = time.perf_counter() - w0, tree_cpu_s() - c0
        graded = preds[:nd]
        gt = ref.fp[flt.name]
        r16 = ref.int16(flt, eng.int16_unit)
        total = float(sum(lats))
        st = metrics.latency_stats(lats)
        cr = eng.caps.reads
        reads = (float(np.mean(eng.reads)) if eng.reads
                 else float(n_allowed) if cr == "scan" else float(min(n_allowed, cr * k)))
        t = Timing(
            q=q, n_timed=len(Q), passes=reps, n_graded=nd,
            mean_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
            ms_per_query=total / (len(Q) * reps), qps=len(Q) * reps / total * 1e3 if total > 0 else 0.0,
            prep_share=prep * 1e3 / total if total > 0 else 0.0,
            cores_used=cpu / wall if wall > 0 else 0.0,
            exact_set_fp32=metrics.exset_tie_safe(ref.ds.D, ref.qs.distinct, graded, gt, flt.allowed, ref.kind),
            recall_fp32=metrics.recall_at_k(graded, gt),
            exact_set_ref=None if r16 is None else metrics.set_match(graded, r16),
            recall_ref=None if r16 is None else metrics.recall_at_k(graded, r16),
            exact_reads=reads,
        )
        out.append((t, graded))
    return out


def row(eng: Engine[Any], t: Timing, flt: Filter, **meta: Any) -> dict[str, Any]:
    """The JSON row: `meta` (suite keys), engine label, capabilities, build, timing, grading.
    `contract_ok` is False when an `exact_int16_ref` engine missed the INT16 reference.
    `exset` / `recall` / `ms_per_q` repeat `exact_set_fp32` / `recall_fp32` / `ms_per_query`
    under the names archived runs use, so `report.py` reads both."""
    c, b = eng.caps, eng.build
    r: dict[str, Any] = {
        **meta,
        "engine": eng.label,
        "filter": flt.name,
        "threads": c.threads,
        "exactness": c.exactness,
        "guarantee": c.guarantee,
        "storage": c.storage,
        "batch_method": c.batch_method if t.q > 1 else "one call per query",
        "ram_mb": b.ram_mb,
        "footprint_kind": b.footprint,
        "build_s": b.build_s,
        "build_threads": b.build_threads,
        **asdict(t),
        "distinct_queries": t.n_graded,
        "timing_queries": t.n_timed,
        "timed_passes": t.passes,
        "ground_truth_ref": GROUND_TRUTH,
        "contract_ok": c.exactness != "exact_int16_ref" or t.exact_set_ref in (None, 1.0),
        "exset": t.exact_set_fp32,
        "recall": t.recall_fp32,
        "ms_per_q": t.ms_per_query,
        **b.extra,
        **eng.info,
    }
    if flt.allowed is not None:
        r["allowed_docs"] = int(len(flt.allowed))
    return r


def want(sel: Any, label: str, family: bool = False) -> bool:
    """Engine selection from `run.py`: ultrafine always; others unless `sel.self_only`; with
    `sel.baseline`, only labels containing it (case-insensitive). `family=True` checks a family
    prefix before building ("FAISS" is wanted for `--baseline "FAISS SQ8"`)."""
    lab = label.lower()
    if lab.startswith("ultrafine"):
        return True
    if getattr(sel, "self_only", False):
        return False
    b = (getattr(sel, "baseline", None) or "").lower()
    return not b or b in lab or (family and lab in b)


def log(r: Mapping[str, Any]) -> None:
    ref = "" if r.get("exact_set_ref") is None else f" (ref {100 * r['exact_set_ref']:6.2f}%)"
    bad = "" if r.get("contract_ok", True) else "  !! CONTRACT MISS"
    print(f"  {str(r.get('filter', '')):>12} | {r['engine']:<42} | {r['threads']:>3} Q={r['q']:<3} | "
          f"p50 {r['p50_ms']:8.3f} p99 {r['p99_ms']:8.3f} ms | {r['ms_per_query']:7.3f} ms/q {r['qps']:8.0f} QPS | "
          f"ExSet {100 * r['exact_set_fp32']:6.2f}%{ref} Rec {100 * r['recall_fp32']:6.2f}% | "
          f"reads {r['exact_reads']:8.1f} | prep {r['prep_share']:.1%} cores {r['cores_used']:.2f}{bad}", flush=True)


def run_all(engines: Iterable[Engine[Any]], ref: Reference, filters: Sequence[Filter], batches: Sequence[int],
            rows: list[dict[str, Any]], sel: Any = None, **meta: Any) -> None:
    """`measure` every engine `want`ed by `sel` under every filter at every block size; append
    and print rows."""
    for eng in engines:
        if sel is not None and not want(sel, eng.label):
            continue
        for flt in filters:
            for t, _ in measure(eng, ref, flt, batches):
                r = row(eng, t, flt, **meta)
                rows.append(r)
                log(r)
