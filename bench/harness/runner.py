"""The one timing loop: activate -> per block size (untimed full pass, then timed passes: prepare | run) -> grade.

Timer boundaries: only `Engine.run` is inside `perf_counter()`; `Engine.prepare` (request
construction) is timed separately and reported as `prep_share`. Warmup: one full untimed pass
over every timing query after `activate()` and at each block size, so page faults, server buffer
misses and lazy pool start-up never land on a timed pass; every filter change re-activates and
re-warms. Timed passes repeat until `MIN_TIMED_S` of wall time: `cores_used` (process-tree CPU
over wall) is noise on a pass of a few ms, and a Q = 256 block needs more than one sample.
Grading: only the `QuerySet.distinct` prefix is graded (tiled repeats are timed, not counted),
against the f64 top-k and, for cosine / dot, the INT16 reference, both over `Filter.allowed`.
Callers: with `callers > 1` every block size is also timed from that many Python threads, the
way an application's threads share one library handle: each thread is a closed loop issuing its
own blocks (one query at Q = 1, its own Q-query batch at Q > 1) over the timing queries rotated by
its index, started from one barrier inside the same pinned core budget. The engine keeps its own
thread setting. Such a row's `threads` reads `<engine threads>/<callers>C`; latencies are per call
in every thread, `qps` counts queries over wall time, and caller 0's first pass is graded.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, TypeVar

import numpy as np

from . import metrics
from .adapters import Engine
from .cores import tree_cpu_s
from .types import I64, NO_FILTER, Dataset, Filter, QuerySet, Timing

MIN_TIMED_S = 0.5
# A multi-caller row is kept only when it beats one caller by this QPS factor at the same block
# size; below it the engine already spans its thread budget from one caller.
CALLERS_GAIN = 1.25
X = TypeVar("X")
GROUND_TRUTH = "f64 oracle (topk_f64, ties by row; ExSet tie-safe, zero epsilon); *_ref: INT16 brute force (int16_ref)"


@dataclass(frozen=True)
class Reference:
    ds: Dataset
    qs: QuerySet
    k: int
    fp: Mapping[str, I64]
    ref: Mapping[str, I64]

    @property
    def kind(self) -> str:
        return "l2" if self.ds.metric == "l2" else "ip"

    def int16(self, flt: Filter) -> I64 | None:
        """The INT16 reference for `flt` (None unless cosine)."""
        return self.ref.get(flt.name)


def reference(ds: Dataset, qs: QuerySet, k: int, filters: Iterable[Filter] = (NO_FILTER,)) -> Reference:
    """f64 top-k (and INT16 top-k for cosine) of the distinct queries for each filter."""
    kind = "l2" if ds.metric == "l2" else "ip"
    fp: dict[str, I64] = {}
    ref: dict[str, I64] = {}
    for f in filters:
        fp[f.name] = metrics.topk_f64(ds.D, qs.distinct, k, rows=f.allowed, metric=kind)
        if ds.metric == "cosine":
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


Pass = tuple[list[float], float, list[list[int]]]


def timed(one_pass: Callable[[int], Pass], callers: int = 1,
          setup: Callable[[], None] = lambda: None) -> tuple[list[float], float, int, float, float, Pass]:
    """Timed passes of `one_pass(caller)` until `MIN_TIMED_S` of wall time: `(latencies ms,
    prep s, passes over all callers, wall s, process-tree CPU s, caller 0's first pass)`. With
    `callers > 1` each Python thread runs `setup`, loops from one barrier and finishes the pass it
    is in at the deadline; an exception in any thread is raised after all have joined."""
    if callers == 1:
        c0, w0 = tree_cpu_s(), time.perf_counter()
        first = one_pass(0)
        lats, prep, reps = list(first[0]), first[1], 1
        while time.perf_counter() - w0 < MIN_TIMED_S:
            more, p, _ = one_pass(0)
            lats += more
            prep += p
            reps += 1
        return lats, prep, reps, time.perf_counter() - w0, tree_cpu_s() - c0, first
    done: list[tuple[list[float], float, int]] = [([], 0.0, 0)] * callers
    firsts: list[Pass | None] = [None] * callers
    errors: list[BaseException] = []
    # The clock starts between two barriers, while every caller is blocked: an engine that holds
    # the GIL can otherwise keep this thread from reading the clock until callers have run passes.
    ready, go = threading.Barrier(callers + 1), threading.Barrier(callers + 1)
    deadline = [float("inf")]

    def work(i: int) -> None:
        lats: list[float] = []
        prep, reps = 0.0, 0
        try:
            setup()
        except BaseException as e:  # re-raised on the caller's thread below
            errors.append(e)
        ready.wait()
        go.wait()
        try:
            while not errors:
                res = one_pass(i)
                if reps == 0:
                    firsts[i] = res
                lats += res[0]
                prep += res[1]
                reps += 1
                if time.perf_counter() >= deadline[0]:
                    break
        except BaseException as e:  # re-raised on the caller's thread below
            errors.append(e)
        done[i] = (lats, prep, reps)

    ts = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(callers)]
    for t in ts:
        t.start()
    ready.wait()
    c0, w0 = tree_cpu_s(), time.perf_counter()
    deadline[0] = w0 + MIN_TIMED_S
    go.wait()
    for t in ts:
        t.join()
    wall, cpu = time.perf_counter() - w0, tree_cpu_s() - c0
    if errors:
        raise errors[0]
    first = firsts[0]
    assert first is not None
    return ([x for d in done for x in d[0]], sum(d[1] for d in done), sum(d[2] for d in done), wall, cpu, first)


def rates(lats: Sequence[float], prep: float, wall: float, n_queries: int, callers: int) -> tuple[float, float, float]:
    """`(ms_per_query, qps, prep_share)`: one caller amortises its summed latencies; several
    callers divide wall time, so `qps` counts their overlap."""
    total = float(sum(lats))
    if callers == 1:
        return (total / n_queries, n_queries / total * 1e3 if total > 0 else 0.0,
                prep * 1e3 / total if total > 0 else 0.0)
    return wall * 1e3 / n_queries, n_queries / wall if wall > 0 else 0.0, prep * 1e3 / total if total > 0 else 0.0


def keep_callers(cells: Sequence[tuple[Timing, X]]) -> list[tuple[Timing, X]]:
    """`cells` without the multi-caller cells under `CALLERS_GAIN` times the one-caller QPS at
    their block size; each one-caller cell carries the multi-caller QPS as `callers_qps`."""
    one = {t.q: t.qps for t, _ in cells if t.callers == 1}
    many = {t.q: t.qps for t, _ in cells if t.callers > 1}
    return [(replace(t, callers_qps=many.get(t.q)) if t.callers == 1 else t, x) for t, x in cells
            if t.callers == 1 or t.qps >= CALLERS_GAIN * one.get(t.q, 0.0)]


def measure(eng: Engine[Any], ref: Reference, flt: Filter = NO_FILTER, batches: Sequence[int] = (1,),
            timing: np.ndarray | None = None, callers: int = 1) -> list[tuple[Timing, list[list[int]]]]:
    """Time `eng` on `ref.qs.timing` (or `timing`) under `flt` at each block size in `batches`,
    then, with `callers > 1`, again at each block size from `callers` Python threads (kept per
    `keep_callers`); returns `(Timing, predictions for the distinct queries)` per row."""
    Q = ref.qs.timing if timing is None else timing
    k, nd = ref.k, ref.qs.n_distinct
    eng.activate()
    out: list[tuple[Timing, list[list[int]]]] = []
    n_allowed = ref.ds.n if flt.allowed is None else len(flt.allowed)
    cells = [(q, 1) for q in batches] + ([(q, callers) for q in batches] if callers > 1 and eng.callers_ok else [])
    for q, c in cells:
        if c == 1:
            _pass(eng, Q, flt, k, q)  # full untimed pass at this block size: batch paths warm their own pools
        rolled = [np.roll(Q, -(i * len(Q) // c), axis=0) for i in range(c)]
        eng.reads.clear()
        lats, prep, reps, wall, cpu, first = timed(lambda i: _pass(eng, rolled[i], flt, k, q), c, eng.activate)
        graded = first[2][:nd]
        gt = ref.fp[flt.name]
        r16 = ref.int16(flt)
        st = metrics.latency_stats(lats)
        cr = eng.caps.reads
        reads = (float(np.mean(eng.reads)) if eng.reads
                 else float(n_allowed) if cr == "scan" else float(min(n_allowed, cr * k)))
        mpq, qps, prep_share = rates(lats, prep, wall, len(Q) * reps, c)
        t = Timing(
            q=q, n_timed=len(Q), passes=reps, n_graded=nd,
            mean_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"],
            ms_per_query=mpq, qps=qps, prep_share=prep_share,
            cores_used=cpu / wall if wall > 0 else 0.0, callers=c,
            exact_set_fp32=metrics.exset_tie_safe(ref.ds.D, ref.qs.distinct, graded, gt, flt.allowed, ref.kind),
            recall_fp32=metrics.recall_at_k(graded, gt),
            exact_set_ref=None if r16 is None else metrics.set_match(graded, r16),
            recall_ref=None if r16 is None else metrics.recall_at_k(graded, r16),
            exact_reads=reads,
        )
        out.append((t, graded))
    return keep_callers(out)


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
        "threads": c.threads if t.callers == 1 else f"{c.threads}/{t.callers}C",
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
