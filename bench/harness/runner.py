"""The one timing loop: activate -> per block size (untimed full pass, then timed passes: prepare | run) -> grade.

Timer boundaries: only `Engine.run` is inside `perf_counter()`; `Engine.prepare` (request
construction) is timed separately and reported as `prep_share`. Warmup: one full untimed pass
over every timing query after `activate()` and at each block size, so page faults, server buffer
misses and lazy pool start-up never land on a timed pass; every filter change re-activates and
re-warms. Timed passes repeat until `MIN_TIMED_S` of wall time: `cores_used` (process-tree CPU
over wall) is noise on a pass of a few ms, and a Q = 256 block needs more than one sample.
Grading: only the `QuerySet.distinct` prefix is graded (tiled repeats are timed, not counted),
against the f64 top-k and the INT16 reference, both over `Filter.allowed`.
Tracks (`capabilities`): `plan` maps each (block size, callers) cell at the core budget to its
track and drops, with a `skipped_ineligible` record, every cell the engine's capabilities exclude
or that belongs to no track. A row timed at an N-core budget comes from an engine configured for
N cores, or under `nt_concurrent` from one whose threads times the callers are N. Callers (`nt_concurrent`): with `callers > 1`, Q = 1 is also timed from that many Python
threads, the way an application's threads share one library handle: each thread is a closed loop
over the timing queries rotated by its index, started from one barrier inside the same pinned
budget, for at least `MIN_CALLERS_S`. Such a row's `threads` reads `<engine threads>/<callers>C`, `qps` counts queries over wall
time, and caller 0's first pass is graded. Requests are built before the clock starts and a caller's
latency runs from its previous result to this one (`closed_loop`), so waiting for the GIL or an
engine lock counts wherever it falls, and `qps * mean latency = callers` (Little's law).
"""

from __future__ import annotations

import gc
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from . import metrics
from .adapters import Engine
from .capabilities import Track, no_track, track_of
from .cores import peak_begin, peak_end, tree_cpu_s
from .types import I64, NO_FILTER, Dataset, Filter, QuerySet, Timing

MIN_TIMED_S = 0.5
MIN_CALLERS_S = 3.0  # p99 over all callers, and at least ten `PEAK_WINDOW_S` windows
# Cells `plan` dropped since the last `take_skipped`, one record per (engine, cell, reason).
_SKIPPED: dict[tuple[str, int, int, str], dict[str, Any]] = {}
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

    def int16(self, flt: Filter) -> I64:
        """The INT16 reference for `flt`."""
        return self.ref[flt.name]


def reference(ds: Dataset, qs: QuerySet, k: int, filters: Iterable[Filter] = (NO_FILTER,)) -> Reference:
    """f64 and INT16 top-k of the distinct queries for each filter. The only INT16 engine timed on a
    "dot" dataset is `VerifiedIndex`, which ranks by cosine, so "dot" is graded by the cosine reference."""
    kind = "l2" if ds.metric == "l2" else "ip"
    fp: dict[str, I64] = {}
    ref: dict[str, I64] = {}
    for f in filters:
        fp[f.name] = metrics.topk_f64(ds.D, qs.distinct, k, rows=f.allowed, metric=kind)
        ref[f.name] = metrics.int16_ref(ds.D, qs.distinct, k, rows=f.allowed, metric=kind)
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


def closed_loop(eng: Engine[Any], reqs: Sequence[Any], prep_s: float) -> Callable[[], Pass]:
    """One caller's pass over prebuilt `reqs`, no think time. A call's latency runs from the
    caller's previous result, across passes: an engine that holds the GIL makes other callers wait
    outside `Engine.run`, where a timer around `run` alone would miss it. `prep_s` is the time
    spent building `reqs`, returned as every pass's preparation."""
    last: list[float] = []

    def one_pass() -> Pass:
        prev = last[0] if last else time.perf_counter()
        lats: list[float] = []
        preds: list[list[int]] = []
        for req in reqs:
            preds += eng.run(req)
            now = time.perf_counter()
            lats.append((now - prev) * 1e3)
            prev = now
        last[:] = [prev]
        return lats, prep_s, preds

    return one_pass


def callers_loop(eng: Engine[Any], blocks: Sequence[tuple[np.ndarray, Filter]], k: int,
                 callers: int) -> Callable[[int], Pass]:
    """`one_pass(caller)` for `timed`: a `closed_loop` per caller over the same requests, caller
    `i` starting at block `i * len(blocks) // callers`."""
    t0 = time.perf_counter()
    reqs = [eng.prepare(Qb, flt, k) for Qb, flt in blocks]
    prep_s = time.perf_counter() - t0
    starts = [i * len(reqs) // callers for i in range(callers)]
    loops = [closed_loop(eng, reqs[s:] + reqs[:s], prep_s) for s in starts]
    return lambda i: loops[i]()


def _peak(cpu: float, wall: float) -> float:
    """`peak_end()`, or the mean when the cell was shorter than one window."""
    p = peak_end()
    return p if p is not None else (cpu / wall if wall > 0 else 0.0)


Timed = tuple[list[float], float, int, float, float, Pass, float]


def timed(one_pass: Callable[[int], Pass], callers: int = 1, setup: Callable[[], None] = lambda: None) -> Timed:
    """Timed passes of `one_pass(caller)` until `MIN_TIMED_S` (`MIN_CALLERS_S` with several callers)
    of wall time: `(latencies ms, prep s, passes over all callers, wall s, process-tree CPU s, caller 0's first pass, peak
    cores)`. With `callers > 1` each Python thread runs `setup`, loops from one barrier and
    finishes the pass it is in at the deadline; an exception in any thread is raised after all
    have joined.

    Objects alive at the start are frozen (`gc.freeze`) for the duration. Collection stays on, but a
    full one no longer walks the harness's own heap: a payload dict per row is 1M dicts, and a walk
    over them (16 ms on EPYC 9B45) would land on whichever engine's call triggers it."""
    gc.collect()
    gc.freeze()
    try:
        return _timed(one_pass, callers, setup)
    finally:
        gc.unfreeze()


def _timed(one_pass: Callable[[int], Pass], callers: int, setup: Callable[[], None]) -> Timed:
    if callers == 1:
        peak_begin()
        c0, w0 = tree_cpu_s(), time.perf_counter()
        first = one_pass(0)
        lats, prep, reps = list(first[0]), first[1], 1
        while time.perf_counter() - w0 < MIN_TIMED_S:
            more, p, _ = one_pass(0)
            lats += more
            prep += p
            reps += 1
        wall, cpu = time.perf_counter() - w0, tree_cpu_s() - c0
        return lats, prep, reps, wall, cpu, first, _peak(cpu, wall)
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
    peak_begin()
    c0, w0 = tree_cpu_s(), time.perf_counter()
    deadline[0] = w0 + MIN_CALLERS_S
    go.wait()
    for t in ts:
        t.join()
    wall, cpu = time.perf_counter() - w0, tree_cpu_s() - c0
    peak = _peak(cpu, wall)
    if errors:
        raise errors[0]
    f0 = firsts[0]
    if f0 is None:
        raise RuntimeError("caller 0 finished no pass")
    return [x for d in done for x in d[0]], sum(d[1] for d in done), sum(d[2] for d in done), wall, cpu, f0, peak


def rates(lats: Sequence[float], prep: float, wall: float, n_queries: int, callers: int) -> tuple[float, float, float]:
    """`(ms_per_query, qps, prep_share)`: one caller amortises its summed latencies; several
    callers divide wall time, so `qps` counts their overlap."""
    total = float(sum(lats))
    if callers == 1:
        return (total / n_queries, n_queries / total * 1e3 if total > 0 else 0.0,
                prep * 1e3 / total if total > 0 else 0.0)
    return wall * 1e3 / n_queries, n_queries / wall if wall > 0 else 0.0, prep * 1e3 / total if total > 0 else 0.0


def plan(eng: Engine[Any], cores: int, batches: Sequence[int], callers: int = 1) -> list[tuple[int, int, Track]]:
    """`(block size, callers, track)` cells `eng` is timed in at a `cores` budget: every block
    size from one caller, plus Q = 1 from `callers` threads when `callers > 1`. A cell outside
    every track or excluded by `eng.ecaps` is recorded for `take_skipped` and dropped. Raises
    when a cell would time an `<T>T` engine with T other than `cores`, except `nt_concurrent` with
    T times `callers` equal to `cores`: the callers fill the budget, one query per core."""
    out: list[tuple[int, int, Track]] = []
    for q, c in [(q, 1) for q in batches] + ([(1, callers)] if callers > 1 else []):
        track = track_of(cores, q, c)
        why = no_track(cores, q, c) if track is None else eng.ecaps.ineligible(track)
        if track is None or why is not None:
            _SKIPPED.setdefault((eng.label, q, c, str(why)), {
                "engine": eng.label, "engine_family": eng.family, "track": track, "q": q, "callers": c,
                "requested_cores": cores, "reason": why})
            continue
        m = re.fullmatch(r"(\d+)T", eng.caps.threads)
        fills = track == "nt_concurrent" and m is not None and int(m.group(1)) * c == cores
        if m and int(m.group(1)) != cores and not fills:
            raise ValueError(f"{eng.label}: a {eng.caps.threads} engine inside a {cores}-core budget; "
                             f"an N-core row must use all N cores ({track})")
        out.append((q, c, track))
    return out


def take_skipped() -> list[dict[str, Any]]:
    """The `skipped_ineligible` records since the last call, in order."""
    out = list(_SKIPPED.values())
    _SKIPPED.clear()
    return out


def note_corpus(eng: Engine[Any], ds: Dataset) -> None:
    """Record `ds`'s row count on `eng` (`n_docs`) and whether `ds` is too small for the engine to
    index (`fallback_exact_expected`)."""
    eng.info["n_docs"] = ds.n
    if eng.ecaps.index_threshold_kb is None or eng.caps.exactness == "exact_fp32":
        return
    segs = eng.info.get("edge_segments") or eng.info.get("qdrant_state", {}).get("segments_count") or 1
    eng.info["fallback_exact_expected"] = eng.ecaps.fallback_exact(ds.n / segs, ds.dim)


def measure(eng: Engine[Any], ref: Reference, flt: Filter = NO_FILTER, batches: Sequence[int] = (1,),
            timing: np.ndarray | None = None, callers: int = 1, *, cores: int) -> list[tuple[Timing, list[list[int]]]]:
    """Time `eng` on `ref.qs.timing` (or `timing`) under `flt` in each `plan` cell at a `cores`
    budget; returns `(Timing, predictions for the distinct queries)` per row."""
    Q = ref.qs.timing if timing is None else timing
    k, nd = ref.k, ref.qs.n_distinct
    cells = plan(eng, cores, batches, callers)
    if not cells:
        return []
    note_corpus(eng, ref.ds)
    eng.activate()
    out: list[tuple[Timing, list[list[int]]]] = []
    n_allowed = ref.ds.n if flt.allowed is None else len(flt.allowed)
    for q, c, track in cells:
        eng.track = track
        # Full untimed pass at this block size: batch paths warm their own pools. Also before callers,
        # whose cell can be the engine's only one: a memory-mapped index would read its pages there.
        _pass(eng, Q, flt, k, q)
        loop = ((lambda _: _pass(eng, Q, flt, k, q)) if c == 1
                else callers_loop(eng, [(Q[i : i + q], flt) for i in range(0, len(Q), q)], k, c))
        eng.reads.clear()
        lats, prep, reps, wall, cpu, first, peak = timed(loop, c, eng.activate)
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
            mean_ms=st["mean_ms"], p50_ms=st["p50_ms"], p95_ms=st["p95_ms"], p99_ms=st["p99_ms"], max_ms=st["max_ms"],
            ms_per_query=mpq, qps=qps, prep_share=prep_share,
            cores_used=cpu / wall if wall > 0 else 0.0, callers=c, cores_peak=peak, track=track, requested_cores=cores,
            exact_set_fp32=metrics.exset_tie_safe(ref.ds.D, ref.qs.distinct, graded, gt, flt.allowed, ref.kind),
            recall_fp32=metrics.recall_at_k(graded, gt),
            exact_set_ref=metrics.set_match(graded, r16),
            recall_ref=metrics.recall_at_k(graded, r16),
            exact_reads=reads,
        )
        out.append((t, graded))
    eng.track = None
    return out


def row(eng: Engine[Any], t: Timing, flt: Filter, **meta: Any) -> dict[str, Any]:
    """The JSON row: `meta` (suite keys), engine label, capabilities, build, timing, grading, and
    the track fields (`track`, `requested_cores`, `observed_cores_mean` / `_peak`, `batch_size`,
    `batch_mode`, the engine's family and scaling capabilities).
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
        "observed_cores_mean": t.cores_used,
        "observed_cores_peak": t.cores_peak,
        "batch_size": t.q,
        "batch_mode": eng.ecaps.batch_mode if t.q > 1 else "none",
        "engine_family": eng.family,
        "supports_intra_query_mt": eng.ecaps.supports_intra_query_mt,
        "supports_inter_query_mt": eng.ecaps.supports_inter_query_mt,
        "expected_1t_exceptions": list(eng.ecaps.expected_1t_exceptions),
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
          f"reads {r['exact_reads']:8.1f} | prep {r['prep_share']:.1%} cores {r['cores_used']:.2f} "
          f"peak {r['observed_cores_peak']:.2f} {r['track']}{bad}", flush=True)
