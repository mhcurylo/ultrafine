"""Workload tracks and the per-engine thread-scaling matrix that decides which tracks an engine is
timed in. Standard library only: `report.py` imports it to validate tables.

Tracks (a rendered table holds one track at one core budget):
  1t_q1          1-core budget, Q = 1, one caller: per-core efficiency. Every engine runs here, and
                 engines that cannot use a second core run only here.
  nt_q1          N-core budget (N > 1), Q = 1, one caller: one query spread over the budget. Only
                 engines with `supports_intra_query_mt`; a Q = 1 call is never wrapped in a pool.
  nt_batch       N-core budget, one block of Q >= max(8, N) queries per call: full-machine
                 throughput. Only engines with `supports_inter_query_mt` and a batch path.
  nt_concurrent  N-core budget, N Python callers of Q = 1 sharing one handle: the same load for
                 every engine whose handle takes concurrent callers (`concurrent_callers`) and
                 whose binding releases the GIL during a query (not `holds_gil`).

An N-core row reports an engine configured for all N cores (`<N>T`, or `srv` for a server sized by
the budget). A 1-thread configuration is timed under the 1-core budget, and under nt_concurrent,
where N callers of one thread each fill the budget (`callers_floor`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Track = Literal["1t_q1", "nt_q1", "nt_batch", "nt_concurrent"]
TRACKS: tuple[Track, ...] = ("1t_q1", "nt_q1", "nt_batch", "nt_concurrent")
# native: one multi-query call; thread_pool: ThreadPoolExecutor(N) over single-query calls (the
# engine releases the GIL); loop: single-query calls in sequence, each spread over the budget by
# the engine itself; none: no way to put Q > 1 queries on more than one core.
BatchMode = Literal["native", "thread_pool", "loop", "none"]
# Budget cap: a row over N cores fails (`gate.py` on `observed_cores_peak`, `report.py` on
# `observed_cores_mean`, each above budget_cap(N)). Using fewer cores than N is the engine's
# choice and never fails a row.
BUDGET_SLACK = 1.05
# psutil reads Linux CPU time in 10 ms ticks: one tick per 0.25 s window is 0.04 cores.
PEAK_WINDOW_S = 0.25
PEAK_TICK_SLACK = 0.05


def budget_cap(cores: int) -> float:
    """Upper bound on `observed_cores_peak` (0.25 s windows) at a budget of `cores`."""
    return cores * BUDGET_SLACK + PEAK_TICK_SLACK


def callers_floor(callers: int) -> float:
    """Least `observed_cores_mean` of an unfiltered `1T/<callers>C` row: below it the callers ran
    one after another and the row does not show one query per core."""
    return 0.7 * callers


def min_batch(cores: int) -> int:
    """Smallest block size that counts as `nt_batch` at `cores`."""
    return max(8, cores)


@dataclass(frozen=True)
class EngineCapabilities:
    """How an engine spreads work over a core budget.

    `index_threshold_kb`: segments holding fewer FP32 vector bytes than this stay unindexed and are
    answered by an exact scan (Qdrant's `indexing_threshold`), so an ANN row on such a corpus is a
    scan under an ANN label. `expected_1t_exceptions` are the documented cases where an N-core
    row legitimately runs on about one core; the scaling floors do not apply to them.
    `holds_gil`: the Python binding keeps the GIL for a whole query call (measured: a second Python
    thread gets no time during the call), so callers in one process run one at a time."""

    supports_intra_query_mt: bool
    supports_inter_query_mt: bool
    batch_mode: BatchMode
    index_threshold_kb: int | None = None
    expected_1t_exceptions: tuple[str, ...] = ()
    concurrent_callers: bool = True
    holds_gil: bool = False

    def ineligible(self, track: Track) -> str | None:
        """Why this engine is not timed in `track`, or None when it is."""
        if track == "nt_q1" and not self.supports_intra_query_mt:
            return "one query runs on one thread (no intra-query parallelism)"
        if track == "nt_batch" and not self.supports_inter_query_mt:
            return "a block of queries runs on one thread"
        if track == "nt_batch" and self.batch_mode == "none":
            return "no batch path"
        if track == "nt_concurrent" and not self.concurrent_callers:
            return "one connection: concurrent callers would time its lock"
        if track == "nt_concurrent" and self.holds_gil:
            return "the Python binding holds the GIL during a query: callers in one process run one at a time"
        return None

    def fallback_exact(self, rows_per_segment: float, dim: int) -> bool:
        """True when segments of `rows_per_segment` FP32 rows of `dim` stay under the indexing threshold."""
        return self.index_threshold_kb is not None and rows_per_segment * dim * 4 < self.index_threshold_kb * 1024


_SPAN = "a filter whose allowed rows fall below 8,192 runs inline on the calling thread (SCAN_PAR_MIN_DOCS)"
CAPS: dict[str, EngineCapabilities] = {
    "ultrafine": EngineCapabilities(True, True, "native", expected_1t_exceptions=(_SPAN,)),
    "faiss_flat": EngineCapabilities(True, True, "native"),
    "faiss_hnsw": EngineCapabilities(False, True, "native"),
    "faiss_sq8": EngineCapabilities(False, True, "native"),
    "usearch_exact": EngineCapabilities(False, True, "native"),
    "usearch_hnsw": EngineCapabilities(False, True, "native"),
    "qdrant_edge": EngineCapabilities(True, True, "native", 10_000, (
        "a filter whose rows sit in one segment (1% clustered) searches that segment on one thread",),
        holds_gil=True),
    "qdrant_srv": EngineCapabilities(True, True, "native", 10_000),
    "zvec": EngineCapabilities(False, True, "thread_pool"),
    "pdx": EngineCapabilities(False, False, "none", holds_gil=True),
    "lancedb": EngineCapabilities(True, True, "loop"),
    "pgvector_exact": EngineCapabilities(True, True, "loop", concurrent_callers=False),
    "pgvector_hnsw": EngineCapabilities(False, False, "loop", concurrent_callers=False),
    "chroma": EngineCapabilities(False, True, "native"),
    "sqlite_vec": EngineCapabilities(False, False, "loop", concurrent_callers=False),
}

# Engine labels of archived rows that carry no `engine_family`, first match wins.
_LABELS: tuple[tuple[str, str], ...] = (
    (r"^ultrafine", "ultrafine"),
    (r"^FAISS .*HNSW", "faiss_hnsw"),
    (r"^FAISS .*SQ8", "faiss_sq8"),
    (r"^FAISS", "faiss_flat"),
    (r"^USearch .*exact", "usearch_exact"),
    (r"^USearch", "usearch_hnsw"),
    (r"^Qdrant Edge", "qdrant_edge"),
    (r"^Qdrant", "qdrant_srv"),
    (r"^zvec", "zvec"),
    (r"^PDX", "pdx"),
    (r"^LanceDB", "lancedb"),
    (r"^pgvector exact", "pgvector_exact"),
    (r"^pgvector", "pgvector_hnsw"),
    (r"^Chroma", "chroma"),
    (r"^sqlite-vec", "sqlite_vec"),
)


def family_of(label: str) -> str | None:
    """Capability family of an engine label, or None when no family matches."""
    return next((f for pat, f in _LABELS if re.search(pat, label)), None)


def track_of(cores: int, q: int, callers: int = 1) -> Track | None:
    """The track of a cell at a `cores` budget, or None when the cell belongs to no track."""
    if callers > 1:
        return "nt_concurrent" if cores > 1 and q == 1 else None
    if cores == 1:
        return "1t_q1" if q == 1 else None
    if q == 1:
        return "nt_q1"
    return "nt_batch" if q >= min_batch(cores) else None


def no_track(cores: int, q: int, callers: int) -> str:
    """Why `track_of(cores, q, callers)` is None."""
    if callers > 1:
        return f"{callers} callers at Q={q} on {cores} core(s): concurrent callers run at Q=1 on N > 1 cores"
    if cores == 1:
        return f"Q={q} on one core: the 1-core track is Q=1"
    return f"Q={q} on {cores} cores: a batch needs Q >= {min_batch(cores)}"


def legacy_track(threads: str, budget: int, q: int, callers: int = 1) -> tuple[Track | None, int]:
    """`(track, requested cores)` of an archived row without `track`: a `<T>T` label means T cores,
    `srv` (or no label) the run's budget."""
    m = re.fullmatch(r"(\d+)T(?:/\d+C)?", threads)
    cores = int(m.group(1)) if m else budget
    return track_of(cores, q, callers), cores
