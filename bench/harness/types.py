"""Frozen records passed between suites, the runner and adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
I64 = NDArray[np.int64]
Metric = Literal["cosine", "l2", "dot"]
Payload = Mapping[str, int | str]

# What an engine promises about its top-k, recorded on every row:
#   exact_int16_ref  every query equals the INT16 brute force (ultrafine; graded by `int16_ref`)
#   exact_fp32       a full FP32 scan (FAISS Flat, Qdrant exact, ...): ties and FP32 rounding aside
#   ann_rescore      approximate candidates re-scored in FP32
#   ann              approximate, no re-score
Exactness = Literal["exact_int16_ref", "exact_fp32", "ann_rescore", "ann"]
# How `ram_mb` was obtained: RAM (engine-reported resident bytes), DISK (bytes on disk, mmap'd or
# server-side), EST (computed from the stored representation).
Footprint = Literal["RAM", "DISK", "EST"]


@dataclass(frozen=True)
class Dataset:
    """`D` row `i` has id `i`; `payloads[i]` (when set) is its payload."""

    name: str
    D: F32
    Q: F32
    metric: Metric
    payloads: Sequence[Payload] | None = None

    @property
    def n(self) -> int:
        return int(self.D.shape[0])

    @property
    def dim(self) -> int:
        return int(self.D.shape[1])


@dataclass(frozen=True)
class QuerySet:
    """`timing` is `distinct` tiled to `n_timing` rows; rows `[0, n_distinct)` of `timing` are
    `distinct`, so predictions for them are graded and the tiled repeats are only timed."""

    distinct: F32
    timing: F32

    @staticmethod
    def tiled(Q: F32, n_timing: int | None = None) -> QuerySet:
        n_timing = len(Q) if n_timing is None else n_timing
        distinct = np.ascontiguousarray(Q[: min(len(Q), n_timing)], dtype=np.float32)
        timing = np.ascontiguousarray(np.resize(distinct, (n_timing, Q.shape[1])), dtype=np.float32)
        return QuerySet(distinct, timing)

    @property
    def n_distinct(self) -> int:
        return len(self.distinct)


Op = Literal["eq", "lt", "gte", "in"]


@dataclass(frozen=True)
class Cond:
    """`key op value`. A `str` value on `gte` / `lt` is an ISO-8601 UTC timestamp; adapters for
    engines without string ranges compare `<key minus "_at">_ts` against `date_int(value)`."""

    key: str
    op: Op
    value: int | str | tuple[str, ...]

    def numeric(self) -> Cond:
        """This condition with an ISO timestamp range rewritten to its `_ts` integer field."""
        if self.op in ("lt", "gte") and isinstance(self.value, str):
            return Cond(self.key.removesuffix("_at") + "_ts", self.op, date_int(self.value))
        return self

    def sql(self, numeric: bool) -> str:
        """SQL predicate (integer and string literals; `numeric` rewrites timestamp ranges)."""
        c = self.numeric() if numeric else self
        sym = {"eq": "=", "lt": "<", "gte": ">="}

        def lit(v: int | str) -> str:
            return str(v) if isinstance(v, int) else "'" + v.replace("'", "''") + "'"

        if c.op == "in":
            vals = c.value if isinstance(c.value, tuple) else (c.value,)
            return f"{c.key} IN ({', '.join(lit(v) for v in vals)})"
        assert not isinstance(c.value, tuple)
        return f"{c.key} {sym[c.op]} {lit(c.value)}"


@dataclass(frozen=True)
class Filter:
    """Rows where every `must` holds and, when `any_of` is non-empty, at least one of `any_of`.
    `allowed` is that row set, computed once by the suite: the oracle's domain and the id list
    for engines that filter by id (FAISS selectors, PDX, ultrafine `search_filtered`)."""

    name: str
    allowed: I64 | None = None
    must: tuple[Cond, ...] = ()
    any_of: tuple[Cond, ...] = ()

    @property
    def is_none(self) -> bool:
        return self.allowed is None

    def sql(self, numeric: bool) -> str | None:
        """`must AND (any_of OR ...)` as SQL, or None without conditions."""
        parts = [c.sql(numeric) for c in self.must]
        if self.any_of:
            parts.append("(" + " OR ".join(c.sql(numeric) for c in self.any_of) + ")")
        return " AND ".join(parts) or None


NO_FILTER = Filter("none")


def date_int(iso: str) -> int:
    """`"2024-01-01T00:00:00Z"` -> `20240101`."""
    return int(iso[:10].replace("-", ""))


@dataclass(frozen=True)
class Capabilities:
    """Fairness metadata an adapter states once and every row of that engine carries.

    `threads` is the row label ("1T", "4T", "srv" for a server sized by the core budget).
    `batch_method` says how a block of Q > 1 queries is sent: one native batch call, or a loop
    or thread pool over single-query calls. `storage` is how the timed index is held: "mmap"
    (read-only map of the files), "ram" (loaded or built in memory), "server". `reads` is the
    per-query FP32/exact-read estimate for engines without a certificate: "scan" (every allowed
    row) or a multiple of k (candidates re-scored in FP32; 0 for none)."""

    exactness: Exactness
    guarantee: str
    threads: str
    storage: Literal["mmap", "ram", "server"]
    batch_method: str = "one call per query"
    reads: Literal["scan"] | float = 0.0


@dataclass(frozen=True)
class BuildInfo:
    """`build_s` is the wall time of the first build (reused cache entries keep it) and
    `build_threads` the core budget that build ran under."""

    build_s: float
    build_threads: int | None
    ram_mb: float
    footprint: Footprint
    extra: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Timing:
    """One (engine, filter, batch size) measurement. Latencies are per call (one call = one block
    of `q` queries) over `passes` passes of the `n_timed` timing queries; `ms_per_query` amortises
    over all of them. `cores_used` is the CPU time
    of this process tree (this process plus servers it started) over the timed wall time, and
    `cores_peak` the highest such ratio over `capabilities.PEAK_WINDOW_S` windows of it.
    `prep_share` is request construction (outside the timer) over the timed time. `callers` is
    the number of Python threads issuing calls at once (`runner.timed`). `track` is the workload
    track (`capabilities.Track`) and `requested_cores` the core budget it ran under."""

    q: int
    n_timed: int
    passes: int
    n_graded: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    ms_per_query: float
    qps: float
    prep_share: float
    cores_used: float
    exact_set_fp32: float
    recall_fp32: float
    exact_set_ref: float | None
    recall_ref: float | None
    exact_reads: float
    callers: int = 1
    cores_peak: float = 0.0
    track: str = ""
    requested_cores: int = 0
