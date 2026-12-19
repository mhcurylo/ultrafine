"""One module per engine family. Each opens or builds its index once (cached under bench/cache/idx)
and returns `Engine` objects, one per timed configuration over that index.

Rules every adapter keeps:
  - search requests return ids only: no payloads, no vectors;
  - request objects are built in `prepare`, outside the timer;
  - a server or background index is ready (status settled, every point indexed) before an
    `Engine` is returned;
  - a cached on-disk index is reopened read-only and memory-mapped when the engine supports it,
    and `Capabilities.storage` says which;
  - `Capabilities.batch_method` names how Q > 1 is sent (native batch call or a loop / pool);
  - every engine names its family in `capabilities.CAPS`, which decides its tracks; a
    `ThreadPoolExecutor` comes only from `Engine.pool`, so only `nt_batch` cells of
    `thread_pool` engines can reach one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, TypeVar

from ..capabilities import CAPS, EngineCapabilities, Track
from ..types import F32, BuildInfo, Capabilities, Filter

R = TypeVar("R")


class Engine(ABC, Generic[R]):
    """A timed configuration: `prepare(block, filter, k) -> request` (untimed), then
    `run(request) -> ids per query` (timed). A block holds 1 or more queries. `family` keys
    `capabilities.CAPS`; `track` is the track of the cell being timed, set by the runner."""

    def __init__(self, label: str, caps: Capabilities, build: BuildInfo, info: Mapping[str, Any] | None = None,
                 *, family: str) -> None:
        self.label = label
        self.caps = caps
        self.build = build
        self.family = family
        self.ecaps: EngineCapabilities = CAPS[family]
        self.info: dict[str, Any] = dict(info or {})
        self.track: Track | None = None
        self._pool: ThreadPoolExecutor | None = None
        # Exact reads per query from the engine's certificate, appended by `run` (ultrafine only).
        self.reads: list[int] = []

    def pool(self, workers: int) -> ThreadPoolExecutor:
        """The `workers`-thread pool of a `thread_pool` engine, inside an `nt_batch` cell only."""
        if self.ecaps.batch_mode != "thread_pool" or self.track != "nt_batch":
            raise RuntimeError(f"{self.label}: thread pool outside nt_batch (track {self.track}, "
                               f"batch_mode {self.ecaps.batch_mode})")
        if self._pool is None:
            self._pool = ThreadPoolExecutor(workers)
        return self._pool

    def activate(self) -> None:
        """Apply the settings this configuration needs (thread counts, ef, session SETs) and check
        the resulting plan. The runner calls it before the untimed warmup pass, and on every
        caller thread (thread-local settings such as OpenMP's thread count)."""

    @abstractmethod
    def prepare(self, Qb: F32, flt: Filter, k: int) -> R: ...

    @abstractmethod
    def run(self, req: R) -> list[list[int]]: ...


def ids(rows: Any) -> list[list[int]]:
    """`(n, k)` id array (or nested lists) to lists of ints, dropping FAISS's -1 padding."""
    return [[int(x) for x in r if int(x) >= 0] for r in rows]
