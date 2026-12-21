"""Engine wrappers for the invariance suite: cache-free, ids and scores only, fixed `k`.

Every wrapper ingests the same unit-norm f32 rows and scores by cosine (inner product on unit
vectors). Each wrapper module defines `make(threads: int, workdir: Path) -> Wrapper`; `threads`
is the thread count of the process (the runner has already called `cores.pin_cores(threads)`),
`workdir` an existing empty directory the wrapper may write to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
I64 = NDArray[np.int64]


class NotApplicable(Exception):
    """The engine has no native path for the requested operation; the message is the reason."""


@dataclass
class Hits:
    """Per query: `k` ids and their scores, higher is better, non-increasing along each row."""

    ids: list[list[int]] = field(default_factory=list)
    scores: list[list[float]] = field(default_factory=list)


class Wrapper(Protocol):
    name: str

    def build(self, D: F32, ids: I64) -> None:
        """Initial ingest of `D[j]` under id `ids[j]`, in row order, through the engine's bulk path."""

    def add(self, D: F32, ids: I64) -> None:
        """Insert `D[j]` under id `ids[j]` into the built index through the native insert path."""

    def delete(self, ids: I64) -> None:
        """Delete `ids` through the engine's native delete (tombstones where that is native)."""

    def compact(self) -> None:
        """Run the engine's native compaction. Raises `NotApplicable` when it has none."""

    def search(self, Q: F32, k: int, batch: bool) -> Hits:
        """`batch=False`: one single-query call per row. `batch=True`: one native batch call over
        all rows; raises `NotApplicable` when the engine has no native batch search."""

    def save(self, path: Path) -> None:
        """Persist to `path` (a directory that does not exist yet)."""

    def load(self, path: Path) -> None:
        """Replace this wrapper's index with the one saved at `path`, searching at `threads`."""

    def state_hash(self) -> str | None:
        """Hex fingerprint of the logical state, or `None` when the engine has none."""
