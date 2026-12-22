"""Built competitor indexes kept across core budgets and suites under bench/cache/idx.

The first build (at the widest budget, which runs first) is saved with its wall time and thread
count; later runs load it and report that build. Keys name the dataset, engine, parameters and
library version, so a version or parameter change builds a new entry. `BENCH_INDEX_CACHE` names
another directory (the gate uses an empty one, to check that a later budget builds nothing).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from .cores import max_cores
from .provenance import CACHE

INDEX_CACHE = Path(os.environ.get("BENCH_INDEX_CACHE") or CACHE / "idx")
T = TypeVar("T")


def warn_1t_build(label: str, build_threads: int | None) -> None:
    mc = max_cores()
    if build_threads == 1 and mc > 1:
        print(f"[cache] warning: building {label} at 1T on a {mc}-core host; run --cores {mc} first "
              "to build at max threads", file=sys.stderr, flush=True)


def _meta(path: Path) -> tuple[float, int | None] | None:
    if not path.exists():
        return None
    info = json.loads(path.read_text())
    return float(info["build_s"]), info.get("build_threads")


def _save_meta(path: Path, build_s: float, build_threads: int | None, **extra: object) -> None:
    path.write_text(json.dumps({"build_s": build_s, "build_threads": build_threads, **extra}))


def dir_cached(key: str, build: Callable[[Path], None], build_threads: int | None) -> tuple[Path, float, int | None]:
    """`(dir, build_s, build_threads)` for a directory-backed index; `build(dir)` fills `dir`
    when `key` has no completed build."""
    d = INDEX_CACHE / key
    if (m := _meta(d / "build.json")) is not None:
        return d, m[0], m[1]
    warn_1t_build(key, build_threads)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    build(d)
    build_s = time.perf_counter() - t0
    _save_meta(d / "build.json", build_s, build_threads)
    return d, build_s, build_threads


def cached(key: str, build: Callable[[], T], save: Callable[[T, Path], None], load: Callable[[Path], T],
           build_threads: int | None) -> tuple[T, float, int | None]:
    """`(index, build_s, build_threads)`: `load(dir)` when `key` was built before, else `build()`
    then `save(index, dir)`."""
    d = INDEX_CACHE / key
    if (m := _meta(d / "build.json")) is not None:
        return load(d), m[0], m[1]
    warn_1t_build(key, build_threads)
    t0 = time.perf_counter()
    idx = build()
    build_s = time.perf_counter() - t0
    d.mkdir(parents=True, exist_ok=True)
    save(idx, d)
    _save_meta(d / "build.json", build_s, build_threads)
    return idx, build_s, build_threads


def meta_path(key: str) -> Path:
    """Side-car metadata file for indexes that live elsewhere (Qdrant collections, Postgres tables)."""
    INDEX_CACHE.mkdir(parents=True, exist_ok=True)
    return INDEX_CACHE / f"{key}.json"


def dir_bytes(path: Path) -> int:
    """Total size of the regular files under `path`."""
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
