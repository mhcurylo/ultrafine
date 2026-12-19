"""LanceDB (in-process Rust core): Flat (exact FP32) and an ANN index, scalar indexes on payload
columns, SQL `where` with prefilter or postfilter. LanceDB's own pools read `LANCE_CPU_THREADS`
(set by the budget). A query builder is lazy and executes in `to_arrow()`, so building it is part
of the timed call; a block is a loop of single-query calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .. import cache
from ..types import F32, BuildInfo, Capabilities, Dataset, Exactness, Filter
from . import Engine


def db(ds: Dataset, key: str, cores: int, tables: Mapping[str, Callable[[Any], None]],
       scalar: Mapping[str, Literal["BTREE", "BITMAP"]] | None = None) -> tuple[Any, BuildInfo]:
    """Build (or reuse) `lance<version>_<key>` with one table per `tables` entry (the callable
    adds its vector index); `scalar` maps payload column -> "BTREE" | "BITMAP"."""
    import lancedb
    import pyarrow as pa

    def build(d: Path) -> None:
        cols: dict[str, Any] = {
            "id": pa.array(np.arange(ds.n, dtype=np.int64)),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(ds.D.reshape(-1), type=pa.float32()), ds.dim),
        }
        for f in scalar or {}:
            assert ds.payloads is not None
            cols[f] = pa.array([p[f] for p in ds.payloads])
        data = pa.table(cols)
        conn = lancedb.connect(str(d))
        for name, add_index in tables.items():
            t = conn.create_table(name, data=data, mode="overwrite")
            for f, kind in (scalar or {}).items():
                t.create_scalar_index(f, index_type=kind)
            add_index(t)

    d, s, bt = cache.dir_cached(f"lance{lancedb.__version__}_{key}", build, build_threads=cores)
    return lancedb.connect(str(d)), BuildInfo(s, bt, cache.dir_bytes(d) / 1e6, "DISK")


class Lance(Engine[Any]):
    """`tune(query_builder) -> query_builder` adds metric, nprobes, refine_factor."""

    def __init__(self, tbl: Any, label: str, build: BuildInfo, exactness: Exactness, guarantee: str,
                 tune: Callable[[Any], Any] = lambda q: q, prefilter: bool = True, threads: str = "auto",
                 reads: Any = 0.0) -> None:
        super().__init__(label, Capabilities(exactness, guarantee, threads, "mmap", reads=reads), build, family="lancedb")
        self.tbl, self.tune, self.prefilter = tbl, tune, prefilter

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        return Qb, flt.sql(numeric=False), k

    def run(self, req: Any) -> list[list[int]]:
        Qb, where, k = req
        out = []
        for q in Qb:
            # Lance 0.42 adds `_distance` to vector-search output regardless and warns once per
            # query when `select` omits it; naming it keeps the result and silences the warning.
            qb = self.tune(self.tbl.search(q)).limit(k).select(["id", "_distance"])
            if where is not None:
                qb = qb.where(where, prefilter=self.prefilter)
            out.append([int(x) for x in qb.to_arrow()["id"].to_pylist()])
        return out
