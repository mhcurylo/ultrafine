"""zvec 0.9 (in-process): Flat FP32, HNSW-f32, HNSW+INT8 (M=32, efC=128), optionally with FP32
refine. Collections are built once into the index cache and reopened read-only, memory-mapped
(`mmap=False` loads them into RAM). zvec fixes `enable_mmap` when a collection is created and ignores
the value given to `open`, so each mode has its own collection. One `query` runs on the calling thread whatever
`query_threads` (1.00 cores at 1 or 4) and releases the GIL; `query([q1, q2])` fuses vector
fields into one ranking, so it is not a batch: Q > 1 dispatches the block over a `cores`-thread
pool. `zvec.init` takes one configuration per process.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .. import cache
from ..types import F32, BuildInfo, Capabilities, Cond, Dataset, Exactness, Filter
from . import Engine

FIELD = "emb"
INSERT_BATCH = 1024  # zvec rejects larger write batches
BATCH_METHOD = "ThreadPoolExecutor(cores) over query() (zvec has no multi-query batch API)"
_INIT: tuple[int, int] | None = None


def init(cores: int, query_threads: int | None = None) -> None:
    """`zvec.init(query_threads, optimize_threads=cores)`; a second call must agree."""
    global _INIT
    import zvec

    want = (cores if query_threads is None else query_threads, cores)
    if _INIT is None:
        zvec.init(query_threads=want[0], optimize_threads=want[1], log_level=zvec.LogLevel.WARN)
        _INIT = want
    elif _INIT[1] != cores or (query_threads is not None and _INIT[0] != query_threads):
        raise RuntimeError(f"zvec already initialised with (query, optimize) threads {_INIT}, asked for {want}")


def _index_param(kind: str, metric: str) -> Any:
    """Cosine corpora are unit norm, so cosine maps to inner product."""
    import zvec

    mt = zvec.MetricType.L2 if metric == "l2" else zvec.MetricType.IP
    if kind == "flat":
        return zvec.FlatIndexParam(metric_type=mt)
    if kind == "hnsw":
        return zvec.HnswIndexParam(metric_type=mt, m=32, ef_construction=128)
    if kind == "hnsw_int8":
        return zvec.HnswIndexParam(metric_type=mt, m=32, ef_construction=128, quantize_type=zvec.QuantizeType.INT8)
    raise ValueError(kind)


def open_collection(path: Path, mmap: bool) -> Any:
    """Open read-only; raises if the collection was created in the other `enable_mmap` mode."""
    import zvec

    col = zvec.open(str(path), zvec.CollectionOption(read_only=True, enable_mmap=mmap))
    if col.option.enable_mmap != mmap:
        raise RuntimeError(f"zvec collection {path} has enable_mmap={col.option.enable_mmap}, asked for {mmap}")
    return col


def collection(ds: Dataset, key: str, kind: str, cores: int, int_fields: Mapping[str, np.ndarray] | None = None,
               mmap: bool = True) -> tuple[Any, Path, BuildInfo]:
    """`(collection, dir, build)`: ids `"0".."n-1"`, an inverted index per integer field, built
    and optimized with `cores` threads under `zvec<version>_<kind>_<key>` (`_ram` appended for
    `mmap=False`), opened read-only."""
    from importlib.metadata import version

    import zvec

    init(cores)
    fields = dict(int_fields or {})

    def build(d: Path) -> None:
        schema = zvec.CollectionSchema(
            name="docs",
            fields=[zvec.FieldSchema(f, zvec.DataType.INT32, index_param=zvec.InvertIndexParam(enable_range_optimization=True))
                    for f in fields],
            vectors=[zvec.VectorSchema(FIELD, zvec.DataType.VECTOR_FP32, ds.dim, index_param=_index_param(kind, ds.metric))],
        )
        col = zvec.create_and_open(str(d / "col"), schema, zvec.CollectionOption(read_only=False, enable_mmap=mmap))
        for s in range(0, ds.n, INSERT_BATCH):
            docs = [zvec.Doc(id=str(i), vectors={FIELD: ds.D[i]}, fields={f: int(v[i]) for f, v in fields.items()})
                    for i in range(s, min(ds.n, s + INSERT_BATCH))]
            for st in col.insert(docs):
                if not st.ok():
                    raise RuntimeError(f"zvec insert failed: {st}")
        col.optimize(zvec.OptimizeOption(concurrency=cores))
        col.flush()
        col.close()

    d, s, bt = cache.dir_cached(f"zvec{version('zvec')}_{kind}_{key}{'' if mmap else '_ram'}", build, build_threads=cores)
    col = open_collection(d / "col", mmap)
    return col, d / "col", BuildInfo(s, bt, cache.dir_bytes(d / "col") / 1e6, "DISK")


def expr(flt: Filter, rewrite: Callable[[Cond], Cond] | None = None) -> str | None:
    """zvec filter expression for integer `must` conditions joined by AND (`"g = 0"`,
    `"tenant = 3 AND cat < 10"`, `"tenant IN (1, 2)"`). `rewrite` maps each condition first
    (e.g. a keyword tenant name to its integer field value)."""
    if flt.is_none:
        return None
    if not flt.must or flt.any_of:
        raise ValueError(f"zvec adapter: AND of eq/lt/gte/in conditions only, got {flt}")

    def one(c: Cond) -> str:
        c = (rewrite(c) if rewrite else c).numeric()
        if c.op == "in":
            vals = c.value if isinstance(c.value, tuple) else (c.value,)
            return f"{c.key} IN ({', '.join(str(v) for v in vals)})"
        return f"{c.key} {dict(eq='=', lt='<', gte='>=')[c.op]} {c.value}"

    return " AND ".join(one(c) for c in flt.must)


class Zvec(Engine[Any]):
    def __init__(self, col: Any, label: str, build: BuildInfo, cores: int, exactness: Exactness, guarantee: str,
                 ef: int | None = None, refine: float | None = None, reads: Any = 0.0, storage: Any = "mmap",
                 rewrite: Callable[[Cond], Cond] | None = None) -> None:
        super().__init__(label, Capabilities(exactness, guarantee, f"{cores}T", storage, batch_method=BATCH_METHOD,
                                             reads=reads), build, family="zvec")
        import zvec

        self.col, self.rewrite = col, rewrite
        self.param = (None if ef is None else zvec.HnswQueryParam(ef=ef) if refine is None
                      else zvec.HnswQueryParam(ef=ef, is_using_refiner=True, scale_factor=refine))
        self.cores = cores

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        import zvec

        return [zvec.Query(field_name=FIELD, vector=q, param=self.param) for q in Qb], expr(flt, self.rewrite), k

    def _one(self, zq: Any, f: str | None, k: int) -> list[int]:
        return [int(doc.id) for doc in self.col.query(zq, topk=k, filter=f, output_fields=[])]

    def run(self, req: Any) -> list[list[int]]:
        zqs, f, k = req
        if len(zqs) == 1:
            return [self._one(zqs[0], f, k)]
        return list(self.pool(self.cores).map(lambda zq: self._one(zq, f, k), zqs))
