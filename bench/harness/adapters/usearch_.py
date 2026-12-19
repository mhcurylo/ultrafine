"""USearch exact scan (`usearch.index.search(..., exact=True)`) and HNSW (M=32, efC=128) in f32
or i8. `activate` sets `expansion_search`. No filtered search API: unfiltered rows only."""

from __future__ import annotations

from typing import Any

import numpy as np
from usearch.compiled import MetricKind, ScalarKind
from usearch.index import Index
from usearch.index import search as brute

from .. import cache
from ..types import F32, BuildInfo, Capabilities, Dataset, Filter
from . import Engine

Req = tuple[F32, int]


def _metric(ds: Dataset) -> Any:
    return MetricKind.L2sq if ds.metric == "l2" else MetricKind.Cos


def _keys(m: Any, n_q: int) -> list[list[int]]:
    return [[int(x) for x in r] for r in np.atleast_2d(np.asarray(m.keys)).reshape(n_q, -1)]


class Exact(Engine[Req]):
    def __init__(self, ds: Dataset, label: str, threads: int) -> None:
        super().__init__(label, Capabilities("exact_fp32", "Exact FP32", f"{threads}T", "ram",
                                             batch_method="native search over the block", reads="scan"),
                         BuildInfo(0.0, threads, ds.D.nbytes / 1e6, "RAM"), family="usearch_exact")
        self.ds, self.threads = ds, threads

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Req:
        assert flt.is_none, "USearch: unfiltered only"
        return Qb, k

    def run(self, req: Req) -> list[list[int]]:
        Qb, k = req
        q = Qb[0] if len(Qb) == 1 else Qb
        return _keys(brute(self.ds.D, q, k, _metric(self.ds), exact=True, threads=self.threads), len(Qb))


class Hnsw(Engine[Req]):
    def __init__(self, ix: Any, label: str, build: BuildInfo, ef: int, threads: int) -> None:
        super().__init__(label, Capabilities("ann", "No (ANN)", f"{threads}T", "ram",
                                             batch_method="native search over the block"), build, family="usearch_hnsw")
        self.ix, self.ef, self.threads = ix, ef, threads

    def activate(self) -> None:
        self.ix.expansion_search = self.ef

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Req:
        assert flt.is_none, "USearch: unfiltered only"
        return Qb, k

    def run(self, req: Req) -> list[list[int]]:
        Qb, k = req
        q = Qb[0] if len(Qb) == 1 else Qb
        return _keys(self.ix.search(q, k, threads=self.threads), len(Qb))


def hnsw(ds: Dataset, key: str, dtype: str, cores: int, ip: bool = False) -> tuple[Any, BuildInfo]:
    """Cached under `usearch<version>_<key>`; built with `cores` threads. `ip` builds with inner
    product instead of cosine (same ranking on unit-norm rows)."""
    import usearch

    def make() -> Any:
        return Index(ndim=ds.dim, metric=MetricKind.IP if ip else _metric(ds),
                     dtype=ScalarKind.F32 if dtype == "f32" else ScalarKind.I8,
                     connectivity=32, expansion_add=128, expansion_search=64)

    def build() -> Any:
        i = make()
        i.add(np.arange(ds.n, dtype=np.uint64), ds.D, threads=cores)
        return i

    def load(d: Any) -> Any:
        i = make()
        i.load(str(d / "index.usearch"))
        return i

    ix, s, bt = cache.cached(f"usearch{usearch.__version__}_{key}", build,
                             lambda i, d: i.save(str(d / "index.usearch")), load, build_threads=cores)
    return ix, BuildInfo(s, bt, float(ix.memory_usage) / 1e6, "RAM")
