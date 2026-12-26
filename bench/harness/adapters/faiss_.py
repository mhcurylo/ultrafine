"""FAISS Flat (exact FP32), HNSW (M=32, efC=128) and SQ8 (raw, and with FP32 re-score of the
top `mult * k`). FAISS has no payload filters: every filtered call evaluates the filter over
`Columns`, builds an ID selector from the rows and searches, all inside the timer.
`activate` sets OpenMP threads (process-wide). FAISS parallelises Flat over queries and
inner products; SQ8 and HNSW parallelise over queries only, so a Q = 1 call runs on one thread.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import faiss
import numpy as np

from .. import cache
from ..columns import Columns
from ..types import F32, I64, BuildInfo, Capabilities, Dataset, Exactness, Filter
from . import Engine, ids

Req = tuple[F32, Filter, int]
Selector = Callable[[I64], Any]

SELECTOR_TRIALS = 3


def _metric(ds: Dataset) -> int:
    return int(faiss.METRIC_L2 if ds.metric == "l2" else faiss.METRIC_INNER_PRODUCT)


class Faiss(Engine[Req]):
    """`index.search(block, k, params)`; `ef` sets HNSW efSearch; `rescore` re-scores the top
    `rescore * k` candidates against `D` in FP32 (inside the timer).

    A flat index reads only the listed rows under `IDSelectorArray` and tests every row under
    `IDSelectorBitmap`, but only the second spreads a batch over the threads. Neither is faster
    for every filter and block size, so `prepare` times both once per pair and keeps the faster.
    The other indexes test single rows, which `IDSelectorArray` does in linear time: they use
    `IDSelectorBitmap`."""

    def __init__(self, index: Any, label: str, build: BuildInfo, ds: Dataset, omp: int, exactness: Exactness,
                 guarantee: str, threads: str | None = None, ef: int | None = None, rescore: int | None = None,
                 reads: Any = 0.0) -> None:
        caps = Capabilities(exactness, guarantee, threads or f"{omp}T", "ram",
                            batch_method="native search over the block (OpenMP over queries)", reads=reads)
        fam = ("faiss_hnsw" if isinstance(index, faiss.IndexHNSW)
               else "faiss_sq8" if isinstance(index, faiss.IndexScalarQuantizer) else "faiss_flat")
        super().__init__(label, caps, build, family=fam)
        self.index, self.ds, self.omp, self.ef, self.rescore = index, ds, omp, ef, rescore
        self.columns = Columns(ds.payloads or ())
        self._selector: dict[tuple[str, int], Selector] = {}

    def activate(self) -> None:
        faiss.omp_set_num_threads(self.omp)

    def _params(self, sel: Any) -> Any:
        if self.ef is None and sel is None:
            return None
        p: Any = faiss.SearchParameters() if self.ef is None else faiss.SearchParametersHNSW()
        if self.ef is not None:
            p.efSearch = self.ef
        if sel is not None:
            p.sel = sel
        return p

    def _bitmap(self, rows: I64) -> Any:
        member = np.zeros(self.ds.n, dtype=bool)
        member[rows] = True
        return faiss.IDSelectorBitmap(np.packbits(member, bitorder="little"))

    def _search(self, Qb: F32, flt: Filter, k: int, selector: Selector | None) -> Any:
        sel = None if selector is None else selector(self.columns.rows(flt))
        return self.index.search(Qb, k, params=self._params(sel))[1]

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Req:
        key = (flt.name, len(Qb))
        if flt.is_none or key in self._selector:
            return Qb, flt, k
        self.columns.prepare(flt)
        kinds: list[Selector] = [self._bitmap]
        if self.family == "faiss_flat":
            kinds.append(faiss.IDSelectorArray)
        best = [float("inf")] * len(kinds)
        for _ in range(SELECTOR_TRIALS):
            for i, kind in enumerate(kinds):
                t0 = time.perf_counter()
                self._search(Qb, flt, k, kind)
                best[i] = min(best[i], time.perf_counter() - t0)
        self._selector[key] = kinds[int(np.argmin(best))]
        return Qb, flt, k

    def run(self, req: Req) -> list[list[int]]:
        Qb, flt, k = req
        kk = min(self.ds.n, self.rescore * k) if self.rescore else k
        cand = self._search(Qb, flt, kk, None if flt.is_none else self._selector[flt.name, len(Qb)])
        if not self.rescore:
            return ids(cand)
        return [_rescore(self.ds, q, c, k) for q, c in zip(Qb, cand, strict=True)]


def _rescore(ds: Dataset, q: np.ndarray, cand: np.ndarray, k: int) -> list[int]:
    valid = cand[cand >= 0]
    if valid.size == 0:
        return []
    sub = ds.D[valid]
    take = min(k, valid.size)
    if ds.metric == "l2":
        diff = sub - q
        sc = -np.einsum("ij,ij->i", diff, diff)
    else:
        sc = sub @ q
    top = np.argpartition(sc, -take)[-take:]
    return [int(valid[j]) for j in top[np.argsort(-sc[top])]]


def flat(ds: Dataset) -> tuple[Any, BuildInfo]:
    t0 = time.perf_counter()
    ix = faiss.IndexFlatL2(ds.dim) if ds.metric == "l2" else faiss.IndexFlatIP(ds.dim)
    ix.add(ds.D)
    return ix, BuildInfo(time.perf_counter() - t0, 1, ds.D.nbytes / 1e6, "RAM")


def _cached(key: str, build: Any, cores: int, ram_mb: float) -> tuple[Any, BuildInfo]:
    ix, s, bt = cache.cached(
        f"faiss{faiss.__version__}_{key}", build,
        lambda i, d: faiss.write_index(i, str(d / "index.faiss")),
        lambda d: faiss.read_index(str(d / "index.faiss")),
        build_threads=cores,
    )
    return ix, BuildInfo(s, bt, ram_mb, "EST")


def hnsw(ds: Dataset, key: str, cores: int) -> tuple[Any, BuildInfo]:
    """HNSW-flat M=32 efC=128, built at `cores` OpenMP threads; cached under `faiss<version>_<key>`."""
    def build() -> Any:
        faiss.omp_set_num_threads(cores)
        h = faiss.IndexHNSWFlat(ds.dim, 32, _metric(ds))
        h.hnsw.efConstruction = 128
        h.add(ds.D)
        return h

    return _cached(key, build, cores, (ds.D.nbytes + ds.n * 32 * 2 * 4) / 1e6)


def sq8(ds: Dataset, key: str, cores: int) -> tuple[Any, BuildInfo]:
    def build() -> Any:
        faiss.omp_set_num_threads(cores)
        ix = faiss.IndexScalarQuantizer(ds.dim, faiss.ScalarQuantizer.QT_8bit, _metric(ds))
        ix.train(ds.D)
        ix.add(ds.D)
        return ix

    return _cached(key, build, cores, ds.n * ds.dim / 1e6)
