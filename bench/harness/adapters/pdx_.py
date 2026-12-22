"""cwida/PDX IVF (F32 or SQ8) with nprobe = every cluster. ADSampling prunes dimensions, so this
is not an exact scan. `pdxearch` takes 1D queries only: a block is a loop of `search` calls.
Filters go through `filtered_search(row_ids)`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .. import cache
from ..types import F32, BuildInfo, Capabilities, Dataset, Filter
from . import Engine

Req = tuple[F32, Any, int]


class Pdx(Engine[Req]):
    def __init__(self, ix: Any, label: str, build: BuildInfo, cores: int) -> None:
        super().__init__(label, Capabilities("ann", "No (ADSampling)", f"{cores}T", "ram",
                                             batch_method="loop over search (1D queries only)"), build, family="pdx")
        self.ix = ix
        self._allow: dict[str, Any] = {}

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Req:
        allow = None
        if flt.allowed is not None:
            allow = self._allow.get(flt.name)
            if allow is None:
                allow = self._allow[flt.name] = flt.allowed.astype(np.uint64)
        return Qb, allow, k

    def run(self, req: Req) -> list[list[int]]:
        Qb, allow, k = req
        npr = self.ix.num_clusters
        if allow is None:
            return [np.asarray(self.ix.search(q, k, nprobe=npr)[0]).astype(np.int64).tolist() for q in Qb]
        return [np.asarray(self.ix.filtered_search(q, k, allow, nprobe=npr)[0]).astype(np.int64).tolist() for q in Qb]


def ivf(ds: Dataset, key: str, kind: str, cores: int) -> tuple[Any, BuildInfo]:
    """`kind`: "f32" (`IndexPDXIVF`) or "sq8" (`IndexPDXIVFSQ8`); cached under `pdx_<key>`."""
    from pdxearch import IndexPDXIVF, IndexPDXIVFSQ8

    cls = IndexPDXIVF if kind == "f32" else IndexPDXIVFSQ8
    kw = {"num_dimensions": ds.dim, "distance_metric": "l2sq" if ds.metric == "l2" else ds.metric, "normalize": ds.metric == "cosine", "n_threads": cores}
    ix, s, bt = cached_cls(key, cls, kw, ds.D, cores)
    return ix, BuildInfo(s, bt, ds.n * ds.dim * (4 if kind == "f32" else 1) / 1e6, "EST")


def cached_cls(key: str, cls: Any, kwargs: Mapping[str, Any], D: F32, build_threads: int) -> tuple[Any, float, int | None]:
    """Any `pdxearch` index class built on `D`, cached under `pdx_<key>`; `(index, build_s, build_threads)`."""
    import pdxearch

    def build() -> Any:
        ix = cls(**kwargs)
        ix.build(D)
        return ix

    def load(d: Any) -> Any:
        ix = object.__new__(cls)
        ix._index = pdxearch.load_index(str(d / "index.pdx"))
        return ix

    return cache.cached(f"pdx_{key}", build, lambda i, d: i.save(str(d / "index.pdx")), load, build_threads=build_threads)
