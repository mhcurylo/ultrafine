"""Chroma 1.5 persistent HNSW (space "ip", M=32, construction_ef=128, search_ef=128,
`num_threads = cores`; Chroma's default is every core). `where` filters; `include=[]` returns ids
only. A block is sent as one `query(query_embeddings=block)`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import cache
from ..types import F32, BuildInfo, Capabilities, Cond, Dataset, Filter
from . import Engine


def collection(ds: Dataset, key: str, cores: int, ef_construction: int = 128) -> tuple[Any, BuildInfo]:
    import chromadb

    def build(d: Path) -> None:
        col = chromadb.PersistentClient(path=str(d)).create_collection(
            name="docs", metadata={"hnsw:space": "ip", "hnsw:M": 32, "hnsw:construction_ef": ef_construction,
                                   "hnsw:search_ef": 128, "hnsw:num_threads": cores})
        for s in range(0, ds.n, 5000):
            e = min(ds.n, s + 5000)
            col.add(ids=[str(i) for i in range(s, e)], embeddings=ds.D[s:e].tolist(),
                    metadatas=None if ds.payloads is None else [dict(p) for p in ds.payloads[s:e]])

    d, s, bt = cache.dir_cached(f"chroma{chromadb.__version__}_{key}", build, build_threads=cores)
    return chromadb.PersistentClient(path=str(d)).get_collection("docs"), BuildInfo(s, bt, cache.dir_bytes(d) / 1e6, "DISK")


def where(flt: Filter) -> dict[str, Any] | None:
    if flt.is_none:
        return None

    def one(c: Cond) -> dict[str, Any]:
        c = c.numeric()
        op = {"eq": "$eq", "lt": "$lt", "gte": "$gte", "in": "$in"}[c.op]
        return {c.key: {op: list(c.value) if isinstance(c.value, tuple) else c.value}}

    parts = [one(c) for c in flt.must]
    if flt.any_of:
        parts.append({"$or": [one(c) for c in flt.any_of]})
    return parts[0] if len(parts) == 1 else {"$and": parts}


class Chroma(Engine[Any]):
    def __init__(self, col: Any, label: str, build: BuildInfo, cores: int) -> None:
        super().__init__(label, Capabilities("ann", "No (ANN)", f"{cores}T", "mmap",
                                             batch_method="query(query_embeddings=block)"), build, family="chroma")
        self.col = col

    def prepare(self, Qb: F32, flt: Filter, k: int) -> Any:
        return Qb.tolist(), where(flt), k

    def run(self, req: Any) -> list[list[int]]:
        qs, w, k = req
        return [[int(x) for x in r] for r in self.col.query(query_embeddings=qs, n_results=k, where=w, include=[])["ids"]]
