"""ultrafine `VerifiedIndex` and `VerifiedStore`, reopened memory-mapped from a saved directory.

`threads=1` runs every scan on the calling thread ("1T"); `threads=None` uses the budget's
rayon pool (`RAYON_NUM_THREADS = cores`). Q > 1 goes through the native `search_batch` /
`search_batch_filtered`. Exact reads come from each query's certificate. Store ids are the row
numbers as strings, and the store breaks score ties by id string, so a tie can differ from the
INT16 reference's row order (`"10" < "9"`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ultrafine_vec import VerifiedIndex, VerifiedStore

from ..types import F32, I64, BuildInfo, Capabilities, Cond, Dataset, Filter
from . import Engine

PayloadKind = Literal["integer", "float", "keyword", "datetime", "bool"]
GUARANTEE = "YES (Lean 0-ax)"


def filter_json(flt: Filter) -> str | None:
    if flt.is_none:
        return None

    def one(c: Cond) -> dict[str, Any]:
        if c.op == "in":
            return {"op": "in", "key": c.key, "values": list(c.value) if isinstance(c.value, tuple) else [c.value]}
        return {"op": c.op, "key": c.key, "value": c.value}

    parts = [one(c) for c in flt.must]
    if flt.any_of:
        parts.append({"op": "or", "filters": [one(c) for c in flt.any_of]})
    return json.dumps(parts[0] if len(parts) == 1 else {"op": "and", "filters": parts})


def _caps(threads: int | None, cores: int) -> Capabilities:
    return Capabilities("exact_int16_ref", GUARANTEE, "1T" if threads == 1 else f"{cores}T", "mmap",
                        batch_method="native search_batch")


class Store(Engine[tuple[F32, str | None, int]]):
    callers_ok = False  # one caller spreads each block over the thread budget
    def __init__(self, st: VerifiedStore, label: str, build: BuildInfo, cores: int, threads: int | None) -> None:
        super().__init__(label, _caps(threads, cores), build)
        self.st, self.threads = st, threads

    def prepare(self, Qb: F32, flt: Filter, k: int) -> tuple[F32, str | None, int]:
        return Qb, filter_json(flt), k

    def run(self, req: tuple[F32, str | None, int]) -> list[list[int]]:
        Qb, fj, k = req
        if len(Qb) == 1:
            hits, cert = self.st.search(Qb[0], k=k, filter_json=fj, threads=self.threads)
            self.reads.append(cert.exact_reads_performed)
            return [[int(h["id"]) for h in hits]]
        res = self.st.search_batch(Qb, k=k, filter_json=fj, threads=self.threads)
        self.reads += [c.exact_reads_performed for _, c in res]
        return [[int(h["id"]) for h in hits] for hits, _ in res]


class Index(Engine[tuple[F32, I64 | None, int]]):
    callers_ok = False  # one caller spreads each block over the thread budget
    def __init__(self, ix: VerifiedIndex, label: str, build: BuildInfo, cores: int, threads: int | None) -> None:
        super().__init__(label, _caps(threads, cores), build)
        self.ix, self.threads = ix, threads

    def prepare(self, Qb: F32, flt: Filter, k: int) -> tuple[F32, I64 | None, int]:
        return Qb, flt.allowed, k

    def run(self, req: tuple[F32, I64 | None, int]) -> list[list[int]]:
        Qb, allowed, k = req
        th = self.threads
        if len(Qb) == 1:
            ids, _, cert = (self.ix.search(Qb[0], k=k, threads=th) if allowed is None
                            else self.ix.search_filtered(Qb[0], allowed, k=k, threads=th))
            self.reads.append(cert.exact_reads_performed)
            return [ids.tolist()]
        I, _, certs = (self.ix.search_batch(Qb, k=k, threads=th) if allowed is None
                       else self.ix.search_batch_filtered(Qb, allowed, k=k, threads=th))
        self.reads += [c.exact_reads_performed for c in certs]
        return [[int(x) for x in r if x >= 0] for r in I]


def build_store(ds: Dataset, d: Path, indexes: Mapping[str, PayloadKind] | None = None,
                chunk: int = 25_000, cluster: str | None = None) -> tuple[VerifiedStore, BuildInfo]:
    """Upsert `ds` (ids = row numbers) with payload indexes, `cluster_by(cluster)` when set, save
    to `d`, reopen mmap. `build_s` covers upsert + index + cluster + save + reopen (`cluster_by_s`
    alone in `extra`); `ram_mb` is the quantized index size."""
    t0 = time.perf_counter()
    st = VerifiedStore(name=ds.name, dim=ds.dim, metric=ds.metric)
    for f, kind in (indexes or {}).items():
        st.create_payload_index(f, kind)
    for s in range(0, ds.n, chunk):
        e = min(ds.n, s + chunk)
        pl = None if ds.payloads is None else [dict(p) for p in ds.payloads[s:e]]
        st.upsert(ds.D[s:e], payloads=pl, ids=[str(i) for i in range(s, e)])
    extra: dict[str, object] = {}
    if cluster is not None:
        t1 = time.perf_counter()
        st.cluster_by(cluster)
        extra = {"cluster_by": cluster, "cluster_by_s": time.perf_counter() - t1}
    st.save(str(d))
    st.close()
    del st
    st = VerifiedStore.load(str(d), mmap=True)
    build_s = time.perf_counter() - t0
    if indexes and st.list_payload_indexes() != dict(indexes):
        raise RuntimeError(f"payload indexes after reload: {st.list_payload_indexes()} != {dict(indexes)}")
    if cluster is not None and st.cluster_key != cluster:
        raise RuntimeError(f"cluster key after reload: {st.cluster_key} != {cluster}")
    return st, BuildInfo(build_s, None, quantized_mb(ds), "EST", extra)


def quantized_mb(ds: Dataset) -> float:
    """INT8 codes + per-block scales + norms of the quantized index: `n (pad + 4 blocks + 12)`."""
    pad = (ds.dim + 31) // 32 * 32
    return ds.n * (pad + 4 * (pad // 32) + 12) / 1e6


def build_index(ds: Dataset, path: Path) -> tuple[VerifiedIndex, BuildInfo]:
    """`VerifiedIndex.from_numpy` with its exact store memory-mapped at `path` (cosine only)."""
    t0 = time.perf_counter()
    ix = VerifiedIndex.from_numpy(np.ascontiguousarray(ds.D), mmap_path=str(path))
    return ix, BuildInfo(time.perf_counter() - t0, None, ix.quantized_ram_bytes / 1e6, "RAM")


def engines(ds: Dataset, cores: int, tmp: Path, kind: Literal["index", "store"] = "store",
            indexes: Mapping[str, PayloadKind] | None = None, threads: tuple[int | None, ...] = (1, None)) -> list[Engine[Any]]:
    """One engine per `threads` entry over one built index (1T row dropped when `cores == 1`)."""
    ths = [t for t in threads if not (cores == 1 and t is None)]
    out: list[Engine[Any]] = []
    if kind == "index":
        ix, b = build_index(ds, tmp / f"{ds.name}_uf.bin")
        b = replace(b, build_threads=cores)
        out += [Index(ix, "ultrafine VerifiedIndex (ord, mmap)", b, cores, t) for t in ths]
    else:
        st, b = build_store(ds, tmp / f"{ds.name}_uf_store", indexes)
        b = replace(b, build_threads=cores)
        out += [Store(st, f"ultrafine VerifiedStore ({ds.metric}, mmap)", b, cores, t) for t in ths]
    return out
