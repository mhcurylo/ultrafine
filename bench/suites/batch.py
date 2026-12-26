"""Blocks of Q = 1, 8 and 256 queries through each engine's own batch path, and Q = 1 from concurrent
callers (`--callers`): `batch_competitors.json`.

Filters: none and strided 1% `g == 0` (g = row % 100). `--queries` tiles the dataset's queries; the
first `EXACT_QUERIES` are graded (`exset_queries`) and are all an exact scan is timed on, per
caller too. Each row's `method` says how a Q > 1 block is sent. With `--callers N`, ultrafine and
FAISS Flat are also timed with one thread per query (`threads=1`), N callers filling the budget.

Every engine evaluates the filter inside the timer, FAISS in numpy (`harness/columns.py`).
Every index holds the payload index on `g`, for unfiltered rows as well (`payload_indexes`). The
arXiv 1M shard and collection are the ones `pareto` times (`edge_key`, `server_col`, `zvec_key`).
Qdrant server on ports 6343/6344.
"""

from __future__ import annotations

import argparse
import gc
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from harness import data
from harness.adapters import Engine
from harness.provenance import write_result
from harness.runner import log, measure, reference, row, take_skipped, want
from harness.types import NO_FILTER, Cond, Dataset, Filter, Payload, QuerySet

OUT = "batch_competitors.json"
MOD = 100
EXACT_QUERIES = 256
INDEXES = {"g": "integer"}


def edge_key(name: str) -> str:
    return f"bq_edge_{name}_g"


def server_col(name: str) -> str:
    return f"bq_{name}_g"


def zvec_key(name: str) -> str:
    return f"bq_{name}_g"


def payloads(n: int) -> list[Payload]:
    return [{"g": j % MOD} for j in range(n)]


def zvec_fields(n: int) -> dict[str, np.ndarray]:
    return {"g": np.arange(n, dtype=np.int64) % MOD}


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("names", nargs="+", help="corpora in bench/cache, e.g. arxiv768_100k arxiv768_1m")
    ap.add_argument("--queries", type=int, default=1024)
    ap.add_argument("--batches", default="1,8,256")
    ap.add_argument("-k", type=int, default=10)


def filters(n: int) -> list[Filter]:
    return [NO_FILTER, Filter("1%", np.arange(0, n, MOD, dtype=np.int64), (Cond("g", "eq", 0),))]


Group = Callable[[], list[Engine[Any]]]


def groups(a: Any, ds: Dataset, cores: int, tmp: Path, srv: Any) -> list[Group]:
    """One builder per build that engines share, in timing order. `main` builds, times and drops
    each group before the next: every arxiv768_1m engine alive at once takes about 28 GB of
    client RSS, which leaves the Qdrant server's segments too little page cache on a 32 GB VM."""
    from harness.adapters import uf

    idx: dict[str, uf.PayloadKind] = {"g": "integer"}
    # One thread per query: only the callers cell, where N callers fill the budget.
    one_thread = a.callers == cores > 1
    name = ds.name

    def ultrafine() -> list[Engine[Any]]:
        st, b = uf.build_store(ds, tmp / "uf", idx)
        out: list[Engine[Any]] = [uf.Store(st, "ultrafine VerifiedStore (mmap)", b, cores, None)]
        if one_thread:
            out.append(uf.Store(st, "ultrafine VerifiedStore (mmap), threads=1", b, cores, 1))
        return out

    out: list[Group] = [ultrafine]
    if want(a, "FAISS", family=True):
        from harness.adapters import faiss_ as fa

        def faiss_flat() -> list[Engine[Any]]:
            fl, fb = fa.flat(ds)
            configs = [("FAISS Flat (exact FP32)", cores)] + ([("FAISS Flat (exact FP32), threads=1", 1)] if one_thread else [])
            return [fa.Faiss(fl, lab, fb, ds, omp, "exact_fp32", "Exact FP32", reads="scan") for lab, omp in configs]

        def faiss_hnsw() -> list[Engine[Any]]:
            h, hb = fa.hnsw(ds, f"hnsw_ip_m32_efc128_{name}", cores)
            return [fa.Faiss(h, "FAISS HNSW efS128", hb, ds, cores, "ann", "No (ANN)", ef=128)]

        out.append(faiss_flat)
        if want(a, "FAISS HNSW efS128"):
            out.append(faiss_hnsw)
    if want(a, "Qdrant Edge", family=True):
        from harness.adapters import qdrant_ as qd

        def edge() -> list[Engine[Any]]:
            shard, eb, segs = qd.edge_shard(ds, edge_key(name), cores, INDEXES)
            return [qd.EdgeEngine(shard, "Qdrant Edge exact (FP32)", eb, cores, segs, exact=True),
                    qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 3x", eb, cores, segs)]

        out.append(edge)
    if want(a, "zvec", family=True):
        from harness.adapters import zvec_ as zv

        def zvec_hnsw() -> list[Engine[Any]]:
            zh, _, zhb = zv.collection(ds, zvec_key(name), "hnsw_int8", cores, zvec_fields(ds.n))
            return [zv.Zvec(zh, "zvec HNSW+INT8 ef128 3x", zhb, cores, "ann_rescore", "No (heuristic)", ef=128,
                            refine=3.0, reads=3.0)]

        out.append(zvec_hnsw)
    if srv is not None:
        from harness.adapters import qdrant_ as qd

        def server() -> list[Engine[Any]]:
            col = server_col(name)
            qb, state = qd.collection(srv, ds, col, cores, INDEXES, batch=10_000)
            return [qd.ServerEngine(srv, col, "Qdrant exact (FP32, gRPC)", qb, state, exact=True),
                    qd.ServerEngine(srv, col, "Qdrant HNSW+INT8 3x (gRPC)", qb, state)]

        out.append(server)
    return out


def main(a: Any, cores: int, desc: str) -> int:
    batches = [int(b) for b in a.batches.split(",")]
    rows: list[dict[str, Any]] = []
    srv = None
    if want(a, "Qdrant exact", family=True) or want(a, "Qdrant HNSW", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores, 6343, 6344, storage=qd.storage_dir("batch"))
    try:
        for name in a.names:
            base = data.npz(name)
            fs = filters(base.n)
            ds = Dataset(name, base.D, base.Q, "cosine", payloads(base.n))
            tiled = QuerySet.tiled(ds.Q, a.queries)
            qs = QuerySet(tiled.distinct[:EXACT_QUERIES], tiled.timing)
            print(f"== {name}: n={ds.n} d={ds.dim} queries={len(qs.timing)} ({qs.n_distinct} distinct, graded) "
                  f"k={a.k} ({desc})", flush=True)
            ref = reference(ds, qs, a.k, fs)

            def time_group(engs: list[Engine[Any]]) -> None:
                for eng in engs:
                    if not want(a, eng.label):
                        continue
                    timing = qs.timing[:EXACT_QUERIES] if eng.caps.exactness.startswith("exact") else qs.timing
                    sizes = [] if eng.caps.threads == "1T" and cores > 1 else batches
                    for flt in fs:
                        for t, _ in measure(eng, ref, flt, sizes, timing, callers=a.callers, cores=cores):
                            r = row(eng, t, flt, dataset=name, cores=cores)
                            r["exset_queries"] = t.n_graded
                            if t.q > 1:
                                r["method"] = r["batch_method"]
                                if "edge_segments" in r:
                                    r["method"] += f"; {r['edge_segments']} segments"
                            rows.append(r)
                            log(r)

            with tempfile.TemporaryDirectory(prefix=f"uf_batch_{name}_") as td:
                for build in groups(a, ds, cores, Path(td), srv):
                    time_group(build())
                    gc.collect()
    finally:
        if srv is not None:
            srv.stop()
    write_result(OUT, {"cores": cores, "k": a.k, "batches": batches, "rows": rows,
                       "skipped_ineligible": take_skipped()}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
