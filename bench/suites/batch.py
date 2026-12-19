"""Blocks of Q = 1, 8, 256 queries through each engine's own batch path: `batch_competitors.json`.

Filters: none, strided 1% `g == 0` (g = row % 100) and clustered 1% `c == 0` (c = row * 100 // n,
the first n/100 rows). `--queries` tiles the dataset's queries; only the distinct ones are graded
(`exset_queries`). Each row's `method` says how a Q > 1 block is sent. USearch has no filtered
search: unfiltered rows only. Qdrant server on ports 6343/6344.
"""

from __future__ import annotations

import argparse
import gc
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from harness import data
from harness.adapters import Engine
from harness.provenance import write_result
from harness.runner import log, measure, reference, row, take_skipped, want
from harness.types import NO_FILTER, Cond, Dataset, Filter, QuerySet

OUT = "batch_competitors.json"
MOD = 100


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("names", nargs="+", help="corpora in bench/cache, e.g. arxiv768_100k arxiv768_1m")
    ap.add_argument("--queries", type=int, default=1024)
    ap.add_argument("--batches", default="1,8,256")
    ap.add_argument("-k", type=int, default=10)


def filters(n: int) -> tuple[list[Filter], list[dict[str, int]]]:
    r = np.arange(n)
    g, c = r % MOD, r * MOD // n
    fs = [NO_FILTER,
          Filter("1%", np.flatnonzero(g == 0).astype(np.int64), (Cond("g", "eq", 0),)),
          Filter("1% clustered", np.flatnonzero(c == 0).astype(np.int64), (Cond("c", "eq", 0),))]
    return fs, [{"g": int(g[j]), "c": int(c[j])} for j in range(n)]


def engines(a: Any, ds: Dataset, cores: int, tmp: Path, srv: Any) -> list[Engine[Any]]:
    from harness.adapters import uf

    idx: dict[str, uf.PayloadKind] = {"g": "integer", "c": "integer"}
    st, b = uf.build_store(ds, tmp / "uf", idx)
    out: list[Engine[Any]] = [uf.Store(st, "ultrafine VerifiedStore (mmap)", b, cores, None)]
    name = ds.name
    if want(a, "FAISS", family=True):
        from harness.adapters import faiss_ as fa

        fl, fb = fa.flat(ds)
        h, hb = fa.hnsw(ds, f"hnsw_ip_m32_efc128_{name}", cores)
        out += [fa.Faiss(fl, "FAISS Flat (exact FP32)", fb, ds, cores, "exact_fp32", "Exact FP32", reads="scan"),
                fa.Faiss(h, "FAISS HNSW efS128", hb, ds, cores, "ann", "No (ANN)", ef=128)]
    if want(a, "PDX", family=True):
        from harness.adapters import pdx_

        for kind in ("f32", "sq8"):
            ix, pb = pdx_.ivf(ds, f"ivf_{kind}_cosine_{name}", kind, cores)
            out.append(pdx_.Pdx(ix, f"PDX IVF {kind.upper()} all probes", pb, cores))
    if want(a, "USearch", family=True):
        from harness.adapters import usearch_ as us

        u, ub = us.hnsw(ds, f"hnsw_ip_f32_m32_efc128_{name}", "f32", cores, ip=True)
        out.append(us.Hnsw(u, "USearch HNSW f32 efS128", ub, 128, cores))
    if want(a, "Qdrant Edge", family=True):
        from harness.adapters import qdrant_ as qd

        shard, eb, segs = qd.edge_shard(ds, f"bq_edge_{name}_gc", cores, idx)
        out += [qd.EdgeEngine(shard, "Qdrant Edge exact (FP32)", eb, cores, segs, exact=True),
                qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 3x", eb, cores, segs)]
    if want(a, "zvec", family=True):
        from harness.adapters import zvec_ as zv

        gc_ = {f: np.asarray([p[f] for p in ds.payloads or ()], dtype=np.int64) for f in ("g", "c")}
        zf, _, zfb = zv.collection(ds, f"bq_{name}_gc", "flat", cores, gc_)
        zh, _, zhb = zv.collection(ds, f"bq_{name}_gc", "hnsw_int8", cores, gc_)
        out += [zv.Zvec(zf, "zvec Flat (FP32)", zfb, cores, "exact_fp32", "Exact FP32", reads="scan"),
                zv.Zvec(zh, "zvec HNSW+INT8 ef128 3x", zhb, cores, "ann_rescore", "No (heuristic)", ef=128,
                        refine=3.0, reads=3.0)]
    if srv is not None:
        from harness.adapters import qdrant_ as qd

        col = f"bq_{name}_gc"
        qb, state = qd.collection(srv, ds, col, cores, idx, batch=10_000)
        out += [qd.ServerEngine(srv, col, "Qdrant exact (FP32, gRPC)", qb, state, exact=True),
                qd.ServerEngine(srv, col, "Qdrant HNSW+INT8 3x (gRPC)", qb, state)]
    return out


def main(a: Any, cores: int, desc: str) -> int:
    batches = [int(b) for b in a.batches.split(",")]
    rows: list[dict[str, Any]] = []
    srv = None
    if want(a, "Qdrant exact", family=True) or want(a, "Qdrant HNSW", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores, 6343, 6344)
    try:
        for name in a.names:
            base = data.npz(name)
            fs, payloads = filters(base.n)
            ds = Dataset(name, base.D, base.Q, "cosine", payloads)
            qs = QuerySet.tiled(ds.Q, a.queries)
            print(f"== {name}: n={ds.n} d={ds.dim} queries={len(qs.timing)} ({qs.n_distinct} distinct, graded) "
                  f"k={a.k} ({desc})", flush=True)
            ref = reference(ds, qs, a.k, fs)
            with tempfile.TemporaryDirectory(prefix=f"uf_batch_{name}_") as td:
                for eng in engines(a, ds, cores, Path(td), srv):
                    if not want(a, eng.label):
                        continue
                    for flt in fs:
                        if flt.allowed is not None and eng.label.startswith("USearch"):
                            continue
                        for t, _ in measure(eng, ref, flt, batches, callers=a.callers, cores=cores):
                            r = row(eng, t, flt, dataset=name, cores=cores)
                            r["exset_queries"] = t.n_graded
                            if t.q > 1:
                                r["method"] = r["batch_method"]
                                if "edge_segments" in r:
                                    r["method"] += f"; {r['edge_segments']} segments"
                            rows.append(r)
                            log(r)
            gc.collect()
    finally:
        if srv is not None:
            srv.stop()
    write_result(OUT, {"cores": cores, "k": a.k, "batches": batches, "rows": rows,
                       "skipped_ineligible": take_skipped()}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
