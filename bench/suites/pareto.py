"""Single-query frontier, Q = 1 per call: `v2_standalone_pareto.json`.

Corpora: arXiv 100k x 768d and DBpedia 100k x 1536d (100 q each); unless `--skip-1m`, SIFT-1M (L2,
500 q) and arXiv 1M x 768d (200 q). Every row is graded against the f64 oracle and the INT16
reference (`ref_kind` "int16").

Qdrant and zvec graphs are plain, except on arXiv 1M: there they are the payload-indexed builds
`batch` times (`payload_indexes` in each row), so an index of 1M rows is built once per machine and
its rows agree between the two suites. The Qdrant server runs on arXiv 1M only.
"""

from __future__ import annotations

import argparse
import gc
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from harness import data, metrics
from harness.adapters import Engine
from harness.provenance import write_result
from harness.runner import Reference, log, measure, reference, row, take_skipped, want
from harness.types import NO_FILTER, Dataset, QuerySet
from suites import batch

OUT = "v2_standalone_pareto.json"
K = 10
ARXIV_1M = "arxiv768_1m"


def arxiv_1m() -> Dataset:
    ds = data.npz(ARXIV_1M, 200, label="arxiv_1m_768d")
    return replace(ds, payloads=batch.payloads(ds.n))


SMALL: list[tuple[str, Callable[[], Dataset]]] = [
    ("arxiv_100k_768d", lambda: data.npz("arxiv768_100k", label="arxiv_100k_768d")),
    ("dbpedia_100k_1536d", lambda: data.npz("dbpedia1536_100k", label="dbpedia_100k_1536d"))]
LARGE: list[tuple[str, Callable[[], Dataset]]] = [("sift_1m_128d_l2", lambda: data.sift(500)), ("arxiv_1m_768d", arxiv_1m)]


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--skip-1m", action="store_true", help="skip the 1M corpora")
    ap.add_argument("--suites", default="", help="comma-separated corpus names (default: all)")


class Ctx:
    def __init__(self, a: Any, cores: int, ds: Dataset, ref: Reference, rows: list[dict[str, Any]], tmp: Path) -> None:
        self.a, self.cores, self.ds, self.ref, self.rows, self.tmp = a, cores, ds, ref, rows, tmp
        self.meta = {"suite": ds.name, "n_docs": ds.n, "dim": ds.dim, "metric": ds.metric,
                     "n_queries": ref.qs.n_distinct, "k": K, "ref_kind": "int16"}
        # The payload-indexed builds shared with `batch`; None: plain graphs.
        self.indexes = batch.INDEXES if ds.payloads is not None else None

    def run(self, engs: Iterable[Engine[Any]]) -> None:
        for eng in engs:
            if not want(self.a, eng.label):
                continue
            for t, preds in measure(eng, self.ref, cores=self.cores):
                r = row(eng, t, NO_FILTER, **self.meta)
                gt = self.ref.fp[NO_FILTER.name]
                r["ndcg_fp32"] = metrics.ndcg_vs(preds, gt)
                self.rows.append(r)
                log(r)
        gc.collect()


def ultrafine(c: Ctx) -> None:
    from harness.adapters import uf

    if c.ds.metric == "cosine":
        c.run(uf.engines(c.ds, c.cores, c.tmp, "index"))
        if c.ds.n <= 100_000:
            c.run(uf.engines(c.ds, c.cores, c.tmp, "store"))
    else:
        c.run(uf.engines(c.ds, c.cores, c.tmp, "store"))


def faiss_rows(c: Ctx) -> None:
    from harness.adapters import faiss_ as fa

    ds = c.ds
    fl, b = fa.flat(ds)
    kind = "L2" if ds.metric == "l2" else "IP"
    n = c.cores
    c.run([fa.Faiss(fl, f"FAISS IndexFlat{kind} (FP32)", b, ds, n, "exact_fp32", "Exact FP32", reads="scan")])
    del fl
    label = f"FAISS SQ8 + 3x rescore (top-{K * 3})"
    if not want(c.a, label):
        return
    sq, b = fa.sq8(ds, f"sq8_{ds.metric}_{ds.name}", c.cores)
    # SQ8 parallelises over queries only: a Q = 1 search runs on one thread at any omp setting,
    # so its Q = 1 rows come from the 1-core budget (`capabilities.CAPS["faiss_sq8"]`).
    e = fa.Faiss(sq, label, b, ds, n, "ann_rescore", "No (heuristic)", rescore=3, reads=3.0)
    e.info.update(omp_threads=n, q1_threads_used=1)
    c.run([e])


def hnsw_built(system: str, indexed: int) -> bool:
    """Qdrant keeps segments under its default `indexing_threshold` (10,000 KB of vectors) plain
    and answers them by FP32 full scan with no INT8 copy, so on a corpus that small the
    HNSW+INT8 rows would repeat the exact row under an ANN label."""
    if indexed == 0:
        print(f"  [{system}] 0 vectors HNSW-indexed (below indexing_threshold): HNSW+INT8 rows skipped", flush=True)
    return indexed > 0


def edge_rows(c: Ctx) -> None:
    from harness.adapters import qdrant_ as qd

    key = f"hnsw_{c.ds.metric}_m32_efc128_int8_{c.ds.name}" if c.indexes is None else batch.edge_key(ARXIV_1M)
    shard, b, segs = qd.edge_shard(c.ds, key, c.cores, c.indexes, one_core=True)
    if hnsw_built("Qdrant Edge", int(shard.info().indexed_vectors_count)):
        c.run([qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 (rescore=3x)", b, c.cores, segs)])
    shard.close()


def zvec_rows(c: Ctx) -> None:
    from harness.adapters import zvec_ as zv

    key, fields = (c.ds.name, None) if c.indexes is None else (batch.zvec_key(ARXIV_1M), batch.zvec_fields(c.ds.n))
    col, _, b = zv.collection(c.ds, key, "hnsw_int8", c.cores, fields)
    c.run([zv.Zvec(col, "zvec HNSW+INT8 (ef=128, refine=3x)", b, c.cores, "ann_rescore", "No (heuristic)", ef=128,
                   refine=3.0, reads=3.0)])
    col.close()


def pdx_rows(c: Ctx) -> None:
    from harness.adapters import pdx_

    for kind in ("f32", "sq8"):
        ix, b = pdx_.ivf(c.ds, f"ivf_{kind}_{c.ds.metric}_{c.ds.name}", kind, c.cores)
        c.run([pdx_.Pdx(ix, f"PDX IVF {kind.upper()} all probes", b, c.cores)])
        del ix


def server_rows(c: Ctx) -> dict[str, float]:
    """HNSW rows of the server over the collection `batch` times; the server's gRPC ping."""
    from harness.adapters import qdrant_ as qd

    srv = qd.Server(c.cores, storage=qd.storage_dir("batch"))
    try:
        col = batch.server_col(ARXIV_1M)
        b, state = qd.collection(srv, c.ds, col, c.cores, c.indexes, batch=10_000)
        print(f"  [qdrant ready] {state}", flush=True)
        c.run([qd.ServerEngine(srv, col, "Qdrant 1.20 HNSW+INT8 (rescore=3x)", b, state)])
        return srv.ping
    finally:
        srv.stop()


def main(a: Any, cores: int, desc: str) -> int:
    corpora = SMALL + ([] if a.skip_1m else LARGE)
    only = {s for s in a.suites.split(",") if s}
    rows: list[dict[str, Any]] = []
    ping: dict[str, float] = {}
    steps: list[Callable[[Ctx], None]] = [ultrafine]
    for fam, fn in (("FAISS", faiss_rows), ("Qdrant Edge", edge_rows), ("zvec", zvec_rows), ("PDX", pdx_rows)):
        if want(a, fam, family=True):
            steps.append(fn)
    with tempfile.TemporaryDirectory(prefix="uf_pareto_") as td:
        for name, load in corpora:
            if only and name not in only:
                continue
            ds = load()
            qs = QuerySet.tiled(ds.Q)
            print(f"\n== {name}: n={ds.n:,} d={ds.dim} {ds.metric} q={qs.n_distinct} k={K} ({desc})", flush=True)
            c = Ctx(a, cores, ds, reference(ds, qs, K), rows, Path(td))
            for step in steps:
                step(c)
            if c.indexes is not None and want(a, "Qdrant 1.20", family=True):
                ping = server_rows(c)
            del ds, c
            gc.collect()
    write_result(OUT, {"qdrant_grpc_ping": ping, "rows": rows, "skipped_ineligible": take_skipped()}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
