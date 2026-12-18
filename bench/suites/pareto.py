"""Exactness vs speed / RAM frontier, Q = 1 per call: `v2_standalone_pareto.json`.

Corpora: BEIR scifact (5,183 x 384d, 300 q, qrel nDCG@10), arXiv 100k x 768d and DBpedia 100k x
1536d (100 q each); unless `--skip-1m`, SIFT-1M (L2, 500 q), arXiv 1M x 768d and DBpedia 500k x
1536d (200 q). Every row is graded against the f64 oracle; cosine rows also against the INT16
reference (`ref_kind` "int16"); L2 rows carry `exact_set_ref` = set equality with the f64 top-k
(`ref_kind` "fp64"). Exact competitor scans (FAISS Flat aside) run on corpora up to 100k only.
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
from harness.provenance import CACHE, write_result
from harness.runner import Reference, log, measure, reference, row, want
from harness.types import NO_FILTER, Dataset, Exactness, QuerySet

OUT = "v2_standalone_pareto.json"
K = 10
SMALL: list[tuple[str, Callable[[], Dataset]]] = [("scifact_384d", lambda: data.npz(data.SCIFACT, label="scifact_384d")),
         ("arxiv_100k_768d", lambda: data.npz("arxiv768_100k", label="arxiv_100k_768d")),
         ("dbpedia_100k_1536d", lambda: data.npz("dbpedia1536_100k", label="dbpedia_100k_1536d"))]
LARGE: list[tuple[str, Callable[[], Dataset]]] = [("sift_1m_128d_l2", lambda: data.sift(500)),
         ("arxiv_1m_768d", lambda: data.npz("arxiv768_1m", 200, label="arxiv_1m_768d")),
         ("dbpedia_500k_1536d", lambda: data.npz("dbpedia1536_500k", 200, label="dbpedia_500k_1536d"))]


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--skip-1m", action="store_true", help="skip the 500k / 1M corpora")
    ap.add_argument("--suites", default="", help="comma-separated corpus names (default: all)")


class Ctx:
    def __init__(self, a: Any, cores: int, ds: Dataset, ref: Reference, rows: list[dict[str, Any]], tmp: Path) -> None:
        self.a, self.cores, self.ds, self.ref, self.rows, self.tmp = a, cores, ds, ref, rows, tmp
        self.th = [1] if ds.n < 8192 or cores == 1 else [1, cores]
        self.meta = {"suite": ds.name, "n_docs": ds.n, "dim": ds.dim, "metric": ds.metric,
                     "n_queries": ref.qs.n_distinct, "k": K, "ref_kind": "fp64" if ds.metric == "l2" else "int16"}
        self.beir: tuple[list[str], list[str], dict[str, dict[str, int]]] | None = None

    def run(self, engs: Iterable[Engine[Any]]) -> None:
        for eng in engs:
            if not want(self.a, eng.label):
                continue
            for t, preds in measure(eng, self.ref):
                r = row(eng, t, NO_FILTER, **self.meta)
                gt = self.ref.fp[NO_FILTER.name]
                r["ndcg_fp32"] = metrics.ndcg_vs(preds, gt)
                if self.ds.metric == "l2":
                    r["exact_set_ref"], r["recall_ref"] = metrics.set_match(preds, gt), r["recall_fp32"]
                if self.beir is not None:
                    r["beir_ndcg10"] = data.beir_ndcg10(preds, *self.beir, K)
                self.rows.append(r)
                log(r)
        gc.collect()


def ultrafine(c: Ctx) -> None:
    from harness.adapters import uf

    if c.ds.metric == "cosine":
        c.run(uf.engines(c.ds, c.cores, c.tmp, "index", threads=tuple(1 if t == 1 else None for t in c.th)))
        if c.ds.n <= 100_000:
            c.run(uf.engines(c.ds, c.cores, c.tmp, "store", threads=(1,) if c.ds.n < 8192 else (None,)))
    else:
        c.run(uf.engines(c.ds, c.cores, c.tmp, "store", threads=tuple(1 if t == 1 else None for t in c.th)))


def faiss_rows(c: Ctx) -> None:
    from harness.adapters import faiss_ as fa

    ds = c.ds
    fl, b = fa.flat(ds)
    kind = "L2" if ds.metric == "l2" else "IP"
    c.run(fa.Faiss(fl, f"FAISS IndexFlat{kind} (FP32)", b, ds, n, "exact_fp32", "Exact FP32", reads="scan") for n in c.th)
    del fl
    sq, b = fa.sq8(ds, f"sq8_{ds.metric}_{ds.name}", c.cores)
    for n in c.th:
        # SQ8 parallelises over queries only: a Q = 1 search runs on one thread at any omp setting.
        engs = [fa.Faiss(sq, "FAISS SQ8 (raw INT8)", b, ds, n, "ann", "No")]
        engs += [fa.Faiss(sq, f"FAISS SQ8 + {m}x rescore (top-{min(ds.n, K * m)})", b, ds, n, "ann_rescore",
                          "No (heuristic)", rescore=m, reads=float(m)) for m in (3, 5)]
        for e in engs:
            e.info.update(omp_threads=n, q1_threads_used=1)
        c.run(engs)


def usearch_rows(c: Ctx) -> None:
    from harness.adapters import usearch_ as us

    if c.ds.name == "scifact_384d":
        c.run(us.Exact(c.ds, "USearch exact f32", n) for n in c.th)
    for dt in ("f32", "i8"):
        ix, b = us.hnsw(c.ds, f"hnsw_{c.ds.metric}_{dt}_m32_efc128_{c.ds.name}", dt, c.cores)
        c.run(us.Hnsw(ix, f"USearch HNSW-{dt} (M=32, efS={ef})", b, ef, 1) for ef in (16, 64, 128))


def hnsw_built(system: str, indexed: int) -> bool:
    """Qdrant keeps segments under its default `indexing_threshold` (10,000 KB of vectors) plain
    and answers them by FP32 full scan with no INT8 copy, so on a corpus that small the
    HNSW+INT8 rows would repeat the exact row under an ANN label."""
    if indexed == 0:
        print(f"  [{system}] 0 vectors HNSW-indexed (below indexing_threshold): HNSW+INT8 rows skipped", flush=True)
    return indexed > 0


def edge_rows(c: Ctx) -> None:
    from harness.adapters import qdrant_ as qd

    shard, b, segs = qd.edge_shard(c.ds, f"hnsw_{c.ds.metric}_m32_efc128_int8_{c.ds.name}", c.cores)
    engs = [qd.EdgeEngine(shard, "Qdrant Edge exact (FP32)", b, c.cores, segs, exact=True)] if c.ds.n <= 100_000 else []
    if hnsw_built("Qdrant Edge", int(shard.info().indexed_vectors_count)):
        engs += [qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 (rescore=False)", b, c.cores, segs, rescore=False),
                 qd.EdgeEngine(shard, "Qdrant Edge HNSW+INT8 (rescore=3x)", b, c.cores, segs)]
    c.run(engs)
    shard.close()


def zvec_rows(c: Ctx) -> None:
    from harness.adapters import zvec_ as zv

    # (label, exactness, guarantee, reads, ef, refine)
    configs: dict[str, list[tuple[str, Exactness, str, Any, int | None, float | None]]] = {
        "flat": [("zvec Flat (FP32)", "exact_fp32", "Exact FP32", "scan", None, None)],
        "hnsw": [(f"zvec HNSW-f32 (m=32, ef={ef})", "ann", "No (ANN)", 0.0, ef, None) for ef in (64, 128)],
        "hnsw_int8": [("zvec HNSW+INT8 (ef=128)", "ann", "No (ANN+INT8)", 0.0, 128, None),
                      ("zvec HNSW+INT8 (ef=128, refine=3x)", "ann_rescore", "No (heuristic)", 3.0, 128, 3.0)],
    }
    for kind, cfgs in configs.items():
        if not any(want(c.a, cfg[0]) for cfg in cfgs):
            continue
        col, _, b = zv.collection(c.ds, c.ds.name, kind, c.cores)
        c.run(zv.Zvec(col, lab, b, c.cores, ex, g, ef=ef, refine=rf, reads=rd) for lab, ex, g, rd, ef, rf in cfgs)
        col.close()


def pg_rows(c: Ctx, pg: Any) -> None:
    from harness.adapters import pg as pgv

    if pg is None or c.ds.D.nbytes > 512e6:
        return
    tbl = f"items_{c.ds.name}"
    b = pgv.table(pg, c.ds, tbl, f"pg_{c.ds.name}", c.cores)
    engs = []
    if c.ds.n <= 100_000:
        exact_b = replace(b, build_s=float(b.extra["load_s"]), ram_mb=c.ds.D.nbytes / 1e6, footprint="EST")  # type: ignore[arg-type]
        engs.append(pgv.PgEngine(pg, tbl, c.ds, "pgvector exact (seq scan)", exact_b, "exact_fp32", "Exact FP32",
                                 "Seq Scan", {"enable_indexscan": "off", "enable_bitmapscan": "off"}))
    # On small tables the planner costs HNSW at efS=128 above a sequential scan (scifact, 5,183
    # rows); without enable_seqscan = off the row would time a scan under an HNSW label.
    engs += [pgv.PgEngine(pg, tbl, c.ds, f"pgvector HNSW (m=32, efS={ef})", b, "ann", "No (ANN)", "Index Scan using",
                          {"hnsw.ef_search": str(ef), "enable_seqscan": "off"}) for ef in (64, 128)]
    c.run(engs)


def qdrant_rows(c: Ctx, srv: Any) -> None:
    from harness.adapters import qdrant_ as qd

    if srv is None:
        return
    col = f"pareto_{c.ds.name}_int8_ram"
    b, state = qd.collection(srv, c.ds, col, c.cores)
    print(f"  [qdrant ready] {state}", flush=True)
    engs = [qd.ServerEngine(srv, col, "Qdrant 1.20 exact=True (FP32, gRPC)", b, state, exact=True)] if c.ds.n <= 100_000 else []
    if hnsw_built("Qdrant 1.20", int(state["indexed_vectors_count"])):
        engs += [qd.ServerEngine(srv, col, "Qdrant 1.20 HNSW+INT8 (rescore=False)", b, state, rescore=False),
                 qd.ServerEngine(srv, col, "Qdrant 1.20 HNSW+INT8 (rescore=3x)", b, state)]
    c.run(engs)


def main(a: Any, cores: int, desc: str) -> int:
    corpora = SMALL + ([] if a.skip_1m else LARGE)
    only = {s for s in a.suites.split(",") if s}
    rows: list[dict[str, Any]] = []
    srv = pg = None
    ping: dict[str, float] = {}
    if want(a, "Qdrant 1.20", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores)
        ping = srv.ping
    if want(a, "pgvector", family=True):
        from harness.adapters import pg as pgv

        pg = pgv.Postgres("pareto", cores)
    steps: list[Callable[[Ctx], None]] = [ultrafine]
    for fam, fn in (("FAISS", faiss_rows), ("USearch", usearch_rows), ("Qdrant Edge", edge_rows), ("zvec", zvec_rows)):
        if want(a, fam, family=True):
            steps.append(fn)
    steps += [lambda c: pg_rows(c, pg), lambda c: qdrant_rows(c, srv)]
    try:
        with tempfile.TemporaryDirectory(prefix="uf_pareto_") as td:
            for name, load in corpora:
                if only and name not in only:
                    continue
                ds = load()
                qs = QuerySet.tiled(ds.Q)
                print(f"\n== {name}: n={ds.n:,} d={ds.dim} {ds.metric} q={qs.n_distinct} k={K} ({desc})", flush=True)
                c = Ctx(a, cores, ds, reference(ds, qs, K), rows, Path(td))
                if name == "scifact_384d":
                    c.beir = (*data.beir_ids(data.SCIFACT), data.qrels(CACHE / "scifact" / "qrels" / "test.tsv"))
                for step in steps:
                    step(c)
                del ds, c
                gc.collect()
    finally:
        if pg is not None:
            pg.stop()
        if srv is not None:
            srv.stop()
    write_result(OUT, {"qdrant_grpc_ping": ping, "rows": rows}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
