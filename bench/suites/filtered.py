"""Payload-filtered top-10 on arXiv 100k x 768d: `filtered_results.json`.

Filter `bucket < S` for S in `--selectivities` (percent; bucket = rng(2026) uniform 0..99 per row).
ultrafine (`search_filtered` over the allowed ids) must match the INT16 reference on every query
(`contract_ok`; the run exits 1 otherwise). Competitors filter natively: FAISS `IDSelectorBatch`,
LanceDB SQL with prefilter / postfilter, Qdrant and zvec payload indexes on `bucket`. Qdrant
server on ports 16335/16336.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from harness import data
from harness.adapters import Engine
from harness.provenance import write_result
from harness.runner import log, measure, reference, row, take_skipped, want
from harness.types import Cond, Dataset, Filter, QuerySet

OUT = "filtered_results.json"
K = 10


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--selectivities", default="1,5,10,25,50", help="comma-separated percentages")


def engines(a: Any, ds: Dataset, cores: int, tmp: Path, srv: Any, states: dict[str, Any]) -> list[Engine[Any]]:
    from harness.adapters import uf

    ix, b = uf.build_index(ds, tmp / "uf_exact.bin")
    out: list[Engine[Any]] = [uf.Index(ix, "ultrafine_vec.search_filtered (ord)", b, cores, 1 if cores == 1 else None)]
    if want(a, "FAISS", family=True):
        from harness.adapters import faiss_ as fa

        fl, fb = fa.flat(ds)
        h, hb = fa.hnsw(ds, "hnsw_ip_m32_efc128_arxiv768_100k", cores)
        out += [fa.Faiss(fl, "FAISS IndexFlatIP + IDSelector", fb, ds, cores, "exact_fp32", "Exact FP32", reads="scan")]
        out += [fa.Faiss(h, f"FAISS HNSW-f32 + IDSelector (efS={ef})", hb, ds, cores, "ann", "No (ANN)", ef=ef)
                for ef in (64, 128)]
    if want(a, "LanceDB", family=True):
        from harness.adapters import lance

        def pq(t: Any) -> None:
            t.create_index(metric="dot", index_type="IVF_PQ", num_partitions=256, num_sub_vectors=ds.dim // 8, replace=True)

        db, lb = lance.db(ds, "filtered_100k", cores, {"docs_flat": lambda t: None, "docs_pq": pq}, {"bucket": "BTREE"})
        tf, tp = db.open_table("docs_flat"), db.open_table("docs_pq")

        def ivf(q: Any) -> Any:
            return q.metric("dot").nprobes(50).refine_factor(5)

        out += [lance.Lance(tf, "LanceDB Flat (prefilter=True)", lb, "exact_fp32", "Exact FP32",
                            lambda q: q.metric("dot"), reads="scan"),
                lance.Lance(tp, "LanceDB IVF_PQ (np=50, ref=5, prefilter=True)", lb, "ann_rescore", "No (ANN)", ivf),
                lance.Lance(tp, "LanceDB IVF_PQ (np=50, ref=5, postfilter)", lb, "ann_rescore", "No (ANN)", ivf, prefilter=False)]
    if srv is not None:
        from harness.adapters import qdrant_ as qd

        idx = {"bucket": "integer"}
        fb_, states["filt_pidx_fp32"] = qd.collection(srv, ds, "filt_pidx_fp32", cores, idx, quantized=False, hnsw=False)
        sb, states["filt_pidx_sq8"] = qd.collection(srv, ds, "filt_pidx_sq8", cores, idx)
        print(f"  [qdrant ready] {states}", flush=True)
        out += [qd.ServerEngine(srv, "filt_pidx_fp32", "Qdrant 1.20 exact=True + Filter (gRPC)", fb_,
                                states["filt_pidx_fp32"], exact=True),
                qd.ServerEngine(srv, "filt_pidx_sq8", "Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter", sb, states["filt_pidx_sq8"])]
    if want(a, "zvec", family=True):
        from harness.adapters import zvec_ as zv

        bucket = {"bucket": np.asarray([p["bucket"] for p in ds.payloads or ()], dtype=np.int64)}
        zf, _, zfb = zv.collection(ds, "filtered_arxiv768_100k", "flat", cores, bucket)
        zh, _, zhb = zv.collection(ds, "filtered_arxiv768_100k", "hnsw_int8", cores, bucket)
        out += [zv.Zvec(zf, "zvec Flat + filter", zfb, cores, "exact_fp32", "Exact FP32", reads="scan"),
                zv.Zvec(zh, "zvec HNSW+INT8 (ef=128, refine=3x) + filter", zhb, cores, "ann_rescore", "No (heuristic)",
                        ef=128, refine=3.0, reads=3.0)]
    return out


def main(a: Any, cores: int, desc: str) -> int:
    base = data.npz("arxiv768_100k")
    buckets = np.random.default_rng(2026).integers(0, 100, size=base.n, dtype=np.int64)
    ds = Dataset("arxiv768_100k", base.D, base.Q, "dot", [{"bucket": int(b)} for b in buckets])
    pcts = [int(x) for x in a.selectivities.split(",")]
    fs = [Filter(f"{p}%", np.flatnonzero(buckets < p).astype(np.int64), (Cond("bucket", "lt", p),)) for p in pcts]
    qs = QuerySet.tiled(ds.Q)
    ref = reference(ds, qs, K, fs)
    rows: list[dict[str, Any]] = []
    states: dict[str, Any] = {}
    srv = None
    if want(a, "Qdrant", family=True):
        from harness.adapters import qdrant_ as qd

        srv = qd.Server(cores, 16335, 16336, storage=qd.storage_dir("filtered"))
    try:
        with tempfile.TemporaryDirectory(prefix="ultrafine_filt_") as td:
            engs = engines(a, ds, cores, Path(td), srv, states)
            for p, flt in zip(pcts, fs, strict=True):
                assert flt.allowed is not None
                print(f"\n== selectivity {p}% (bucket < {p}: {len(flt.allowed):,} / {ds.n:,} docs, k={K}) ({desc})", flush=True)
                for eng in engs:
                    if not want(a, eng.label):
                        continue
                    for t, _ in measure(eng, ref, flt, callers=a.callers, cores=cores):
                        r = row(eng, t, flt, selectivity_pct=p, k=K)
                        r["mean_exact_reads"] = t.exact_reads
                        rows.append(r)
                        log(r)
    finally:
        if srv is not None:
            srv.stop()
    write_result(OUT, {"qdrant_state": states, "rows": rows, "skipped_ineligible": take_skipped()}, cores, desc)
    return 0 if all(r["contract_ok"] for r in rows) else 1
