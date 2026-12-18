#!/usr/bin/env python3
"""Stage 4.3: Metadata-Filtered RAG Benchmark (100k x 768-dim real arXiv InstructorXL, k = 10).

Tests multi-tenant / metadata-filtered selectivities S in {1%, 5%, 10%, 25%, 50%} (bucket < S) across:
  1. ultrafine_vec.search_filtered (1T & NT, set & ord) — 100% exact vs filtered INT16-ref
  2. FAISS IndexFlatIP + IDSelectorBatch (1T & NT)
  3. FAISS IndexHNSWFlat (M=32, efC=128) + IDSelectorBatch (efSearch in {64, 128})
  4. LanceDB Flat & IVF_PQ with prefilter=True vs prefilter=False
  5. Qdrant 1.20 native server (integer payload index on bucket): exact=True & HNSW+INT8 (rescore=3x)
  6. zvec 0.9 (inverted index on bucket): Flat & HNSW+INT8 (ef=128, refine=3x)

ExSet is tie-safe against the f64 top-k of the allowed rows; INT16-ref ExSet is set equality against
the int64-scored INT16 top-k (ties by smallest id), which ultrafine must match on every query.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import faiss
import lancedb
import numpy as np
import pyarrow as pa
from qdrant_client import QdrantClient, models

from ultrafine_vec import VerifiedIndex

import _competitors as comp

MT_LABEL = f"{CORES}T"
QDRANT_HTTP_PORT = 16335
QDRANT_GRPC_PORT = 16336


def eval_metrics(
    D: np.ndarray,
    Q: np.ndarray,
    preds: list[list[int]],
    gt_fp_ranked: np.ndarray,
    gt_ref: list[set[int]],
    allowed_ids: np.ndarray,
    k: int,
) -> tuple[float, float, float, float]:
    """(recall vs f64 GT, tie-safe ExSet vs f64 GT, recall vs INT16-ref, ExSet vs INT16-ref).
    The INT16-ref set breaks score ties by smallest id, as ultrafine does."""
    n = len(preds)
    rec_fp = 0.0
    rec_ref = 0.0
    ex_ref = 0
    for p, gfp, gref in zip(preds, gt_fp_ranked, gt_ref):
        ps = set(p[:k])
        rec_fp += len(ps & set(gfp.tolist())) / k
        rec_ref += len(ps & gref) / k
        if ps == gref:
            ex_ref += 1
    ex_fp = comp.exset_tie_safe(D, Q, preds, gt_fp_ranked, allowed_ids)
    return rec_fp / n, ex_fp, rec_ref / n, ex_ref / n


def compute_filtered_gt(
    D: np.ndarray, Q: np.ndarray, allowed_ids: np.ndarray, k: int
) -> tuple[np.ndarray, list[set[int]]]:
    """(f64 top-k rows over `allowed_ids`, INT16-ref top-k sets over `allowed_ids`)."""
    gt_fp = comp.topk_f64(D, Q, k, rows=allowed_ids)
    d_i16 = np.rint(np.clip(D[allowed_ids], -1.0, 1.0) * 32767.0).astype(np.int64)
    gt_ref: list[set[int]] = []
    for qi in range(Q.shape[0]):
        q_i16 = np.rint(np.clip(Q[qi], -1.0, 1.0) * 32767.0).astype(np.int64)
        dots = d_i16 @ q_i16
        order = np.lexsort((allowed_ids, -dots))[:k]  # exact int64 scores, ties by smallest id
        gt_ref.append(set(int(allowed_ids[j]) for j in order))
    return gt_fp, gt_ref


def start_qdrant(storage_dir: Path) -> tuple[subprocess.Popen[bytes], QdrantClient]:
    proc, client, _ = comp.start_qdrant(storage_dir, QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, CORES)
    return proc, client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-ultrafine", action="store_true")
    parser.add_argument("--selectivities", default="1,5,10,25,50", help="Comma-separated percentages")
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent
    cache_dir = bench_dir / "cache"
    ax = np.load(cache_dir / "arxiv768_100k.npz", allow_pickle=False)
    D = np.ascontiguousarray(ax["D_fp32"], dtype=np.float32)
    Q = np.ascontiguousarray(ax["Q_fp32"], dtype=np.float32)
    n_d, dim = D.shape
    n_q = Q.shape[0]
    k = 10

    buckets = np.random.default_rng(2026).integers(0, 100, size=n_d, dtype=np.int64)
    selectivities = [int(x) for x in args.selectivities.split(",")]

    rows: list[dict[str, Any]] = []
    q_states: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="ultrafine_filt_") as tmp:
        tmp_dir = Path(tmp)
        uf_mmap = tmp_dir / "uf_exact.bin"
        uf = VerifiedIndex.from_numpy(D, mmap_path=str(uf_mmap))

        if not args.only_ultrafine:
            # Build FAISS Flat & cached HNSW
            f_flat = faiss.IndexFlatIP(dim)
            f_flat.add(D)

            def build_hnsw():
                faiss.omp_set_num_threads(CORES)
                h = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                h.hnsw.efConstruction = 128
                h.add(D)
                return h

            f_hnsw, _ = comp.faiss_cached("hnsw_ip_m32_efc128_arxiv768_100k", build_hnsw, build_threads=CORES)

            # Build or load cached LanceDB Flat & IVF_PQ with BTree scalar index on `bucket`
            def build_lance(d: Path) -> None:
                vec_arr = pa.FixedSizeListArray.from_arrays(pa.array(D.ravel(), type=pa.float32()), dim)
                pa_tbl = pa.table({
                    "id": pa.array(np.arange(n_d, dtype=np.int64)),
                    "bucket": pa.array(buckets),
                    "vector": vec_arr,
                })
                db_b = lancedb.connect(str(d))
                tf = db_b.create_table("docs_flat", data=pa_tbl, mode="overwrite")
                tf.create_scalar_index("bucket", index_type="BTREE")
                tp = db_b.create_table("docs_pq", data=pa_tbl, mode="overwrite")
                tp.create_scalar_index("bucket", index_type="BTREE")
                tp.create_index(metric="dot", index_type="IVF_PQ", num_partitions=256, num_sub_vectors=dim // 8, replace=True)

            lance_dir, _ = comp.dir_cached(
                f"lance{lancedb.__version__}_filtered_100k",
                build_lance,
                build_threads=CORES,
            )
            db_lance = lancedb.connect(str(lance_dir))
            tbl_flat = db_lance.open_table("docs_flat")
            tbl_pq = db_lance.open_table("docs_pq")

            # Start persistent Qdrant & populate collections with payload index on `bucket`
            q_proc, q_client = start_qdrant(comp.qdrant_storage())
        else:
            q_proc, q_client = None, None
        try:
            if not args.only_ultrafine:
                q_col_fp = "filt_pidx_fp32"
                q_col_sq = "filt_pidx_sq8"

                def upload_points(col_name: str) -> None:
                    # Index before the points: Qdrant adds payload-aware HNSW links only for fields
                    # indexed when a segment's graph is built.
                    q_client.create_payload_index(col_name, field_name="bucket", field_schema=models.PayloadSchemaType.INTEGER, wait=True)
                    batch = 2000
                    for s in range(0, n_d, batch):
                        e = min(s + batch, n_d)
                        pts = models.Batch(
                            ids=list(range(s, e)),
                            vectors=D[s:e].tolist(),
                            payloads=[{"bucket": int(b)} for b in buckets[s:e]],
                        )
                        q_client.upsert(collection_name=col_name, points=pts, wait=True)

                def build_fp():
                    q_client.create_collection(
                        collection_name=q_col_fp,
                        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT, on_disk=False),
                        hnsw_config=models.HnswConfigDiff(m=0),
                    )
                    upload_points(q_col_fp)

                def build_sq():
                    q_client.create_collection(
                        collection_name=q_col_sq,
                        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT, on_disk=False),
                        hnsw_config=comp.qdrant_hnsw_config(),
                        quantization_config=comp.qdrant_int8(),
                    )
                    upload_points(q_col_sq)

                comp.qdrant_cached(q_client, q_col_fp, n_d, build_fp, build_threads=CORES)
                q_states[q_col_fp] = comp.last_qdrant_state()
                comp.qdrant_cached(q_client, q_col_sq, n_d, build_sq, build_threads=CORES, min_indexed=comp.qdrant_min_indexed(n_d, dim))
                q_states[q_col_sq] = comp.last_qdrant_state()
                print(f"  [qdrant ready] {q_states}")

                zvec_cols = {
                    kind: comp.zvec_cached("filtered_arxiv768_100k", kind, "cosine", D, CORES, {"bucket": buckets})[0]
                    for kind in ("flat", "hnsw_int8")
                }

            for sel_pct in selectivities:
                allowed_ids = np.ascontiguousarray(np.flatnonzero(buckets < sel_pct), dtype=np.int64)
                n_allowed = int(allowed_ids.size)
                print(f"\n================ Selectivity {sel_pct}% (bucket < {sel_pct}: {n_allowed:,} / {n_d:,} docs, k={k}) ================")

                gt_fp, gt_ref = compute_filtered_gt(D, Q, allowed_ids, k)

                def record(
                    engine: str,
                    threads: str,
                    ms_q: float,
                    preds: list[list[int]],
                    mean_reads: float,
                    verify_ref: bool = False,
                ) -> None:
                    rec_fp, ex_fp, rec_ref, ex_ref = eval_metrics(D, Q, preds, gt_fp, gt_ref, allowed_ids, k)
                    if verify_ref:
                        assert rec_ref == 1.0 and ex_ref == 1.0, f"{engine} failed filtered exactness: {rec_ref} / {ex_ref}"
                    row = {
                        "selectivity_pct": sel_pct,
                        "allowed_docs": n_allowed,
                        "k": k,
                        "engine": engine,
                        "threads": threads,
                        "ms_per_q": ms_q,
                        "qps": 1000.0 / ms_q if ms_q > 0 else 0.0,
                        "recall_fp32": rec_fp,
                        "exact_set_fp32": ex_fp,
                        "recall_ref": rec_ref,
                        "exact_set_ref": ex_ref,
                        "mean_exact_reads": mean_reads,
                        "distinct_queries": len(np.unique(Q, axis=0)),
                        "timing_queries": n_q,
                        "ground_truth_ref": "f64 oracle over allowed ids (topk_f64; ExSet tie-safe); *_ref: INT16 brute force",
                    }
                    rows.append(row)
                    print(
                        f"  {engine:44s} | {threads:>4s} | {ms_q:6.3f} ms/q ({row['qps']:6.0f} QPS) | "
                        f"Rec@10={100*rec_fp:6.2f}% | ExSet={100*ex_fp:6.2f}% (INT16-ref {100*ex_ref:6.2f}%) | reads={mean_reads:6.1f}"
                    )

                # 1. ultrafine_vec.search_filtered
                for par, t_lbl in ([(False, "1T")] if CORES == 1 else [(False, "1T"), (True, MT_LABEL)]):
                    for ordered, tag in [(True, "ord")]:
                        _ = uf.search_filtered(Q[0], allowed_ids, k=k, threads=None if par else 1)
                        t0 = time.perf_counter()
                        preds_uf = []
                        reads_uf = []
                        for qi in range(n_q):
                            idxs, _, cert = uf.search_filtered(Q[qi], allowed_ids, k=k, threads=None if par else 1)
                            preds_uf.append(idxs.tolist())
                            reads_uf.append(cert.exact_reads_performed)
                        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                        record(f"ultrafine_vec.search_filtered ({tag})", t_lbl, ms_q, preds_uf, float(np.mean(reads_uf)), verify_ref=True)

                if args.only_ultrafine:
                    continue

                # 2. FAISS IndexFlatIP + IDSelectorBatch
                sel_obj = faiss.IDSelectorBatch(allowed_ids)
                sp_flat = faiss.SearchParameters(sel=sel_obj)
                for n_t, t_lbl in ([(1, "1T")] if CORES == 1 else [(1, "1T"), (CORES, MT_LABEL)]):
                    faiss.omp_set_num_threads(n_t)
                    _ = f_flat.search(Q[0:1], k, params=sp_flat)
                    t0 = time.perf_counter()
                    preds_ff = [
                        [int(x) for x in f_flat.search(Q[qi : qi + 1], k, params=sp_flat)[1][0].tolist() if x >= 0]
                        for qi in range(n_q)
                    ]
                    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                    record("FAISS IndexFlatIP + IDSelector", t_lbl, ms_q, preds_ff, float(n_allowed))

                # 3. FAISS IndexHNSWFlat + IDSelectorBatch
                faiss.omp_set_num_threads(1)
                for ef_s in (64, 128):
                    sp_h = faiss.SearchParametersHNSW(sel=sel_obj, efSearch=ef_s)
                    _ = f_hnsw.search(Q[0:1], k, params=sp_h)
                    t0 = time.perf_counter()
                    preds_fh = [
                        [int(x) for x in f_hnsw.search(Q[qi : qi + 1], k, params=sp_h)[1][0].tolist() if x >= 0]
                        for qi in range(n_q)
                    ]
                    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                    record(f"FAISS HNSW-f32 + IDSelector (efS={ef_s})", "1T", ms_q, preds_fh, 0.0)

                # 4. LanceDB Flat & IVF_PQ
                where_expr = f"bucket < {sel_pct}"
                for label, tbl_obj, pre, n_p, ref_f in [
                    ("LanceDB Flat (prefilter=True)", tbl_flat, True, None, None),
                    ("LanceDB IVF_PQ (np=50, ref=5, prefilter=True)", tbl_pq, True, 50, 5),
                    ("LanceDB IVF_PQ (np=50, ref=5, postfilter)", tbl_pq, False, 50, 5),
                ]:
                    def run_lance_one(qvec):
                        qb = tbl_obj.search(qvec).metric("dot").where(where_expr, prefilter=pre)
                        if n_p is not None:
                            qb = qb.nprobes(n_p).refine_factor(ref_f)
                        return [int(x) for x in qb.select(["id"]).limit(k).to_arrow()["id"].to_pylist()]

                    _ = run_lance_one(Q[0])
                    t0 = time.perf_counter()
                    preds_l = [run_lance_one(Q[qi]) for qi in range(n_q)]
                    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                    record(label, "auto", ms_q, preds_l, float(n_allowed) if n_p is None else 0.0)

                # 5. Qdrant payload-filtered
                q_filt = models.Filter(must=[models.FieldCondition(key="bucket", range=models.Range(lt=sel_pct))])
                for label, col, sp_q in [
                    ("Qdrant 1.20 exact=True + Filter (gRPC)", q_col_fp, comp.qdrant_exact()),
                    (
                        "Qdrant 1.20 HNSW+INT8 (rescore=3x) + Filter",
                        q_col_sq,
                        comp.qdrant_hnsw_params(),
                    ),
                ]:
                    _ = q_client.query_points(col, query=Q[0].tolist(), query_filter=q_filt, limit=k, search_params=sp_q, with_payload=False, with_vectors=False)
                    t0 = time.perf_counter()
                    preds_q = []
                    for qi in range(n_q):
                        res = q_client.query_points(
                            col,
                            query=Q[qi].tolist(),
                            query_filter=q_filt,
                            limit=k,
                            search_params=sp_q,
                            with_payload=False,
                            with_vectors=False,
                        )
                        preds_q.append([int(p.id) for p in res.points])
                    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                    record(label, "srv", ms_q, preds_q, float(n_allowed) if col == q_col_fp else 0.0)

                # 6. zvec (inverted index on bucket). zvec runs one query on one thread whatever its
                # `query_threads` (peak 1.0 cores with query_threads=4), so these rows are 1T.
                z_filt = f"bucket < {sel_pct}"
                for label, kind, zp in [
                    ("zvec Flat + filter", "flat", None),
                    ("zvec HNSW+INT8 (ef=128, refine=3x) + filter", "hnsw_int8", comp.zvec_hnsw_params(128, refine=3.0)),
                ]:
                    zc = zvec_cols[kind]
                    # One untimed pass: a fresh read-only mmap collection faults its pages on first touch.
                    for qi in range(n_q):
                        comp.zvec_search(zc, Q[qi], k, zp, z_filt)
                    t0 = time.perf_counter()
                    preds_z = [comp.zvec_search(zc, Q[qi], k, zp, z_filt) for qi in range(n_q)]
                    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
                    record(label, "1T", ms_q, preds_z, float(n_allowed) if kind == "flat" else 0.0)
        finally:
            if q_proc is not None:
                comp.stop_qdrant(q_proc, q_client)

    out_path = comp.results_dir() / "filtered_results.json"
    out_path.write_text(json.dumps({"hardware": comp.hardware(CORES_DESC), "provenance": comp.provenance(CORES), "qdrant_state": q_states, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
