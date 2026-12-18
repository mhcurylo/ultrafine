#!/usr/bin/env python3
"""Standalone Benchmark B (§2.2-2.6): Filtering Cliff, Fresh-Process Open (warm page cache unless
`--cold`) & RSS, Churn/Compact,
Zero-Read Certificates & Exact-Read Histogram, Arbitrary Dimensions & Native Rust MMR.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import chromadb
import faiss
import h5py
import lancedb
import numpy as np
import psutil
import pyarrow as pa
import qdrant_edge as qe
from qdrant_client import QdrantClient, models
import sqlite_vec

from ultrafine_vec import VerifiedIndex, VerifiedStore

import _competitors as comp

BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
COLD_CORPORA: set[str] = set()  # --cold-corpora; empty runs every §2.3 corpus
QDRANT_HTTP_PORT = 16335
QDRANT_GRPC_PORT = 16336
PROC = psutil.Process(os.getpid())
MT_THREADS = CORES
MT_LABEL = f"{MT_THREADS}T"


def rss_mb() -> float:
    return PROC.memory_info().rss / 1e6


def latency_stats(lats_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(lats_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "qps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def start_qdrant(storage_dir: Path) -> tuple[subprocess.Popen[bytes], QdrantClient]:
    proc, client, _ = comp.start_qdrant(storage_dir, QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, CORES)
    return proc, client


wait_qdrant_green = comp.wait_qdrant_green


# ============================================================================
# §2.2 Filter Selectivity Cliff (Compound FilterExpr End-to-End)
# ============================================================================

def build_filter_metadata(n_d: int) -> list[dict[str, Any]]:
    tenants = ["acme", "globex", "initech", "umbrella", "soylent"]
    cats = ["cs.LG", "cs.CL", "cs.CV", "stat.ML"]
    meta: list[dict[str, Any]] = []
    for i in range(n_d):
        month = (i % 12) + 1
        day = (i % 28) + 1
        meta.append(
            {
                "bucket": i % 1000,
                "tenant": tenants[i % 5],
                "category": cats[i % 4],
                "created_at": f"2024-{month:02d}-{day:02d}T12:00:00Z",
                "created_ts": 20240000 + month * 100 + day,
            }
        )
    return meta


def filter_specs(selectivity_pct: float) -> dict[str, Any]:
    """Return equivalent compound filter representations across all engines."""
    if selectivity_pct >= 100.0:
        return {"pct": 100.0, "uf": None, "qdrant": None, "edge": None, "pg": "TRUE", "lance": None, "chroma": None, "sql": ("1=1", ())}

    cutoff = int(round(selectivity_pct * 10))  # out of 1000 buckets
    tenants_allowed = ["acme", "globex", "initech", "umbrella", "soylent"]
    cats_allowed = ["cs.LG", "cs.CL", "cs.CV", "stat.ML"]

    # Compound: bucket < cutoff AND created_at >= 2024-01-01T00:00:00Z AND (tenant IN ... OR category IN ...)
    uf_expr = {
        "op": "and",
        "filters": [
            {"op": "lt", "key": "bucket", "value": cutoff},
            {"op": "gte", "key": "created_at", "value": "2024-01-01T00:00:00Z"},
            {
                "op": "or",
                "filters": [
                    {"op": "in", "key": "tenant", "values": tenants_allowed[:3]},
                    {"op": "in", "key": "category", "values": cats_allowed},
                ],
            },
        ],
    }
    qdrant_filter = models.Filter(
        must=[
            models.FieldCondition(key="bucket", range=models.Range(lt=cutoff)),
            models.FieldCondition(key="created_ts", range=models.Range(gte=20240101)),
        ],
        should=[
            models.FieldCondition(key="tenant", match=models.MatchAny(any=tenants_allowed[:3])),
            models.FieldCondition(key="category", match=models.MatchAny(any=cats_allowed)),
        ],
    )
    edge_filter = qe.Filter(
        must=[
            qe.FieldCondition(key="bucket", range=qe.RangeFloat(lt=cutoff)),
            qe.FieldCondition(key="created_ts", range=qe.RangeFloat(gte=20240101)),
        ],
        should=[
            qe.FieldCondition(key="tenant", match=qe.MatchAny(any=tenants_allowed[:3])),
            qe.FieldCondition(key="category", match=qe.MatchAny(any=cats_allowed)),
        ],
    )
    pg_sql = (
        f"bucket < {cutoff} AND created_ts >= 20240101 "
        f"AND (tenant IN ('acme','globex','initech') OR category IN ('cs.LG','cs.CL','cs.CV','stat.ML'))"
    )
    lance_sql = (
        f"bucket < {cutoff} AND created_at >= '2024-01-01T00:00:00Z' "
        f"AND (tenant IN ('acme','globex','initech') OR category IN ('cs.LG','cs.CL','cs.CV','stat.ML'))"
    )
    chroma_where = {
        "$and": [
            {"bucket": {"$lt": cutoff}},
            {"created_ts": {"$gte": 20240101}},
            {"$or": [{"tenant": {"$in": tenants_allowed[:3]}}, {"category": {"$in": cats_allowed}}]},
        ]
    }
    sqlite_sql = (
        "bucket < ? AND created_at >= ? AND (tenant IN ('acme','globex','initech') "
        "OR category IN ('cs.LG','cs.CL','cs.CV','stat.ML'))",
        (cutoff, "2024-01-01T00:00:00Z"),
    )
    return {
        "pct": selectivity_pct,
        "cutoff": cutoff,
        "uf": json.dumps(uf_expr),
        "qdrant": qdrant_filter,
        "edge": edge_filter,
        "pg": pg_sql,
        "lance": lance_sql,
        "chroma": chroma_where,
        "sql": sqlite_sql,
    }


def bench_filter_cliff(
    D: np.ndarray, Q: np.ndarray, tmp_dir: Path, q_client: QdrantClient | None, pg_conn=None, only_ultrafine: bool = False
) -> list[dict[str, Any]]:
    print("\n==================== §2.2 Filter Selectivity Cliff (100k x 768d, 100q, k=10) ====================")
    n_d, dim = D.shape
    n_q = Q.shape[0]
    k = 10
    meta = build_filter_metadata(n_d)
    selectivities = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    rows: list[dict[str, Any]] = []

    # Ground truth per selectivity (f64 over matching slots)
    gt_by_pct: dict[float, tuple[np.ndarray, list[set[int]]]] = {}
    for pct in selectivities:
        if pct >= 100.0:
            allowed_idx = np.arange(n_d, dtype=np.int64)
        else:
            cutoff = int(round(pct * 10))
            allowed_idx = np.flatnonzero(np.array([m["bucket"] < cutoff for m in meta], dtype=bool)).astype(np.int64)
        gt_sets = [set(row.tolist()) for row in comp.topk_f64(D, Q, k, rows=allowed_idx)]
        gt_by_pct[pct] = (allowed_idx, gt_sets)

    def eval_pred(preds: list[list[int]], pct: float) -> tuple[float, float]:
        _, gt_sets = gt_by_pct[pct]
        rec = 0.0
        ex = 0
        for p, g in zip(preds, gt_sets):
            ps = set(p[:k])
            rec += len(ps & g) / k
            if ps == g:
                ex += 1
        return rec / n_q, ex / n_q

    def rec_row(pct: float, eng: str, lats: list[float], preds: list[list[int]], reads: float) -> None:
        st = latency_stats(lats)
        rec, ex = eval_pred(preds, pct)
        row = {"selectivity_pct": pct, "engine": eng, **st, "recall_fp32": rec, "exact_set_fp32": ex, "exact_reads": reads}
        rows.append(row)
        print(
            f"  S={pct:5.1f}% | {eng:34s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms "
            f"({st['qps']:6.0f} QPS) | Rec={100*rec:6.2f}% ExSet={100*ex:6.2f}% | reads={reads:7.1f}"
        )

    # 1. VerifiedStore (1T & MT) with v0.3.0 roaring/BTreeMap payload indexes
    uf_dir = tmp_dir / "uf_filter_store"
    st = VerifiedStore(name="filter_cliff", dim=dim, metric="cosine")
    for s in range(0, n_d, 25_000):
        e = min(n_d, s + 25_000)
        st.upsert(D[s:e], payloads=meta[s:e], ids=[str(i) for i in range(s, e)])
    t_idx0 = time.perf_counter()
    st.create_payload_index("bucket", "integer")
    st.create_payload_index("created_at", "datetime")
    st.create_payload_index("tenant", "keyword")
    st.create_payload_index("category", "keyword")
    idx_build_ms = (time.perf_counter() - t_idx0) * 1000.0
    print(f"  [ultrafine] built 4 payload indexes on {n_d:,} docs in {idx_build_ms:.1f} ms")
    st.save(str(uf_dir))
    st.close()
    del st
    st = VerifiedStore.load(str(uf_dir), mmap=True)
    assert st.list_payload_indexes() == {
        "bucket": "integer",
        "created_at": "datetime",
        "tenant": "keyword",
        "category": "keyword",
    }
    for par, lbl in ([(False, "1T")] if MT_THREADS == 1 else [(False, "1T"), (True, MT_LABEL)]):
        for pct in selectivities:
            spec = filter_specs(pct)
            _ = st.search(Q[0], k=k, filter_json=spec["uf"], threads=None if par else 1)
            lats, preds, rds = [], [], []
            for qi in range(n_q):
                t0 = time.perf_counter()
                hits, cert = st.search(Q[qi], k=k, filter_json=spec["uf"], threads=None if par else 1)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(h["id"]) for h in hits])
                rds.append(cert.exact_reads_performed)
            rec_row(pct, f"ultrafine VerifiedStore ({lbl})", lats, preds, float(np.mean(rds)))
    st.close()
    del st
    shutil.rmtree(uf_dir, ignore_errors=True)
    gc.collect()
    if only_ultrafine:
        return rows

    # 2. FAISS Flat + IDSelector & FAISS HNSW + IDSelector
    faiss.omp_set_num_threads(CORES)
    f_flat = faiss.IndexFlatIP(dim)
    f_flat.add(D)

    def build_fhnsw():
        faiss.omp_set_num_threads(CORES)
        h = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction = 128
        h.add(D)
        return h

    f_hnsw, _ = comp.faiss_cached("hnsw_ip_m32_efc128_arxiv768_100k", build_fhnsw, build_threads=CORES)

    faiss.omp_set_num_threads(1)
    for pct in selectivities:
        allowed_idx, _ = gt_by_pct[pct]
        if pct >= 100.0:
            params_flat = None
            def hnsw_params(efs: int) -> faiss.SearchParametersHNSW:
                return faiss.SearchParametersHNSW(efSearch=efs)
        else:
            sel_arr = faiss.IDSelectorArray(allowed_idx)
            sel_batch = faiss.IDSelectorBatch(allowed_idx)
            params_flat = faiss.SearchParameters(sel=sel_arr)
            def hnsw_params(efs: int, sb=sel_batch) -> faiss.SearchParametersHNSW:
                return faiss.SearchParametersHNSW(sel=sb, efSearch=efs)
        _ = f_flat.search(Q[0:1], k, params=params_flat)
        lats, preds = [], []
        for qi in range(n_q):
            t0 = time.perf_counter()
            _, ids = f_flat.search(Q[qi : qi + 1], k, params=params_flat)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in ids[0].tolist() if x >= 0])
        rec_row(pct, "FAISS IndexFlatIP + IDSelector (1T)", lats, preds, float(len(allowed_idx)))

        for efs in (64, 128):
            params_hnsw = hnsw_params(efs)
            _ = f_hnsw.search(Q[0:1], k, params=params_hnsw)
            lats, preds = [], []
            for qi in range(n_q):
                t0 = time.perf_counter()
                _, ids = f_hnsw.search(Q[qi : qi + 1], k, params=params_hnsw)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(x) for x in ids[0].tolist() if x >= 0])
            rec_row(pct, f"FAISS HNSW + IDSelector (efS={efs})", lats, preds, 0.0)
    faiss.omp_set_num_threads(CORES)
    del f_flat, f_hnsw
    gc.collect()

    # 3. Qdrant 1.20.3 (payload indices + compound Filter)
    col_name = "filter_cliff_100k"

    def build_qdrant() -> None:
        q_client.create_collection(
            collection_name=col_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            hnsw_config=comp.qdrant_hnsw_config(),
            quantization_config=comp.qdrant_int8(),
        )
        q_client.create_payload_index(col_name, "bucket", models.PayloadSchemaType.INTEGER)
        q_client.create_payload_index(col_name, "created_ts", models.PayloadSchemaType.INTEGER)
        q_client.create_payload_index(col_name, "tenant", models.PayloadSchemaType.KEYWORD)
        q_client.create_payload_index(col_name, "category", models.PayloadSchemaType.KEYWORD)
        for s in range(0, n_d, 2000):
            e = min(n_d, s + 2000)
            q_client.upload_collection(col_name, vectors=D[s:e], payload=meta[s:e], ids=list(range(s, e)), parallel=1)

    comp.qdrant_cached(q_client, col_name, n_d, build_qdrant, build_threads=CORES, min_indexed=comp.qdrant_min_indexed(n_d, dim))
    print(f"  [qdrant ready] {comp.last_qdrant_state()}")

    for lbl, sp in [
        ("Qdrant 1.20 HNSW+INT8 (3x)", comp.qdrant_hnsw_params()),
        ("Qdrant 1.20 exact=True (FP32)", comp.qdrant_exact()),
    ]:
        for pct in selectivities:
            qf = filter_specs(pct)["qdrant"]
            _ = q_client.query_points(col_name, query=Q[0].tolist(), query_filter=qf, limit=k, search_params=sp)
            lats, preds = [], []
            for qi in range(n_q):
                qv = Q[qi].tolist()
                t0 = time.perf_counter()
                res = q_client.query_points(col_name, query=qv, query_filter=qf, limit=k, search_params=sp)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([int(pt.id) for pt in res.points])
            rec_row(pct, lbl, lats, preds, float(len(gt_by_pct[pct][0])) if "exact" in lbl else 0.0)
    gc.collect()

    # 3b. Qdrant Edge (in-process, same payload indexes and HNSW/INT8 settings)
    idx = {"bucket": "integer", "created_ts": "integer", "tenant": "keyword", "category": "keyword"}
    edge, _ = comp.edge_shard(
        tmp_dir / "edge_filter", dim, "cosine", CORES, D, payloads=meta, indexes=idx,
        cache_key="filter_cliff_100k_edge", build_threads=CORES,
    )
    for lbl, sp in [("Qdrant Edge HNSW+INT8 (3x)", comp.edge_params()), ("Qdrant Edge exact (FP32)", comp.edge_params(exact=True))]:
        for pct in selectivities:
            ef = filter_specs(pct)["edge"]
            _ = comp.edge_search(edge, Q[0], k, sp, ef)
            lats, preds = [], []
            for qi in range(n_q):
                t0 = time.perf_counter()
                preds.append(comp.edge_search(edge, Q[qi], k, sp, ef))
                lats.append((time.perf_counter() - t0) * 1000.0)
            rec_row(pct, lbl, lats, preds, float(len(gt_by_pct[pct][0])) if "exact" in lbl else 0.0)
    edge.close()
    del edge
    gc.collect()

    # 3c. pgvector: B-tree indexes on the filter columns; exact (planner's choice: index/bitmap
    # scan + sort) before the HNSW index exists, then HNSW with iterative scans (pgvector >= 0.8)
    if pg_conn is not None:
        pg_meta = comp.INDEX_CACHE / "pg_systems_fc.json"
        cols = {c: [m[c] for m in meta] for c in ("bucket", "created_ts", "tenant", "category")}
        reg_ex = pg_conn.execute("SELECT to_regclass('items_fc_exact')").fetchone()[0]
        reg_hw = pg_conn.execute("SELECT to_regclass('items_fc_hnsw')").fetchone()[0]
        has_pg = (
            reg_ex is not None
            and reg_hw is not None
            and pg_meta.exists()
            and pg_conn.execute("SELECT count(*) FROM items_fc_exact").fetchone()[0] == n_d
            and pg_conn.execute("SELECT count(*) FROM items_fc_hnsw").fetchone()[0] == n_d
        )
        if not has_pg:
            comp._warn_if_1t_build("pg_systems_fc", CORES)
            t0 = time.perf_counter()
            for tbl_name in ("items_fc_exact", "items_fc_hnsw"):
                comp.pg_load(pg_conn, tbl_name, D, cols)
                for c in cols:
                    pg_conn.execute(f"CREATE INDEX ON {tbl_name} ({c})")
                pg_conn.execute(f"ANALYZE {tbl_name}")
            comp.pg_hnsw(pg_conn, "items_fc_hnsw", "cosine")
            pg_meta.write_text(json.dumps({"build_s": time.perf_counter() - t0, "build_threads": CORES}))

        def pg_rows(lbl: str, tbl_name: str) -> None:
            for pct in selectivities:
                sql = f"SELECT id FROM {tbl_name} WHERE {filter_specs(pct)['pg']} ORDER BY embedding <=> %s LIMIT {k}"
                pg_conn.execute(sql, (Q[0],)).fetchall()
                lats, preds = [], []
                for qi in range(n_q):
                    t0 = time.perf_counter()
                    preds.append([r[0] for r in pg_conn.execute(sql, (Q[qi],)).fetchall()])
                    lats.append((time.perf_counter() - t0) * 1000.0)
                rec_row(pct, lbl, lats, preds, float(len(gt_by_pct[pct][0])) if "exact" in lbl else 0.0)

        pg_rows("pgvector exact (FP32)", "items_fc_exact")
        pg_conn.execute("SET hnsw.ef_search = 128")
        pg_conn.execute("SET hnsw.iterative_scan = strict_order")
        pg_rows("pgvector HNSW (efS=128, iterative)", "items_fc_hnsw")

    # 4. LanceDB (Flat & IVF_HNSW_SQ)
    def build_lance(d: Path) -> None:
        db_b = lancedb.connect(str(d))
        tbl_data = pa.table(
            {
                "id": pa.array(list(range(n_d)), type=pa.int64()),
                "vector": pa.FixedSizeListArray.from_arrays(pa.array(D.reshape(-1), type=pa.float32()), dim),
                "bucket": pa.array([m["bucket"] for m in meta], type=pa.int32()),
                "tenant": pa.array([m["tenant"] for m in meta], type=pa.string()),
                "category": pa.array([m["category"] for m in meta], type=pa.string()),
                "created_at": pa.array([m["created_at"] for m in meta], type=pa.string()),
            }
        )
        for tbl_name, with_ann in (("docs_flat", False), ("docs_ann", True)):
            tbl_b = db_b.create_table(tbl_name, data=tbl_data, mode="overwrite")
            tbl_b.create_scalar_index("bucket", index_type="BTREE")
            tbl_b.create_scalar_index("created_at", index_type="BTREE")
            tbl_b.create_scalar_index("tenant", index_type="BITMAP")
            tbl_b.create_scalar_index("category", index_type="BITMAP")
            if with_ann:
                tbl_b.create_index(metric="cosine", index_type="IVF_HNSW_SQ", num_partitions=16, m=32, ef_construction=128)

    lance_dir, _ = comp.dir_cached(
        f"lance{lancedb.__version__}_filter_cliff_100k",
        build_lance,
        build_threads=CORES,
    )
    db = lancedb.connect(str(lance_dir))
    tbl_flat = db.open_table("docs_flat")
    for pct in selectivities:
        where_sql = filter_specs(pct)["lance"]
        q0 = tbl_flat.search(Q[0]).limit(k).select(["id"])
        if where_sql:
            q0 = q0.where(where_sql, prefilter=True)
        _ = q0.to_list()
        lats, preds = [], []
        for qi in range(n_q):
            t0 = time.perf_counter()
            qry = tbl_flat.search(Q[qi]).limit(k).select(["id"])
            if where_sql:
                qry = qry.where(where_sql, prefilter=True)
            res = qry.to_list()
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(r["id"]) for r in res])
        rec_row(pct, "LanceDB Flat (SQL prefilter)", lats, preds, float(len(gt_by_pct[pct][0])))

    tbl_ann = db.open_table("docs_ann")
    for pct in selectivities:
        where_sql = filter_specs(pct)["lance"]
        q0 = tbl_ann.search(Q[0]).distance_type("cosine").nprobes(8).refine_factor(3).limit(k).select(["id"])
        if where_sql:
            q0 = q0.where(where_sql, prefilter=True)
        _ = q0.to_list()
        lats, preds = [], []
        for qi in range(n_q):
            t0 = time.perf_counter()
            qry = tbl_ann.search(Q[qi]).distance_type("cosine").nprobes(8).refine_factor(3).limit(k).select(["id"])
            if where_sql:
                qry = qry.where(where_sql, prefilter=True)
            res = qry.to_list()
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(r["id"]) for r in res])
        rec_row(pct, "LanceDB IVF_HNSW_SQ (prefilter)", lats, preds, 0.0)
    del tbl_flat, tbl_ann, db
    gc.collect()

    # 5. ChromaDB 1.5 (HNSW + where)
    def build_chroma(d: Path) -> None:
        cc_b = chromadb.PersistentClient(path=str(d))
        col_b = cc_b.create_collection(name="docs", metadata={"hnsw:space": "ip", "hnsw:M": 32, "hnsw:construction_ef": 128, "hnsw:search_ef": 128, "hnsw:num_threads": CORES})
        for s in range(0, n_d, 5000):
            e = min(n_d, s + 5000)
            col_b.add(
                ids=[str(i) for i in range(s, e)],
                embeddings=D[s:e].tolist(),
                metadatas=meta[s:e],
            )

    chroma_dir, _ = comp.dir_cached(
        f"chroma{chromadb.__version__}_filter_cliff_100k",
        build_chroma,
        build_threads=CORES,
    )
    cc = chromadb.PersistentClient(path=str(chroma_dir))
    col = cc.get_collection("docs")
    for pct in selectivities:
        cw = filter_specs(pct)["chroma"]
        _ = col.query(query_embeddings=[Q[0].tolist()], n_results=k, where=cw, include=[])
        lats, preds = [], []
        for qi in range(n_q):
            ql = [Q[qi].tolist()]
            t0 = time.perf_counter()
            res = col.query(query_embeddings=ql, n_results=k, where=cw, include=[])
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([int(x) for x in res["ids"][0]])
        rec_row(pct, "Chroma 1.5 HNSW (where)", lats, preds, 0.0)
    del col, cc
    gc.collect()

    # 6. sqlite-vec: vec0 metadata columns, so the filter runs inside the KNN. (A JOIN to a
    # side table applies `k` before the WHERE and returned 1 of 10 rows at 1% selectivity.)
    sv_path = tmp_dir / "sqlite_filter.db"
    conn = sqlite3.connect(str(sv_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(
        f"CREATE VIRTUAL TABLE vecs USING vec0(id INTEGER PRIMARY KEY, embedding float[{dim}] distance_metric=cosine, "
        "bucket integer, tenant text, category text, created_at text)"
    )
    with conn:
        conn.executemany(
            "INSERT INTO vecs(id, embedding, bucket, tenant, category, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            [(i, D[i].tobytes(), m["bucket"], m["tenant"], m["category"], m["created_at"]) for i, m in enumerate(meta)],
        )
    # Run sqlite-vec on 25 queries (exact scan is ~25-40ms/q) for clean timing
    n_sv_q = min(25, n_q)
    for pct in selectivities:
        where_clause, params = filter_specs(pct)["sql"]
        sql = f"SELECT id FROM vecs WHERE embedding MATCH ? AND k = ? AND {where_clause} ORDER BY distance"
        lats, preds = [], []
        for qi in range(n_sv_q):
            qb = Q[qi].tobytes()
            t0 = time.perf_counter()
            got = [int(r[0]) for r in conn.execute(sql, (qb, k, *params)).fetchall()]
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append(got)
        # Evaluate on n_sv_q
        _, gt_sets = gt_by_pct[pct]
        st = latency_stats(lats)
        rec = sum(len(set(p) & gt_sets[i]) / k for i, p in enumerate(preds)) / n_sv_q
        ex = sum(1 for i, p in enumerate(preds) if set(p) == gt_sets[i]) / n_sv_q
        row = {
            "selectivity_pct": pct, "engine": "sqlite-vec (vec0 metadata, exact)", **st,
            "recall_fp32": rec, "exact_set_fp32": ex, "exact_reads": float(len(gt_by_pct[pct][0])),
        }
        rows.append(row)
        print(
            f"  S={pct:5.1f}% | {'sqlite-vec (vec0 metadata, exact)':34s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms "
            f"({st['qps']:6.0f} QPS) | Rec={100*rec:6.2f}% ExSet={100*ex:6.2f}%"
        )
    conn.close()
    sv_path.unlink(missing_ok=True)
    gc.collect()

    return rows


# ============================================================================
# §2.3 Fresh-process open (warm page cache unless --cold) & RSS (isolated subprocesses)
# ============================================================================

def rss_split_mb() -> dict[str, float | None]:
    """Linux `/proc/self/status` RssAnon (heap, anonymous maps) and RssFile (file-backed pages,
    including mmap'd index files the kernel faults in around each touched page). `None` elsewhere."""
    out: dict[str, float | None] = {"anon": None, "file": None}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                key, _, val = line.partition(":")
                if key in ("RssAnon", "RssFile"):
                    out[key[3:].lower()] = int(val.split()[0]) * 1024 / 1e6
    except OSError:
        pass
    return out


def _cold_open(engine: str, path: str):
    """Opens `engine` at `path`; returns a one-query search function."""
    if engine == "ultrafine_store_mmap":
        st = VerifiedStore.load(path, mmap=True)
        return lambda q: st.search(q, k=10, threads=None)
    if engine == "ultrafine_index_mmap":
        ix = VerifiedIndex.load(path, mmap=True)
        return lambda q: ix.search(q, k=10, threads=None)
    if engine in ("faiss_mmap", "faiss_ram"):
        # IO_FLAG_MMAP alone still copies the code arrays into RAM; IO_FLAG_MMAP_IFC maps them.
        flags = faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY if engine == "faiss_mmap" else 0
        fi = faiss.read_index(path, flags)
        return lambda q: fi.search(q[None, :], 10)
    if engine == "lancedb":
        tbl = lancedb.connect(path).open_table("docs")
        return lambda q: tbl.search(q).limit(10).select(["id"]).to_list()
    if engine == "chromadb":
        col = chromadb.PersistentClient(path=path).get_collection("docs")
        return lambda q: col.query(query_embeddings=[q.tolist()], n_results=10, include=[])
    if engine in ("zvec_mmap", "zvec_ram"):
        import zvec

        comp.zvec_init(CORES)
        zc = zvec.open(path, zvec.CollectionOption(read_only=True, enable_mmap=engine == "zvec_mmap"))
        return lambda q: comp.zvec_search(zc, q, 10)
    raise ValueError(engine)


def _cold_worker(engine: str, path: str, query_path: str, dim: int, metric: str, n_queries: int) -> dict[str, Any]:
    Q = np.load(query_path, allow_pickle=False)
    if engine in ("lancedb", "chromadb"):
        n_queries = min(n_queries, 200)
    rss_base, split_base = rss_mb(), rss_split_mb()
    t0 = time.perf_counter()
    search = _cold_open(engine, path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    rss_load, split_load = rss_mb(), rss_split_mb()
    t1 = time.perf_counter()
    search(Q[0])
    first_q_ms = (time.perf_counter() - t1) * 1000.0
    for i in range(n_queries):
        search(Q[i % len(Q)])
    rss_after, split_after = rss_mb(), rss_split_mb()

    row: dict[str, Any] = {
        "engine": engine,
        "load_ms": load_ms,
        "first_q_ms": first_q_ms,
        "rss_base_mb": rss_base,
        "rss_after_load_mb": rss_load,
        "rss_after_queries_mb": rss_after,
        "rss_delta_load_mb": max(0.0, rss_load - rss_base),
        "rss_delta_queries_mb": max(0.0, rss_after - rss_load),
    }
    for kind in ("anon", "file"):
        if split_base[kind] is not None:
            row[f"rss_{kind}_after_queries_mb"] = split_after[kind]
            row[f"rss_{kind}_delta_mb"] = split_after[kind] - split_base[kind]
    return row


def bench_cold_start(tmp_dir: Path, cold: bool = False, only_ultrafine: bool = False) -> list[dict[str, Any]]:
    # Files were just written, so without `--cold` (sudo purge before each worker, macOS) this
    # measures a fresh-process open with a warm page cache, not a cold disk.
    cache = "cold: purged" if cold else "warm page cache"
    print(f"\n==================== §2.3 Fresh-Process Open & RSS ({cache}) ====================")
    rows: list[dict[str, Any]] = []

    configs: list[tuple[str, np.ndarray, np.ndarray, str, bool]] = []
    # 100k x 384d (from arxiv_50k doubled or scifact tiled cleanly -> use real scifact base + deterministic tile)
    sci = np.load(CACHE_DIR / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
    D_sci = np.ascontiguousarray(sci["D_fp32"], dtype=np.float32)
    Q_sci = np.ascontiguousarray(sci["Q_fp32"][:100], dtype=np.float32)
    rng = np.random.default_rng(7)
    idx_100k = rng.integers(0, len(D_sci), size=100_000)
    D_100k_384 = np.ascontiguousarray(D_sci[idx_100k], dtype=np.float32)
    configs.append(("100k_384d", D_100k_384, Q_sci, "cosine", True))

    db100 = np.load(CACHE_DIR / "dbpedia1536_100k.npz", allow_pickle=False)
    configs.append(("100k_1536d", np.ascontiguousarray(db100["D_fp32"], dtype=np.float32), np.ascontiguousarray(db100["Q_fp32"], dtype=np.float32), "cosine", True))

    with h5py.File(CACHE_DIR / "sift-128-euclidean.hdf5", "r") as f:
        D_sift = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        Q_sift = np.ascontiguousarray(f["test"][:100], dtype=np.float32)
    configs.append(("1M_128d_sift", D_sift, Q_sift, "l2", False))

    for label, D, Q, metric, include_chroma in configs:
        if COLD_CORPORA and label not in COLD_CORPORA:
            continue
        n_d, dim = D.shape
        work = tmp_dir / f"cold_{label}"
        work.mkdir(parents=True, exist_ok=True)
        # Static competitor artifacts cached in INDEX_CACHE across thread passes
        def build_static(d: Path) -> None:
            np.save(d / "queries.npy", Q)
            f_idx = faiss.IndexFlatIP(dim) if metric == "cosine" else faiss.IndexFlatL2(dim)
            f_idx.add(D)
            faiss.write_index(f_idx, str(d / "faiss.index"))
            del f_idx

            ldb = lancedb.connect(str(d / "lance"))
            tbl_data = pa.table(
                {
                    "id": pa.array(list(range(n_d)), type=pa.int64()),
                    "vector": pa.FixedSizeListArray.from_arrays(pa.array(D.reshape(-1), type=pa.float32()), dim),
                }
            )
            ldb.create_table("docs", data=tbl_data, mode="overwrite")
            del ldb, tbl_data

            if include_chroma:
                cc = chromadb.PersistentClient(path=str(d / "chroma"))
                col = cc.create_collection("docs", metadata={"hnsw:space": "ip", "hnsw:M": 32, "hnsw:construction_ef": 64, "hnsw:num_threads": CORES})
                for s in range(0, n_d, 5_000):
                    e = min(n_d, s + 5_000)
                    col.add(ids=[str(i) for i in range(s, e)], embeddings=D[s:e].tolist())
                del col, cc

        if only_ultrafine:
            q_npy = work / "queries.npy"
            np.save(q_npy, Q)
        else:
            static_dir, _ = comp.dir_cached(
                f"cold_{label}_l{lancedb.__version__}_c{chromadb.__version__}_f{faiss.__version__}",
                build_static,
                build_threads=CORES,
            )
            q_npy = static_dir / "queries.npy"
            faiss_path = static_dir / "faiss.index"
            lance_dir = static_dir / "lance"

        # Ultrafine artifacts built fresh in tmp_dir to measure the active build
        uf_store_dir = work / "uf_store"
        st = VerifiedStore(name=label, dim=dim, metric=metric)
        for s in range(0, n_d, 50_000):
            e = min(n_d, s + 50_000)
            st.upsert(D[s:e], ids=[str(i) for i in range(s, e)])
        st.save(str(uf_store_dir))
        del st

        uf_idx_dir = work / "uf_index"
        if metric == "cosine":
            idx = VerifiedIndex.from_numpy(D)
            idx.save(str(uf_idx_dir))
            del idx

        engines = [
            ("ultrafine_store_mmap", uf_store_dir),
            *( [("ultrafine_index_mmap", uf_idx_dir)] if metric == "cosine" else [] ),
        ]
        if not only_ultrafine:
            engines.extend([
                ("faiss_mmap", faiss_path),
                ("faiss_ram", faiss_path),
                ("lancedb", lance_dir),
            ])
            if include_chroma:
                engines.append(("chromadb", static_dir / "chroma"))
            zc, z_path, _ = comp.zvec_cached(f"cold_{label}", "flat", metric, D, CORES)
            zc.close()
            engines.extend([("zvec_mmap", z_path), ("zvec_ram", z_path)])

        gc.collect()
        for eng_name, eng_path in engines:
            cmd = [
                sys.executable, __file__,
                "--cold-worker", eng_name,
                "--worker-path", str(eng_path),
                "--worker-queries", str(q_npy),
                "--worker-dim", str(dim),
                "--worker-metric", metric,
                "--worker-n-queries", "1000",
                "--cores", str(CORES),
            ]
            # Median of 3 fresh-process opens by load time: one open right after the build
            # catches write-back of the files just written.
            runs = []
            for _ in range(3):
                if cold:
                    subprocess.run(["sudo", "purge"], check=True)
                out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
                runs.append(json.loads(out))
            runs.sort(key=lambda r: r["load_ms"])
            res = runs[len(runs) // 2]
            res["runs"] = len(runs)
            res["load_ms_min"], res["load_ms_max"] = runs[0]["load_ms"], runs[-1]["load_ms"]
            fq = sorted(r["first_q_ms"] for r in runs)
            res["first_q_ms_min"], res["first_q_ms_max"] = fq[0], fq[-1]
            res["page_cache"] = cache
            res["corpus"] = label
            res["n_docs"] = n_d
            res["dim"] = dim
            rows.append(res)
            print(
                f"  {label:12s} | {eng_name:22s} | load={res['load_ms']:7.1f}ms "
                f"[{res['load_ms_min']:.1f}-{res['load_ms_max']:.1f}, n={len(runs)}] | "
                f"1st_q={res['first_q_ms']:6.2f}ms | RSS_load=+{res['rss_delta_load_mb']:6.1f}MB | "
                f"RSS_1kq=+{res['rss_delta_queries_mb']:5.1f}MB (total {res['rss_after_queries_mb']:6.1f}MB)"
                + (
                    f" | anon=+{res['rss_anon_delta_mb']:6.1f}MB file=+{res['rss_file_delta_mb']:6.1f}MB"
                    if "rss_anon_delta_mb" in res else ""
                )
            )
        shutil.rmtree(work, ignore_errors=True)
    return rows


# ============================================================================
# §2.4b Reader latency while writes sync and while compact() runs
# ============================================================================

def bench_reader_stalls(
    D: np.ndarray,
    Q: np.ndarray,
    tmp_dir: Path,
    interval_ms: float = 2.0,
    write_interval_ms: float = 1.0,
    n_writes: int = 1000,
) -> list[dict[str, Any]]:
    """Per fsync policy: one open-loop reader thread (1T search every `interval_ms`) while the main
    thread runs `steady` (no writes, 1 s), `writes` (`n_writes` single-record upserts and deletes
    scheduled every `write_interval_ms`, open loop), `settle` (0.5 s), `compact` (one
    `compact()` over the resulting tombstones) and `post` (0.5 s).

    Per phase (by scheduled send time) the reader reports `lat` (scheduled send to done: includes
    waiting behind the store lock and any backlog it causes) and `svc` (actual send to done: the
    call alone). Writes report the same pair."""
    print(f"\n==================== §2.4b Reader latency under writes & compact() "
          f"({len(D):,} x {D.shape[1]}d, reader every {interval_ms:g} ms, "
          f"writes every {write_interval_ms:g} ms) ====================")
    n_d, dim = D.shape
    rows: list[dict[str, Any]] = []

    def pct(a: list[float]) -> dict[str, float]:
        x = np.asarray(a if a else [np.nan])
        return {"p50_ms": float(np.percentile(x, 50)), "p99_ms": float(np.percentile(x, 99)), "max_ms": float(x.max())}

    for policy in (comp.WRITE_POLICY, "group_commit", "every_op"):
        uf_dir = tmp_dir / f"stall_{policy}"
        st = VerifiedStore(name="stall", dim=dim, metric="cosine")
        st.upsert(D, ids=[str(i) for i in range(n_d)])
        st.save(str(uf_dir))
        del st
        st = VerifiedStore.load(str(uf_dir), mmap=True, auto_persist=True, fsync_policy=policy)
        for qi in range(50):
            st.search(Q[qi % len(Q)], k=10, threads=1)

        marks: list[tuple[float, str]] = []
        samples: list[tuple[float, float, float]] = []  # (scheduled, sent, done)
        stop = threading.Event()

        def reader() -> None:
            t_next = time.perf_counter()
            i = 0
            while not stop.is_set():
                now = time.perf_counter()
                if now < t_next:
                    time.sleep(t_next - now)
                    continue
                t_send = time.perf_counter()
                st.search(Q[i % len(Q)], k=10, threads=1)
                samples.append((t_next, t_send, time.perf_counter()))
                t_next += interval_ms / 1000.0
                i += 1

        rng = np.random.default_rng(2026)
        writes: list[tuple[float, float, float]] = []
        th = threading.Thread(target=reader, daemon=True)
        marks.append((time.perf_counter(), "steady"))
        th.start()
        time.sleep(1.0)
        t_w = time.perf_counter()
        marks.append((t_w, "writes"))
        for j in range(n_writes):
            t_sched = t_w + j * write_interval_ms / 1000.0
            now = time.perf_counter()
            if now < t_sched:
                time.sleep(t_sched - now)
            t_send = time.perf_counter()
            if j % 3 == 2:
                st.delete([str(n_d - 1 - j // 3)])
            else:
                st.upsert(D[int(rng.integers(0, n_d))][None, :], ids=[str(int(rng.integers(0, n_d // 2)))])
            writes.append((t_sched, t_send, time.perf_counter()))
        marks.append((time.perf_counter(), "settle"))
        time.sleep(0.5)
        marks.append((time.perf_counter(), "compact"))
        t0 = time.perf_counter()
        st.compact()
        compact_ms = (time.perf_counter() - t0) * 1000.0
        marks.append((time.perf_counter(), "post"))
        time.sleep(0.5)
        stop.set()
        th.join()
        st.close()
        del st
        shutil.rmtree(uf_dir, ignore_errors=True)

        def phase_of(t: float) -> str:
            name = marks[0][1]
            for t_mark, m in marks:
                if t >= t_mark:
                    name = m
            return name

        lat: dict[str, list[float]] = {m: [] for _, m in marks}
        svc: dict[str, list[float]] = {m: [] for _, m in marks}
        for t_sched, t_send, t_done in samples:
            lat[phase_of(t_sched)].append((t_done - t_sched) * 1000.0)
            svc[phase_of(t_sched)].append((t_done - t_send) * 1000.0)
        row: dict[str, Any] = {
            "policy": policy,
            "durability": comp.DURABILITY.get(f"ultrafine {policy}", policy),
            "reader_interval_ms": interval_ms,
            "write_interval_ms": write_interval_ms,
            "n_writes": n_writes,
            "writes_wall_ms": (marks[2][0] - marks[1][0]) * 1000.0,
            "compact_ms": compact_ms,
            "write_lat": pct([(d - s_) * 1000.0 for s_, _, d in writes]),
            "write_svc": pct([(d - t) * 1000.0 for _, t, d in writes]),
            "phases": {m: {"n": len(lat[m]), "lat": pct(lat[m]), "svc": pct(svc[m])} for m in lat},
        }
        rows.append(row)
        ph = row["phases"]
        print(f"  {policy:12s} | writes {n_writes} in {row['writes_wall_ms']:7.1f}ms "
              f"svc p99={row['write_svc']['p99_ms']:.3f} | compact={compact_ms:6.1f}ms")
        for m in ph:
            print(f"      {m:8s} n={ph[m]['n']:5d} | lat p50={ph[m]['lat']['p50_ms']:8.3f} p99={ph[m]['lat']['p99_ms']:8.3f} "
                  f"max={ph[m]['lat']['max_ms']:8.3f} | svc p99={ph[m]['svc']['p99_ms']:8.3f} max={ph[m]['svc']['max_ms']:8.3f}")
    return rows


# ============================================================================
# §2.4 Mutable Workload Lifecycle (Churn & compact())
# ============================================================================

def bench_churn_compact(
    D_50k: np.ndarray, Q: np.ndarray, tmp_dir: Path, q_client: QdrantClient | None, only_ultrafine: bool = False
) -> dict[str, Any]:
    print("\n==================== §2.4 Mutable Churn & compact() (50k x 384d, 10k mixed ops) ====================")
    n_d, dim = D_50k.shape

    # Our store persists through its WAL like every competitor here: `batched` matches their
    # measured per-write durability (bench/durability_probe.py), `every_op` is the strict row.
    per_policy: dict[str, Any] = {}
    for policy in (comp.WRITE_POLICY, "every_op"):
        rng = np.random.default_rng(2026)
        print(f"  -- ultrafine fsync_policy={policy}: {comp.DURABILITY['ultrafine ' + policy]}")
        # Use 384d slice or full 384d
        uf_dir = tmp_dir / "churn_uf"
        st = VerifiedStore(name="churn", dim=dim, metric="cosine")
        st.upsert(D_50k, ids=[str(i) for i in range(n_d)])
        st.save(str(uf_dir))
        del st
        st = VerifiedStore.load(str(uf_dir), mmap=True, auto_persist=True, fsync_policy=policy)

        # Measure checkpoints across deletion/churn ratio 0% -> 25%
        checkpoints: list[dict[str, Any]] = []
        deleted_ids: list[str] = []
        next_id = n_d

        def probe_search(label: str) -> dict[str, float]:
            lats = []
            for qi in range(50):
                t0 = time.perf_counter()
                _, _ = st.search(Q[qi % len(Q)], k=10, threads=None)
                lats.append((time.perf_counter() - t0) * 1000.0)
            info = st.info()
            s = latency_stats(lats)
            print(f"  [{label:16s}] live={info['count']:,} tomb={info['tombstones']:,} | p50={s['p50_ms']:.3f} p99={s['p99_ms']:.3f}ms")
            return {"stage": label, "live": info["count"], "tombstones": info["tombstones"], **s}

        checkpoints.append(probe_search("0% initial"))

        # Run 10,000 mixed ops in 5 waves of 2,000 ops (50% search, 25% upsert overwrite, 15% update, 10% delete)
        op_latencies: dict[str, list[float]] = {"search": [], "upsert": [], "update": [], "delete": []}
        for wave in range(5):
            for op_idx in range(2000):
                r = op_idx % 20
                if r < 10:  # 50% search
                    t0 = time.perf_counter()
                    _, _ = st.search(Q[(wave * 2000 + op_idx) % len(Q)], k=10, threads=None)
                    op_latencies["search"].append((time.perf_counter() - t0) * 1000.0)
                elif r < 15:  # 25% upsert overwrite
                    target = str(int(rng.integers(0, n_d)))
                    vec = D_50k[int(rng.integers(0, n_d))]
                    t0 = time.perf_counter()
                    st.upsert(vec[None, :], ids=[target])
                    op_latencies["upsert"].append((time.perf_counter() - t0) * 1000.0)
                elif r < 18:  # 15% update
                    target = str(int(rng.integers(0, n_d)))
                    vec = D_50k[int(rng.integers(0, n_d))]
                    t0 = time.perf_counter()
                    st.update(target, vector=vec, payload={"wave": wave})
                    op_latencies["update"].append((time.perf_counter() - t0) * 1000.0)
                else:  # 10% delete (distinct ids so tombstones accumulate)
                    target = str(next_id - 1 - len(deleted_ids))
                    deleted_ids.append(target)
                    t0 = time.perf_counter()
                    st.delete([target])
                    op_latencies["delete"].append((time.perf_counter() - t0) * 1000.0)
            checkpoints.append(probe_search(f"wave_{wave+1}"))

        # Compact, with one open-loop reader (1T search scheduled every 2 ms; latency from the
        # scheduled time, so a stalled reader's queue counts) running until compact() returns.
        samples: list[tuple[float, float]] = []  # (scheduled, done)
        stop = threading.Event()

        def reader() -> None:
            t_next, i = time.perf_counter(), 0
            while not stop.is_set():
                now = time.perf_counter()
                if now < t_next:
                    time.sleep(t_next - now)
                    continue
                st.search(Q[i % len(Q)], k=10, threads=1)
                samples.append((t_next, time.perf_counter()))
                t_next += 0.002
                i += 1

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        time.sleep(0.05)
        t0 = time.perf_counter()
        st.compact()
        t1 = time.perf_counter()
        stop.set()
        th.join()
        compact_ms = (t1 - t0) * 1000.0
        in_win = [(d - sch) * 1000.0 for sch, d in samples if sch < t1 and d > t0]
        compact_reads = {"n": len(in_win), **(latency_stats(in_win) if in_win else {}),
                         "max_ms": max(in_win) if in_win else None}
        print(f"  [compact()] wall={compact_ms:.1f} ms | reader during compact: n={len(in_win)} "
              f"p50={compact_reads.get('p50_ms', float('nan')):.3f} p99={compact_reads.get('p99_ms', float('nan')):.3f} "
              f"max={compact_reads['max_ms'] or float('nan'):.3f} ms")
        checkpoints.append(probe_search("post_compact"))
        st.close()
        del st
        shutil.rmtree(uf_dir, ignore_errors=True)
        per_policy[policy] = {
            "durability": comp.DURABILITY[f"ultrafine {policy}"],
            "checkpoints": checkpoints,
            "compact_ms": compact_ms,
            "compact_reader": compact_reads,
            "op_latencies": {k: latency_stats(v) for k, v in op_latencies.items()},
        }

    if only_ultrafine:
        return {
            "ultrafine": per_policy,
            "competitor_deletes": [],
            "durability": {},
        }

    # Competitor write/delete churn comparison on same 50k x 384d (100 delete/update ops)
    competitor_churn: list[dict[str, Any]] = []
    # FAISS IndexIDMap2(IndexFlatIP): remove_ids + add
    f_idx = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    f_idx.add_with_ids(D_50k, np.arange(n_d, dtype=np.int64))
    del_lats = []
    for i in range(100):
        t0 = time.perf_counter()
        f_idx.remove_ids(np.array([i], dtype=np.int64))
        del_lats.append((time.perf_counter() - t0) * 1000.0)
    competitor_churn.append({"engine": "FAISS IndexIDMap2(FlatIP) delete", **latency_stats(del_lats)})
    del f_idx

    # FAISS HNSW full rebuild on delete (since HNSW has no remove_ids)
    f_hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    f_hnsw.hnsw.efConstruction = 64
    f_hnsw.add(D_50k)
    t0 = time.perf_counter()
    f_hnsw2 = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    f_hnsw2.hnsw.efConstruction = 64
    f_hnsw2.add(D_50k[1:])
    hnsw_rebuild_ms = (time.perf_counter() - t0) * 1000.0
    competitor_churn.append({"engine": "FAISS HNSW delete (full rebuild)", "mean_ms": hnsw_rebuild_ms, "p50_ms": hnsw_rebuild_ms, "p99_ms": hnsw_rebuild_ms})
    del f_hnsw, f_hnsw2

    # Qdrant delete/upsert latency
    col = "churn_50k"
    if q_client.collection_exists(col):
        q_client.delete_collection(col)
    q_client.create_collection(col, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    for s in range(0, n_d, 2500):
        e = min(n_d, s + 2500)
        q_client.upload_collection(col, vectors=D_50k[s:e], ids=list(range(s, e)), parallel=1)
    wait_qdrant_green(q_client, col)
    q_del_lats = []
    for i in range(100):
        t0 = time.perf_counter()
        q_client.delete(col, points_selector=models.PointIdsList(points=[i]))
        q_del_lats.append((time.perf_counter() - t0) * 1000.0)
    competitor_churn.append({"engine": "Qdrant 1.20 delete (gRPC)", **latency_stats(q_del_lats)})
    q_client.delete_collection(col)

    # ChromaDB delete latency
    chroma_dir = tmp_dir / "churn_chroma"
    cc = chromadb.PersistentClient(path=str(chroma_dir))
    c_col = cc.create_collection("churn", metadata={"hnsw:num_threads": CORES})
    for s in range(0, n_d, 5000):
        e = min(n_d, s + 5000)
        c_col.add(ids=[str(i) for i in range(s, e)], embeddings=D_50k[s:e].tolist())
    c_del_lats = []
    for i in range(100):
        t0 = time.perf_counter()
        c_col.delete(ids=[str(i)])
        c_del_lats.append((time.perf_counter() - t0) * 1000.0)
    competitor_churn.append({"engine": "Chroma 1.5 delete", **latency_stats(c_del_lats)})
    del c_col, cc
    shutil.rmtree(chroma_dir, ignore_errors=True)

    for c in competitor_churn:
        print(f"  [competitor] {c['engine']:36s} | p50={c['p50_ms']:7.3f} p99={c['p99_ms']:7.3f}ms")

    return {
        "ultrafine": per_policy,
        "competitor_deletes": competitor_churn,
        "durability": {k: v for k, v in comp.DURABILITY.items() if not k.startswith("ultrafine")},
    }


# ============================================================================
# §2.5 Zero-Read Certificate & Exact-Read Histogram
# ============================================================================

def bench_certificate_histogram(tmp_dir: Path) -> list[dict[str, Any]]:
    print("\n==================== §2.5 Zero-Read Certificate & Exact-Read Histogram ====================")
    rows: list[dict[str, Any]] = []
    datasets = [
        ("scifact_384d", CACHE_DIR / "scifact__BAAI__bge-small-en-v1.5.npz", 300),
        ("nfcorpus_384d", CACHE_DIR / "nfcorpus__BAAI__bge-small-en-v1.5.npz", 323),
        ("arxiv_100k_768d", CACHE_DIR / "arxiv768_100k.npz", 100),
        ("dbpedia_100k_1536d", CACHE_DIR / "dbpedia1536_100k.npz", 100),
    ]
    for name, path, max_q in datasets:
        npz = np.load(path, allow_pickle=False)
        D = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
        Q = np.ascontiguousarray(npz["Q_fp32"][:max_q], dtype=np.float32)
        n_d, dim = D.shape
        padded_dim = ((dim + 31) // 32) * 32
        uf = VerifiedIndex.from_numpy(D, mmap_path=str(tmp_dir / f"hist_{name}.bin"))
        for ordered in (True,):
            _, _, certs = uf.search_batch(Q, k=10, threads=None)
            sure = np.array([c.sure_winners_count for c in certs])
            bound = np.array([c.boundary_rescore_count for c in certs])
            reads = np.array([c.exact_reads_performed for c in certs])
            zero = np.array([c.boundary_empty for c in certs], dtype=bool)
            bytes_uf = float(np.mean(reads)) * padded_dim * 2.0
            bytes_3x = 30.0 * dim * 4.0
            bytes_fp32 = float(n_d) * dim * 4.0
            row = {
                "dataset": name,
                "n_docs": n_d,
                "dim": dim,
                "n_queries": len(Q),
                "ordered": ordered,
                "sure_winners_mean": float(sure.mean()),
                "boundary_mean": float(bound.mean()),
                "exact_reads_mean": float(reads.mean()),
                "exact_reads_median": float(np.median(reads)),
                "exact_reads_p95": float(np.percentile(reads, 95)),
                "exact_reads_max": int(reads.max()),
                "boundary_empty_pct": float(zero.mean() * 100.0),
                "pruning_rate_pct": float((1.0 - reads.mean() / n_d) * 100.0),
                "disk_bytes_per_q_uf": bytes_uf,
                "disk_bytes_per_q_3x_fp32": bytes_3x,
                "disk_bytes_per_q_full_fp32": bytes_fp32,
            }
            rows.append(row)
            print(
                f"  {name:18s} | ord={str(ordered):5s} | sure={sure.mean():5.2f} | "
                f"reads mean={reads.mean():5.2f} med={np.median(reads):4.1f} p95={np.percentile(reads,95):5.1f} | "
                f"boundary_empty={100*zero.mean():5.1f}% | bytes/q={bytes_uf:8.0f}B (vs 3x={bytes_3x:8.0f}B)"
            )
        del uf
        gc.collect()
    return rows


# ============================================================================
# §2.6 Arbitrary Dimensions & Native Rust MMR
# ============================================================================

def bench_dims_and_mmr(D_768: np.ndarray, Q_768: np.ndarray) -> dict[str, Any]:
    print("\n==================== §2.6 Arbitrary Dimensions & Native Rust MMR ====================")
    rng = np.random.default_rng(123)
    dims = [6, 31, 32, 33, 384, 385, 1024, 1536, 3072]
    dim_rows: list[dict[str, Any]] = []
    n_d = 50_000
    n_q = 100
    for dim in dims:
        raw = rng.standard_normal((n_d + n_q, dim)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        D_d, Q_d = np.ascontiguousarray(raw[:n_d]), np.ascontiguousarray(raw[n_d:])
        t0 = time.perf_counter()
        idx = VerifiedIndex.from_numpy(D_d)
        build_ms = (time.perf_counter() - t0) * 1000.0
        _ = idx.search(Q_d[0], k=10, threads=None)
        lats = []
        for qi in range(n_q):
            t0 = time.perf_counter()
            _ = idx.search(Q_d[qi], k=10, threads=None)
            lats.append((time.perf_counter() - t0) * 1000.0)
        st = latency_stats(lats)
        row = {
            "dim": dim,
            "padded_dim": idx.padded_dim,
            "ram_mb": idx.quantized_ram_bytes / 1e6,
            "fp32_ram_mb": D_d.nbytes / 1e6,
            "build_ms": build_ms,
            **st,
        }
        dim_rows.append(row)
        print(
            f"  dim={dim:4d} (pad={idx.padded_dim:4d}) | RAM={row['ram_mb']:6.2f}MB ({row['fp32_ram_mb']/row['ram_mb']:.2f}x) | "
            f"bld={build_ms:6.1f}ms | p50={st['p50_ms']:.3f} p99={st['p99_ms']:.3f}ms"
        )
        del idx, raw, D_d, Q_d

    # MMR benchmark: 50k x 768d, k=10, fetch_k=40, lambda=0.5
    D_50k = np.ascontiguousarray(D_768[:50_000], dtype=np.float32)
    st_mmr = VerifiedStore(name="mmr_50k", dim=768, metric="cosine")
    for s in range(0, 50_000, 25_000):
        st_mmr.upsert(D_50k[s : s + 25_000], ids=[str(i) for i in range(s, s + 25_000)])

    _ = st_mmr.search_mmr(Q_768[0], k=10, fetch_k=40, lambda_mult=0.5, threads=None)
    rust_mmr_lats = []
    for qi in range(len(Q_768)):
        t0 = time.perf_counter()
        _, _ = st_mmr.search_mmr(Q_768[qi], k=10, fetch_k=40, lambda_mult=0.5, threads=None)
        rust_mmr_lats.append((time.perf_counter() - t0) * 1000.0)

    # Python/NumPy post-hoc MMR (matching LangChain's maximal_marginal_relevance loop over fetch_k=40)
    def python_mmr(q: np.ndarray, k: int = 10, fetch_k: int = 40, lam: float = 0.5) -> list[str]:
        hits, _ = st_mmr.search(q, k=fetch_k, threads=None)
        ids = [h["id"] for h in hits]
        idx_arr = np.array([int(i) for i in ids], dtype=np.int64)
        embs = D_50k[idx_arr]
        sim_to_q = embs @ q
        pairwise = embs @ embs.T
        selected = [int(np.argmax(sim_to_q))]
        remaining = [i for i in range(len(ids)) if i != selected[0]]
        while len(selected) < min(k, len(ids)) and remaining:
            best_score = -1e9
            best_pos = remaining[0]
            for pos in remaining:
                redundancy = float(np.max(pairwise[pos, selected]))
                mmr_score = lam * float(sim_to_q[pos]) - (1.0 - lam) * redundancy
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_pos = pos
            selected.append(best_pos)
            remaining.remove(best_pos)
        return [ids[i] for i in selected]

    _ = python_mmr(Q_768[0])
    py_mmr_lats = []
    for qi in range(len(Q_768)):
        t0 = time.perf_counter()
        _ = python_mmr(Q_768[qi])
        py_mmr_lats.append((time.perf_counter() - t0) * 1000.0)

    mmr_res = {
        "rust_search_mmr": latency_stats(rust_mmr_lats),
        "python_posthoc_mmr": latency_stats(py_mmr_lats),
    }
    print(
        f"  MMR (50k x 768d, k=10, fetch_k=40): Rust={mmr_res['rust_search_mmr']['p50_ms']:.3f}ms "
        f"vs Python={mmr_res['python_posthoc_mmr']['p50_ms']:.3f}ms"
    )
    del st_mmr
    return {"dimensions": dim_rows, "mmr": mmr_res}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-worker", type=str, default=None)
    parser.add_argument("--worker-path", type=str, default=None)
    parser.add_argument("--worker-queries", type=str, default=None)
    parser.add_argument("--worker-dim", type=int, default=384)
    parser.add_argument("--worker-metric", type=str, default="cosine")
    parser.add_argument("--worker-n-queries", type=int, default=1000)
    parser.add_argument(
        "--only-filter-cliff",
        action="store_true",
        help="Run only §2.2 filter selectivity cliff (v0.3.0 payload-indexed) and refresh JSON caches.",
    )
    parser.add_argument("--cold", action="store_true", help="sudo purge before each §2.3 worker (macOS)")
    parser.add_argument("--cold-corpora", default="", help="Comma-separated §2.3 corpora (default: all)")
    parser.add_argument(
        "--only-cold-start",
        action="store_true",
        help="Run only §2.3 cold start and update cold_start_mmap in the JSON cache.",
    )
    parser.add_argument(
        "--only-reader-stalls",
        action="store_true",
        help="Run only §2.4b reader latency under writes/compact() and update reader_stalls in the JSON cache.",
    )
    parser.add_argument(
        "--only-churn",
        action="store_true",
        help="Run only §2.4 churn & compact() and update churn_compact in the JSON cache.",
    )
    parser.add_argument("--only-ultrafine", action="store_true")
    args = parser.parse_args()

    if args.cold_worker is not None:
        res = _cold_worker(
            args.cold_worker, args.worker_path, args.worker_queries, args.worker_dim, args.worker_metric, args.worker_n_queries
        )
        print(json.dumps(res))
        return

    out_path = comp.results_dir() / "v2_standalone_systems.json"
    COLD_CORPORA.update(c for c in args.cold_corpora.split(",") if c)
    if args.only_cold_start:
        with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
            cold_rows = bench_cold_start(Path(td), cold=args.cold, only_ultrafine=args.only_ultrafine)
        existing = json.loads(out_path.read_text()) if out_path.exists() else {"hardware": comp.hardware(CORES_DESC)}
        existing["cold_start_mmap"] = cold_rows
        comp.stamp_sections(existing, CORES, "cold_start_mmap")
        with out_path.open("w") as f:
            json.dump(existing, f, indent=2)
        print(f"[updated] {out_path}")
        return
    ax100 = np.load(CACHE_DIR / "arxiv768_100k.npz", allow_pickle=False)
    D_ax = np.ascontiguousarray(ax100["D_fp32"], dtype=np.float32)
    Q_ax = np.ascontiguousarray(ax100["Q_fp32"], dtype=np.float32)

    if args.only_filter_cliff:
        with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
            tmp_dir = Path(td)
            if args.only_ultrafine:
                filter_rows = bench_filter_cliff(D_ax, Q_ax, tmp_dir, None, None, only_ultrafine=True)
            else:
                q_proc, q_client = start_qdrant(comp.qdrant_storage())
                pg_proc, pg_conn = comp.start_postgres(comp.pg_storage("systems"), CORES)
                try:
                    filter_rows = bench_filter_cliff(D_ax, Q_ax, tmp_dir, q_client, pg_conn)
                finally:
                    comp.stop_postgres(pg_proc, pg_conn)
                    comp.stop_qdrant(q_proc, q_client)
        fc_path = CACHE_DIR / "v3_filter_cliff.json"
        fc_payload = {
            "hardware": comp.hardware(CORES_DESC),
            "version": "v0.3.0-payload-indexed",
            "filter_selectivity_cliff": filter_rows,
        }
        comp.stamp_sections(fc_payload, CORES, "filter_selectivity_cliff")
        with fc_path.open("w") as f:
            json.dump(fc_payload, f, indent=2)
        print(f"\n[saved] {fc_path}")
        if out_path.exists():
            with out_path.open() as f:
                existing = json.load(f)
            existing["filter_selectivity_cliff"] = filter_rows
            existing["filter_selectivity_cliff_version"] = "v0.3.0-payload-indexed"
            comp.stamp_sections(existing, CORES, "filter_selectivity_cliff")
            with out_path.open("w") as f:
                json.dump(existing, f, indent=2)
            print(f"[updated] {out_path}")
        return

    sci = np.load(CACHE_DIR / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
    D_sci = np.ascontiguousarray(sci["D_fp32"], dtype=np.float32)
    Q_sci = np.ascontiguousarray(sci["Q_fp32"], dtype=np.float32)
    rng = np.random.default_rng(42)
    D_50k_384 = np.ascontiguousarray(D_sci[rng.integers(0, len(D_sci), size=50_000)], dtype=np.float32)

    if args.only_churn:
        with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
            if args.only_ultrafine:
                churn_res = bench_churn_compact(D_50k_384, Q_sci, Path(td), None, only_ultrafine=True)
            else:
                q_proc, q_client = start_qdrant(comp.qdrant_storage())
                try:
                    churn_res = bench_churn_compact(D_50k_384, Q_sci, Path(td), q_client)
                finally:
                    comp.stop_qdrant(q_proc, q_client)
        existing = json.loads(out_path.read_text()) if out_path.exists() else {"hardware": comp.hardware(CORES_DESC)}
        existing["churn_compact"] = churn_res
        comp.stamp_sections(existing, CORES, "churn_compact")
        out_path.write_text(json.dumps(existing, indent=2))
        print(f"[updated] {out_path}")
        return

    if args.only_reader_stalls:
        with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
            stall_rows = bench_reader_stalls(D_50k_384, Q_sci, Path(td))
        existing = json.loads(out_path.read_text()) if out_path.exists() else {"hardware": comp.hardware(CORES_DESC)}
        existing["reader_stalls"] = stall_rows
        comp.stamp_sections(existing, CORES, "reader_stalls")
        out_path.write_text(json.dumps(existing, indent=2))
        print(f"[updated] {out_path}")
        return

    with tempfile.TemporaryDirectory(prefix="uf_sys_") as td:
        tmp_dir = Path(td)
        if args.only_ultrafine:
            filter_rows = bench_filter_cliff(D_ax, Q_ax, tmp_dir, None, None, only_ultrafine=True)
            cold_rows = bench_cold_start(tmp_dir, cold=args.cold, only_ultrafine=True)
            churn_res = bench_churn_compact(D_50k_384, Q_sci, tmp_dir, None, only_ultrafine=True)
            stall_rows = bench_reader_stalls(D_50k_384, Q_sci, tmp_dir)
            hist_rows = bench_certificate_histogram(tmp_dir)
            dim_mmr_res = bench_dims_and_mmr(D_ax, Q_ax)
        else:
            q_proc, q_client = start_qdrant(comp.qdrant_storage())
            pg_proc, pg_conn = comp.start_postgres(comp.pg_storage("systems"), CORES)
            try:
                filter_rows = bench_filter_cliff(D_ax, Q_ax, tmp_dir, q_client, pg_conn)
                comp.stop_postgres(pg_proc, pg_conn)
                cold_rows = bench_cold_start(tmp_dir, cold=args.cold)
                churn_res = bench_churn_compact(D_50k_384, Q_sci, tmp_dir, q_client)
                stall_rows = bench_reader_stalls(D_50k_384, Q_sci, tmp_dir)
                hist_rows = bench_certificate_histogram(tmp_dir)
                dim_mmr_res = bench_dims_and_mmr(D_ax, Q_ax)
            finally:
                comp.stop_qdrant(q_proc, q_client)

    payload = {
        "hardware": comp.hardware(CORES_DESC),
        "filter_selectivity_cliff": filter_rows,
        "cold_start_mmap": cold_rows,
        "churn_compact": churn_res,
        "reader_stalls": stall_rows,
        "certificate_histogram": hist_rows,
        "dimensions_and_mmr": dim_mmr_res,
    }
    comp.stamp_sections(payload, CORES, *[k for k in payload if k != "hardware"])
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
