#!/usr/bin/env python3
"""Stage 4.2: Head-to-head comparison against production Rust-backed vector databases.

Engines compared on the exact same real vectors (Apple M5, 10 cores, 16 GB RAM, k = 10):
  1. ultrafine_vec (INT8-block32-asym + L2-whole, mmap, 1T & 10T, set & ord)
  2. FAISS IndexFlatIP & HNSW-f32
  3. LanceDB 0.42.x (in-process Rust core via PyO3: Flat exact + IVF_PQ + IVF_HNSW_SQ)
  4. Chroma 1.5.x (Rust local HNSW persistent engine, space="ip")
  5. Qdrant 1.20.x (REAL native aarch64-apple-darwin Rust server over localhost gRPC:
     exact=True FP32, INT8 SQ rescore=False, INT8 SQ rescore=True oversampling=3.0,
     plus explicit gRPC round-trip overhead measurement)

Datasets (k = 10, 100 queries each):
  - Real BEIR scifact (5,183 x 384-dim)
  - Real arXiv InstructorXL (100,000 x 768-dim)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import chromadb
import faiss
import lancedb
import numpy as np
import pyarrow as pa
from qdrant_client import QdrantClient, models

from ultrafine_vec import VerifiedIndex


QDRANT_BIN = Path(__file__).resolve().parent / "cache" / "bin" / "qdrant"
QDRANT_HTTP_PORT = 16333
QDRANT_GRPC_PORT = 16334


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def eval_metrics(
    preds: list[list[int]],
    gt_fp32: list[set[int]],
    gt_ref: list[set[int]],
    k: int,
) -> tuple[float, float, float, float]:
    n = len(preds)
    rec_fp = 0.0
    ex_fp = 0
    rec_ref = 0.0
    ex_ref = 0
    for p, gfp, gref in zip(preds, gt_fp32, gt_ref):
        ps = set(p[:k])
        rec_fp += len(ps & gfp) / k
        if ps == gfp:
            ex_fp += 1
        rec_ref += len(ps & gref) / k
        if ps == gref:
            ex_ref += 1
    return rec_fp / n, ex_fp / n, rec_ref / n, ex_ref / n


def compute_gt(D: np.ndarray, Q: np.ndarray, uf: VerifiedIndex, k: int) -> tuple[list[set[int]], list[set[int]]]:
    gt_fp: list[set[int]] = []
    gt_ref: list[set[int]] = []
    for qi in range(Q.shape[0]):
        sc = D @ Q[qi]
        top = np.argpartition(sc, -k)[-k:]
        gt_fp.append(set(int(x) for x in top.tolist()))
        ref_i, _ = uf.exact_brute_force(Q[qi], k=k)
        gt_ref.append(set(int(x) for x in ref_i.tolist()))
    return gt_fp, gt_ref


def start_qdrant(storage_dir: Path) -> tuple[subprocess.Popen[bytes], QdrantClient, dict[str, float]]:
    if not QDRANT_BIN.exists():
        raise FileNotFoundError(f"Qdrant binary not found at {QDRANT_BIN}")
    env = os.environ.copy()
    env["QDRANT__STORAGE__STORAGE_PATH"] = str(storage_dir)
    env["QDRANT__SERVICE__HTTP_PORT"] = str(QDRANT_HTTP_PORT)
    env["QDRANT__SERVICE__GRPC_PORT"] = str(QDRANT_GRPC_PORT)
    env["QDRANT__TELEMETRY_DISABLED"] = "true"
    proc = subprocess.Popen(
        [str(QDRANT_BIN)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = QdrantClient(host="127.0.0.1", port=QDRANT_HTTP_PORT, grpc_port=QDRANT_GRPC_PORT, prefer_grpc=True, timeout=120)
    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        try:
            client.get_collections()
            break
        except Exception:
            time.sleep(0.1)
    else:
        proc.terminate()
        raise RuntimeError("Qdrant failed to start within 30s")

    # Measure empty gRPC RPC round-trip overhead
    for _ in range(5):
        client.get_collections()
    pings: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        client.get_collections()
        pings.append((time.perf_counter() - t0) * 1000.0)
    ping_stats = {
        "grpc_ping_mean_ms": float(np.mean(pings)),
        "grpc_ping_median_ms": float(np.median(pings)),
    }
    return proc, client, ping_stats


def wait_qdrant_green(client: QdrantClient, collection_name: str) -> None:
    while True:
        info = client.get_collection(collection_name)
        if info.status == models.CollectionStatus.GREEN:
            return
        time.sleep(0.05)


def run_suite(
    name: str,
    D: np.ndarray,
    Q: np.ndarray,
    k: int,
    tmp_dir: Path,
    qdrant_client: QdrantClient,
    qdrant_storage: Path,
) -> list[dict[str, Any]]:
    n_d, dim = D.shape
    n_q = Q.shape[0]
    rows: list[dict[str, Any]] = []
    print(f"\n==================== {name} (N={n_d:,} x {dim}-dim, {n_q} queries, k={k}) ====================")

    uf_mmap = tmp_dir / f"{name}_uf.bin"
    t0 = time.perf_counter()
    uf = VerifiedIndex.from_numpy(D, mmap_path=str(uf_mmap))
    uf_build = time.perf_counter() - t0
    uf_ram_mb = uf.quantized_ram_bytes / 1e6

    gt_fp, gt_ref = compute_gt(D, Q, uf, k)

    def record(
        engine: str,
        threads: str,
        footprint_mb: float,
        footprint_kind: str,
        build_s: float,
        ms_q: float,
        preds: list[list[int]],
        guarantee: str,
        verify_ref: bool = False,
    ) -> None:
        rec_fp, ex_fp, rec_ref, ex_ref = eval_metrics(preds, gt_fp, gt_ref, k)
        if verify_ref:
            assert rec_ref == 1.0 and ex_ref == 1.0, f"{engine} failed exactness: {rec_ref} / {ex_ref}"
        row = {
            "dataset": name,
            "n_docs": n_d,
            "dim": dim,
            "n_queries": n_q,
            "k": k,
            "engine": engine,
            "threads": threads,
            "footprint_mb": footprint_mb,
            "footprint_kind": footprint_kind,
            "build_s": build_s,
            "ms_per_q": ms_q,
            "qps": 1000.0 / ms_q if ms_q > 0 else 0.0,
            "recall_fp32": rec_fp,
            "exact_set_fp32": ex_fp,
            "recall_ref": rec_ref,
            "exact_set_ref": ex_ref,
            "guarantee": guarantee,
        }
        rows.append(row)
        print(
            f"  {engine:44s} | {threads:>4s} | {footprint_mb:6.1f} MB ({footprint_kind:4s}) | "
            f"build={build_s:5.2f}s | {ms_q:6.3f} ms/q ({row['qps']:6.0f} QPS) | "
            f"Rec@{k}={100*rec_fp:6.2f}% | ExSet={100*ex_fp:6.2f}% | {guarantee}"
        )

    # 1. ultrafine_vec
    for par, t_lbl in [(False, "1T"), (True, "10T")]:
        if n_d < 8192 and par:
            continue
        for ordered, tag in [(False, "set"), (True, "ord")]:
            _ = uf.search(Q[0], k=k, ordered=ordered, parallel=par)
            t0 = time.perf_counter()
            all_ids, _, _ = uf.search_batch(Q, k=k, ordered=ordered, parallel=par)
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record(
                f"ultrafine_vec INT8+L2 ({tag}, mmap)",
                t_lbl,
                uf_ram_mb,
                "RAM",
                uf_build,
                ms_q,
                [all_ids[i].tolist() for i in range(n_q)],
                "YES (Lean 0-ax)",
                verify_ref=True,
            )
    del uf
    uf_mmap.unlink(missing_ok=True)

    # 2. FAISS IndexFlatIP & HNSW-f32
    t0 = time.perf_counter()
    f_flat = faiss.IndexFlatIP(dim)
    f_flat.add(D)
    f_flat_build = time.perf_counter() - t0
    for n_t, t_lbl in [(1, "1T"), (10, "10T")]:
        if n_d < 8192 and n_t == 10:
            continue
        faiss.omp_set_num_threads(n_t)
        _ = f_flat.search(Q[0:1], k)
        t0 = time.perf_counter()
        preds = [f_flat.search(Q[qi : qi + 1], k)[1][0].astype(int).tolist() for qi in range(n_q)]
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record("FAISS IndexFlatIP (FP32 exact)", t_lbl, D.nbytes / 1e6, "RAM", f_flat_build, ms_q, preds, "Exact FP32")
    del f_flat

    faiss.omp_set_num_threads(10)
    t0 = time.perf_counter()
    f_hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    f_hnsw.hnsw.efConstruction = 128
    f_hnsw.add(D)
    f_hnsw_build = time.perf_counter() - t0
    faiss.omp_set_num_threads(1)
    f_hnsw.hnsw.efSearch = 128
    _ = f_hnsw.search(Q[0:1], k)
    t0 = time.perf_counter()
    preds_fh = [f_hnsw.search(Q[qi : qi + 1], k)[1][0].astype(int).tolist() for qi in range(n_q)]
    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
    record("FAISS HNSW-f32 (M=32, efS=128)", "1T", (D.nbytes + n_d * 256) / 1e6, "RAM", f_hnsw_build, ms_q, preds_fh, "No (ANN)")
    del f_hnsw

    # 3. LanceDB (in-process Rust core via PyO3)
    lance_dir = tmp_dir / f"{name}_lancedb"
    db = lancedb.connect(str(lance_dir))
    t0 = time.perf_counter()
    vec_arr = pa.FixedSizeListArray.from_arrays(pa.array(np.ascontiguousarray(D).ravel(), type=pa.float32()), dim)
    pa_tbl = pa.table({"id": pa.array(np.arange(n_d, dtype=np.int64)), "vector": vec_arr})
    tbl = db.create_table("docs", data=pa_tbl, mode="overwrite")
    lance_ingest_s = time.perf_counter() - t0
    lance_flat_mb = dir_size_mb(lance_dir)

    _ = tbl.search(Q[0]).metric("dot").select(["id"]).limit(k).to_arrow()
    t0 = time.perf_counter()
    preds_lf = [
        [int(x) for x in tbl.search(Q[qi]).metric("dot").select(["id"]).limit(k).to_arrow()["id"].to_pylist()]
        for qi in range(n_q)
    ]
    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
    record("LanceDB Flat (FP32 exact)", "auto", lance_flat_mb, "Disk", lance_ingest_s, ms_q, preds_lf, "Exact FP32")

    if n_d >= 50_000:
        # IVF_PQ
        t0 = time.perf_counter()
        tbl.create_index(metric="dot", index_type="IVF_PQ", num_partitions=256, num_sub_vectors=dim // 8, replace=True)
        ivfpq_build = lance_ingest_s + (time.perf_counter() - t0)
        ivfpq_mb = dir_size_mb(lance_dir)
        for np_val, rf_val in [(20, 1), (50, 5)]:
            _ = tbl.search(Q[0]).metric("dot").nprobes(np_val).refine_factor(rf_val).select(["id"]).limit(k).to_arrow()
            t0 = time.perf_counter()
            preds_lpq = [
                [
                    int(x)
                    for x in tbl.search(Q[qi])
                    .metric("dot")
                    .nprobes(np_val)
                    .refine_factor(rf_val)
                    .select(["id"])
                    .limit(k)
                    .to_arrow()["id"]
                    .to_pylist()
                ]
                for qi in range(n_q)
            ]
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record(
                f"LanceDB IVF_PQ (np={np_val}, ref={rf_val})",
                "auto",
                ivfpq_mb,
                "Disk",
                ivfpq_build,
                ms_q,
                preds_lpq,
                "No (ANN)",
            )

        # IVF_HNSW_SQ
        t0 = time.perf_counter()
        tbl.create_index(metric="dot", index_type="IVF_HNSW_SQ", num_partitions=32, m=32, ef_construction=128, replace=True)
        hnsw_sq_build = lance_ingest_s + (time.perf_counter() - t0)
        hnsw_sq_mb = dir_size_mb(lance_dir)
        for np_val, rf_val in [(8, 1), (16, 3)]:
            _ = tbl.search(Q[0]).metric("dot").nprobes(np_val).refine_factor(rf_val).select(["id"]).limit(k).to_arrow()
            t0 = time.perf_counter()
            preds_lhs = [
                [
                    int(x)
                    for x in tbl.search(Q[qi])
                    .metric("dot")
                    .nprobes(np_val)
                    .refine_factor(rf_val)
                    .select(["id"])
                    .limit(k)
                    .to_arrow()["id"]
                    .to_pylist()
                ]
                for qi in range(n_q)
            ]
            ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
            record(
                f"LanceDB IVF_HNSW_SQ (np={np_val}, ref={rf_val})",
                "auto",
                hnsw_sq_mb,
                "Disk",
                hnsw_sq_build,
                ms_q,
                preds_lhs,
                "No (ANN)",
            )
    shutil.rmtree(lance_dir, ignore_errors=True)

    # 4. Chroma 1.5.x (Rust local HNSW engine)
    chroma_dir = tmp_dir / f"{name}_chroma"
    c_client = chromadb.PersistentClient(path=str(chroma_dir))
    t0 = time.perf_counter()
    c_col = c_client.create_collection(
        name=f"col_{name}",
        embedding_function=None,
        configuration={"hnsw": {"space": "ip", "ef_construction": 128, "ef_search": 128, "max_neighbors": 32}},
    )
    batch = 5000
    for s in range(0, n_d, batch):
        e = min(s + batch, n_d)
        c_col.add(
            ids=[str(i) for i in range(s, e)],
            embeddings=D[s:e].tolist(),
        )
    chroma_build = time.perf_counter() - t0
    chroma_mb = dir_size_mb(chroma_dir)
    _ = c_col.query(query_embeddings=[Q[0].tolist()], n_results=k, include=[])
    t0 = time.perf_counter()
    preds_ch: list[list[int]] = []
    for qi in range(n_q):
        res = c_col.query(query_embeddings=[Q[qi].tolist()], n_results=k, include=[])
        preds_ch.append([int(x) for x in res["ids"][0]])
    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
    record("Chroma 1.5 HNSW (M=32, efS=128)", "auto", chroma_mb, "Disk", chroma_build, ms_q, preds_ch, "No (ANN)")
    del c_col, c_client
    shutil.rmtree(chroma_dir, ignore_errors=True)

    # 5. Qdrant 1.20.x (REAL native Rust server over localhost gRPC)
    # A) Exact FP32 collection
    q_col_fp32 = f"{name}_fp32"
    t0 = time.perf_counter()
    qdrant_client.create_collection(
        collection_name=q_col_fp32,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT, on_disk=False),
        hnsw_config=models.HnswConfigDiff(m=0),  # plain flat segment for exact FP32
    )
    q_batch = 2000
    for s in range(0, n_d, q_batch):
        e = min(s + q_batch, n_d)
        qdrant_client.upsert(
            collection_name=q_col_fp32,
            points=models.Batch(ids=list(range(s, e)), vectors=D[s:e].tolist()),
            wait=True,
        )
    wait_qdrant_green(qdrant_client, q_col_fp32)
    q_fp_build = time.perf_counter() - t0
    q_fp_mb = dir_size_mb(qdrant_storage)

    _ = qdrant_client.query_points(
        collection_name=q_col_fp32,
        query=Q[0].tolist(),
        limit=k,
        search_params=models.SearchParams(exact=True),
        with_payload=False,
        with_vectors=False,
    )
    t0 = time.perf_counter()
    preds_qfp: list[list[int]] = []
    for qi in range(n_q):
        res = qdrant_client.query_points(
            collection_name=q_col_fp32,
            query=Q[qi].tolist(),
            limit=k,
            search_params=models.SearchParams(exact=True),
            with_payload=False,
            with_vectors=False,
        )
        preds_qfp.append([int(p.id) for p in res.points])
    ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
    record("Qdrant 1.20 exact=True (FP32, gRPC)", "srv", q_fp_mb, "Disk", q_fp_build, ms_q, preds_qfp, "Exact FP32")
    qdrant_client.delete_collection(q_col_fp32)

    # B) HNSW + INT8 ScalarQuantization (always_ram=True): rescore=False & rescore=True oversampling=3.0
    q_col_sq8 = f"{name}_sq8"
    t0 = time.perf_counter()
    qdrant_client.create_collection(
        collection_name=q_col_sq8,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT, on_disk=False),
        hnsw_config=models.HnswConfigDiff(m=32, ef_construct=128),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                always_ram=True,
            )
        ),
    )
    for s in range(0, n_d, q_batch):
        e = min(s + q_batch, n_d)
        qdrant_client.upsert(
            collection_name=q_col_sq8,
            points=models.Batch(ids=list(range(s, e)), vectors=D[s:e].tolist()),
            wait=True,
        )
    wait_qdrant_green(qdrant_client, q_col_sq8)
    q_sq_build = time.perf_counter() - t0
    q_sq_mb = dir_size_mb(qdrant_storage)

    for rescore, oversamp, label in [
        (False, None, "Qdrant 1.20 HNSW+INT8 (rescore=False, gRPC)"),
        (True, 3.0, "Qdrant 1.20 HNSW+INT8 (rescore=3x, gRPC)"),
    ]:
        sp = models.SearchParams(
            hnsw_ef=128,
            quantization=models.QuantizationSearchParams(rescore=rescore, oversampling=oversamp),
        )
        _ = qdrant_client.query_points(
            collection_name=q_col_sq8,
            query=Q[0].tolist(),
            limit=k,
            search_params=sp,
            with_payload=False,
            with_vectors=False,
        )
        t0 = time.perf_counter()
        preds_qs: list[list[int]] = []
        for qi in range(n_q):
            res = qdrant_client.query_points(
                collection_name=q_col_sq8,
                query=Q[qi].tolist(),
                limit=k,
                search_params=sp,
                with_payload=False,
                with_vectors=False,
            )
            preds_qs.append([int(p.id) for p in res.points])
        ms_q = (time.perf_counter() - t0) * 1000.0 / n_q
        record(label, "srv", q_sq_mb, "Disk", q_sq_build, ms_q, preds_qs, "No (ANN)")
    qdrant_client.delete_collection(q_col_sq8)

    return rows


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    cache_dir = bench_dir / "cache"

    sf = np.load(cache_dir / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
    D_sf = np.ascontiguousarray(sf["D_fp32"], dtype=np.float32)
    Q_sf = np.ascontiguousarray(sf["Q_fp32"][:100], dtype=np.float32)

    ax = np.load(cache_dir / "arxiv768_100k.npz", allow_pickle=False)
    D_ax = np.ascontiguousarray(ax["D_fp32"], dtype=np.float32)
    Q_ax = np.ascontiguousarray(ax["Q_fp32"], dtype=np.float32)

    all_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ultrafine_dbs_") as tmp:
        tmp_dir = Path(tmp)
        qdrant_storage = tmp_dir / "qdrant_storage"
        qdrant_storage.mkdir(parents=True, exist_ok=True)
        q_proc, q_client, ping_stats = start_qdrant(qdrant_storage)
        print(
            f"[qdrant] started native binary {QDRANT_BIN} | "
            f"empty gRPC ping: mean={ping_stats['grpc_ping_mean_ms']:.3f} ms, "
            f"median={ping_stats['grpc_ping_median_ms']:.3f} ms"
        )
        try:
            all_rows.extend(run_suite("scifact_384d_5k", D_sf, Q_sf, k=10, tmp_dir=tmp_dir, qdrant_client=q_client, qdrant_storage=qdrant_storage))
            all_rows.extend(run_suite("arxiv_768d_100k", D_ax, Q_ax, k=10, tmp_dir=tmp_dir, qdrant_client=q_client, qdrant_storage=qdrant_storage))
        finally:
            q_client.close()
            q_proc.terminate()
            try:
                q_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                q_proc.kill()
                q_proc.wait()
            print("[qdrant] cleanly shut down")

    out_path = cache_dir / "rust_dbs_comparison.json"
    out_path.write_text(json.dumps({"ping": ping_stats, "rows": all_rows}, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
