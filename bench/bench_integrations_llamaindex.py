#!/usr/bin/env python3
"""Integration Benchmark: LlamaIndex (`UltrafineLlamaIndexVectorStore`)
vs `SimpleVectorStore`, `FaissVectorStore`, `ChromaVectorStore`, and `QdrantVectorStore`.

Covers:
  1. BEIR Evaluation (`scifact` & `nfcorpus`, NDCG@10 / Recall@10 / ExactSet@10)
  2. Zero-Docstore `stores_text=True` Fresh-Process Open (warm page cache) & Subprocess RSS (`10k` & `50k` real arXiv TextNodes)
  3. 14-Operator `MetadataFilters` Matrix + Compound AND/OR/NOT + ISO date range accuracy & latency
  4. 1:N `ref_doc_id` Cascade Delete Throughput (`2,000` docs x `5` chunks, delete `200` docs)
  5. `VectorStoreQueryMode.MMR` & `doc_ids` filtering latency
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

from harness.provenance import results_dir, stamp_sections  # noqa: E402

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import uuid

import chromadb
import faiss
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    SimpleVectorStore,
    VectorStoreQuery,
)
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.vector_stores.qdrant import QdrantVectorStore
import numpy as np
import psutil
from qdrant_client import QdrantClient, models

from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore


BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
PROC = psutil.Process(os.getpid())


def rss_mb() -> float:
    return PROC.memory_info().rss / 1e6


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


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


def load_beir_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(float(parts[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


def eval_beir_ir(ranked: list[list[str]], qids: list[str], qrels: dict[str, dict[str, int]], k: int = 10) -> tuple[float, float]:
    ndcgs, recs = [], []
    for qid, r in zip(qids, ranked):
        rel_map = qrels.get(qid)
        if not rel_map:
            continue
        gains = [rel_map.get(did, 0) for did in r[:k]]
        ideal = sorted(rel_map.values(), reverse=True)[:k]
        dcg = sum((2.0**g - 1.0) / np.log2(i + 2.0) for i, g in enumerate(gains) if g > 0)
        idcg = sum((2.0**g - 1.0) / np.log2(i + 2.0) for i, g in enumerate(ideal) if g > 0)
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        recs.append(sum(1 for g in gains if g > 0) / len(rel_map))
    return float(np.mean(ndcgs)), float(np.mean(recs))


def bench_beir(tmp_dir: Path) -> list[dict[str, Any]]:
    print("\n==================== LlamaIndex BEIR Evaluation (scifact & nfcorpus) ====================")
    rows: list[dict[str, Any]] = []
    for ds in ("scifact", "nfcorpus"):
        npz = np.load(CACHE_DIR / f"{ds}__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
        D = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
        Q = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)
        doc_ids = [str(x) for x in npz["doc_ids"]]
        query_ids = [str(x) for x in npz["query_ids"]]
        qrels = load_beir_qrels(CACHE_DIR / ds / "qrels" / "test.tsv")

        n_d, dim = D.shape
        n_q = Q.shape[0]
        k = 10

        nodes = [
            TextNode(id_=doc_ids[i], text=f"{ds} doc {doc_ids[i]}", embedding=D[i].tolist())
            for i in range(n_d)
        ]

        # Exact FP32 ground truth doc IDs
        sc_mat = Q @ D.T
        gt_sets: list[set[str]] = []
        for qi in range(n_q):
            top = np.argpartition(sc_mat[qi], -k)[-k:]
            gt_sets.append({doc_ids[int(j)] for j in top.tolist()})

        def eval_vs(eng: str, vs: Any) -> None:
            _ = vs.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=k))
            lats, preds = [], []
            for qi in range(n_q):
                q_obj = VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=k)
                t0 = time.perf_counter()
                res = vs.query(q_obj)
                lats.append((time.perf_counter() - t0) * 1000.0)
                if res.ids:
                    preds.append(list(res.ids))
                elif res.nodes:
                    preds.append([n.node_id for n in res.nodes])
                else:
                    preds.append([])
            st = latency_stats(lats)
            ex_set = sum(1 for p, g in zip(preds, gt_sets) if set(p[:k]) == g) / n_q
            ndcg10, rec10 = eval_beir_ir(preds, query_ids, qrels, k)
            row = {"dataset": ds, "engine": eng, **st, "exact_set_fp32": ex_set, "beir_ndcg10": ndcg10, "beir_recall10": rec10}
            rows.append(row)
            print(
                f"  {ds:8s} | {eng:30s} | p50={st['p50_ms']:6.3f}ms ({st['qps']:6.0f} QPS) | "
                f"ExSet={100*ex_set:5.1f}% | nDCG@10={ndcg10:.4f} Rec@10={rec10:.4f}"
            )

        uf = UltrafineLlamaIndexVectorStore(collection_name=ds, dim=dim, metric="cosine")
        uf.add(nodes)
        eval_vs("UltrafineLlamaIndexVectorStore", uf)
        del uf

        sv = SimpleVectorStore()
        sv.add(nodes)
        eval_vs("SimpleVectorStore", sv)
        del sv

        fa = FaissVectorStore(faiss_index=faiss.IndexFlatIP(dim))
        id_map = fa.add(nodes)
        # FaissVectorStore returns integer string IDs ("0", "1", ...), map back to doc_ids
        _ = fa.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=k))
        lats, preds = [], []
        for qi in range(n_q):
            q_obj = VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=k)
            t0 = time.perf_counter()
            res = fa.query(q_obj)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([doc_ids[int(x)] for x in (res.ids or [])])
        st = latency_stats(lats)
        ex_set = sum(1 for p, g in zip(preds, gt_sets) if set(p[:k]) == g) / n_q
        ndcg10, rec10 = eval_beir_ir(preds, query_ids, qrels, k)
        rows.append({"dataset": ds, "engine": "FaissVectorStore", **st, "exact_set_fp32": ex_set, "beir_ndcg10": ndcg10, "beir_recall10": rec10})
        print(
            f"  {ds:8s} | {'FaissVectorStore':30s} | p50={st['p50_ms']:6.3f}ms ({st['qps']:6.0f} QPS) | "
            f"ExSet={100*ex_set:5.1f}% | nDCG@10={ndcg10:.4f} Rec@10={rec10:.4f}"
        )
        del fa

        ch_dir = tmp_dir / f"li_beir_ch_{ds}"
        cc = chromadb.PersistentClient(path=str(ch_dir))
        col = cc.create_collection(ds, metadata={"hnsw:space": "ip", "hnsw:M": 32, "hnsw:construction_ef": 128, "hnsw:search_ef": 128})
        ch = ChromaVectorStore(chroma_collection=col)
        for s in range(0, n_d, 2000):
            ch.add(nodes[s : s + 2000])
        eval_vs("ChromaVectorStore", ch)
        del ch, col, cc
        shutil.rmtree(ch_dir, ignore_errors=True)

        qd_dir = tmp_dir / f"li_beir_qd_{ds}"
        qc = QdrantClient(path=str(qd_dir))
        qd = QdrantVectorStore(collection_name=ds, client=qc, dense_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        uuid_to_doc = {str(uuid.uuid5(uuid.NAMESPACE_OID, did)): did for did in doc_ids}
        qd_nodes = [
            TextNode(id_=str(uuid.uuid5(uuid.NAMESPACE_OID, doc_ids[i])), text=f"{ds} doc {doc_ids[i]}", embedding=D[i].tolist())
            for i in range(n_d)
        ]
        for s in range(0, n_d, 1000):
            qd.add(qd_nodes[s : s + 1000])
        _ = qd.query(VectorStoreQuery(query_embedding=Q[0].tolist(), similarity_top_k=k))
        lats, preds = [], []
        for qi in range(n_q):
            q_obj = VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=k)
            t0 = time.perf_counter()
            res = qd.query(q_obj)
            lats.append((time.perf_counter() - t0) * 1000.0)
            raw_ids = list(res.ids) if res.ids else [n.node_id for n in (res.nodes or [])]
            preds.append([uuid_to_doc.get(rid, rid) for rid in raw_ids])
        st = latency_stats(lats)
        ex_set = sum(1 for p, g in zip(preds, gt_sets) if set(p[:k]) == g) / n_q
        ndcg10, rec10 = eval_beir_ir(preds, query_ids, qrels, k)
        rows.append({"dataset": ds, "engine": "QdrantVectorStore: Qdrant local mode (Python simulator)", **st, "exact_set_fp32": ex_set, "beir_ndcg10": ndcg10, "beir_recall10": rec10})
        print(
            f"  {ds:8s} | {'QdrantVectorStore (local mode)':30s} | p50={st['p50_ms']:6.3f}ms ({st['qps']:6.0f} QPS) | "
            f"ExSet={100*ex_set:5.1f}% | nDCG@10={ndcg10:.4f} Rec@10={rec10:.4f}"
        )
        qc.close()
        del qd, qc, qd_nodes
        shutil.rmtree(qd_dir, ignore_errors=True)
        gc.collect()
    return rows


def _cold_worker(engine: str, persist_dir: str, query_vec_json: str) -> dict[str, Any]:
    q_vec = json.loads(query_vec_json)
    rss0 = rss_mb()
    t0 = time.perf_counter()
    if engine == "ultrafine_mmap":
        vs = UltrafineLlamaIndexVectorStore.from_persist_path(persist_dir, mmap=True)
        load_ms = (time.perf_counter() - t0) * 1000.0
        rss_load = rss_mb()
        t1 = time.perf_counter()
        _ = vs.query(VectorStoreQuery(query_embedding=q_vec, similarity_top_k=10))
        first_q_ms = (time.perf_counter() - t1) * 1000.0
        rss_after = rss_mb()
    elif engine == "simple":
        sc = StorageContext.from_defaults(persist_dir=persist_dir)
        load_ms = (time.perf_counter() - t0) * 1000.0
        rss_load = rss_mb()
        t1 = time.perf_counter()
        _ = sc.vector_store.query(VectorStoreQuery(query_embedding=q_vec, similarity_top_k=10))
        first_q_ms = (time.perf_counter() - t1) * 1000.0
        rss_after = rss_mb()
    elif engine == "faiss":
        vs = FaissVectorStore.from_persist_dir(persist_dir)
        sc = StorageContext.from_defaults(persist_dir=persist_dir, vector_store=vs)
        load_ms = (time.perf_counter() - t0) * 1000.0
        rss_load = rss_mb()
        t1 = time.perf_counter()
        res = sc.vector_store.query(VectorStoreQuery(query_embedding=q_vec, similarity_top_k=10))
        if hasattr(sc.docstore, "get_nodes") and hasattr(sc.docstore, "docs"):
            doc_keys = list(sc.docstore.docs.keys())
            mapped_ids = [doc_keys[int(i)] if i.isdigit() and int(i) < len(doc_keys) else i for i in (res.ids or [])]
            _ = sc.docstore.get_nodes(mapped_ids)
        first_q_ms = (time.perf_counter() - t1) * 1000.0
        rss_after = rss_mb()
    elif engine == "chroma":
        cc = chromadb.PersistentClient(path=persist_dir)
        col = cc.get_collection("li_bench")
        vs = ChromaVectorStore(chroma_collection=col)
        load_ms = (time.perf_counter() - t0) * 1000.0
        rss_load = rss_mb()
        t1 = time.perf_counter()
        _ = vs.query(VectorStoreQuery(query_embedding=q_vec, similarity_top_k=10))
        first_q_ms = (time.perf_counter() - t1) * 1000.0
        rss_after = rss_mb()
    else:
        raise ValueError(engine)

    return {
        "engine": engine,
        "load_ms": load_ms,
        "first_q_ms": first_q_ms,
        "rss_delta_load_mb": max(0.0, rss_load - rss0),
        "rss_delta_after_q_mb": max(0.0, rss_after - rss0),
    }


def bench_cold_start_scales(nodes_all: list[TextNode], Q: np.ndarray, tmp_dir: Path) -> list[dict[str, Any]]:
    print("\n==================== LlamaIndex Zero-Docstore Fresh-Process Open (warm page cache) & RSS (10k & 50k TextNodes) ====================")
    rows: list[dict[str, Any]] = []
    q_json = json.dumps(Q[0].tolist())

    for n_docs in (10_000, 50_000):
        nodes = nodes_all[:n_docs]
        work = tmp_dir / f"li_cold_{n_docs}"
        work.mkdir(parents=True, exist_ok=True)

        # 1. Ultrafine (stores_text=True, zero docstore)
        uf_dir = work / "uf"
        t0 = time.perf_counter()
        uf = UltrafineLlamaIndexVectorStore(collection_name="li_bench", dim=768, metric="cosine")
        uf.add(nodes)
        uf.persist(str(uf_dir))
        uf_persist_s = time.perf_counter() - t0
        uf_disk_mb = dir_size_mb(uf_dir)
        del uf

        # 2. SimpleVectorStore (via StorageContext)
        sv_dir = work / "simple"
        t0 = time.perf_counter()
        sv = SimpleVectorStore()
        sv.add(nodes)
        sc_sv = StorageContext.from_defaults(vector_store=sv)
        sc_sv.persist(persist_dir=str(sv_dir))
        sv_persist_s = time.perf_counter() - t0
        sv_disk_mb = dir_size_mb(sv_dir)
        del sv, sc_sv

        # 3. FaissVectorStore + separate docstore
        fa_dir = work / "faiss"
        t0 = time.perf_counter()
        fa = FaissVectorStore(faiss_index=faiss.IndexFlatIP(768))
        sc_fa = StorageContext.from_defaults(vector_store=fa)
        sc_fa.docstore.add_documents(nodes)
        fa.add(nodes)
        sc_fa.persist(persist_dir=str(fa_dir))
        fa_persist_s = time.perf_counter() - t0
        fa_disk_mb = dir_size_mb(fa_dir)
        del fa, sc_fa

        # 4. ChromaVectorStore (flatten list-valued metadata since Chroma rejects list values)
        ch_dir = work / "chroma"
        ch_nodes = [
            TextNode(
                id_=n.node_id,
                text=n.text,
                embedding=n.embedding,
                metadata={
                    k: (",".join(v) if isinstance(v, list) else v)
                    for k, v in n.metadata.items()
                },
            )
            for n in nodes
        ]
        t0 = time.perf_counter()
        cc = chromadb.PersistentClient(path=str(ch_dir))
        col = cc.create_collection("li_bench", metadata={"hnsw:space": "ip"})
        ch = ChromaVectorStore(chroma_collection=col)
        for s in range(0, n_docs, 5000):
            ch.add(ch_nodes[s : s + 5000])
        ch_persist_s = time.perf_counter() - t0
        ch_disk_mb = dir_size_mb(ch_dir)
        del ch, col, cc, ch_nodes
        gc.collect()

        for eng, p, disk_mb, p_s in [
            ("ultrafine_mmap", uf_dir, uf_disk_mb, uf_persist_s),
            ("simple", sv_dir, sv_disk_mb, sv_persist_s),
            ("faiss", fa_dir, fa_disk_mb, fa_persist_s),
            ("chroma", ch_dir, ch_disk_mb, ch_persist_s),
        ]:
            cmd = [sys.executable, __file__, "--cold-worker", eng, "--worker-path", str(p), "--worker-q-json", q_json, "--cores", str(CORES)]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            res = json.loads(out)
            res.update({"n_docs": n_docs, "disk_mb": disk_mb, "build_persist_s": p_s})
            rows.append(res)
            print(
                f"  N={n_docs:5,d} | {eng:15s} | disk={disk_mb:6.1f}MB | load={res['load_ms']:7.1f}ms | "
                f"1st_q={res['first_q_ms']:6.2f}ms | RSS+= {res['rss_delta_after_q_mb']:6.1f}MB"
            )
        shutil.rmtree(work, ignore_errors=True)
    return rows


def bench_14op_filter_matrix(nodes_10k: list[TextNode], Q: np.ndarray) -> list[dict[str, Any]]:
    print("\n==================== LlamaIndex 14-Operator MetadataFilters Matrix (10k nodes) ====================")
    uf = UltrafineLlamaIndexVectorStore(collection_name="li_filt", dim=768, metric="cosine")
    uf.add(nodes_10k)
    sv = SimpleVectorStore()
    sv.add(nodes_10k)

    specs: list[tuple[str, MetadataFilters]] = [
        ("EQ", MetadataFilters(filters=[MetadataFilter(key="tenant", value="acme", operator=FilterOperator.EQ)])),
        ("NE", MetadataFilters(filters=[MetadataFilter(key="tenant", value="acme", operator=FilterOperator.NE)])),
        ("GT", MetadataFilters(filters=[MetadataFilter(key="score_rank", value=90, operator=FilterOperator.GT)])),
        ("GTE", MetadataFilters(filters=[MetadataFilter(key="created_at", value="2024-09-01T00:00:00Z", operator=FilterOperator.GTE)])),
        ("LT", MetadataFilters(filters=[MetadataFilter(key="bucket", value=10, operator=FilterOperator.LT)])),
        ("LTE", MetadataFilters(filters=[MetadataFilter(key="bucket", value=9, operator=FilterOperator.LTE)])),
        ("IN", MetadataFilters(filters=[MetadataFilter(key="category", value=["cs.LG", "cs.CL"], operator=FilterOperator.IN)])),
        ("NIN", MetadataFilters(filters=[MetadataFilter(key="category", value=["cs.LG", "cs.CL"], operator=FilterOperator.NIN)])),
        ("ANY", MetadataFilters(filters=[MetadataFilter(key="tags", value=["cs.LG", "tier_0"], operator=FilterOperator.ANY)])),
        ("ALL", MetadataFilters(filters=[MetadataFilter(key="tags", value=["cs.LG", "tier_0"], operator=FilterOperator.ALL)])),
        ("CONTAINS", MetadataFilters(filters=[MetadataFilter(key="tags", value="tier_0", operator=FilterOperator.CONTAINS)])),
        ("TEXT_MATCH", MetadataFilters(filters=[MetadataFilter(key="category", value="cs.", operator=FilterOperator.TEXT_MATCH)])),
        ("TEXT_MATCH_INSENSITIVE", MetadataFilters(filters=[MetadataFilter(key="category", value="CS.LG", operator=FilterOperator.TEXT_MATCH_INSENSITIVE)])),
        ("IS_EMPTY", MetadataFilters(filters=[MetadataFilter(key="optional_note", value=None, operator=FilterOperator.IS_EMPTY)])),
        (
            "COMPOUND_AND_OR_NOT",
            MetadataFilters(
                condition=FilterCondition.AND,
                filters=[
                    MetadataFilter(key="tenant", value=["acme", "globex"], operator=FilterOperator.IN),
                    MetadataFilter(key="created_at", value="2024-06-01T00:00:00Z", operator=FilterOperator.GTE),
                    MetadataFilters(
                        condition=FilterCondition.NOT,
                        filters=[MetadataFilter(key="category", value="physics.comp-ph", operator=FilterOperator.EQ)],
                    ),
                ],
            ),
        ),
    ]

    D_10k_mat = np.asarray([n.embedding for n in nodes_10k], dtype=np.float32)
    compound_mask = np.asarray([
        (n.metadata.get("tenant") in ("acme", "globex"))
        and (n.metadata.get("created_at", "") >= "2024-06-01T00:00:00Z")
        and (n.metadata.get("category") != "physics.comp-ph")
        for n in nodes_10k
    ], dtype=bool)
    compound_idx = np.flatnonzero(compound_mask)

    rows: list[dict[str, Any]] = []
    n_q = 25
    for op_name, flt in specs:
        uf_lats, sv_lats = [], []
        exact_matches = 0
        sv_unsupported = False
        for qi in range(n_q):
            q_obj = VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=10, filters=flt)
            t0 = time.perf_counter()
            uf_res = uf.query(q_obj)
            uf_lats.append((time.perf_counter() - t0) * 1000.0)

            try:
                t1 = time.perf_counter()
                sv_res = sv.query(q_obj)
                sv_lats.append((time.perf_counter() - t1) * 1000.0)
                if set(uf_res.ids or []) == set(sv_res.ids or []):
                    exact_matches += 1
            except ValueError:
                sv_unsupported = True
                sc = D_10k_mat[compound_idx] @ Q[qi]
                top = np.argpartition(sc, -10)[-10:]
                gt_ids = {nodes_10k[int(compound_idx[j])].node_id for j in top.tolist()}
                if set(uf_res.ids or []) == gt_ids:
                    exact_matches += 1
        st_uf = latency_stats(uf_lats)
        if sv_unsupported:
            row = {
                "operator": op_name,
                "ultrafine_p50_ms": st_uf["p50_ms"],
                "simple_p50_ms": None,
                "speedup": None,
                "exact_agree_vs_simple": exact_matches / n_q,
            }
            print(
                f"  {op_name:22s} | UF={st_uf['p50_ms']:6.3f}ms | Simple=UNSUPPORTED | "
                f"Agree={100*row['exact_agree_vs_simple']:5.1f}%"
            )
        else:
            st_sv = latency_stats(sv_lats)
            row = {
                "operator": op_name,
                "ultrafine_p50_ms": st_uf["p50_ms"],
                "simple_p50_ms": st_sv["p50_ms"],
                "speedup": st_sv["p50_ms"] / st_uf["p50_ms"] if st_uf["p50_ms"] > 0 else 0.0,
                "exact_agree_vs_simple": exact_matches / n_q,
            }
            print(
                f"  {op_name:22s} | UF={st_uf['p50_ms']:6.3f}ms | Simple={st_sv['p50_ms']:6.3f}ms "
                f"({row['speedup']:5.1f}x) | Agree={100*row['exact_agree_vs_simple']:5.1f}%"
            )
        rows.append(row)
    del uf, sv
    return rows


def bench_ref_doc_cascade_and_mmr(D_10k: np.ndarray, Q: np.ndarray, tmp_dir: Path) -> dict[str, Any]:
    print("\n==================== LlamaIndex 1:N ref_doc_id Cascade Delete & MMR (10k nodes) ====================")
    # 2,000 parent docs x 5 chunks = 10,000 nodes
    nodes: list[TextNode] = []
    for doc_i in range(2_000):
        ref_id = f"parent_{doc_i:04d}"
        for chunk_j in range(5):
            idx = doc_i * 5 + chunk_j
            nodes.append(
                TextNode(
                    id_=f"chunk_{idx:05d}",
                    text=f"Doc {doc_i} chunk {chunk_j}",
                    embedding=D_10k[idx].tolist(),
                    relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=ref_id)},
                )
            )
    delete_refs = [f"parent_{i:04d}" for i in range(200)]

    # Ultrafine cascade delete
    uf = UltrafineLlamaIndexVectorStore(collection_name="cascade", dim=768, metric="cosine")
    uf.add(nodes)
    t0 = time.perf_counter()
    for ref in delete_refs:
        uf.delete(ref)
    uf_del_ms = (time.perf_counter() - t0) * 1000.0

    # SimpleVectorStore cascade delete
    sv = SimpleVectorStore()
    sv.add(nodes)
    t0 = time.perf_counter()
    for ref in delete_refs:
        sv.delete(ref)
    sv_del_ms = (time.perf_counter() - t0) * 1000.0

    # Post-delete ExactSet@10 + doc_ids filter + MMR
    exact_ok = 0
    for qi in range(25):
        q_obj = VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=10)
        if set(uf.query(q_obj).ids or []) == set(sv.query(q_obj).ids or []):
            exact_ok += 1

    # doc_ids filter & MMR latency
    subset_doc_ids = [f"parent_{i:04d}" for i in range(200, 300)]
    docid_lats, mmr_lats = [], []
    for qi in range(25):
        t0 = time.perf_counter()
        _ = uf.query(VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=10, doc_ids=subset_doc_ids))
        docid_lats.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = uf.query(VectorStoreQuery(query_embedding=Q[qi].tolist(), similarity_top_k=10, mode=VectorStoreQueryMode.MMR, mmr_threshold=0.5))
        mmr_lats.append((time.perf_counter() - t0) * 1000.0)

    # Chroma delete comparison (by where={'ref_doc_id': ...} or delete_ref_doc)
    ch_dir = tmp_dir / "li_cascade_ch"
    cc = chromadb.PersistentClient(path=str(ch_dir))
    col = cc.create_collection("cascade", metadata={"hnsw:space": "ip"})
    ch = ChromaVectorStore(chroma_collection=col)
    for s in range(0, len(nodes), 5000):
        ch.add(nodes[s : s + 5000])
    t0 = time.perf_counter()
    for ref in delete_refs:
        ch.delete(ref)
    ch_del_ms = (time.perf_counter() - t0) * 1000.0
    del ch, col, cc, uf, sv
    shutil.rmtree(ch_dir, ignore_errors=True)

    res = {
        "cascade_delete_200_docs_ms": {
            "Ultrafine": uf_del_ms,
            "SimpleVectorStore": sv_del_ms,
            "ChromaVectorStore": ch_del_ms,
        },
        "post_delete_exact_agree": exact_ok / 25.0,
        "doc_ids_filter": latency_stats(docid_lats),
        "mmr_mode": latency_stats(mmr_lats),
    }
    print(
        f"  Cascade delete 200 ref_doc_ids (1,000 nodes): UF={uf_del_ms:.1f}ms | Simple={sv_del_ms:.1f}ms | "
        f"Chroma={ch_del_ms:.1f}ms | Post-delete Agree={100*res['post_delete_exact_agree']:.1f}% | "
        f"MMR p50={res['mmr_mode']['p50_ms']:.3f}ms | doc_ids p50={res['doc_ids_filter']['p50_ms']:.3f}ms"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-worker", type=str, default=None)
    parser.add_argument("--worker-path", type=str, default=None)
    parser.add_argument("--worker-q-json", type=str, default=None)
    parser.add_argument(
        "--only-cold-start",
        action="store_true",
        help="Run only the cold-start scales and update cold_start in the JSON cache.",
    )
    args = parser.parse_args()

    if args.cold_worker is not None:
        print(json.dumps(_cold_worker(args.cold_worker, args.worker_path, args.worker_q_json)))
        return

    meta = json.loads((CACHE_DIR / "arxiv_50k_meta.json").read_text())
    npz = np.load(CACHE_DIR / "arxiv_50k_docs.npz", allow_pickle=False)
    D_all = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)

    nodes_all = [
        TextNode(
            id_=m["id"],
            text=m["text"],
            embedding=D_all[i].tolist(),
            metadata={
                "tenant": m["tenant"],
                "bucket": m["bucket"],
                "score_rank": m["score_rank"],
                "category": m["category"],
                "created_at": m["created_at"],
                "tags": m["tags"],
                **({"optional_note": "present"} if i % 10 != 0 else {}),
            },
        )
        for i, m in enumerate(meta["docs"])
    ]

    out_path = results_dir() / "v2_integration_llamaindex.json"
    if args.only_cold_start:
        existing = json.loads(out_path.read_text())
        with tempfile.TemporaryDirectory(prefix="uf_li_") as td:
            existing["cold_start"] = bench_cold_start_scales(nodes_all, Q_all, Path(td))
        stamp_sections(existing, CORES, "cold_start")
        out_path.write_text(json.dumps(existing, indent=2))
        print(f"[updated] {out_path}")
        return

    with tempfile.TemporaryDirectory(prefix="uf_li_") as td:
        tmp_dir = Path(td)
        beir_rows = bench_beir(tmp_dir)
        cold_rows = bench_cold_start_scales(nodes_all, Q_all, tmp_dir)
        filter_rows = bench_14op_filter_matrix(nodes_all[:10_000], Q_all)
        cascade_res = bench_ref_doc_cascade_and_mmr(D_all[:10_000], Q_all, tmp_dir)

    with out_path.open("w") as f:
        json.dump(
            stamp_sections({
                "beir": beir_rows,
                "cold_start": cold_rows,
                "filter_14op_matrix": filter_rows,
                "cascade_and_mmr": cascade_res,
            }, CORES, "beir", "cold_start", "filter_14op_matrix", "cascade_and_mmr"),
            f,
            indent=2,
        )
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
