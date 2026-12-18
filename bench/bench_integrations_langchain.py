#!/usr/bin/env python3
"""Integration Benchmark: LangChain `UltrafineVectorStore`
vs `FAISS`, `Chroma`, `QdrantVectorStore`, and `InMemoryVectorStore`.

Uses real cached `arxiv_50k_docs` (768d InstructorXL embeddings + real abstracts) and
runs `python/tests/test_langchain_contract.py` for live contract conformance metrics.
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

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_qdrant import QdrantVectorStore
import numpy as np
import psutil
from qdrant_client import QdrantClient, models

from ultrafine_vec.integrations.langchain import UltrafineVectorStore


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
CACHE_DIR = BENCH_DIR / "cache"
PROC = psutil.Process(os.getpid())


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


class PrecomputedEmbeddings(Embeddings):
    """Exact zero-mock lookup embedding adapter over cached real embeddings."""

    def __init__(self, doc_map: dict[str, list[float]], query_map: dict[str, list[float]]) -> None:
        self._doc_map = doc_map
        self._query_map = query_map
        self._dim = len(next(iter(doc_map.values())))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._doc_map[t] if t in self._doc_map else [0.0] * self._dim for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if text in self._query_map:
            return self._query_map[text]
        if text in self._doc_map:
            return self._doc_map[text]
        return [0.0] * self._dim


def run_contract_scorecard() -> dict[str, Any]:
    cmd = [
        sys.executable, "-m", "pytest",
        str(REPO_ROOT / "python" / "tests" / "test_langchain_contract.py"),
        "-m", "not real_embed",
        "-q", "--tb=short",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    dur_s = time.perf_counter() - t0
    return {
        "returncode": proc.returncode,
        "duration_s": dur_s,
        "summary_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
    }


def _cold_worker(engine: str, path: str, query_text: str, meta_path: str, npz_path: str) -> dict[str, Any]:
    meta = json.loads(Path(meta_path).read_text())
    npz = np.load(npz_path, allow_pickle=False)
    D = npz["D_fp32"]
    Q = npz["Q_fp32"]
    doc_map = {m["text"]: D[i].tolist() for i, m in enumerate(meta["docs"])}
    q_map = {query_text: Q[0].tolist()}
    emb = PrecomputedEmbeddings(doc_map, q_map)

    rss0 = rss_mb()
    t0 = time.perf_counter()
    if engine == "ultrafine_mmap":
        vs = UltrafineVectorStore.load(path, embedding=emb, mmap=True)
    elif engine == "faiss_local":
        vs = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
    elif engine == "chroma_persist":
        vs = Chroma(collection_name="lc_bench", embedding_function=emb, persist_directory=path)
    elif engine == "qdrant_local":
        qc = QdrantClient(path=path)
        vs = QdrantVectorStore(client=qc, collection_name="lc_bench", embedding=emb)
    else:
        raise ValueError(engine)
    load_ms = (time.perf_counter() - t0) * 1000.0
    rss_load = rss_mb()

    t1 = time.perf_counter()
    _ = vs.similarity_search(query_text, k=10)
    first_q_ms = (time.perf_counter() - t1) * 1000.0
    rss_after = rss_mb()

    if engine == "qdrant_local":
        vs.client.close()

    return {
        "engine": engine,
        "load_ms": load_ms,
        "first_q_ms": first_q_ms,
        "rss_delta_load_mb": max(0.0, rss_load - rss0),
        "rss_delta_after_q_mb": max(0.0, rss_after - rss0),
    }


def bench_scale(
    n_docs: int,
    docs_all: list[Document],
    D_all: np.ndarray,
    Q: np.ndarray,
    query_texts: list[str],
    emb: PrecomputedEmbeddings,
    tmp_dir: Path,
    meta_path: Path,
    npz_path: Path,
    cold_only: bool = False,
) -> dict[str, Any]:
    print(f"\n==================== LangChain Scale N={n_docs:,} x 768d ====================")
    docs = docs_all[:n_docs]
    D = D_all[:n_docs]
    n_q = min(50, len(query_texts))
    q_slice = query_texts[:n_q]
    Q_sub = Q[:n_q]
    k = 10

    # Exact FP32 ground truth for 1% (bucket == 0) & 20% (tenant == "acme")
    mask_1pct = np.array([d.metadata["bucket"] == 0 for d in docs], dtype=bool)
    mask_20pct = np.array([d.metadata["tenant"] == "acme" for d in docs], dtype=bool)
    gt_1pct: list[set[str]] = []
    gt_20pct: list[set[str]] = []
    for qi in range(n_q):
        sc = D @ Q_sub[qi]
        for mask, bucket in [(mask_1pct, gt_1pct), (mask_20pct, gt_20pct)]:
            idx = np.flatnonzero(mask)
            sub_sc = sc[idx]
            top = np.argpartition(sub_sc, -k)[-k:]
            bucket.append({docs[int(idx[j])].id for j in top.tolist()})

    results: list[dict[str, Any]] = []
    cold_results: list[dict[str, Any]] = []

    def eval_and_record(
        engine: str,
        scenario: str,
        lats: list[float],
        preds: list[list[str]],
        gt: list[set[str]] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        st = latency_stats(lats)
        row: dict[str, Any] = {"n_docs": n_docs, "engine": engine, "scenario": scenario, **st}
        if gt is not None:
            rec = sum(len(set(p[:k]) & g) / k for p, g in zip(preds, gt)) / n_q
            ex = sum(1 for p, g in zip(preds, gt) if set(p[:k]) == g) / n_q
            mean_len = float(np.mean([len(p) for p in preds]))
            row.update({"recall_fp32": rec, "exact_set_fp32": ex, "mean_returned": mean_len})
        if extra:
            row.update(extra)
        results.append(row)
        acc_str = (
            f" | Rec={100*row['recall_fp32']:5.1f}% ExSet={100*row['exact_set_fp32']:5.1f}% len={row['mean_returned']:4.1f}"
            if gt is not None else ""
        )
        print(f"  {engine:24s} | {scenario:18s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms{acc_str}")

    def run_store(name: str, vs: Any, filt_1: Any, filt_20: Any, persist_dir: Path | None = None) -> None:
        if cold_only:
            return
        # 1% & 20% filtered retriever. The first query of each filter, in the build process, is
        # timed apart (with the RSS it adds): it pays any lazily built payload index. The timed
        # pass follows that same untimed query for every store.
        for sc_lbl, flt, gt in [("filter_1pct", filt_1, gt_1pct), ("filter_20pct", filt_20, gt_20pct)]:
            ret = vs.as_retriever(search_kwargs={"k": k, "filter": flt})
            gc.collect()
            rss0 = rss_mb()
            t0 = time.perf_counter()
            _ = ret.invoke(q_slice[0])
            first_ms = (time.perf_counter() - t0) * 1000.0
            first = {"first_query_ms": first_ms, "first_query_rss_delta_mb": max(0.0, rss_mb() - rss0)}
            print(f"  {name:24s} | {sc_lbl:18s} | first query after build {first_ms:8.2f} ms, "
                  f"RSS +{first['first_query_rss_delta_mb']:.1f} MB")
            lats, preds = [], []
            for qt in q_slice:
                t0 = time.perf_counter()
                out = ret.invoke(qt)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([d.metadata.get("id") or d.id or "" for d in out])
            eval_and_record(name, sc_lbl, lats, preds, gt, extra=first)

        # MMR (k=10, fetch_k=50)
        _ = vs.max_marginal_relevance_search(q_slice[0], k=k, fetch_k=50)
        lats = []
        for qt in q_slice:
            t0 = time.perf_counter()
            _ = vs.max_marginal_relevance_search(qt, k=k, fetch_k=50)
            lats.append((time.perf_counter() - t0) * 1000.0)
        eval_and_record(name, "mmr_k10_fetch50", lats, [], None)

    # 1. UltrafineVectorStore
    t0 = time.perf_counter()
    uf_vs = UltrafineVectorStore.from_documents(docs, emb, metric="cosine")
    uf_build = time.perf_counter() - t0
    uf_dir = tmp_dir / f"lc_uf_{n_docs}"
    uf_vs.save(str(uf_dir))
    run_store("UltrafineVectorStore", uf_vs, {"bucket": 0}, {"tenant": "acme"})
    del uf_vs
    gc.collect()

    # 2. langchain_community.FAISS
    t0 = time.perf_counter()
    fa_vs = FAISS.from_documents(docs, emb)
    fa_build = time.perf_counter() - t0
    fa_dir = tmp_dir / f"lc_faiss_{n_docs}"
    fa_vs.save_local(str(fa_dir))
    # LangChain FAISS filters after fetching fetch_k=20 (its default) candidates.
    run_store("FAISS (LangChain default fetch_k=20)", fa_vs, {"bucket": 0}, {"tenant": "acme"})
    del fa_vs
    gc.collect()

    # 3. langchain_chroma.Chroma
    ch_dir = tmp_dir / f"lc_chroma_{n_docs}"
    t0 = time.perf_counter()
    ch_vs = Chroma(collection_name="lc_bench", embedding_function=emb, persist_directory=str(ch_dir))
    for s in range(0, n_docs, 5000):
        e = min(n_docs, s + 5000)
        ch_vs.add_documents(docs[s:e])
    ch_build = time.perf_counter() - t0
    run_store("Chroma (LangChain)", ch_vs, {"bucket": 0}, {"tenant": "acme"})
    del ch_vs
    gc.collect()

    # 4. langchain_qdrant.QdrantVectorStore (local path)
    qd_dir = tmp_dir / f"lc_qdrant_{n_docs}"
    t0 = time.perf_counter()
    qc = QdrantClient(path=str(qd_dir))
    qc.create_collection("lc_bench", vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE))
    qd_vs = QdrantVectorStore(client=qc, collection_name="lc_bench", embedding=emb)
    for s in range(0, n_docs, 2000):
        e = min(n_docs, s + 2000)
        qd_ids = [str(uuid.uuid5(uuid.NAMESPACE_OID, d.id or str(idx))) for idx, d in enumerate(docs[s:e], start=s)]
        qd_vs.add_documents(docs[s:e], ids=qd_ids)
    qd_build = time.perf_counter() - t0
    run_store(
        "Qdrant local mode (Python simulator, LangChain)",
        qd_vs,
        models.Filter(must=[models.FieldCondition(key="metadata.bucket", match=models.MatchValue(value=0))]),
        models.Filter(must=[models.FieldCondition(key="metadata.tenant", match=models.MatchValue(value="acme"))]),
    )
    qc.close()
    del qd_vs, qc
    gc.collect()

    # 5. InMemoryVectorStore
    t0 = time.perf_counter()
    im_vs = InMemoryVectorStore.from_documents(docs, emb)
    im_build = time.perf_counter() - t0
    run_store(
        "InMemoryVectorStore",
        im_vs,
        lambda d: d.metadata.get("bucket") == 0,
        lambda d: d.metadata.get("tenant") == "acme",
    )
    del im_vs
    gc.collect()

    # Fresh-process open + first query (warm page cache: the files were just written)
    for eng, p in [
        ("ultrafine_mmap", uf_dir),
        ("faiss_local", fa_dir),
        ("chroma_persist", ch_dir),
        ("qdrant_local", qd_dir),
    ]:
        cmd = [
            sys.executable, __file__,
            "--cold-worker", eng,
            "--worker-path", str(p),
            "--worker-query", q_slice[0],
            "--meta-path", str(meta_path),
            "--npz-path", str(npz_path),
            "--cores", str(CORES),
        ]
        out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
        cres = json.loads(out)
        cres["n_docs"] = n_docs
        cold_results.append(cres)
        print(
            f"  [fresh-process open, warm cache {n_docs:,}] {eng:16s} | load={cres['load_ms']:7.1f}ms | "
            f"1st_q={cres['first_q_ms']:6.2f}ms | RSS+= {cres['rss_delta_after_q_mb']:6.1f}MB"
        )

    for d in (uf_dir, fa_dir, ch_dir, qd_dir):
        shutil.rmtree(d, ignore_errors=True)

    return {
        "n_docs": n_docs,
        "build_s": {
            "UltrafineVectorStore": uf_build,
            "FAISS": fa_build,
            "Chroma": ch_build,
            "Qdrant": qd_build,
            "InMemory": im_build,
        },
        "rows": results,
        "cold_start": cold_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-worker", type=str, default=None)
    parser.add_argument("--worker-path", type=str, default=None)
    parser.add_argument("--worker-query", type=str, default=None)
    parser.add_argument("--meta-path", type=str, default=None)
    parser.add_argument("--npz-path", type=str, default=None)
    parser.add_argument(
        "--only-cold-start",
        action="store_true",
        help="Build the stores, run only the cold-start workers and update cold_start in the JSON cache.",
    )
    args = parser.parse_args()

    if args.cold_worker is not None:
        print(json.dumps(_cold_worker(args.cold_worker, args.worker_path, args.worker_query, args.meta_path, args.npz_path)))
        return

    meta_path = CACHE_DIR / "arxiv_50k_meta.json"
    npz_path = CACHE_DIR / "arxiv_50k_docs.npz"
    meta = json.loads(meta_path.read_text())
    npz = np.load(npz_path, allow_pickle=False)
    D_all = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)

    docs_all = [
        Document(
            id=m["id"],
            page_content=m["text"],
            metadata={
                "id": m["id"],
                "tenant": m["tenant"],
                "bucket": m["bucket"],
                "score_rank": m["score_rank"],
                "category": m["category"],
                "created_at": m["created_at"],
            },
        )
        for m in meta["docs"]
    ]
    # Handle any duplicate abstract texts cleanly by appending index suffix if needed
    seen_texts: set[str] = set()
    for i, d in enumerate(docs_all):
        if d.page_content in seen_texts:
            d.page_content = f"{d.page_content} [{i}]"
        seen_texts.add(d.page_content)

    query_texts = []
    seen_q: set[str] = set()
    for i, qt in enumerate(meta["query_texts"]):
        if qt in seen_texts or qt in seen_q:
            qt = f"{qt} [q{i}]"
        seen_q.add(qt)
        query_texts.append(qt)

    doc_map = {d.page_content: D_all[i].tolist() for i, d in enumerate(docs_all)}
    q_map = {qt: Q_all[i].tolist() for i, qt in enumerate(query_texts)}
    emb = PrecomputedEmbeddings(doc_map, q_map)

    out_path = results_dir() / "v2_integration_langchain.json"
    if args.only_cold_start:
        existing = json.loads(out_path.read_text())
        with tempfile.TemporaryDirectory(prefix="uf_lc_") as td:
            for scale in existing["scales"]:
                fresh = bench_scale(
                    scale["n_docs"], docs_all, D_all, Q_all, query_texts, emb, Path(td), meta_path, npz_path,
                    cold_only=True,
                )
                scale["cold_start"] = fresh["cold_start"]
        stamp_sections(existing, CORES, "cold_start")
        out_path.write_text(json.dumps(existing, indent=2))
        print(f"[updated] {out_path}")
        return

    print("=== LangChain Contract Scorecard ===")
    scorecard = run_contract_scorecard()
    print(f"  {scorecard['summary_line']} ({scorecard['duration_s']:.2f}s)")

    scales: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="uf_lc_") as td:
        tmp_dir = Path(td)
        for n_docs in (10_000, 50_000):
            scales.append(bench_scale(n_docs, docs_all, D_all, Q_all, query_texts, emb, tmp_dir, meta_path, npz_path))

    with out_path.open("w") as f:
        json.dump(stamp_sections({"contract_scorecard": scorecard, "scales": scales}, CORES, "contract_scorecard", "scales", "cold_start"), f, indent=2)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
