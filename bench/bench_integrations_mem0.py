#!/usr/bin/env python3
"""Integration Benchmark: Mem0 (`UltrafineMem0VectorStore`)
vs `mem0.vector_stores.{faiss.FAISS, chroma.ChromaDB, qdrant.Qdrant}`.

Covers:
  1. Concurrent Agent Memory Churn (`ThreadPoolExecutor`, one agent thread per core over 10k memories)
  2. Score Normalization & Threshold Accuracy (Mem0 Issue #4453 across cosine/euclidean/inner_product)
  3. Temporal + Multi-Tenant Memory Filtering (`10k` & `50k` memories, ISO-8601 + `$or`)
  4. `search_batch` Throughput (100 user memory lookups)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
from functools import partial
import gc
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any
import uuid

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

from mem0.vector_stores.chroma import ChromaDB as Mem0Chroma
from mem0.vector_stores.faiss import FAISS as Mem0FAISS
from mem0.vector_stores.qdrant import Qdrant as Mem0Qdrant
import numpy as np
from qdrant_client import QdrantClient, models

from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore

from harness import metrics
from harness.adapters.qdrant_ import Server
from harness.provenance import DURABILITY, hardware, provenance, results_dir


BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / "cache"
QDRANT_HTTP_PORT = 16337
QDRANT_GRPC_PORT = 16338
# Each churn run lasts CHURN_WINDOW_S of wall time or MAX_CHURN_OPS operations, whichever ends first
# (a sub-second burst is not a throughput number). MAX_CHURN_OPS bounds the id ranges: insert ids
# are distinct and delete slots stay inside the base set's second half.
CHURN_WINDOW_S = 3.0
MAX_CHURN_OPS = 40_000
# Every engine runs this often, in a new shuffled order per repeat: single runs of
# one engine on one VM differ by 20% and more.
CHURN_REPS = 5
# Operations slower than this are listed one by one (`slow_ops`), so a stall shows next to the p50s.
SLOW_OP_MS = 50.0
MAX_SLOW_OPS = 100
OP_MIX = {"search (filtered, top_k=5)": 0.5, "insert": 0.2, "update (vector + payload)": 0.2, "delete": 0.1}


def latency_stats(lats_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(lats_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
        "qps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }


def generation(store: Any) -> int | None:
    """Generation id of an ultrafine store (one step per checkpoint or compaction), else None."""
    if not isinstance(store, UltrafineMem0VectorStore) or store._store is None:
        return None
    return int(store._store.gen_id)


def start_qdrant(storage_dir: Path) -> Server:
    return Server(CORES, QDRANT_HTTP_PORT, QDRANT_GRPC_PORT, storage=storage_dir)


def make_payloads(meta_docs: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    users = ["alice", "bob", "charlie", "dana", "eve"]
    agents = ["planner", "researcher", "coder"]
    out = []
    for i in range(n):
        m = meta_docs[i]
        out.append(
            {
                "data": m["text"][:200],
                "user_id": users[i % len(users)],
                "agent_id": agents[i % len(agents)],
                "category": m["category"],
                "created_at": m["created_at"],
            }
        )
    return out


def bench_concurrent_churn(
    D_10k: np.ndarray,
    Q: np.ndarray,
    payloads_10k: list[dict[str, Any]],
    tmp_dir: Path,
    q_client: QdrantClient | None,
    only_ultrafine: bool = False,
) -> list[dict[str, Any]]:
    print(f"\n==================== Mem0 Concurrent Agent Churn ({CORES} threads, 10k base memories) ====================")
    n_base = len(D_10k)
    dim = D_10k.shape[1]
    base_ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mem_base_{i}")) for i in range(n_base)]
    extra_ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, f"mem_extra_{i}")) for i in range(MAX_CHURN_OPS)]

    def run_churn_for(
        name: str,
        store: Any,
        n_threads: int = CORES,
        op_lock: threading.Lock | None = None,
        window_s: float = CHURN_WINDOW_S,
    ) -> dict[str, Any]:
        # Pre-populate 10k
        for s in range(0, n_base, 2000):
            e = min(n_base, s + 2000)
            store.insert(D_10k[s:e].tolist(), payloads=payloads_10k[s:e], ids=base_ids[s:e])

        # Partition op indices deterministically across threads (no duplicate delete/update IDs)
        deleted_ids: list[str] = []
        del_lock = threading.Lock()
        op_lats: dict[str, list[float]] = {"search": [], "insert": [], "update": [], "delete": []}
        lat_lock = threading.Lock()
        errors: list[str] = []
        # (operation, op index, start, end), `perf_counter` seconds.
        spans: list[tuple[str, int, float, float]] = []

        def _exec_op(fn: Any) -> Any:
            if op_lock is None:
                return fn()
            with op_lock:
                return fn()

        # Global op index: `next()` on an itertools.count is atomic under the GIL, so indices are
        # distinct across threads and every block of 10 consecutive indices has the OP_MIX shape.
        op_counter = itertools.count()
        deadline = [0.0]

        def worker(tid: int) -> None:
            local_lats: dict[str, list[float]] = {"search": [], "insert": [], "update": [], "delete": []}
            local_del: list[str] = []
            local_spans: list[tuple[str, int, float, float]] = []

            def done(op: str, g_idx: int, t0: float) -> None:
                t1 = time.perf_counter()
                local_lats[op].append((t1 - t0) * 1000.0)
                local_spans.append((op, g_idx, t0, t1))

            while time.perf_counter() < deadline[0]:
                g_idx = next(op_counter)
                if g_idx >= MAX_CHURN_OPS:
                    break
                kind = g_idx % 10
                try:
                    if kind < 5:  # 50% filtered search
                        qv = Q[g_idx % len(Q)].tolist()
                        t0 = time.perf_counter()
                        _ = _exec_op(lambda: store.search("agent memory", qv, top_k=5, filters={"user_id": "alice", "agent_id": "planner"}))
                        done("search", g_idx, t0)
                    elif kind < 7:  # 20% insert
                        idx_e = g_idx
                        uid = extra_ids[idx_e]
                        vec = D_10k[idx_e % n_base].tolist()
                        pl = {"data": f"extra {g_idx}", "user_id": "alice", "agent_id": "planner", "created_at": "2024-06-01T00:00:00Z"}
                        t0 = time.perf_counter()
                        _ = _exec_op(lambda: store.insert([vec], payloads=[pl], ids=[uid]))
                        done("insert", g_idx, t0)
                    elif kind < 9:  # 20% update (vector + payload)
                        slot = g_idx % (n_base // 2)
                        uid = base_ids[slot]
                        vec = D_10k[(slot + 1) % n_base].tolist()
                        pl = {"data": f"updated {g_idx}", "user_id": "alice", "agent_id": "planner", "created_at": "2024-07-01T00:00:00Z"}
                        t0 = time.perf_counter()
                        _ = _exec_op(lambda: store.update(uid, vector=vec, payload=pl))
                        done("update", g_idx, t0)
                    else:  # 10% delete (disjoint second half)
                        # Distinct per delete: one delete per 10 ops, MAX_CHURN_OPS // 10 <= n_base // 2.
                        slot = (n_base // 2) + g_idx // 10
                        uid = base_ids[slot]
                        t0 = time.perf_counter()
                        _ = _exec_op(lambda: store.delete(uid))
                        done("delete", g_idx, t0)
                        local_del.append(uid)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
            with lat_lock:
                for k_op, vals in local_lats.items():
                    op_lats[k_op].extend(vals)
                spans.extend(local_spans)
            with del_lock:
                deleted_ids.extend(local_del)

        gen0 = generation(store)
        t_wall0 = time.perf_counter()
        deadline[0] = t_wall0 + window_s
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(worker, t) for t in range(n_threads)]
            for f in futs:
                f.result()
        wall_s = time.perf_counter() - t_wall0
        n_ops = sum(len(v) for v in op_lats.values()) + len(errors)
        gen1 = generation(store)
        # An operation in flight at the deadline runs to its end, so `wall_s` can pass the window.
        # Throughput counts what finished inside the window; the rest is `overrun_s`.
        span_s = min(wall_s, window_s)
        in_window = sum(1 for _, _, _, t1 in spans if t1 <= deadline[0])
        slow = sorted((s for s in spans if (s[3] - s[2]) * 1000.0 > SLOW_OP_MS), key=lambda s: s[2])

        # Check zero resurrections on deleted IDs
        resurrected = 0
        for uid in deleted_ids[:50]:
            try:
                got = store.get(uid)
                if got is not None and getattr(got, "id", got.get("id") if isinstance(got, dict) else None) is not None:
                    resurrected += 1
            except Exception:
                pass

        res = {
            "engine": name,
            "n_ops": n_ops,
            "n_threads": n_threads,
            "window_s": window_s,
            "max_ops": MAX_CHURN_OPS,
            "wall_s": wall_s,
            "overrun_s": max(0.0, wall_s - window_s),
            "ops_in_window": in_window,
            "op_mix": OP_MIX,
            "op_counts": {k: len(v) for k, v in op_lats.items()},
            "ops_per_sec": in_window / span_s if span_s > 0 else 0.0,
            "slow_op_ms": SLOW_OP_MS,
            "n_slow_ops": len(slow),
            "slow_ops": [
                {"op": op, "op_index": g, "start_s": t0 - t_wall0, "ms": (t1 - t0) * 1000.0}
                for op, g, t0, t1 in slow[:MAX_SLOW_OPS]
            ],
            # Checkpoints plus compactions published in the window; None for other engines.
            "generations": None if gen0 is None or gen1 is None else gen1 - gen0,
            "errors": len(errors),
            "sample_errors": errors[:3],
            "resurrections": resurrected,
            "requires_external_lock": op_lock is not None,
            "op_latencies": {k: latency_stats(v) if v else {} for k, v in op_lats.items()},
        }
        del_p50 = res["op_latencies"]["delete"].get("p50_ms", 0.0)
        upd_p50 = res["op_latencies"]["update"].get("p50_ms", 0.0)
        sch_p50 = res["op_latencies"]["search"].get("p50_ms", 0.0)
        print(
            f"  {name:26s} | ops={n_ops:5d} ({res['ops_per_sec']:7.1f} ops/s) | "
            f"search p50={sch_p50:6.3f}ms | update p50={upd_p50:6.3f}ms | delete p50={del_p50:6.3f}ms | "
            f"p99 search={res['op_latencies']['search'].get('p99_ms', 0.0):.1f} "
            f"write={max(res['op_latencies'][k].get('p99_ms', 0.0) for k in ('insert', 'update', 'delete')):.1f}ms | "
            f"max op={max((v.get('max_ms', 0.0) for v in res['op_latencies'].values()), default=0.0):7.1f}ms | "
            f">{SLOW_OP_MS:.0f}ms={len(slow)} overrun={res['overrun_s']:.2f}s gens={res['generations']} | "
            f"err={len(errors)} res={resurrected}"
        )
        return res

    # A new path per run: Chroma caches its open database by path for the life of the process.
    def fresh_dir() -> Path:
        return Path(tempfile.mkdtemp(prefix="churn_", dir=tmp_dir))

    # One build-run-drop per engine; each run starts from an empty store. ultrafine is persisted like
    # every competitor here, under each public `fsync_policy`. `every_op` is a full barrier per write
    # (stricter than every competitor); `batched` matches what the competitors guarantee (kill -9
    # safe, bench/durability_probe.py).
    def ultrafine(policy: str) -> dict[str, Any]:
        uf_dir = fresh_dir()
        uf = UltrafineMem0VectorStore(
            collection_name="mem0_churn",
            embedding_model_dims=dim,
            distance_strategy="cosine",
            path=str(uf_dir),
            fsync_policy=policy,
        )
        row = run_churn_for(f"UltrafineMem0VectorStore ({policy})", uf)
        row["durability"] = DURABILITY[f"ultrafine {policy}"]
        row["fsync_policy"] = policy
        del uf
        shutil.rmtree(uf_dir, ignore_errors=True)
        return row

    def chroma() -> dict[str, Any]:
        ch_dir = fresh_dir()
        ch = Mem0Chroma(collection_name="mem0_churn", path=str(ch_dir))
        row = run_churn_for("Mem0 ChromaDB", ch)
        row["durability"] = DURABILITY["chroma"]
        del ch
        shutil.rmtree(ch_dir, ignore_errors=True)
        return row

    # HTTP localhost server.
    def qdrant() -> dict[str, Any]:
        qd = Mem0Qdrant(collection_name="mem0_churn_qd", embedding_model_dims=dim, client=q_client)
        row = run_churn_for("Mem0 Qdrant (server)", qd)
        row["durability"] = DURABILITY["qdrant"]
        q_client.delete_collection("mem0_churn_qd")
        return row

    # Mutex-guarded because mem0.FAISS mutates a non-threadsafe C++ index and a dict.
    def faiss() -> dict[str, Any]:
        fa_dir = fresh_dir()
        fa = Mem0FAISS(collection_name="mem0_churn", path=str(fa_dir), embedding_model_dims=dim, distance_strategy="cosine", normalize_L2=True)
        row = run_churn_for("Mem0 FAISS (mutex O(N) rebuild)", fa, op_lock=threading.Lock())
        row["durability"] = DURABILITY["faiss"]
        del fa
        shutil.rmtree(fa_dir, ignore_errors=True)
        return row

    runs = [partial(ultrafine, p) for p in ("every_op", "group_commit", "batched", "none")]
    if not only_ultrafine:
        runs += [chroma, qdrant, faiss]
    reps: list[list[dict[str, Any]]] = [[] for _ in runs]
    rng = random.Random(0)
    for rep in range(CHURN_REPS):
        print(f"  -- repeat {rep + 1} of {CHURN_REPS}", flush=True)
        for i in rng.sample(range(len(runs)), len(runs)):
            reps[i].append(runs[i]())
            gc.collect()
    return [metrics.median_run(r) for r in reps]


def bench_score_normalization(D_1k: np.ndarray, q: np.ndarray) -> dict[str, Any]:
    print("\n==================== Mem0 Score Normalization (Issue #4453) ====================")
    ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, f"norm_{i}")) for i in range(len(D_1k))]
    out: dict[str, Any] = {}
    for strat in ("cosine", "euclidean", "inner_product"):
        st = UltrafineMem0VectorStore(collection_name=f"norm_{strat}", embedding_model_dims=D_1k.shape[1], distance_strategy=strat)
        st.insert(D_1k.tolist(), ids=ids)
        hits = st.search("q", q.tolist(), top_k=10)
        scores = [float(h.score) for h in hits]
        monotonic_desc = all(scores[i] >= scores[i + 1] - 1e-12 for i in range(len(scores) - 1))
        in_unit = all(0.0 <= s <= 1.0 + 1e-9 for s in scores) if strat != "inner_product" else True
        out[strat] = {"top1_score": scores[0], "top10_score": scores[-1], "monotonic_desc": monotonic_desc, "in_unit_0_1": in_unit}
        print(f"  Ultrafine ({strat:13s}): top1={scores[0]:.4f} top10={scores[-1]:.4f} monotonic={monotonic_desc} [0,1]={in_unit}")
        del st
    return out


def bench_temporal_and_batch(
    D_all: np.ndarray,
    Q: np.ndarray,
    payloads_all: list[dict[str, Any]],
    tmp_dir: Path,
    q_client: QdrantClient | None,
    only_ultrafine: bool = False,
) -> dict[str, Any]:
    print("\n==================== Mem0 Temporal + Multi-Tenant Filtering (10k & 50k) & search_batch ====================")
    filter_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    # LoCoMo/LongMemEval-style temporal + $or multi-tenant filter
    # Note: Ultrafine handles ISO-8601 strings; Mem0 Qdrant & Chroma require numeric timestamps for range filters,
    # so we include created_ts alongside created_at and use the native range field supported by each provider.
    for n_docs in (10_000, 50_000):
        D = D_all[:n_docs]
        dim = D.shape[1]
        ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, f"filt_{n_docs}_{i}")) for i in range(n_docs)]
        pls = []
        for i in range(n_docs):
            p = dict(payloads_all[i])
            month = (i % 12) + 1
            day = (i % 28) + 1
            p["created_ts"] = 20240000 + month * 100 + day
            pls.append(p)

        # Ground truth for user_id=='alice' AND 2024-03-01 <= created_at < 2024-09-01 AND (agent_id=='planner' OR category=='cs.LG')
        mask = np.array(
            [
                p["user_id"] == "alice"
                and 20240301 <= p["created_ts"] < 20240901
                and (p["agent_id"] == "planner" or p["category"] == "cs.LG")
                for p in pls
            ],
            dtype=bool,
        )
        allowed = np.flatnonzero(mask).astype(np.int64)
        id_to_row = {doc_id: idx for idx, doc_id in enumerate(ids)}
        n_q = 40
        gt_rows = metrics.topk_f64(D, Q[:n_q], 10, rows=allowed)

        q100_arr = np.ascontiguousarray(Q[np.arange(100) % len(Q)], dtype=np.float32) if n_docs == 50_000 else None
        q100 = [q100_arr[i].tolist() for i in range(100)] if q100_arr is not None else []
        gt_100 = metrics.topk_f64(D, q100_arr, 10, rows=allowed) if q100_arr is not None else None

        def eval_exset(preds_ids: list[list[str]], q_mat: np.ndarray, gt_mat: np.ndarray) -> float:
            pred_rows = [[id_to_row[pid] for pid in row if pid in id_to_row] for row in preds_ids]
            return metrics.exset_tie_safe(D, q_mat, pred_rows, gt_mat, allowed)

        # 1. UltrafineMem0VectorStore (full ISO-8601 + $or + tz offset)
        uf = UltrafineMem0VectorStore(collection_name=f"filt_{n_docs}", embedding_model_dims=dim, distance_strategy="cosine")
        for s in range(0, n_docs, 10_000):
            e = min(n_docs, s + 10_000)
            uf.insert(D[s:e].tolist(), payloads=pls[s:e], ids=ids[s:e])
        uf_flt = {
            "user_id": "alice",
            "created_at": {"gte": "2024-03-01T00:00:00Z", "lt": "2024-09-01T00:00:00+02:00"},
            "$or": [{"agent_id": "planner"}, {"category": "cs.LG"}],
        }
        _ = uf.search("q", Q[0].tolist(), top_k=10, filters=uf_flt)
        lats, preds = [], []
        for qi in range(n_q):
            qv = Q[qi].tolist()
            t0 = time.perf_counter()
            res = uf.search("q", qv, top_k=10, filters=uf_flt)
            lats.append((time.perf_counter() - t0) * 1000.0)
            preds.append([r.id for r in res])
        ex = eval_exset(preds, Q[:n_q], gt_rows)
        st = latency_stats(lats)
        filter_rows.append({"n_docs": n_docs, "engine": "UltrafineMem0VectorStore", **st, "exact_set_fp32": ex})
        print(f"  N={n_docs:5,d} | {'UltrafineMem0VectorStore':26s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms | ExSet={100*ex:5.1f}%")

        # search_batch vs sequential at N=50k across providers
        if n_docs == 50_000:
            assert q100_arr is not None and gt_100 is not None
            t0 = time.perf_counter()
            seq_out = [uf.search("q", qv, top_k=10, filters=uf_flt) for qv in q100]
            seq_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            batch_out = uf.search_batch(["q"] * len(q100), q100, top_k=10, filters=uf_flt)
            bat_ms = (time.perf_counter() - t0) * 1000.0
            bat_ids = [[r.id for r in row] for row in batch_out]
            seq_ids = [[r.id for r in row] for row in seq_out]
            # Contract: search_batch returns the same ids in the same order as per-query search.
            same = bat_ids == seq_ids
            seq_ex = eval_exset(seq_ids, q100_arr, gt_100)
            bat_ex = eval_exset(bat_ids, q100_arr, gt_100)
            batch_rows.append({
                "engine": "UltrafineMem0VectorStore",
                "n_queries": 100,
                "sequential_ms": seq_ms,
                "search_batch_ms": bat_ms,
                "ms_per_query": bat_ms / 100.0,
                "speedup": seq_ms / bat_ms,
                "exact_set_fp32": bat_ex,
                "exact_set_fp32_seq": seq_ex,
                "batch_equals_seq": same,
            })
            print(f"  [search_batch 100q @ 50k] {'UltrafineMem0VectorStore':26s}: seq={seq_ms:6.1f}ms vs batch={bat_ms:6.1f}ms ({bat_ms/100.0:.3f} ms/q, {seq_ms/bat_ms:.2f}x, ExSet={100*bat_ex:5.1f}%, seq ExSet={100*seq_ex:5.1f}%, batch==seq: {same})")
            if not same:  # recorded, not raised: the cloud run keeps the remaining sections
                print("  !! UltrafineMem0VectorStore.search_batch differs from per-query search", flush=True)
        del uf
        if only_ultrafine:
            gc.collect()
            continue

        # 2. Mem0 Qdrant (server, payload-indexed, numeric created_ts + $or)
        qd_col = f"mem0_filt_{n_docs}"
        qd = Mem0Qdrant(collection_name=qd_col, embedding_model_dims=dim, client=q_client)
        q_client.create_payload_index(qd_col, "user_id", models.PayloadSchemaType.KEYWORD)
        q_client.create_payload_index(qd_col, "agent_id", models.PayloadSchemaType.KEYWORD)
        q_client.create_payload_index(qd_col, "category", models.PayloadSchemaType.KEYWORD)
        q_client.create_payload_index(qd_col, "created_ts", models.PayloadSchemaType.INTEGER)
        for s in range(0, n_docs, 2000):
            e = min(n_docs, s + 2000)
            qd.insert(D[s:e].tolist(), payloads=pls[s:e], ids=ids[s:e])
        qd_flt = {
            "user_id": "alice",
            "created_ts": {"gte": 20240301, "lt": 20240901},
            "$or": [{"agent_id": "planner"}, {"category": "cs.LG"}],
        }
        try:
            _ = qd.search("q", Q[0].tolist(), top_k=10, filters=qd_flt)
            lats, preds = [], []
            for qi in range(n_q):
                qv = Q[qi].tolist()
                t0 = time.perf_counter()
                res = qd.search("q", qv, top_k=10, filters=qd_flt)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([str(r.id) for r in res])
            ex = eval_exset(preds, Q[:n_q], gt_rows)
            st = latency_stats(lats)
            filter_rows.append({"n_docs": n_docs, "engine": "Mem0 Qdrant", **st, "exact_set_fp32": ex})
            print(f"  N={n_docs:5,d} | {'Mem0 Qdrant':26s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms | ExSet={100*ex:5.1f}%")
            if n_docs == 50_000:
                assert q100_arr is not None and gt_100 is not None
                t0 = time.perf_counter()
                for qv in q100:
                    _ = qd.search("q", qv, top_k=10, filters=qd_flt)
                seq_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                batch_out = qd.search_batch(["q"] * len(q100), q100, top_k=10, filters=qd_flt)
                bat_ms = (time.perf_counter() - t0) * 1000.0
                bat_ex = eval_exset([[str(r.id) for r in row] for row in batch_out], q100_arr, gt_100)
                batch_rows.append({
                    "engine": "Mem0 Qdrant",
                    "n_queries": 100,
                    "sequential_ms": seq_ms,
                    "search_batch_ms": bat_ms,
                    "ms_per_query": bat_ms / 100.0,
                    "speedup": seq_ms / bat_ms,
                    "exact_set_fp32": bat_ex,
                })
                print(f"  [search_batch 100q @ 50k] {'Mem0 Qdrant':26s}: seq={seq_ms:6.1f}ms vs batch={bat_ms:6.1f}ms ({bat_ms/100.0:.3f} ms/q, {seq_ms/bat_ms:.2f}x, ExSet={100*bat_ex:5.1f}%)")
        except Exception as exc:
            filter_rows.append({"n_docs": n_docs, "engine": "Mem0 Qdrant", "error": str(exc)})
            print(f"  N={n_docs:5,d} | {'Mem0 Qdrant':26s} | unsupported/err: {exc}")
        q_client.delete_collection(qd_col)
        del qd

        # 3. Mem0 ChromaDB
        ch_dir = tmp_dir / f"mem0_filt_ch_{n_docs}"
        ch = Mem0Chroma(collection_name=f"mem0_filt_{n_docs}", path=str(ch_dir))
        for s in range(0, n_docs, 5000):
            e = min(n_docs, s + 5000)
            ch.insert(D[s:e].tolist(), payloads=pls[s:e], ids=ids[s:e])
        try:
            _ = ch.search("q", Q[0].tolist(), top_k=10, filters=qd_flt)
            lats, preds = [], []
            for qi in range(n_q):
                qv = Q[qi].tolist()
                t0 = time.perf_counter()
                res = ch.search("q", qv, top_k=10, filters=qd_flt)
                lats.append((time.perf_counter() - t0) * 1000.0)
                preds.append([str(r.id) for r in res])
            ex = eval_exset(preds, Q[:n_q], gt_rows)
            st = latency_stats(lats)
            filter_rows.append({"n_docs": n_docs, "engine": "Mem0 ChromaDB", **st, "exact_set_fp32": ex})
            print(f"  N={n_docs:5,d} | {'Mem0 ChromaDB':26s} | p50={st['p50_ms']:6.3f} p99={st['p99_ms']:6.3f}ms | ExSet={100*ex:5.1f}%")
            if n_docs == 50_000:
                assert q100_arr is not None and gt_100 is not None
                t0 = time.perf_counter()
                for qv in q100:
                    _ = ch.search("q", qv, top_k=10, filters=qd_flt)
                seq_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                batch_out = ch.search_batch(["q"] * len(q100), q100, top_k=10, filters=qd_flt)
                bat_ms = (time.perf_counter() - t0) * 1000.0
                bat_ex = eval_exset([[str(r.id) for r in row] for row in batch_out], q100_arr, gt_100)
                batch_rows.append({
                    "engine": "Mem0 ChromaDB",
                    "n_queries": 100,
                    "sequential_ms": seq_ms,
                    "search_batch_ms": bat_ms,
                    "ms_per_query": bat_ms / 100.0,
                    "speedup": seq_ms / bat_ms,
                    "exact_set_fp32": bat_ex,
                })
                print(f"  [search_batch 100q @ 50k] {'Mem0 ChromaDB':26s}: seq={seq_ms:6.1f}ms vs batch={bat_ms:6.1f}ms ({bat_ms/100.0:.3f} ms/q, {seq_ms/bat_ms:.2f}x, ExSet={100*bat_ex:5.1f}%)")
        except Exception as exc:
            filter_rows.append({"n_docs": n_docs, "engine": "Mem0 ChromaDB", "error": str(exc)})
            print(f"  N={n_docs:5,d} | {'Mem0 ChromaDB':26s} | unsupported/err: {exc}")
        del ch
        shutil.rmtree(ch_dir, ignore_errors=True)
        gc.collect()

    return {"temporal_filters": filter_rows, "search_batch": batch_rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-ultrafine", action="store_true")
    parser.add_argument("--only-churn", action="store_true", help="Run only the concurrent churn section")
    args = parser.parse_args()

    meta = json.loads((CACHE_DIR / "arxiv_50k_meta.json").read_text())
    npz = np.load(CACHE_DIR / "arxiv_50k_docs.npz", allow_pickle=False)
    D_all = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)
    payloads_all = make_payloads(meta["docs"], len(D_all))

    with tempfile.TemporaryDirectory(prefix="uf_mem0_") as td:
        tmp_dir = Path(td)
        if args.only_ultrafine:
            churn_rows = bench_concurrent_churn(D_all[:10_000], Q_all, payloads_all[:10_000], tmp_dir, None, only_ultrafine=True)
            norm_res = bench_score_normalization(D_all[:1_000], Q_all[0])
            temporal_res = bench_temporal_and_batch(D_all, Q_all, payloads_all, tmp_dir, None, only_ultrafine=True)
        else:
            q_dir = tmp_dir / "qd_srv"
            q_dir.mkdir(parents=True, exist_ok=True)
            q_srv = start_qdrant(q_dir)
            q_client = q_srv.client
            try:
                churn_rows = bench_concurrent_churn(D_all[:10_000], Q_all, payloads_all[:10_000], tmp_dir, q_client)
                if args.only_churn:
                    norm_res, temporal_res = {}, {}
                else:
                    norm_res = bench_score_normalization(D_all[:1_000], Q_all[0])
                    temporal_res = bench_temporal_and_batch(D_all, Q_all, payloads_all, tmp_dir, q_client)
            finally:
                q_srv.stop()

    out_path = results_dir() / "v2_integration_mem0.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "hardware": hardware(CORES_DESC),
                "provenance": provenance(CORES, CORES_DESC),
                "concurrent_churn": churn_rows,
                "score_normalization": norm_res,
                **temporal_res,
            },
            f,
            indent=2,
        )
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
