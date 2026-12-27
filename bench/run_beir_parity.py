#!/usr/bin/env python3
"""BEIR retrieval quality parity verification (`scifact` & `nfcorpus`).

Evaluates a cosine `VerifiedStore` against `INT16-ref` (`harness.metrics.int16_ref`) and exact
`FP32` brute force over cached `BAAI/bge-small-en-v1.5` embeddings, verifying:
  - the same top 10 as `INT16-ref`, in the same order, on every query
  - Matching `NDCG@10`, `Recall@10`, and `Precision@1`
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import argparse
from pathlib import Path
import time

import numpy as np

from harness.metrics import int16_ref
from ultrafine_vec import VerifiedStore


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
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


def dcg_at_k(rels: list[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(rels[:k]):
        if rel > 0:
            total += (2.0**rel - 1.0) / np.log2(idx + 2.0)
    return total


def eval_ir_metrics(
    ranked_doc_ids: list[list[str]],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> tuple[float, float, float]:
    ndcgs: list[float] = []
    recalls: list[float] = []
    p1s: list[float] = []
    for qid, ranked in zip(query_ids, ranked_doc_ids):
        rel_map = qrels.get(qid)
        if not rel_map:
            continue
        gains = [rel_map.get(did, 0) for did in ranked[:k]]
        ideal = sorted(rel_map.values(), reverse=True)
        idcg = dcg_at_k(ideal, k)
        ndcgs.append(dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0)
        hits = sum(1 for g in gains if g > 0)
        recalls.append(hits / len(rel_map))
        p1s.append(1.0 if gains and gains[0] > 0 else 0.0)
    return float(np.mean(ndcgs)), float(np.mean(recalls)), float(np.mean(p1s))


def evaluate_dataset(ds: str, cache_dir: Path, k: int = 10) -> dict[str, float]:
    npz_path = cache_dir / f"{ds}__BAAI__bge-small-en-v1.5.npz"
    qrels_path = cache_dir / ds / "qrels" / "test.tsv"
    data = np.load(npz_path, allow_pickle=False)
    Q_fp32 = np.ascontiguousarray(data["Q_fp32"], dtype=np.float32)
    D_fp32 = np.ascontiguousarray(data["D_fp32"], dtype=np.float32)
    query_ids = [str(x) for x in data["query_ids"]]
    doc_ids = [str(x) for x in data["doc_ids"]]
    qrels = load_qrels(qrels_path)

    store = VerifiedStore(name=ds, dim=int(D_fp32.shape[1]), metric="cosine")
    store.upsert(D_fp32, ids=range(len(doc_ids)))
    n_q = Q_fp32.shape[0]
    ref = int16_ref(D_fp32, Q_fp32, k).tolist()

    store_ranked: list[list[str]] = []
    fp32_ranked: list[list[str]] = []
    exact_matches = 0
    pruning_rates: list[float] = []
    exact_savings: list[float] = []

    t0 = time.perf_counter()
    for q, want in zip(Q_fp32, ref, strict=True):
        hits, cert = store.search(q, k=k)
        got = [int(h["id"]) for h in hits]
        # Ids are row numbers, so both sides break score ties the same way.
        exact_matches += got == want
        store_ranked.append([doc_ids[i] for i in got])
        fp32_top = np.argsort(-(D_fp32 @ q), kind="stable")[:k]
        fp32_ranked.append([doc_ids[int(i)] for i in fp32_top])
        pruning_rates.append(cert.pruning_rate)
        exact_savings.append(cert.exact_read_savings)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    ref_ranked = [[doc_ids[i] for i in row] for row in ref]
    store_ndcg, store_rec, store_p1 = eval_ir_metrics(store_ranked, query_ids, qrels, k=k)
    ref_ndcg, ref_rec, ref_p1 = eval_ir_metrics(ref_ranked, query_ids, qrels, k=k)
    fp32_ndcg, fp32_rec, fp32_p1 = eval_ir_metrics(fp32_ranked, query_ids, qrels, k=k)
    fidelity = exact_matches / n_q

    print(
        f"[{ds}] N={D_fp32.shape[0]} Q={n_q} | Fidelity={fidelity * 100:.2f}% | "
        f"Prune={np.mean(pruning_rates) * 100:.2f}% Savings={np.mean(exact_savings) * 100:.2f}% "
        f"({wall_ms:.1f}ms total)"
    )
    print(
        f"  FP32:          NDCG@10={fp32_ndcg:.4f}  Recall@10={fp32_rec:.4f}  P@1={fp32_p1:.4f}\n"
        f"  INT16-ref:     NDCG@10={ref_ndcg:.4f}  Recall@10={ref_rec:.4f}  P@1={ref_p1:.4f}\n"
        f"  VerifiedStore: NDCG@10={store_ndcg:.4f}  Recall@10={store_rec:.4f}  P@1={store_p1:.4f}"
    )
    assert exact_matches == n_q, f"{ds}: top-{k} equals the INT16 reference on {exact_matches}/{n_q}"

    return {
        "store_fidelity": fidelity,
        "store_ndcg10": store_ndcg,
        "ref_ndcg10": ref_ndcg,
        "fp32_ndcg10": fp32_ndcg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BEIR quality parity check for ultrafine-vec")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scifact", "nfcorpus"],
        help="Cached BEIR datasets to evaluate",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "cache",
        help="Path to bench/cache directory",
    )
    args = parser.parse_args()

    for ds in args.datasets:
        evaluate_dataset(ds, args.cache_dir, k=10)
    print("BEIR_PARITY_OK")


if __name__ == "__main__":
    main()
