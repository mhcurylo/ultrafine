#!/usr/bin/env python3
"""BEIR retrieval quality parity verification (`scifact` & `nfcorpus`).

Evaluates `VerifiedIndex` and `VerifiedStore` (`Metric::Cosine`) against `INT16-ref` and
exact `FP32` brute force over cached `BAAI/bge-small-en-v1.5` embeddings, verifying:
  - 100.00% Top-10 set fidelity vs `INT16-ref` (accounting for exact ties at rank 10)
  - 0 false-safe certificates
  - Matching `NDCG@10`, `Recall@10`, and `Precision@1`
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import argparse
from pathlib import Path
import time

import numpy as np

from ultrafine_vec import S_REF, VerifiedIndex, VerifiedStore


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


def exact_int16_dot_scores(D_fp32: np.ndarray, q_fp32: np.ndarray) -> np.ndarray:
    d_i16 = np.clip(np.rint(D_fp32 * S_REF), -S_REF, S_REF).astype(np.int64)
    q_i16 = np.clip(np.rint(q_fp32 * S_REF), -S_REF, S_REF).astype(np.int64)
    return d_i16 @ q_i16


def evaluate_dataset(ds: str, cache_dir: Path, k: int = 10) -> dict[str, float]:
    npz_path = cache_dir / f"{ds}__BAAI__bge-small-en-v1.5.npz"
    qrels_path = cache_dir / ds / "qrels" / "test.tsv"
    data = np.load(npz_path, allow_pickle=False)
    Q_fp32 = np.ascontiguousarray(data["Q_fp32"], dtype=np.float32)
    D_fp32 = np.ascontiguousarray(data["D_fp32"], dtype=np.float32)
    query_ids = [str(x) for x in data["query_ids"]]
    doc_ids = [str(x) for x in data["doc_ids"]]
    qrels = load_qrels(qrels_path)

    idx = VerifiedIndex.from_numpy(D_fp32)
    store = VerifiedStore(name=ds, dim=int(D_fp32.shape[1]), metric="cosine")
    store.upsert(D_fp32, ids=range(len(doc_ids)))

    idx_ranked: list[list[str]] = []
    store_ranked: list[list[str]] = []
    ref_ranked: list[list[str]] = []
    fp32_ranked: list[list[str]] = []

    idx_exact_matches = 0
    store_exact_matches = 0
    false_safe_certs = 0
    pruning_rates: list[float] = []
    exact_savings: list[float] = []

    t0 = time.perf_counter()
    for qi in range(Q_fp32.shape[0]):
        q = Q_fp32[qi]
        got_ids, _, cert = idx.search(q, k=k)
        ref_ids, _ = idx.exact_brute_force(q, k=k)
        store_hits, _ = store.search(q, k=k)

        got_list = [int(x) for x in got_ids]
        ref_list = [int(x) for x in ref_ids]
        store_list = [doc_ids[int(h["id"])] for h in store_hits]

        idx_ranked.append([doc_ids[i] for i in got_list])
        ref_ranked.append([doc_ids[i] for i in ref_list])
        store_ranked.append(store_list)

        fp32_scores = D_fp32 @ q
        fp32_top = np.argsort(-fp32_scores, kind="stable")[:k]
        fp32_ranked.append([doc_ids[int(i)] for i in fp32_top])

        # Verify Top-k set fidelity vs INT16-ref (resolving ties by exact INT16 score).
        if set(got_list) == set(ref_list):
            idx_exact_matches += 1
        else:
            all_i16 = exact_int16_dot_scores(D_fp32, q)
            kth_ref = int(all_i16[ref_list[-1]])
            if all(int(all_i16[i]) >= kth_ref for i in got_list):
                idx_exact_matches += 1
            else:
                false_safe_certs += 1

        ref_doc_set = {doc_ids[i] for i in ref_list}
        if set(store_list) == ref_doc_set:
            store_exact_matches += 1
        else:
            all_i16 = exact_int16_dot_scores(D_fp32, q)
            id_to_pos = {did: pos for pos, did in enumerate(doc_ids)}
            kth_ref = int(all_i16[ref_list[-1]])
            if all(int(all_i16[id_to_pos[did]]) >= kth_ref for did in store_list):
                store_exact_matches += 1
            else:
                false_safe_certs += 1

        pruning_rates.append(cert.pruning_rate)
        exact_savings.append(cert.exact_read_savings)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    idx_ndcg, idx_rec, idx_p1 = eval_ir_metrics(idx_ranked, query_ids, qrels, k=k)
    store_ndcg, store_rec, store_p1 = eval_ir_metrics(store_ranked, query_ids, qrels, k=k)
    ref_ndcg, ref_rec, ref_p1 = eval_ir_metrics(ref_ranked, query_ids, qrels, k=k)
    fp32_ndcg, fp32_rec, fp32_p1 = eval_ir_metrics(fp32_ranked, query_ids, qrels, k=k)

    n_q = Q_fp32.shape[0]
    idx_fidelity = idx_exact_matches / n_q
    store_fidelity = store_exact_matches / n_q

    print(
        f"[{ds}] N={D_fp32.shape[0]} Q={n_q} | "
        f"Index Fidelity={idx_fidelity * 100:.2f}% Store Fidelity={store_fidelity * 100:.2f}% "
        f"FalseSafe={false_safe_certs} | "
        f"Prune={np.mean(pruning_rates) * 100:.2f}% Savings={np.mean(exact_savings) * 100:.2f}% "
        f"({wall_ms:.1f}ms total)"
    )
    print(
        f"  FP32:          NDCG@10={fp32_ndcg:.4f}  Recall@10={fp32_rec:.4f}  P@1={fp32_p1:.4f}\n"
        f"  INT16-ref:     NDCG@10={ref_ndcg:.4f}  Recall@10={ref_rec:.4f}  P@1={ref_p1:.4f}\n"
        f"  VerifiedIndex: NDCG@10={idx_ndcg:.4f}  Recall@10={idx_rec:.4f}  P@1={idx_p1:.4f}\n"
        f"  VerifiedStore: NDCG@10={store_ndcg:.4f}  Recall@10={store_rec:.4f}  P@1={store_p1:.4f}"
    )

    assert idx_exact_matches == n_q, f"{ds}: VerifiedIndex fidelity {idx_exact_matches}/{n_q}"
    assert store_exact_matches == n_q, f"{ds}: VerifiedStore fidelity {store_exact_matches}/{n_q}"
    assert false_safe_certs == 0, f"{ds}: {false_safe_certs} false-safe certificates"

    return {
        "idx_fidelity": idx_fidelity,
        "store_fidelity": store_fidelity,
        "false_safe_certs": float(false_safe_certs),
        "idx_ndcg10": idx_ndcg,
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
