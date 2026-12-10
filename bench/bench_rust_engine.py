#!/usr/bin/env python3
"""End-to-end Python benchmark & verification of SIMD Rust `ultrafine_vec` (PyO3 + mmap).

Covers:
  1. Real BEIR `scifact` (300 x 5,183) and `nfcorpus` (323 x 3,633) with mmap exact fallback:
     - 100.00% exact Top-1/5/10 verification vs `exact_brute_force`
     - Latency (us/query) vs NumPy FP32 exact scan
     - Smoke test of `UltrafineRAGStore` + LangChain & LlamaIndex adapters
  2. Large-scale mmap benchmarks at N = 100,000 and N = 1,000,000 (384-dim):
     - Built from realistic clustered perturbations of real `bge-small-en-v1.5` BEIR embeddings
     - Measures RAM footprint, build time, single-thread & multi-thread query latency,
       exact disk reads per query, and 100% verified Top-k exactness.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import ultrafine_vec
from ultrafine_vec import UltrafineRAGStore, VerifiedIndex


def bench_beir_dataset(dataset: str, bench_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    npz = np.load(bench_dir / "cache" / f"{dataset}__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
    Q = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)
    D = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    n_q, dim = Q.shape
    n_d = D.shape[0]

    mmap_path = tmp_dir / f"{dataset}_exact_i16.bin"
    t0 = time.perf_counter()
    idx = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))
    build_ms = (time.perf_counter() - t0) * 1000.0

    assert idx.is_mmap_backed and len(idx) == n_d and idx.dim == dim

    # Baseline exact FP32 NumPy scan latency (single-query latency)
    _ = D @ Q[0]
    t0 = time.perf_counter()
    for qi in range(n_q):
        scores = D @ Q[qi]
        _ = np.argpartition(scores, -10)[-10:]
    fp32_us_per_q = (time.perf_counter() - t0) * 1e6 / n_q

    print(
        f"\n=== BEIR {dataset} ({n_q} queries x {n_d} docs, dim={dim}) ===\n"
        f"  build={build_ms:.1f}ms | RAM={idx.quantized_ram_bytes/1e6:.2f} MB "
        f"(vs FP32 {D.nbytes/1e6:.2f} MB, {D.nbytes/idx.quantized_ram_bytes:.2f}x smaller) | "
        f"mmap disk={idx.exact_store_bytes/1e6:.2f} MB | NumPy FP32 exact={fp32_us_per_q:.1f} us/q"
    )

    k_stats: dict[str, Any] = {}
    for k in (1, 5, 10):
        # Verify 100% exact Top-k on EVERY query
        gt_sets: list[set[int]] = []
        gt_lists: list[list[int]] = []
        for qi in range(n_q):
            gt_i, _ = idx.exact_brute_force(Q[qi], k=k)
            lst = gt_i.tolist()
            gt_lists.append(lst)
            gt_sets.append(set(lst))

        for ordered in (False, True):
            # Warmup
            _ = idx.search(Q[0], k=k, ordered=ordered, parallel=False)
            t0 = time.perf_counter()
            all_idx, _, certs = idx.search_batch(Q, k=k, ordered=ordered, parallel=False)
            us_per_q = (time.perf_counter() - t0) * 1e6 / n_q

            exact_set_ok = 0
            exact_ord_ok = 0
            for qi in range(n_q):
                pred = all_idx[qi].tolist()
                if set(pred) == gt_sets[qi]:
                    exact_set_ok += 1
                if pred == gt_lists[qi]:
                    exact_ord_ok += 1

            assert exact_set_ok == n_q, f"{dataset} k={k} ordered={ordered}: set mismatch!"
            if ordered:
                assert exact_ord_ok == n_q, f"{dataset} k={k} ordered=True: order mismatch!"

            mean_reads = float(np.mean([c.exact_reads_performed for c in certs]))
            med_reads = float(np.median([c.exact_reads_performed for c in certs]))
            zero_read_rate = float(np.mean([c.certified_zero_read for c in certs]))
            mean_prune = float(np.mean([c.pruning_rate for c in certs]))
            mode_tag = "ordered" if ordered else "set"
            k_stats[f"k{k}_{mode_tag}"] = {
                "us_per_query": us_per_q,
                "exact_set_agree": exact_set_ok / n_q,
                "exact_ord_agree": exact_ord_ok / n_q,
                "mean_exact_reads": mean_reads,
                "median_exact_reads": med_reads,
                "zero_read_rate": zero_read_rate,
                "pruning_rate": mean_prune,
            }
            print(
                f"  k={k:2d} [{mode_tag:7s}]: {us_per_q:6.1f} us/q | "
                f"exact={100*exact_set_ok/n_q:.1f}% | zero_read={100*zero_read_rate:5.1f}% | "
                f"reads={mean_reads:5.2f} (med {med_reads:4.0f}) | prune={100*mean_prune:6.2f}%"
            )

    # Smoke-test UltrafineRAGStore + LangChain + LlamaIndex duck-typed adapters on scifact
    if dataset == "scifact":
        texts = [f"scifact_doc_{i}" for i in range(n_d)]
        store = UltrafineRAGStore(
            texts=texts,
            index=idx,
            embed_query=lambda q_str: Q[int(q_str)],
            metadatas=[{"id": i} for i in range(n_d)],
            normalize=False,
        )
        docs, cert = store.retrieve("0", k=5, ordered=True)
        assert len(docs) == 5 and cert.k == 5
        lc_ret = store.as_langchain_retriever(k=5, ordered=False)
        lc_out = lc_ret.invoke("0")
        assert len(lc_out) == 5
        li_ret = store.as_llamaindex_retriever(k=5, ordered=False)
        li_out = li_ret.retrieve("0")
        assert len(li_out) == 5
        print(f"  [adapters] UltrafineRAGStore + LangChain + LlamaIndex smoke test PASS ({cert})")

    mmap_path.unlink(missing_ok=True)
    return {
        "dataset": dataset,
        "n_queries": n_q,
        "n_docs": n_d,
        "dim": dim,
        "build_ms": build_ms,
        "quantized_ram_bytes": idx.quantized_ram_bytes,
        "fp32_ram_bytes": int(D.nbytes),
        "exact_disk_bytes": idx.exact_store_bytes,
        "numpy_fp32_us_per_q": fp32_us_per_q,
        "stats": k_stats,
    }


def make_realistic_corpus(base_docs: np.ndarray, target_n: int, seed: int = 2026) -> np.ndarray:
    """Create `target_n` unit-normalized 384-dim embeddings by perturbing real bge-small-en-v1.5
    embeddings with noise (sigma=0.08), preserving real transformer outlier coordinates and density."""
    rng = np.random.default_rng(seed)
    n_base, dim = base_docs.shape
    out = np.empty((target_n, dim), dtype=np.float32)
    chunk = 50_000
    pos = 0
    while pos < target_n:
        cnt = min(chunk, target_n - pos)
        sel = rng.integers(0, n_base, size=cnt)
        # Preserve exact real docs in the first n_base slots, add realistic perturbations after
        if pos == 0 and cnt >= n_base:
            out[:n_base] = base_docs
            rem = cnt - n_base
            if rem > 0:
                noise = rng.normal(0.0, 0.08, size=(rem, dim)).astype(np.float32)
                vecs = base_docs[sel[n_base:]] + noise
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                out[n_base:cnt] = vecs / norms
        else:
            noise = rng.normal(0.0, 0.08, size=(cnt, dim)).astype(np.float32)
            vecs = base_docs[sel] + noise
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            out[pos : pos + cnt] = vecs / norms
        pos += cnt
    return out


def bench_scale(
    base_docs: np.ndarray,
    queries: np.ndarray,
    target_n: int,
    n_bench_q: int,
    n_verify_q: int,
    tmp_dir: Path,
) -> dict[str, Any]:
    dim = base_docs.shape[1]
    print(f"\n=== Scale Benchmark: N={target_n:,} docs x {dim}-dim (mmap-backed) ===")
    t_gen = time.perf_counter()
    D = make_realistic_corpus(base_docs, target_n, seed=2026)
    gen_s = time.perf_counter() - t_gen
    Q = np.ascontiguousarray(queries[:n_bench_q], dtype=np.float32)

    mmap_path = tmp_dir / f"scale_{target_n}_exact_i16.bin"
    t0 = time.perf_counter()
    idx = VerifiedIndex.from_numpy(D, mmap_path=str(mmap_path))
    build_s = time.perf_counter() - t0

    fp32_mb = D.nbytes / 1e6
    ram_mb = idx.quantized_ram_bytes / 1e6
    disk_mb = idx.exact_store_bytes / 1e6

    # Measure exact FP32 NumPy scan latency (single query) before freeing D
    _ = D @ Q[0]
    t0 = time.perf_counter()
    for qi in range(min(20, n_bench_q)):
        sc = D @ Q[qi]
        _ = np.argpartition(sc, -10)[-10:]
    fp32_ms_per_q = (time.perf_counter() - t0) * 1000.0 / min(20, n_bench_q)

    # Free raw FP32 corpus array — only compressed INT8 RAM + mmap exact file remain!
    del D

    print(
        f"  gen={gen_s:.2f}s | build={build_s:.2f}s | "
        f"INT8 RAM={ram_mb:.1f} MB (vs FP32 {fp32_mb:.1f} MB, {fp32_mb/ram_mb:.2f}x smaller) | "
        f"mmap disk={disk_mb:.1f} MB | NumPy FP32 exact={fp32_ms_per_q:.2f} ms/q"
    )

    # Verify 100% exact Top-10 against exact_brute_force on `n_verify_q` queries
    for qi in range(n_verify_q):
        gt_i, _ = idx.exact_brute_force(Q[qi], k=10)
        pred_i, _, _ = idx.search(Q[qi], k=10, ordered=True, parallel=True)
        assert pred_i.tolist() == gt_i.tolist(), f"Scale N={target_n} exact mismatch on q={qi}!"
    print(f"  [verify] 100% exact ordered Top-10 verified against brute-force on {n_verify_q}/{n_verify_q} queries")

    scale_stats: dict[str, Any] = {}
    for k in (1, 5, 10):
        for parallel in (False, True):
            for ordered in (False, True):
                # Warmup
                _ = idx.search(Q[0], k=k, ordered=ordered, parallel=parallel)
                t0 = time.perf_counter()
                _, _, certs = idx.search_batch(Q, k=k, ordered=ordered, parallel=parallel)
                ms_per_q = (time.perf_counter() - t0) * 1000.0 / n_bench_q
                mean_reads = float(np.mean([c.exact_reads_performed for c in certs]))
                med_reads = float(np.median([c.exact_reads_performed for c in certs]))
                zero_read = float(np.mean([c.certified_zero_read for c in certs]))
                prune = float(np.mean([c.pruning_rate for c in certs]))

                tag = f"k{k}_{'par' if parallel else 'ser'}_{'ord' if ordered else 'set'}"
                scale_stats[tag] = {
                    "ms_per_query": ms_per_q,
                    "qps": 1000.0 / ms_per_q,
                    "mean_exact_reads": mean_reads,
                    "median_exact_reads": med_reads,
                    "zero_read_rate": zero_read,
                    "pruning_rate": prune,
                }
                if (k in (1, 10) and ordered is False) or (k == 10 and parallel):
                    print(
                        f"  k={k:2d} [{'10-core' if parallel else ' 1-core'} {'ord' if ordered else 'set'}]: "
                        f"{ms_per_q:6.2f} ms/q ({1000.0/ms_per_q:6.0f} QPS) | "
                        f"reads={mean_reads:6.1f} (med {med_reads:5.0f}) | "
                        f"prune={100*prune:6.3f}% | zero_read={100*zero_read:5.1f}%"
                    )

    mmap_path.unlink(missing_ok=True)
    return {
        "target_n": target_n,
        "dim": dim,
        "n_bench_queries": n_bench_q,
        "n_verified_queries": n_verify_q,
        "build_s": build_s,
        "quantized_ram_mb": ram_mb,
        "fp32_ram_mb": fp32_mb,
        "exact_disk_mb": disk_mb,
        "ram_compression_ratio": fp32_mb / ram_mb,
        "numpy_fp32_ms_per_q": fp32_ms_per_q,
        "stats": scale_stats,
    }


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="ultrafine_vec_bench_") as tmp:
        tmp_dir = Path(tmp)
        res_scifact = bench_beir_dataset("scifact", bench_dir, tmp_dir)
        res_nfcorpus = bench_beir_dataset("nfcorpus", bench_dir, tmp_dir)

        # Combine real scifact + nfcorpus docs (8,816 real BGE embeddings) as seed pool for scale tests
        sf = np.load(bench_dir / "cache" / "scifact__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
        nf = np.load(bench_dir / "cache" / "nfcorpus__BAAI__bge-small-en-v1.5.npz", allow_pickle=False)
        base_docs = np.ascontiguousarray(
            np.concatenate([sf["D_fp32"], nf["D_fp32"]], axis=0), dtype=np.float32
        )
        queries = np.ascontiguousarray(sf["Q_fp32"], dtype=np.float32)

        res_100k = bench_scale(base_docs, queries, 100_000, n_bench_q=50, n_verify_q=10, tmp_dir=tmp_dir)
        res_1m = bench_scale(base_docs, queries, 1_000_000, n_bench_q=25, n_verify_q=5, tmp_dir=tmp_dir)

    out = {
        "beir": {"scifact": res_scifact, "nfcorpus": res_nfcorpus},
        "scale": {"100k": res_100k, "1M": res_1m},
    }
    out_path = bench_dir / "cache" / "rust_engine_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
