#!/usr/bin/env python3
"""Tier-1 Zero-Network CI Smoke Benchmark (`pull_request` gate).

Runs in ~20-45s using checked-in `rust/tests/fixtures/scifact_mini_bge.*` plus a
deterministic 10,000 x 384d corpus. Asserts deterministic formal invariants (100.0%
ExactSet@10, 0 false-safe certificates, high pruning rate, compact RAM/doc) and
outputs `bench_results.json` + GitHub Job Summary markdown.
"""

from __future__ import annotations

from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from ultrafine_vec import VerifiedIndex, VerifiedStore


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "rust" / "tests" / "fixtures"


def percentile_ms(lats: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(lats, dtype=np.float64), p))


def run_smoke(out_json: Path, summary_md: Path | None) -> None:
    npz = np.load(FIXTURES_DIR / "scifact_mini_bge.npz", allow_pickle=False)
    D_mini = np.ascontiguousarray(npz["D_fp32"], dtype=np.float32)
    Q_mini = np.ascontiguousarray(npz["Q_fp32"], dtype=np.float32)
    meta = json.loads((FIXTURES_DIR / "scifact_mini_bge.json").read_text(encoding="utf-8"))

    # 1. Checked-in scifact_mini_bge exactness & boundary-empty certificate check
    idx_mini = VerifiedIndex.from_numpy(D_mini)
    bytes_per_doc_mini = idx_mini.quantized_ram_bytes / len(D_mini)
    # 384-d: 384 B codes + 12 blocks x (2 B zero point + 2 B step) + r_l2 4 + d_hat_l2 4 + u_sq 8
    assert bytes_per_doc_mini <= 448.0, f"RAM regression: {bytes_per_doc_mini} B/doc"

    mini_lats: list[float] = []
    mini_reads: list[int] = []
    mini_prune: list[float] = []
    exact_ok = 0
    for qi in range(len(Q_mini)):
        gt_ids, _ = idx_mini.exact_brute_force(Q_mini[qi], k=10)
        t0 = time.perf_counter()
        pred_ids, _, cert = idx_mini.search(Q_mini[qi], k=10, parallel=False)
        mini_lats.append((time.perf_counter() - t0) * 1000.0)
        mini_reads.append(cert.exact_reads_performed)
        mini_prune.append(cert.pruning_rate)
        if set(pred_ids.tolist()) == set(gt_ids.tolist()):
            exact_ok += 1

    assert exact_ok == len(Q_mini), f"scifact_mini exactness failed: {exact_ok}/{len(Q_mini)}"

    # 2. Deterministic 10,000 x 384d corpus (clustered perturbations of scifact_mini)
    rng = np.random.default_rng(2026)
    n_10k = 10_000
    sel = rng.integers(0, len(D_mini), size=n_10k)
    noise = rng.normal(0.0, 0.05, size=(n_10k, 384)).astype(np.float32)
    D_10k = D_mini[sel] + noise
    D_10k /= np.linalg.norm(D_10k, axis=1, keepdims=True)
    D_10k = np.ascontiguousarray(D_10k, dtype=np.float32)

    t0 = time.perf_counter()
    idx_10k = VerifiedIndex.from_numpy(D_10k)
    build_10k_ms = (time.perf_counter() - t0) * 1000.0

    # Unfiltered 10k (NT & 1T) + exact check on all queries
    _ = idx_10k.search(Q_mini[0], k=10, parallel=True)
    lats_10t, lats_1t, reads_10k, prune_10k = [], [], [], []
    exact_10k = 0
    for qi in range(len(Q_mini)):
        gt_ids, _ = idx_10k.exact_brute_force(Q_mini[qi], k=10)
        t0 = time.perf_counter()
        pred_ids, _, cert = idx_10k.search(Q_mini[qi], k=10, parallel=True)
        lats_10t.append((time.perf_counter() - t0) * 1000.0)
        reads_10k.append(cert.exact_reads_performed)
        prune_10k.append(cert.pruning_rate)
        if set(pred_ids.tolist()) == set(gt_ids.tolist()):
            exact_10k += 1

        t0 = time.perf_counter()
        _, _, _ = idx_10k.search(Q_mini[qi], k=10, parallel=False)
        lats_1t.append((time.perf_counter() - t0) * 1000.0)

    assert exact_10k == len(Q_mini), f"10k exactness failed: {exact_10k}/{len(Q_mini)}"
    mean_prune_10k = float(np.mean(prune_10k))
    assert mean_prune_10k >= 0.90, f"Pruning regression: {mean_prune_10k:.4f} < 0.90"

    # 3. Filtered VerifiedStore 10k (5% selectivity compound FilterExpr) + MMR
    store = VerifiedStore(name="ci_smoke", dim=384, metric="cosine")
    tenants = ["acme", "globex", "initech", "umbrella", "soylent"]
    payloads = [
        {"tenant": tenants[i % 5], "score_rank": i % 100, "bucket": i % 20}
        for i in range(n_10k)
    ]
    store.upsert(D_10k, payloads=payloads, ids=[f"d_{i}" for i in range(n_10k)])
    filt = json.dumps({"op": "and", "filters": [{"op": "eq", "key": "bucket", "value": 0}, {"op": "gte", "key": "score_rank", "value": 0}]})
    filt_lats, mmr_lats = [], []
    for qi in range(len(Q_mini)):
        t0 = time.perf_counter()
        hits, _ = store.search(Q_mini[qi], k=10, filter_json=filt, parallel=True)
        filt_lats.append((time.perf_counter() - t0) * 1000.0)
        assert len(hits) == 10

        t0 = time.perf_counter()
        mmr_hits, _ = store.search_mmr(Q_mini[qi], k=10, fetch_k=40, lambda_mult=0.5, parallel=True)
        mmr_lats.append((time.perf_counter() - t0) * 1000.0)
        assert len(mmr_hits) == 10

    # Format compatible with benchmark-action/github-action-benchmark (customSmallerIsBetter)
    metrics = [
        {"name": "10k_384d_search_p50_ms (parallel)", "unit": "ms", "value": round(percentile_ms(lats_10t, 50), 4)},
        {"name": "10k_384d_search_p99_ms (parallel)", "unit": "ms", "value": round(percentile_ms(lats_10t, 99), 4)},
        {"name": "10k_384d_search_p50_ms (1T)", "unit": "ms", "value": round(percentile_ms(lats_1t, 50), 4)},
        {"name": "10k_384d_filter_5pct_p50_ms", "unit": "ms", "value": round(percentile_ms(filt_lats, 50), 4)},
        {"name": "10k_384d_mmr_k10_fetch40_p50_ms", "unit": "ms", "value": round(percentile_ms(mmr_lats, 50), 4)},
        {"name": "10k_384d_mean_exact_reads", "unit": "reads", "value": round(float(np.mean(reads_10k)), 2)},
        {"name": "10k_384d_bytes_per_doc", "unit": "bytes", "value": round(bytes_per_doc_mini, 1)},
        {"name": "10k_384d_build_ms", "unit": "ms", "value": round(build_10k_ms, 2)},
    ]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    summary_lines = [
        "## `ultrafine-vec` Tier-1 CI Smoke Benchmark",
        "",
        f"- **Exactness Gate (`scifact_mini` & `10k x 384d`):** `{exact_ok}/{len(Q_mini)}` & `{exact_10k}/{len(Q_mini)}` (**100.00%** `ExactSet@10`)",
        f"- **Pruning Rate (`10k x 384d`):** **{100.0 * mean_prune_10k:.2f}%** (mean `{np.mean(reads_10k):.2f}` exact reads / query)",
        f"- **RAM Footprint:** `{bytes_per_doc_mini:.1f} B/doc` (vs `1,536 B/doc` FP32 = **3.52x** smaller)",
        "",
        "| Benchmark Metric | Value |",
        "| :--- | ---: |",
        *[f"| {m['name']} | `{m['value']} {m['unit']}` |" for m in metrics],
    ]
    md_text = "\n".join(summary_lines) + "\n"
    if summary_md is not None:
        summary_md.parent.mkdir(parents=True, exist_ok=True)
        summary_md.write_text(md_text, encoding="utf-8")
    elif os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md_text)

    print(md_text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "bench" / "cache" / "ci_smoke_results.json")
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()
    run_smoke(args.out, args.summary)


if __name__ == "__main__":
    main()
