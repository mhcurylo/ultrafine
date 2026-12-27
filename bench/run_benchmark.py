#!/usr/bin/env python3
"""Top-1 certification of quantized BEIR retrieval by the compiled Lean `ultrafine-guard`, without the
Rust engine: how often quantization changes the best document, and how often the Fishburn interval
order and the uniform semiorder can prove that it did not.

Protocol:
  1. Load cached L2-normalized FP32 embeddings (BAAI/bge-small-en-v1.5) for BEIR scifact / nfcorpus.
  2. Construct high-resolution INT16 fixed-point reference (S_ref = 32768) in exact int64 arithmetic.
  3. Quantize document embeddings with zero-float symmetric integer quantization for
     b in {8, 6, 4} x block_size in {384 (pervec), 32 (block32)}, asserting exact coordinate
     containment |D_ref - dq * step| <= step // 2 everywhere.
  4. Cross-check 20 queries x 200 docs per config bit-for-bit against Lean's
     `ultrafine-guard --mode dot-blockwise --emit-scores`.
  5. Sweep all queries x all corpus docs through `ultrafine-guard --mode scores`
     (Heterogeneous Fishburn Interval Order) and `--mode scores --uniform` (Uniform Semiorder).
  6. Emit structured JSON metrics and human-readable Markdown summary.
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


S_REF = 32768

CONFIGS = [
    ("INT8-block32", 8, 32),
    ("INT8-pervec", 8, 384),
    ("INT6-block32", 6, 32),
    ("INT6-pervec", 6, 384),
    ("INT4-block32", 4, 32),
    ("INT4-pervec", 4, 384),
]


@dataclass
class ModeMetrics:
    config: str
    bits: int
    block_size: int
    order_mode: str  # "fishburn" or "uniform"
    n_queries: int
    n_docs: int
    raw_flips_vs_ref: int
    raw_flip_rate_vs_ref: float
    raw_flips_vs_fp32: int
    raw_flip_rate_vs_fp32: float
    false_safe_vs_ref: int
    false_safe_rate_vs_ref: float
    false_safe_vs_fp32: int
    flip_catch_vs_ref: int
    flip_catch_rate_vs_ref: float
    safe_count: int
    safe_coverage: float
    ambig_count: int
    mean_fallback_rescore: float
    median_fallback_rescore: float
    mean_surviving_candidates: float
    mean_pruned_docs: float
    corpus_pruning_rate: float
    fallback_exact_agree_ref: int
    fallback_exact_agree_ref_rate: float
    fallback_exact_agree_fp32: int
    fallback_exact_agree_fp32_rate: float
    raw_qrel_p1: float | None
    fallback_qrel_p1: float | None
    ref_qrel_p1: float | None
    lean_wall_ms_total: float
    lean_wall_ms_per_query: float
    mean_err_norm_fp32: float
    median_err_norm_fp32: float
    median_actual_abs_err_fp32: float
    median_bound_over_actual_ratio: float


def load_qrels(ds_dir: Path) -> dict[str, set[str]] | None:
    qrels_path = ds_dir / "qrels" / "test.tsv"
    if not qrels_path.exists():
        return None
    qrels: dict[str, set[str]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, did, score_s = parts[0], parts[1], parts[2]
            if int(float(score_s)) > 0:
                qrels.setdefault(qid, set()).add(did)
    return qrels


def quantize_docs_exact_int(
    D_ref: np.ndarray, bits: int, block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-float symmetric integer blockwise quantization.

    Returns:
      dq:      int64 array of shape (N_d, n_blocks, block_size), entries in [-qmax, qmax]
      step:    int64 array of shape (N_d, n_blocks), positive integer scale per block
      e_coord: int64 array of shape (N_d, n_blocks), exact coordinate error bound = step // 2
    """
    n_docs, dim = D_ref.shape
    if dim % block_size != 0:
        raise ValueError(f"dim {dim} not divisible by block_size {block_size}")
    n_blocks = dim // block_size
    qmax = (1 << (bits - 1)) - 1

    X = D_ref.reshape(n_docs, n_blocks, block_size)
    abs_x = np.abs(X)
    max_abs = np.max(abs_x, axis=2)  # (N_d, n_blocks)
    step = np.maximum(1, (max_abs + qmax - 1) // qmax)
    half = step // 2
    q_abs = (abs_x + half[:, :, None]) // step[:, :, None]
    dq = np.where(X >= 0, q_abs, -q_abs)
    e_coord = half

    # Strict invariants matching Lean's `ScaledBounded` precondition
    max_dq = int(np.max(np.abs(dq)))
    if max_dq > qmax:
        raise AssertionError(f"Quantized value exceeded qmax={qmax}: got {max_dq}")
    recon_err = np.abs(X - dq * step[:, :, None])
    if not bool(np.all(recon_err <= e_coord[:, :, None])):
        raise AssertionError("Coordinate containment invariant violated!")

    return dq, step, e_coord


def compute_tracked_scores(
    Q_ref: np.ndarray,
    dq: np.ndarray,
    step: np.ndarray,
    e_coord: np.ndarray,
    scores_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact int64 (val, err) matching Lean's sumTracked [trackedDotScaled ...]."""
    n_queries, dim = Q_ref.shape
    n_docs, n_blocks, block_size = dq.shape
    assert dim == n_blocks * block_size

    Q_blocks = Q_ref.reshape(n_queries, n_blocks, block_size)
    Q_l1 = np.sum(np.abs(Q_blocks), axis=2)  # (N_q, n_blocks)

    val = np.zeros((n_queries, n_docs), dtype=np.int64)
    err = np.zeros((n_queries, n_docs), dtype=np.int64)
    for b in range(n_blocks):
        block_dot = Q_blocks[:, b, :] @ dq[:, b, :].T  # exact int64 matmul
        val += block_dot * step[:, b][None, :]
        err += Q_l1[:, b][:, None] * e_coord[:, b][None, :]

    # Verify exact containment across the entire query x corpus matrix
    actual_abs_err = np.abs(scores_ref - val)
    if not bool(np.all(actual_abs_err <= err)):
        worst = int(np.max(actual_abs_err - err))
        raise AssertionError(f"Score containment violated! max overshoot = {worst}")
    return val, err


def serialize_scores_tsv(query_ids: list[str], val: np.ndarray, err: np.ndarray) -> bytes:
    lines: list[str] = []
    for qi, qid in enumerate(query_ids):
        v_row = val[qi].tolist()
        e_row = err[qi].tolist()
        pairs = " ".join(f"{v}:{e}" for v, e in zip(v_row, e_row))
        lines.append(f"{qid}\t{pairs}\n")
    return "".join(lines).encode("utf-8")


def run_ultrafine_scores(
    bin_path: Path, payload: bytes, uniform: bool
) -> tuple[list[dict[str, Any]], float]:
    cmd = [str(bin_path), "--mode", "scores"]
    if uniform:
        cmd.append("--uniform")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, input=payload, capture_output=True, check=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    out_lines = proc.stdout.decode("utf-8").splitlines()
    verdicts: list[dict[str, Any]] = []
    for line in out_lines:
        parts = line.split("\t")
        if len(parts) != 8:
            raise RuntimeError(f"Unexpected verdict line ({len(parts)} cols): {line!r}")
        qid, status, top_idx_s, top_val_s, top_err_s, pruned_s, total_s, fb_csv = parts
        fb = [int(x) for x in fb_csv.split(",")] if fb_csv else []
        verdicts.append(
            {
                "qid": qid,
                "status": status,
                "top_idx": int(top_idx_s),
                "top_val": int(top_val_s),
                "top_err": int(top_err_s),
                "pruned": int(pruned_s),
                "total": int(total_s),
                "fallback": fb,
            }
        )
    return verdicts, dt_ms


def crosscheck_dot_blockwise(
    bin_path: Path,
    Q_ref: np.ndarray,
    dq: np.ndarray,
    step: np.ndarray,
    e_coord: np.ndarray,
    val: np.ndarray,
    err: np.ndarray,
    config_name: str,
    n_q_sub: int = 20,
    n_d_sub: int = 200,
    seed: int = 42,
) -> float:
    """Bit-for-bit cross-check of Python int64 scores against Lean `--mode dot-blockwise`."""
    rng = np.random.default_rng(seed)
    n_q, n_d = val.shape
    q_sel = np.sort(rng.choice(n_q, size=min(n_q_sub, n_q), replace=False))
    d_sel = np.sort(rng.choice(n_d, size=min(n_d_sub, n_d), replace=False))

    lines: list[str] = []
    for local_di, orig_di in enumerate(d_sel):
        blocks_str_parts: list[str] = []
        for b in range(dq.shape[1]):
            s_val = int(step[orig_di, b])
            e_val = int(e_coord[orig_di, b])
            coords_csv = ",".join(str(int(c)) for c in dq[orig_di, b])
            blocks_str_parts.append(f"{s_val}:{e_val}:{coords_csv}")
        lines.append(f"D\t{local_di}\t{';'.join(blocks_str_parts)}\n")

    for local_qi, orig_qi in enumerate(q_sel):
        q_csv = ",".join(str(int(c)) for c in Q_ref[orig_qi])
        lines.append(f"Q\tq{local_qi}\t{q_csv}\n")

    payload = "".join(lines).encode("utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(bin_path), "--mode", "dot-blockwise", "--emit-scores"],
        input=payload,
        capture_output=True,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    out_lines = proc.stdout.decode("utf-8").splitlines()
    if len(out_lines) != 2 * len(q_sel):
        raise AssertionError(
            f"[{config_name}] expected {2 * len(q_sel)} lines from dot-blockwise, got {len(out_lines)}"
        )

    # Compare every (val, err) pair bit-for-bit and compare verdicts against `--mode scores`
    sub_val = val[np.ix_(q_sel, d_sel)]
    sub_err = err[np.ix_(q_sel, d_sel)]
    sub_qids = [f"q{i}" for i in range(len(q_sel))]
    scores_payload = serialize_scores_tsv(sub_qids, sub_val, sub_err)
    scores_verdicts, _ = run_ultrafine_scores(bin_path, scores_payload, uniform=False)

    for local_qi in range(len(q_sel)):
        s_line = out_lines[2 * local_qi]
        v_line = out_lines[2 * local_qi + 1]
        s_parts = s_line.split("\t")
        assert s_parts[0] == "S" and s_parts[1] == f"q{local_qi}"
        lean_pairs = s_parts[2].split(" ")
        assert len(lean_pairs) == len(d_sel)
        for local_di, tok in enumerate(lean_pairs):
            lv_s, le_s = tok.split(":")
            lv, le = int(lv_s), int(le_s)
            pv = int(sub_val[local_qi, local_di])
            pe = int(sub_err[local_qi, local_di])
            if lv != pv or le != pe:
                raise AssertionError(
                    f"[{config_name}] score mismatch at q={local_qi}, d={local_di}: "
                    f"Lean=({lv},{le}) vs Py=({pv},{pe})"
                )

        # Verify verdict matches `--mode scores` identically
        v_parts = v_line.split("\t")
        sv = scores_verdicts[local_qi]
        expected_v_line = (
            f"{sv['qid']}\t{sv['status']}\t{sv['top_idx']}\t{sv['top_val']}\t"
            f"{sv['top_err']}\t{sv['pruned']}\t{sv['total']}\t"
            f"{','.join(str(x) for x in sv['fallback'])}"
        )
        if v_line != expected_v_line:
            raise AssertionError(
                f"[{config_name}] verdict mismatch at q={local_qi}:\n"
                f"  dot-blockwise: {v_line}\n  scores:        {expected_v_line}"
            )

    return dt_ms


def evaluate_verdicts(
    config_name: str,
    bits: int,
    block_size: int,
    order_mode: str,
    verdicts: list[dict[str, Any]],
    lean_wall_ms: float,
    scores_ref: np.ndarray,
    top1_ref: np.ndarray,
    top1_fp32: np.ndarray,
    val: np.ndarray,
    err: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: dict[str, set[str]] | None,
) -> tuple[ModeMetrics, np.ndarray]:
    n_q, n_d = scores_ref.shape
    assert len(verdicts) == n_q

    raw_flips_ref = 0
    raw_flips_fp32 = 0
    false_safe_ref = 0
    false_safe_fp32 = 0
    flip_caught_ref = 0
    safe_count = 0
    ambig_count = 0
    fallback_rescore_sizes: list[int] = []
    surviving_sizes: list[int] = []
    pruned_counts: list[int] = []
    fallback_agree_ref = 0
    fallback_agree_fp32 = 0
    raw_hits = 0
    fallback_hits = 0
    ref_hits = 0
    safe_mask = np.zeros(n_q, dtype=bool)

    for qi, v in enumerate(verdicts):
        status = v["status"]
        pred_top = v["top_idx"]
        true_ref = int(top1_ref[qi])
        true_fp32 = int(top1_fp32[qi])

        is_raw_flip_ref = pred_top != true_ref
        is_raw_flip_fp32 = pred_top != true_fp32
        if is_raw_flip_ref:
            raw_flips_ref += 1
        if is_raw_flip_fp32:
            raw_flips_fp32 += 1

        if status == "SAFE":
            safe_count += 1
            safe_mask[qi] = True
            if is_raw_flip_ref:
                false_safe_ref += 1
            if is_raw_flip_fp32:
                false_safe_fp32 += 1
            fallback_rescore_sizes.append(0)
            surviving_sizes.append(1)
            pruned_counts.append(v["pruned"])
            final_top = pred_top
        elif status == "AMBIG":
            ambig_count += 1
            if is_raw_flip_ref:
                flip_caught_ref += 1
            fb = v["fallback"]
            if true_ref not in fb:
                raise AssertionError(
                    f"[{config_name}/{order_mode}] Pruning soundness violated on q={qi}: "
                    f"true_ref={true_ref} missing from fallback!"
                )
            fallback_rescore_sizes.append(len(fb))
            surviving_sizes.append(len(fb))
            pruned_counts.append(v["pruned"])
            # Exact INT16-ref re-scoring strictly on the verified fallback set
            fb_scores = scores_ref[qi, fb]
            best_local = int(np.argmax(fb_scores))
            final_top = fb[best_local]
        else:
            raise RuntimeError(f"Unexpected status {status} on q={qi}")

        if final_top == true_ref:
            fallback_agree_ref += 1
        if final_top == true_fp32:
            fallback_agree_fp32 += 1

        if qrels is not None:
            rel_docs = qrels.get(query_ids[qi], set())
            if doc_ids[pred_top] in rel_docs:
                raw_hits += 1
            if doc_ids[final_top] in rel_docs:
                fallback_hits += 1
            if doc_ids[true_ref] in rel_docs:
                ref_hits += 1

    # Hard verification assertions matching Lean's proved theorems
    if false_safe_ref != 0:
        raise AssertionError(
            f"[{config_name}/{order_mode}] NON-ZERO FALSE-SAFE RATE vs INT16-ref: {false_safe_ref}!"
        )
    if fallback_agree_ref != n_q:
        raise AssertionError(
            f"[{config_name}/{order_mode}] Selective fallback failed exact recovery: "
            f"{fallback_agree_ref}/{n_q}"
        )

    # Error-bound tightness diagnostics (in FP32 cosine-similarity units: divide by S_REF^2)
    scale_sq = float(S_REF * S_REF)
    eff_err = (
        np.broadcast_to(np.max(err, axis=1, keepdims=True), err.shape)
        if order_mode == "uniform"
        else err
    )
    actual_abs = np.abs(scores_ref - val)
    nz_mask = actual_abs > 0
    if np.any(nz_mask):
        median_ratio = float(np.median(eff_err[nz_mask] / actual_abs[nz_mask]))
    else:
        median_ratio = float("inf")

    metrics = ModeMetrics(
        config=config_name,
        bits=bits,
        block_size=block_size,
        order_mode=order_mode,
        n_queries=n_q,
        n_docs=n_d,
        raw_flips_vs_ref=raw_flips_ref,
        raw_flip_rate_vs_ref=raw_flips_ref / n_q,
        raw_flips_vs_fp32=raw_flips_fp32,
        raw_flip_rate_vs_fp32=raw_flips_fp32 / n_q,
        false_safe_vs_ref=false_safe_ref,
        false_safe_rate_vs_ref=false_safe_ref / n_q,
        false_safe_vs_fp32=false_safe_fp32,
        flip_catch_vs_ref=flip_caught_ref,
        flip_catch_rate_vs_ref=1.0 if raw_flips_ref == 0 else flip_caught_ref / raw_flips_ref,
        safe_count=safe_count,
        safe_coverage=safe_count / n_q,
        ambig_count=ambig_count,
        mean_fallback_rescore=float(np.mean(fallback_rescore_sizes)),
        median_fallback_rescore=float(np.median(fallback_rescore_sizes)),
        mean_surviving_candidates=float(np.mean(surviving_sizes)),
        mean_pruned_docs=float(np.mean(pruned_counts)),
        corpus_pruning_rate=float(np.mean(pruned_counts)) / n_d,
        fallback_exact_agree_ref=fallback_agree_ref,
        fallback_exact_agree_ref_rate=fallback_agree_ref / n_q,
        fallback_exact_agree_fp32=fallback_agree_fp32,
        fallback_exact_agree_fp32_rate=fallback_agree_fp32 / n_q,
        raw_qrel_p1=None if qrels is None else raw_hits / n_q,
        fallback_qrel_p1=None if qrels is None else fallback_hits / n_q,
        ref_qrel_p1=None if qrels is None else ref_hits / n_q,
        lean_wall_ms_total=lean_wall_ms,
        lean_wall_ms_per_query=lean_wall_ms / n_q,
        mean_err_norm_fp32=float(np.mean(eff_err)) / scale_sq,
        median_err_norm_fp32=float(np.median(eff_err)) / scale_sq,
        median_actual_abs_err_fp32=float(np.median(actual_abs)) / scale_sq,
        median_bound_over_actual_ratio=median_ratio,
    )
    return metrics, safe_mask


def run_dataset(dataset: str, model: str, bench_dir: Path, bin_path: Path) -> dict[str, Any]:
    cache_dir = bench_dir / "cache"
    model_slug = model.replace("/", "__")
    npz_path = cache_dir / f"{dataset}__{model_slug}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing cached embeddings: {npz_path}")

    data = np.load(npz_path, allow_pickle=False)
    Q_fp32 = data["Q_fp32"].astype(np.float32)
    D_fp32 = data["D_fp32"].astype(np.float32)
    query_ids = [str(x) for x in data["query_ids"].tolist()]
    doc_ids = [str(x) for x in data["doc_ids"].tolist()]
    qrels = load_qrels(cache_dir / dataset)

    n_q, dim = Q_fp32.shape
    n_d, _ = D_fp32.shape

    # INT16 reference by the library's unit rule: x / ‖x‖ in f64, then round_ties_even(· S_REF)
    def unit_codes(x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64)
        n = np.linalg.norm(x64, axis=1, keepdims=True)
        u = np.divide(x64, n, out=np.zeros_like(x64), where=n > 0)
        return np.rint(np.clip(u, -1.0, 1.0) * S_REF).astype(np.int64)

    Q_ref = unit_codes(Q_fp32)
    D_ref = unit_codes(D_fp32)
    scores_fp32 = Q_fp32 @ D_fp32.T
    scores_ref = Q_ref @ D_ref.T

    top1_fp32 = np.argmax(scores_fp32, axis=1)
    top1_ref = np.argmax(scores_ref, axis=1)
    fp32_vs_ref_agree = int(np.sum(top1_fp32 == top1_ref))

    # Top-1 vs Top-2 score gap diagnostics in FP32 cosine units
    part = np.partition(scores_fp32, -2, axis=1)
    top1_top2_gaps = part[:, -1] - part[:, -2]

    print(f"\n=== Dataset: {dataset} ({n_q} queries x {n_d} docs, dim={dim}, model={model}) ===")
    print(
        f"FP32 vs INT16-ref Top-1 agreement: {fp32_vs_ref_agree}/{n_q} "
        f"({100.0 * fp32_vs_ref_agree / n_q:.2f}%)"
    )
    print(
        f"Top-1 vs Top-2 cosine margin: median={float(np.median(top1_top2_gaps)):.4f}, "
        f"mean={float(np.mean(top1_top2_gaps)):.4f}, "
        f"p25={float(np.percentile(top1_top2_gaps, 25)):.4f}, "
        f"p75={float(np.percentile(top1_top2_gaps, 75)):.4f}"
    )
    print(
        f"Query L1 norm (FP32): mean={float(np.mean(np.sum(np.abs(Q_fp32), axis=1))):.2f}, "
        f"Doc max|x| (FP32): mean={float(np.mean(np.max(np.abs(D_fp32), axis=1))):.4f}"
    )

    all_metrics: list[dict[str, Any]] = []
    crosscheck_ms: dict[str, float] = {}
    fishburn_only_safe: dict[str, int] = {}

    for config_name, bits, block_size in CONFIGS:
        dq, step, e_coord = quantize_docs_exact_int(D_ref, bits, block_size)
        val, err = compute_tracked_scores(Q_ref, dq, step, e_coord, scores_ref)

        # Bit-for-bit Lean dot-blockwise verification on 20 queries x 200 docs
        cc_ms = crosscheck_dot_blockwise(
            bin_path, Q_ref, dq, step, e_coord, val, err, config_name,
            n_q_sub=20, n_d_sub=200, seed=42
        )
        crosscheck_ms[config_name] = cc_ms

        payload = serialize_scores_tsv(query_ids, val, err)
        verdicts_fish, wall_fish = run_ultrafine_scores(bin_path, payload, uniform=False)
        verdicts_uni, wall_uni = run_ultrafine_scores(bin_path, payload, uniform=True)

        m_fish, safe_fish = evaluate_verdicts(
            config_name, bits, block_size, "fishburn", verdicts_fish, wall_fish,
            scores_ref, top1_ref, top1_fp32, val, err, query_ids, doc_ids, qrels
        )
        m_uni, safe_uni = evaluate_verdicts(
            config_name, bits, block_size, "uniform", verdicts_uni, wall_uni,
            scores_ref, top1_ref, top1_fp32, val, err, query_ids, doc_ids, qrels
        )

        # Verify monotonicity: every Uniform-SAFE query must also be Fishburn-SAFE
        if np.any(safe_uni & ~safe_fish):
            raise AssertionError(f"[{config_name}] Uniform certified a query Fishburn didn't!")
        fishburn_only_safe[config_name] = int(np.sum(safe_fish & ~safe_uni))

        all_metrics.append(asdict(m_fish))
        all_metrics.append(asdict(m_uni))

        print(
            f"  [{config_name:12s}] raw_flip={m_fish.raw_flips_vs_ref:3d}/{n_q} "
            f"({100*m_fish.raw_flip_rate_vs_ref:5.2f}%) | "
            f"Fishburn SAFE={100*m_fish.safe_coverage:5.2f}% prune={100*m_fish.corpus_pruning_rate:6.2f}% "
            f"fb={m_fish.mean_fallback_rescore:6.1f} ({m_fish.lean_wall_ms_per_query:.2f} ms/q) | "
            f"Uniform SAFE={100*m_uni.safe_coverage:5.2f}% prune={100*m_uni.corpus_pruning_rate:6.2f}% "
            f"fb={m_uni.mean_fallback_rescore:6.1f} | "
            f"false_safe=0/0 | cc_20x200={cc_ms:.0f}ms OK"
        )

    summary = {
        "dataset": dataset,
        "model": model,
        "n_queries": n_q,
        "n_docs": n_d,
        "dim": dim,
        "s_ref": S_REF,
        "fp32_vs_ref_top1_agree": fp32_vs_ref_agree,
        "fp32_vs_ref_top1_agree_rate": fp32_vs_ref_agree / n_q,
        "top1_top2_gap_median_fp32": float(np.median(top1_top2_gaps)),
        "top1_top2_gap_mean_fp32": float(np.mean(top1_top2_gaps)),
        "top1_top2_gap_p25_fp32": float(np.percentile(top1_top2_gaps, 25)),
        "top1_top2_gap_p75_fp32": float(np.percentile(top1_top2_gaps, 75)),
        "query_l1_mean_fp32": float(np.mean(np.sum(np.abs(Q_fp32), axis=1))),
        "doc_max_abs_mean_fp32": float(np.mean(np.max(np.abs(D_fp32), axis=1))),
        "crosscheck_20x200_ms": crosscheck_ms,
        "fishburn_only_safe_queries": fishburn_only_safe,
        "results": all_metrics,
    }
    out_json = cache_dir / f"{dataset}_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["scifact"])
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent
    bin_path = bench_dir.parent / "lean" / ".lake" / "build" / "bin" / "ultrafine-guard"
    if not bin_path.exists():
        raise FileNotFoundError(f"Compiled ultrafine-guard binary not found at {bin_path}")

    # Quick self-test sanity check before running the benchmark
    subprocess.run([str(bin_path), "--self-test"], check=True)

    for ds in args.datasets:
        run_dataset(ds, args.model, bench_dir, bin_path)


if __name__ == "__main__":
    main()
