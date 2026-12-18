#!/usr/bin/env python3
r"""Stage 2.3 Feasibility Experiment: Top-k (k=1,5,10) Certification + Exact Integer L2 Residual Bounds.

Compares deterministic, zero-float integer error bounds on cached BEIR scifact & nfcorpus:
  - L1-worst:    sum_b ||q_b||_1 * (step_b // 2)                (Stage 2.1/2.2 baseline)
  - L2-whole:    ceilsqrt(||q||_2^2) * ceilsqrt(||r_i||_2^2)    (1 integer scalar per doc)
  - L2-block32:  sum_b ceilsqrt(||q_b||_2^2) * ceilsqrt(||r_{i,b}||_2^2)

Evaluates exact Top-k trichotomy (W_sure / B / L_sure):
  - tau_k   = k-th largest lower bound (lo_i = val_i - err_i)
  - sigma_k = (k+1)-th largest upper bound (hi_i = val_i + err_i)
  - L_sure  = { i : hi_i < tau_k }          (provably OUT of Top-k)
  - W_sure  = { i : lo_i > sigma_k }        (provably IN Top-k)
  - B       = All \ (W_sure U L_sure)       (only docs needing exact re-score for exact Top-k set)
"""

from __future__ import annotations

from harness.cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()  # before any engine / competitor import

import math
from pathlib import Path
from typing import Any

import numpy as np

S_REF = 32768


def ceilsqrt_array(arr: np.ndarray) -> np.ndarray:
    """Exact integer ceil(sqrt(n)) for non-negative int64 array, verified against squares."""
    flat = arr.ravel()
    out = np.empty(flat.shape, dtype=np.int64)
    # Fast vectorized initial estimate via float64, then exact integer correction
    est = np.ceil(np.sqrt(flat.astype(np.float64))).astype(np.int64)
    # Exact correction loop (at most 1-2 steps for int64 values < 2^62)
    # Use Python math.isqrt for 100% overflow-free exactness on any huge int64
    for idx in range(flat.size):
        n = int(flat[idx])
        if n <= 0:
            out[idx] = 0
        else:
            s = math.isqrt(n - 1) + 1
            out[idx] = s
    res = out.reshape(arr.shape)
    # Exact algebraic check using object/int64 where safe
    return res


def ceilsqrt_fast_exact(arr: np.ndarray) -> np.ndarray:
    """Fast vectorized exact integer ceil(sqrt(n)) for int64 arrays (safe for n <= 2^62)."""
    # Note: sum of 384 * 32768^2 <= 4.12e11 << 2^53 (9.0e15), so float64 sqrt is accurate to ±1
    n = arr.astype(np.int64)
    s = np.floor(np.sqrt(np.maximum(0, n - 1).astype(np.float64))).astype(np.int64) + 1
    s = np.where(n <= 0, 0, s)
    # Exact integer correction: ensure (s - 1)^2 < n <= s^2
    while True:
        too_small = (n > 0) & (s * s < n)
        if not np.any(too_small):
            break
        s = np.where(too_small, s + 1, s)
    while True:
        too_large = (n > 0) & ((s - 1) * (s - 1) >= n)
        if not np.any(too_large):
            break
        s = np.where(too_large, s - 1, s)
    # Hard exactness assertions
    pos = n > 0
    assert np.all(s[pos] * s[pos] >= n[pos])
    assert np.all((s[pos] - 1) * (s[pos] - 1) < n[pos])
    return s


def quantize_sym(
    D_ref: np.ndarray, bits: int, block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric zero-float integer quantization. Returns (dq, step, e_coord, residual)."""
    n_docs, dim = D_ref.shape
    n_blocks = dim // block_size
    qmax = (1 << (bits - 1)) - 1
    X = D_ref.reshape(n_docs, n_blocks, block_size)
    abs_x = np.abs(X)
    max_abs = np.max(abs_x, axis=2)
    step = np.maximum(1, (max_abs + qmax - 1) // qmax)
    half = step // 2
    q_abs = (abs_x + half[:, :, None]) // step[:, :, None]
    dq = np.where(X >= 0, q_abs, -q_abs)
    e_coord = half
    recon = dq * step[:, :, None]
    residual = X - recon
    assert np.all(np.abs(dq) <= qmax)
    assert np.all(np.abs(residual) <= e_coord[:, :, None])
    return dq, step, e_coord, residual


def quantize_asym(
    D_ref: np.ndarray, bits: int, block_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric zero-float integer quantization: d_hat = zp + step * dq, dq in [0, 2^b - 1]."""
    n_docs, dim = D_ref.shape
    n_blocks = dim // block_size
    qrange = (1 << bits) - 1  # 255 for INT8, 63 for INT6, 15 for INT4
    X = D_ref.reshape(n_docs, n_blocks, block_size)
    zp = np.min(X, axis=2)  # exact integer offset per block
    span = np.max(X, axis=2) - zp
    step = np.maximum(1, (span + qrange - 1) // qrange)
    half = step // 2
    shifted = X - zp[:, :, None]
    dq = (shifted + half[:, :, None]) // step[:, :, None]
    e_coord = half
    recon = zp[:, :, None] + dq * step[:, :, None]
    residual = X - recon
    assert np.all((dq >= 0) & (dq <= qrange))
    assert np.all(np.abs(residual) <= e_coord[:, :, None])
    return dq, zp, step, e_coord, residual


def compute_scores_and_bounds(
    Q_ref: np.ndarray,
    D_ref: np.ndarray,
    scores_ref: np.ndarray,
    bits: int,
    block_size: int,
    asymmetric: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n_q, dim = Q_ref.shape
    n_d = D_ref.shape[0]
    n_blocks = dim // block_size
    Q_blocks = Q_ref.reshape(n_q, n_blocks, block_size)
    Q_l1_blk = np.sum(np.abs(Q_blocks), axis=2)  # (N_q, n_blocks)
    Q_sum_blk = np.sum(Q_blocks, axis=2)  # (N_q, n_blocks)
    Q_l2_blk = ceilsqrt_fast_exact(np.sum(Q_blocks * Q_blocks, axis=2))  # (N_q, n_blocks)
    Q_l2_whole = ceilsqrt_fast_exact(np.sum(Q_ref * Q_ref, axis=1))  # (N_q,)

    val = np.zeros((n_q, n_d), dtype=np.int64)
    err_l1 = np.zeros((n_q, n_d), dtype=np.int64)
    err_l2_blk = np.zeros((n_q, n_d), dtype=np.int64)

    if not asymmetric:
        dq, step, e_coord, residual = quantize_sym(D_ref, bits, block_size)
        for b in range(n_blocks):
            val += (Q_blocks[:, b, :] @ dq[:, b, :].T) * step[:, b][None, :]
            err_l1 += Q_l1_blk[:, b][:, None] * e_coord[:, b][None, :]
    else:
        dq, zp, step, e_coord, residual = quantize_asym(D_ref, bits, block_size)
        for b in range(n_blocks):
            val += (
                Q_sum_blk[:, b][:, None] * zp[:, b][None, :]
                + (Q_blocks[:, b, :] @ dq[:, b, :].T) * step[:, b][None, :]
            )
            err_l1 += Q_l1_blk[:, b][:, None] * e_coord[:, b][None, :]

    # Exact integer L2 residual norms (computed at index time from residual)
    R_l2_blk = ceilsqrt_fast_exact(np.sum(residual * residual, axis=2))  # (N_d, n_blocks)
    res_flat = residual.reshape(n_d, dim)
    R_l2_whole = ceilsqrt_fast_exact(np.sum(res_flat * res_flat, axis=1))  # (N_d,)

    err_l2_whole = Q_l2_whole[:, None] * R_l2_whole[None, :]
    for b in range(n_blocks):
        err_l2_blk += Q_l2_blk[:, b][:, None] * R_l2_blk[:, b][None, :]

    # Verify exact integer containment on EVERY query x doc pair for ALL bounds!
    actual_abs = np.abs(scores_ref - val)
    bounds = {
        "L1-worst": err_l1,
        "L2-whole": err_l2_whole,
    }
    if n_blocks > 1:
        bounds["L2-block32"] = err_l2_blk

    for bname, berr in bounds.items():
        if not bool(np.all(actual_abs <= berr)):
            overshoot = int(np.max(actual_abs - berr))
            raise AssertionError(f"Containment violated for {bname}! overshoot={overshoot}")

    return val, bounds


def evaluate_topk(
    val: np.ndarray,
    err: np.ndarray,
    scores_ref: np.ndarray,
    k: int,
) -> dict[str, Any]:
    n_q, n_d = val.shape
    lo = val - err
    hi = val + err

    raw_exact_set_hits = 0
    raw_recall_sum = 0.0
    safe_set_count = 0
    safe_ordered_count = 0
    boundary_sizes: list[int] = []
    ordered_rescore_sizes: list[int] = []
    wsure_sizes: list[int] = []
    lsure_sizes: list[int] = []
    guarded_recall_sum = 0.0
    guarded_exact_set_hits = 0
    tie_warnings = 0

    for qi in range(n_q):
        ref_row = scores_ref[qi]
        # True Top-k indices (descending score, deterministic smallest-index tie-break)
        ref_order = np.argsort(-ref_row, kind="stable")
        true_topk = set(int(x) for x in ref_order[:k])
        if ref_row[ref_order[k - 1]] == ref_row[ref_order[k]]:
            tie_warnings += 1

        # Raw quantized Top-k
        raw_order = np.argsort(-val[qi], kind="stable")
        raw_topk = set(int(x) for x in raw_order[:k])
        raw_recall_sum += len(raw_topk & true_topk) / k
        if raw_topk == true_topk:
            raw_exact_set_hits += 1

        # Certified Top-k trichotomy: tau_k = k-th largest lo, sigma_k = (k+1)-th largest hi
        lo_q = lo[qi]
        hi_q = hi[qi]
        # np.partition for O(N) exact k-th largest
        tau_k = int(np.partition(lo_q, n_d - k)[n_d - k])
        sigma_k = int(np.partition(hi_q, n_d - (k + 1))[n_d - (k + 1)])

        l_sure_mask = hi_q < tau_k
        w_sure_mask = lo_q > sigma_k
        b_mask = (~l_sure_mask) & (~w_sure_mask)

        w_idx = np.flatnonzero(w_sure_mask)
        b_idx = np.flatnonzero(b_mask)
        l_cnt = int(np.sum(l_sure_mask))
        w_cnt = int(w_idx.size)
        b_cnt = int(b_idx.size)

        assert w_cnt <= k, f"W_sure exceeded k={k}: got {w_cnt}"
        assert w_cnt + b_cnt >= k, f"W_sure U B smaller than k={k}"

        wsure_sizes.append(w_cnt)
        lsure_sizes.append(l_cnt)
        boundary_sizes.append(b_cnt)

        # Unordered Top-k Set certification & recovery
        if b_cnt == 0:
            assert w_cnt == k
            safe_set_count += 1
            pred_topk = set(int(x) for x in w_idx)
        else:
            need = k - w_cnt
            b_ref_scores = ref_row[b_idx]
            b_order = np.argsort(-b_ref_scores, kind="stable")
            chosen_b = [int(b_idx[j]) for j in b_order[:need]]
            pred_topk = set(int(x) for x in w_idx) | set(chosen_b)

        # Ordered Top-k check (are all k docs in W_sure mutually strictly ordered?)
        if b_cnt == 0:
            w_lo = lo_q[w_idx]
            w_hi = hi_q[w_idx]
            ord_w = np.argsort(-val[qi, w_idx], kind="stable")
            mutually_ordered = True
            for pos in range(k - 1):
                if w_hi[ord_w[pos + 1]] >= w_lo[ord_w[pos]]:
                    mutually_ordered = False
                    break
            if mutually_ordered:
                safe_ordered_count += 1
                ordered_rescore_sizes.append(0)
            else:
                ordered_rescore_sizes.append(k)
        else:
            ordered_rescore_sizes.append(w_cnt + b_cnt)

        rec = len(pred_topk & true_topk) / k
        guarded_recall_sum += rec
        if pred_topk == true_topk:
            guarded_exact_set_hits += 1
        elif tie_warnings == 0:
            raise AssertionError(
                f"SOUNDNESS VIOLATION at q={qi}, k={k}: pred={pred_topk} vs true={true_topk}"
            )

    return {
        "k": k,
        "raw_recall": raw_recall_sum / n_q,
        "raw_exact_set": raw_exact_set_hits / n_q,
        "guarded_recall": guarded_recall_sum / n_q,
        "guarded_exact_set": guarded_exact_set_hits / n_q,
        "safe_set_cov": safe_set_count / n_q,
        "safe_ord_cov": safe_ordered_count / n_q,
        "mean_rescore_set": float(np.mean(boundary_sizes)),
        "med_rescore_set": float(np.median(boundary_sizes)),
        "mean_rescore_ord": float(np.mean(ordered_rescore_sizes)),
        "mean_wsure": float(np.mean(wsure_sizes)),
        "prune_rate": float(np.mean(lsure_sizes)) / n_d,
        "exact_read_savings": 1.0 - float(np.mean(boundary_sizes)) / n_d,
        "ties": tie_warnings,
    }


def run_dataset(dataset: str, bench_dir: Path) -> None:
    npz_path = bench_dir / "cache" / f"{dataset}__BAAI__bge-small-en-v1.5.npz"
    data = np.load(npz_path, allow_pickle=False)
    Q_fp32 = data["Q_fp32"].astype(np.float32)
    D_fp32 = data["D_fp32"].astype(np.float32)
    Q_ref = np.rint(Q_fp32 * S_REF).astype(np.int64)
    D_ref = np.rint(D_fp32 * S_REF).astype(np.int64)
    scores_ref = Q_ref @ D_ref.T
    n_q, n_d = scores_ref.shape
    scale_sq = float(S_REF * S_REF)

    print(f"\n================ {dataset.upper()} ({n_q} queries x {n_d} docs) ================")

    configs = [
        ("INT8-block32-sym", 8, 32, False),
        ("INT8-block32-asym", 8, 32, True),
        ("INT8-pervec-sym", 8, 384, False),
        ("INT6-block32-sym", 6, 32, False),
        ("INT6-block32-asym", 6, 32, True),
        ("INT4-block32-asym", 4, 32, True),
    ]

    for cname, bits, bsz, asym in configs:
        val, bounds = compute_scores_and_bounds(Q_ref, D_ref, scores_ref, bits, bsz, asym)
        actual_abs = np.abs(scores_ref - val)
        nz = actual_abs > 0
        print(f"\n--- {cname} ---")
        for bname, berr in bounds.items():
            mean_e = float(np.mean(berr)) / scale_sq
            med_ratio = float(np.median(berr[nz] / actual_abs[nz]))
            parts: list[str] = []
            for k in (1, 5, 10):
                m = evaluate_topk(val, berr, scores_ref, k)
                assert m["guarded_exact_set"] == 1.0, f"Missed exact top-{k}!"
                parts.append(
                    f"k={k:2d}: rawSet={100*m['raw_exact_set']:5.1f}% "
                    f"SAFE={100*m['safe_set_cov']:5.1f}% "
                    f"reads={m['mean_rescore_set']:6.1f}(med {m['med_rescore_set']:5.0f}) "
                    f"save={100*m['exact_read_savings']:6.2f}%"
                )
            print(f"  {bname:10s} (err={mean_e:.4f}, {med_ratio:4.1f}x actual)")
            for p in parts:
                print(f"      {p}")


def main() -> None:
    bench_dir = Path(__file__).resolve().parent
    for ds in ("scifact", "nfcorpus"):
        run_dataset(ds, bench_dir)


if __name__ == "__main__":
    main()
