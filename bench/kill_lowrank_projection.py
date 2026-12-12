"""Kill test (roadmap step 9): low-rank projection + certified residual, two modes.

Identity (exact for any B; here B = U_k^T orthonormal, c = 1, so M = I):
    q.d = (Bq).(Bd) + e_q.e_d,   e_x = x - B^T B x,   |e_q.e_d| <= |e_q|.|e_d|

Mode A, prefix-only: scan only the k projected coordinates (INT8 block-32 quantized, with
    their own residual radius) and bound the tail by |e_q|.|e_d|. RAM scanned per doc ~ k bytes.
Mode B, low-rank removal + quantized residual: keep Bd exact (k int32 per doc) and quantize
    the full-dim residual e_d to INT4/INT8 block-32; radius |e_q|.|r| with r = e_d - quant(e_d).
    k = 1 with the mean instead of an eigenvector reproduces two-sided centering.

A survivor is a doc whose upper bound reaches the k-th best lower bound (exact INT16 re-reads).
Float64 sim with orthonormal PCA; an integer B in the engine is slightly looser (exact, larger e).

Usage (repo root):
  python bench/kill_lowrank_projection.py arxiv768_100k dbpedia1536_100k \
      scifact__BAAI__bge-small-en-v1.5
"""

from __future__ import annotations

import sys

import numpy as np

S_REF = 32767
K = 10
N_QUERIES = 100


def unit_int16(x: np.ndarray) -> np.ndarray:
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.round(np.clip(x, -1, 1) * S_REF)


def quant(x: np.ndarray, bits: int, qb: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Block-`qb` asymmetric min/max quantization; returns (dequantized, |residual| per row)."""
    n, d = x.shape
    pad = (-d) % qb
    xp = np.pad(x, ((0, 0), (0, pad)))
    xb = xp.reshape(n, -1, qb)
    lo = xb.min(2, keepdims=True)
    step = np.maximum((xb.max(2, keepdims=True) - lo) / (2**bits - 1), 1e-12)
    dq = (np.round((xb - lo) / step) * step + lo).reshape(n, -1)[:, :d]
    return dq, np.linalg.norm(x - dq, axis=1)


def survivors(est: np.ndarray, rad: np.ndarray) -> float:
    lb, ub = est - rad, est + rad
    tau = -np.partition(-lb, K - 1, axis=1)[:, K - 1 : K]
    return float((ub >= tau).sum(1).mean())


def code_bytes(d: int, bits: int) -> float:
    return d * bits / 8 + -(-d // 32) * 4  # codes + (zero-point, step) per block


def main() -> None:
    for name in sys.argv[1:]:
        z = np.load(f"bench/cache/{name}.npz")
        D = unit_int16(z["D_fp32"].astype(np.float64))
        Q = unit_int16(z["Q_fp32"][:N_QUERIES].astype(np.float64))
        n, d = D.shape
        qn = np.linalg.norm(Q, axis=1)[:, None]
        # Uncentered second-moment PCA (the mean direction is captured by the top components).
        sample = D[np.random.default_rng(0).choice(n, min(n, 20000), replace=False)]
        _, _, vt = np.linalg.svd(sample, full_matrices=False)
        print(f"{name}: n={n} d={d}")

        for bits in (8, 4):
            dq, r = quant(D, bits)
            s = survivors(Q @ dq.T, qn * r[None, :])
            print(f"  plain INT{bits}            survivors {s:8.0f}   B/doc {code_bytes(d, bits):7.0f}")

        print("  -- mode A: prefix-only (INT8 prefix, tail bounded by |e_q||e_d|)")
        for k in (64, 128, 256):
            if k >= d:
                continue
            B = vt[:k]
            pd, pq = D @ B.T, Q @ B.T
            ed = np.linalg.norm(D - pd @ B, axis=1)
            eq = np.linalg.norm(Q - pq @ B, axis=1)
            dqp, rp = quant(pd, 8)
            est = pq @ dqp.T
            rad = np.linalg.norm(pq, axis=1)[:, None] * rp[None, :] + eq[:, None] * ed[None, :]
            energy = 1 - (ed**2).sum() / (D**2).sum()
            print(
                f"  k={k:<4} energy {energy:5.3f}    survivors {survivors(est, rad):8.0f}"
                f"   B/doc {code_bytes(k, 8) + 4:7.0f}"
            )

        print("  -- mode B: low-rank removal (exact Bd) + quantized full-dim residual")
        mu = np.round(D.mean(0))
        bases = [("mean", (mu / np.linalg.norm(mu))[None, :])] + [
            (str(k), vt[:k]) for k in (1, 8, 16)
        ]
        for label, B in bases:
            pd, pq = D @ B.T, Q @ B.T
            Ed, Eq = D - pd @ B, Q - pq @ B
            eqn = np.linalg.norm(Eq, axis=1)[:, None]
            for bits in (8, 4):
                dqe, r = quant(Ed, bits)
                est = pq @ pd.T + Eq @ dqe.T
                s = survivors(est, eqn * r[None, :])
                extra = 4 * B.shape[0]
                print(
                    f"  k={label:<4} INT{bits}            survivors {s:8.0f}"
                    f"   B/doc {code_bytes(d, bits) + extra:7.0f}"
                )


if __name__ == "__main__":
    main()
