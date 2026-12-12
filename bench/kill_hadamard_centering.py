"""Kill test (roadmap step 9): which transforms shrink exact-top-k survivors for INT4/INT8?

A survivor is a doc whose certified upper bound reaches the k-th best certified lower bound,
i.e. a doc the engine must re-read from the INT16 mmap. Simulates the engine's block-32
asymmetric codes and the whole-vector Cauchy-Schwarz bound |q.r| <= |q|.|r| (float64 sim;
survivor counts include the top-k themselves, so small counts are pessimistic).

Variants:
  plain          q.d ~ q.dq                                   radius |q|.|r|
  hadamard       block-diagonal sign-flipped Walsh-Hadamard rotation before quantization
  one-sided      quantize d - mu:  q.d = q.(d - mu) + q.mu    radius |q|.|r'|
  two-sided      q.r' = (q - mu).r' + mu.r'  (mu.r' stored exactly per doc)
                                                              radius |q - mu|.|r'|
  optimal        same with per-query lambda* = q.mu / |mu|^2  radius |q - lambda* mu|.|r'|

Result (Dec 2026, 100 queries, k=10): Hadamard <= 1.6x and ~1.0x on arxiv/dbpedia (parked);
two-sided centering takes arxiv INT4 from 50,213 to 644 survivors. See DECISIONS.md D-016 / D-017.

Usage (repo root):
  python bench/kill_hadamard_centering.py arxiv768_100k dbpedia1536_100k \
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


def hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def rotate(x: np.ndarray, block: int, signs: np.ndarray) -> np.ndarray:
    """Block-diagonal H_block . diag(signs), orthonormal scaling (bounds identical to integer H)."""
    h = hadamard(block) / np.sqrt(block)
    xs = x * signs
    return np.concatenate(
        [xs[:, i : i + block] @ h.T for i in range(0, x.shape[1], block)], axis=1
    )


def quant(x: np.ndarray, bits: int, qb: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Block-`qb` asymmetric min/max quantization; returns (dequantized, |residual| per doc)."""
    levels = 2**bits - 1
    n, d = x.shape
    xb = x.reshape(n, d // qb, qb)
    lo = xb.min(2, keepdims=True)
    step = np.maximum((xb.max(2, keepdims=True) - lo) / levels, 1e-12)
    dq = (np.round((xb - lo) / step) * step + lo).reshape(n, d)
    return dq, np.linalg.norm(x - dq, axis=1)


def survivors(est: np.ndarray, rad: np.ndarray) -> float:
    lb, ub = est - rad, est + rad
    tau = -np.partition(-lb, K - 1, axis=1)[:, K - 1 : K]
    return float((ub >= tau).sum(1).mean())


def run(D: np.ndarray, Q: np.ndarray, bits: int, mode: str, block: int = 0) -> float:
    if mode in ("plain", "hadamard"):
        if mode == "hadamard":
            signs = np.where(np.random.default_rng(0).random(D.shape[1]) < 0.5, -1.0, 1.0)
            D, Q = rotate(D, block, signs), rotate(Q, block, signs)
        dq, r = quant(D, bits)
        return survivors(Q @ dq.T, np.linalg.norm(Q, axis=1)[:, None] * r[None, :])
    mu = np.round(D.mean(0))  # integer mean vector
    dq, r = quant(D - mu, bits)
    mu_r = (D - mu - dq) @ mu  # exact per-doc scalar mu . r'
    lam = {
        "one-sided": np.zeros(len(Q)),
        "two-sided": np.ones(len(Q)),
        "optimal": (Q @ mu) / (mu @ mu),
    }[mode]
    est = Q @ dq.T + lam[:, None] * mu_r[None, :]
    qn = np.linalg.norm(Q - lam[:, None] * mu[None, :], axis=1)
    return survivors(est, qn[:, None] * r[None, :])


def main() -> None:
    for name in sys.argv[1:]:
        z = np.load(f"bench/cache/{name}.npz")
        D = unit_int16(z["D_fp32"].astype(np.float64))
        Q = unit_int16(z["Q_fp32"][:N_QUERIES].astype(np.float64))
        d = D.shape[1]
        mu = D.mean(0)
        print(
            f"{name}: n={len(D)} d={d} max|x|/rms={np.abs(D).max() / np.sqrt((D**2).mean()):.1f}"
            f" |mean|/|x|={np.linalg.norm(mu) / S_REF:.3f}"
        )
        block = max(b for b in (128, 256, 512) if d % b == 0)
        for bits in (8, 4):
            base = None
            for mode in ("plain", "hadamard", "one-sided", "two-sided", "optimal"):
                s = run(D, Q, bits, mode, block)
                base = base or s
                tag = f"hadamard{block}" if mode == "hadamard" else mode
                print(f"  INT{bits} {tag:<12} survivors {s:8.0f}  vs plain {base / s:5.1f}x")


if __name__ == "__main__":
    main()
