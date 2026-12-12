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

Integer mode (`--integer`): B = round(S * U_k) as integers, c = round(tr(B B^T) / k), all
per-doc quantities exact integers as the engine would store them:
    u_d = B d (i32), e_d = c d - B^T u_d (exact), e_d' = round(e_d / c) (INT16 range),
    dq = INT4 block-32 of e_d' with integer zero-point / step, R = e_d - c dq (exact remainder),
    query: u_q = B q, w = 2c u_q - M u_q (i128), e_q exact, e_q' = round(e_q / c), s = e_q - c e_q'.
    c^2 (q.d) = w.u_d + c^2 e_q'.dq + c s.dq + e_q.R
    estimate = w.u_d + c^2 e_q'.dq,  radius = |e_q| |R| + c |s| |dq|
Bytes/doc = INT4 codes + 4 B per block (i16 zero-point, u16 step) + 4k (u_d) + 8 (|R|) + 8 (|dq|).
A bigint spot check asserts |c^2 q.d - estimate| <= radius exactly on sampled pairs.

Usage (repo root):
  python bench/kill_lowrank_projection.py arxiv768_100k dbpedia1536_100k \
      scifact__BAAI__bge-small-en-v1.5
  python bench/kill_lowrank_projection.py --integer arxiv768_100k arxiv768_1m dbpedia1536_100k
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


CHUNK = 50_000


def unit_int16_chunked(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=np.int16)
    for i in range(0, len(x), CHUNK):
        out[i : i + CHUNK] = unit_int16(x[i : i + CHUNK].astype(np.float64))
    return out


def exact_mat_b(u: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact int64 u @ B for |u| < 2^40, |B| < 2^15 (float64 halves, each sum < 2^53)."""
    hi, lo = np.divmod(u, 1 << 24)
    bf = B.astype(np.float64)
    return (hi.astype(np.float64) @ bf).astype(np.int64) * (1 << 24) + (
        lo.astype(np.float64) @ bf
    ).astype(np.int64)


def round_div(x: np.ndarray, c: int) -> np.ndarray:
    return np.floor_divide(x + c // 2, c)


def quant_int(x: np.ndarray, bits: int, qb: int = 32) -> tuple[np.ndarray, int, int]:
    """Integer block quantization: zero-point = block min, step = ceil(range / levels)."""
    n, d = x.shape
    xb = x.reshape(n, d // qb, qb)
    lo = xb.min(2, keepdims=True)
    step = np.maximum(-(-(xb.max(2, keepdims=True) - lo) // (2**bits - 1)), 1)
    code = np.clip(np.floor_divide(2 * (xb - lo) + step, 2 * step), 0, 2**bits - 1)  # round half up
    dq = (lo + code * step).reshape(n, d)
    return dq, int(np.abs(lo).max()), int(step.max())


def bits(v: float) -> int:
    return int(np.ceil(np.log2(max(abs(v), 1) + 1)))


def integer_mode(name: str) -> None:
    z = np.load(f"bench/cache/{name}.npz")
    D = unit_int16_chunked(z["D_fp32"])
    Q = unit_int16(z["Q_fp32"][:N_QUERIES].astype(np.float64)).astype(np.int64)
    n, d = D.shape
    rng = np.random.default_rng(0)
    sample = D[rng.choice(n, min(n, 20000), replace=False)].astype(np.float64)
    _, _, vt = np.linalg.svd(sample, full_matrices=False)
    print(f"{name}: n={n} d={d}  (integer B, INT4 residual)")
    configs = [(8, 1 << 12), (16, 1 << 6), (16, 1 << 7), (16, 1 << 8), (16, 1 << 12), (16, 1 << 15)]
    for k, S in configs:
        U = vt[:k]
        B = np.round(U * S).astype(np.int64)
        M = B @ B.T
        c = int(round(np.trace(M) / k))
        uq = Q @ B.T
        eq = c * Q - exact_mat_b(uq, B)
        eqp = round_div(eq, c)
        sig = eq - c * eqp
        w = 2.0 * c * uq.astype(np.float64) - uq.astype(np.float64) @ M.astype(np.float64)
        eqn = np.linalg.norm(eq.astype(np.float64), axis=1)
        sign = np.linalg.norm(sig.astype(np.float64), axis=1)
        c2 = float(c) * c
        top = np.full((len(Q), K), -np.inf)
        ub_all = np.empty((len(Q), n))
        mx = {"u_d": 0, "edp": 0, "zp": 0, "step": 0}
        spot = None
        for i in range(0, n, CHUNK):
            Dc = D[i : i + CHUNK].astype(np.int64)
            ud = (Dc.astype(np.float64) @ B.T.astype(np.float64)).astype(np.int64)
            ed = c * Dc - exact_mat_b(ud, B)
            edp = round_div(ed, c)
            dq, zp, st = quant_int(edp, 4)
            R = ed - c * dq
            Rn = np.linalg.norm(R.astype(np.float64), axis=1)
            dqn = np.linalg.norm(dq.astype(np.float64), axis=1)
            est = (w @ ud.T.astype(np.float64)) / c2 + eqp.astype(np.float64) @ dq.T.astype(np.float64)
            rad = (eqn[:, None] * Rn[None, :] + c * sign[:, None] * dqn[None, :]) / c2
            lb = est - rad
            top = -np.partition(-np.concatenate([top, lb], 1), K - 1, axis=1)[:, :K]
            ub_all[:, i : i + len(Dc)] = est + rad
            for key, v in (("u_d", np.abs(ud).max()), ("edp", np.abs(edp).max()), ("zp", zp), ("step", st)):
                mx[key] = max(mx[key], int(v))
            if spot is None:
                spot = (Dc[:40], ud[:40], dq[:40], R[:40], est[:5, :40], rad[:5, :40])
        tau = top.min(1, keepdims=True)
        surv = float((ub_all >= tau).sum(1).mean())
        # Exact bigint check of the identity / bound on sampled (query, doc) pairs.
        Dc, ud, dq, R, est_s, rad_s = spot
        for qi in range(5):
            for di in range(40):
                qd = sum(int(a) * int(b) for a, b in zip(Q[qi], Dc[di]))
                P = sum((2 * c * int(uq[qi, j]) - sum(int(uq[qi, l]) * int(M[l, j]) for l in range(k))) * int(ud[di, j]) for j in range(k))
                main_ = P + c * c * sum(int(a) * int(b) for a, b in zip(eqp[qi], dq[di]))
                err = c * c * qd - main_
                assert err == c * sum(int(a) * int(b) for a, b in zip(sig[qi], dq[di])) + sum(int(a) * int(b) for a, b in zip(eq[qi], R[di]))
                assert abs(err) <= rad_s[qi, di] * c2 * (1 + 1e-9) + 1
        wmax = float(np.abs(w).max())
        nbytes = d // 2 + (d // 32) * 4 + 4 * k + 16
        print(
            f"  k={k:<3} S=2^{bits(S) - 1:<3} c={c:<11} survivors {surv:8.0f}   B/doc {nbytes:5d}   "
            f"bits: B {bits(np.abs(B).max())} u_d {bits(mx['u_d'])} e_d' {bits(mx['edp'])} "
            f"zp {bits(mx['zp'])} step {bits(mx['step'])} M {bits(np.abs(M).max())} w {bits(wmax)} "
            f"c2qd {bits(c2 * float(S_REF) ** 2)}"
        )
    qn = np.linalg.norm(Q, axis=1)[:, None].astype(np.float64)
    top = np.full((len(Q), K), -np.inf)
    ub_all = np.empty((len(Q), n))
    for i in range(0, n, CHUNK):
        dq8, r8 = quant(D[i : i + CHUNK].astype(np.float64), 8)
        est = Q @ dq8.T
        rad = qn * r8[None, :]
        top = -np.partition(-np.concatenate([top, est - rad], 1), K - 1, axis=1)[:, :K]
        ub_all[:, i : i + len(dq8)] = est + rad
    s8 = float((ub_all >= top.min(1, keepdims=True)).sum(1).mean())
    print(f"  plain INT8 reference  survivors {s8:8.0f}   B/doc {d + (d // 32) * 4 + 4:5d}")

def overflow_bound(B: np.ndarray, d: int, exact: bool = False) -> tuple[float, float]:
    """Worst-case log2 |.| over ALL int16 unit inputs (adversarial/collinear) for the i64 sums
    w.u_d and c^2 e_q'.dq, including every prefix sum (Cauchy-Schwarz bounds prefixes too).

    Uses only the fixed B through the spectrum of M = B B^T: ||B||^2, ||cI - B^T B|| and
    ||2cI - M||. Inputs enter through X = max ||round(32767 x)|| <= 32767 + sqrt(d)/2.
    `exact=False`: float eigvalsh. `exact=True`: integer Gershgorin interval
    [min_i M_ii - sum_{j!=i} |M_ij|, max_i sum_j |M_ij|], which contains every eigenvalue and
    is certifiable without floats (the engine's build-time check).
    """
    k = len(B)
    M = B @ B.T
    c = int(round(np.trace(M) / k))
    if exact:
        off = np.abs(M).sum(1) - np.abs(np.diag(M))
        ev = np.array([int((np.diag(M) - off).min()), int((np.diag(M) + off).max())], dtype=np.float64)
    else:
        ev = np.linalg.eigvalsh(M.astype(np.float64))
    X = S_REF + np.sqrt(d) / 2
    u2 = np.sqrt(ev.max()) * X  # ||B x||
    e2 = max(c, ev.max() - c) * X  # ||(cI - B^T B) x||; eig(B^T B) = eig(M) U {0}
    ep2, ep_inf = e2 / c + np.sqrt(d) / 2, e2 / c + 0.5  # e' = round(e / c)
    step = 2 * ep_inf / 15 + 1  # INT4: step = ceil(range / 15), range <= 2 |e'|_inf
    dq2 = ep2 + np.sqrt(d) * step / 2  # nearest grid point, |dq - e'| <= step / 2
    t1 = np.abs(2 * c - ev).max() * u2 * u2  # ||(2cI - M) u_q|| ||u_d||
    t2 = float(c) * c * ep2 * dq2
    return float(np.log2(t1 + t2)), float(np.log2(float(c) * c * X * X))


def overflow_mode(names: list[str]) -> None:
    rng = np.random.default_rng(0)
    bases: list[tuple[str, np.ndarray]] = []
    for name in names:
        z = np.load(f"bench/cache/{name}.npz")
        D = z["D_fp32"][rng.choice(len(z["D_fp32"]), 20000, replace=False)].astype(np.float64)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        bases.append((name, np.linalg.svd(D, full_matrices=False)[2]))
    for d in (768, 1536, 3072):
        bases.append((f"random orthonormal d={d}", np.linalg.qr(rng.standard_normal((d, 16)))[0].T))
    for name, vt in bases:
        d = vt.shape[1]
        for S in (1 << 6, 1 << 7, 1 << 8):
            B = np.round(vt[:16] * S).astype(np.int64)
            sb, qd = overflow_bound(B, d)
            sg, _ = overflow_bound(B, d, exact=True)
            print(
                f"{name:<28} k=16 S=2^{bits(S) - 1}: i64 sum <= 2^{sb:.1f} eig / 2^{sg:.1f} Gershgorin"
                f" (c2qd 2^{qd:.1f})  headroom {63 - sb:4.1f} / {63 - sg:4.1f} b"
            )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--overflow"]:
        overflow_mode(sys.argv[2:])
    elif sys.argv[1:2] == ["--integer"]:
        for ds in sys.argv[2:]:
            integer_mode(ds)
    else:
        main()
