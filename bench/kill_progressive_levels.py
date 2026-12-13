"""Kill test (D-046): progressive INT8 levels over a principal-component rotation.

Rotate by the PCA basis of a 20k sample, quantize all dims INT8 block-32, and store the dims in
levels of W. A doc is dropped at the first level l where
    est_l + |q_<l| |err_<l| + |q_>=l| |d_>=l| < tau,
with tau the running k-th best full-INT8 lower bound: seeded by a START-doc block, then updated
every 2,000 docs. Bytes/doc = per level reached: W codes + W/32 * 4 block params + 4 (suffix norm).
Float64 simulation; the engine would need integer-exact bounds.

Usage (repo root): python bench/kill_progressive_levels.py arxiv768_1m 64 [START=2000]
"""

import sys
import numpy as np
S_REF, K, NQ, CH = 32767, 10, 100, 25_000
name, W = sys.argv[1], int(sys.argv[2])
START = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
def unit16(x):
    x = x / np.linalg.norm(x, axis=1, keepdims=True); return np.round(np.clip(x, -1, 1) * S_REF)
def quant8(x, qb=32):
    n, d = x.shape; xb = x.reshape(n, -1, qb)
    lo = xb.min(2, keepdims=True); st = np.maximum((xb.max(2, keepdims=True) - lo) / 255, 1e-12)
    return (np.round((xb - lo) / st) * st + lo).reshape(n, d)
z = np.load(__import__("pathlib").Path(__file__).resolve().parent / "cache" / f"{name}.npz"); Draw = z["D_fp32"]; n, d = Draw.shape
Q = unit16(z["Q_fp32"][:NQ].astype(np.float64))
rng = np.random.default_rng(0)
_, _, vt = np.linalg.svd(unit16(Draw[np.sort(rng.choice(n, min(n, 20000), replace=False))].astype(np.float64)), full_matrices=False)
assert vt.shape == (d, d)
Rq = Q @ vt.T
L = list(range(W, d + 1, W)); nl = len(L)
qpre = np.sqrt(np.cumsum(Rq ** 2, 1))            # |q_{<l}| per dim
qn = qpre[:, -1]
def chunks():
    for a in range(0, n, CH):
        R = unit16(Draw[a:a + CH].astype(np.float64)) @ vt.T
        yield R, quant8(R)
# pass 1: tau from the full INT8 bound (also today's pass-1 survivors)
lbs = []; ubs = []
for R, dq in chunks():
    e = Rq @ dq.T; r = np.linalg.norm(R - dq, axis=1)
    lbs.append(e - qn[:, None] * r); ubs.append(e + qn[:, None] * r)
lb = np.hstack(lbs); tau = -np.partition(-lb, K - 1, axis=1)[:, K - 1:K]
today = (np.hstack(ubs) >= tau).sum(1).mean(); del lbs, ubs, lb
reach = np.zeros(nl)   # fraction of (query, doc) pairs that read level i
SUB = 2000
run = np.full((NQ, K), -np.inf)   # running top-k lower bounds
for Rc, dqc in chunks():
  first = not np.isfinite(run).all()
  edges = ([0, START] if first else [0]) + list(range(START if first else SUB, Rc.shape[0], SUB)) + [Rc.shape[0]]
  edges = sorted(set(e for e in edges if e <= Rc.shape[0]))
  for b, e in zip(edges, edges[1:]):
    R, dq = Rc[b:e], dqc[b:e]
    tau_r = run.min(1, keepdims=True)
    m = R.shape[0]
    alive = np.ones((NQ, m), bool)
    err2 = np.cumsum((R - dq) ** 2, 1); dsq = (R ** 2).sum(1); dpre2 = np.cumsum(R ** 2, 1)
    est = np.zeros((NQ, m)); prev = 0
    for i, l in enumerate(L):
        reach[i] += alive.sum()
        est += Rq[:, prev:l] @ dq[:, prev:l].T; prev = l
        if l == d: break
        rad = qpre[:, l - 1][:, None] * np.sqrt(err2[:, l - 1])[None, :] \
            + np.sqrt(np.maximum(qn ** 2 - qpre[:, l - 1] ** 2, 0))[:, None] * np.sqrt(np.maximum(dsq - dpre2[:, l - 1], 0))[None, :]
        alive &= est + rad >= tau_r
    full_lb = np.where(alive, est - qn[:, None] * np.sqrt(err2[:, -1])[None, :], -np.inf)
    run = -np.partition(-np.hstack([run, full_lb]), K - 1, axis=1)[:, :K]
frac = reach / (NQ * n)
per_level = W + W // 32 * 4 + 4
print(f"{name} W={W} running tau, START={START}: today's INT8 survivors {today:.0f}; flat B/doc {d + d // 32 * 4}; progressive B/doc {per_level * frac.sum():.0f}")
print("  reach by level:", " ".join(f"{l}:{100 * f:.2f}%" for l, f in zip(L, frac)))
