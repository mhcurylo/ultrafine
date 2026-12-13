"""D-046 prototype data prep: PCA rotation, INT8 block-32 codes split into 64-dim levels.

Writes <out>/<name>/ with:
  rot.bin       n x d f32, rotated unit docs (exact rescoring)
  q.bin         nq x d f32, rotated unit queries
  gt.bin        nq x K u32, brute-force top-K ids (f64 on the unrotated unit vectors)
  l0codes.bin   level 0 in 16-doc vertical tiles: [tile][block 0..2][quad 0..8][doc 0..16][4] i8 (code - 128)
  l0meta.bin    [tile][field 0..6][doc 0..16] f32: lo0 lo1 st0 st1 errpre suf
  codes.bin     levels 1.. horizontal: [level-1][doc][64] i8
  meta.bin      [level-1][doc][6] f32
  tcodes.bin    every level in vertical tiles: [level][tile][block][quad][doc][4] i8
  tmeta.bin     [level][tile][6][doc] f32
  info.txt      n d nq levels
"""
import os, sys
import numpy as np
name, out = sys.argv[1], sys.argv[2]
NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 200
K, W, CH, T = 10, 64, 50_000, 16
z = np.load(f"{os.path.dirname(__file__)}/../cache/{name}.npz", mmap_mode="r")
D = z["D_fp32"]; n, d = D.shape; nl = d // W
assert d % W == 0
nt = -(-n // T); npad = nt * T
o = f"{out}/{name}"; os.makedirs(o, exist_ok=True)
def unit(x):
    x = np.asarray(x, np.float64); return x / np.linalg.norm(x, axis=1, keepdims=True)
Q = unit(z["Q_fp32"][:NQ])
rng = np.random.default_rng(0)
_, _, vt = np.linalg.svd(unit(D[np.sort(rng.choice(n, min(n, 20000), replace=False))]), full_matrices=False)
(Q @ vt.T).astype(np.float32).tofile(f"{o}/q.bin")
mm = lambda f, shape, dt: np.lib.format.open_memmap(f"{o}/{f}.npy", "w+", dt, shape)
rot = np.memmap(f"{o}/rot.bin", np.float32, "w+", shape=(n, d))
l0c = np.memmap(f"{o}/l0codes.bin", np.int8, "w+", shape=(nt, 2, 8, T, 4))
l0m = np.memmap(f"{o}/l0meta.bin", np.float32, "w+", shape=(nt, 6, T))
codes = np.memmap(f"{o}/codes.bin", np.int8, "w+", shape=(max(nl - 1, 1), n, W))
meta = np.memmap(f"{o}/meta.bin", np.float32, "w+", shape=(max(nl - 1, 1), n, 6))
tcodes = np.memmap(f"{o}/tcodes.bin", np.int8, "w+", shape=(nl, nt, 2, 8, T, 4))
tmeta = np.memmap(f"{o}/tmeta.bin", np.float32, "w+", shape=(nl, nt, 6, T))
best = np.full((NQ, K), -np.inf); bid = np.zeros((NQ, K), np.int64)
for a in range(0, n, CH):
    U = unit(D[a:a + CH]); m = len(U)
    s = Q @ U.T
    cs = np.hstack([best, s]); ci = np.hstack([bid, np.broadcast_to(np.arange(a, a + m), (NQ, m))])
    top = np.argsort(-cs, axis=1, kind="stable")[:, :K]
    best = np.take_along_axis(cs, top, 1); bid = np.take_along_axis(ci, top, 1)
    R = U @ vt.T; rot[a:a + m] = R
    xb = R.reshape(m, -1, 32)
    lo = xb.min(2); st = np.maximum((xb.max(2) - lo) / 255, 1e-12)
    c = np.clip(np.round((xb - lo[..., None]) / st[..., None]), 0, 255)
    dq = (c * st[..., None] + lo[..., None]).reshape(m, d)
    errpre = np.sqrt(np.cumsum((R - dq) ** 2, 1))[:, W - 1::W]          # |err_<e| at e = 64, 128, ..
    tot = (R ** 2).sum(1, keepdims=True)
    suf = np.sqrt(np.maximum(tot - np.cumsum(R ** 2, 1)[:, W - 1::W], 0))  # |d_>=e|
    sc = (c - 128).astype(np.int8).reshape(m, d)
    for l in range(1, nl):
        codes[l - 1, a:a + m] = sc[:, l * W:(l + 1) * W]
        meta[l - 1, a:a + m] = np.stack([lo[:, 2 * l], lo[:, 2 * l + 1], st[:, 2 * l], st[:, 2 * l + 1], errpre[:, l], suf[:, l]], 1)
    # level 0 tiles (a is a multiple of 16)
    pad = (-m) % T
    sc0 = np.pad(sc[:, :W], ((0, pad), (0, 0))).reshape(-1, T, 2, 8, 4).transpose(0, 2, 3, 1, 4)
    m0 = np.stack([lo[:, 0], lo[:, 1], st[:, 0], st[:, 1], errpre[:, 0], suf[:, 0]], 1)
    m0 = np.pad(m0, ((0, pad), (0, 0)), constant_values=0).reshape(-1, T, 6).transpose(0, 2, 1)
    t0 = a // T; l0c[t0:t0 + len(sc0)] = sc0; l0m[t0:t0 + len(m0)] = m0
    for l in range(nl):
        scl = np.pad(sc[:, l * W:(l + 1) * W], ((0, pad), (0, 0))).reshape(-1, T, 2, 8, 4).transpose(0, 2, 3, 1, 4)
        ml = np.stack([lo[:, 2 * l], lo[:, 2 * l + 1], st[:, 2 * l], st[:, 2 * l + 1], errpre[:, l], suf[:, l]], 1)
        ml = np.pad(ml, ((0, pad), (0, 0))).reshape(-1, T, 6).transpose(0, 2, 1)
        tcodes[l, t0:t0 + len(scl)] = scl; tmeta[l, t0:t0 + len(ml)] = ml
    print(f"{a + m}/{n}", end="\r", flush=True)
bid.astype(np.uint32).tofile(f"{o}/gt.bin")
for x in (rot, l0c, l0m, codes, meta, tcodes, tmeta): x.flush()
open(f"{o}/info.txt", "w").write(f"{n} {d} {NQ} {nl}\n")
print(f"\n{name}: n={n} d={d} levels={nl}")
