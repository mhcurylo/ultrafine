"""D-046 regression check: the regular VerifiedIndex rows (dense 1T/4T, batch API, filtered) per
corpus without (`off`) and with (`on`, `from_numpy(..., progressive=True)`) progressive levels.
With `on` it also prints the index's own `estimate_progressive()` (predicted vs measured).
Results must be identical across settings. Usage: regress.py --cores 4 <tmpdir> off on
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _cores import cores_from_argv

CORES, CORES_DESC = cores_from_argv()
print(CORES_DESC, flush=True)
import numpy as np
from ultrafine_vec import VerifiedIndex

tmp, settings = sys.argv[1], sys.argv[2:]
CACHE = os.path.join(os.path.dirname(__file__), "../cache")
CORPORA = [
    ("scifact__BAAI__bge-small-en-v1.5", 300),
    ("fiqa__BAAI__bge-small-en-v1.5", 300),
    ("arxiv768_100k", 100),
    ("dbpedia1536_100k", 100),
    ("dbpedia1536_500k", 100),
    ("arxiv768_1m", 200),
]
K = 10
if os.environ.get("REG_ONLY"):
    CORPORA = [c for c in CORPORA if c[0] in os.environ["REG_ONLY"].split(",")]


def lat(fn, n, reps=3):
    xs = []
    for r in range(reps + 1):
        for i in range(n):
            t0 = time.perf_counter()
            fn(i)
            if r:
                xs.append((time.perf_counter() - t0) * 1e3)
    return np.mean(xs), np.median(xs)


for name, nq in CORPORA:
    z = np.load(f"{CACHE}/{name}.npz", mmap_mode="r")
    D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q = np.ascontiguousarray(z["Q_fp32"][:nq], dtype=np.float32)
    n = D.shape[0]
    rng = np.random.default_rng(7)
    filters = {f: np.sort(rng.choice(n, max(1, int(n * f)), replace=False)).astype(np.int64)
               for f in (0.01, 0.10, 0.50)}
    ref = None
    for st in settings:
        t0 = time.perf_counter()
        idx = VerifiedIndex.from_numpy(D, mmap_path=f"{tmp}/{name}_{st}.bin", progressive=st == "on")
        build = time.perf_counter() - t0
        row = [f"{name[:16]:16} {st:>3} build {build:5.1f}s ram {idx.quantized_ram_bytes / 1e6:6.0f}MB"]
        got = []
        for par, tag in ((False, "1T"), (True, "4T")):
            for q in Q[:5]:
                idx.search(q, k=K, parallel=par)
            m, p = lat(lambda i: idx.search(Q[i], k=K, parallel=par), nq)
            row.append(f"{tag} {m:.3f}/{p:.3f}")
        got.append([idx.search(q, k=K, parallel=False)[0].tolist() for q in Q])
        t0 = time.perf_counter()
        for _ in range(3):
            b = idx.search_batch(Q, k=K, parallel=True)
        row.append(f"batch {(time.perf_counter() - t0) / 3 / nq * 1e3:.3f}/q")
        got.append([x.tolist() for x in b[0]])
        for f, ids in filters.items():
            m, p = lat(lambda i: idx.search_filtered(Q[i], ids, k=K, parallel=False), min(nq, 50), 2)
            row.append(f"f{int(f * 100)}% {p:.3f}")
            got.append([idx.search_filtered(q, ids, k=K, parallel=False)[0].tolist() for q in Q[:20]])
        if ref is None:
            ref = got
        else:
            assert got == ref, f"{name}: results differ at min={st}"
        print("  ".join(row), flush=True)
        est = idx.estimate_progressive(k=K) if idx.progressive else None
        if est:
            print("    estimate: W {work_fraction:.3f}  prep {prep_us:.0f}us  levels {levels_us:.0f}us  "
                  "flat {flat_us:.0f}us  -> predicted 1T speedup {speedup:.2f}x".format(**est), flush=True)
        del idx
        os.remove(f"{tmp}/{name}_{st}.bin")
    del D
print("all results identical across settings")
