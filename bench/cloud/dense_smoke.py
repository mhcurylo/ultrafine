"""Dense smoke rows for a new machine: per corpus in <data_dir> (whichever of CORPORA exist),
`VerifiedStore` build time, single-query 1T / parallel p50, the batch API, filtered p50 at
1/10/50%, and exactness against an exact INT16 brute force on a few queries. Writes
<out_dir>/dense.json. Usage: dense_smoke.py --cores 4 <data_dir> <out_dir>
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harness.cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()
print(CORES_DESC, flush=True)
import numpy as np  # noqa: E402
from ultrafine_vec import VerifiedStore  # noqa: E402

data, out = sys.argv[1], sys.argv[2]
# (file stem, queries timed): small first, so a partial run still says something.
CORPORA = [
    ("scifact__BAAI__bge-small-en-v1.5", 300),
    ("fiqa__BAAI__bge-small-en-v1.5", 300),
    ("arxiv768_100k", 100),
    ("dbpedia1536_100k", 100),
    ("arxiv768_1m", 100),
    ("dbpedia1536_500k", 100),
]
K = 10


def p50(fn, n, reps=3):
    xs = []
    for r in range(reps + 1):
        for i in range(n):
            t0 = time.perf_counter()
            fn(i)
            if r:
                xs.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(xs))


rows = []
for name, nq in CORPORA:
    path = os.path.join(data, f"{name}.npz")
    if not os.path.exists(path):
        print(f"{name}: not in {data}, skipped", flush=True)
        continue
    z = np.load(path, mmap_mode="r")
    D = np.ascontiguousarray(z["D_fp32"], dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q = np.ascontiguousarray(z["Q_fp32"][:nq], dtype=np.float32)
    n = D.shape[0]
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        st = VerifiedStore(name=name, dim=D.shape[1], metric="cosine")
        for s in range(0, n, 25_000):
            st.upsert(D[s : s + 25_000], ids=range(s, min(n, s + 25_000)))
        st.save(tmp)
        st.close()
        st = VerifiedStore.load(tmp, mmap=True, durability="manual")
        build = time.perf_counter() - t0
        for q in Q[:5]:
            st.search(q, k=K, threads=None)
        row = {
            "corpus": name,
            "n": n,
            "dim": D.shape[1],
            "build_s": build,
            "ram_mb": st.stats()["quantized_ram_bytes"] / 1e6,
            "p50_1t_ms": p50(lambda i: st.search(Q[i], k=K, threads=1), nq),
            "p50_par_ms": p50(lambda i: st.search(Q[i], k=K, threads=None), nq),
        }
        t0 = time.perf_counter()
        for _ in range(3):
            st.search_batch(Q, k=K, threads=None)
        row["batch_ms_per_q"] = (time.perf_counter() - t0) / 3 / nq * 1e3
        rng = np.random.default_rng(7)
        for f in (0.01, 0.10, 0.50):
            ids = np.sort(rng.choice(n, max(1, int(n * f)), replace=False)).astype(np.int64)
            row[f"filtered{int(f * 100)}_p50_ms"] = p50(
                lambda i: st.search(Q[i], k=K, allowed_ids=ids, threads=1), min(nq, 50), 2)
        # Exactness on this CPU: the certified top-k must equal an INT16 brute force (the
        # engine's own exact reference, independent of the SIMD tier that ran the search).
        # Same rule as the engine: round_ties_even(x / |x| * 32767) in f64.
        def i16(x):
            x = x.astype(np.float64)
            return np.round(x / np.linalg.norm(x, axis=-1, keepdims=True) * 32767).astype(np.int64)

        Di = i16(D)
        bad = 0
        for q in Q[:5]:
            got = [h["id"] for h in st.search(q, k=K, threads=None)[0]]
            qi = i16(q)
            s = Di @ qi
            kth = np.sort(s)[-K]
            want = set(np.flatnonzero(s > kth).tolist())
            bad += not (want <= set(got) and all(s[i] >= kth for i in got))
        row["exactness_failures"] = bad
        del Di
        st.close()
    rows.append(row)
    print(json.dumps(row), flush=True)
    del D

with open(os.path.join(out, "dense.json"), "w") as f:
    json.dump({"cores": CORES_DESC, "rows": rows}, f, indent=1)
if any(r["exactness_failures"] for r in rows):
    sys.exit("EXACTNESS FAILURE: certified top-k differs from the INT16 brute force")
