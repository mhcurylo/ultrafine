"""D-046 gate: today's VerifiedIndex.search (1T, same queries) vs the prototype binary, same QoS pinning.
Usage: compare.py <prepared root> <dataset> <nq> <V>..."""
import os, subprocess, sys, time, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _cores import pin_cores
print(pin_cores(4), flush=True)
import numpy as np
from ultrafine_vec import VerifiedIndex
root, name, nq, vs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
z = np.load(os.path.join(os.path.dirname(__file__), f"../cache/{name}.npz"))
D = z["D_fp32"]; D = D / np.linalg.norm(D, axis=1, keepdims=True)
Q = z["Q_fp32"][:nq].astype(np.float32)
with tempfile.TemporaryDirectory(dir=root) as tmp:
    idx = VerifiedIndex.from_numpy(D, mmap_path=f"{tmp}/full.bin"); del D
    for _ in range(2):
        for q in Q[:5]: idx.search(q, k=10, parallel=False)
    xs = []
    for _ in range(3):
        for q in Q:
            t0 = time.perf_counter(); idx.search(q, k=10, parallel=False); xs.append((time.perf_counter() - t0) * 1e3)
    print(f"{name} today 1T: mean {np.mean(xs):.3f} p50 {np.median(xs):.3f} p99 {np.percentile(xs, 99):.3f} ms", flush=True)
    del idx
binp = os.path.join(os.path.dirname(__file__), "target/release/d046_proto")
for v in vs:
    out = subprocess.run([binp, f"{root}/{name}", "3", v], capture_output=True, text=True).stdout.strip()
    print(out[out.index(name):], flush=True)
