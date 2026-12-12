"""What does an acknowledged single-row write cost, and does it survive `kill -9`? (D-032 audit)

For each system: a child process does `--n` single-row writes (printing ACK after each), the
parent SIGKILLs the writer (for Qdrant: the server) after the last ACK, reopens the data in a
fresh process and counts rows. Per-write latency is compared with this disk's raw `fsync` and
(macOS) `F_FULLFSYNC` cost, which tells which barrier, if any, a system issues per write:

    ~F_FULLFSYNC -> power-loss safe;  ~fsync -> OS-crash safe (macOS fsync skips the drive cache);
    far below fsync -> no barrier per write (process-crash safe at best; "survived" shows it).

Usage: bench/.venv-integrations/bin/python bench/durability_probe.py [--n 200] [--cores 4]
"""

from __future__ import annotations

import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from _cores import cores_from_argv  # noqa: E402

CORES, CORES_DESC = cores_from_argv()

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from _competitors import start_qdrant  # noqa: E402

DIM = 64

WRITER = r"""
import sys, time, json, os, numpy as np
sys.path.insert(0, {bench!r})
kind, path, n, dim = {kind!r}, {path!r}, {n}, {dim}
rng = np.random.default_rng(0)
V = rng.standard_normal((n, dim)).astype(np.float32)
V /= np.linalg.norm(V, axis=1, keepdims=True)
if kind.startswith("ultrafine"):
    import ultrafine_vec as uf
    pol = kind.split(":")[1]
    st = uf.VerifiedStore.open_or_create("p", path, dim=dim, auto_persist=True, fsync_policy=pol)
    w = lambda i: st.upsert(V[i:i+1], ids=[str(i)])
elif kind == "chroma":
    import chromadb
    col = chromadb.PersistentClient(path=path).get_or_create_collection("probe")
    w = lambda i: col.add(ids=[str(i)], embeddings=[V[i].tolist()])
elif kind == "qdrant":
    from qdrant_client import QdrantClient, models
    port = int(path)
    c = QdrantClient(host="127.0.0.1", port=port, grpc_port=port + 1, prefer_grpc=True)
    c.create_collection("p", vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    w = lambda i: c.upsert("p", points=[models.PointStruct(id=i, vector=V[i].tolist())], wait=True)
elif kind == "lancedb":
    import lancedb, pyarrow as pa
    db = lancedb.connect(path)
    mk = lambda i: pa.table({{"id": [i], "vector": pa.FixedSizeListArray.from_arrays(pa.array(V[i], pa.float32()), dim)}})
    tbl = db.create_table("p", data=mk(0)); start = 1
    w = lambda i: tbl.add(mk(i))
elif kind == "sqlite":
    import sqlite3
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS p(id INTEGER PRIMARY KEY, v BLOB)")
    def w(i):
        with con:
            con.execute("INSERT INTO p VALUES (?, ?)", (i, V[i].tobytes()))
lats = []
for i in range(1 if kind == "lancedb" else 0, n):
    t0 = time.perf_counter(); w(i); lats.append(time.perf_counter() - t0)
    print("ACK", i, flush=True)
lats.sort()
print("LAT", json.dumps({{"p50_ms": lats[len(lats)//2] * 1e3, "p90_ms": lats[int(len(lats)*0.9)] * 1e3}}), flush=True)
time.sleep(60)  # stay alive: the parent kills us
"""

COUNTER = r"""
import sys
kind, path = {kind!r}, {path!r}
if kind.startswith("ultrafine"):
    import ultrafine_vec as uf
    print(uf.VerifiedStore.load(path).info()["count"])
elif kind == "chroma":
    import chromadb
    print(chromadb.PersistentClient(path=path).get_collection("probe").count())
elif kind == "qdrant":
    from qdrant_client import QdrantClient
    port = int(path)
    print(QdrantClient(host="127.0.0.1", port=port, grpc_port=port + 1, prefer_grpc=True).count("p", exact=True).count)
elif kind == "lancedb":
    import lancedb
    print(lancedb.connect(path).open_table("p").count_rows())
elif kind == "sqlite":
    import sqlite3
    print(sqlite3.connect(path).execute("SELECT count(*) FROM p").fetchone()[0])
"""


def raw_barriers(d: Path, n: int = 50) -> dict[str, float]:
    out = {}
    f = d / "raw.bin"
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    modes = {"write only": None, "fsync": os.fsync}
    if platform.system() == "Darwin":
        modes["F_FULLFSYNC"] = lambda fd: fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    for name, sync in modes.items():
        lats = []
        for _ in range(n):
            t0 = time.perf_counter()
            os.write(fd, b"x" * 512)
            if sync:
                sync(fd)
            lats.append(time.perf_counter() - t0)
        lats.sort()
        out[name] = lats[n // 2] * 1e3
    os.close(fd)
    return out


def probe(kind: str, root: Path, n: int, qdrant_port: int) -> dict:
    bench = str(Path(__file__).resolve().parent)
    srv = None
    if kind == "qdrant":
        storage = root / "qdrant"
        storage.mkdir()
        srv, client, _ = start_qdrant(storage, qdrant_port, qdrant_port + 1, CORES)
        client.close()
        path = str(qdrant_port)
    else:
        path = str(root / kind.replace(":", "_") / ("db.sqlite" if kind == "sqlite" else ""))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    code = WRITER.format(bench=bench, kind=kind, path=path, n=n, dim=DIM)
    w = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    acked, lat = 0, {}
    for line in w.stdout:
        if line.startswith("ACK"):
            acked += 1
        elif line.startswith("LAT"):
            lat = json.loads(line[4:])
            break
    if kind == "qdrant":
        srv.send_signal(signal.SIGKILL)  # the server holds the data
        srv.wait()
        srv, client, _ = start_qdrant(root / "qdrant", qdrant_port, qdrant_port + 1, CORES)
        client.close()
    w.send_signal(signal.SIGKILL)
    w.wait()
    expect = n
    cnt = subprocess.run(
        [sys.executable, "-c", COUNTER.format(kind=kind, path=path)], capture_output=True, text=True
    )
    if srv is not None:
        srv.terminate()
        srv.wait()
    survived = cnt.stdout.strip().splitlines()[-1] if cnt.returncode == 0 else f"ERR {cnt.stderr.strip()[-200:]}"
    return {"system": kind, "acked": acked, "expected": expect, "survived_kill9": survived, **lat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument(
        "--systems",
        nargs="+",
        default=["ultrafine:every_op", "ultrafine:batched", "ultrafine:none", "sqlite", "chroma", "qdrant", "lancedb"],
    )
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="uf_dur_", dir=Path(__file__).resolve().parent / "cache") as td:
        root = Path(td)
        raw = raw_barriers(root)
        print("raw 512-B append p50: " + ", ".join(f"{k} {v:.3f} ms" for k, v in raw.items()))
        print(f"{'system':20s} {'p50 ms':>8s} {'p90 ms':>8s}  survived kill -9")
        for i, kind in enumerate(a.systems):
            r = probe(kind, root, a.n, 16400 + 10 * i)
            print(
                f"{kind:20s} {r.get('p50_ms', float('nan')):8.3f} {r.get('p90_ms', float('nan')):8.3f}  "
                f"{r['survived_kill9']}/{r['expected']} (acked {r['acked']})",
                flush=True,
            )


if __name__ == "__main__":
    main()
