"""Shared competitor settings, so every benchmark runs each system the same way (D-030, D-032).

Import after `_cores.cores_from_argv()`. Settings that matter and why:

- **Qdrant** runs as the native server (`cache/bin/qdrant`) with every thread pool capped at the
  benchmark's core budget (`_cores.qdrant_env`). `QDRANT_EXACT` is the real FP32 brute force:
  `exact=True` alone still scores a quantized collection with its INT8 copy.
- **Chroma** HNSW gets `num_threads = cores` (its default is every core).
- **Durability** differs per system; `bench/durability_probe.py` measures it (per-write latency
  against this disk's raw barrier cost, plus rows surviving `kill -9`). Measured 2026-12-12 on
  macOS (fsync 0.03 ms, F_FULLFSYNC 3.9 ms), 200 single-row writes, all survived kill -9:
  ultrafine every_op 3.96 ms (F_FULLFSYNC per write: power-loss safe); ultrafine batched/none
  0.003 ms; sqlite 0.15 ms; Chroma 1.15 ms; Qdrant 0.26 ms (WAL flushed every 5 s); LanceDB
  0.97 ms. No competitor issues a full barrier per write, so write benchmarks compare them with
  our `batched` policy (`WRITE_POLICY`) and show `every_op` as a separate, stricter row.
"""

from __future__ import annotations

import atexit
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

from _cores import qdrant_env

QDRANT_BIN = Path(__file__).resolve().parent / "cache" / "bin" / "qdrant"

WRITE_POLICY = "batched"  # matches the competitors' measured per-write durability (see above)

DURABILITY = {
    "ultrafine every_op": "full barrier per write (macOS F_FULLFSYNC): power-loss safe",
    "ultrafine batched": "page cache per write, barrier every 64 ops / flush: kill -9 safe",
    "ultrafine in-memory": "none (no directory)",
    "qdrant": "page cache per write, WAL flushed every 5 s: kill -9 safe",
    "chroma": "no full barrier per write (1.15 ms): kill -9 safe",
    "sqlite": "plain fsync per commit (macOS: no drive-cache flush): kill -9 safe",
    "lancedb": "no full barrier per add (0.97 ms): kill -9 safe",
    "faiss": "none (in-memory; save writes a snapshot)",
}


def hardware(cores_desc: str) -> str:
    """One line for result files: machine + core budget (never a hard-coded string)."""
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
        ).stdout.strip() or chip
    return f"{chip}, {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs; {cores_desc}"


def start_qdrant(storage_dir: Path, http_port: int, grpc_port: int, cores: int, prefer_grpc: bool = True):
    """Start the native Qdrant server inside the core budget; returns `(proc, client, ping_stats)`."""
    from qdrant_client import QdrantClient

    if not QDRANT_BIN.exists():
        raise FileNotFoundError(f"Qdrant binary not found at {QDRANT_BIN}")
    for port in (http_port, grpc_port):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                # A leftover server would answer instead of ours, outside the core budget.
                raise RuntimeError(f"port {port} already in use (stale Qdrant?)")
    env = qdrant_env(cores)
    env["QDRANT__STORAGE__STORAGE_PATH"] = str(storage_dir)
    env["QDRANT__SERVICE__HTTP_PORT"] = str(http_port)
    env["QDRANT__SERVICE__GRPC_PORT"] = str(grpc_port)
    proc = subprocess.Popen([str(QDRANT_BIN)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(lambda: proc.poll() is None and proc.kill())  # no orphan if the benchmark dies
    client = QdrantClient(
        host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=prefer_grpc, timeout=180
    )
    deadline = time.perf_counter() + 30.0
    while True:
        try:
            client.get_collections()
            break
        except Exception:
            if time.perf_counter() > deadline:
                proc.terminate()
                raise RuntimeError("Qdrant failed to start within 30s") from None
            time.sleep(0.1)
    for _ in range(5):
        client.get_collections()
    pings = []
    for _ in range(50):
        t0 = time.perf_counter()
        client.get_collections()
        pings.append((time.perf_counter() - t0) * 1000.0)
    pings.sort()
    ping = {"ping_mean_ms": sum(pings) / len(pings), "ping_median_ms": pings[len(pings) // 2]}
    return proc, client, ping


def stop_qdrant(proc, client=None) -> None:
    if client is not None:
        client.close()
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def wait_qdrant_green(client, col_name: str) -> None:
    from qdrant_client import models

    while client.get_collection(col_name).status != models.CollectionStatus.GREEN:
        time.sleep(0.05)


def qdrant_exact():
    """FP32 brute force on any collection (quantized copies ignored)."""
    from qdrant_client import models

    return models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))
