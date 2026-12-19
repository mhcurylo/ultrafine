"""Provenance embedded in every result JSON, and where results go.

`report.py` refuses to put rows into one table when their provenance differs in `git_commit`,
is `dirty`, or (per section) was rewritten by a partial run, unless `--allow-mixed`.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from .cores import THREAD_VARS

BENCH = Path(__file__).resolve().parent.parent
ROOT = BENCH.parent
CACHE = BENCH / "cache"
QDRANT_BIN = CACHE / "bin" / "qdrant"

ENGINE_PACKAGES = (
    "ultrafine-vec", "numpy", "faiss-cpu", "usearch", "hnswlib", "chromadb", "qdrant-client", "qdrant-edge-py",
    "lancedb", "sqlite-vec", "zvec", "pdxearch", "psycopg", "langchain-core", "llama-index-core", "mem0ai",
)


def _git(*a: str) -> str:
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else ""


def cpu_model() -> str:
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if out.stdout.strip():
            return out.stdout.strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware(cores_desc: str) -> str:
    """One line: machine and core budget."""
    return f"{cpu_model()}, {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs; {cores_desc}"


def blas_info() -> dict[str, Any]:
    """BLAS / OpenMP libraries behind numpy and FAISS. FAISS wheels bundle theirs under
    `faiss/.dylibs` (macOS) or `faiss_cpu.libs` (Linux); none bundled on macOS means Accelerate."""
    import numpy as np

    info: dict[str, Any] = {}
    try:
        info["numpy"] = np.show_config(mode="dicts")["Build Dependencies"]["blas"].get("name")
    except Exception as e:  # numpy < 2 or a changed layout
        info["numpy"] = f"unknown ({type(e).__name__})"
    try:
        import faiss

        base = Path(faiss.__file__).resolve().parent
        libs = sorted({Path(p).name for d in (base / ".dylibs", base.parent / "faiss_cpu.libs") for p in glob.glob(str(d / "*"))})
        blas = [n for n in libs if any(s in n.lower() for s in ("blas", "lapack", "mkl", "accelerate"))]
        info["faiss_bundled_libs"] = libs
        info["faiss"] = ", ".join(blas) or ("Accelerate (system)" if platform.system() == "Darwin" else "system BLAS")
    except Exception as e:
        info["faiss"] = f"unknown ({type(e).__name__})"
    try:
        import threadpoolctl

        info["threadpools"] = [
            {k: d.get(k) for k in ("internal_api", "prefix", "version", "num_threads")} for d in threadpoolctl.threadpool_info()
        ]
    except Exception:
        pass
    return info


def engine_versions() -> dict[str, str]:
    vers: dict[str, str] = {}
    for p in ENGINE_PACKAGES:
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            pass
    if QDRANT_BIN.exists():
        out = subprocess.run([str(QDRANT_BIN), "--version"], capture_output=True, text=True, check=False).stdout.strip()
        vers["qdrant-server"] = out.split()[-1] if out else "unknown"
    return vers


def provenance(cores: int, cores_desc: str = "") -> dict[str, Any]:
    """`git_commit`, `dirty` (tracked files modified), `cores`, `cores_desc`, `cpu`,
    `engine_versions`, `blas`, `thread_env`."""
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "cores": cores,
        "cores_desc": cores_desc,
        "cpu": cpu_model(),
        "platform": f"{platform.system()} {platform.machine()}",
        "engine_versions": engine_versions(),
        "blas": blas_info(),
        "thread_env": {v: os.environ.get(v) for v in THREAD_VARS},
    }


def results_dir() -> Path:
    """`$BENCH_OUT_DIR` when set (gates and trial runs leave bench/cache as the last full run
    left it), else bench/cache."""
    d = Path(os.environ.get("BENCH_OUT_DIR") or CACHE)
    d.mkdir(parents=True, exist_ok=True)
    return d


def stamp_sections(payload: dict[str, Any], cores: int, *sections: str) -> dict[str, Any]:
    """Set `payload["provenance"]` and record it under `section_provenance` for `sections` (the
    keys this run wrote); `report.py` treats sections from differing commits as mixed."""
    prov = provenance(cores)
    payload["provenance"] = prov
    payload.setdefault("section_provenance", {}).update({k: prov for k in sections})
    return payload


def write_result(name: str, payload: Mapping[str, Any], cores: int, cores_desc: str,
                 sections: tuple[str, ...] = (), update: bool = False) -> Path:
    """Write `results_dir() / name` with `hardware` and `provenance`. With `update`, merge the
    payload's keys into the existing file and record this run's provenance under
    `section_provenance` for `sections` only; other sections keep the provenance they had."""
    path = results_dir() / name
    prov = provenance(cores, cores_desc)
    doc: dict[str, Any] = json.loads(path.read_text()) if update and path.exists() else {}
    doc.update(payload)
    doc["hardware"] = hardware(cores_desc)
    doc["provenance"] = prov
    if sections:
        doc.setdefault("section_provenance", {}).update({s: prov for s in sections})
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[saved] {path}", flush=True)
    return path


# Per-write durability of each system's public default, measured by bench/durability_probe.py
# (per-write latency against this disk's raw barrier cost, rows surviving `kill -9`). No
# competitor issues a full barrier per write, so write benchmarks compare them with ultrafine's
# `batched` policy (`WRITE_POLICY`) and show `every_op` as a separate, stricter row.
WRITE_POLICY: Literal["batched"] = "batched"
DURABILITY = {
    "ultrafine every_op": "full barrier per write (sync_data: F_FULLFSYNC on macOS, fdatasync on Linux): power-loss safe",
    "ultrafine batched": "page cache per write, barrier every 64 ops / flush: kill -9 safe",
    "ultrafine group_commit": "barrier per write, shared by concurrent writers, outside the store lock: power-loss safe for acked writes",
    "ultrafine none": "WAL appended per write, never synced by the store: no power-loss guarantee",
    "ultrafine in-memory": "none (no directory)",
    "qdrant": "page cache per write, WAL flushed every 5 s: kill -9 safe",
    "chroma": "no full barrier per write (1.15 ms): kill -9 safe",
    "sqlite": "plain fsync per commit (macOS: no drive-cache flush): kill -9 safe",
    "lancedb": "no full barrier per add (0.97 ms): kill -9 safe",
    "faiss": "none (in-memory; save writes a snapshot)",
}
