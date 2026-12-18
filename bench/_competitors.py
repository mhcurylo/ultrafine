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
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from _cores import THREAD_VARS, max_cores, qdrant_env

QDRANT_BIN = Path(__file__).resolve().parent / "cache" / "bin" / "qdrant"

WRITE_POLICY = "batched"  # matches the competitors' measured per-write durability (see above)

DURABILITY = {
    "ultrafine every_op": "full barrier per write (macOS F_FULLFSYNC): power-loss safe",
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


def topk_f64(D, Q, k: int, rows=None, metric: str = "ip"):
    """Reference top-k of `Q` over `D[rows]` scored in f64 from the f32 inputs (each f32 product is
    exact in f64; the sums round at 53 bits). `metric`: "ip" (largest dot) or "l2" (smallest squared
    distance). Exact score ties break by row ascending, as ultrafine does. Returns (len(Q), k) int64 rows."""
    import numpy as np

    Q64 = np.asarray(Q, dtype=np.float64)
    rows = np.arange(len(D), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    m = len(Q64)
    best_s = np.empty((m, 0))
    best_i = np.empty((m, 0), dtype=np.int64)
    for s in range(0, len(rows), 50_000):
        r = rows[s : s + 50_000]
        B = np.asarray(D[r], dtype=np.float64)
        sc = Q64 @ B.T
        if metric == "l2":  # larger is better: -(|b|^2 - 2 q.b), |q|^2 is constant per query
            sc = 2.0 * sc - np.einsum("ij,ij->i", B, B)[None, :]
        cs = np.concatenate([best_s, sc], axis=1)
        ci = np.concatenate([best_i, np.broadcast_to(r, sc.shape)], axis=1)
        kk = min(k, cs.shape[1])
        thr = -np.partition(-cs, kk - 1, axis=1)[:, kk - 1]
        best_s, best_i = np.empty((m, kk)), np.empty((m, kk), dtype=np.int64)
        for i in range(m):
            c = np.flatnonzero(cs[i] >= thr[i])
            o = c[np.lexsort((ci[i, c], -cs[i, c]))[:kk]]
            best_s[i], best_i[i] = cs[i, o], ci[i, o]
    return best_i


def exset_tie_safe(D, Q, preds, gt, allowed=None, metric: str = "ip") -> float:
    """Share of queries whose prediction has k distinct allowed rows whose sorted exact-f64 score
    multiset equals `gt`'s (`topk_f64`). Any tie-break at rank k passes; dropping a strict
    winner (> k-th score) for extra tied rows fails. Zero epsilon."""
    import numpy as np

    ok = 0
    allow = None if allowed is None else set(np.asarray(allowed).tolist())
    n_docs = len(D)
    for q, p, g in zip(Q, preds, gt, strict=True):
        p = [int(x) for x in p[: len(g)]]
        if (
            len(set(p)) != len(g)
            or min(p, default=-1) < 0
            or max(p, default=-1) >= n_docs
            or (allow is not None and not allow.issuperset(p))
        ):
            continue
        q64 = np.asarray(q, dtype=np.float64)

        def sc(ids):
            sub = np.asarray(D[np.asarray(ids)], dtype=np.float64)
            if metric == "l2":
                diff = sub - q64
                return np.einsum("ij,ij->i", diff, diff)
            return sub @ q64

        ok += bool(np.array_equal(np.sort(sc(p)), np.sort(sc(g))))
    return ok / len(gt)


def hardware(cores_desc: str) -> str:
    """One line for result files: machine + core budget (never a hard-coded string)."""
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
        ).stdout.strip() or chip
    return f"{chip}, {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs; {cores_desc}"


ENGINE_PACKAGES = (
    "ultrafine-vec", "numpy", "faiss-cpu", "usearch", "hnswlib", "chromadb", "qdrant-client", "qdrant-edge-py",
    "lancedb", "sqlite-vec", "zvec", "pdxearch", "psycopg", "langchain-core", "llama-index-core", "mem0ai",
)


def blas_info() -> dict:
    """BLAS / OpenMP libraries behind numpy and FAISS. FAISS wheels bundle their BLAS under
    `faiss/.dylibs` (macOS) or `faiss_cpu.libs` (Linux); none bundled on macOS means Accelerate."""
    import glob

    import numpy as np

    info: dict = {}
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


def provenance(cores: int) -> dict:
    """`git_commit`, `dirty` (tracked files modified), `cores`, `engine_versions`, `blas` for a result
    file. `merge_bench.py` refuses to stitch tables across runs whose provenance differs."""
    from importlib.metadata import PackageNotFoundError, version

    root = Path(__file__).resolve().parent.parent

    def git(*a: str) -> str:
        r = subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    vers = {}
    for p in ENGINE_PACKAGES:
        try:
            vers[p] = version(p)
        except PackageNotFoundError:
            pass
    if QDRANT_BIN.exists():
        out = subprocess.run([str(QDRANT_BIN), "--version"], capture_output=True, text=True, check=False).stdout.strip()
        vers["qdrant-server"] = out.split()[-1] if out else "unknown"
    return {
        "git_commit": git("rev-parse", "HEAD") or "unknown",
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "cores": cores,
        "engine_versions": vers,
        "blas": blas_info(),
        "thread_env": {v: os.environ.get(v) for v in THREAD_VARS},
    }


def results_dir() -> Path:
    """Where result JSON goes: `$BENCH_OUT_DIR` when set (gates and trial runs, so the cached
    results stay as the last full run left them), else bench/cache."""
    d = Path(os.environ.get("BENCH_OUT_DIR") or Path(__file__).resolve().parent / "cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def stamp_sections(payload: dict, cores: int, *sections: str) -> dict:
    """Set `payload["provenance"]` and record it under `section_provenance` for each of `sections`
    (the keys this run wrote). A file updated in place by `--only-*` passes keeps the provenance of
    the sections it did not rewrite; `merge_bench.py` treats differing sections as mixed."""
    prov = provenance(cores)
    payload["provenance"] = prov
    payload.setdefault("section_provenance", {}).update({k: prov for k in sections})
    return payload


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
    log_f = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen([str(QDRANT_BIN)], env=env, stdout=log_f, stderr=subprocess.STDOUT)
    setattr(proc, "_uf_log_file", log_f)
    atexit.register(lambda: proc.poll() is None and proc.kill())  # no orphan if the benchmark dies

    def _tail_log() -> str:
        log_f.flush()
        log_f.seek(0)
        lines = log_f.read().decode("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-30:])

    ready_url = f"http://127.0.0.1:{http_port}/readyz"
    deadline = time.perf_counter() + 180.0
    while True:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_log()
            log_f.close()
            raise RuntimeError(f"Qdrant exited early (rc={rc}):\n{tail}")
        try:
            with urllib.request.urlopen(ready_url, timeout=2.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            pass
        if time.perf_counter() > deadline:
            tail = _tail_log()
            stop_qdrant(proc)
            raise RuntimeError(f"Qdrant failed to start within 180s:\n{tail}") from None
        time.sleep(0.1)

    client = QdrantClient(
        host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=prefer_grpc, timeout=180
    )
    while True:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_log()
            stop_qdrant(proc, client)
            raise RuntimeError(f"Qdrant exited early (rc={rc}):\n{tail}")
        try:
            client.get_collections()
            break
        except Exception:
            if time.perf_counter() > deadline:
                tail = _tail_log()
                stop_qdrant(proc, client)
                raise RuntimeError(f"Qdrant gRPC failed to become ready within 180s:\n{tail}") from None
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
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_f = getattr(proc, "_uf_log_file", None)
    if log_f is not None:
        log_f.close()


def wait_qdrant_ready(client, col_name: str, min_indexed: int = 0, timeout_s: float = 600.0) -> dict:
    """Return once `col_name` is settled: status GREEN or GREY (optimizations pending until the
    next update, the state of every collection after a server restart), `optimizer_status` ok,
    and `indexed_vectors_count >= min_indexed`. Segments below Qdrant's indexing threshold stay
    plain, so `min_indexed` is the corpus size only for corpora well above it (100k x 768 is;
    scifact's 5k x 384 has 0 indexed). Returns the final state; raises on timeout or an
    optimizer error."""
    from qdrant_client import models

    deadline = time.perf_counter() + timeout_s
    while True:
        info = client.get_collection(col_name)
        opt = info.optimizer_status
        if isinstance(opt, models.OptimizersStatusOneOf1):
            raise RuntimeError(f"Qdrant {col_name} optimizer error: {opt.error}")
        opt_ok = opt == models.OptimizersStatusOneOf.OK
        indexed = info.indexed_vectors_count or 0
        if info.status != models.CollectionStatus.YELLOW and opt_ok and indexed >= min_indexed:
            return {"status": str(getattr(info.status, "value", info.status)), "optimizer_status": "ok",
                    "points_count": info.points_count, "indexed_vectors_count": indexed}
        if time.perf_counter() > deadline:
            raise RuntimeError(f"Qdrant {col_name} not ready after {timeout_s:.0f}s: status={info.status} "
                               f"optimizer={opt} indexed={indexed} < {min_indexed}")
        time.sleep(0.05)


def wait_qdrant_green(client, col_name: str) -> dict:
    return wait_qdrant_ready(client, col_name)


# One definition of the Qdrant server settings every script builds and searches with. Changing any
# of them, or the build order, must change QDRANT_RECIPE so `qdrant_cached` rebuilds old collections.
QDRANT_RECIPE = "m32-efc128-int8q0.99ram-pidx-before-points"
QDRANT_HNSW_EF = 128
QDRANT_OVERSAMPLING = 3.0


def qdrant_min_indexed(n: int, dim: int) -> int:
    """`n` when every auto-sized segment (one per CPU) is at least twice Qdrant's default
    `indexing_threshold` of 10,000 KB of FP32 vectors, so the HNSW graph must cover all points
    before timing; else 0 (small corpora stay plain segments and are searched by full scan)."""
    return n if n * dim * 4 / (os.cpu_count() or 1) >= 2 * 10_000 * 1024 else 0


def qdrant_hnsw_config():
    from qdrant_client import models

    return models.HnswConfigDiff(m=32, ef_construct=128)


def qdrant_int8():
    """INT8 scalar quantization, quantile 0.99, kept in RAM (the Qdrant Edge settings too)."""
    from qdrant_client import models

    return models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
    )


def qdrant_hnsw_params(rescore: bool = True, hnsw_ef: int = QDRANT_HNSW_EF):
    """HNSW over the INT8 copy, with `QDRANT_OVERSAMPLING`x FP32 rescore unless `rescore=False`."""
    from qdrant_client import models

    q = (models.QuantizationSearchParams(rescore=True, oversampling=QDRANT_OVERSAMPLING) if rescore
         else models.QuantizationSearchParams(rescore=False))
    return models.SearchParams(hnsw_ef=hnsw_ef, quantization=q)


def qdrant_exact():
    """FP32 brute force on any collection (quantized copies ignored)."""
    from qdrant_client import models

    return models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))


# --- Qdrant Edge (in-process, D-033) -------------------------------------------------------------


_LAST_EDGE_SEGMENTS: int | None = None

# Edge serves concurrent `query` callers on one shard about one search at a time (4 callers on a
# 1-data-segment shard with max_search_threads=4: 1.0 cores, measured 2026-12-18), while it does
# release the GIL. Its parallelism is per-segment fan-out inside one query or one `query_batch`.
EDGE_BATCH_METHOD = "query_batch(QueryBatchRequest), requests built before the timer"


def edge_shard(path: Path, dim: int, metric: str, cores: int, D, payloads=None, indexes=None, batch: int = 4000,
               cache_key: str | None = None, build_threads: int | None = None, segments: int | None = None):
    """Build an in-process Qdrant Edge shard with the server's settings (HNSW m=32,
    ef_construct=128, INT8 quantile 0.99 in RAM), `cores` search and indexing threads, and run
    its optimizer to completion. `indexes` maps payload field -> "integer" | "keyword"; the
    payload indexes exist before the first point and before any optimize.

    `segments` (default `cores`) data segments, each indexed separately: Edge searches one segment
    per search-pool thread, so a single-segment shard runs a 4-thread query on one core. The points
    go in as `segments` contiguous slices with `optimize()` after each, and
    `default_segment_number = segments` keeps the merge optimizer from joining them. `segments=1`
    gives `segments_count` 2: the data segment plus an empty appendable one.

    One shard serves exact and HNSW rows, so the count trades one against the other. arxiv768_100k,
    payload index on `g`, 4 search threads, Apple M5 4 P cores (2026-12-18); 1T 1-segment exact
    Q=1 is 5.27 ms:

        data segments   exact Q=1   exact query_batch(256)   HNSW+INT8 3x Q=1
        1               4.37 ms     982 ms (1.00 cores)      0.248 ms
        4               3.91 ms     558 ms (2.02 cores)      0.263 ms
        8               3.77 ms     381 ms (3.23 cores)      0.333 ms

    With `cache_key`, the shard is kept in `INDEX_CACHE` (ignoring `path`, keyed by `segments`) and
    reopened by later runs with `cores` search threads and the first build's time.
    Returns `(shard, build_s)`; `last_edge_segments()` is the shard's `segments_count`."""
    import qdrant_edge as qe

    global _LAST_BUILD_THREADS, _LAST_EDGE_SEGMENTS
    bt = cores if build_threads is None else build_threads
    segments = cores if segments is None else segments
    dist = {"cosine": qe.Distance.Cosine, "l2": qe.Distance.Euclid, "dot": qe.Distance.Dot}[metric]
    cfg = qe.EdgeConfig(
        vectors=qe.EdgeVectorParams(size=dim, distance=dist),
        hnsw_config=qe.HnswIndexConfig(m=32, ef_construct=128, full_scan_threshold=10_000, max_indexing_threads=bt),
        quantization_config=qe.ScalarQuantizationConfig(type=qe.ScalarType.Int8, quantile=0.99, always_ram=True),
        optimizers=qe.EdgeOptimizersConfig(default_segment_number=segments),
        max_search_threads=cores,
        search_pool_core=None,  # an int pins the whole search pool to that one core
    )
    if cache_key is not None:
        import json
        from importlib.metadata import version

        path = INDEX_CACHE / f"edge{version('qdrant-edge-py')}_{cache_key}_seg{segments}"
        meta = INDEX_CACHE / f"{path.name}.json"
        if meta.exists():
            info = json.loads(meta.read_text())
            _LAST_BUILD_THREADS = info.get("build_threads")
            shard = qe.EdgeShard.load(str(path), cfg)
            _LAST_EDGE_SEGMENTS = shard.info().segments_count
            return shard, info["build_s"]
        shutil.rmtree(path, ignore_errors=True)
        path.parent.mkdir(parents=True, exist_ok=True)
    _warn_if_1t_build(cache_key or str(path), bt)
    t0 = time.perf_counter()
    shard = qe.EdgeShard.create(str(path), cfg)
    kinds = {"integer": qe.PayloadSchemaType.Integer, "keyword": qe.PayloadSchemaType.Keyword}
    for field, kind in (indexes or {}).items():
        shard.update(qe.UpdateOperation.create_field_index(field, kinds[kind]))
    n = len(D)
    bounds = [n * j // segments for j in range(segments + 1)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        for s in range(lo, hi, batch):
            pts = [
                qe.Point(id=i, vector=D[i].tolist(), payload=None if payloads is None else payloads[i])
                for i in range(s, min(hi, s + batch))
            ]
            shard.update(qe.UpdateOperation.upsert_points(pts))
        shard.optimize()
    build_s = time.perf_counter() - t0
    _LAST_BUILD_THREADS = bt
    _LAST_EDGE_SEGMENTS = shard.info().segments_count
    if cache_key is not None:
        shard.flush()
        meta.write_text(json.dumps({"build_s": build_s, "build_threads": bt, "segments": _LAST_EDGE_SEGMENTS}))
    return shard, build_s


def last_edge_segments() -> int | None:
    """`segments_count` of the shard returned by the most recent `edge_shard` call."""
    return _LAST_EDGE_SEGMENTS


def edge_params(exact: bool = False, rescore: float | None = 3.0, hnsw_ef: int = 128):
    """Search params matching the server rows: exact FP32, or HNSW+INT8 with/without rescore."""
    import qdrant_edge as qe

    if exact:
        return qe.SearchParams(exact=True, quantization=qe.QuantizationSearchParams(ignore=True))
    q = (
        qe.QuantizationSearchParams(rescore=True, oversampling=rescore)
        if rescore
        else qe.QuantizationSearchParams(rescore=False)
    )
    return qe.SearchParams(hnsw_ef=hnsw_ef, quantization=q)


def edge_request(q, k: int, params, flt=None):
    """One `QueryRequest` returning ids and scores only (no payload, no vector)."""
    import qdrant_edge as qe

    return qe.QueryRequest(query=qe.Query.Nearest(q.tolist()), limit=k, params=params, filter=flt,
                           with_payload=False, with_vector=False)


def edge_run(shard, req) -> list[int]:
    return [int(p.id) for p in shard.query(req)]


def edge_search(shard, q, k: int, params, flt=None) -> list[int]:
    """Top-`k` ids for one query; the request is built inside the call."""
    return edge_run(shard, edge_request(q, k, params, flt))


def edge_batch_request(Q, k: int, params, flt=None):
    """A `QueryBatchRequest` of `Q`, built once so a timed `edge_query_batch` measures the search."""
    import qdrant_edge as qe

    return qe.QueryBatchRequest([edge_request(q, k, params, flt) for q in Q])


def edge_query_batch(shard, breq) -> list[list[int]]:
    return [[int(p.id) for p in row] for row in shard.query_batch(breq)]


# --- zvec (Alibaba, in-process) --------------------------------------------------------------------

ZVEC_FIELD = "emb"
ZVEC_INSERT_BATCH = 1024  # zvec rejects larger write batches
_ZVEC_INIT: tuple[int, int] | None = None

# One dense `query` runs on the calling thread (1.00 cores at query_threads 1 or 4) and releases
# the GIL (a 4-thread pool reaches 3.95 cores). `query([q1, q2])` fuses several vector fields into
# one ranked list, so it is not a batch of independent queries.
ZVEC_BATCH_METHOD = "ThreadPoolExecutor(cores) over query() (zvec has no multi-query batch API)"


def zvec_init(cores: int, query_threads: int | None = None) -> None:
    """`zvec.init` with `query_threads` (default `cores`) query threads and `cores` optimize
    threads. zvec accepts one init per process: a later call must ask for the same `cores`, and
    for the same `query_threads` unless it passes None."""
    global _ZVEC_INIT
    import zvec

    if _ZVEC_INIT is None:
        want = (cores if query_threads is None else query_threads, cores)
        zvec.init(query_threads=want[0], optimize_threads=want[1], log_level=zvec.LogLevel.WARN)
        _ZVEC_INIT = want
        return
    want = (_ZVEC_INIT[0] if query_threads is None else query_threads, cores)
    if _ZVEC_INIT != want:
        raise RuntimeError(f"zvec already initialised with (query, optimize) threads {_ZVEC_INIT}, asked for {want}")


def zvec_index_param(kind: str, metric: str):
    """`flat` (exact FP32), `hnsw` (FP32 graph) or `hnsw_int8` (INT8 graph + FP32 refine store),
    with the other engines' graph settings (m=32, ef_construction=128). Cosine corpora are unit
    norm, so cosine maps to inner product, as for FAISS."""
    import zvec

    mt = zvec.MetricType.L2 if metric == "l2" else zvec.MetricType.IP
    if kind == "flat":
        return zvec.FlatIndexParam(metric_type=mt)
    if kind == "hnsw":
        return zvec.HnswIndexParam(metric_type=mt, m=32, ef_construction=128)
    if kind == "hnsw_int8":
        return zvec.HnswIndexParam(metric_type=mt, m=32, ef_construction=128, quantize_type=zvec.QuantizeType.INT8)
    raise ValueError(kind)


def zvec_cached(key: str, kind: str, metric: str, D, cores: int, int_fields: dict | None = None,
                mmap: bool = True):
    """`(collection, dir, build_s)`: a zvec collection of `D` (ids `"0".."n-1"`) with an inverted index
    on each integer field in `int_fields` (name -> per-row array), built once into `INDEX_CACHE`,
    optimized with `cores` threads, and opened read-only."""
    import zvec
    from importlib.metadata import version

    zvec_init(cores)
    n, dim = D.shape
    int_fields = int_fields or {}

    def build(d: Path) -> None:
        schema = zvec.CollectionSchema(
            name="docs",
            fields=[
                zvec.FieldSchema(f, zvec.DataType.INT32, index_param=zvec.InvertIndexParam(enable_range_optimization=True))
                for f in int_fields
            ],
            vectors=[zvec.VectorSchema(ZVEC_FIELD, zvec.DataType.VECTOR_FP32, dim, index_param=zvec_index_param(kind, metric))],
        )
        col = zvec.create_and_open(str(d / "col"), schema)
        for s in range(0, n, ZVEC_INSERT_BATCH):
            docs = [
                zvec.Doc(id=str(i), vectors={ZVEC_FIELD: D[i]}, fields={f: int(v[i]) for f, v in int_fields.items()})
                for i in range(s, min(n, s + ZVEC_INSERT_BATCH))
            ]
            for st in col.insert(docs):
                if not st.ok():
                    raise RuntimeError(f"zvec insert failed: {st}")
        col.optimize(zvec.OptimizeOption(concurrency=cores))
        col.flush()
        col.close()

    d, build_s = dir_cached(f"zvec{version('zvec')}_{kind}_{key}", build, build_threads=cores)
    col = zvec.open(str(d / "col"), zvec.CollectionOption(read_only=True, enable_mmap=mmap))
    return col, d / "col", build_s


def zvec_hnsw_params(ef: int, refine: float | None = None):
    """HNSW query params; `refine` is zvec's `scale_factor` for FP32 re-scoring of INT8 candidates
    (quantized indexes only; zvec raises on a non-quantized HNSW)."""
    import zvec

    if refine is None:
        return zvec.HnswQueryParam(ef=ef)
    return zvec.HnswQueryParam(ef=ef, is_using_refiner=True, scale_factor=refine)


def zvec_query(q, param=None):
    """A `zvec.Query` on the vector field, built once so timed calls measure the search."""
    import zvec

    return zvec.Query(field_name=ZVEC_FIELD, vector=q, param=param)


def zvec_run(col, zq, k: int, flt: str | None = None) -> list[int]:
    """Top-`k` row ids for one prebuilt `zvec.Query`; ids and scores only (`output_fields=[]`)."""
    return [int(doc.id) for doc in col.query(zq, topk=k, filter=flt, output_fields=[])]


def zvec_search(col, q, k: int, param=None, flt: str | None = None) -> list[int]:
    """Top-`k` row ids for one query; `flt` is a zvec filter expression (e.g. `"bucket < 10"`)."""
    return zvec_run(col, zvec_query(q, param), k, flt)


def zvec_search_many(col, zqs, k: int, flt: str | None, pool) -> list[list[int]]:
    """Independent queries dispatched over `pool` (`ZVEC_BATCH_METHOD`), results in input order."""
    return list(pool.map(lambda zq: zvec_run(col, zq, k, flt), zqs))


def recall_at_k(preds, gt) -> float:
    """Mean |pred[:k] & gt| / k over the queries in `gt` (`gt` rows from `topk_f64`)."""
    return sum(len(set(map(int, p[: len(g)])) & set(map(int, g))) / len(g) for p, g in zip(preds, gt, strict=True)) / len(gt)


def dir_bytes(path: Path) -> int:
    """Total size of the regular files under `path`."""
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


# --- pgvector (D-033) --------------------------------------------------------------------------

PG_DIR = Path(__file__).resolve().parent / "cache" / "pg"  # Postgres 18.7 + pgvector 1.0.0, built locally


def pg_storage(name: str) -> Path:
    """Persistent Postgres data directory under `INDEX_CACHE`, reused across thread passes."""
    d = INDEX_CACHE / f"pg_{name}"
    d.parent.mkdir(parents=True, exist_ok=True)
    return d


def start_postgres(data_dir: Path, cores: int, shared_buffers: str = "4GB"):
    """initdb (when needed) + start a local Postgres with pgvector inside the core budget: one
    backend plus `cores - 1` parallel workers per query / index build, JIT off, default durability
    (WAL fsync per commit). Unix socket only (no TCP). Returns `(proc, conn)`; conn is autocommit
    with the pgvector types registered."""
    import tempfile

    import psycopg
    from pgvector.psycopg import register_vector

    pg_bin = PG_DIR / "bin"
    if not (pg_bin / "postgres").exists():
        raise FileNotFoundError(f"Postgres not built at {PG_DIR} (bench/cloud/setup_stage4.sh builds it)")
    sock = Path(tempfile.mkdtemp(prefix="pg", dir="/tmp"))  # socket paths are limited to ~100 bytes
    if not (data_dir / "PG_VERSION").exists():
        subprocess.run(
            [pg_bin / "initdb", "-D", data_dir, "-U", "bench", "-A", "trust", "-E", "UTF8", "--locale=C", "-N"],
            check=True, capture_output=True,
        )
    w = str(max(0, cores - 1))
    conf = {
        "listen_addresses": "", "unix_socket_directories": str(sock), "shared_buffers": shared_buffers,
        "maintenance_work_mem": "4GB", "work_mem": "256MB", "jit": "off",
        "max_worker_processes": str(cores + 4), "max_parallel_workers": w,
        "max_parallel_workers_per_gather": w, "max_parallel_maintenance_workers": w,
    }
    args = [str(pg_bin / "postgres"), "-D", str(data_dir)]
    for kk, v in conf.items():
        args += ["-c", f"{kk}={v}"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    atexit.register(lambda: proc.poll() is None and proc.kill())
    deadline = time.perf_counter() + 30.0
    while True:
        try:
            conn = psycopg.connect(host=str(sock), user="bench", dbname="postgres", autocommit=True)
            break
        except psycopg.OperationalError:
            if time.perf_counter() > deadline:
                proc.kill()
                raise RuntimeError("Postgres failed to start within 30s") from None
            time.sleep(0.1)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return proc, conn


def stop_postgres(proc, conn) -> None:
    conn.close()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


PG_OPS = {"cosine": ("vector_cosine_ops", "<=>"), "l2": ("vector_l2_ops", "<->"), "dot": ("vector_ip_ops", "<#>")}


def pg_load(conn, table: str, D, extra_cols: dict[str, list] | None = None) -> float:
    """CREATE TABLE + binary COPY of `D` (ids 0..n-1) and optional extra integer/text columns."""
    from pgvector import Vector  # noqa: F401  (binary dumper registered by register_vector)

    extra_cols = extra_cols or {}
    cols = "".join(
        f", {c} {'bigint' if isinstance(v[0], (int,)) else 'text'}" for c, v in extra_cols.items()
    )
    conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.execute(f"CREATE TABLE {table} (id bigint PRIMARY KEY, embedding vector({D.shape[1]}){cols})")
    # pgvector's guidance for exact search: keep vectors inline (no TOAST decode per row). At 768d
    # this takes the 100k exact scan from 170 ms to 35 ms and lets the planner go parallel.
    conn.execute(f"ALTER TABLE {table} ALTER COLUMN embedding SET STORAGE PLAIN")
    t0 = time.perf_counter()
    names = ", ".join(["id", "embedding", *extra_cols])
    with conn.cursor().copy(f"COPY {table} ({names}) FROM STDIN WITH (FORMAT BINARY)") as cp:
        cp.set_types(["int8", "vector", *("int8" if isinstance(v[0], int) else "text" for v in extra_cols.values())])
        for i in range(len(D)):
            cp.write_row((i, D[i], *(v[i] for v in extra_cols.values())))
    conn.execute(f"VACUUM ANALYZE {table}")
    return time.perf_counter() - t0


def pg_hnsw(conn, table: str, metric: str) -> float:
    """HNSW index with the other engines' graph settings (m=32, ef_construction=128)."""
    ops, _ = PG_OPS[metric]
    t0 = time.perf_counter()
    conn.execute(f"CREATE INDEX ON {table} USING hnsw (embedding {ops}) WITH (m = 32, ef_construction = 128)")
    return time.perf_counter() - t0


def pg_prewarm(conn, table: str) -> dict:
    """Load `table`, its TOAST relation and its indexes into shared_buffers with `pg_prewarm`.
    Returns `{relation: blocks}`, or `{"error": ...}` when the extension is not installed (the
    caller's untimed query pass still warms the pages those queries touch)."""
    import psycopg

    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
    except psycopg.Error as e:
        return {"error": str(e).strip().splitlines()[0]}
    rels = [table]
    toast = conn.execute(f"SELECT reltoastrelid::regclass::text FROM pg_class WHERE oid = '{table}'::regclass AND reltoastrelid <> 0").fetchone()
    if toast:
        rels.append(toast[0])
    rels += [r[0] for r in conn.execute(f"SELECT indexrelid::regclass::text FROM pg_index WHERE indrelid = '{table}'::regclass")]
    return {r: conn.execute("SELECT pg_prewarm(%s)", (r,)).fetchone()[0] for r in rels}


def pg_plan(conn, sql: str, q) -> str:
    """The plan node that produces the rows of `sql` (EXPLAIN, no execution): e.g. "Index Scan
    using items_x_embedding_idx" or "Seq Scan on items_x"."""
    lines = [r[0] for r in conn.execute("EXPLAIN " + sql, (q,), prepare=False).fetchall()]
    scans = [ln.strip().lstrip("-> ").split("  (")[0] for ln in lines if "Scan" in ln]
    return scans[-1] if scans else lines[0]


# Built competitor indexes, kept across thread passes and steps: the first build (at the widest
# thread count, which Stage 4 runs first) is saved with its build time; later runs load it and
# report that build time. Keys name the dataset, engine, parameters and library version.
INDEX_CACHE = Path(__file__).resolve().parent / "cache" / "idx"
_LAST_BUILD_THREADS: int | None = None


def last_build_threads() -> int | None:
    """Thread count that performed the build returned by the most recent cached_* / edge_shard call."""
    return _LAST_BUILD_THREADS


def _warn_if_1t_build(label: str, build_threads: int | None) -> None:
    import sys

    mc = max_cores()
    if build_threads == 1 and mc > 1:
        print(
            f"[cache] warning: building {label} at 1T on a {mc}-core host; run --cores {mc} first to build at max threads",
            file=sys.stderr,
            flush=True,
        )


def dir_cached(key: str, build_fn, build_threads: int | None = None) -> tuple[Path, float]:
    """`(dir, build_s)` for directory-backed indexes (LanceDB, ChromaDB, Qdrant Edge, static sets)."""
    import json

    global _LAST_BUILD_THREADS
    d = INDEX_CACHE / key
    meta = d / "build.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        _LAST_BUILD_THREADS = info.get("build_threads")
        return d, info["build_s"]
    _warn_if_1t_build(key, build_threads)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    build_fn(d)
    build_s = time.perf_counter() - t0
    _LAST_BUILD_THREADS = build_threads
    meta.write_text(json.dumps({"build_s": build_s, "build_threads": build_threads}))
    return d, build_s


def cached_index(key: str, build, save, load, build_threads: int | None = None):
    """`(index, build_s)`: `load(dir)` when `key` was built before, else `build()` then `save(index, dir)`."""
    import json

    global _LAST_BUILD_THREADS
    d = INDEX_CACHE / key
    meta = d / "build.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        _LAST_BUILD_THREADS = info.get("build_threads")
        return load(d), info["build_s"]
    _warn_if_1t_build(key, build_threads)
    t0 = time.perf_counter()
    idx = build()
    build_s = time.perf_counter() - t0
    d.mkdir(parents=True, exist_ok=True)
    save(idx, d)
    _LAST_BUILD_THREADS = build_threads
    meta.write_text(json.dumps({"build_s": build_s, "build_threads": build_threads}))
    return idx, build_s


def pdx_cached(key: str, cls, kwargs: dict, D, build_threads: int | None = None):
    """Cache any `pdxearch` IVF index class across thread passes."""

    def build():
        ix = cls(**kwargs)
        ix.build(D)
        return ix

    def load(d):
        import pdxearch

        ix = object.__new__(cls)
        ix._index = pdxearch.load_index(str(d / "index.pdx"))
        return ix

    return cached_index(
        f"pdx_{key}",
        build,
        lambda ix, d: ix.save(str(d / "index.pdx")),
        load,
        build_threads=build_threads,
    )


def faiss_cached(key: str, build, build_threads: int | None = None):
    import faiss

    return cached_index(f"faiss{faiss.__version__}_{key}", build,
                        lambda i, d: faiss.write_index(i, str(d / "index.faiss")),
                        lambda d: faiss.read_index(str(d / "index.faiss")),
                        build_threads=build_threads)


def usearch_cached(key: str, make, build, build_threads: int | None = None):
    """`make()` returns an empty index with the search-time settings; `build(index)` fills it."""
    import usearch

    def b():
        i = make()
        build(i)
        return i

    def load(d):
        i = make()
        i.load(str(d / "index.usearch"))
        return i

    return cached_index(f"usearch{usearch.__version__}_{key}", b, lambda i, d: i.save(str(d / "index.usearch")),
                        load, build_threads=build_threads)


def qdrant_storage() -> Path:
    """Persistent Qdrant storage shared by every bench, so built collections survive restarts."""
    d = INDEX_CACHE / "qdrant"
    d.mkdir(parents=True, exist_ok=True)
    return d


_LAST_QDRANT_STATE: dict | None = None


def qdrant_cached(client, col: str, n: int, build, build_threads: int | None = None, min_indexed: int = 0,
                  recipe: str = QDRANT_RECIPE) -> float:
    """Build time of collection `col`: reused when a previous `build()` with the same `recipe`
    completed with `n` points. Either way returns only once `wait_qdrant_ready(min_indexed)`
    holds; `last_qdrant_state()` is that state."""
    import json

    global _LAST_BUILD_THREADS, _LAST_QDRANT_STATE
    meta = INDEX_CACHE / f"qdrant_{col}.json"
    if meta.exists() and client.collection_exists(col) and client.count(col, exact=True).count == n:
        info = json.loads(meta.read_text())
        if info.get("recipe") == recipe:
            _LAST_BUILD_THREADS = info.get("build_threads")
            # a restarted server may still be optimizing segments
            _LAST_QDRANT_STATE = wait_qdrant_ready(client, col, min_indexed)
            return info["build_s"]
    if client.collection_exists(col):
        client.delete_collection(col)
    _warn_if_1t_build(f"qdrant_{col}", build_threads)
    t0 = time.perf_counter()
    build()
    _LAST_QDRANT_STATE = wait_qdrant_ready(client, col, min_indexed)
    build_s = time.perf_counter() - t0
    INDEX_CACHE.mkdir(parents=True, exist_ok=True)
    _LAST_BUILD_THREADS = build_threads
    meta.write_text(json.dumps({"build_s": build_s, "build_threads": build_threads, "recipe": recipe}))
    return build_s


def last_qdrant_state() -> dict | None:
    """`wait_qdrant_ready` state of the collection returned by the most recent `qdrant_cached`."""
    return _LAST_QDRANT_STATE
